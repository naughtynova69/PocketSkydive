"""Drop-in Single-Pass Orthonormal Steering + RMSNorm + Closed-Loop Telemetry.

Implements the exact algebraic norm identity:
    ||h + sum_j c_j u_j||_2^2 = ||h||_2^2 + sum_j (2 * c_j * p_j + c_j^2)
where U = [u_1, ..., u_k] satisfies U^T U = I_k and p_j = <h, u_j>.

Provides:
  1. `unfused_steer_rmsnorm_ref`: FP32 two-pass reference oracle for exact verification.
  2. `unfused_steer_rmsnorm_torch`: Standard PyTorch two-pass hook baseline.
  3. `single_pass_steer_rmsnorm_torch`: Algebraic single-pass PyTorch op (CPU/CUDA/MPS/TPU-XLA).
  4. `fused_steer_rmsnorm_triton`: True single-HBM-pass Triton GPU kernel (arbitrary d, rank_k,
     Gemma (1 + gamma) RMSNorm support, and zero-overhead telemetry ring buffer).
  5. `SteeredRMSNorm`, `ClosedLoopTelemetryController`, and `patch_model_rmsnorm` for
     Qwen3.5, Gemma 4, SmolLM3, Phi-4-mini, Qwen3/2.5, and Llama-3 models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU or non-Triton environments
    triton = None
    tl = None
    HAS_TRITON = False


class SteerAxisMode(IntEnum):
    OFF = 0
    CLAMPED_SUPPRESS = 1  # c_j = -alpha_j * gain_j * p_j if p_j > tau_j else 0
    AMPLIFY = 2           # c_j = +alpha_j * gain_j
    CLAMPED_AMPLIFY = 3   # c_j = +alpha_j * gain_j if p_j < tau_j else 0


@dataclass(frozen=True)
class ModelArchSpec:
    name: str
    hf_id: str
    hidden_size: int
    num_layers: int
    rms_norm_eps: float
    gemma_norm_offset: bool = False
    tie_word_embeddings: bool = True
    attention_pattern: str = "full"
    has_thinking_mode: bool = False


# Verified HuggingFace config.json geometries for the 2025-2026 local LLM wave
MODEL_ARCHITECTURES_2026: dict[str, ModelArchSpec] = {
    "smollm3-3b": ModelArchSpec(
        name="SmolLM3-3B",
        hf_id="HuggingFaceTB/SmolLM3-3B",
        hidden_size=2048,
        num_layers=36,
        rms_norm_eps=1e-6,
        gemma_norm_offset=False,
        tie_word_embeddings=True,
        attention_pattern="hybrid_rope_nope_4",
        has_thinking_mode=True,
    ),
    "qwen3.5-4b": ModelArchSpec(
        name="Qwen3.5-4B",
        hf_id="Qwen/Qwen3.5-4B",
        hidden_size=2560,
        num_layers=32,
        rms_norm_eps=1e-6,
        gemma_norm_offset=False,
        tie_word_embeddings=True,
        attention_pattern="hybrid_3linear_1full",
        has_thinking_mode=True,
    ),
    "gemma-4-e4b": ModelArchSpec(
        name="Gemma-4-E4B-it",
        hf_id="google/gemma-4-E4B-it",
        hidden_size=2560,
        num_layers=42,
        rms_norm_eps=1e-6,
        gemma_norm_offset=True,
        tie_word_embeddings=True,
        attention_pattern="ple_sliding_global_kvshare",
        has_thinking_mode=True,
    ),
    "phi-4-mini": ModelArchSpec(
        name="Phi-4-mini-instruct",
        hf_id="microsoft/Phi-4-mini-instruct",
        hidden_size=3072,
        num_layers=32,
        rms_norm_eps=1e-5,
        gemma_norm_offset=False,
        tie_word_embeddings=True,
        attention_pattern="dense_gqa",
        has_thinking_mode=False,
    ),
    "qwen2.5-coder-7b": ModelArchSpec(
        name="Qwen2.5-Coder-7B",
        hf_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        hidden_size=3584,
        num_layers=28,
        rms_norm_eps=1e-6,
        gemma_norm_offset=False,
        tie_word_embeddings=False,
        attention_pattern="dense_gqa_qkvbias",
        has_thinking_mode=False,
    ),
    "qwen3.5-9b": ModelArchSpec(
        name="Qwen3.5-9B",
        hf_id="Qwen/Qwen3.5-9B",
        hidden_size=4096,
        num_layers=32,
        rms_norm_eps=1e-6,
        gemma_norm_offset=False,
        tie_word_embeddings=False,
        attention_pattern="hybrid_3linear_1full",
        has_thinking_mode=True,
    ),
}


@dataclass
class SteerConfig:
    """Runtime steering configuration for K orthonormal axes."""

    alpha: torch.Tensor        # [K] float32
    modes: torch.Tensor        # [K] int32 (SteerAxisMode values)
    tau: torch.Tensor          # [K] float32 calibrated thresholds
    layer_gain: torch.Tensor   # [K] float32 per-layer axis gain

    @classmethod
    def make(
        cls,
        alpha: list[float],
        modes: list[int],
        tau: list[float] | None = None,
        layer_gain: list[float] | None = None,
        device: torch.device | str = "cpu",
    ) -> "SteerConfig":
        k = len(alpha)
        if len(modes) != k:
            raise ValueError(f"alpha len {k} != modes len {len(modes)}")
        tau_list = tau if tau is not None else [0.0] * k
        gain_list = layer_gain if layer_gain is not None else [1.0] * k
        return cls(
            alpha=torch.tensor(alpha, dtype=torch.float32, device=device),
            modes=torch.tensor(modes, dtype=torch.int32, device=device),
            tau=torch.tensor(tau_list, dtype=torch.float32, device=device),
            layer_gain=torch.tensor(gain_list, dtype=torch.float32, device=device),
        )


def orthonormalize_basis(raw_vecs: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Modified Gram-Schmidt in FP64 returning orthonormal [K, d] basis and max|U U^T - I|."""
    if raw_vecs.ndim != 2:
        raise ValueError(f"Expected 2D [K, d] tensor, got {tuple(raw_vecs.shape)}")
    k, d = raw_vecs.shape
    u = torch.zeros((k, d), dtype=torch.float64, device=raw_vecs.device)
    raw64 = raw_vecs.to(torch.float64)
    for j in range(k):
        v = raw64[j].clone()
        for prev in range(j):
            v = v - torch.dot(v, u[prev]) * u[prev]
        norm = torch.linalg.vector_norm(v)
        if float(norm) < 1e-12:
            raise ValueError(f"Degenerate steering direction at axis {j}")
        u[j] = v / norm
    eye = torch.eye(k, dtype=torch.float64, device=raw_vecs.device)
    ortho_err = float(torch.max(torch.abs(u @ u.T - eye)).item())
    return u, ortho_err


def compute_gated_coeffs(
    p: torch.Tensor,          # [N, K] float32
    alpha: torch.Tensor,      # [K] float32
    layer_gain: torch.Tensor, # [K] float32
    tau: torch.Tensor,        # [K] float32
    modes: torch.Tensor,      # [K] int32
) -> torch.Tensor:
    """Compute gated steering coefficients c_j for each token row and axis."""
    eff_alpha = (alpha * layer_gain).unsqueeze(0)  # [1, K]
    tau_b = tau.unsqueeze(0)
    modes_b = modes.unsqueeze(0)

    c = torch.zeros_like(p)
    m_suppress = modes_b == int(SteerAxisMode.CLAMPED_SUPPRESS)
    m_amplify = modes_b == int(SteerAxisMode.AMPLIFY)
    m_clamp_amp = modes_b == int(SteerAxisMode.CLAMPED_AMPLIFY)

    c = torch.where(m_suppress & (p > tau_b), -eff_alpha * p, c)
    c = torch.where(m_amplify, eff_alpha.expand_as(p), c)
    c = torch.where(m_clamp_amp & (p < tau_b), eff_alpha.expand_as(p), c)
    c = torch.where(eff_alpha == 0.0, torch.zeros_like(c), c)
    return c


class TelemetryRingBuffer:
    """Fixed-capacity ring buffer storing per-token, per-layer scalar projections p_{t,l,j}."""

    def __init__(
        self,
        capacity: int,
        num_layers: int,
        rank_k: int,
        device: torch.device | str = "cpu",
    ) -> None:
        self.capacity = capacity
        self.num_layers = num_layers
        self.rank_k = rank_k
        self.buffer = torch.zeros((capacity, num_layers, rank_k), dtype=torch.float32, device=device)
        self.cursor = 0

    def record(self, layer_idx: int, projections: torch.Tensor, token_offset: int | None = None) -> None:
        """Store [N, K] projections for `layer_idx` into the ring buffer."""
        n = projections.shape[0]
        base = self.cursor if token_offset is None else token_offset
        idx = (torch.arange(n, device=projections.device) + base) % self.capacity
        self.buffer[idx, layer_idx, :] = projections.detach().to(torch.float32)

    def advance(self, n_tokens: int = 1) -> None:
        self.cursor = (self.cursor + n_tokens) % self.capacity

    def reset(self) -> None:
        self.buffer.zero_()
        self.cursor = 0


@dataclass
class ClosedLoopTelemetryController:
    """Stateful closed-loop controller modulating per-axis alpha from telemetry trajectories.

    Monitors exponential moving average (EMA) of per-layer projections p_{t,l,j} across
    generation tokens and applies proportional + hysteresis control so steering activates
    only when behavioral drift (e.g., overthinking, false refusal, prompt injection)
    persists across tokens, preventing capability degradation on benign prompts.
    """

    rank_k: int
    base_alpha: list[float]
    min_alpha: list[float]
    max_alpha: list[float]
    trigger_hi: list[float]
    trigger_lo: list[float]
    ema_decay: float = 0.7
    kp: float = 0.5
    ema_state: list[float] = field(default_factory=list)
    active_flags: list[bool] = field(default_factory=list)
    current_alpha: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ema_state = [0.0] * self.rank_k
        self.active_flags = [False] * self.rank_k
        self.current_alpha = list(self.base_alpha)

    def reset(self) -> None:
        self.ema_state = [0.0] * self.rank_k
        self.active_flags = [False] * self.rank_k
        self.current_alpha = list(self.base_alpha)

    def step(self, layer_projections: torch.Tensor) -> list[float]:
        """Update controller from latest token projections (shape [K] or [L, K])."""
        proj = layer_projections.detach().to(torch.float32)
        if proj.ndim == 2:
            proj = proj.mean(dim=0)
        vals = proj.tolist()
        for j in range(self.rank_k):
            self.ema_state[j] = self.ema_decay * self.ema_state[j] + (1.0 - self.ema_decay) * vals[j]
            if not self.active_flags[j] and self.ema_state[j] > self.trigger_hi[j]:
                self.active_flags[j] = True
            elif self.active_flags[j] and self.ema_state[j] < self.trigger_lo[j]:
                self.active_flags[j] = False

            if self.active_flags[j]:
                overshoot = max(0.0, self.ema_state[j] - self.trigger_lo[j])
                target = self.base_alpha[j] + self.kp * overshoot
                self.current_alpha[j] = max(self.min_alpha[j], min(self.max_alpha[j], target))
            else:
                self.current_alpha[j] = self.min_alpha[j]
        return list(self.current_alpha)


# ============================================================================
# 1. Exact FP32 Two-Pass Reference Oracle
# ============================================================================
def unfused_steer_rmsnorm_ref(
    x: torch.Tensor,
    dx: torch.Tensor | None,
    gamma: torch.Tensor,
    U: torch.Tensor,
    cfg: SteerConfig,
    eps: float = 1e-6,
    gemma_norm_offset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 two-pass reference: returns (h_steered, norm_out, projections)."""
    orig_shape = x.shape
    d = orig_shape[-1]
    h = x.reshape(-1, d).to(torch.float32)
    if dx is not None:
        h = h + dx.reshape(-1, d).to(torch.float32)

    U32 = U.to(torch.float32)  # [K, d]
    p = h @ U32.T              # [N, K]
    c = compute_gated_coeffs(p, cfg.alpha, cfg.layer_gain, cfg.tau, cfg.modes)
    h_steered = h + c @ U32

    # Explicit second pass to compute ||h'||_2^2
    mean_sq = (h_steered * h_steered).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_sq + eps)
    g = gamma.to(torch.float32)
    if gemma_norm_offset:
        g = 1.0 + g
    norm_out = h_steered * inv_rms * g
    return h_steered.reshape(orig_shape), norm_out.reshape(orig_shape), p


# ============================================================================
# 2. Standard PyTorch Two-Pass Unfused Baseline (Models HF Forward Hooks)
# ============================================================================
def unfused_steer_rmsnorm_torch(
    x: torch.Tensor,
    dx: torch.Tensor | None,
    gamma: torch.Tensor,
    U: torch.Tensor,
    cfg: SteerConfig,
    eps: float = 1e-6,
    gemma_norm_offset: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standard two-pass PyTorch steering hook + separate RMSNorm pass."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    d = orig_shape[-1]

    # Pass 1: residual add, steering projection, write steered residual h'
    h = x.reshape(-1, d)
    if dx is not None:
        h = h + dx.reshape(-1, d)
    h_f32 = h.to(torch.float32)
    U_f32 = U.to(torch.float32)
    p = torch.matmul(h_f32, U_f32.T)
    c = compute_gated_coeffs(p, cfg.alpha, cfg.layer_gain, cfg.tau, cfg.modes)
    h_steered = (h_f32 + torch.matmul(c, U_f32)).to(orig_dtype)

    # Pass 2: separate RMSNorm reads h_steered back from memory
    hs_f32 = h_steered.to(torch.float32)
    inv_rms = torch.rsqrt(hs_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    g = gamma.to(torch.float32)
    if gemma_norm_offset:
        g = 1.0 + g
    norm_out = (hs_f32 * inv_rms * g).to(orig_dtype)
    return h_steered.reshape(orig_shape), norm_out.reshape(orig_shape), p


# ============================================================================
# 3. Single-Pass Algebraic Orthonormal PyTorch Op (CPU / CUDA / MPS / TPU-XLA)
# ============================================================================
def single_pass_steer_rmsnorm_torch(
    x: torch.Tensor,
    dx: torch.Tensor | None,
    gamma: torch.Tensor,
    U: torch.Tensor,
    cfg: SteerConfig,
    eps: float = 1e-6,
    gemma_norm_offset: bool = False,
    telemetry: TelemetryRingBuffer | None = None,
    layer_idx: int = 0,
    token_offset: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algebraic single-pass orthonormal steering + RMSNorm (portable across CPU/GPU/TPU-XLA).

    Avoids recomputing ||h'||_2^2 via the exact identity:
      ||h'||_2^2 = ||h||_2^2 + sum_j (2 c_j p_j + c_j^2).
    """
    orig_dtype = x.dtype
    orig_shape = x.shape
    d = orig_shape[-1]

    h = x.reshape(-1, d).to(torch.float32)
    if dx is not None:
        h = h + dx.reshape(-1, d).to(torch.float32)

    U_f32 = U.to(torch.float32)  # [K, d]
    # Avoid materializing a full [N, d] temporary tensor for h * h
    norm_sq = torch.linalg.vector_norm(h, dim=-1).square()  # [N]
    p = torch.matmul(h, U_f32.T)                            # [N, K]

    if telemetry is not None:
        telemetry.record(layer_idx, p, token_offset=token_offset)

    c = compute_gated_coeffs(p, cfg.alpha, cfg.layer_gain, cfg.tau, cfg.modes)
    delta_norm_sq = torch.sum(c * (2.0 * p + c), dim=-1)
    norm_sq_prime = torch.clamp(norm_sq + delta_norm_sq, min=0.0)
    inv_rms = torch.rsqrt(norm_sq_prime / float(d) + eps).unsqueeze(-1)

    # Fused addmm avoids allocating an intermediate [N, d] matrix for c @ U
    h_steered = torch.addmm(h, c, U_f32)
    g = gamma.to(torch.float32)
    if gemma_norm_offset:
        g = 1.0 + g
    norm_out = h_steered * inv_rms * g

    return h_steered.to(orig_dtype).reshape(orig_shape), norm_out.to(orig_dtype).reshape(orig_shape), p


# ============================================================================
# 4. True Single-HBM-Pass Triton GPU Kernel (Arbitrary d, Rank K, Gemma Norm)
# ============================================================================
if HAS_TRITON:  # pragma: no cover - executed on CUDA GPUs (T4/L4/A100/H100)

    @triton.jit
    def _fused_steer_rmsnorm_triton_kernel(
        X_ptr,
        DX_ptr,
        GAMMA_ptr,
        U_ptr,
        ALPHA_ptr,
        GAIN_ptr,
        TAU_ptr,
        MODE_ptr,
        H_OUT_ptr,
        NORM_OUT_ptr,
        TEL_ptr,
        stride_x,
        stride_dx,
        stride_u_k,
        stride_hout,
        stride_nout,
        stride_tel,
        D: tl.constexpr,
        RANK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        EPS: tl.constexpr,
        HAS_DX: tl.constexpr,
        GEMMA_OFFSET: tl.constexpr,
        LOG_TEL: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D

        # 1. Single HBM read of x (+ optional dx) into SRAM/registers
        h = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_DX:
            dx = tl.load(DX_ptr + row * stride_dx + offs, mask=mask, other=0.0).to(tl.float32)
            h = h + dx

        norm_sq = tl.sum(h * h, axis=0)
        delta_norm_sq = 0.0
        h_steered = h

        # 2. Orthonormal projections + gated coefficients + exact norm update in one pass
        for j in tl.static_range(0, RANK_K):
            u_j = tl.load(U_ptr + j * stride_u_k + offs, mask=mask, other=0.0).to(tl.float32)
            p_j = tl.sum(h * u_j, axis=0)

            if LOG_TEL:
                tl.store(TEL_ptr + row * stride_tel + j, p_j)

            alpha_j = tl.load(ALPHA_ptr + j)
            gain_j = tl.load(GAIN_ptr + j)
            tau_j = tl.load(TAU_ptr + j)
            mode_j = tl.load(MODE_ptr + j)
            eff_alpha = alpha_j * gain_j

            c_j = 0.0
            c_j = tl.where((mode_j == 1) & (p_j > tau_j), -eff_alpha * p_j, c_j)
            c_j = tl.where(mode_j == 2, eff_alpha, c_j)
            c_j = tl.where((mode_j == 3) & (p_j < tau_j), eff_alpha, c_j)
            c_j = tl.where(eff_alpha == 0.0, 0.0, c_j)

            delta_norm_sq += (2.0 * c_j * p_j) + (c_j * c_j)
            h_steered = h_steered + c_j * u_j

        # 3. Exact post-steering RMSNorm without re-reading h_steered from HBM
        norm_sq_prime = tl.maximum(0.0, norm_sq + delta_norm_sq)
        inv_rms = tl.rsqrt(norm_sq_prime / D + EPS)

        gamma = tl.load(GAMMA_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if GEMMA_OFFSET:
            gamma = 1.0 + gamma

        norm_out = h_steered * inv_rms * gamma

        tl.store(H_OUT_ptr + row * stride_hout + offs, h_steered, mask=mask)
        tl.store(NORM_OUT_ptr + row * stride_nout + offs, norm_out, mask=mask)


def fused_steer_rmsnorm_triton(
    x: torch.Tensor,
    dx: torch.Tensor | None,
    gamma: torch.Tensor,
    U: torch.Tensor,
    cfg: SteerConfig,
    eps: float = 1e-6,
    gemma_norm_offset: bool = False,
    telemetry: TelemetryRingBuffer | None = None,
    layer_idx: int = 0,
    token_offset: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch the single-pass Triton kernel on CUDA, falling back to single-pass PyTorch on CPU."""
    if not (HAS_TRITON and x.is_cuda):
        return single_pass_steer_rmsnorm_torch(
            x,
            dx,
            gamma,
            U,
            cfg,
            eps=eps,
            gemma_norm_offset=gemma_norm_offset,
            telemetry=telemetry,
            layer_idx=layer_idx,
            token_offset=token_offset,
        )

    orig_shape = x.shape
    d = orig_shape[-1]
    x_2d = x.reshape(-1, d).contiguous()
    n_rows = x_2d.shape[0]
    rank_k = U.shape[0]
    dx_2d = dx.reshape(-1, d).contiguous() if dx is not None else x_2d

    h_out = torch.empty_like(x_2d)
    norm_out = torch.empty_like(x_2d)
    p_out = torch.empty((n_rows, rank_k), dtype=torch.float32, device=x.device)

    block_d = triton.next_power_of_2(d)
    num_warps = 4 if block_d <= 2048 else (8 if block_d <= 4096 else 16)

    _fused_steer_rmsnorm_triton_kernel[(n_rows,)](
        x_2d,
        dx_2d,
        gamma.contiguous(),
        U.contiguous(),
        cfg.alpha.contiguous(),
        cfg.layer_gain.contiguous(),
        cfg.tau.contiguous(),
        cfg.modes.contiguous(),
        h_out,
        norm_out,
        p_out,
        x_2d.stride(0),
        dx_2d.stride(0),
        U.stride(0),
        h_out.stride(0),
        norm_out.stride(0),
        p_out.stride(0),
        D=d,
        RANK_K=rank_k,
        BLOCK_D=block_d,
        EPS=eps,
        HAS_DX=dx is not None,
        GEMMA_OFFSET=gemma_norm_offset,
        LOG_TEL=True,
        num_warps=num_warps,
    )

    if telemetry is not None:
        telemetry.record(layer_idx, p_out, token_offset=token_offset)

    return h_out.reshape(orig_shape), norm_out.reshape(orig_shape), p_out


def fused_steer_rmsnorm(
    x: torch.Tensor,
    dx: torch.Tensor | None,
    gamma: torch.Tensor,
    U: torch.Tensor,
    cfg: SteerConfig,
    eps: float = 1e-6,
    gemma_norm_offset: bool = False,
    telemetry: TelemetryRingBuffer | None = None,
    layer_idx: int = 0,
    token_offset: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Auto-dispatch to Triton on CUDA or algebraic single-pass PyTorch on CPU/MPS/TPU-XLA."""
    return fused_steer_rmsnorm_triton(
        x,
        dx,
        gamma,
        U,
        cfg,
        eps=eps,
        gemma_norm_offset=gemma_norm_offset,
        telemetry=telemetry,
        layer_idx=layer_idx,
        token_offset=token_offset,
    )


# ============================================================================
# 5. Drop-In HuggingFace Module & Multi-Architecture Patcher
# ============================================================================
class SteeredRMSNorm(nn.Module):
    """Drop-in replacement for any HuggingFace residual-stream RMSNorm module.

    Supports standard RMSNorm (Qwen3.5, Qwen3, Qwen2.5, SmolLM3, Phi-4-mini, Llama-3)
    and Gemma-style `(1 + weight)` RMSNorm (Gemma 3, Gemma 4).
    """

    def __init__(
        self,
        weight: nn.Parameter,
        eps: float,
        U_layer: torch.Tensor,
        cfg: SteerConfig,
        layer_idx: int,
        gemma_norm_offset: bool = False,
        telemetry: TelemetryRingBuffer | None = None,
        controller: ClosedLoopTelemetryController | None = None,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.eps = float(eps)
        self.layer_idx = int(layer_idx)
        self.gemma_norm_offset = bool(gemma_norm_offset)
        self.register_buffer("U_layer", U_layer.detach().clone())
        self.cfg = cfg
        self.telemetry = telemetry
        self.controller = controller
        self.enabled = True

    def forward(self, hidden_states: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        if not self.enabled or self.U_layer.shape[0] == 0:
            h = hidden_states if residual is None else (hidden_states + residual)
            h_f32 = h.to(torch.float32)
            inv_rms = torch.rsqrt(h_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            g = self.weight.to(torch.float32)
            if self.gemma_norm_offset:
                g = 1.0 + g
            return (h_f32 * inv_rms * g).to(hidden_states.dtype)

        _, norm_out, proj = fused_steer_rmsnorm(
            hidden_states,
            residual,
            self.weight,
            self.U_layer,
            self.cfg,
            eps=self.eps,
            gemma_norm_offset=self.gemma_norm_offset,
            telemetry=self.telemetry,
            layer_idx=self.layer_idx,
        )
        if self.controller is not None:
            new_alpha = self.controller.step(proj[-1])
            self.cfg.alpha = torch.tensor(new_alpha, dtype=torch.float32, device=hidden_states.device)
        return norm_out


def _is_gemma_rmsnorm(module: nn.Module) -> bool:
    cls_name = module.__class__.__name__.lower()
    return "gemma" in cls_name and "rmsnorm" in cls_name


def _extract_eps(module: nn.Module, default_eps: float = 1e-6) -> float:
    for attr in ("variance_epsilon", "eps", "epsilon"):
        if hasattr(module, attr):
            return float(getattr(module, attr))
    return default_eps


def patch_model_rmsnorm(
    model: nn.Module,
    U_all_layers: torch.Tensor,       # [L, K, d]
    tau_all_layers: torch.Tensor,     # [L, K]
    gain_all_layers: torch.Tensor,    # [L, K]
    alpha: list[float],
    modes: list[int],
    target_attr: str = "input_layernorm",
    telemetry: TelemetryRingBuffer | None = None,
    controller: ClosedLoopTelemetryController | None = None,
) -> list[SteeredRMSNorm]:
    """Patch residual-stream RMSNorm modules across Qwen3.5, Gemma 4, SmolLM3, Phi-4, Llama-3.

    Automatically locates `model.layers` (text-only CausalLM) or `model.language_model.layers`
    (multimodal Qwen3.5 / Gemma 4 ConditionalGeneration) and NEVER touches per-head QK-Norms.
    """
    layers = None
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("layers",),
    ):
        obj: Any = model
        for part in path:
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            layers = obj
            break

    if layers is None:
        raise ValueError("Could not locate decoder layers on model (checked standard & multimodal paths).")

    patched: list[SteeredRMSNorm] = []
    for l_idx, layer in enumerate(layers):
        if l_idx >= U_all_layers.shape[0]:
            break
        orig_norm = getattr(layer, target_attr, None)
        if orig_norm is None or not hasattr(orig_norm, "weight"):
            continue
        dev = orig_norm.weight.device
        cfg = SteerConfig(
            alpha=torch.tensor(alpha, dtype=torch.float32, device=dev),
            modes=torch.tensor(modes, dtype=torch.int32, device=dev),
            tau=tau_all_layers[l_idx].to(dtype=torch.float32, device=dev),
            layer_gain=gain_all_layers[l_idx].to(dtype=torch.float32, device=dev),
        )
        wrapped = SteeredRMSNorm(
            weight=orig_norm.weight,
            eps=_extract_eps(orig_norm),
            U_layer=U_all_layers[l_idx].to(device=dev, dtype=orig_norm.weight.dtype),
            cfg=cfg,
            layer_idx=l_idx,
            gemma_norm_offset=_is_gemma_rmsnorm(orig_norm),
            telemetry=telemetry,
            controller=controller,
        )
        setattr(layer, target_attr, wrapped)
        patched.append(wrapped)

    return patched
