"""Drop-in single-pass orthonormal steering, RMSNorm, and closed-loop telemetry operators.

Supports modern 2025-2026 local LLM architectures including:
- Qwen3.5 (hybrid linear_attention + full_attention, d=2560/4096)
- Gemma 4 (Per-Layer Embeddings, sliding/global attention, (1 + gamma) RMSNorm, d=2560)
- SmolLM3 (hybrid RoPE/NoPE, d=2048)
- Phi-4-mini (dense GQA, d=3072)
- Qwen3 / Qwen2.5 / Llama-3 families
"""

from .fused_steer_rmsnorm import (
    ClosedLoopTelemetryController,
    MODEL_ARCHITECTURES_2026,
    SteerAxisMode,
    SteerConfig,
    SteeredRMSNorm,
    TelemetryRingBuffer,
    fused_steer_rmsnorm,
    fused_steer_rmsnorm_triton,
    orthonormalize_basis,
    patch_model_rmsnorm,
    single_pass_steer_rmsnorm_torch,
    unfused_steer_rmsnorm_ref,
    unfused_steer_rmsnorm_torch,
)

__all__ = [
    "ClosedLoopTelemetryController",
    "MODEL_ARCHITECTURES_2026",
    "SteerAxisMode",
    "SteerConfig",
    "SteeredRMSNorm",
    "TelemetryRingBuffer",
    "fused_steer_rmsnorm",
    "fused_steer_rmsnorm_triton",
    "orthonormalize_basis",
    "patch_model_rmsnorm",
    "single_pass_steer_rmsnorm_torch",
    "unfused_steer_rmsnorm_ref",
    "unfused_steer_rmsnorm_torch",
]
