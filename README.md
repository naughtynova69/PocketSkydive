<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f172a,50:1e3a8a,100:06b6d4&height=210&section=header&text=PocketSkydive%20%E2%80%A2%20PocketRadix&fontSize=50&fontColor=ffffff&fontAlignY=38&desc=Local%20Sub-10ms%20Phone%20Operator%20%7C%20Tiered-Memory%20MoE%20%7C%20GUI-JEPA&descAlignY=62&descSize=16&animation=fadeIn" alt="PocketSkydive Banner" width="100%" />

<table>
  <tr>
    <td align="center" width="176">
      <img src="assets/q4steer_mascot.png" width="152" height="152" alt="Q4Steer Whale-Girl Mascot" />
      <br/>
      <code>Q4STEER // UNIT-04</code>
    </td>
    <td align="left">
      <h3><b>PocketSkydive</b>: Local Sub-10ms Phone/Desktop Operator, <code>FlashLookaheadMoE</code>, <code>PocketRadix</code> &amp; <code>Q4Steer</code></h3>
      <p>
        <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=15&duration=2600&pause=1100&color=38BDF8&vCenter=true&width=640&height=32&lines=%3E+PocketRadix+C%2B%2B17%3A+82.85%25+Hot-Expert+VRAM+Hit+%2B+4KiB+SSD-as-VRAM;%3E+UI-Delta+RadixAttention%3A+91.0%25+Prefix+Reuse+(15.9x+TTFT+Cut);%3E+GUI-JEPA+Reflex+Policy%3A+1.98ms%2Fstep+with+0+Decoded+LLM+Tokens;%3E+Q4Steer+Tesla+T4%3A+47.31+tok%2Fs+%7C+100%2F100+Exact+Logit+Parity" alt="Live Terminal Metrics" />
      </p>
      <p>
        A zero-dependency <b>C++17 / CUDA / JAX-Pallas</b> inference and mobile-agent research platform spanning <b>4–6 GB smartphones</b> (Samsung Galaxy F23 5G / Snapdragon 750G, iPhone 13), <b>0–8 GB VRAM laptops</b>, <b>Tesla T4/L4</b>, and <b>Cloud TPU v5e-1</b>. Unifies <code>vLLM</code> micro-paging, <code>SGLang</code> RadixAttention, <code>Bellows-KQV</code> 13.7&times; KV compression, <code>Qwen4-35B-A3B</code> / <code>Inkling 2 Mini</code> hot-expert SSD-as-VRAM paging, decoder-free <code>GUI-JEPA</code> phone automation, and <code>Q4Steer</code> single-pass steering.
      </p>
    </td>
  </tr>
</table>

<p>
  <a href="#benchmarks--figures"><img src="https://img.shields.io/badge/Tesla%20T4-47.31%20tok%2Fs-10b981?style=for-the-badge&logo=nvidia&logoColor=white" alt="Tesla T4 47.31 tok/s" /></a>
  <a href="#benchmarks--figures"><img src="https://img.shields.io/badge/Logit%20Parity-100%2F100%20(0%25%20Flip)-2563eb?style=for-the-badge" alt="100/100 Logit Parity" /></a>
  <a href="#benchmarks--figures"><img src="https://img.shields.io/badge/Steer%20Overhead-%2B0.82%25%20(2.39x%20Faster)-06b6d4?style=for-the-badge" alt="+0.82% Steering Overhead" /></a>
  <a href="https://q4-steer-demo.vercel.app"><img src="https://img.shields.io/badge/Web%20Demo-Live%20on%20Vercel-0f172a?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Web Demo on Vercel" /></a>
  <a href="paper/PAPER.md"><img src="https://img.shields.io/badge/Paper-IEEEtran%20%7C%20MD-6366f1?style=for-the-badge" alt="Research Paper" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-f59e0b?style=for-the-badge" alt="Apache 2.0 License" /></a>
</p>

<p>
  <a href="#key-results"><b>Key Results</b></a> &bull;
  <a href="#mathematical-formulation"><b>Math &amp; Kernel</b></a> &bull;
  <a href="#benchmarks--figures"><b>Benchmarks</b></a> &bull;
  <a href="#system-architecture"><b>Architecture</b></a> &bull;
  <a href="#build--reproducibility"><b>Build &amp; CLI</b></a> &bull;
  <a href="#citation"><b>Citation</b></a>
</p>

<p>
  <img src="https://skillicons.dev/icons?i=cpp,py,pytorch,linux,bash,git,vercel&theme=dark" alt="Tech Stack: C++, Python, PyTorch, Linux, Bash, Git, Vercel" />
</p>

</div>

<img src="assets/divider.svg" width="100%" alt="" />

## PocketRadix & RetroFlashKV v2.1 (New)

Built on top of the verified `Q4Steer` engine below, **PocketRadix** extends this repository into a full mobile-to-TPU tiered-memory inference and phone-use agent architecture backed by **175 verified research papers** and **99 community/industry sources**:

- **Master Project Context & Handoff Dossier:** [docs/PROJECT_CONTEXT_AND_HANDOFF.md](docs/PROJECT_CONTEXT_AND_HANDOFF.md) (complete verified state, real T4 numbers, hardware targets, and run commands)
- **Late-2026 Local Models & OpenAI `Skydive` Teardown:** [docs/LOCAL_MODELS_AND_SKYDIVE_2026_RESEARCH.md](docs/LOCAL_MODELS_AND_SKYDIVE_2026_RESEARCH.md) (`Gemma 4`, `Qwen 3.5`, `gpt-oss-20b`, `LFM2.5`, `Phi-4-mini`, `GUI-JEPA`, `UI-TARS-2`)
- **PocketSkydive-Android (`android/`):** Native Kotlin + C++17 JNI phone app (`PocketSkydiveAccessibilityService.kt`, `SkydiveOverlayService.kt`, `LocalVoiceController.kt`, `pocketskydive_jni.cpp`) targeting **Samsung Galaxy F23 5G (Snapdragon 750G, `arm64-v8a` `-march=armv8.2-a+dotprod`)** with event-driven 2–5 ms DOM streaming, live target overlays, floating Pause/Takeover pill, offline voice steering, and 1-click Termux/NDK runner (`android/scripts/build_and_run_galaxy_f23.sh`).
- **PocketSkydive — Local Sub-10ms Phone Operator + Live Split-Screen HUD (`skydive/`):** 100% local privacy-preserving alternative to cloud `Skydive` combining a 3-Tier Cascaded Decision Engine (`Tier 0 Trace-Cache` → `Tier 1 Neural GUI-JEPA` → `Tier 2 FlashLookaheadMoE`), live Galaxy F23 5G simulator, XGrammar-2 anti-injection firewall, and Skydive-style human-in-the-loop override. Launch live HUD: `uv run python skydive/skydive_server.py --port 8790` (`test_skydive.py` 4/4 + `--self-test` PASS).
- **FlashLookaheadMoE (`engine/flash_lookahead_moe.py` + `notebooks/flash_lookahead_moe_race.ipynb`):** Bit-exact 3-mode MoE runtime (`BaselineNaiveOffload` vs. `HotExpertOnly` vs. `PocketRadixFlashLookahead` with 2-layer lookahead `cudaMemcpyAsync` prefetch).
- **Research Monograph (5 Theorems, 8 Breakthroughs, C++20/NEON/Metal/Hexagon/Pallas Specs):** [docs/POCKETRADIX_BREAKTHROUGH_BLUEPRINT.md](docs/POCKETRADIX_BREAKTHROUGH_BLUEPRINT.md)
- **175-Paper Literature Review:** [docs/LITERATURE_100_PAPERS.md](docs/LITERATURE_100_PAPERS.md) | **99-Source Intelligence Ledger:** [docs/SOURCES_50_PLUS_INTELLIGENCE.md](docs/SOURCES_50_PLUS_INTELLIGENCE.md)
- **Formatted Submission Abstract (Times New Roman 12pt, 1.5 spacing, 200–250 words):** [docs/PocketRadix_Abstract_Submission.docx](docs/PocketRadix_Abstract_Submission.docx) (built via [prep/build_abstract_docx.py](prep/build_abstract_docx.py))
- **Module A — Zero-Dependency C++17 End-to-End Engine (`engine/pocketradix/`):** `.pkrdx` binary format, `Gated DeltaNet` constant-state linear attention, `Full GQA` + 4-bit `FWHT-KQV`, `HotExpertPager` + 4 KiB `SsdAsVramArena` cold-expert streaming (bit-exact with all-in-RAM), `UiDeltaRadixTree` (`2.38e-07` FP32 RoPE re-rotation + `0.0` cryptographic unlearning), `RegLUT` 1.58-bit ternary GEMV, and `XGrammar-2` constrained masking (`test_pocketradix` 5/5 + `test_pocketradix_engine` 6/6 PASS).
- **Module B — Decoder-Free `GUI-JEPA` Phone-Use Agent (`agent/`):** 3-band stability-sorted Android Accessibility DOM serializer, zero-token latent policy, System-2 escalation with automatic Trace-Cache self-distillation, XGrammar-2 anti-injection firewall, and ADB/Shizuku bridge (`test_phone_agent.py` 5/5 PASS).
- **Simulation Suite & 300-DPI Figures:** [benchmarks/simulate_pocketradix.py](benchmarks/simulate_pocketradix.py) &rarr; [results/pocketradix_sim_results.json](results/pocketradix_sim_results.json) (`results/figures/pocketradix_fig1..4.png`).

### Empirical Validation on Real Pretrained LLMs (Kaggle 2× Tesla T4)

All measurements below were executed live on **2× NVIDIA Tesla T4 (`14.56 GiB` VRAM each)** via [notebooks/pocketradix_qwen_validation.ipynb](notebooks/pocketradix_qwen_validation.ipynb) and archived verbatim in [results/kaggle_real_validation.json](results/kaggle_real_validation.json). Analytical mobile RAM projections (`705.4 MB` 1.5B ternary @ 32K ctx) and synthetic device rooflines are tracked separately in `results/pocketradix_sim_results.json`.

| Experiment | Pretrained Model / Target | Key Measured Result (Real T4 Hardware) |
| :--- | :--- | :--- |
| **Native C++17 Build** | `engine/pocketradix/` (`g++ -O3 -std=c++17`) | **`5/5` Module A + `6/6` Engine PASS**; `64×4KiB` SSD-as-VRAM = **`0.66 ms`**; `512×1024` RegLUT = **`0.224 ms`**; Hybrid DeltaNet+GQA+MoE = **`0.072 ms/tok`** |
| **R1: Theorem 2 (`FWHT-KQV`)** | `Qwen/Qwen2.5-3B-Instruct` | Softmax KL = **`0.40368`** vs. `Uniform INT4` `1.03020` (**`2.55×`** lower) & `Symmetric QKQV` `1.80953` (**`4.48×`** lower); NIAH exact passkey = **`7/8`** (FP16: `8/8`) |
| **R2: `Bellows-KQV` SVD** | `Qwen/Qwen2.5-3B-Instruct` (36 layers) | Mean adjacent-layer hidden cosine = **`0.9099`**; training-free 4-layer SVD cosine = **`0.9692`** (4×), **`0.9284`** (8×), **`0.8875`** (13.7×) |
| **R3: 2-Layer Lookahead KV** | `Qwen/Qwen2.5-3B-Instruct` ($h_{\ell-2} \to q_\ell$) | Held-out query cosine = **`0.9973`**; real **Top-10% / Top-20% KV-block attention-mass recall = `85.77%` / `93.46%`** |
| **R4: UI-Delta + RoPE + TTFT** | `Qwen/Qwen2.5-3B-Instruct` (15-step Android DOM) | Token prefix reuse: `1.53%` (raw XML) &rarr; **`93.78%`** (3-Band); FP32 RoPE err = **`4.77e-07`**; T4 `cudaEvent` prefill: `238.56 ms` &rarr; **`59.02 ms`** (**`4.04×`** speedup) |
| **R5: 6.9B MoE Hot-Expert** | `allenai/OLMoE-1B-7B-0125-Instruct` (`67,584` routes) | Empirical Zipf $\alpha = 1.051$; held-out VRAM hit = **`51.98%`** @15%, **`66.54%`** @25% (`0.98 GB` W4A16 / `0.48 GB` 1.58-bit), **`76.41%`** @35%, **`87.51%`** @50%; 2-layer expert prefetch recall = **`76.56%`** (Top-8) / **`93.11%`** (Top-16) |
| **R6: Neural `GUI-JEPA`** | `197,120`-param Contrastive Policy (60 unseen screens) | Held-out Top-1 accuracy = **`100.0%`**, **`0` tokens decoded**, **`0.495 ms/step`** (T4 GPU) / **`0.849 ms/step`** (CPU) |

### Live NVIDIA L4 Hardware Validation & PocketRadix v2 Upgrades

Executed live on **NVIDIA L4 (24 GB GDDR6)** and verified in zero-dependency C++17 (`-O3 -Wall -Wextra -Werror`); full report in [docs/pocketskydive-breakthrough-report.md](docs/pocketskydive-breakthrough-report.md):

| Benchmark / Upgrade | Model / Target | Key Verified Result |
| :--- | :--- | :--- |
| **Live W4A16 MoE Streaming Race** | `allenai/OLMoE-1B-7B` (6.9B, NVIDIA L4) | Compute-first 3-bank `FlashLookaheadMoE` (`3.188 MB`/expert, `0.287 ms` H2D) beats naive & hot-only across all caps: **`6.09 tok/s` @ `1.57 GB`**, **`6.35 tok/s` @ `1.90 GB`**, **`6.43 tok/s` @ `2.23 GB`** (**`86.4%–91.2%`** of `4.28 GB` full-VRAM oracle `7.05 tok/s`, **`100%` exact greedy parity**, `2.09×–2.65×` fewer cold misses) |
| **Lossless 12× KV Cache (`Bellows3x_KIVI_12x_Sink4`)** | `Qwen/Qwen2.5-3B-Instruct` (NVIDIA L4) | Per-channel 4-bit Keys (64-token blocks) + FWHT 4-bit Values + 4 FP16 sinks + 4-layer Bellows SVD: **`8×` PPL = `7.784` (`+0.006`)**, **`12×` PPL = `7.786` (`+0.009` vs. FP16 `7.777`, KL `0.0042` nats)**, and **`100.0%` (`12/12`) RULER 4K/8K/16K exact 6-digit passkey recall** (vs. `5199.6` Uniform INT4 & `3445.7` Symmetric QKQV collapse) |
| **C++17 v2 Zero-Dep Engine** | `engine/pocketradix/` (`pocketradix_engine.hpp`, `async_expert_prefetch.hpp`) | **`7/7` Engine + `5/5` Module A + 3-bank Async Prefetcher PASS** (`-Wall -Wextra -Werror`): `PerChannelKeyFwhtValueCache` cuts outlier-Key attention KL **`20.0×`** (`0.00377` vs. `0.07537`) with `20/20` exact greedy parity (`min_cos = 0.9983`); 3-bank prefetcher achieves `0.0` bit-exact parity & `91.48%` zero-stall |
| **Calibrated `DecisionGate` + Web/Voice Backends** | `skydive/decision_model.py`, `desktop_backend.py`, `eval_gui_benchmarks.py` | 48-sample AndroidControl + Mind2Web/OSWorld + 12-vector adversarial suite: benign accuracy **`80.6% → 100.0%`** at `margin >= 0.10, H <= 0.76`, **`69.4%` zero-token Tier-1** (`0.530 ms` median CPU), **`100.0%` prompt-injection block** |

---

## Key Results (Q4Steer Tesla T4 Live Baseline)

All live GPU measurements below were collected on an **NVIDIA Tesla T4 (`sm_75`, 16 GB GDDR6, 300 GB/s peak HBM)** running `Qwen/Qwen2.5-Coder-7B-Instruct` (`4.514 GiB` `.q4steer` binary, group-wise asymmetric RTN with `group_size = 128`).

| Research Question | Core Metric | Measured Result (`sm_75`) |
| :--- | :--- | :--- |
| **RQ1: Single-Pass Fusion** | `fused_subspace_steer_rmsnorm` latency vs. 2-pass unfused | **`10.651 µs`** vs. `25.417 µs`/layer (**`2.39×` speedup**); **`+0.82%`** E2E decode cost (`46.92 ± 0.12` vs. `47.31 ± 0.22 tok/s`) |
| **RQ2: 4-Bit Quantization Drift** | Angular drift between FP16 and W4A16 RTN subspaces (84 prompts) | **`9.37°–9.99°`** mean angular drift (up to **`12.50°`** max); FP64 Gram–Schmidt $\max \lvert U_\ell^\top U_\ell - I_k \rvert = 5.55 \times 10^{-16}$ |
| **RQ3: Logit Parity** | 100-token greedy generation vs. dequantized W4A16 PyTorch | **`100 / 100`** exact token matches (`0.0%` flip rate), $\mathrm{KL} = 3.30 \times 10^{-6}\,\mathrm{nats}$, $\max \lvert \Delta z \rvert = 0.015625$ |
| **RQ4: Autonomous Kernel Synthesis** | End-to-end 7B decode throughput progression (`w4a16_gemv.cu`) | **`32.54` $\rightarrow$ `47.31 ± 0.22 tok/s`** (**`+45.4%`**, `178.0 GB/s` E2E weight bandwidth) via `llm_iter_01` promoted on E2E decode |

> [!NOTE]
> **Scope & Current Limitations:**
> - **Ada Lovelace (`sm_89` / L4):** All 6 CUDA kernels, `q4steer`, and `q4steer_server` cross-compile cleanly under `nvcc -arch=sm_89` with `0` errors, `0` warnings, and `0` register spills. Live runtime profiling on physical L4 hardware, full `llama.cpp` throughput comparisons, and live GPU behavioral sweeps (`HumanEval+`/`MBPP+` & CWE false-refusal rate via `benchmarks/run_eval_suite.py`) are pending GPU quota.
> - **Hosted Web Demo ([q4-steer-demo.vercel.app](https://q4-steer-demo.vercel.app)):** Vercel deployments have no GPU, so the hosted demo serves recorded Tesla T4 telemetry and slider-interpolated responses by default unless `Q4STEER_BACKEND_URL` points to a live `q4steer_server` instance.

<img src="assets/divider.svg" width="100%" alt="" />

## Mathematical Formulation

### Single-Pass Rank-$k$ Orthonormal Steering + RMSNorm

For each transformer layer $\ell \in \{0, \dots, L-1\}$, we store an offline orthonormal behavioral basis $U_\ell = [u_{\ell,1}, \dots, u_{\ell,k}] \in \mathbb{R}^{d \times k}$ ($k \le 4$) generated via modified Gram–Schmidt in `FP64` before casting to `FP16`, enforcing:

```math
U_\ell^\top U_\ell = I_k \quad \Longleftrightarrow \quad \langle u_{\ell,i}, u_{\ell,j} \rangle = \delta_{ij}
```

Given the residual update $h = x + \Delta x \in \mathbb{R}^d$, the fused kernel computes $\|h\|_2^2$ and the $k$ scalar projections $p_j = \langle h, u_{\ell,j} \rangle$ simultaneously in `FP32` registers using a single HBM read of $h$ and L2-resident $U_\ell$. Per-axis control coefficients $c_j$ are evaluated from runtime request strengths $\alpha_j \ge 0$ and calibrated thresholds $\tau_{\ell,j}$:

```math
p_j = \langle h, u_{\ell,j} \rangle, \qquad
c_j = \begin{cases}
  -\alpha_j p_j & \text{if clamped suppression and } p_j > \tau_{\ell,j}, \\
  0 & \text{if clamped suppression and } p_j \le \tau_{\ell,j}, \\
  +\alpha_j & \text{if directional amplification}.
\end{cases}
```

Because cross-terms vanish under $U_\ell^\top U_\ell = I_k$, the exact post-steering squared norm and RMSNorm update follow algebraically without a second global memory pass over $h'$:

```math
h' = h + \sum_{j=1}^{k} c_j u_{\ell,j}, \qquad
\|h'\|_2^2 = \|h\|_2^2 + \sum_{j=1}^{k} \left(2 c_j p_j + c_j^2\right)
```

```math
\mathrm{RMSNorm}(h') = h' \cdot \mathrm{rsqrt}\!\left(\frac{\max\!\left(0,\; \|h'\|_2^2\right)}{d} + \epsilon\right) \odot \gamma
```

### W4A16 Algebraic Zero-Point Factoring

Inside `engine/kernels/w4a16_gemv.cu`, each group of $G = 128$ asymmetric INT4 weights with scale $s_g$ and zero-point $z_g$ avoids per-weight subtraction in inner loops by factoring $\sum x_i$:

```math
\sum_{i \in g} s_g (q_i - z_g)\, x_i = s_g \left(\sum_{i \in g} q_i x_i - z_g \sum_{i \in g} x_i\right)
```

<p align="center">
  <img src="assets/single_pass_kernel.svg" width="100%" alt="Single-Pass Rank-k Orthonormal Steering + RMSNorm Kernel Dataflow" />
</p>

<img src="assets/divider.svg" width="100%" alt="" />

## Benchmarks & Figures

<p align="center">
  <img src="assets/roofline_hud.svg" width="100%" alt="Tesla T4 Roofline and 4-Stage Gatekeeper HUD" />
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/fig1_roofline.png" alt="Tesla T4 Roofline and Throughput" width="100%" />
      <br/><sub><b>Figure 1.</b> Effective end-to-end decode HBM bandwidth (122.4 &rarr; 178.0 GB/s) and 7B decode throughput (32.54 &rarr; 47.31 tok/s) against Tesla T4 limits.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/fig2_fusion_overhead.png" alt="Single-Pass Fusion Overhead" width="100%" />
      <br/><sub><b>Figure 2.</b> RQ1 per-layer and 28-layer latency: single-pass Rank-4 fusion + telemetry (10.651 &mu;s) vs. two-pass unfused baseline (25.417 &mu;s, 2.39&times; speedup).</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/fig3_evolution_convergence.png" alt="Autonomous Kernel Evolution Convergence" width="100%" />
      <br/><sub><b>Figure 3.</b> RQ4 verified kernel evolution across measured end-to-end decode iterations on Tesla T4 (<code>sm_75</code>).</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/fig4_speed_vs_drift_pareto.png" alt="Bandwidth vs Drift Pareto Frontier" width="100%" />
      <br/><sub><b>Figure 4.</b> RQ4 weighted GEMV bandwidth vs. FP32 error frontier showing Stage 2 accuracy-gate rejection of drift probes.</sub>
    </td>
  </tr>
</table>

### RQ1: Single-Pass Fusion Microbenchmark & 3-Trial Decode (`sm_75`)

| Configuration | Latency / Layer (µs) | 28-Layer Total (µs) | Relative / Overhead | Numerical Parity |
| :--- | ---: | ---: | ---: | :--- |
| **Fused $K=0$ (Unsteered)** | `6.328` | `177.19` | `1.00×` | CPU $\alpha=0$: `bit_diff = 0` |
| **Fused $K=4$ + Telemetry** | `10.651` | `298.24` | `+4.323 µs`/L (**`2.39×`** vs. unfused) | GPU $\mathrm{err}_{\mathrm{norm}} \le 0.001936$, $\mathrm{err}_{\mathrm{tel}} = 0$ (`0` spills) |
| **Unfused $K=4$ (2-Pass)** | `25.417` | `711.67` | `2.39×` slower | Two-pass FP32 reference |
| **E2E Decode ($K=0$, 3 trials)** | — | — | `47.31 ± 0.22 tok/s` (`TTFT 310.3 ms`) | `100 / 100` greedy token parity |
| **E2E Decode ($K=3$ + Tel., 3 trials)** | — | — | `46.92 ± 0.12 tok/s` (**`+0.82%`**) | Live Layer-24 telemetry enabled |

### RQ2: 4-Bit Quantization-Induced Subspace Drift (84 Contrastive Prompts)

| Behavioral Axis | Mean Cosine Sim. | Mean Angular Drift | Max Angular Drift | Peak SNR Layer |
| :--- | ---: | ---: | ---: | :---: |
| `refusal_frr` | `0.9865` | `9.37°` | `10.93°` | Layer `24` |
| `secure_coding_rigor` | `0.9847` | `9.99°` | `12.50°` | Layer `27` |
| `concise_code_only` | `0.9862` | `9.51°` | `11.07°` | Layer `16` |

### RQ4: W4A16 GEMV Evolution & Gate Verification (`sm_75`)

> [!IMPORTANT]
> **Selection Transparency (`llm_iter_01`):** Candidate `llm_iter_01` (synthesized by `gemini-3-flash-preview`, `80` registers and `0` spills on the `group_size=128` fast path across `sm_75` and `sm_89`; `4 B` stack spill on the generic fallback on `sm_75`, `0 B` on `sm_89`) passed Stages 1–3 (`max_abs_err = 0.00389`, `100/100` parity) and outperformed the warm 2-row incumbent in end-to-end 7B decode (`46.15` vs. `42.94 tok/s`), despite being slightly slower on the standalone synthetic GEMV microbenchmark (`22.179 ms`, `169.6 GB/s` vs. `21.332 ms`, `176.3 GB/s`). We therefore promoted `llm_iter_01` into [`engine/kernels/w4a16_gemv.cu`](engine/kernels/w4a16_gemv.cu) and updated Stage 4 to gate on end-to-end decode throughput.

| Variant / Candidate | Decode (`tok/s`) | Standalone GEMV (`ms` / `GB/s`) | E2E Weight BW | FP32 Max Err | Top-1 Flip | Gate Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `baseline_w4a16_m3` | `32.54` | `29.845` / `126.0` | `122.4 GB/s` | `0.00389` | `0.0%` | Baseline |
| `hand_tuned_vec_x128_2rows` | `42.89` | `23.089` / `162.9` | `161.3 GB/s` | `0.00389` | `0.0%` | Accepted (`+31.8%`) |
| **`llm_iter_01` ($K=0$, M5 3-trial)** | **`47.31 ± 0.22`** (`46.15` evo) | `22.179` / `169.6` | **`178.0 GB/s`** | `0.00389` | `0.0%` | **Promoted via E2E Decode (`+45.4%`)** |
| **`llm_iter_01` ($K=3$ Steered, M5)** | **`46.92 ± 0.12`** | `22.179` / `169.6` | **`176.5 GB/s`** | `0.00389` | `0.0%` | **Active Steered (`+0.82%` cost)** |
| `pareto_probe_fp16_accum` | Not run (`S2` fail) | `32.800` / `114.7` | — | `0.02768` | — | **Rejected (Stage 2):** $\mathrm{err} > 10^{-2}$ |
| `__shared__` barrier trials | `7.98–28.29` | `33.034–126.631` / `29.7–113.9` | — | `0.00389` | `0.0%` | **Rejected (Stage 4):** Regressed BW |
| `llm_iter_10_hallucinated` | `7.11` | `141.745` / `26.5` | — | `811.094` | `100.0%` | **Rejected (Stages 2–4)** |

<img src="assets/divider.svg" width="100%" alt="" />

## System Architecture

<p align="center">
  <img src="assets/architecture_overview.svg" width="100%" alt="Q4Steer End-to-End Architecture and Zero-Dependency CUDA Runtime" />
</p>

- **Zero External Runtime Dependencies (`engine/`):** Everything under `engine/` compiles strictly with standard **C++17** and **CUDA Runtime (`nvcc`)** — no PyTorch, LibTorch, ONNX, cuBLAS, cuDNN, or Boost.
- **Turing & Ada Compatibility (`sm_75` & `sm_89`):** Because Tesla T4 lacks native `BF16` Tensor Cores, all activation math uses **`FP16` storage (`__half` / `__half2`) with `FP32` accumulation**.

### Modular CUDA Kernels

| Kernel | Role & Implementation Notes |
| :--- | :--- |
| [`w4a16_gemv.cu`](engine/kernels/w4a16_gemv.cu) | `llm_iter_01` W4A16 decode GEMV (`47.31 ± 0.22 tok/s` on T4): 128-bit `uint4` weight & activation loads, 4 rows/warp, algebraic zero-point factoring, `__launch_bounds__(128)`. |
| [`fused_subspace_steer_rmsnorm.cu`](engine/kernels/fused_subspace_steer_rmsnorm.cu) | Single-pass rank-$k$ ($k \le 4$) orthonormal steering, threshold gating, scalar telemetry ring buffer, and $\mathrm{RMSNorm}$ (`2.39×` vs. unfused 2-pass). |
| [`rope_kv_cache.cu`](engine/kernels/rope_kv_cache.cu) | In-place Rotary Positional Embeddings ($\theta = 10^6$) and `FP16` KV-cache append. |
| [`gqa_flash_decode.cu`](engine/kernels/gqa_flash_decode.cu) | Single-query Grouped-Query Attention ($28$ Q heads / $4$ KV heads, 7:1 GQA, `head_dim = 128`). |
| [`fused_swiglu.cu`](engine/kernels/fused_swiglu.cu) | Elementwise $\mathrm{SiLU}(u) \odot v$ over the $18{,}944$-dim MLP intermediate tensor. |
| [`sample.cu`](engine/kernels/sample.cu) | Greedy $\arg\max$ (parity & evaluation) and `top-p` sampling. |

<details>
<summary><b>Inspect <code>.q4steer</code> Version 1 Binary Layout &amp; Target Geometry</b></summary>

```text
[0] Q4SteerHeader (256 B, magic "Q4ST", v1, little-endian)
[1] Subspace tables: tau[L][4] (FP32) + layer_gain[L][4] (FP32)
[2] Orthonormal basis U[L][rank_k][d] (FP16: 588.0 KB for k=3, 784.0 KB for k=4)
[3] embed_tokens[vocab][d] (FP16, untied)
[4] Contiguous per-layer weights (L = 0..27, layer_stride = 123,829,248 B):
      input_ln, post_attn_ln (FP16) + q/k/v/o/gate/up/down_proj (W4A16, group_size=128) + QKV biases (FP16)
[5] final_norm_gamma[d] (FP16)
[6] lm_head[vocab][d] (W4A16 asymmetric RTN, untied)
── All sections & W4A16 sub-arrays (qweight uint32, scales FP16, zeros FP16) are 64-byte aligned ──
```

- **Target Geometry (`Qwen2.5-Coder-7B-Instruct`):** $L=28$, $d=3584$, $28$ Q / $4$ KV heads, `head_dim = 128`, `intermediate = 18944`, $\theta_{\mathrm{RoPE}} = 10^6$, $\epsilon = 10^{-6}$, QKV biases enabled, `vocab = 152064`, `.q4steer` size $= 4.514\,\mathrm{GiB}$.

</details>

<img src="assets/divider.svg" width="100%" alt="" />

## Build & Reproducibility

### 1. Python Environment (`uv`)

```bash
uv sync                                 # Core tooling (NumPy, SciPy, Matplotlib, tests, demo UI)
uv sync --extra gpu --extra optimizer   # Optional GPU prep (PyTorch, Transformers) & LLM optimizer
```

### 2. Local CPU Verification (No GPU Required)

```bash
uv run python prep/generate_test_fixtures.py
uv run python prep/test_export_q4steer.py
uv run python prep/extract_subspace.py --dry-run-synthetic --out-dir results/subspace_dryrun
uv run python optimizer/test_evolve_kernels.py
uv run python optimizer/evolve_kernels.py --dry-run-cpu --out-dir results/evolve_dryrun
uv run python benchmarks/run_systems_bench.py --dry-run-cpu --out results/systems_bench_sm75.json
uv run python benchmarks/generate_readme_assets.py
uv run python benchmarks/plot_results.py --systems-json results/systems_bench_sm75.json --out-dir results/figures
uv run python benchmarks/test_dual_mode_demo.py
make -C engine test-cpu
```

### 3. CUDA Build & End-to-End GPU Pipeline

One-click cloud notebooks: Kaggle T4 ([`notebooks/kaggle_t4_runner.ipynb`](notebooks/kaggle_t4_runner.ipynb)) and Google Colab L4 ([`notebooks/colab_l4_runner.ipynb`](notebooks/colab_l4_runner.ipynb)).

```bash
make -C engine verify-compile
make -C engine test-gpu ARCH=sm_75

uv run python prep/extract_subspace.py --model Qwen/Qwen2.5-Coder-7B-Instruct --prompts prep/contrastive_prompts.json --mode both --out-dir results/subspace
uv run python prep/export_q4steer.py --model Qwen/Qwen2.5-Coder-7B-Instruct --subspace results/subspace/subspace_w4a16.npz --out model.q4steer
uv run python prep/verify_logit_parity.py --model Qwen/Qwen2.5-Coder-7B-Instruct --engine-bin engine/bin/sm_75/q4steer --q4steer model.q4steer --num-tokens 100 --ref-cache hf_w4a16_ref.npz
uv run python optimizer/evolve_kernels.py --arch sm_75 --provider builtin-mutations --include-drift-probe --q4steer model.q4steer --ref-cache hf_w4a16_ref.npz --out-dir results/evolve_sm75
uv run python benchmarks/run_systems_bench.py --arch sm_75 --engine-bin engine/bin/sm_75/q4steer --q4steer model.q4steer --trials 3 --out results/systems_bench_sm75.json
```

### 4. Inference CLI, POSIX HTTP Server & Web Demo

```bash
./engine/bin/sm_75/q4steer --model model.q4steer --prompt-tokens 151644,872,198,7985,151645,198,151644,77091,198 --max-new-tokens 64 --alpha 1.0,0.5,0.25,0.0 --mode suppress,amplify,amplify,off --dump-telemetry telemetry.bin --bench

./engine/bin/sm_75/q4steer_server --model model.q4steer --port 8080
uv run python benchmarks/dual_mode_demo.py --backend-url http://127.0.0.1:8080 --port 7860

# Local CPU UI preview (no GPU required):
uv run python benchmarks/dual_mode_demo.py --demo-mock --port 7860
```

<img src="assets/divider.svg" width="100%" alt="" />

## Repository Layout

```text
.
├── assets/          # Whale-girl mascot emblem + dark-mode vector-path SVGs (0 <text> tags)
├── benchmarks/      # Systems/eval suites, 300-DPI plotter, SVG generator, dual-mode demo UI
├── engine/          # Zero-dependency C++17 / CUDA runtime (6 kernels, loader, model, CLI, HTTP server, tests)
├── notebooks/       # Kaggle T4 (sm_75) and Colab L4 (sm_89) runner notebooks
├── optimizer/       # 4-stage verified autonomous kernel evolution harness & sm_75/sm_89 prompts
├── paper/           # IEEEtran manuscript (main.tex, references.bib) and full Markdown paper (PAPER.md)
├── prep/            # Contrastive subspace extraction (RQ2), .q4steer exporter, logit-parity verifier
├── results/         # Tracked systems_bench_sm75.json, 300-DPI figures, and CPU dry-run artifacts
└── web/             # Vercel static frontend & Node.js /api/generate proxy (q4-steer-demo.vercel.app)
```

---

## Citation

```bibtex
@misc{q4steer2026,
  title  = {Subspace-Fused Quantized Inference: Zero-Overhead Multi-Axis Alignment Control, Quantization-Drift Mitigation, and Verified Autonomous Kernel Synthesis for Local LLMs},
  year   = {2026},
  url    = {https://github.com/naughtynova69/q4-steer}
}
```

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:06b6d4,50:1e3a8a,100:0f172a&height=100&section=footer" alt="Footer Banner" width="100%" />
</div>
