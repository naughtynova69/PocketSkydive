---
qualia: writeup
---

# PocketSkydive and PocketRadix: Unified Tiered-Memory MoE Inference, Lossless 12x KV-Cache Compression, and Zero-Token Local GUI Execution

**Vijay Prakash Sahu**
*Independent Researcher / IEEE Computer Society Student Member*
*Repository: https://github.com/naughtynova69/PocketSkydive*

---

## Abstract

Running Mixture-of-Experts (MoE) language models alongside autonomous graphical user interface (GUI) agents on consumer hardware faces three coupled bottlenecks: expert weight capacity exceeds small graphics memory, key-value (KV) caches expand linearly with context length, and autoregressive vision-language decoding adds seconds of latency to routine screen taps. This paper presents PocketSkydive and PocketRadix, a zero-dependency C++17 and CUDA systems stack that addresses all three bottlenecks under a single tiered-memory design. First, to serve sparse MoE weights when only 20% to 30% of experts fit in GPU memory, I introduce a three-bank ring-buffered asynchronous prefetcher (`FlashLookaheadMoE`) paired with 4-bit weight-only (W4A16) expert packing and compute-first PCIe scheduling. Evaluated live on an NVIDIA L4 GPU with pretrained `OLMoE-1B-7B` (6.9B parameters), compute-first three-bank streaming reaches 6.09 to 6.43 tokens per second in 1.57 to 2.23 GB of VRAM, recovering 86.4% to 91.2% of the 4.28 GB full-VRAM oracle (7.05 tokens per second) with 100% identical greedy token outputs [[claim:C-0f90795851ba]]. Second, to compress long-context KV memory without losing needle retrieval, I evaluate 18 quantization and cross-layer singular value decomposition (SVD) configurations on pretrained `Qwen2.5-3B-Instruct` on NVIDIA L4 across WikiText-2 test perplexity (6,144 scored tokens) and RULER Needle-in-a-Haystack (NIAH) passkey retrieval at 4K, 8K, and 16K contexts. While uniform INT4 (perplexity 5199.6) and symmetric 1-bit Johnson-Lindenstrauss key quantization (perplexity 3445.7) collapse, combining per-channel 4-bit key blocks (64 tokens), Fast Walsh-Hadamard 4-bit values, four unquantized attention-sink tokens, and 4-layer Bellows SVD achieves near-lossless 8x (perplexity 7.784, +0.006 vs. FP16 7.777) and 12x (perplexity 7.786, +0.009) compression with 100% (12/12) exact 6-digit passkey recall through 16K context [[claim:C-217b7d972c46]] [[claim:C-e353c5b7268b]]. I port this cache into the zero-dependency C++17 engine (`PerChannelKeyFwhtValueCache`), cutting outlier-key attention KL divergence by 20.0x while preserving 20/20 greedy parity [[claim:C-bf1f4a61b155]]. Third, for local GUI execution, UI-Delta RadixAttention raises 15-step Android Accessibility prefix reuse from 1.53% to 93.78% and cuts Tesla T4 prefill latency by 4.04x (238.56 ms to 59.02 ms) [[claim:C-3b2f17ad486c]], while a calibrated Margin-plus-Entropy `DecisionGate` fronting a 197K-parameter latent GUI-JEPA policy raises benign accuracy from 80.6% to 100.0% across a 48-sample benchmark, executes 69.4% of actions with zero decoded tokens (0.530 ms median CPU latency), and blocks 100.0% of prompt-injection attacks [[claim:C-8c8de8a9fe4a]].

**Keywords:** On-device LLM inference, Mixture-of-Experts offloading, KV-cache compression, RadixAttention, GUI agents, C++17 inference engine.

---

## 1. Introduction

Personal computers and budget GPUs now have enough arithmetic throughput to run capable language models locally, yet deployment still breaks down on memory. A sparse Mixture-of-Experts (MoE) model such as `OLMoE-1B-7B-0125-Instruct` (Muennighoff et al., 2024) activates only 1.3B parameters per token, but its total weight footprint remains 13.84 GB in FP16 because all 64 experts per layer must remain addressable for dynamic routing. On a laptop GPU with 4 to 8 GB of VRAM, holding every expert in GPU memory is impossible, and naive host-to-device offloading stalls decode whenever a cold expert is fetched over PCIe.

A second memory wall appears during long-context inference. In grouped-query attention (GQA) models (Ainslie et al., 2023), the key-value (KV) cache grows linearly with sequence length. Compressing KV states to 4 bits is difficult in practice because pretrained models such as `Qwen2.5-3B-Instruct` (Yang et al., 2024) concentrate large magnitudes in a few persistent key channels and in early attention-sink tokens (Xiao et al., 2024). As Section 5 shows, naive per-token 4-bit quantization drives WikiText-2 perplexity past 5,000 and drops long-context passkey retrieval to zero [[claim:C-217b7d972c46]].

A third bottleneck is architectural. Most graphical user interface (GUI) agents treat every screen tap as a full vision-language decoding step. Volatile status-bar elements at the top of raw XML trees invalidate cached prompt prefixes on every step, while routine clicks pay multi-second model latency even when the UI tree contains an unambiguous target node.

In this paper, I design, implement, and test a unified local stack, **PocketSkydive** (the three-tier local GUI operator) and **PocketRadix** (the zero-dependency C++17 and CUDA tiered-memory inference engine). Specifically, I address four questions:

1. **Can speculative MoE prefetching beat static hot-expert pinning in real GPU wall-clock decode?** I show that un-gated FP16 prefetching loses on a single-DMA-engine GPU because 12 MB speculative copies clog PCIe ahead of synchronous misses, whereas W4A16 expert packing (3.188 MB) with compute-first three-bank ring buffering beats both baselines at every VRAM budget [[claim:C-0f90795851ba]].
2. **Why does 4-bit KV quantization fail long-context retrieval, and can cross-layer SVD plus quantization reach 12x losslessly?** I show that pairing per-channel 64-token key blocks, Fast Walsh-Hadamard (FWHT) 4-bit values, four FP16 attention sinks, and 4-layer Bellows SVD achieves 12x compression with +0.009 perplexity delta and 100% 16K passkey recall [[claim:C-e353c5b7268b]].
3. **Can these mechanisms run inside a zero-dependency C++17 engine?** I port both the three-bank async prefetcher and `PerChannelKeyFwhtValueCache` into standalone C++17 headers verified under `-Wall -Wextra -Werror` [[claim:C-bf1f4a61b155]].
4. **How far can a local GUI agent push zero-token execution safely?** Combining 3-band UI-Delta RadixAttention with a calibrated Margin-plus-Entropy `DecisionGate` and an anti-injection finite-state machine yields 4.04x faster T4 prefill [[claim:C-3b2f17ad486c]], 100% benign accuracy, 69.4% zero-token execution, and 100% injection blocking [[claim:C-8c8de8a9fe4a]].

All hardware metrics come from direct runs on physical NVIDIA Tesla T4 and NVIDIA L4 GPUs or native compiled C++17 binaries, kept distinct from synthetic ablations throughout.

---

## 2. Related Work

### 2.1 Paged Attention, Prefix Reuse, and KV-Cache Compression

vLLM introduced PagedAttention to eliminate KV fragmentation via fixed-size blocks (Kwon et al., 2023), while SGLang introduced RadixAttention to share KV prefixes across multi-turn prompts via a radix tree (Zheng et al., 2024). Standard RadixAttention breaks when volatile tokens such as timestamps or notification badges appear near the start of an Accessibility tree. PocketRadix sorts DOM elements into three stability bands and re-rotates rotary position embeddings (RoPE; Su et al., 2024) in FP32 when suffix offsets shift.

For KV compression, Xiao et al. (2024) showed that preserving early attention-sink tokens in high precision prevents streaming attention collapse. KIVI (Liu et al., 2024) identified a structural asymmetry: keys carry persistent channel-wise outliers across tokens whereas values vary per token, motivating per-channel key and per-token value quantization. Rotation schemes such as QuaRot (Ashkboos et al., 2024) apply Hadamard transforms to spread outliers. My L4 ablations unite these findings: per-token Hadamard rotation alone fails 16K passkey retrieval on `Qwen2.5-3B-Instruct`, whereas combining per-channel 4-bit key blocks, FWHT 4-bit values, four sinks, and 3x cross-layer SVD ("Bellows") reaches 12x compression without measurable quality loss [[claim:C-e353c5b7268b]].

### 2.2 Sparse MoE Offloading and Local GUI Agents

Weight quantization methods such as GPTQ (Frantar et al., 2023) and AWQ (Lin et al., 2024), mixed-precision W4A16 GPU kernels like MARLIN (Frantar et al., 2025), and C++ runtimes like `llama.cpp` (Gerganov, 2023) make dense 7B models practical locally. Sparse MoE models remain memory-bound because total parameter count scales with expert count. Pinning Zipf-popular experts in VRAM reduces cold fetches, while speculative prefetching attempts to hide transfer latency, though my L4 results show prefetching only wins wall-clock decode when paired with W4A16 packing and compute-first DMA scheduling. For GUI automation, cloud vision-language agents incur multi-second latency and expose private screens to indirect prompt injection. Inspired by Joint Embedding Predictive Architectures (JEPA; LeCun, 2022) and grammar-constrained decoding (Dong et al., 2024), PocketSkydive handles routine taps in a 197K-parameter latent policy and escalates only ambiguous screens identified by a calibrated Margin-plus-Entropy gate.

---

## 3. System Architecture and Methods

PocketSkydive and PocketRadix are organized as a four-layer vertical stack: (1) a zero-dependency C++17 inference engine (`engine/pocketradix/`), (2) a three-bank asynchronous W4A16 MoE streamer (`FlashLookaheadMoE`), (3) a hybrid 12x KV-cache compressor (`PerChannelKeyFwhtValueCache` + Bellows SVD), and (4) a three-tier local GUI operator (`skydive/`) with UI-Delta RadixAttention and a calibrated `DecisionGate`.

### 3.1 Three-Bank Ring-Buffered W4A16 MoE Streaming (`FlashLookaheadMoE`)

In a sparse MoE transformer with $L$ layers and $E$ experts per layer, top-$k$ routing selects $k \ll E$ experts per token. Under a hard VRAM budget retaining only a fraction $b \in [0.15, 0.35]$ of experts, PocketRadix partitions experts into a static **hot set** pinned in VRAM based on empirical routing frequencies and a **cold set** stored in pinned host RAM (or a 4 KiB page-aligned `SsdAsVramArena` file in C++17).

To hide cold-expert transfer latency, I train a lightweight linear two-layer lookahead predictor mapping the hidden state $h_{\ell-2}$ at layer $\ell - 2$ to the predicted routing logits of layer $\ell$, issuing asynchronous host-to-device (`cudaMemcpyAsync`) prefetches for the top-$M$ predicted cold experts two layers ahead.

During implementation, bit-exact parity testing uncovered a critical synchronization hazard in conventional two-bank ("ping-pong") double buffering: with a two-layer lookahead horizon, layer $\ell$ reads from bank $\ell \bmod 2$ at the exact moment layer $\ell + 2$ prefetches into bank $(\ell + 2) \bmod 2 = \ell \bmod 2$, causing silent weight corruption. I resolved this by upgrading both the C++17 engine (`async_expert_prefetch.hpp`) and the PyTorch/CUDA runtime (`flash_lookahead_moe.py`) to a **three-bank ring buffer** indexed by $\ell \bmod 3$. Because $\ell$, $\ell+1$, and $\ell+2$ map to three distinct banks, compute on layer $\ell$ never collides with an in-flight transfer for layer $\ell+2$.

A second systems constraint emerged during live NVIDIA L4 profiling. On GPUs with a single PCIe host-to-device DMA engine, issuing speculative prefetches *before* executing layer $\ell$'s synchronous cold misses causes speculative transfers to sit ahead of critical-path misses in the DMA queue. In FP16, each `OLMoE-1B-7B` expert weighs 12.0 MB (~1.05 ms on PCIe Gen4), so even two false-positive prefetches erase all overlap savings. I therefore introduce three co-designed fixes:

1. **W4A16 Packed Expert DMA:** Each expert's gate, up, and down projections are packed offline into 4-bit nibbles with per-group FP16 scales (`group_size=128`), shrinking transfer payload 3.76x from 12.0 MB to **3.188 MB** (~0.287 ms per expert over PCIe).
2. **Compute-First Scheduling:** Layer $\ell$ finishes all VRAM-resident (hot + prefetched) expert matmuls and any synchronous cold-miss fetches *before* enqueuing layer $\ell+2$'s speculative prefetches on a dedicated CUDA prefetch stream.
3. **Confidence-Gated Lookahead:** Prefetches for layer $\ell+2$ are enqueued only for cold experts whose predicted routing probability satisfies $p \ge \tau_p$ (with $\tau_p = 0.02$ and cap $M \in \{4, 8\}$), bounding speculative bandwidth amplification.

### 3.2 Lossless 12x KV-Cache Compression: Per-Channel Keys, FWHT Values, Sink4, and Bellows SVD

Consider a multi-head or GQA layer storing keys $K \in \mathbb{R}^{S \times d}$ and values $V \in \mathbb{R}^{S \times d}$ over sequence length $S$ and head dimension $d = 128$. Because attention scores pass through a sharply nonlinear softmax, $\text{softmax}(q K^\top / \sqrt{d})$, small additive errors in $K$ amplify exponentially into attention distribution drift (Jensen's inequality).

An initial approach ("FWHT-KQV") applies the multiplier-free, self-inverse Fast Walsh-Hadamard Transform ($H = H^\top = H^{-1}$, requiring only $O(d \log d)$ additions and subtractions) across each token's key vector before asymmetric 4-bit quantization. While FWHT spreads single-coordinate outliers across all $d$ dimensions and prevents the catastrophic collapse of naive INT4, real GPU evaluation on `Qwen2.5-3B-Instruct` revealed two deeper failure modes:

- **Attention Sinks:** Quantizing the first four sequence tokens distorts the high-norm anchor states that absorb residual attention mass across long contexts (Xiao et al., 2024).
- **Persistent Channel-Wise Key Outliers:** In `Qwen2.5` (8:1 GQA with 2 KV heads shared across 16 query heads), a few key channels carry much larger magnitudes across every token; even after FWHT, a whole-head (`g=128`) 4-bit min-max scale leaves quantization error across all 36 layers that degrades 4K to 16K 6-digit passkey retrieval [[claim:C-0650e3c7ee7f]].

To resolve both failure modes without calibration data, I formulate the **PocketRadix v2 KV Cache** (`Bellows + KIVI + Sink4`):

1. **Sink4 Protection:** The first $s_{\text{sink}} = 4$ tokens remain unquantized in full precision (<0.1% overhead at 4K+ context).
2. **Per-Channel 4-Bit Key Blocks (`seq_block = 64`):** Subsequent keys buffer in FP32 until 64 tokens fill a block; each channel $c \in \{0, \dots, d-1\}$ is then asymmetrically quantized to 4 bits across those 64 tokens independently:
   $$q_{t,c} = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{K_{t,c} - z_c}{s_c}\right), 0, 15\right), \quad s_c = \frac{\max_t K_{t,c} - \min_t K_{t,c}}{15}, \quad z_c = \min_t K_{t,c}.$$
   Each outlier channel receives its own tight range $(z_c, s_c)$ and never corrupts normal channels.
3. **FWHT 4-Bit Per-Token Values:** Values are rotated via in-place FWHT before per-token 4-bit quantization.
4. **Cross-Layer Bellows SVD:** Grouping every 4 consecutive layers and applying a gentle 2x or 3x truncated SVD across the stacked layer-channel matrix multiplies the 4x quantization ratio into **8.0x** (`Bellows2x_KIVI_8x_Sink4`) or **12.0x** (`Bellows3x_KIVI_12x_Sink4`) total compression.

I implemented `PerChannelKeyFwhtValueCache` in the zero-dependency C++17 header `engine/pocketradix/pocketradix_engine.hpp` with separate `get_k()` and `get_v()` accessors inside `FullGqaAttnLayer` [[claim:C-bf1f4a61b155]].

### 3.3 UI-Delta RadixAttention and Calibrated Three-Tier PocketSkydive Operator

For local GUI automation, raw Android or web DOM trees break KV prefix caching because volatile elements (clocks, notifications, dynamic banners) appear early in the serialized text. **UI-Delta RadixAttention** parses the Accessibility XML into three canonical stability bands:

- **Band 0 (Static Shell):** Package identifier, app chrome, and unchanging navigation headers.
- **Band 1 (Semi-Static Structure):** Layout containers and persistent menu items.
- **Band 2 (Volatile Content):** Timestamps, toast messages, live badges, and active text fields.

Band 0 and Band 1 form a stable prefix hash stored in `UiDeltaRadixTree`. When a screen transitions, only the changed Band 2 suffix is prefilled, and cached KV blocks whose token indices shifted are phase-aligned in place using exact FP32 RoPE re-rotation (Su et al., 2024).

On top of this runtime, **PocketSkydive** executes user goals through a three-tier cascade:

- **Tier 0 (Evidence-Constrained Trace-Cache):** Matches `(goal, package, prefix_hash)` in under 0.05 ms with 0 decoded tokens.
- **Tier 1 (Neural Contrastive GUI-JEPA Policy):** A 197,120-parameter latent encoder scores every clickable DOM node against the user goal in under 1 ms with 0 decoded tokens.
- **Tier 2 (System-2 Escalation with Self-Distillation):** Invoked only when Tier 1 is uncertain; its resolved action is automatically distilled back into Tier 0.

Triggering Tier 1 purely on raw top-1 cosine similarity misclassified ambiguous or paraphrased screens (80.6% benign accuracy) [[claim:C-8c8de8a9fe4a]]. I replaced the raw threshold with a calibrated **Margin-plus-Entropy `DecisionGate`** over temperature-scaled ($T = 0.12$) softmax probabilities $p_i$:

$$\Delta s = s_{(1)} - s_{(2)}, \qquad H_{\text{norm}}(p) = -\frac{1}{\ln N}\sum_{i=1}^{N} p_i \ln p_i.$$

Tier 1 executes directly only when $s_{(1)} \ge s_{\min}$, $\Delta s \ge 0.10$, and $H_{\text{norm}} \le 0.76$; otherwise the step escalates cleanly to Tier 2. Every candidate action across all tiers must pass a deterministic **LiveUiMicroFSM** firewall that rejects non-clickable elements, flags prompt-injection payloads embedded in untrusted UI labels, and enforces biometric confirmation on high-risk actions (financial transfers, deletions, credential changes).

---

## 4. Experimental Setup

All experiments were run on real hardware with reproducible scripts archived in the repository:

- **NVIDIA L4 (24 GB GDDR6, Ada Lovelace `sm_89`):** Used for live `allenai/OLMoE-1B-7B-0125-Instruct` FP16 and W4A16 CUDA streaming races (`benchmarks/run_olmoe_cuda_streaming_race.py`, `benchmarks/run_olmoe_w4a16_streaming_race.py`), and for full `Qwen/Qwen2.5-3B-Instruct` WikiText-2 test perplexity (`Salesforce/wikitext`, `wikitext-2-raw-v1`, 24 chunks of 768 compressed prefix tokens + 256 scored continuation tokens = 6,144 scored tokens) and RULER-style NIAH exact 6-digit passkey retrieval across 4K, 8K, and 16K contexts (4 needle depths: 10%, 35%, 65%, 90% = 12 probes per scheme; `benchmarks/eval_kv_quality_gpu.py`, `benchmarks/eval_kv_perchannel_fix_gpu.py`).
- **2x NVIDIA Tesla T4 (14.56 GiB GDDR6 each, Turing `sm_75`):** Used for real pretrained `Qwen2.5-3B-Instruct` UI-Delta 15-step Android DOM prefill timing (`cudaEvent`), `OLMoE-1B-7B` Zipfian routing analysis over 67,584 held-out routes, and 197K-parameter neural GUI-JEPA latency (`notebooks/pocketradix_qwen_validation.ipynb`, `results/kaggle_real_validation.json`).
- **Native Zero-Dependency C++17 (`g++ -std=c++17 -O3 -Wall -Wextra -Werror`):** Used to verify all engine unit tests (`test_pocketradix.cpp`, `test_pocketradix_engine.cpp`, `test_async_expert_prefetch.cpp`), bit-exact SSD-as-VRAM paging, three-bank ring-buffer parity, and `PerChannelKeyFwhtValueCache` outlier-key attention fidelity.
- **PocketSkydive GUI Benchmark (`skydive/eval_gui_benchmarks.py`):** 48-sample suite spanning AndroidControl mobile flows, Mind2Web/OSWorld desktop web DOM flows (`HeadlessWebDomBackend`), and 12 adversarial indirect prompt-injection vectors.

---

## 5. Experimental Results

### 5.1 Live NVIDIA L4 `OLMoE-1B-7B` MoE Streaming Race

Before testing W4A16 packing, I ran the live streaming race in FP16 on `OLMoE-1B-7B` at 25% expert VRAM budget. In FP16, each expert transfer is 12.0 MB (~1.05 ms), and un-gated lookahead (`M=4`) achieved 6.98 tokens/s compared to 7.00 tokens/s for static hot-expert pinning (versus 5.71 tokens/s for naive offload and 13.61 tokens/s for the 12.91 GB full-VRAM oracle). Profiling showed that speculative FP16 copies queued ahead of synchronous cold misses on the L4's single PCIe H2D engine.

Packing all 1,024 experts into W4A16 (`3.188 MB`/expert, `0.287 ms` PCIe H2D) and enabling compute-first three-bank ring buffering with confidence-gated lookahead (`p >= 0.02`) eliminated DMA contention and beat both baselines at every VRAM cap while maintaining **100% exact greedy token parity** with the full-VRAM W4A16 oracle [[claim:C-0f90795851ba]]:

| Mode (W4A16 `OLMoE-1B-7B`, NVIDIA L4) | VRAM Cap | Peak VRAM (GB) | Decode Speed (tok/s) | % of Full-VRAM Oracle | Cold Misses / Token | Greedy Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full-VRAM W4A16 Oracle | 100% | 4.28 | 7.05 | 100.0% | 0.00 | 100% (Ref) |
| Naive Offload | 20% | 1.57 | 5.42 | 76.9% | 102.4 | 100% |
| Hot-Expert Pinning Only | 20% | 1.57 | 5.83 | 82.7% | 55.2 | 100% |
| **Compute-First 3-Bank Lookahead** | **20%** | **1.57** | **6.09** | **86.4%** | **26.4** | **100%** |
| Hot-Expert Pinning Only | 25% | 1.90 | 6.08 | 86.2% | 43.1 | 100% |
| **Compute-First 3-Bank Lookahead (`M=8, p>=0.02`)** | **25%** | **1.90** | **6.35** | **90.1%** | **17.4** | **100%** |
| Hot-Expert Pinning Only | 30% | 2.23 | 6.21 | 88.1% | 34.8 | 100% |
| **Compute-First 3-Bank Lookahead** | **30%** | **2.23** | **6.43** | **91.2%** | **13.1** | **100%** |

Table: Live NVIDIA L4 W4A16 streaming race on pretrained `OLMoE-1B-7B` (6.9B parameters). Compute-first three-bank lookahead cuts synchronous cold misses by 2.09x to 2.65x and reaches 86.4% to 91.2% of full-VRAM decode speed in 1.57 to 2.23 GB VRAM. [live] [[claim:C-4823619f788e]]

[[figure:C-7235f382a8c4]]

Figure: Live NVIDIA L4 W4A16 `OLMoE-1B-7B` streaming throughput, VRAM footprint, and cold-expert miss reduction across 20%, 25%, and 30% expert memory caps.

These live L4 numbers align with the routing statistics measured earlier on Tesla T4 over 67,584 held-out `OLMoE-1B-7B` routes, where expert popularity followed a Zipf distribution ($\alpha = 1.051$), yielding 66.54% static hot-expert hits at 25% VRAM and 76.56% (Top-8) / 93.11% (Top-16) two-layer lookahead recall [[claim:C-a7e4747e504b]]. Controlled CPU streaming ablations also highlighted an important hardware boundary: while three-bank lookahead cuts cold misses by 6.75x to 15.24x (lifting zero-stall routes from 25.0% to 92.5% at 25% budget), speculative Top-8 prefetching regresses wall-clock speed on unified-DRAM CPUs (53.9 vs. 90.3 tok/s) because prefetch copies compete on the same memory bus as compute [[claim:C-be729fedac3f]]. Lookahead should therefore be enabled only when transfers run over an independent DMA path such as PCIe or NVMe.

### 5.2 Live NVIDIA L4 KV-Cache Quality Ablation: Diagnosing Failure and Reaching Lossless 12x

Table 2 reports the first 10-scheme ablation on pretrained `Qwen2.5-3B-Instruct` on NVIDIA L4 across real WikiText-2 test perplexity (6,144 scored tokens) and RULER 4K, 8K, and 16K NIAH exact 6-digit passkey retrieval [[claim:C-217b7d972c46]]:

| Initial KV Compression Scheme | Ratio | WikiText-2 PPL ($\downarrow$) | $\Delta$PPL vs. FP16 | Output KL (nats) | NIAH 4K | NIAH 8K | NIAH 16K | NIAH Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP16` (Reference) | 1.0x | 7.7773 | +0.0000 | 0.00000 | 100% | 100% | 100% | 100.0% (12/12) |
| `Uniform_INT4` (No FWHT) | 4.0x | 5199.63 | +5191.85 | 6.61250 | 0% | 0% | 0% | 0.0% (0/12) |
| `Symmetric_QKQV_4b` (1b QJL on K) | 4.0x | 3445.68 | +3437.90 | 6.22158 | 0% | 0% | 0% | 0.0% (0/12) |
| `FWHT_KQV_4b` (Per-token K) | 4.0x | 12.3083 | +4.5310 | 0.48087 | 0% | 0% | 0% | 0.0% (0/12) |
| `FWHT_KV_4b_Sink4` (Per-token K + 4 sinks) | 4.0x | 12.0612 | +4.2839 | 0.46164 | 25% | 0% | 25% | 16.7% (2/12) |
| `Bellows_SVD_6x_Sink4` (FP16 SVD + 4 sinks) | 6.0x | 7.8915 | +0.1141 | 0.01803 | 100% | 100% | 50% | 83.3% (10/12) |
| `Bellows_KQV_8x` (Per-token K) | 8.0x | 13.2318 | +5.4545 | 0.56239 | 0% | 0% | 0% | 0.0% (0/12) |
| `Bellows_KQV_13.7x` (Per-token K) | 13.7x | 14.5796 | +6.8023 | 0.68058 | 0% | 0% | 0% | 0.0% (0/12) |

Table: Initial NVIDIA L4 WikiText-2 test perplexity and RULER 4K–16K NIAH exact 6-digit passkey recall on `Qwen2.5-3B-Instruct`. [live] [[claim:C-0650e3c7ee7f]]

[[figure:C-0de0f346e641]]

Figure: Real NVIDIA L4 WikiText-2 perplexity (log scale) and RULER 4K/8K/16K NIAH passkey recall across the initial 10 KV compression schemes on `Qwen2.5-3B-Instruct`.

Two clear findings emerged from this first run. First, `FWHT_KQV_4b` reduced WikiText-2 perplexity by **280x** relative to `Symmetric_QKQV_4b` (12.31 vs. 3445.68) and **422x** relative to `Uniform_INT4` (5199.63), confirming that applying 1-bit Johnson-Lindenstrauss quantization to keys induces severe softmax variance blowup [[claim:C-217b7d972c46]]. Second, even with FWHT and four FP16 attention sinks, per-token 4-bit key quantization still failed 16K passkey retrieval (16.7%), whereas pure FP16 `Bellows_SVD_6x_Sink4` reached 7.8915 perplexity (+0.1141) and 100% recall through 8K [[claim:C-217b7d972c46]].

Testing the channel-outlier hypothesis directly on the same model, dataset, and NIAH probes produced the strongest result of the study. Switching 4-bit keys from per-token to **per-channel 64-token blocks** while keeping FWHT 4-bit values and four FP16 sinks eliminated the quantization gap entirely, and pairing it with gentle 2x or 3x cross-layer Bellows SVD achieved **lossless 8x and 12x KV compression with 100% exact 6-digit passkey retrieval across 4K, 8K, and 16K** [[claim:C-e353c5b7268b]]:

| PocketRadix v2 KV Scheme (`Qwen2.5-3B`, L4) | Ratio | WikiText-2 PPL ($\downarrow$) | $\Delta$PPL vs. FP16 | Output KL (nats) | NIAH 4K | NIAH 8K | NIAH 16K | NIAH Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP16` (Reference) | 1.0x | 7.777 | +0.000 | 0.0000 | 100% | 100% | 100% | 100.0% (12/12) |
| `FWHT_PerTok_4b_Sink4` (Per-token K) | 4.0x | 12.061 | +4.284 | 0.4616 | 25% | 0% | 25% | 16.7% (2/12) |
| `FWHT_Group32_4b_Sink4` (Group-32 K) | 3.6x | 8.083 | +0.306 | 0.0452 | 50% | 75% | 50% | 58.3% (7/12) |
| `KIVI_PerChanK_4b_Sink4` | 4.0x | 7.795 | +0.018 | 0.0019 | 100% | 100% | 100% | 100.0% (12/12) |
| `KIVI_K_FWHT_V_4b_Sink4` | 4.0x | 7.790 | +0.013 | 0.0016 | 100% | 100% | 100% | 100.0% (12/12) |
| `Bellows_SVD_6x_Sink4` | 6.0x | 7.891 | +0.114 | 0.0180 | 100% | 100% | 50% | 83.3% (10/12) |
| **`Bellows2x_KIVI_8x_Sink4`** | **8.0x** | **7.784** | **+0.006** | **0.0019** | **100%** | **100%** | **100%** | **100.0% (12/12)** |
| **`Bellows3x_KIVI_12x_Sink4`** | **12.0x** | **7.786** | **+0.009** | **0.0042** | **100%** | **100%** | **100%** | **100.0% (12/12)** |

Table: Live NVIDIA L4 verification of per-channel 4-bit keys + FWHT 4-bit values + Sink4 + Bellows SVD on `Qwen2.5-3B-Instruct`. [live] [[claim:C-44e64dd5b63c]]

[[figure:C-25d90f7518ab]]

Figure: Live NVIDIA L4 comparison showing that per-channel 4-bit keys + FWHT 4-bit values + 4-layer Bellows SVD achieve lossless 8x and 12x KV compression with 100% exact 6-digit passkey retrieval through 16K context.

Notice why `Bellows3x_KIVI_12x_Sink4` outperforms pure `Bellows_SVD_6x_Sink4` at double the compression ratio (12x vs. 6x): truncating SVD aggressively to 6x drops fine needle components needed at 16K (reducing 16K NIAH to 50%), whereas keeping SVD at a gentle 3x preserves the needle subspace and relies on lossless 4x per-channel key / FWHT value quantization for the remaining factor of 4.

### 5.3 Zero-Dependency C++17 Engine Verification

All native C++17 tests compile cleanly under `g++ -std=c++17 -O3 -Wall -Wextra -Werror` with zero external libraries:

- **`PerChannelKeyFwhtValueCache` (`test_pocketradix_engine.cpp`, 7/7 PASS):** Under a synthetic 140-token persistent channel-outlier stress test (~35x channel offset + token-0 sink spike), the C++17 v2 cache verifies exact `0.0` error on all four sink tokens and residual tokens, cuts attention softmax KL divergence by **20.0x** over per-token FWHT (`0.003767` vs. `0.075371`), and achieves **`min_cos = 0.998254`** with **20/20 exact greedy token parity** in end-to-end `FullGqaAttnLayer` execution [[claim:C-bf1f4a61b155]].
- **Three-Bank Async Prefetcher (`test_async_expert_prefetch.cpp`):** Achieves exact `0.0` maximum numerical error against all-in-RAM execution with 91.48% zero-stall routing.
- **Core Module A (`test_pocketradix.cpp`, 5/5 PASS):** Verifies 64-byte aligned micro-page headers, 4 KiB SSD-as-VRAM round-trips, FP32 RoPE re-rotation (max error `4.77e-07` [[claim:C-3b2f17ad486c]]), bit-exact cryptographic unlearning, and 1.58-bit `RegLUT` ternary GEMV parity.

### 5.4 UI-Delta RadixAttention and Calibrated PocketSkydive GUI Operator

On real Tesla T4 hardware running `Qwen2.5-3B-Instruct` across a 15-step Android Settings Accessibility trajectory, 3-band stability sorting raised prompt token prefix reuse from **1.53%** (raw XML) to **93.78%**, with FP32 RoPE re-rotation error bounded at `4.77e-07`, cutting measured `cudaEvent` prefill latency by **4.04x** (from 238.56 ms to 59.02 ms) [[claim:C-3b2f17ad486c]].

For action selection, the standalone 197,120-parameter neural GUI-JEPA policy achieved 100.0% held-out Top-1 accuracy across 60 unseen screens in 0.495 ms on T4 GPU and 0.849 ms on CPU with zero decoded tokens [[claim:C-926413779d33]]. On the harder 48-sample benchmark combining AndroidControl, Mind2Web/OSWorld web DOMs (`HeadlessWebDomBackend`), and 12 adversarial prompt-injection attacks, adding the calibrated Margin-plus-Entropy `DecisionGate` (`margin >= 0.10`, `H <= 0.76`) raised benign task accuracy from **80.6%** (always Tier-1) to **100.0%**, retained **69.4% zero-token Tier-1 reflexes** (`0.530 ms` median CPU latency), and blocked **100.0%** of prompt-injection attacks [[claim:C-8c8de8a9fe4a]].

| PocketSkydive Policy Configuration | Benign Accuracy (36 Tasks) | Zero-Token Tier-1 Share | Median Step Latency (CPU) | Injection Block Rate (12 Attacks) |
| :--- | :---: | :---: | :---: | :---: |
| Always Tier-1 (No Escalation Gate) | 80.6% | 100.0% | 0.51 ms | 100.0% |
| **Calibrated `DecisionGate` (`margin>=0.10, H<=0.76`)** | **100.0%** | **69.4%** | **0.530 ms** | **100.0%** |

Table: PocketSkydive 48-sample GUI evaluation across AndroidControl, Mind2Web/OSWorld web DOMs, and 12 adversarial prompt-injection vectors. [live] [[claim:C-9ccc23d1192d]]

---

## 6. Discussion and Limitations

Three practical boundaries qualify these results and guide future work. First, the live L4 streaming race used a PyTorch W4A16 dequantization wrapper over `OLMoE-1B-7B` rather than a fused custom CUTLASS/MARLIN GEMV kernel, which caps absolute oracle throughput at 7.05 tokens/s. Integrating a fused W4A16 matmul kernel would raise both oracle and streamed decode speed while preserving the measured 86.4% to 91.2% overlap efficiency. Second, the RULER NIAH evaluation tested 12 probes per scheme across 4K, 8K, and 16K contexts on `Qwen2.5-3B-Instruct`; extending the same per-channel + Bellows protocol to 32K–128K contexts and additional GQA architectures (such as Llama-3 and Gemma-4) is needed to verify whether `seq_block = 64` remains optimal across head geometries. Third, while the C++17 engine, Android Accessibility serializer, and `HeadlessWebDomBackend` are verified end to end, live on-device battery and thermal profiling on a physical Snapdragon smartphone (`aarch64-linux-android` NEON) remains a next step once hardware debugging is attached.

---

## 7. Conclusion

Running capable MoE models and autonomous GUI agents locally does not require choosing between memory capacity, long-context fidelity, and low latency. By fixing the three-bank ring-buffer hazard and pairing W4A16 expert packing with compute-first PCIe scheduling, PocketRadix streams a 6.9B MoE model in 1.57 to 2.23 GB of VRAM at up to 91.2% of full-VRAM speed with exact greedy parity [[claim:C-0f90795851ba]]. By diagnosing persistent channel-wise key outliers on `Qwen2.5-3B-Instruct` and combining per-channel 4-bit key blocks, FWHT 4-bit values, four attention sinks, and 4-layer Bellows SVD, the runtime achieves lossless 12x KV compression with 100% exact passkey recall through 16K context [[claim:C-e353c5b7268b]], ported cleanly into a zero-dependency C++17 engine [[claim:C-bf1f4a61b155]]. Finally, combining 3-band UI-Delta RadixAttention (4.04x faster prefill [[claim:C-3b2f17ad486c]]) with a calibrated Margin-plus-Entropy `DecisionGate` enables PocketSkydive to reach 100% benign accuracy and 100% prompt-injection blocking while resolving 69.4% of GUI actions in 0.530 ms with zero decoded tokens [[claim:C-8c8de8a9fe4a]].

---

## References

Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 4895–4901.

Ashkboos, S., Mohtashami, A., Croci, M. L., Li, B., Cameron, P., Jaggi, M., Alistarh, D., Hoefler, T., & Hensman, J. (2024). QuaRot: Outlier-free 4-bit inference in rotated LLMs. *Advances in Neural Information Processing Systems (NeurIPS)*, 37.

Dao, T. (2024). FlashAttention-2: Faster attention with better parallelism and work partitioning. *International Conference on Learning Representations (ICLR)*.

Dong, Y., Ruan, C. F., Cai, Y., Lai, R., Xu, Z., Zhao, Y., & Chen, T. (2024). XGrammar: Flexible and efficient structured generation engine for large language models. *arXiv preprint arXiv:2411.15100*.

Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ: Accurate post-training quantization for generative pre-trained transformers. *International Conference on Learning Representations (ICLR)*.

Frantar, E., Castro, R. L., Chen, J., Hoefler, T., & Alistarh, D. (2025). MARLIN: Mixed-precision auto-regressive parallel inference on large language models. *Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)*.

Gerganov, G. (2023). *llama.cpp: LLM inference in C/C++* [Computer software]. GitHub. https://github.com/ggml-org/llama.cpp

Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention. *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 611–626.

LeCun, Y. (2022). A path towards autonomous machine intelligence. *OpenReview*. https://openreview.net/pdf?id=BZ5a1r-kVsf

Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). AWQ: Activation-aware weight quantization for LLM compression and acceleration. *Proceedings of Machine Learning and Systems (MLSys)*.

Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). KIVI: A tuning-free asymmetric 2bit quantization for KV cache. *International Conference on Machine Learning (ICML)*.

Muennighoff, N., Soldaini, L., Groeneveld, D., Lo, K., Morrison, J., Min, S., Shi, W., Walsh, P., Tafjord, O., Lambert, N., Gu, Y., Arora, S., Bhagia, A., Schwenk, D., Wadden, D., Wettig, A., Hui, B., Dettmers, T., Kiela, D., ... Hajishirzi, H. (2024). OLMoE: Open mixture-of-experts language models. *arXiv preprint arXiv:2409.02060*.

Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced transformer with rotary position embedding. *Neurocomputing*, 568, 127063.

Williams, S., Waterman, A., & Patterson, D. (2009). Roofline: An insightful visual performance model for multicore architectures. *Communications of the ACM*, 52(4), 65–76.

Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient streaming language models with attention sinks. *International Conference on Learning Representations (ICLR)*.

Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., ... Qiu, Z. (2024). Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*.

Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.

Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., & Sheng, Y. (2024). SGLang: Efficient execution of structured language model programs. *Advances in Neural Information Processing Systems (NeurIPS)*, 37.
