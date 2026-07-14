> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](../docs/ai-mechanics.md) | [Context Window](../docs/context-window.md) | [Weak Model Strategies](../docs/weak-model-strategies.md) | [Replication Guide](../docs/replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** **Claims** | [Sources](SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# Claims Registry

Every verifiable claim in this documentation suite — cataloged, classified, and linked to verification sources.

## How to Read This File

**ID format:** `CATEGORY-NUMBER` (e.g., `ARCH-01`, `MEM-12`, `MATH-03`)

**Type codes:**

| Code | Meaning |
|------|---------|
| `FACT` | Mathematical identity, definition, or structural property true by construction |
| `EMPIRICAL` | Observed behavior from papers or benchmarks, with citation |
| `APPROX` | Order-of-magnitude estimate, rule of thumb, "roughly"/"typically" qualifier |
| `DESIGN` | Engineering choice made for this system, not a law of nature |
| `DERIVED` | Follows logically from other claims (parent claims cited) |

**Confidence levels:**

| Level | Meaning |
|-------|---------|
| `HIGH` | Directly verifiable from cited source, or mathematical tautology |
| `MEDIUM` | Approximate, varies by model/hardware/implementation, but in the right ballpark |
| `LOW` | Speculative, experience-based, or extrapolated from limited evidence |

**Source file abbreviations:** `ai-mech` = docs/ai-mechanics.md, `ctx-win` = docs/context-window.md, `weak` = docs/weak-model-strategies.md, `repl` = docs/replication-guide.md, `xfmr` = model-internals/transformer-architecture.md, `train` = model-internals/training.md, `math` = model-internals/the-math.md, `orch-arch` = orchestrator/architecture.md, `orch-eval` = orchestrator/evaluation.md, `orch-impl` = orchestrator/implementation.md, `proc` = PROCESS.md, `stack` = tools-and-architecture.md

**Verification IDs** reference [SOURCES.md](SOURCES.md). `UNVERIFIED` means no external source exists.

---

## 1. Architecture (~45 claims)

Claims about transformer structure: layers, heads, dimensions, block composition, residual connections, normalization, activation functions.

| ID | Claim | Type | Source | Verification | Confidence |
|----|-------|------|--------|--------------|------------|
| ARCH-01 | Transformer block: LayerNorm -> Multi-Head Attention -> LayerNorm -> FFN with residual connections (pre-norm order) | FACT | xfmr | [PRE-LN-2020] (pre-norm placement); [VASWANI-2017] §3.1 (two sub-layers + residuals; original paper uses post-norm) | HIGH |
| ARCH-02 | Pre-LN (LayerNorm before sublayers) is standard in modern transformers | EMPIRICAL | xfmr | [PRE-LN-2020] | HIGH |
| ARCH-03 | Large models have ~70B+ parameters, ~80 layers, ~64 attention heads | APPROX | xfmr | [LLAMA3-2024] Table 3 (70B: 80 layers, 64 heads); Anthropic has not published Claude's exact size | MEDIUM |
| ARCH-04 | Hidden dimension (d_model) typically 4096-8192 | APPROX | xfmr | [LLAMA2-2023] (4096 for 7B), [LLAMA3-2024] (8192 for 70B) | MEDIUM |
| ARCH-05 | Head dimension d_head = d_model / h, commonly 64-128 | FACT | xfmr, math | [VASWANI-2017] §3.2.2, [LLAMA2-2023] (128 for all sizes) | HIGH |
| ARCH-06 | FFN expands to ~4x hidden dimension, then contracts back | FACT | xfmr | [VASWANI-2017] §3.3 (d_ff = 2048, d_model = 512, ratio = 4) | HIGH |
| ARCH-07 | SwiGLU activation replaces ReLU/GeLU in modern models | EMPIRICAL | xfmr, train | [LLAMA2-2023] §2.2 | HIGH |
| ARCH-08 | RMSNorm replaces LayerNorm in Llama-family models | EMPIRICAL | xfmr, train | [LLAMA2-2023] §2.2 | HIGH |
| ARCH-09 | Grouped-Query Attention (GQA): fewer KV heads than query heads | FACT | xfmr, math | [LLAMA2-2023] Appendix A.2.1, §2.2 | HIGH |
| ARCH-10 | GQA reduces KV-cache size | DERIVED | xfmr | Derived from ARCH-09: fewer KV heads = fewer K/V vectors to cache | HIGH |
| ARCH-11 | Residual connections are additive: each sublayer output is summed into residual stream | FACT | xfmr | [VASWANI-2017] §3.1 | HIGH |
| ARCH-12 | Token embedding: lookup table E[token_id] -> R^d_model | FACT | xfmr, math | [VASWANI-2017] §3.4 | HIGH |
| ARCH-13 | Similar tokens (frequent in similar contexts) have similar vectors | EMPIRICAL | xfmr | General property of trained embeddings; no single canonical citation | MEDIUM |
| ARCH-14 | "def" in Python context: vector close to "function", far from dictionary "definition" | EMPIRICAL | xfmr | Illustrative; follows from ARCH-13 but specific example UNVERIFIED | LOW |
| ARCH-15 | Self-attention is permutation-invariant without position embeddings | FACT | xfmr | [VASWANI-2017] §3.5 (why positional encoding is needed) | HIGH |
| ARCH-16 | Sinusoidal position embeddings: fixed sin/cos functions of position | FACT | xfmr, math | [VASWANI-2017] §3.5, eq. 3-4 | HIGH |
| ARCH-17 | RoPE: rotation matrix applied to Q and K, encodes relative positions | FACT | xfmr, math | [ROPE-2021] | HIGH |
| ARCH-18 | RoPE dot-product depends on (s-t) not absolute positions: q_t^T R_{s-t} k_s | DERIVED | math | [ROPE-2021] §3.2, eq. 16 | HIGH |
| ARCH-19 | RoPE frequency basis: omega_m = 10000^(-2m/d_k) | FACT | math | [ROPE-2021] §3.2, eq. 15 | HIGH |
| ARCH-20 | Vocabulary size typically ~50k-200k tokens | APPROX | xfmr | [LLAMA3-2024] (128k vocab), varies by model family | MEDIUM |
| ARCH-21 | Output head: linear projection d_model -> vocabulary size, then softmax | FACT | xfmr, math | [VASWANI-2017] §3.4 | HIGH |
| ARCH-22 | Output head sometimes weight-tied with embedding matrix (E^T) | DESIGN | xfmr, math | Common practice; [VASWANI-2017] §3.4 used tied weights between embeddings and pre-softmax projection | MEDIUM |
| ARCH-23 | Causal mask: future tokens set to -inf before softmax | FACT | xfmr, math | [VASWANI-2017] §3.1 (masked self-attention) | HIGH |
| ARCH-24 | Attention heads empirically specialize: syntax, semantic, copy, induction heads | EMPIRICAL | xfmr, ai-mech | [INDUCTION-2022]; interpretability research on smaller models, messier at scale | MEDIUM |
| ARCH-25 | Induction heads: pattern A->B seen before, A appears again -> predict B | EMPIRICAL | xfmr | [INDUCTION-2022] | HIGH |
| ARCH-26 | Copy heads attend to prior substring and reproduce it (critical for StrReplace) | EMPIRICAL | xfmr, ai-mech | [INDUCTION-2022]; specific StrReplace application UNVERIFIED | MEDIUM |
| ARCH-27 | FFN stores factual knowledge and learned patterns | EMPIRICAL | xfmr | Probing/causal intervention research; no single canonical paper | MEDIUM |
| ARCH-28 | Attention = "what to look at", FFN = "what I know about it" | DESIGN | xfmr | Conceptual framing, not a formal claim | MEDIUM |
| ARCH-29 | Decoder-only architecture (no encoder) for modern chat models | EMPIRICAL | xfmr | [LLAMA2-2023], [LLAMA3-2024], [QWEN2-2024], [MISTRAL-2023] all decoder-only | HIGH |
| ARCH-30 | sqrt(d_k) scaling prevents softmax saturation and gradient vanishing | FACT | xfmr, math | [VASWANI-2017] §3.2.1 (explicit motivation) | HIGH |
| ARCH-31 | Multi-head: split into h heads, compute independently, concatenate, project with W_O | FACT | xfmr, math | [VASWANI-2017] §3.2.2 | HIGH |
| ARCH-32 | GQA replication factor: h_Q = r * h_KV for integer r | FACT | math | [LLAMA2-2023] Appendix A.2.1 | HIGH |
| ARCH-33 | SwiGLU has ~1.5x parameters per layer vs classical FFN at same d_ff | DERIVED | math | 3 * d_model * d_ff vs 2 * d_model * d_ff | HIGH |
| ARCH-34 | d_model=4096, d_ff=8192: ~67M FFN parameters per layer (classical) | DERIVED | math | 2 * 4096 * 8192 = 67,108,864 | HIGH |
| ARCH-35 | Each token passes through every layer sequentially | FACT | xfmr | [VASWANI-2017] architecture description | HIGH |
| ARCH-36 | Width grows representation richness; depth grows sequential computation steps | FACT | xfmr | Standard transformer analysis | HIGH |
| ARCH-37 | Residual stream: early-layer information available at layer 80 via skip connections | DERIVED | xfmr | Follows from ARCH-11; identity shortcut preserves information | HIGH |
| ARCH-38 | Decision accumulation: ~layer 20 encodes task class, ~layer 40 chosen tool, ~layer 80 specific arguments | APPROX | xfmr | Illustrative walkthrough; approximate layer ranges UNVERIFIED for specific models | LOW |
| ARCH-39 | In-context learning: activation-driven retrieval, not gradient descent at inference | EMPIRICAL | xfmr | [INDUCTION-2022] | MEDIUM |
| ARCH-40 | Model weights are frozen at inference time | FACT | ai-mech | Standard inference; no online weight updates | HIGH |
| ARCH-41 | Five-component architecture: Language Model, Tool Runtime, Tool Suite, Context Manager, Feedback Loop | DESIGN | repl | Architecture defined by this documentation | HIGH |
| ARCH-42 | System has 13 tools: Read, Write, StrReplace, Grep, Glob, SemanticSearch, Shell, Task, WebSearch, WebFetch, AskQuestion, TodoWrite, ReadLints | DESIGN | ai-mech | Tool set as specified in the documentation | HIGH |
| ARCH-43 | SemanticSearch: query embedded by separate embedding model, cosine similarity against pre-computed vectors | FACT | ai-mech | Standard RAG implementation | HIGH |
| ARCH-44 | Grep tool (ripgrep) searches by regex over plain text: no AST or symbol awareness; binary files skipped by default | FACT | repl | [RIPGREP] user guide / documented defaults | HIGH |
| ARCH-45 | vLLM-style serving stacks are GPU-primary (NVIDIA CUDA or AMD ROCm); experimental CPU support exists but is not comparable to llama.cpp for CPU inference | FACT | repl | [VLLM-2023]; replication-guide limitations; vLLM added ROCm in 2025 | MEDIUM |

## 2. Memory and Compute (~35 claims)

VRAM requirements, KV-cache sizes, attention scaling, context size effects, quantization.

| ID | Claim | Type | Source | Verification | Confidence |
|----|-------|------|--------|--------------|------------|
| MEM-01 | Dense self-attention scales O(N^2) in sequence length | FACT | ctx-win, math | [VASWANI-2017] §3.2 (QK^T matrix is N x N) | HIGH |
| MEM-02 | 128k vs 32k context: (128/32)^2 = 16x pairwise attention work | DERIVED | ctx-win | Direct from MEM-01: (4)^2 = 16 | HIGH |
| MEM-03 | Doubling context quadruples naive attention work | DERIVED | ctx-win | Direct from MEM-01 | HIGH |
| MEM-04 | KV-cache formula: n_layers * L * 2 * n_kv * d_head * bytes_per_element | DERIVED | ctx-win, math | Derivable from transformer architecture; each layer stores K and V | HIGH |
| MEM-05 | 70B-class model (80 layers, 8 KV heads, 128 dim, 128k context, FP16): ~40GB KV-cache | DERIVED | ctx-win | 80 * 131072 * 2 * 8 * 128 * 2 bytes = ~42.9 billion bytes ≈ 40GB | HIGH |
| MEM-06 | KV-cache is ON TOP of model weights in VRAM | FACT | ctx-win | Standard inference architecture | HIGH |
| MEM-07 | 24GB GPU may fit model weights but not 128k of KV-cache | APPROX | ctx-win | Follows from MEM-05 + model weight size; specific GPU UNVERIFIED | MEDIUM |
| MEM-08 | KV-cache quantization (FP8/INT8) divides footprint by ~2-4x vs FP16 | APPROX | ctx-win | [LLAMA-CPP] quantization tables; exact ratio depends on implementation | MEDIUM |
| MEM-09 | 7B Q4 model needs ~4GB VRAM per instance | APPROX | weak | [LLAMA-CPP] README benchmarks; varies by exact quantization and context | MEDIUM |
| MEM-10 | 5 parallel 7B Q4 instances need ~20GB VRAM | DERIVED | weak | 5 * MEM-09 = ~20GB (ignoring shared overhead) | MEDIUM |
| MEM-11 | Fits on single RTX 3090/4090 class GPU | APPROX | weak | RTX 3090: 24GB, RTX 4090: 24GB; MEM-10 fits with margin | MEDIUM |
| MEM-12 | Prefill (initial prompt) requires O(N^2) attention computation | FACT | xfmr, math | All-pairs attention computation for the initial prompt | HIGH |
| MEM-13 | Decode (each new token) with KV-cache: O(N) attention per token + O(1) FFN | FACT | xfmr, math | Only attend to cached KV + new position; FFN is per-token | HIGH |
| MEM-14 | KV-cache grows linearly with context length per layer | FACT | ctx-win, math | Each new token adds one K and one V vector per layer per KV-head | HIGH |
| MEM-15 | KV-cache: prior tokens' K and V do not change (weights fixed, prefix states fixed) | FACT | xfmr | Autoregressive property; no recomputation needed | HIGH |
| MEM-16 | 200 lines of code: often ~1,300-1,800 tokens | APPROX | ctx-win | Depends on language and style; rough estimate | MEDIUM |
| MEM-17 | System prompt: 800-1,500 tokens common in agent stacks | APPROX | ctx-win | Varies by implementation; order-of-magnitude estimate | MEDIUM |
| MEM-18 | ~4 characters per token for English-ish text on average | APPROX | ai-mech, ctx-win | Approximate; depends on tokenizer. ~0.75 words/token for English | MEDIUM |
| MEM-19 | ~0.75 words per token in English; code skews higher | APPROX | ctx-win | Depends on tokenizer and content type | MEDIUM |
| MEM-20 | 1-3B model: ~3-8 GB FP16 memory | APPROX | repl | [LLAMA-CPP] size tables; exact depends on architecture | MEDIUM |
| MEM-21 | 7-13B model: ~14-28 GB FP16 memory | APPROX | repl | [LLAMA-CPP] size tables | MEDIUM |
| MEM-22 | ~34B model: ~68+ GB FP16 memory | APPROX | repl | [LLAMA-CPP] size tables | MEDIUM |
| MEM-23 | 70B+ model: multi-GPU or aggressive quantization required | APPROX | repl | 70B * 2 bytes = 140GB FP16; exceeds single consumer GPU | MEDIUM |
| MEM-24 | Context window sizes: ~2k (GPT-3 published), 8k (GPT-4 class initial), 32k, 128k (Claude class), 200k, 1M+ (Gemini class) | APPROX | ctx-win | Publicly announced context sizes; approximate | MEDIUM |
| MEM-25 | Everything shares the same context budget: system + history + tools + output | FACT | ctx-win | Fundamental constraint of transformer context windows | HIGH |
| MEM-26 | Speculative decoding: 2-3x speedup when draft model aligns well with target | APPROX | math | [SPEC-DECODE-2023] reports 2-3x on tested configurations | MEDIUM |
| MEM-27 | Smaller quantizations (Q4_K_M etc.) speed up inference but increase malformed JSON and hallucination rates | EMPIRICAL | repl | Community benchmarks; UNVERIFIED systematic study | LOW |
| MEM-28 | Can add 10-40%+ overhead in real runtimes (KV-cache allocation) | APPROX | ctx-win | Implementation-dependent; order-of-magnitude estimate | MEDIUM |
| MEM-29 | Local stacks advertising 128k architectural support but defaulting to 4k-8k in practice | EMPIRICAL | ctx-win | Observed in Ollama/llama.cpp defaults; not a universal rule | MEDIUM |
| MEM-30 | 128k context: entire small codebase (~50 files, ~5000 lines) can fit | APPROX | ctx-win | ~5000 lines * ~15 tokens/line = ~75k tokens; rough estimate | MEDIUM |
| MEM-31 | PagedAttention stores KV-cache in non-contiguous blocks (virtual-memory-like) so variable-length sequences batch without huge contiguous pre-allocations | FACT | ctx-win | [VLLM-2023] | HIGH |
| MEM-32 | At 8k window: ~2,500 tokens for system + tool defs leaves ~5,700 for chat, files, and completion | APPROX | ctx-win | Worked budget example; exact packing varies | MEDIUM |
| MEM-33 | One large tool result (e.g. verbose log) can inject ~10k-50k tokens in a single turn | APPROX | repl, ctx-win | Engineering observation; depends on logging verbosity | MEDIUM |
| MEM-34 | 7B Q4 practical VRAM per concurrent slot: ~6-8 GB including moderate-context KV (not just ~4 GB weights) | APPROX | weak | [LLAMA-CPP] README / memory practice; complements MEM-09 | MEDIUM |
| MEM-35 | FlashAttention-class kernels reduce memory traffic but do not change asymptotic Theta(L^2) scaling of dense attention | FACT | ctx-win | Standard complexity analysis | MEDIUM |

## 3. Training (~36 claims)

Pre-training data, compute, SFT, RLHF, fine-tuning requirements, tokenizer training.

| ID | Claim | Type | Source | Verification | Confidence |
|----|-------|------|--------|--------------|------------|
| TRN-01 | Pre-training objective: predict next token (causal language modeling) | FACT | train | [VASWANI-2017] §3.4 (decoder output head); standard autoregressive LM objective | HIGH |
| TRN-02 | Pre-training data: trillions of tokens from internet, code, books, papers | APPROX | train | [LLAMA2-2023] (2T tokens), [LLAMA3-2024] (15T+ tokens) | MEDIUM |
| TRN-03 | 7B model: ~10^5 GPU-hours on A100-class hardware | EMPIRICAL | train | [LLAMA2-2023] Table 2 (184,320 GPU-hours for 7B) | HIGH |
| TRN-04 | 70B model: ~10^6 GPU-hours on A100-class hardware | EMPIRICAL | train | [LLAMA2-2023] Table 2 (1,720,320 GPU-hours for 70B) | HIGH |
| TRN-05 | Cloud GPU pricing: A100-class spot pricing has dropped significantly since 2023; rates vary by provider | APPROX | train | Market pricing; no specific figures cited to avoid staleness | MEDIUM |
| TRN-06 | SFT needs 10k-100k high-quality dialog examples | APPROX | train | [INSTRUCTGPT-2022] used ~13k demos; varies widely by task | MEDIUM |
| TRN-07 | SFT compute: 1-8 GPUs for hours to days | APPROX | train | Community practice; depends on model size and data | MEDIUM |
| TRN-08 | SFT trains with masked loss only on assistant tokens | DESIGN | train | Common practice in instruction tuning; not universal | HIGH |
| TRN-09 | RLHF: generate multiple responses, humans rank, train reward model, RL optimization | FACT | train | [INSTRUCTGPT-2022] methodology | HIGH |
| TRN-10 | Constitutional AI: model evaluates own outputs against written principles | FACT | train | [CAI-2022] | HIGH |
| TRN-11 | RLHF includes KL penalty to regularize toward SFT model | FACT | train | [INSTRUCTGPT-2022] §3.5 (RL / PPO) | HIGH |
| TRN-12 | BPE: start with bytes, iteratively merge most frequent adjacent pairs | FACT | train, math | [BPE-2016] | HIGH |
| TRN-13 | BPE merges form deterministic stack: encoding applies merges in learned order | FACT | train, math | [BPE-2016] algorithm specification | HIGH |
| TRN-14 | Vocabulary size tradeoff: 32k (more tokens per text) vs 100k (fewer tokens, more VRAM for embeddings) | APPROX | train | [SENTENCEPIECE-2018]; general tradeoff | MEDIUM |
| TRN-15 | LoRA: low-rank adapter matrices W' = W + BA, rank r often 8-128 | FACT | train | [LORA-2021] | HIGH |
| TRN-16 | LoRA/QLoRA dataset: 1k-10k high-quality examples for instruction tuning | APPROX | train | [QLORA-2023] (e.g. OASST1 ~9k examples); varies by domain | MEDIUM |
| TRN-17 | LoRA on 7B-13B: single 24GB GPU, hours not months | APPROX | train | [QLORA-2023] demonstrated 65B on single 48GB GPU | MEDIUM |
| TRN-18 | 70B fine-tuning: multi-GPU or heavy offload required | APPROX | train | VRAM exceeds single consumer GPU; [QLORA-2023] | MEDIUM |
| TRN-19 | LoRA adapters: tens to hundreds of MB vs full checkpoints 13GB+ | APPROX | train | [LORA-2021] (adapters ~1-10% of full model parameters) | MEDIUM |
| TRN-20 | LoRA has less catastrophic forgetting than full fine-tuning | EMPIRICAL | train | [LORA-2021], [QLORA-2023] comparisons | MEDIUM |
| TRN-21 | Tool-use training: ~500 examples per tool recommended | APPROX | train | Engineering estimate; UNVERIFIED systematic study | LOW |
| TRN-22 | 13 tools * ~500 examples = ~6,500 training dialogs | DERIVED | train | Direct multiplication of TRN-21 | LOW |
| TRN-23 | Prompt engineering (no training) works for 13B+ models, unreliable for weak ones | EMPIRICAL | train | Community experience; [QLORA-2023] shows smaller models need fine-tuning | LOW |
| TRN-24 | Pre-trained open weights (Llama, Qwen, etc.) are downloadable files | FACT | train | [LLAMA2-2023], [QWEN2-2024] release pages | HIGH |
| TRN-25 | Pre-training from scratch requires data center-scale GPU time (10^5-10^6 A100-hours per flagship model) | FACT | train | [LLAMA2-2023] Table 2 | HIGH |
| TRN-26 | Alignment can reduce raw capability on edge tasks or increase verbosity | EMPIRICAL | train | Known alignment tax; [INSTRUCTGPT-2022] acknowledges tradeoffs | MEDIUM |
| TRN-27 | DPO as alternative to PPO-based RLHF: simplified alignment training | FACT | train | [DPO-2023] | HIGH |
| TRN-28 | Small models forget constraints, hallucinate arguments, emit malformed JSON | EMPIRICAL | train | Community benchmarks; observed in practice | MEDIUM |
| TRN-29 | Mixing a random tokenizer with exported weights is invalid | FACT | train | Embedding layer is tokenizer-specific | HIGH |
| TRN-30 | Context window is measured in tokens, not characters or words | FACT | train | Fundamental transformer property | HIGH |
| TRN-31 | BPE vocabulary: |V| = |V_base| + M merges | FACT | math | Direct from BPE algorithm definition | HIGH |
| TRN-32 | BPE is lossless over the training alphabet | FACT | math | Merges are reversible; decode by expanding merge symbols | HIGH |
| TRN-33 | Few-shot prompting: 2-5 canonical examples in system prompt as shortcut for fine-tuning | DESIGN | repl | Common engineering practice | MEDIUM |
| TRN-34 | Schema-valid JSON rate as a fine-tuning evaluation metric | DESIGN | train | Practical recommendation | HIGH |
| TRN-35 | SentencePiece tokenizers fix vocabulary at training time; adding new vocab generally requires retraining | FACT | repl | [SENTENCEPIECE-2018] | HIGH |
| TRN-36 | CodeLlama-style models emphasize code-centric pretraining within the Llama family vs general chat variants | EMPIRICAL | repl | [LLAMA2-2023] (CodeLlama as code-specialized fork) | MEDIUM |

## 4. Mathematical Formulas (~45 claims)

Attention, softmax, cross-entropy, backpropagation, AdamW, BPE, RoPE, normalization.

| ID | Claim | Type | Source | Verification | Confidence |
|----|-------|------|--------|--------------|------------|
| MATH-01 | Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V | FACT | math, ai-mech | [VASWANI-2017] eq. 1 | HIGH |
| MATH-02 | Q = XW_Q, K = XW_K, V = XW_V (projection matrices) | FACT | math | [VASWANI-2017] §3.2.2 (per-head projections) | HIGH |
| MATH-03 | softmax(z)_i = exp(z_i) / sum_j(exp(z_j)) | FACT | math | Standard definition | HIGH |
| MATH-04 | MultiHead = Concat(head_1,...,head_h) * W_O | FACT | math, ai-mech | [VASWANI-2017] §3.2.2 | HIGH |
| MATH-05 | Causal masking: set S_ij = -inf for j > i before softmax | FACT | math | [VASWANI-2017] §3.2.3 (decoder self-attention masking) | HIGH |
| MATH-06 | FFN(x) = activation(xW_1 + b_1)W_2 + b_2 | FACT | math | [VASWANI-2017] eq. 2 | HIGH |
| MATH-07 | SwiGLU: FFN(x) = (silu(xW_gate) * xW_up) * W_down | FACT | math | [LLAMA2-2023] §2.2; Shazeer (2020) "GLU Variants" | HIGH |
| MATH-08 | silu(u) = u * sigmoid(u) = u / (1 + e^(-u)) | FACT | math | Standard SiLU/Swish definition | HIGH |
| MATH-09 | LayerNorm(x) = gamma * (x - mean) / sqrt(var + eps) + beta | FACT | math | Ba et al. (2016) "Layer Normalization" | HIGH |
| MATH-10 | RMSNorm(x) = gamma * x / sqrt(mean(x^2) + eps) | FACT | math | Zhang & Sennrich (2019); no beta term | HIGH |
| MATH-11 | Pre-norm: y = x + Sublayer(LayerNorm(x)) | FACT | math | [PRE-LN-2020] | HIGH |
| MATH-12 | Post-norm: y = LayerNorm(x + Sublayer(x)) | FACT | math | [VASWANI-2017] original formulation | HIGH |
| MATH-13 | Cross-entropy loss: L = -sum(y_true * log(y_pred)) | FACT | math | Standard information theory | HIGH |
| MATH-14 | Stable form: L_CE(logits, c) = -logit_c + log(sum(exp(logits))) | FACT | math | Log-sum-exp trick; standard implementation | HIGH |
| MATH-15 | Perplexity = exp(L) where L is avg negative log-prob per token | FACT | math | Standard definition | HIGH |
| MATH-16 | Cross-entropy + softmax gradient: dL/d_logit_v = p_hat_v - y_v | DERIVED | math | Standard derivation; [VASWANI-2017] implicitly | HIGH |
| MATH-17 | Softmax Jacobian: diag(s) - s*s^T | FACT | math | Standard calculus result | HIGH |
| MATH-18 | Attention gradients: dL/dQ = (1/sqrt(d_k)) * dL/dS * K | DERIVED | math | Chain rule through attention formula | HIGH |
| MATH-19 | Attention gradients: dL/dK = (1/sqrt(d_k)) * (dL/dS)^T * Q | DERIVED | math | Chain rule through attention formula | HIGH |
| MATH-20 | Attention gradients: dL/dV = A^T * dL/dO | DERIVED | math | Chain rule through attention formula | HIGH |
| MATH-21 | Residual gradient: dL/dx = dL/dy + dL/dy * dF/dx (identity + sublayer) | DERIVED | math | Chain rule; identity path prevents vanishing gradients | HIGH |
| MATH-22 | Adam: m_t = beta_1 * m_{t-1} + (1-beta_1) * g_t | FACT | math | [ADAMW-2019]; Kingma & Ba (2014) | HIGH |
| MATH-23 | Adam: v_t = beta_2 * v_{t-1} + (1-beta_2) * g_t^2 | FACT | math | [ADAMW-2019] | HIGH |
| MATH-24 | Adam bias correction: m_hat = m_t / (1 - beta_1^t) | FACT | math | [ADAMW-2019] | HIGH |
| MATH-25 | Adam update: theta -= eta * m_hat / (sqrt(v_hat) + eps) | FACT | math | [ADAMW-2019] | HIGH |
| MATH-26 | AdamW: decoupled weight decay theta -= eta * (m_hat/(sqrt(v_hat)+eps) + lambda*theta) | FACT | math | [ADAMW-2019] Algorithm 2 (AdamW; decoupled decay) | HIGH |
| MATH-27 | Linear warmup: eta_t = eta_max * t / T_warm for t <= T_warm | FACT | math | Standard practice; [VASWANI-2017] §5.3 | HIGH |
| MATH-28 | Cosine decay after warmup | FACT | math | Loshchilov & Hutter (2016) "SGDR" | HIGH |
| MATH-29 | Gradient clipping: scale gradient if norm > threshold tau | FACT | math | Standard training practice | HIGH |
| MATH-30 | Gradient accumulation: B_large = S * B_micro; average gradients over S steps | FACT | math | Standard technique for simulating large batches | HIGH |
| MATH-31 | BPE pair selection: (a*, b*) = argmax count(a,b) | FACT | math | [BPE-2016] algorithm | HIGH |
| MATH-32 | BPE: replacements are greedy left-to-right | FACT | math | [BPE-2016] implementation detail | HIGH |
| MATH-33 | RoPE rotation matrix: 2x2 blocks with cos/sin for each dimension pair | FACT | math | [ROPE-2021] eq. 15 (block-diagonal form) | HIGH |
| MATH-34 | RoPE: block-diagonal orthogonal matrix R_t in R^(d_k x d_k) | FACT | math | [ROPE-2021] §3 | HIGH |
| MATH-35 | RoPE composition: R_t^T * R_s = R_{s-t} | DERIVED | math | Rotation matrices compose; [ROPE-2021] | HIGH |
| MATH-36 | Sinusoidal PE: PE_{t,2i} = sin(t / 10000^(2i/d_model)) | FACT | math | [VASWANI-2017] §3.5 | HIGH |
| MATH-37 | Sinusoidal PE: PE_{t,2i+1} = cos(t / 10000^(2i/d_model)) | FACT | math | [VASWANI-2017] §3.5 | HIGH |
| MATH-38 | QK^T entry magnitude grows like O(sqrt(d_k)); sqrt scaling prevents saturation | FACT | math | [VASWANI-2017] §3.2.1 footnote 4 | HIGH |
| MATH-39 | Quantization: q = round(x/s) + z, x ≈ s*(q-z) | FACT | math | Standard affine quantization formula; [GPTQ-2023] for PTQ context | HIGH |
| MATH-40 | Training loss averaged over all tokens in batch: L = 1/(BN) * sum | FACT | math | Standard language modeling loss | HIGH |
| MATH-41 | Residual path has Jacobian contribution I (identity) per layer | FACT | math | Direct from residual connection definition | HIGH |
| MATH-42 | Pre-norm tends to train more stably than post-norm | EMPIRICAL | math | [PRE-LN-2020] | MEDIUM |
| MATH-43 | GQA indexing: K/V expanded via floor((l-1)/r) | DERIVED | math | Standard GQA head grouping; [LLAMA2-2023] Appendix A.2.1 describes GQA | HIGH |
| MATH-44 | Majority vote k=3, p=0.75: P(correct majority) = 0.84375 | DERIVED | weak | Binomial sum; matches calibrated example | HIGH |
| MATH-45 | Majority vote k=5, p=0.78: P(correct majority) ≈ 0.926 | DERIVED | weak | Binomial sum; matches calibrated example | HIGH |

## 5. Performance and Quality (~35 claims)

Accuracy estimates, success rate math, quality ceilings, feedback loop impact.

| ID | Claim | Type | Source | Verification | Confidence |
|----|-------|------|--------|--------------|------------|
| PERF-01 | P(at least one success in N tries) = 1 - (1-p)^N | FACT | weak | Binomial probability; mathematical identity | HIGH |
| PERF-02 | p=0.4, N=5: success rate ~92.2% | DERIVED | weak | 1 - 0.6^5 = 1 - 0.07776 = 0.92224 | HIGH |
| PERF-03 | p=0.4, N=10: success rate ~99.4% | DERIVED | weak | 1 - 0.6^10 = 1 - 0.006047 = 0.993953 | HIGH |
| PERF-04 | Majority vote formula: P_maj(k,p) = sum_{i=floor(k/2)+1}^{k} C(k,i) p^i (1-p)^{k-i} | FACT | weak | Binomial distribution; mathematical identity | HIGH |
| PERF-05 | p=0.7, k=3: majority correct 78.4% | DERIVED | weak | C(3,2)*0.7^2*0.3 + C(3,3)*0.7^3 = 0.441 + 0.343 = 0.784 | HIGH |
| PERF-06 | p=0.7, k=5: majority correct ~83.7% | DERIVED | weak | Binomial sum; verified computation | HIGH |
| PERF-07 | Single-shot accuracy: ~80% task completion | APPROX | repl | Rough product-level estimate; UNVERIFIED systematic benchmark | LOW |
| PERF-08 | + linter feedback: ~90% | APPROX | repl | Rough estimate; UNVERIFIED systematic benchmark | LOW |
| PERF-09 | + test feedback: ~95% | APPROX | repl | Rough estimate; UNVERIFIED systematic benchmark | LOW |
| PERF-10 | + all feedback + user clarification: ~98% | APPROX | repl | Rough estimate; UNVERIFIED systematic benchmark | LOW |
| PERF-11 | Weak model with full pipeline: 80-90% of Claude-like usefulness on checked tasks | APPROX | weak | UNVERIFIED; experience-based estimate. No published benchmark | LOW |
| PERF-12 | Simple tasks (rename, add import): ~99% quality with best-of-3 | APPROX | weak | UNVERIFIED; follows from validators catching most errors | LOW |
| PERF-13 | Medium tasks (add function, fix bug): ~85-90% with full pipeline | APPROX | weak | UNVERIFIED; experience-based estimate | LOW |
| PERF-14 | Complex tasks (multi-file refactor): ~70-80% with everything | APPROX | weak | UNVERIFIED; experience-based estimate | LOW |
| PERF-15 | Architecture decisions: ~50-60% with techniques | APPROX | weak | UNVERIFIED; this is where model quality truly matters | LOW |
| PERF-16 | Iterative refinement: pass 1 ~60%, pass 2 ~75%, pass 3 ~85% | APPROX | weak | Illustrative; UNVERIFIED specific numbers | LOW |
| PERF-17 | Temperature 0: greedy decoding is deterministic; same input produces same output, reducing diversity | FACT | weak | Temperature 0 = greedy decoding = deterministic for fixed decoding settings | HIGH |
| PERF-18 | Total weak-LM calls per user message: roughly 25-40 | APPROX | weak | Depends on pipeline configuration; order-of-magnitude estimate | LOW |
| PERF-19 | Wall-clock with parallelism: 3-5x a strong model call | APPROX | weak | Depends on hardware and parallelism; UNVERIFIED | LOW |
| PERF-20 | Weak model 40% single-shot accuracy as motivating example | APPROX | weak | Illustrative; actual p varies by model and task | MEDIUM |
| PERF-21 | Error compounding across depth: 90% per step -> 0.9^k reliability | DERIVED | orch-arch | Standard independent event multiplication | HIGH |
| PERF-22 | Depth 4 at 90% per step: 0.9^4 ≈ 65.6% end-to-end | DERIVED | orch-arch | 0.9^4 = 0.6561 | HIGH |
| PERF-23 | Orchestration: ~3-5x more model calls than flat system | APPROX | orch-arch | Depends on task complexity and decomposition; estimate | MEDIUM |
| PERF-24 | Flat agent success drops below ~70% for complex tasks (when orchestration helps) | APPROX | orch-arch | UNVERIFIED threshold; engineering heuristic | LOW |
| PERF-25 | Verification is easier than generation for weak models | EMPIRICAL | weak | General observation from ML; classification < generation complexity | MEDIUM |
| PERF-26 | Weak models: better at checking correctness than producing correct output | EMPIRICAL | weak | Related to PERF-25; UNVERIFIED systematic comparison | MEDIUM |
| PERF-27 | Focused prompts outperform general prompts for weak models | EMPIRICAL | weak | Community experience; UNVERIFIED controlled study | MEDIUM |
| PERF-28 | High fluency correlates weakly with factual accuracy | EMPIRICAL | ai-mech | General observation; model can be confidently wrong | MEDIUM |
| PERF-29 | Best-of-N: N=3 simple, N=5 medium, N=10 complex (diminishing returns beyond 10) | DESIGN | weak | Engineering recommendation; UNVERIFIED optimal values | LOW |
| PERF-30 | Tree search branching factor b ≈ 3-5 | DESIGN | weak | Engineering recommendation | LOW |
| PERF-31 | Tree search: worst-case O(b^d) node expansions without pruning | DERIVED | weak | Standard tree complexity | HIGH |
| PERF-32 | AlphaCode: generate thousands of solutions, filter with tests, cluster survivors | EMPIRICAL | weak | [ALPHACODE-2022] methodology | HIGH |
| PERF-33 | 80% of Claude is still enormously useful | APPROX | weak | Subjective but defensible; UNVERIFIED quantification | LOW |
| PERF-34 | N parallel weak-LM samples: wall-clock ≈ max(T_g,i) + evaluation pipeline (vs N*T_g + N*T_e serially) | FACT | weak | Scheduling / parallelism identity | HIGH |
| PERF-35 | Tree search b branches, d depth, P workers: wall-clock ≈ O(b^d / P) * per-node eval before pruning | APPROX | weak | Standard parallel search accounting | MEDIUM |

## 6. Behavioral and Empirical (~35 claims)

Context position effects, tokenization patterns, model limitations, tool behavior.

| ID | Claim | Type | Source | Verification | Confidence |
|----|-------|------|--------|--------------|------------|
| BEH-01 | Lost in the middle: U-shaped attention utility (strong at start/end, weak in middle) | EMPIRICAL | ctx-win | [LOST-MIDDLE-2023] | HIGH |
| BEH-02 | Middle-placed instructions fail more often than start/end placement | EMPIRICAL | ctx-win | [LOST-MIDDLE-2023] | HIGH |
| BEH-03 | ~50k+ tokens: needle-in-haystack recall can dip | APPROX | ctx-win | [LOST-MIDDLE-2023] (U-shape position effects); ~50k threshold is model-dependent heuristic | LOW |
| BEH-04 | Autoregressive constraint: each token generated left-to-right, can't go back | FACT | ai-mech | Causal masking definition; fundamental to decoder transformers | HIGH |
| BEH-05 | Early misleading tokens are sticky (condition subsequent generation) | FACT | ai-mech | Autoregressive property: generated tokens become part of context | HIGH |
| BEH-06 | Model has no persistent memory between conversations | FACT | ai-mech | Standard inference; weights frozen, no state between sessions | HIGH |
| BEH-07 | No true understanding — pattern matching on tokens, not comprehension | EMPIRICAL | ai-mech | Philosophical claim; functionally accurate for engineering purposes | MEDIUM |
| BEH-08 | No reliable confidence estimation — generates confident text regardless of certainty | EMPIRICAL | ai-mech | Observed behavior; softmax probabilities not calibrated to truth | MEDIUM |
| BEH-09 | No self-awareness of errors until external feedback | EMPIRICAL | ai-mech | Model doesn't distinguish correct from incorrect without validators | MEDIUM |
| BEH-10 | No learning during conversation — weights don't change, context accumulates | FACT | ai-mech | Standard inference; no online weight updates in production | HIGH |
| BEH-11 | Before tool results, model may invent file paths (hallucination) | EMPIRICAL | ai-mech | Observed behavior; model predicts plausible paths | MEDIUM |
| BEH-12 | After Read/Glob results, attention copies real paths, reducing fabrication | EMPIRICAL | ai-mech | Copy mechanism reduces but doesn't eliminate hallucination | MEDIUM |
| BEH-13 | StrReplace requires exact old_string including whitespace | FACT | ai-mech | Tool specification; exact match required | HIGH |
| BEH-14 | CRLF vs LF mismatch can cause StrReplace failure | FACT | ai-mech | Exact string matching fails on invisible character differences | HIGH |
| BEH-15 | Planning IS generation that constrains future generation | FACT | ai-mech | Autoregressive property: "First, I'll..." tokens condition later output | HIGH |
| BEH-16 | Chain-of-thought tokens shift probability distributions for subsequent tokens | FACT | ai-mech | Reasoning tokens become context that conditions next-token prediction | HIGH |
| BEH-17 | Chain-of-thought can reason into wrong conclusions just as easily as right ones | FACT | ai-mech | No correctness guarantee; reasoning is still next-token prediction | HIGH |
| BEH-18 | At 4k-8k context, model "thrashes" — can't hold plan + code + conversation | EMPIRICAL | ctx-win | Observed behavior at small context sizes | MEDIUM |
| BEH-19 | 3-6 substantive turns before conversation amnesia (at small context) | APPROX | ctx-win | Depends on turn length and tool usage; rough estimate | LOW |
| BEH-20 | 32k-64k: 5-10 modest files fit alongside system + tools + chat | APPROX | ctx-win | Depends on file sizes and system prompt; order-of-magnitude | MEDIUM |
| BEH-21 | 32k-64k: 15-20 substantive turns remain coherent | APPROX | ctx-win | Depends on tool payload sizes; rough estimate | LOW |
| BEH-22 | Attention head families (syntax, semantic, copy, induction) are tendencies, not guarantees | EMPIRICAL | xfmr | [INDUCTION-2022]; large models are messier | MEDIUM |
| BEH-23 | In-context learning: model picks up patterns from examples in the prompt | EMPIRICAL | xfmr | [INDUCTION-2022]; demonstrated via induction head mechanism | HIGH |
| BEH-24 | Tools execute in a sandbox with configurable permissions | FACT | ai-mech | System-level implementation detail | HIGH |
| BEH-25 | Oversized tool outputs are truncated with explicit markers | FACT | ai-mech | System-level implementation detail | HIGH |
| BEH-26 | Subagent returns single aggregated result string to parent | FACT | ai-mech | Task tool specification | HIGH |
| BEH-27 | Subagent context is separate from parent context | FACT | ai-mech, orch-arch | Each agent gets its own context window | HIGH |
| BEH-28 | Dense Python can be more token-efficient than repetitive prose | APPROX | ai-mech | Depends on tokenizer; short keywords vs long words | MEDIUM |
| BEH-29 | RLHF-style tuning biases model toward valid tool syntax | EMPIRICAL | ai-mech | Training-dependent; true for tool-use-trained models | MEDIUM |
| BEH-30 | Online weight updates are uncommon in production assistants | EMPIRICAL | ai-mech | Current industry practice; may change | MEDIUM |
| BEH-31 | Context quality degrades around ~50k tokens in long contexts | APPROX | ctx-win | [LOST-MIDDLE-2023] (position/U-shape); ~50k threshold is model-dependent heuristic | LOW |
| BEH-32 | Asking a weak same-checkpoint model to rank its own N candidates often inherits the same blind spots as generation | EMPIRICAL | weak | [INSTRUCTGPT-2022] (preference/capacity limitations) | MEDIUM |
| BEH-33 | Best-of-N reroll gains assume near-independence; identical prompts + temperature 0 correlate errors across samples | EMPIRICAL | weak | Complements PERF-17; UNVERIFIED formal calibration | MEDIUM |
| BEH-34 | Ruff is a linter/formatter, not a substitute for gradual typing via mypy/pyright-class type checkers | FACT | repl | [RUFF] scope | HIGH |
| BEH-35 | sentence-transformers gives embeddings but not a built-in vector DB; production search needs an external index | FACT | repl | [SBERT] docs / ecosystem | HIGH |

## 7. Design Choices (~61 claims)

Engineering decisions made for this system: thresholds, protocols, configurations.

| ID | Claim | Type | Source | Verification | Confidence |
|----|-------|------|--------|--------------|------------|
| DES-01 | Orchestrator max_depth = 3 | DESIGN | orch-arch, orch-impl | Engineering choice; rationale in PERF-21/22 | HIGH |
| DES-02 | Sub-agent tool failures: one retry with error context; orchestrator may re-attempt delegated work up to 2 times before escalation | DESIGN | orch-arch | Engineering choice; §8.1 (tool retry) + §8.4 (orchestrator recovery) | HIGH |
| DES-03 | Sub-agent timeout: 120 seconds | DESIGN | orch-arch | Engineering choice for interactive UX | HIGH |
| DES-04 | Linter loop: max 3 iterations (edit -> lint -> fix) | DESIGN | repl | Engineering choice | HIGH |
| DES-05 | Test loop: max 3 iterations (implement -> test -> fix) | DESIGN | repl | Engineering choice | HIGH |
| DES-06 | Committee voting: K=3 orchestrator instances for plans | DESIGN | orch-arch | Engineering choice | HIGH |
| DES-07 | Orchestrator system prompt: aim ~2k tokens | DESIGN | orch-arch | Engineering budget allocation | HIGH |
| DES-08 | Sub-agent summaries capped at ~500 tokens | DESIGN | orch-arch | Engineering budget allocation | HIGH |
| DES-09 | Four sub-agent roles: planner, coder, reviewer, explorer | DESIGN | orch-arch | System design choice | HIGH |
| DES-10 | DEFAULT_MAX_ITERATIONS = 25 for agent loop | DESIGN | orch-impl | Code constant | HIGH |
| DES-11 | Ollama default host: http://127.0.0.1:11434 | FACT | orch-impl | [OLLAMA] default port | HIGH |
| DES-12 | CLI modes: plan, ask, agent, debug | DESIGN | orch-impl | System design choice | HIGH |
| DES-13 | Benchmark: 35 tasks across 4 tiers (10+10+10+5) | DESIGN | orch-eval | Evaluation design choice | HIGH |
| DES-14 | Benchmark: 3 runs per task per system | DESIGN | orch-eval | Statistical protocol | HIGH |
| DES-15 | Benchmark: report median across runs | DESIGN | orch-eval | Statistical protocol | HIGH |
| DES-16 | McNemar's test for paired binary outcomes, p < 0.05 | DESIGN | orch-eval | [MCNEMAR-1947]; standard statistical test | HIGH |
| DES-17 | Orchestrator worthwhile threshold: >=10 percentage points pass rate advantage | DESIGN | orch-eval | Engineering threshold | HIGH |
| DES-18 | Regression detection: >5pp drop vs trailing k=3 campaigns | DESIGN | orch-eval | Engineering threshold | HIGH |
| DES-19 | Temperature protocol: 0.7 for diversity, 0.1 for deterministic | DESIGN | orch-eval | Common practice | HIGH |
| DES-20 | Use orchestrator when task touches >3 files | DESIGN | orch-arch | Engineering heuristic | HIGH |
| DES-21 | Use orchestrator when task requires >5 logical steps | DESIGN | orch-arch | Engineering heuristic | HIGH |
| DES-22 | Context budget: system ~5k tokens, IDE ~1-3k, completion reserve ~8-16k | DESIGN | repl | Engineering allocation for 128k window | MEDIUM |
| DES-23 | Remaining for history: ~100-110k tokens (in 128k window) | DERIVED | repl | 128k - 5k - 3k - 16k ≈ 104k | MEDIUM |
| DES-24 | File read cap: 500 lines per read | DESIGN | repl | Engineering limit | HIGH |
| DES-25 | Shell command timeout: 120 seconds | DESIGN | repl | Engineering limit | HIGH |
| DES-26 | Grep timeout: 60 seconds | DESIGN | orch-impl | Code constant | HIGH |
| DES-27 | Shell default timeout: 30 seconds | DESIGN | orch-impl | Code constant | HIGH |
| DES-28 | Ruff linter timeout: 120 seconds | DESIGN | orch-impl | Code constant | HIGH |
| DES-29 | Pylint fallback timeout: 300 seconds | DESIGN | orch-impl | Code constant | HIGH |
| DES-30 | Benchmark subprocess timeout: 600 seconds | DESIGN | orch-impl | Code constant | HIGH |
| DES-31 | Glob results capped at 500 entries | DESIGN | repl | Engineering limit | HIGH |
| DES-32 | Semantic search chunks: 512-1024 tokens with overlap | DESIGN | repl | Engineering recommendation | MEDIUM |
| DES-33 | Keep first user message + latest N turns as context anchors | DESIGN | repl | Context trimming strategy | HIGH |
| DES-34 | Planner should produce 3-12 steps | DESIGN | orch-impl | Prompt guidance | HIGH |
| DES-35 | Role prompts: ~200-500 words each | DESIGN | orch-arch | Engineering allocation | MEDIUM |
| DES-36 | Total orchestrator implementation: ~680 lines of Python | APPROX | repl, orch-impl | Approximate; depends on exact implementation | MEDIUM |
| DES-37 | Example model: Qwen 2.5 7B Q4_K_M for benchmarking | DESIGN | orch-eval | Example choice | HIGH |
| DES-38 | Benchmark completeness metric: delivered_expected / total_expected | DERIVED | orch-eval | Simple ratio definition | HIGH |
| DES-39 | Tier 4 rubric scoring: 0-2 per criterion (absent/partial/full) | DESIGN | orch-eval | Evaluation protocol | HIGH |
| DES-40 | Tier 4 pass threshold: >=85% of maximum rubric score | DESIGN | orch-eval | Evaluation protocol | HIGH |
| DES-41 | 3 × 2 × 35 = 210 runs per benchmark campaign | DERIVED | orch-eval | 3 runs * 2 systems * 35 tasks | HIGH |
| DES-42 | TodoWrite as external memory for task tracking | DESIGN | ai-mech | System design choice | HIGH |
| DES-43 | StrReplace default: replace_all = false (single occurrence) | DESIGN | ai-mech | Tool configuration | HIGH |
| DES-44 | Spawn_agent required parameters: prompt, role | DESIGN | orch-impl | Tool schema | HIGH |
| DES-45 | Orchestrator does NOT write code itself — delegates to coder agents | DESIGN | orch-arch | Separation of concerns | HIGH |
| DES-46 | Retry sub-agent once with error context before reporting failure | DESIGN | orch-arch | Error handling protocol | HIGH |
| DES-47 | Re-plan cap: max 2 re-plan cycles before escalating to human | DESIGN | orch-arch | Engineering limit | HIGH |
| DES-48 | Sub-agent inner lint loop: <=3 iterations | DESIGN | orch-arch | Matches DES-04 | HIGH |
| DES-49 | Shell block_until_ms: 120000 (2 minutes) example | DESIGN | ai-mech | Tool configuration | HIGH |
| DES-50 | AskQuestion default: allow_multiple = false | DESIGN | ai-mech | Tool configuration | HIGH |
| DES-51 | Pre-decision context weights: open files = HIGH, recently viewed = MEDIUM, terminal state = high only for run/debug messages | DESIGN | proc | UNVERIFIED (behavioral spec) | HIGH |
| DES-52 | Clarification gate: one reading ⇒ proceed; 2-3 readings ⇒ ask if materially different; many readings ⇒ broad framing question | DESIGN | proc | UNVERIFIED | HIGH |
| DES-53 | Exploration depth: 1-3 known files ⇒ read directly; 4-10 ⇒ read key + skim; 10+ or unknown ⇒ explore subagent | DESIGN | proc | UNVERIFIED | HIGH |
| DES-54 | Include Mermaid diagram when >3 components interact; skip for simple flows | DESIGN | proc | UNVERIFIED | HIGH |
| DES-55 | Create tracked task list when >2 steps; keep exactly one task in_progress at a time | DESIGN | proc | UNVERIFIED | HIGH |
| DES-56 | Anti-premature-convergence: enumerate >=2-3 options with rejection reasons before locking a plan | DESIGN | proc | UNVERIFIED | HIGH |
| DES-57 | Project-wide convention claims require evidence from >=3 files; otherwise file-local fact | DESIGN | proc | UNVERIFIED | MEDIUM |
| DES-58 | If tone is exploratory and defaults are reasonable, don't gate on formal question UI; put choices in the plan | DESIGN | proc | UNVERIFIED | HIGH |
| DES-59 | Rolling external summaries should follow stable schema: Goal, Constraints, Decisions, OpenQuestions, NextActions | DESIGN | ctx-win | Pattern defined in documentation | HIGH |
| DES-60 | Prefer HTTP POST /api/generate for Ollama timing benchmarks; read eval_count, eval_duration, prompt_eval_duration fields | DESIGN | proc | [OLLAMA] API docs | MEDIUM |
| DES-61 | StrReplace old_string should include 3-5 context lines so the match is unique | DESIGN | repl | replication-guide tool template guidance | HIGH |

---

## 8. Stack & Tooling (~31 claims)

Claims about orchestration engines, inference servers, vector stores, workflow engines, and infrastructure from tools-and-architecture.md.

| ID | Claim | Type | Source | Verification | Confidence |
|----|-------|------|--------|--------------|------------|
| STACK-01 | UnifAI: Apache 2.0 license, ~40 GitHub stars, Red Hat community project | EMPIRICAL | stack | github.com/redhat-community-ai-tools/UnifAI | HIGH |
| STACK-02 | CrewAI: MIT license, 55K+ GitHub stars, backed by CrewAI Inc | EMPIRICAL | stack | github.com/crewAIInc/crewAI (55K stars Jul 2026) | HIGH |
| STACK-03 | LangGraph: MIT license, 37K+ GitHub stars, backed by LangChain | EMPIRICAL | stack | github.com/langchain-ai/langgraph (37K stars Jul 2026) | HIGH |
| STACK-04 | Dify: Apache 2.0 (modified; commercial SaaS restrictions), 148K+ stars, backed by Dify.AI | EMPIRICAL | stack | github.com/langgenius/dify (148K stars Jul 2026) | HIGH |
| STACK-05 | OpenHands: MIT (core); enterprise source-available, 80K+ stars, backed by All Hands AI | EMPIRICAL | stack | github.com/OpenHands/OpenHands (80K stars Jul 2026) | HIGH |
| STACK-06 | Synapse AI: AGPL-3.0, ~300 stars, independent | EMPIRICAL | stack | github.com/synapseorch-ai/synapse-ai (293 stars Jul 2026) | HIGH |
| STACK-07 | UnifAI uses Temporal for workflow durability | EMPIRICAL | stack | UnifAI documentation | HIGH |
| STACK-08 | UnifAI requires MongoDB, RabbitMQ, Qdrant; Temporal and Redis optional | EMPIRICAL | stack | UnifAI documentation (Redis for background streaming, Temporal for distributed execution) | HIGH |
| STACK-09 | UnifAI is pre-1.0 (early stage, no formal releases) | EMPIRICAL | stack | GitHub repo has no tagged releases; uses date-based versioning | HIGH |
| STACK-10 | CrewAI supports Ollama with `ollama/` prefix | EMPIRICAL | stack | CrewAI docs | HIGH |
| STACK-11 | LangGraph supports Ollama via `langchain-ollama` | EMPIRICAL | stack | PyPI: langchain-ollama | HIGH |
| STACK-12 | CrewAI has built-in UI (Crew Studio / AMP enterprise platform) | EMPIRICAL | stack | docs.crewai.com — Crew Studio and Agent Management Platform | HIGH |
| STACK-13 | LangGraph has no built-in UI (LangSmith optional) | EMPIRICAL | stack | LangGraph is a library; LangSmith is separate SaaS | HIGH |
| STACK-14 | OpenHands uses Docker sandbox for execution | EMPIRICAL | stack | OpenHands docs | HIGH |
| STACK-15 | Synapse AI has per-run cost caps | EMPIRICAL | stack | Feature documentation | MEDIUM |
| STACK-16 | Ollama: concurrent request batching (since v0.2.0), no tensor parallelism. Multiple models loadable via `OLLAMA_MAX_LOADED_MODELS` | EMPIRICAL | stack | github.com/ollama/ollama#10699; docs.ollama.com/faq | HIGH |
| STACK-17 | vLLM: requires GPU (NVIDIA CUDA or AMD ROCm), continuous batching, tensor parallelism, PagedAttention | EMPIRICAL | stack | [VLLM-2023]; vLLM added ROCm support | HIGH |
| STACK-18 | llama.cpp: includes `llama-server` (OpenAI-compatible API) built from source | EMPIRICAL | stack | github.com/ggml-org/llama.cpp/tree/master/tools/server | HIGH |
| STACK-19 | TGI: GPU required (NVIDIA CUDA, AMD ROCm, or Intel), tensor parallelism, speculative decoding. HF recommends vLLM/SGLang for new deployments | EMPIRICAL | stack | github.com/huggingface/text-generation-inference; TGI now in maintenance mode | HIGH |
| STACK-20 | Qdrant: Rust performance, payload filtering, hybrid search | EMPIRICAL | stack | qdrant.tech docs | HIGH |
| STACK-21 | pgvector: slower than dedicated engines at scale, limited filtering | EMPIRICAL | stack | Known performance characteristics | MEDIUM |
| STACK-22 | Chroma: not designed for production scale | EMPIRICAL | stack | Chroma docs; developer-focused, embedded | MEDIUM |
| STACK-23 | FAISS: no persistence by default, no payload filtering, library not a service | EMPIRICAL | stack | FAISS (Meta) is a library; no built-in persistence | HIGH |
| STACK-24 | Milvus: designed for clusters, heavy for single-machine | EMPIRICAL | stack | Milvus docs; distributed architecture | HIGH |
| STACK-25 | Temporal: used by Netflix, Uber, Stripe | EMPIRICAL | stack | temporal.io/use-cases | HIGH |
| STACK-26 | MongoDB: some versions require AVX CPU instructions | EMPIRICAL | stack | MongoDB 5.0+ requirements | HIGH |
| STACK-27 | SQLite: no concurrent writes, not suitable for multi-worker | FACT | stack | SQLite uses file-level locking; single-writer by design | HIGH |
| STACK-28 | 5-Layer Interaction Model: UI, Orchestration, LLM Inference, Tools, Infrastructure | DESIGN | stack | Original framework in this documentation | HIGH |
| STACK-29 | CPU-only recommendation: CrewAI or custom Python for minimal overhead | DESIGN | stack | Subjective recommendation | MEDIUM |
| STACK-30 | GPU/cloud recommendation: LangGraph for control, Synapse for features | DESIGN | stack | Subjective recommendation | MEDIUM |
| STACK-31 | Container pattern for agent safety: agent shell access scoped to container | DESIGN | stack | Standard containerization practice | HIGH |

---

## Unverifiable Claims

The following types of claims appear in the documentation but cannot be verified against external sources:

| Category | Example | Reason |
|----------|---------|--------|
| Claude's exact architecture | "~70B+ parameters, ~80 layers" | Anthropic has not published Claude's exact model card. Numbers are inferred from behavior and open-model analogies |
| Quality percentages | "80-90% of Claude quality" | No published benchmark compares weak-model orchestrator systems to Claude on coding tasks |
| Feedback loop accuracy gains | "80% -> 90% -> 95% -> 98%" | Informal product-level estimates; no controlled study published |
| Diminishing returns curve | "Simple: 99%, Medium: 85-90%, Complex: 70-80%, Architecture: 50-60%" | Experience-based estimates without published benchmark data |
| Layer-level walkthrough | "Layer 20: task class, Layer 40: tool choice, Layer 80: specifics" | Illustrative; specific layer assignments not validated for any particular model |
| Training data estimates | "~500 examples per tool for fine-tuning" | Engineering heuristic; optimal number depends on model, task, and data quality |

These claims are marked `UNVERIFIED` or `LOW` confidence in their respective sections. They represent engineering judgment, not established facts. Users should treat them as starting points for experimentation, not ground truth.

---

## Maintaining This Registry

When documentation is updated:
1. Check if new claims are introduced
2. Add them to the appropriate section with the next available ID
3. Classify type and confidence
4. Find a verification source if one exists
5. If no source exists, mark `UNVERIFIED` and note why
