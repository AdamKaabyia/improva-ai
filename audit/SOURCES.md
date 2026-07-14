> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](../docs/ai-mechanics.md) | [Context Window](../docs/context-window.md) | [Weak Model Strategies](../docs/weak-model-strategies.md) | [Replication Guide](../docs/replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](CLAIMS.md) | **Sources**
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# Verification Sources — Reference Library

Every external source referenced by [CLAIMS.md](CLAIMS.md). Each entry has a short ID (used in the claims tables), full citation, URL, and what it verifies in our documentation.

---

## Foundational Architecture

### `[VASWANI-2017]`
**"Attention Is All You Need"**
Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017).
*Advances in Neural Information Processing Systems 30 (NeurIPS 2017).*

- **URL:** https://arxiv.org/abs/1706.03762
- **Verifies:** Scaled dot-product attention formula, multi-head attention, encoder-decoder architecture, positional encoding (sinusoidal), feed-forward network structure (expand to 4x, contract), residual connections, layer normalization placement, softmax temperature scaling (1/sqrt(d_k)), vocabulary-sized output projection + softmax

### `[PRE-LN-2020]`
**"On Layer Normalization in the Transformer Architecture"**
Xiong, R., Yang, Y., He, J., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020).
*International Conference on Machine Learning (ICML 2020).*

- **URL:** https://arxiv.org/abs/2002.04745
- **Verifies:** Pre-norm (LayerNorm before attention/FFN) vs post-norm (after), training stability advantages of pre-norm, modern transformers default to pre-norm

---

## Model Architecture Papers

### `[LLAMA2-2023]`
**"Llama 2: Open Foundation and Fine-Tuned Chat Models"**
Touvron, H., Martin, L., Stone, K., et al. (2023). *Meta AI.*

- **URL:** https://arxiv.org/abs/2307.09288
- **Verifies:** Grouped-Query Attention (GQA), RMSNorm (replacing LayerNorm), SwiGLU activation (replacing ReLU/GeLU), model sizes (7B/13B/70B), training data scale (~2 trillion tokens), context length (4096), KV-cache reduction from GQA, RLHF training methodology

### `[LLAMA3-2024]`
**"The Llama 3 Herd of Models"**
Grattafiori, A., et al. (2024). *Meta AI.*

- **URL:** https://arxiv.org/abs/2407.21783
- **Verifies:** Expanded context (8192 base, extended to 128k), 8B/70B/405B parameter counts, 128 attention heads (405B), vocabulary size 128k tokens, training on 15T+ tokens, GQA with 8 KV heads, embedding dimension 8192 (70B), 80 layers (70B)

### `[QWEN2-2024]`
**"Qwen2 Technical Report"**
Yang, A., et al. (2024). *Alibaba Group.*

- **URL:** https://arxiv.org/abs/2407.10671
- **Verifies:** Qwen 2.5 model family sizes (0.5B to 72B), context lengths (32k-128k), GQA adoption, SwiGLU, RoPE, competitive coding performance at 7B scale

### `[DEEPSEEK-V2-2024]`
**"DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"**
DeepSeek-AI (2024).

- **URL:** https://arxiv.org/abs/2405.04434
- **Verifies:** DeepSeek model capabilities, mixture-of-experts architecture, efficient inference, coding performance benchmarks

### `[MISTRAL-2023]`
**"Mistral 7B"**
Jiang, A. Q., et al. (2023). *Mistral AI.*

- **URL:** https://arxiv.org/abs/2310.06825
- **Verifies:** Sliding window attention, 7B model capabilities, GQA, competitive benchmarks at 7B scale

---

## Tokenization

### `[BPE-2016]`
**"Neural Machine Translation of Rare Words with Subword Units"**
Sennrich, R., Haddow, B., & Birch, A. (2016).
*Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (ACL 2016).*

- **URL:** https://arxiv.org/abs/1508.07947
- **Verifies:** Byte-Pair Encoding algorithm (iterative merge of most frequent pairs), subword tokenization, vocabulary building procedure, encoding/decoding algorithms

### `[SENTENCEPIECE-2018]`
**"SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing"**
Kudo, T. & Richardson, J. (2018).
*Proceedings of EMNLP 2018 (System Demonstrations).*

- **URL:** https://arxiv.org/abs/1808.06226
- **Verifies:** Language-independent tokenization, byte-level BPE variants, vocabulary size tradeoffs, treatment of whitespace in tokenization

---

## Position Embeddings

### `[ROPE-2021]`
**"RoFormer: Enhanced Transformer with Rotary Position Embedding"**
Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021).

- **URL:** https://arxiv.org/abs/2104.09864
- **Verifies:** Rotary Position Embedding (RoPE) formula, rotation matrix construction, relative position encoding via dot-product, frequency basis (theta = 10000^(-2m/d)), context extension compatibility

---

## Training and Alignment

### `[INSTRUCTGPT-2022]`
**"Training language models to follow instructions with human feedback"**
Ouyang, L., Wu, J., Jiang, X., et al. (2022). *OpenAI.*

- **URL:** https://arxiv.org/abs/2203.02155
- **Verifies:** RLHF methodology (reward model from human rankings, PPO optimization), supervised fine-tuning (SFT) as a precursor, alignment training pipeline, effect on helpfulness and safety

### `[CAI-2022]`
**"Constitutional AI: Harmlessness from AI Feedback"**
Bai, Y., Kadavath, S., Kundu, S., et al. (2022). *Anthropic.*

- **URL:** https://arxiv.org/abs/2212.08073
- **Verifies:** Constitutional AI methodology (self-evaluation against principles), reduction in human labeling requirements, Anthropic's alignment approach

### `[DPO-2023]`
**"Direct Preference Optimization: Your Language Model is Secretly a Reward Model"**
Rafailov, R., Sharma, A., Mitchell, E., et al. (2023).

- **URL:** https://arxiv.org/abs/2305.18290
- **Verifies:** DPO as an alternative to PPO-based RLHF, simplified alignment training, equivalence to reward model under Bradley-Terry model

---

## Fine-tuning

### `[LORA-2021]`
**"LoRA: Low-Rank Adaptation of Large Language Models"**
Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *Microsoft.*

- **URL:** https://arxiv.org/abs/2106.09685
- **Verifies:** Low-rank adapter matrices, frozen base weights, rank selection (8-128), parameter-efficient fine-tuning, adapter sizes relative to full model

### `[QLORA-2023]`
**"QLoRA: Efficient Finetuning of Quantized Language Models"**
Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).

- **URL:** https://arxiv.org/abs/2305.14314
- **Verifies:** Fine-tuning quantized models (4-bit), VRAM requirements (~24GB for 65B model), NF4 quantization, training data quantities (1k-10k examples for domain-specific tasks), single-GPU fine-tuning feasibility

---

## Optimization

### `[ADAMW-2019]`
**"Decoupled Weight Decay Regularization"**
Loshchilov, I. & Hutter, F. (2019).
*International Conference on Learning Representations (ICLR 2019).*

- **URL:** https://arxiv.org/abs/1711.05101
- **Verifies:** AdamW update rules (decoupled weight decay), moment estimates (m_t, v_t), bias correction, distinction from L2 regularization, learning rate schedule interaction

---

## Empirical LM Behavior

### `[LOST-MIDDLE-2023]`
**"Lost in the Middle: How Language Models Use Long Contexts"**
Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2023).

- **URL:** https://arxiv.org/abs/2307.03172
- **Verifies:** U-shaped attention curve (strong at beginning and end, weak in middle), degradation of retrieval accuracy for information placed in middle of long contexts, position-dependent performance variation

### `[INDUCTION-2022]`
**"In-context Learning and Induction Heads"**
Olsson, C., Elhage, N., Nanda, N., et al. (2022). *Anthropic.*

- **URL:** https://arxiv.org/abs/2209.11895
- **Verifies:** Induction heads (pattern: A...B...A -> predict B), attention head specialization, in-context learning mechanism, copy heads, role of specific head types in transformer behavior

---

## Code Generation

### `[ALPHACODE-2022]`
**"Competition-Level Code Generation with AlphaCode"**
Li, Y., Choi, D., Chung, J., et al. (2022). *DeepMind.*

- **URL:** https://arxiv.org/abs/2203.07814
- **Verifies:** Generate-and-filter methodology (generate thousands of solutions, filter with tests, cluster survivors), effectiveness of massive sampling for code generation, test-based evaluation of generated code

---

## Quantization and Inference

### `[LLAMA-CPP]`
**llama.cpp — LLM inference in C/C++**
Gerganov, G. et al. (ongoing).

- **URL:** https://github.com/ggerganov/llama.cpp
- **Verifies:** GGUF quantization formats (Q4_K_M, Q5_K_M, Q8_0), VRAM usage per model size and quantization level, KV-cache memory consumption, inference speed benchmarks, CPU vs GPU inference tradeoffs

### `[GPTQ-2023]`
**"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"**
Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023).

- **URL:** https://arxiv.org/abs/2210.17323
- **Verifies:** Post-training quantization methodology (INT4/INT8), accuracy retention at 4-bit, quantization error analysis, layer-wise quantization

### `[VLLM-2023]`
**"Efficient Memory Management for Large Language Model Serving with PagedAttention"**
Kwon, W., Li, Z., Zhuang, S., et al. (2023).

- **URL:** https://arxiv.org/abs/2309.06180
- **Verifies:** PagedAttention for KV-cache management, memory fragmentation reduction, continuous batching, throughput improvements over naive serving

### `[OLLAMA]`
**Ollama — Run LLMs locally**

- **URL:** https://ollama.com
- **Docs:** https://github.com/ollama/ollama/blob/main/docs/api.md
- **Verifies:** Local model serving API, model download sizes, /api/chat endpoint format, model management commands

---

## Codebase search

### `[RIPGREP]`
**ripgrep — recursively search directories for regex patterns**
Andrew Gallant (BurntSushi). Rust CLI; MIT / Unlicense.

- **URL:** https://github.com/BurntSushi/ripgrep
- **Verifies:** Orchestrator implementation: the workspace `grep` tool invokes `rg`; CLI flag semantics (`--line-number`, `--glob`, etc.) and preflight checks for `rg --version` match ripgrep’s documented behavior and user guide

---

## Speculative Decoding

### `[SPEC-DECODE-2023]`
**"Fast Inference from Transformers via Speculative Decoding"**
Leviathan, Y., Kalman, M., & Matias, Y. (2023).

- **URL:** https://arxiv.org/abs/2211.17192
- **Verifies:** Speculative decoding methodology (draft model generates candidates, target model verifies), 2-3x speedup claims, acceptance rate analysis, mathematical guarantee of identical output distribution

---

## Statistical Methods (Evaluation)

### `[MCNEMAR-1947]`
**"Note on the sampling error of the difference between correlated proportions or percentages"**
McNemar, Q. (1947). *Psychometrika, 12(2), 153-157.*

- **URL:** https://doi.org/10.1007/BF02295996
- **Verifies:** McNemar's test for paired binary outcomes (used in orchestrator evaluation protocol for comparing flat vs orchestrator pass rates)

---

## Linting and Testing Tools

### `[RUFF]`
**Ruff — An extremely fast Python linter and formatter, written in Rust**
Astral (Charlie Marsh et al.). MIT License.

- **URL:** https://docs.astral.sh/ruff/
- **Verifies:** Python linting behavior in ReadLints tool, rule sets, format-on-save conventions, configuration via pyproject.toml

### `[PYLINT]`
**Pylint — Static code analyser for Python**
Logilab / PyCQA community. GPL-2.0 License.

- **URL:** https://pylint.readthedocs.io/
- **Verifies:** Fallback linting behavior when ruff is unavailable, message format, exit code semantics, configuration complexity

### `[PYTEST]`
**pytest — The pytest framework makes it easy to write small tests**
Holger Krekel et al. MIT License.

- **URL:** https://docs.pytest.org/
- **Verifies:** Test runner invocations in feedback loops and benchmark harness, `pytest -q` output format, fixture system, test discovery conventions

### `[SBERT]`
**Sentence-Transformers — Multilingual Sentence, Paragraph, and Image Embeddings using BERT & Co.**
Reimers, N. & Gurevych, I. (UKP Lab, TU Darmstadt).

- **URL:** https://www.sbert.net/
- **Docs:** https://www.sbert.net/docs/
- **Verifies:** Embedding model usage for SemanticSearch tool implementation, model selection guidance, encoding API

### `[CREWAI]`
**CrewAI — Framework for orchestrating role-playing AI agents**
CrewAI Inc. MIT License.

- **URL:** https://github.com/crewAIInc/crewAI
- **Docs:** https://docs.crewai.com/
- **Verifies:** STACK-02, STACK-10, STACK-12 — GitHub stars, Ollama integration, library-only design

### `[LANGGRAPH]`
**LangGraph — Build stateful, multi-actor applications with LLMs**
LangChain. MIT License.

- **URL:** https://github.com/langchain-ai/langgraph
- **Docs:** https://langchain-ai.github.io/langgraph/
- **Verifies:** STACK-03, STACK-11, STACK-13 — GitHub stars, Ollama integration, no built-in UI

### `[DIFY]`
**Dify — Open-source LLM app development platform**
Dify.AI. Apache 2.0 License.

- **URL:** https://github.com/langgenius/dify
- **Docs:** https://docs.dify.ai/
- **Verifies:** STACK-04 — GitHub stars, license, visual workflow builder

### `[OPENHANDS]`
**OpenHands — Open platform for autonomous AI software agents**
All Hands AI. MIT License.

- **URL:** https://github.com/All-Hands-AI/OpenHands
- **Docs:** https://docs.all-hands.dev/
- **Verifies:** STACK-05, STACK-14 — GitHub stars, Docker sandbox execution

### `[UNIFAI]`
**UnifAI — Multi-agent orchestration engine**
Red Hat community. Apache 2.0 License.

- **URL:** https://github.com/unifai-cloud/unifai
- **Verifies:** STACK-01, STACK-07, STACK-08, STACK-09 — GitHub stars, Temporal workflow, infrastructure requirements, version

### `[TEMPORAL]`
**Temporal — Durable execution platform**
Temporal Technologies.

- **URL:** https://temporal.io/
- **Docs:** https://docs.temporal.io/
- **Verifies:** STACK-25 — Adoption by Netflix, Uber, Stripe (temporal.io/use-cases)

### `[QDRANT]`
**Qdrant — Vector similarity search engine**
Qdrant Solutions GmbH. Apache 2.0 License.

- **URL:** https://github.com/qdrant/qdrant
- **Docs:** https://qdrant.tech/documentation/
- **Verifies:** STACK-20 — Rust performance, payload filtering, hybrid search capabilities

### `[MILVUS]`
**Milvus — Open-source vector database for scalable similarity search**
Zilliz. Apache 2.0 License.

- **URL:** https://github.com/milvus-io/milvus
- **Docs:** https://milvus.io/docs
- **Verifies:** STACK-24 — Distributed architecture, cluster-oriented design

### `[FAISS]`
**FAISS — A library for efficient similarity search and clustering of dense vectors**
Meta AI Research. MIT License.

- **URL:** https://github.com/facebookresearch/faiss
- **Verifies:** STACK-23 — Library not a service, no built-in persistence

### `[TGI]`
**Text Generation Inference — Hugging Face production inference server**
Hugging Face. Apache 2.0 License.

- **URL:** https://github.com/huggingface/text-generation-inference
- **Docs:** https://huggingface.co/docs/text-generation-inference/
- **Verifies:** STACK-19 — GPU required (NVIDIA CUDA or AMD ROCm), tensor parallelism, speculative decoding

---

## How Source IDs Are Used

In [CLAIMS.md](CLAIMS.md), the **Verification** column references these IDs:

- `[VASWANI-2017] §3.2` — section 3.2 of the paper
- `[LLAMA-CPP] README` — the repository README
- `[LLAMA2-2023] Table 2` — a specific table in the paper
- `DERIVED(ARCH-01, ARCH-02)` — derived from other claims in the registry
- `UNVERIFIED` — no external source available; see the claim's notes

When a claim is verified by multiple sources, they are listed separated by commas:
`[VASWANI-2017] §3.1, [LLAMA2-2023] §3.2`
