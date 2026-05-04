> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](ai-mechanics.md) | **Context Window** | [Weak Model Strategies](weak-model-strategies.md) | [Replication Guide](replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# Context Window — Mechanics, Limits, and Survival Strategies

This document explains how the context window actually behaves in production systems (chat agents, coding assistants, local inference). Treat it as operational doctrine: **if information is not in context, the model cannot reliably use it**, regardless of training quality or benchmark scores.

---

## 1. What the Context Window Is

### Fixed-size token buffer

A language model does not “remember” your project the way a human remembers a codebase. At inference time it sees a **single contiguous sequence of tokens** up to some maximum length \(N_{\max}\). Anything outside that window is **invisible**—not “forgotten softly,” but absent from the computation entirely.

Mechanically, the runtime builds a tensor of shape **(batch, sequence length ≤ N_max)** (or segments thereof): each forward pass for the next token **attends only over positions present in that tensor**. When new text arrives, older prefix tokens may be **truncated on the left** (FIFO), **summarized into a shorter span**, or **repacked** with templates—whatever the API does, the model never “sees around” the cut; there is no implicit database of prior turns inside the weights at **decode** time. Chat “memory” products therefore depend on **re-inserting** stored state back into this buffer, not on hidden persistence inside the transformer block itself.

- **Tokens** are the model’s atomic units (often ~0.75 words per token in English; code skews higher because brackets and identifiers fragment into multiple tokens).
- The runtime stacks **system prompt + developer instructions + tool schemas + conversation turns + tool outputs + the model’s own prior completions** into one stream (exact packing depends on the API or runtime).
- **Everything shares the same budget.** Adding a 3,000-token tool trace consumes the same window as 3,000 tokens of user chat history.

### Typical advertised sizes (order-of-magnitude)

| Tier | Approx. tokens | Representative use |
|------|----------------|---------------------|
| Tiny | 4k–8k | Older APIs, edge devices, cheap endpoints |
| Standard | 32k–64k | Strong default for multi-file agent turns |
| Large | 128k–200k | Whole specs, medium repos in one paste |
| Very large | 256k–1M+ | Frontier models; still bounded and costly |

Published stacks illustrate how fast ceilings moved: Llama 3 reports **8k native context with extension to 128k** on its largest tiers [LLAMA3-2024]; the original **Mistral 7B** paper emphasizes an **8k** window with **sliding-window attention** to stretch effective reach on long documents [MISTRAL-2023]; Qwen2 documents **32k–128k** context lengths across its family [QWEN2-2024]. Your local deployment may still fall back to **much shorter** effective \(L\) because of VRAM and software defaults.

These numbers are **architecture/marketing limits**. Your **effective** window is often smaller once you account for reserved formatting tokens, safety prefixes, hidden scaffolding, KV-cache VRAM, latency budgets, and provider-side truncation policies.

### One competition, many losers

Imagine a **single ledger**:

```
[system] + [rules] + [tools/json] + [user msgs] + [assistant msgs] + [tool results] ≤ N_max
```

If `N_max = 8192` and your system + tool definitions already consume ~2,500 tokens, you have ~5,700 tokens left for **everything else**—including the code you’re editing and the model’s **own** upcoming reasoning + answer. There is no separate “tool memory bank” in vanilla transformers; it’s all one slab.

---

## 2. What Happens When Context Is Small (4k–8k)

Small windows force **hard eviction**. Behavior changes abruptly—not gradually.

### Concrete occupancy example

Rough sizing (English-ish prose; code is often worse):

- **200 lines of code**, mixed logic + comments: often **~1,300–1,800 tokens** depending on language and tokenizer.
- **System prompt** (identity, rules, formatting): **800–1,500 tokens** is common in agent stacks before user content arrives.

Arithmetic that hurts:

- If **system = 1,200 tokens** and **file = 1,600 tokens**, you’ve spent **2,800** of **8,192**.
- Remaining **~5,400 tokens** must hold **entire chat history**, **tool payloads**, and **model completion**. Three hefty tool cycles (~1.5k each) can erase multi-turn memory without warning.

### Operational failures you will actually see

- **Single-file tunnel vision.** Multi-file refactors, cross-package searches, and “compare these three modules” workflows fail because **you cannot simultaneously fit three meaningful files + conversation**.
- **Conversation amnesia after ~3–6 substantive turns** once tools enter the chat. Each tool round-trip can cost hundreds to thousands of tokens; users perceive “it forgot what we agreed two messages ago,” which is often literal truncation or pushing earlier turns out of the window.
- **Tool results evict each other.** Large `grep`, stack traces, or JSON blobs dominate the ledger; older tool outputs disappear first under FIFO or summarization policies—but **from the model’s perspective**, they’re gone.
- **Reactive, not strategic.** Planning implicitly requires **holding goals + constraints + partial plans + observations** simultaneously. At 4k–8k, the model tends to **thrash**: re-read, re-guess, repeat tools, lose thread-level intent.
- **Silent spec drift.** You agreed on “return JSON only” in turn two; by turn six the literal instruction has been evicted, and the model invents **new field names** or wraps a tool payload in prose because the **current** window no longer contains the contract.
- **Bad merges after partial reads.** The model sees **the top of file A** and **the bottom of file B** in different turns; when it writes a patch, it **assumes symbols still align** and produces breaking imports or stale line numbers—often because **no single turn** holds both full files plus the diff intent.
- **Over-truncated errors.** A 50-line stack trace becomes **two lines** in the window; the model “fixes” the wrong layer because the **middle frames** (where the bug actually lives) were dropped by summarization or left scrollback.

### Mitigations that actually work at this scale

1. **Aggressive summarization**  
   Replace raw logs with **structured deltas**: error line + hypothesis + next experiment—not full stderr.

2. **Selective reading**  
   Pull **ranges** (functions, classes) instead of whole files. Prefer symbols and line spans.

3. **External memory**  
   Files on disk, issue trackers, pinned notes the agent re-reads **intentionally** each turn—not assumed recall.

4. **Single-tool turns**  
   One large observation per step reduces simultaneous eviction pressure.

5. **Short plans in text**  
   A three-bullet plan **re-stated after each tool call** fights eviction cheaply (human-like redundancy).

---

## 3. What Happens at Medium Context (32k–64k)

This band is the **modern sweet spot** for interactive agents: enough space for several artifacts and a real conversation—**but still finite**.

### Capacity intuition

- **5–10 modest files** (each ~200–400 lines) may fit **alongside** system + tools + chat—until tool outputs balloon.
- **15–20 substantive turns** can remain coherent **if** tool payloads stay disciplined. One undisciplined dump resets the calculus.

### “Lost in the middle”

**Liu et al.** evaluated long-context models by placing a **needle fact** at different positions inside filler documents and measuring retrieval accuracy; performance was **highest when evidence appeared near the beginning or end** of the context and **sagged in the middle**, yielding a **U-shaped** position-error curve—hence the phrase “lost in the middle” [LOST-MIDDLE-2023]. That pattern is **not** only about toy needles: any **procedural rule**, **security constraint**, or **numeric constant** buried between two large blobs is a **middle** candidate for weak recall even when the model “fits” the window in token count.

Practical symptoms:

- Instructions buried **between** two huge code dumps get skipped.
- Middle-placed “do not do X” clauses fail more often than identical clauses at **start** or **end**.

### Mitigations

- **Prime + anchor:** Put immutable constraints **early** (identity, safety, core task).
- **Recency bias deliberately:** Put **the decisive facts + immediate question + acceptance criteria** **late**, immediately before the assistant generates.
- **Repeat critical deltas** after large inserts (tool outputs), because the middle “sags” [LOST-MIDDLE-2023].

---

## 4. What Happens at Large Context (128k–200k)

### Whole-repo illusion

For **small projects**, you can sometimes inline **an entire codebase + README + tests**. That unlocks holistic refactors—but introduces **new failure modes**.

### Quadratic attention cost (conceptual)

Multi-head self-attention scores **every position against every other position** in the layer’s window (masked as appropriate); attention maps are built from **query–key** products scaled by head dimension [VASWANI-2017 §3.1]. A **single layer**, ignoring implementation fusion, therefore touches **about \(L^2\)** (really \(\Theta(L^2\cdot h)\) through head dimension and batching details) dot-product interactions across the sequence; stacking layers **multiplies cost** per forward step.

Thumb rule (attention-dominated regimes):

- **128k vs 32k** ⇒ ratio **\((128/32)^2 = 16\)** times the pairwise attention work **before** tricks like sliding windows, sparsity, or hybrid architectures.
- **4k → 8k** doubles \(L\) but yields **~4×** attention FLOPs in the same naive accounting; **64k → 128k** is also **4×** FLOPs—each doubling of context is a **quadrupling** of dense pairwise work until blocked sparsity or linear-attention approximations change the scaling.

FlashAttention-style IO-aware kernels **do not remove** asymptotic \(\Theta(L^2)\) work for full dense attention; they reduce **memory traffic** and constants so larger \(L\) becomes feasible on chips.

Providers absorb this via hardware, batching, optimized kernels, and architecture variants—but **your latency and dollar burn still track super-linear growth**.

### Quality vs. position

Even when **tokens fit**, models often exhibit **positional degradation**: factual stitching and long-range dependency accuracy weaken far from training priors. Symptoms reported in practice:

- By **~50k+ tokens** in a single stuffed context, **needle-in-haystack** style recall can dip depending on model family—don’t assume uniform reliability across positions [LOST-MIDDLE-2023].

### When 128k still isn’t enough

- **Monorepos** with millions of lines—always out-of-window.
- **Long-running agents** with weeks of history—must externalize.
- **Massive traces** (full CI logs, gigantic JSON)—never belong inline raw.

**Rule:** Large context **does not remove** the need for retrieval and summarization—it **delays** the pain.

---

## 5. KV-Cache — Why Context Has a Memory Cost

During autoregressive decoding, the model **reuses** previously computed Key and Value projections so it doesn’t recompute them for earlier tokens. Those tensors are materialized as the **KV-cache**. Serving systems often store those entries in **paged non-contiguous blocks** (like an OS virtual memory map) so variable-length sequences can batch together without huge pre-allocated holes [VLLM-2023].

### What is stored

At each transformer layer and for each token position already seen, you typically cache **K** and **V** tensors (with Grouped-Query Attention, **KV heads** may be fewer than query heads).

Concretely, for **per-layer** cached activations over a **batch of size 1**, shapes are often summarized as **K, V** each **[L, n_kv, d_head]** in some layout (implementation-dependent; frameworks may fuse batch or transpose). Stacked across **`n_layers`** layers, total KV state is **\(2\times n_{\text{layers}}\)** such tensors (one **K** and one **V** per layer). Query vectors for the **new** token are **[1, n_q, d_head]** (or broadcast via GQA to match **n_kv**); they attend against the **full length‑L** **K** slice kept hot in VRAM. Very long \(L\) therefore grows **KV footprint ~linearly in L** but also drives **more attention math per decode step** against that full history.

### First-principles size formula

Let:

- \(L\) = **context length** (prompt + generated so far),
- \(n_{\text{layers}}\) = number of layers,
- \(n_{\text{kv}}\) = **KV heads per layer** (after GQA),
- \(d_{\text{head}}\) = **head dimension**,
- **2** accounts for **both K and V**,
- \(\texttt{bytes}\) = bytes per element (FP16 = 2, BF16 = 2, FP8 = 1).

Approximate KV-cache memory:

\[
\text{KV bytes} \approx n_{\text{layers}} \times L \times 2 \times n_{\text{kv}} \times d_{\text{head}} \times \texttt{bytes}
\]

Constants hidden in this abstraction (batch size > 1, alignment/padding, speculative decoding caches, MoE routing overhead) can add **10–40%+** in real runtimes—treat this as **engineering estimate**, not accounting-grade truth.

### Worked example: ~70B-class stack at 128k (FP16-ish)

Plausible ballpark (exact counts vary by checkpoint):

- \(n_{\text{layers}} = 80\)
- \(n_{\text{kv}} = 8\) (GQA)
- \(d_{\text{head}} = 128\)
- \(L = 131{,}072\)
- FP16/BF16 \(\Rightarrow\) **2 bytes**

\[
80 \times 131072 \times 2 \times 8 \times 128 \times 2 \;\approx\; 4.3\times10^{10}\ \text{bytes} \;\approx\; \mathbf{40\ GB}
\]

That sits **on top of weights**, activations, optimizer states (training), CUDA graphs, OS overhead, and concurrency padding.

### Why VRAM caps practical context locally

On a **24 GB consumer GPU**, even if the weight checkpoint fits via quantization, **full-speed long-context inference may be impossible** without aggressive KV shrinking—hence local stacks advertising **128k architectural support** but defaulting to **4k–8k** in interactive apps.

Quick sanity check against the **worked example above**: **~40 GB** KV at **128k** for a **70B-class** FP16-ish stack sits **above** a **24 GB** card; **before** counting weights, CUDA context, and decode workspace. If weights consume **~35–40 GB** in FP16 but **~10–18 GB** in **4-bit GPTQ / GGUF** layouts [GPTQ-2023], [LLAMA-CPP], you may **just** fit weights—but KV still grows **with \(L\)** at **full precision** unless you also **quantize or page KV off-device**. Dropping to **8k** on the same recipe shrinks KV by **\(128/8)=16\times\)** in that linear-in-\(L\) term, often reclaiming **tens of GB**—the difference between **booting at all** and OOM thrash.

### KV-cache quantization (FP8, INT8)

Quantizing cached K/V to **FP8/INT8** roughly divides KV footprint by **2–4×** versus FP16—often with modest perplexity impact—unlocking longer \(L\) at fixed VRAM. This interacts with **flash attention**, **paged KV**, and **prefix caching** strategies used in servers [VLLM-2023].

**Weights** and **activations/KV** respond differently: post-training **weight-only** INT4 schemes (GPTQ-class) shrink checkpoints but leave you to decide whether **KV stays BF16** or joining quantization [GPTQ-2023]; **llama.cpp** documents practical KV memory with various **GGML/GGUF** quantization tags so you can compare **Q4_K_M** weight runs with expected KV side costs before picking a context knob [LLAMA-CPP]. Precision **mismatches** (low-bit weights + high-bit cache or vice versa) are a recurring integration footgun: always profile **end-to-end** VRAM after enabling KV FP8/INT8, not just the weight file size.

---

## 6. Strategies for Extending Effective Context

“Effective context” means **relevant facts reliably influence the next token**—not merely “fits when gzip-compressed.”

### Retrieval-Augmented Generation (RAG)

Retrieve **small**, task-relevant passages instead of pasting the universe.

- In tooling ecosystems, **semantic codebase search** is **RAG-shaped**: embed/query/select chunks first; **read file slices** second.

Design principles:

- **Small chunks** with overlap + stable IDs (path + symbol + line span).
- **Hybrids**: lexical filters + embeddings + rerankers for code.

**Retrieval quality = context quality:** garbage chunks become **confident wrong answers**. Budget time for **metadata** (path, commit, symbol) in every chunk you inject so the model can cite provenance. Re-query when the task shifts (“refactor auth” vs “fix flaky test”) instead of reusing the first embedding hit list—stale RAG is just **well-formed distraction** inside the same \(N_{\max}\).

### Summarization chains

External rolling summaries with **schema**:

- `Goal`, `Constraints`, `Decisions`, `OpenQuestions`, `NextActions`.

Each turn: append compact deltas—never grow raw logs unbounded inside context.

Summaries should be **loss-aware**: explicitly record **numeric IDs** (ticket numbers, error codes, commit SHAs) and **verbatim strings** that must not drift (API paths, env var names). If the model must **re-verify** a fact, the summary should say **where** to re-read (“see `auth.rs` `validate_token`”) rather than paraphrasing code. Rotating summaries work best when **one owner** (or prompt block) defines the schema so different turns don’t invent incompatible headings.

### Hierarchical delegation

Split **planning** from **execution**:

- Top-level agent maintains **brief state**.
- Workers carry **narrow payloads** (single concern), return **compressed artifacts**.

This mimics OS paging: keep hot pages small.

Workers should receive **acceptance criteria** and **stop** conditions (“return only diff hunks + test command output summary”) so their responses stay compressible. The parent’s job is **merge + reconcile**: resolve contradictions, drop duplicate tool traces, and push durable decisions back to external memory. Failure mode to guard against is **shadow state**—two workers each believing a different file version because neither saw the other’s context; fix with **explicit handoff blobs** (paths + versions + assumptions).

### Structured external memory

Beyond ephemeral chat:

- **Todo lists** with statuses → persistent intent anchors across turns.
- Issue trackers, ADRs, `NOTES.md` files intentionally re-ingested.

Machinery matters less than **discipline**: external memory only helps if it’s **read back** before decisions.

Treat external files as **APIs**: stable field names, timestamps, and “last verified” notes beat narrative paragraphs. For agents, a **short mandatory pre-read** step (even one tool call) before edits prevents “I assumed the on-disk todo was still accurate.” Large binaries and screenshots don’t belong in git memory—**text states** compress and diff; everything else tends to bloat re-ingestion.

### Sliding window with anchors

Maintain:

- **Pinned prefix** (identity + hard constraints),
- **Rolling middle** (recent work),
- **Pinned suffix** (immediate instruction).

Middle truncates; anchors survive—fight lost-middle effects **by design** [LOST-MIDDLE-2023]. Architectural sliding windows (e.g., local attention over a subset of past tokens) also appear in some open models to bound compute [MISTRAL-2023]; **orchestrator-side** pinning is complementary—you still decide **which raw evidence** earns a slot inside whatever the model can attend.

When the middle rolls, **re-insert critical excerpts** if they mattered (re-open a function body, re-paste a failing assertion). The **suffix pin** should repeat **verbs** (“run `cargo test -p foo`”, “do not touch migration files”) because recency bias is real—make the last lines the **command runway**.

### Chunked processing for large files

Pipeline:

1. Outline (symbols/sections),
2. Targeted reads,
3. Patch application with verification,
4. Never “whole-file unless necessary.”

Chunking reduces **attention load** on humans and models alike: each hop should **close a decision** (“which module owns this?”, “which branch is wrong?”) before expanding scope. For **search-heavy** coding, the **generate-and-filter** pattern—sample or explore multiple localized edits, then **test or statically check** and discard failures—extends useful work when any single attempt would blow the window [ALPHACODE-2022]. Always **re-read** touched regions after apply; line anchors shift and truncated contexts amplify merge risk.

---

## 7. Context Window — The Fundamental Constraint

### Visibility = capability

The model has **no magical side channel** to your repository, terminal history, or yesterday’s chat unless **some process puts bytes into the token stream**.

**Visibility is binary at decode:** either the bytes are **in the attending span** (possibly occluded by ordering effects) or they are **not**—there is no gradient of “vaguely remembered from last week.” Tooling that streams **file watchers**, **CI status**, or **search hits** is converting latent world state into **fresh tokens**; skipping that step means the model operates **as if** the world were frozen at the last message.

### If it’s not in context, it doesn’t exist

This produces brutal engineering implications:

- Correct architecture diagrams **in your head** don’t transfer—only what’s **materialized**.
- The model’s alignment and IQ are **conditional on observation**.
- Debugging agent failures often reduces to **truncation, occlusion, or mis-ordering**—not “it isn’t smart.”

Phrased operationally: **claims without token presence are invalid.** If the acceptance test text, rollback procedure, or SLO number never entered the stream—or entered only to be pushed out by a verbose tool dump—the failure is **logistics**, not capability. Favor **small proofs** over long lore: a one-line counterexample beats a paragraph of architecture theory the model can no longer see.

### The hierarchy of leverage

When prioritizing engineering effort on agent systems:

1. **What gets into context** (retrieval, summarization, pinning order),
2. **How it’s structured** (schemas beat prose walls),
3. **How tools slice reality** (ranges, filters, incremental observation),
4. **Only then** model choice and sampling tweaks.

### Closing doctrine

**Context is the bottleneck.** Training scales capabilities **within** what can be attended [VASWANI-2017]; products scale reliability **by shaping what is attended to.** Design systems assuming the window is **always scarce**, even when marketing says otherwise—**length statutes** on papers like Llama 3 [LLAMA3-2024] or Qwen2 [QWEN2-2024] describe **upper bounds**, not guarantees that your **GPU**, **latency**, or **prompt packing** can sustain them every turn.

---

## Quick cheat sheet

| Window | Expect |
|--------|--------|
| 4k–8k | Frequent eviction; single artifact focus; aggressive summarization |
| 32k–64k | Multi-file possible; watch lost-middle [LOST-MIDDLE-2023]; anchor ends |
| 128k–200k | Holistic reads expensive; super-linear cost; positional degradation risk |

**VRAM:** KV-cache grows ~linearly with \(L\) per layer × heads × precision—long contexts explode **local** viability before cloud pricing hurts enough to discipline behavior; paging and quantization change constants, not the need to budget \(L\) [VLLM-2023], [LLAMA-CPP].

**Operational mantra:** *Retrieve narrow, write short, pin critical truth at both ends, externalize the rest.*

---

## Sources

| ID | Topic |
|----|--------|
| `[ALPHACODE-2022]` | Generate-and-filter coding at scale |
| `[GPTQ-2023]` | Post-training weight quantization |
| `[LLAMA-CPP]` | GGUF/GGML inference and KV memory practice |
| `[LLAMA3-2024]` | Llama 3 context lengths and architecture |
| `[LOST-MIDDLE-2023]` | Long-context position effects (“lost in the middle”) |
| `[MISTRAL-2023]` | Mistral 7B window and sliding-window attention |
| `[QWEN2-2024]` | Qwen2 context-length family |
| `[VASWANI-2017]` | Attention mechanism and scaling |
| `[VLLM-2023]` | PagedAttention / KV-cache memory management |

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
