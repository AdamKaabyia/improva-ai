> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](../docs/ai-mechanics.md) | [Context Window](../docs/context-window.md) | [Weak Model Strategies](../docs/weak-model-strategies.md) | [Replication Guide](../docs/replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** **Transformer Architecture** | [Training](training.md) | [The Math](the-math.md)

# Transformer Architecture — What Happens Inside the Model

This document walks through a modern decoder-only transformer (the family used by Claude, GPT, and similar assistants) **layer by layer**, from token IDs to probabilities over the next token. It is written for readers who want **mechanistic intuition** strong enough to guide reading papers, inspecting weights, or sketching a reimplementation.

Throughout, numbers like **4096–8192** for hidden width, **~80** layers, and **~64** heads are **representative** of large production chat models; exact architectures vary by vendor and release.

---

## 1. The Transformer Architecture — Bird's Eye View

A decoder-only transformer is a stack that repeatedly **mixes information across token positions** (attention) and **updates each position using a large learned lookup-like computation** (feed-forward). Training teaches both mechanisms where to route facts, syntax, and task cues.

### Pipeline (conceptual)

```
Token IDs:    [1012, 4421, …, 8891]
      │
      ▼
┌─────────────────┐
│ Token embedding │  (+ position encoding: sinusoidal / learned / RoPE)
│ + LayerNorm     │
└────────┬────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────┐
│           Repeat N times (e.g. N ≈ 80 in large models)        │
│  ┌────────────────────────────────────────────────────────┐   │
│  │ Block i                                               │   │
│  │                                                        │   │
│  │   x ─────────────────────────────────────────►  (+)──┼──►│  residual
│  │   │                                                    │   │
│  │   ▼                                                    │   │
│  │ LayerNorm ─► Multi-Head Self-Attention ────────────────┘   │
│  │                                                        │   │
│  │   x ─────────────────────────────────────────►  (+)──┐   │
│  │   │                                                   │   │
│  │   ▼                                                   │   │
│  │ LayerNorm ─► Feed-Forward Network (MLP) ─────────────┘   │
│  └────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐
│ Final LayerNorm │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Linear "head"   │   hidden_dim → vocab_size (often ~50k–200k)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Softmax         │   logits → probability distribution P(next token | context)
└─────────────────┘
```

### One transformer block (detail)

Within each block, **Pre-LN** (LayerNorm before sublayers) is standard in modern stacks `[PRE-LN-2020]`. The original Transformer placed normalization *after* each sublayer (Post-LN), but this led to training instabilities at depth — gradients through the residual stream could explode or vanish before reaching early layers. Pre-LN fixes this by normalizing *inputs* to each sublayer, keeping the residual stream's magnitude predictable across all layers `[PRE-LN-2020 §3]`. Most open-weight models (Llama, Qwen, Mistral) use Pre-LN with **RMSNorm** rather than full LayerNorm `[LLAMA2-2023 §3.2]`.

1. **Residual stream** holds the main representation at full width \(d_{\text{model}}\).
2. **Attention sublayer:** Norm → multi-head self-attention → output added back into the stream.
3. **FFN sublayer:** Norm → two-layer MLP with expansion (often ×4) → output added back.

Residual connections are **additive** `[VASWANI-2017 §5.1]`: each sublayer produces an update that is **summed** into the same residual channel, so gradients and information can flow across depth without being forced through every nonlinear gate. This design means each sublayer only needs to learn a **delta** — the correction to apply — rather than recomputing the full representation from scratch.

### Scale (order-of-magnitude)

| Quantity | Typical large assistant-scale ballpark | Concrete reference |
|----------|----------------------------------------|-------------------|
| Parameters | Tens of billions (e.g. **~70B+** for strong open-weight chat models; frontier closed models are larger) | Llama 3: 8B / 70B / 405B `[LLAMA3-2024]` |
| Layers \(N\) | On the order of **~80** (40–120+ depending on family) | Llama 3 70B: 80 layers `[LLAMA3-2024 Table 1]` |
| Hidden width \(d_{\text{model}}\) | Often **4096–8192** (smaller for mid models, larger for flagship) | Llama 3 70B: 8192 `[LLAMA3-2024 Table 1]` |
| Attention heads | Often **32–64+** per layer (chosen so \(d_{\text{model}} / H = d_{\text{head}}\) is typically 64–128) | Llama 3 405B: 128 heads `[LLAMA3-2024]` |
| Head dimension \(d_{\text{head}}\) | \(d_{\text{model}} / H\); commonly **64–128** | 8192 / 64 = 128 per head |
| KV heads (GQA) | Fewer than Q heads; share K/V across groups to reduce KV-cache size | Llama 3 70B: 8 KV heads `[LLAMA3-2024]`, Llama 2: introduced GQA `[LLAMA2-2023 §3.2]` |
| Vocabulary | **32k–200k** token types | Llama 3: 128k tokens `[LLAMA3-2024]` |

These choices trade off **capacity**, **memory**, and **parallelism**. Width grows representation richness per token; depth grows **sequential computation steps** available for syntax, semantics, and multi-hop reasoning. The shift from full Multi-Head Attention to **Grouped-Query Attention** (GQA) in Llama 2 and successors `[LLAMA2-2023 §3.2]` halves or quarters KV-cache memory at minimal quality cost — critical for serving long contexts.

---

## 2. Embeddings — How Tokens Become Vectors

### Token embedding as a lookup table

The tokenizer maps raw bytes or text to an integer **token ID** \(t \in \{0, \ldots, V-1\}\). The first learned matrix is **\(E \in \mathbb{R}^{V \times d_{\text{model}}}\)**.

For token ID \(t\), the embedding is **row \(t\)** of \(E\):

\[
\mathbf{x}_i^{(0)} = E[t_i] \in \mathbb{R}^{d_{\text{model}}}
\]

So **each token type** has one **fixed vector** (until fine-tuned). That vector must encode everything “default” about that token’s role—letters, morphemes, common keywords, punctuation—before deeper layers refine meaning using context.

**Why a table?** It is the simplest dense parameterization: the model gets **one tunable prototype per vocabulary item**. Similar tokens (frequent in similar contexts during training) tend to land near each other in vector space because gradients pull their rows toward compatible predictions.

### Semantic neighborhoods (concrete)

Embeddings are **not** magic dictionaries; they are **statistics summaries** shaped by the distributional hypothesis — words appearing in similar contexts land near each other in vector space. Still, after training on massive corpora:

- The vector for **`def`** in a codebase-heavy mixture often sits closer to **`function`**, **`class`**, **`return`** than to unrelated rare strings.
- The vector for **`definition`** (dictionary sense) may differ depending on whether the tokenizer merges it as one token or splits it; if merged, that row reflects **both** senses until context disambiguates in upper layers.
- **Python `def`** vs English “definition”: upper layers read surrounding tokens (`:` indentation, `(` argument lists, docstrings) and rotate/refine the residual so “this is a code keyword” dominates.

- **Numeric tokens** like `128` or `4096` cluster with other numbers but also with their contextual role — "128 attention heads" vs "128 bytes" are disambiguated only by upper layers, not by the embedding alone.

So: **embedding = prior**, **context = likelihood**; layers reshape the residual stream toward the right interpretation. The embedding table typically accounts for \(V \times d_{\text{model}}\) parameters — for Llama 3's 128k vocabulary at width 8192, that is over **1 billion** parameters in embeddings alone `[LLAMA3-2024]`.

### Positional information

Self-attention, naively, is **permutation-invariant** over tokens. Positional encoding breaks that symmetry.

**Sinusoidal (original Transformer)** `[VASWANI-2017 §3.5]`: fixed sine/cosine functions of position added to embeddings, using frequencies at exponentially spaced wavelengths so each dimension encodes position at a different scale. The model learns to read specific dimensions as **relational biases** (e.g. local neighborhoods). Sinusoidal encodings are deterministic — no additional parameters — and were designed to let the model attend to relative positions via linear combinations of the sinusoidal features.

**Learned absolute positions:** add a trainable vector \(\mathbf{p}_i\) for each position index \(i\), up to max sequence length. Simple and effective when sequence lengths at train time cover inference. The downside: the model cannot generalize to positions it never saw during training (hard length ceiling).

**RoPE (Rotary Position Embedding)** `[ROPE-2021]` — used by Llama `[LLAMA2-2023]`, Qwen `[QWEN2-2024]`, Mistral `[MISTRAL-2023]`, and most modern open-weight LLMs: instead of adding a vector, positions modify **Q** and **K** by a rotation that depends on \(i\). That yields **relative** sensitivity (how far apart tokens are) encoded inside attention’s geometry, often improving length extrapolation and sharp local attention patterns. The key formula: positions modify Q and K by rotating consecutive pairs of dimensions by angles \(\theta_m \cdot i\), where \(\theta_m = 10000^{-2m/d}\) and \(i\) is the position index `[ROPE-2021 §3.4]`. This means the dot product \(\mathbf{q}_i \cdot \mathbf{k}_j\) depends only on the **relative** distance \(i - j\), not absolute indices, enabling **context extension** beyond training length via frequency interpolation (NTK-aware scaling, YaRN).

For rebuilders: RoPE changes **how Q/K are formed**, not the token embedding table itself; **V** is typically unrotated. The rotation is applied in 2D pairs along the head dimension — see [The Math](the-math.md) §3 for the exact formula.

### Putting it together for one position

For token index \(i\):

\[
\mathbf{h}_i^{(\text{after embed})} = E[t_i] + \mathbf{p}_i \quad (\text{additive case})
\]

or, with RoPE, embeddings feed the first block while rotations inject position inside attention. The additive case (sinusoidal or learned) makes the first-block input a **sum** of token identity and position identity; RoPE defers position injection to the attention computation itself, which can be cleaner for relative-distance reasoning `[ROPE-2021 §3]`.

---

## 3. Attention Heads — What Each One Does

Multi-head attention runs **several attention mechanisms in parallel** with **different learned projections** `[VASWANI-2017 §3.2]`. Empirically, heads **specialize**: some track **local syntax**, some implement **semantic retrieval**, some **copy** from context, some support **induction** (repeat structure) `[INDUCTION-2022]`. This specialization is not designed — it emerges from gradient descent because different heads receive different gradient signals based on which token-pair relationships reduce loss most effectively.

### Per-head mechanics (Q / K / V)

For each head \(h\), learned matrices map the hidden state \(\mathbf{x}_i\) at position \(i\) to:

- **Query** \(\mathbf{q}_i^h = W_Q^h \mathbf{x}_i\) — “what am I looking for?”
- **Key** \(\mathbf{k}_j^h = W_K^h \mathbf{x}_j\) — “what do I advertise as matchable content at position \(j\)?”
- **Value** \(\mathbf{v}_j^h = W_V^h \mathbf{x}_j\) — “if you attend here, what vector should I inject?”

Attention weights (scalar per pair \(i,j\)):

\[
a_{ij}^h = \frac{\exp\left(\mathbf{q}_i^h \cdot \mathbf{k}_j^h / \sqrt{d_{\text{head}}}\right)}{\sum_{j' \le i} \exp\left(\mathbf{q}_i^h \cdot \mathbf{k}_{j'}^h / \sqrt{d_{\text{head}}}\right)}
\]

Decoder blocks use a **causal mask**: \(j > i\) is forbidden so future tokens cannot be seen during training or autoregressive generation.

Output at \(i\) for head \(h\):

\[
\mathbf{o}_i^h = \sum_{j \le i} a_{ij}^h \, \mathbf{v}_j^h
\]

Head outputs are **concatenated** and passed through \(W_O\) to return to **\(d_{\text{model}}\)**.

The \(\sqrt{d_{\text{head}}}\) scaling prevents dot products from growing so large that softmax saturates (near one-hot), which would shrink gradients `[VASWANI-2017 §3.2.1]`. Without this scaling, for typical \(d_{\text{head}} = 128\), the variance of dot products grows proportionally with dimension, pushing softmax toward deterministic one-hot outputs and starving non-dominant positions of gradient signal.

### What different heads tend to learn

These labels come from **interpretability research** — notably Anthropic's work on induction heads `[INDUCTION-2022]` and broader mechanistic interpretability studies. Results were established on smaller models; large models are messier but show the same broad families.

**Syntax heads**

- Match **delimiter pairs**: parentheses, brackets, braces, string quotes.
- Track **indentation-like structure** when newline/whitespace tokens exist.
- Maintain **local agreement** (e.g. opening `"""` predicting closing).

They often show **short-range**, **high-precision** attention patterns.

**Semantic heads**

- Link a **variable mention** back to its **binding site** or definition span.
- Align **function name at call site** with **signature** earlier in context.
- Connect **pronouns** or **descriptive phrases** to **antecedents** (in dialogue, instructions, or docs).

These heads often exhibit **longer jumps** when context window allows.

**Copy heads**

- Implement **pointer-like** behavior: attend strongly to a prior substring and **pull its value vectors forward**.
- Critical when the desired output **reproduces** chunks of context: quotations, file paths, hashes, **exact tool arguments**, or **diff-friendly** lines.

For tooling-heavy assistants, copy-like behavior is how models avoid paraphrasing paths into subtly wrong strings—when training and RLHF reward precise adherence.

**Conversation / instruction heads**

- Route **user intent** tokens into the **assistant state**.
- Align assistant continuation with **constraints** (“must call tool”, “answer briefly”).
- Connect **system preamble** norms (tone, safety categories) into token-level decisions.

They overlap with semantic heads but skew toward **role boundaries** and **discourse structure**.

**Induction heads (pattern completion)**

A canonical circuit:

1. Earlier in context: pattern **`A … B`** (e.g. repeated `(task, answer)` pairs).
2. Later: new **`A`** appears.
3. Head attends so that the representation at the **`B` slot** is influenced by **prior `B`** instances.

This is one mechanistic story for **in-context learning**: not gradient descent inside weights at inference time, but **activation-driven retrieval** over the prompt `[INDUCTION-2022 §3]`. Anthropic's research found that induction heads appear early in training (a phase transition around 500–2000 steps in small models) and correlate with a sudden jump in in-context learning ability, suggesting they are a **necessary circuit** rather than an optional optimization `[INDUCTION-2022 §4]`.

### Multi-head as ensemble

Heads **divide labor** because \(d_{\text{head}}\) is smaller than \(d_{\text{model}}\); each head lives in a **lower-dimensional subspace** for comparing queries and keys `[VASWANI-2017 §3.2]`. The original paper found that 8 heads outperformed 1 head of the same total dimension, and performance continued improving up to a point — with diminishing returns beyond a head count that saturates the model's representational needs.

Diversity emerges because gradients allocate different **binding tasks** to different projections. With \(H = 64\) heads and \(d_{\text{head}} = 128\), each head can represent \(128 \times 128 = 16\text{k}\) distinct query-key interaction patterns — but the **combination** of all heads gives the layer \(H\) independent "channels" for routing information across positions. The concatenation and subsequent \(W_O\) projection then **mix** head outputs, allowing cross-head interactions in the residual stream.

**Grouped-Query Attention (GQA)** `[LLAMA2-2023 §3.2]` modifies this: instead of each head having its own \(K, V\) projections, groups of query heads share the same key-value pair. For example, Llama 3 70B uses 64 query heads but only 8 KV heads `[LLAMA3-2024]`, reducing KV-cache memory by 8× while retaining most of the multi-head expressiveness. The quality tradeoff is small because K/V patterns tend to be less diverse than Q patterns across heads.

---

## 4. Feed-Forward Networks — Where Knowledge Lives

Within each block, after attention mixes information across positions, the **position-wise FFN** (often called MLP) updates **each token representation independently**:

\[
\mathrm{FFN}(\mathbf{x}_i) = W_2 \, \sigma(W_1 \mathbf{x}_i + \mathbf{b}_1) + \mathbf{b}_2
\]

Typical shapes:

- \(W_1 \in \mathbb{R}^{(4 d_{\text{model}}) \times d_{\text{model}}}\) (**expand ~4×**)
- \(\sigma\) = **GeLU**, **SiLU/Swish**, or ReLU variants depending on family
- \(W_2\) contracts back to \(d_{\text{model}}\)

**SwiGLU** variants `[LLAMA2-2023 §3.2]` replace the inner activation with **gated** linear pairs: the input is projected through two parallel matrices, one through SiLU activation, and the results are element-wise multiplied before the down-projection. This uses three weight matrices instead of two, adding ~50% more parameters per FFN but empirically improving quality per FLOP. The gating lets the network **selectively suppress** dimensions, acting as a learned feature filter. Llama 2/3, Qwen 2.5, and Mistral all use SwiGLU `[LLAMA2-2023]`, `[QWEN2-2024]`, `[MISTRAL-2023]`. Parameter counts and empirical quality shift accordingly—still “expand, nonlinear mix, contract.”

### What FFNs store

Research via probing and causal interventions suggests that FFNs act as the model's primary **knowledge store** — distinct from attention, which primarily *routes* information between positions:

- **Lexical and factual associations** often route through MLP updates. Causal tracing experiments show that knocking out specific MLP layers can erase factual recall while leaving syntax intact. These associations often route through MLP updates (“Paris ↔ France”, API behaviors).
- **Style and register switches** (code vs prose) combine attention routing **with** MLP feature updates.
- **Tool/schema-shaped computations** can crystallize as **activation patterns** that fire when certain triggers appear (e.g. JSON-ish structure). When the model has been fine-tuned for tool use `[INSTRUCTGPT-2022]`, specific MLP neurons activate in response to tool-triggering patterns.
- **Negation and correction circuits**: when context says "X is **not** Y", MLPs in later layers learn to suppress the default X-to-Y association that earlier layers activated — a form of **iterative refinement** through depth.

Unlike attention, which explicitly compares positions, the FFN is a **key-value associative bottleneck**: each position gets **\(d_{\text{ff}}\)** intermediate dimensions to **superpose** many candidate transformations; training chooses sparse-ish effective circuits inside that width. The FFN accounts for roughly **two-thirds** of a transformer block's parameters `[VASWANI-2017 §3.3]`.

### Analogy that survives engineering scrutiny

- **Attention:** “**Which context tokens should influence me now?**” — **routing / addressing**.
- **FFN:** “**Given what I now represent locally, what update should I apply?**” — **processing / recall-like transforms**.

Neither acts alone: attention **writes cross-token affordances** into the residual; FFN **executes large nonlinear edits** on that enriched vector. The original Transformer paper `[VASWANI-2017]` introduced both as equal partners in each block — and the ratio of compute between them (roughly 1:2 attention:FFN by parameter count) has remained remarkably stable across architectures since 2017.

---

## 5. Residual Connections — How Information Flows

Every sublayer returns \(\mathbf{x} + f(\mathrm{LayerNorm}(\mathbf{x}))\) (Pre-LN) or equivalently adds \(f(\cdot)\) into the stream (ordering differs by variant). The **residual stream** is therefore:

\[
\mathbf{r}_{i}^{(\ell+1)} = \mathbf{r}_{i}^{(\ell)} + \Delta_{\text{attn}}^{(\ell)}(\mathbf{r}^{(\ell)}) + \Delta_{\text{ffn}}^{(\ell)}(\cdots)
\]

(with normalization placements folded into the functions as implemented).

### Why depth works additively

Deep stacks implement **iterative inference**:

1. Early layers **clean token identities**, **local syntax**, **positional scaffolding**.
2. Mid layers **bind entities**, **follow discourse**, **plan multi-token structures**.
3. Late layers **commit** to **surface form**: punctuation shape for JSON/tool calls, closing delimiters, politeness markers.

Because residuals carry forward, **early signals need not be perfectly re-derived later** — they persist unless later layers explicitly overwrite components via large updates `[VASWANI-2017 §5.1]`. This is why transformers can be much deeper than architectures without residuals: gradients flow through the **identity shortcut** even when sublayer gradients vanish, keeping all layers trainable.

### Highway and ramps metaphor

Think of \(\mathbf{r}^{(\ell)}\) as a **multi-lane highway** carrying superposed features (syntax lane, semantics lane, task lane). Attention is an **off-ramp** that **reads other positions** and merges back a summary; FFN is an **off-ramp** into a **wide nonlinear side compute** then merges back.

Interpretability work sometimes **reads subspaces** of the residual as specializing over depth; training does not label those lanes, but gradients organize them. This metaphor is not just pedagogical — it directly maps to how residual stream analysis works in practice: researchers project the residual at each layer onto learned directions and find that **information accumulates monotonically** rather than being destroyed and recreated `[INDUCTION-2022]`.

### Decision accumulation (example timeline)

These layer bands are **illustrative**, not literal boundaries:

- **Layer ~20:** residual encodes **task class** (“user wants filesystem read”, “question about math”).
- **Layer ~40:** residual encodes **chosen affordance** (“call Read tool vs answer from memory”).
- **Layer ~80:** residual emphasizes **token-level detail** (brace-delimited payload, quoting style).

So “understanding” is not one hidden moment—it is **distributed iteration**. Each layer adds a small refinement, and the final representation is the **sum** of all these refinements plus the original embedding. In an 80-layer model `[LLAMA3-2024]`, the residual has passed through 160 sublayers (80 attention + 80 FFN), each contributing its delta.

---

## 6. The Output Head — From Vectors to Tokens

After the final block (often plus final LayerNorm), each position \(i\) has \(\mathbf{h}_i \in \mathbb{R}^{d_{\text{model}}}\).

### Unembedding / LM head

A linear map \(W_U \in \mathbb{R}^{V \times d_{\text{model}}}\) (sometimes **tied** to \(E^\top\) to save parameters) produces **logits**:

\[
\mathbf{z}_i = W_U \mathbf{h}_i, \quad z_{i,k} = \text{score for vocabulary id } k \text{ at position } i
\]

Softmax yields **next-token probabilities** at each step during teacher forcing; at generation time we care about the **final** generated position’s distribution.

### Sampling vs argmax

- **Greedy:** pick \(\arg\max_k z_k\).
- **Sampling:** draw from \(\mathrm{softmax}(\mathbf{z} / T)\) with temperature \(T\), or use top-\(p\)/top-\(k\) truncation.

In practice, temperature \(T\) controls diversity: \(T < 1\) sharpens the distribution (more deterministic), \(T > 1\) flattens it (more creative). Top-\(p\) (nucleus) sampling truncates to the smallest set of tokens whose cumulative probability exceeds \(p\) (commonly 0.9–0.95), discarding the long tail of unlikely tokens. Top-\(k\) simply keeps the \(k\) most probable tokens.

Assistants often use **structured decoding** when emitting tool JSON: constrain tokens to valid syntax (grammar or finite-state masks). Mechanically that’s still “logits → masked softmax → choice.”

### KV-cache (autoregressive inference)

Attention at step \(t\) needs **keys and values** for **all prior positions** \(1..t-1\). Those depend on earlier tokens’ hidden states through projection matrices **\(W_K, W_V\)**.

Observation: when appending one new token, prior tokens’ contributions to **\(K\)** and **\(V\)** **do not change** (weights are fixed; prefix states are fixed).

The KV-cache is one of the most important implementation details for inference performance. Without it, generating \(t\) tokens would require \(O(t^2)\) total attention computation (recomputing all prior positions at each step). With it, each step is incremental. Modern serving systems like vLLM use **PagedAttention** to manage KV-cache memory efficiently, reducing fragmentation by allocating cache in non-contiguous pages `[VLLM-2023]`.

So implementations **cache** each layer’s \(K,V\) tensors for past positions and only compute **new rows** for the latest token. That reduces compute from **\(O(t)\) full-length recomputation** toward **incremental** work per step—while memory still grows **\(O(t)\)** with context length.

### Complexity sketch

- **Prefill** (processing the prompt of length \(L\)): roughly **\(O(L^2)\)** attention material (pairwise compatibilities), times depth.
- **Decode** one more token with cache: **\(O(L)\)** attention memory ops against cached prefix per layer (linear in context), plus FFN cost **\(O(1)\)** per layer on the **single new column**.

Large \(L\) is why **long-context** models stress bandwidth and attention kernels, and why **sparse / sliding / hybrid** attentions exist `[MISTRAL-2023]` (not covered here but motivated by this budget). For a concrete sense of scale: at 128k context on a 70B model, the KV-cache alone can consume **~40 GB** of VRAM (see [Context Window](../docs/context-window.md) §5 for worked arithmetic).

---

## 7. Concrete Walkthrough — One Token Through All Layers

**Scenario:** The model has generated assistant text ending with:

> “The user wants to read a file, so I should **call** …”

We trace the **next** predicted token after **`call`**, assuming the assistant is trained to emit **tool calls** as JSON-like or brace-delimited blobs.

### Step 0 — Tokenization and embedding

Suppose **`call`** is its own token (it often is in English-heavy tokenizers). Its ID indexes row \(E[t_{\text{call}}]\): a **4096-dimensional** vector (example width).

That vector is **generic prior** about “call” across corpora—telephony, function calls, “call to action”—until position encodings and deeper layers contextualize.

### Layers 1–10 — Surface form and local glue

- **Normalize local syntax:** “The user wants …” bracketing, comma cadence.
- **Early heads:** attach **function words** to **content words**, stabilize phrase boundaries.
- **Early FFN:** enrich token with **register** cues (“instruction following”, “assistant voice”).

Mechanically, these layers rely on **syntax heads** `[INDUCTION-2022]` with short-range attention patterns and early FFN layers that activate on common register markers. By ~10, the residual likely reflects **declarative plan language** (“I should”) compatible with **action**, not final JSON yet.

### Layers 11–30 — Semantics and schema alignment

- **Semantic heads:** link **read** ↔ **file** ↔ prior mentions of paths if present in context window.
- **Instruction heads:** bias toward **tool-use policy** learned from RLHF / documentation mixtures—when user intent matches filesystem verbs, **tool invocation** becomes a attractor.
- **Copy heads begin priming** if a literal path appeared earlier (“pull exact substring later”).

Representation shifts from plain English semantics toward **API-ish affordances**. This is where **induction head** circuits `[INDUCTION-2022]` become active — if the model has seen similar tool-call patterns earlier in context, those circuits retrieve the corresponding response patterns.

### Layers 31–50 — Reasoning integration and representational phase change

- Mid-depth layers often perform **global restructuring**: mixing **goal**, **constraints**, and **known arguments**.
- If training rewarded structured calls, circuits emerge that **predict delimiter topology**: opening brace or `<tool>`-like markers compete with continuing English (“the tool named…”).

This is where the model's RLHF training `[INSTRUCTGPT-2022]` has the most visible effect: it shaped these mid-layer circuits to prefer tool calls over verbose natural language when tool use is appropriate. You can picture this as **routing mass** from “natural language continuation” channel into **symbolic / structured** channel.

### Layers 51–70 — Specifics: paths, keys, escaping

- **Long-range heads** scan for **`"/home/…"`**, **`"README.md"`**, or quoted filenames.
- **Copy heads intensify** attention on exact spans for **argument fields**.
- **FFNs implement field fillers**: once “Read” tool schema is implicit, later layers prepare **key tokens** (`path`, quotes, commas).

If context lacked a path, these layers instead prepare **placeholders** or **disambiguation questions**—different basin of attraction.

### Layers 71–80 — Output geometry and convergence

- Late layers **do not invent policy from scratch**; they **shape logits**.
- Representations become **aligned with unembedding directions** for punctuation that begins structured payloads.

Empirically, logits start favoring tokens that **render valid frontiers**: **`{`**, `"`, newline indentations—depending on schema—over tokens like **“the”** or **“a”** which continue prose.

### Output head — logits and selection

\(W_U \mathbf{h}\) assigns every vocabulary item a score. After softmax, mass concentrates on **structured continuations**.

Suppose **`{`** peaks—consistent with JSON objects or similar wrappers:

- That choice **locks surface syntax**; subsequent tokens reshape inside grammar constraints.

**Selected token:** **`{`** — the visible start of a machine-parseable tool call.

### What this walkthrough is really claiming

Not that layer 37 “always does semantics”—rather that **depth supplies iterative steps** where **attention progressively routes context** and **FFNs progressively warp features** until the **unembedding is easy**. Training aligns that iterative dynamical system with **Useful Assistant Behavior™**, including tool formatting.

---

## Closing orientation for rebuilders

If you implement from scratch, your checklist mirrors this doc:

1. **Embeddings + positions** (RoPE wiring matters).
2. **Stack depth** with **Pre-LN residuals**.
3. **Multi-head causal attention** with correct masking and scaling.
4. **SwiGLU or classic FFN** blocks matching parameter targets.
5. **Unembedding** (+ optional weight tying).
6. **KV-cache** path that shares code with training attention but skips recomputation.

Understanding transformers mechanistically means accepting them as **iterated attentive routing plus enormous nonlinear per-token updates**—high-dimensional circuits carved by data, not a single interpretable loop.

For optimization dynamics (how weights become these circuits), see **[Training](training.md)**. For notation-heavy derivations and shapes, see **[The Math](the-math.md)**.

---

## Sources

| ID | Paper / Resource | What it verifies here |
|----|-----------------|----------------------|
| `[VASWANI-2017]` | "Attention Is All You Need" | Scaled dot-product attention, multi-head attention, FFN expand/contract, residual connections, softmax scaling, positional encoding |
| `[PRE-LN-2020]` | "On Layer Normalization in the Transformer Architecture" | Pre-norm vs post-norm placement, training stability |
| `[ROPE-2021]` | "RoFormer: Enhanced Transformer with Rotary Position Embedding" | RoPE formula, rotation matrix, relative position encoding, frequency basis |
| `[LLAMA2-2023]` | "Llama 2: Open Foundation and Fine-Tuned Chat Models" | GQA, RMSNorm, SwiGLU adoption, model scales |
| `[LLAMA3-2024]` | "The Llama 3 Herd of Models" | 8B/70B/405B parameters, 80 layers, 8192 width, 128k vocabulary, 8 KV heads |
| `[QWEN2-2024]` | "Qwen2 Technical Report" | Qwen model family, GQA/SwiGLU/RoPE adoption |
| `[MISTRAL-2023]` | "Mistral 7B" | Sliding window attention, model capabilities at 7B |
| `[INDUCTION-2022]` | "In-context Learning and Induction Heads" (Anthropic) | Head specialization, induction heads, in-context learning mechanism, residual stream analysis |
| `[INSTRUCTGPT-2022]` | "Training language models to follow instructions with human feedback" | RLHF effects on model behavior, tool-use fine-tuning |
| `[VLLM-2023]` | "Efficient Memory Management for Large Language Model Serving with PagedAttention" | KV-cache management, PagedAttention |

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
