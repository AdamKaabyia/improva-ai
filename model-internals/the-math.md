> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](../docs/ai-mechanics.md) | [Context Window](../docs/context-window.md) | [Weak Model Strategies](../docs/weak-model-strategies.md) | [Replication Guide](../docs/replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](transformer-architecture.md) | [Training](training.md) | **The Math**

# The Math — Transformers From Scratch

This note collects the equations and shapes needed to understand or implement a decoder-only transformer (GPT/Llama style). You should know basic calculus (derivatives, chain rule) and linear algebra (matrices, vectors, norms).

---

## 1. Notation

### Scalar hyperparameters

| Symbol | Meaning |
|--------|---------|
| $d_{\text{model}}$ | Width of the residual stream / hidden size |
| $d_k$ | Per-head key/query dimension (often $d_{\text{model}} / h$) |
| $d_v$ | Per-head value dimension (often equal to $d_k$) |
| $h$ | Number of attention heads |
| $N$ | Sequence length (number of tokens in one forward pass) |
| $V$ | Vocabulary size (number of token IDs) |
| $L$ | Number of transformer blocks (layers) |
| $B$ | Batch size |

### Typical shape constraints

$$
d_k = d_v = \frac{d_{\text{model}}}{h}
\quad\text{(standard “concatenate heads” setup)}
$$

Some architectures fix $d_k, d_v$ independently of $d_{\text{model}}$; when they differ, the concatenated head outputs have width $h \cdot d_v$, and a final linear map projects back to $d_{\text{model}}$.

### Tensors and matrix dimensions

Let $X \in \mathbb{R}^{B \times N \times d_{\text{model}}}$ denote the residual stream after embeddings (batch-major). Below, dimensions are written **rows $\times$ columns** for matrices.

| Component | Weight / tensor | Shape |
|-----------|-----------------|-------|
| Token embedding matrix | $E$ | $V \times d_{\text{model}}$ |
| Positional encoding (additive) | $P$ | $N_{\max} \times d_{\text{model}}$ or broadcastable |
| Pre-attention projections | $W_Q, W_K, W_V$ | $d_{\text{model}} \times d_{\text{model}}$ (or $d_{\text{model}} \times (h d_k)$ etc.) |
| Attention output projection | $W_O$ | $d_{\text{model}} \times d_{\text{model}}$ (maps concatenated heads back) |
| FFN (2-layer MLP) | $W_1, W_2$ | $d_{\text{model}} \times d_{\text{ff}}$, $d_{\text{ff}} \times d_{\text{model}}$ |
| SwiGLU FFN | $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ | $d_{\text{model}} \times d_{\text{ff}}$, $d_{\text{model}} \times d_{\text{ff}}$, $d_{\text{ff}} \times d_{\text{model}}$ |
| Layer norm / RMSNorm | $\gamma, \beta$ (LN only) | $d_{\text{model}}$ |
| Output (“LM head”) | Often tied to $E^\top$ or separate $W_{\text{out}}$ | $d_{\text{model}} \times V$ |

### Attention tensor shapes (multi-head, merged heads in the feature dimension)

For one layer, after projections:

$$
Q, K, V \in \mathbb{R}^{B \times N \times d_{\text{model}}}
$$

Reshape/split into heads:

$$
Q_h, K_h, V_h \in \mathbb{R}^{B \times h \times N \times d_k}
$$

Attention output before $W_O$:

$$
\text{Attn\_out} \in \mathbb{R}^{B \times N \times d_{\text{model}}}
$$

---

## 2. Tokenization Math (BPE)

Byte Pair Encoding (BPE) builds a vocabulary by iteratively merging the most frequent adjacent symbol pairs in a corpus [BPE-2016].

### Corpus as sequences of symbols

Let the training corpus be tokenized into an initial sequence of symbols (often UTF-8 bytes or Unicode characters). A **word** or segment is a sequence:

$$
w = (s_1, s_2, \ldots, s_T)
$$

The algorithm maintains **counts** of unordered adjacent pairs inside each word segment.

In practice the initial alphabet is usually small and fixed (for example 256 byte values), so every training document is first represented as a long symbol sequence with a known, reversible mapping back to raw text [BPE-2016]. Bounding merges to **within** pre-segmented units (words or whitespace-delimited spans) keeps pair statistics local and matches common toolchains; the same merge table is then applied at inference to new strings using the same pre-tokenization rules. Splitting the corpus into segments only affects which adjacencies are counted, not the greedy merge-and-replace mechanics.

### Frequency counting

For each adjacent pair $(a, b)$ appearing in the corpus:

$$
\text{count}(a, b) = \sum_{\text{words } w} \#\bigl\{\, i : (s_i, s_{i+1}) = (a,b) \,\bigr\}
$$

Counts are sufficient statistics for the merge objective: only pairwise frequencies matter until the next merge rewrites the corpus [BPE-2016]. After each merge, symbol identities change, so implementations **re-scan** the updated sequences rather than maintaining a multiset of pairs under a closed-form update. Large corpora therefore emphasize efficient counting (streaming, hashing, or batching over shards) because each merge step touches every symbol remaining in the training set.

### Merge selection

At each step, choose the pair with maximum count:

$$
(a^\star, b^\star) = \arg\max_{a,b} \;\text{count}(a,b)
$$

Ties break lexicographically or by first occurrence (implementation-defined).

Choosing the argmax greedily does not globally optimize final vocabulary utility, but it tends to compress recurring morphemes and frequent character combinations early, which is why BPE works well for open-vocabulary LM tokenization [BPE-2016]. Once $(a^\star, b^\star)$ is merged into a new atomic symbol, that symbol can pair with its left and right neighbors in the **next** iteration, so frequent bigrams can chain into longer subword pieces over many steps. Stopping after $M$ merges caps vocabulary size at $|V_{\text{base}}| + M$ and yields a fixed, ordered merge table that encoders and decoders must apply identically.

### Merge algorithm (pseudocode)

```
INPUT: corpus as list of symbol sequences; num_merges M
BUILD vocab Vocab ← set of all distinct starting symbols
INITIALIZE pairs via corpus scan

FOR step = 1 TO M:
    count ← empty map from pair → integer
    FOR EACH word in corpus:
        FOR i = 1 TO length(word)-1:
            pair ← (word[i], word[i+1])
            count[pair] ← count[pair] + 1

    (a, b) ← argmax count[pair] over all pairs with count > 0
    new_symbol ← a ++ b   # concatenate as new atomic symbol

    FOR EACH word in corpus:
        replace every non-overlapping maximal run of (a,b) merged left-to-right:
            ... a b ... → ... new_symbol ...

    Vocab ← Vocab ∪ { new_symbol }
    Record merge rule (a, b) → new_symbol in ordered merge table

OUTPUT: Vocab, ordered merge table
```

**Note:** Replacements are greedy left-to-right so that merged symbols participate in later pairs within the same pass.

### Vocabulary building

- Start with base alphabet (often 256 bytes).
- Each merge adds one new symbol string equal to the concatenation of two previous symbols.
- Final vocabulary size:

$$
|V| = |V_{\text{base}}| + M
$$

The base alphabet defines the **byte or character IDs** that always exist; merge rules extend this with composite IDs whose string expansions are implicit in the merge table [BPE-2016]. Training often reserves special tokens (padding, beginning/end of sequence) by carving out unused base IDs or prepending rows to the embedding matrix before BPE merges are applied at the text level. The ordered list of merges is the serialized artifact you ship with the model: vocabulary size, id-to-bytes map, and merge priority together determine exactly which substring gets which token id at inference.

### Encoding (text → token IDs)

```
INPUT: string text; learned merge rules in application order; symbol→id map
TOKENIZE text into base symbol sequence S (same convention as training)
FOR EACH merge (a,b)→new_symbol in order:
    greedily replace occurrences of adjacent (a,b) in S with new_symbol
MAP final symbols in S to IDs using vocabulary
OUTPUT: list of token IDs
```

### Decoding (token IDs → text)

```
INPUT: list of token IDs; id→symbol map (inverse vocab)
FOR EACH id:
    append corresponding symbol string (often UTF-8 bytes) to buffer
CONCATENATE buffer → raw bytes / string
OUTPUT: reconstructed text (may need UTF-8 decode)
```

BPE is **lossless** over the training alphabet when decoding merges the symbol strings exactly [BPE-2016].

---

## 3. Embeddings

### Token embedding (lookup)

Let $\mathrm{id} \in \{0, \ldots, V-1\}$ be a token ID. With embedding matrix $E \in \mathbb{R}^{V \times d_{\text{model}}}$, row $E_{\mathrm{id}, :}$ is the embedding vector:

$$
\mathbf{e}_{\mathrm{id}} = E_{\mathrm{id}, :}^\top \in \mathbb{R}^{d_{\text{model}}}
$$

For a sequence of IDs $\mathrm{id}_{1:N}$, stack rows:

$$
X^{(0)}_{b, t, :} = E_{\mathrm{id}_{b,t}, :} \quad\in \mathbb{R}^{d_{\text{model}}}
$$

### Positional embedding — sinusoidal (original Transformer)

This additive scheme is the original Transformer positional encoding [VASWANI-2017]. For position $t \in \{1, \ldots, N\}$ and dimension index $i \in \{0, \ldots, d_{\text{model}}-1\}$, define

$$
PE_{t, 2i} = \sin\!\left(\frac{t}{10000^{\,2i/d_{\text{model}}}}\right),
\qquad
PE_{t, 2i+1} = \cos\!\left(\frac{t}{10000^{\,2i/d_{\text{model}}}}\right).
$$

Equivalently, with angular frequencies $\omega_i = 1 / 10000^{\,2i/d_{\text{model}}}$:

$$
PE_{t, 2i} = \sin(t \, \omega_i), \qquad PE_{t, 2i+1} = \cos(t \, \omega_i).
$$

Add to token embeddings:

$$
X^{(0)}_{b,t} \leftarrow X^{(0)}_{b,t} + PE_{t,:}.
$$

### Rotary Position Embedding (RoPE)

RoPE [ROPE-2021] applies a **position-dependent rotation** to pairs of dimensions in the **query and key** spaces (not additive on $X$). Split $d_k$ into $d_k/2$ planes; for each plane $m \in \{0, \ldots, d_k/2 - 1\}$ and position $t$, define angle

$$
\omega_m = 10000^{-2m/d_k}, \qquad
\theta_{t,m} = t \, \omega_m,
\qquad m \in \{0, \ldots, d_k/2 - 1\}.
$$

(Implementations often precompute $\cos(t\omega_m)$ and $\sin(t\omega_m)$; base $10000$ and exponent spacing may be tuned for **context extension**.)

For a 2D sub-vector $\mathbf{z} = (z_1, z_2)^\top$ in that plane,

$$
R(\theta_{t,m})\,\mathbf{z} =
\begin{pmatrix}
\cos\theta_{t,m} & -\sin\theta_{t,m} \\
\sin\theta_{t,m} & \phantom{-}\cos\theta_{t,m}
\end{pmatrix}
\begin{pmatrix} z_1 \\ z_2 \end{pmatrix}.
$$

Stacking all planes gives a block-diagonal orthogonal matrix $R_t \in \mathbb{R}^{d_k \times d_k}$.

Apply:

$$
\mathbf{q}'_t = R_t \, \mathbf{q}_t, \qquad \mathbf{k}'_t = R_t \, \mathbf{k}_t.
$$

**Why relative positions appear:** dot products satisfy

$$
(\mathbf{q}'_t)^\top \mathbf{k}'_s
= \mathbf{q}_t^\top R_t^\top R_s \, \mathbf{k}_s
= \mathbf{q}_t^\top R_{s-t} \, \mathbf{k}_s
$$

(because plane rotations compose: $R_t^\top R_s = R_{s-t}$), so attention scores depend on **$s - t$**, not absolute $t,s$ alone.

**Context extension:** longer contexts need stable angles; practitioners often **scale base frequencies** (e.g., multiply $\omega_m$ by a factor, or choose a larger $\theta_{\min}$) or apply YaRN-style interpolation so angles trained at length $N_{\text{train}}$ behave at $N_{\text{test}} > N_{\text{train}}$.

---

## 4. Attention

### Linear projections

For token representations $X \in \mathbb{R}^{B \times N \times d_{\text{model}}}$ [VASWANI-2017]:

$$
Q = X W_Q + b_Q, \quad
K = X W_K + b_K, \quad
V = X W_V + b_V
$$

(often $b_Q=b_K=b_V=0$). Shapes: $W_Q, W_K, W_V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$, so $Q,K,V \in \mathbb{R}^{B \times N \times d_{\text{model}}}$ before splitting heads.

### Scaled dot-product attention (single head)

For queries $Q \in \mathbb{R}^{N \times d_k}$, keys $K \in \mathbb{R}^{N \times d_k}$, values $V \in \mathbb{R}^{N \times d_v}$ [VASWANI-2017]:

$$
\text{Attention}(Q,K,V)
= \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
\quad\in \mathbb{R}^{N \times d_v}.
$$

With explicit indices (row $i$ attends over positions $j$):

$$
S_{ij} = \frac{1}{\sqrt{d_k}} \sum_{r=1}^{d_k} Q_{ir} K_{jr},
\qquad
\alpha_{ij} = \frac{\exp(S_{ij})}{\sum_{j'=1}^{N} \exp(S_{ij'})},
\qquad
\text{output}_{i,:} = \sum_{j=1}^{N} \alpha_{ij}\, V_{j,:}.
$$

### Softmax

For logits $\mathbf{z} \in \mathbb{R}^N$ [VASWANI-2017]:

$$
\text{softmax}(\mathbf{z})_i = \frac{\exp(z_i)}{\sum_{j=1}^{N} \exp(z_j)}.
$$

**Properties:** For any scalar $c$, $\mathrm{softmax}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z} + c \mathbf{1})$ (shift invariance), so implementations subtract $\max_j z_j$ for numerical stability without changing the output. The Jacobian $\partial \,\mathrm{softmax}(\mathbf{z}) / \partial \mathbf{z}$ has rows that sum to zero and is $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ with $\mathbf{p}=\mathrm{softmax}(\mathbf{z})$; when $\mathbf{p}$ is nearly one-hot, gradients w.r.t. logits become small for non-argmax classes, which is why attention logits are kept in a moderate range via scaling.

**Why $\sqrt{d_k}$ scaling:** entries of $Q K^\top$ are sums of $d_k$ products of roughly zero-mean, bounded-variance terms, so their magnitude grows like $\mathcal{O}(\sqrt{d_k})$ (heuristic variance argument). Without scaling, logits become large, $\mathrm{softmax}$ saturates near one-hot, and gradients through softmax shrink (**vanishing gradients** in attention) [VASWANI-2017].

### Multi-head attention

Split projected $Q,K,V$ into $h$ heads [VASWANI-2017]. For batch $b$, head $\ell$, positions $i,j$:

$$
S^{(\ell)}_{b,i,j}
= \frac{1}{\sqrt{d_k}}
\bigl\langle Q_{b,\ell,i,:},\, K_{b,\ell,j,:} \bigr\rangle,
\qquad
A^{(\ell)}_{b,:,:} = \mathrm{softmax}_j\, S^{(\ell)}_{b,:,:},
$$

$$
O^{(\ell)}_{b,i,:} = \sum_{j=1}^{N} A^{(\ell)}_{b,i,j}\, V_{b,\ell,j,:}
\in \mathbb{R}^{d_v}.
$$

Concatenate heads along the feature axis:

$$
\mathrm{Concat}(O^{(1)}, \ldots, O^{(h)}) \in \mathbb{R}^{N \times (h d_v)},
$$

then project:

$$
\text{MHA}(X) = \mathrm{Concat}(O^{(1)}, \ldots, O^{(h)})\, W_O + b_O,
$$

with $W_O \in \mathbb{R}^{(h d_v) \times d_{\text{model}}}$, output in $\mathbb{R}^{N \times d_{\text{model}}}$.

### Causal masking (decoder self-attention)

For autoregressive models, position $i$ may not attend to $j > i$ [VASWANI-2017]. Set masked logits to $-\infty$ **before** softmax:

$$
\tilde{S}_{ij} =
\begin{cases}
S_{ij}, & j \le i, \\
-\infty, & j > i,
\end{cases}
\qquad
A_{ij} = \mathrm{softmax}_j(\tilde{S}_{ij}).
$$

Numerically, replace $-\infty$ with a large negative constant for floating-point stability.

### Grouped-Query Attention (GQA)

GQA reduces KV heads relative to query heads [LLAMA2-2023]. Let $h_Q$ be the number of query heads and $h_{KV}$ the number of key/value head groups, with $h_Q = r \cdot h_{KV}$ for integer replication factor $r$.

- Compute $Q$ with shape reflecting $h_Q$ heads.
- Compute **fewer** $K,V$ heads ($h_{KV}$), then **broadcast** each K/V head across $r$ query heads:

$$
K^{\text{expanded}}_{b,\ell,:,:}
= K^{\text{base}}_{b,\lfloor (\ell-1)/r \rfloor,:,:},
\quad
V^{\text{expanded}}_{b,\ell,:,:}
= V^{\text{base}}_{b,\lfloor (\ell-1)/r \rfloor,:,:}.
$$

Attention is unchanged per head; **fewer** unique K/V projections ⇒ fewer parameters and smaller KV cache.

---

## 5. Feed-Forward Network

### Two-layer MLP

For $\mathbf{x} \in \mathbb{R}^{d_{\text{model}}}$, weight matrices $W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$, biases optional [VASWANI-2017]:

$$
\mathrm{FFN}(\mathbf{x})
= \sigma(\mathbf{x} W_1 + \mathbf{b}_1)\, W_2 + \mathbf{b}_2
$$

where $\sigma$ is a nonlinear activation (ReLU, GELU, etc.). Shapes: hidden $\mathbf{h} \in \mathbb{R}^{d_{\text{ff}}}$, output $\in \mathbb{R}^{d_{\text{model}}}$.

### SwiGLU (used in Llama / PaLM-style models)

SwiGLU as used in Llama-family stacks [LLAMA2-2023].

Swish / SiLU:

$$
\mathrm{silu}(u) = u \cdot \sigma_{\text{sigmoid}}(u)
= \frac{u}{1 + e^{-u}}.
$$

SwiGLU:

$$
\mathrm{FFN}_{\text{SwiGLU}}(\mathbf{x})
=
\bigl(\mathrm{silu}(\mathbf{x} W_{\text{gate}} + \mathbf{b}_{\text{gate}})
\odot (\mathbf{x} W_{\text{up}} + \mathbf{b}_{\text{up}})\bigr)
\, W_{\text{down}}
+ \mathbf{b}_{\text{down}}.
$$

Shapes: $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$, $W_{\text{down}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$, $\odot$ elementwise.

### Parameter count example ($d_{\text{model}} = 4096$)

**Classical 2-matrix FFN** (ignore biases):

$$
\text{params} = d_{\text{model}} d_{\text{ff}} + d_{\text{ff}} d_{\text{model}}
= 2\, d_{\text{model}} d_{\text{ff}}.
$$

Choosing $d_{\text{ff}} = 8192$:

$$
2 \cdot 4096 \cdot 8192 = 67{,}108{,}864 \approx 67\text{M parameters per layer}.
$$

**SwiGLU** (three matrices up-projection + down):

$$
\text{params} \approx 2\, d_{\text{model}} d_{\text{ff}} + d_{\text{ff}} d_{\text{model}}
= 3\, d_{\text{model}} d_{\text{ff}}.
$$

The same $d_{\text{ff}}$ yields $\tfrac{3}{2}$ times more FFN parameters than the classical 2-layer MLP.

---

## 6. Layer Normalization

Let $\mathbf{x} \in \mathbb{R}^{d_{\text{model}}}$ be one token vector; LN normalizes across features.

### LayerNorm

$$
\mu = \frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}} x_j,
\qquad
\sigma^2 = \frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}} (x_j - \mu)^2,
$$

$$
\hat{x}_j = \frac{x_j - \mu}{\sqrt{\sigma^2 + \varepsilon}},
\qquad
\mathrm{LayerNorm}(\mathbf{x})_j = \gamma_j \hat{x}_j + \beta_j.
$$

Learnable $\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^{d_{\text{model}}}$, small $\varepsilon > 0$.

### RMSNorm (often used in Llama)

RMSNorm [LLAMA2-2023] (often replaces LayerNorm in Llama-style decoders):

$$
\text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{j=1}^{d_{\text{model}}} x_j^2 + \varepsilon},
\qquad
\mathrm{RMSNorm}(\mathbf{x})_j = \gamma_j \,\frac{x_j}{\text{RMS}(\mathbf{x})}.
$$

No $\beta$ term in the common formulation.

### Pre-norm vs post-norm

**Post-norm (original Transformer):** [VASWANI-2017]

$$
\mathbf{y} = \mathrm{LayerNorm}\bigl(\mathbf{x} + \mathrm{Sublayer}(\mathbf{x})\bigr).
$$

**Pre-norm (common in modern LMs):**

$$
\mathbf{y} = \mathbf{x} + \mathrm{Sublayer}\bigl(\mathrm{LayerNorm}(\mathbf{x})\bigr).
$$

Pre-norm tends to train more stably (better gradient scaling early in depth) [PRE-LN-2020].

---

## 7. The Full Forward Pass

### Combined recursion (pre-norm decoder block)

Pre-norm residual layout is the common modern default [PRE-LN-2020]; attention and FFN sublayers follow the Transformer block pattern [VASWANI-2017]. Let $\mathrm{MHA}$ be masked multi-head self-attention; $\mathrm{FFN}$ the feed-forward. For layer $\ell = 1,\ldots,L$:

$$
\mathbf{x}^{(\ell)}_{\text{mid}}
= \mathbf{x}^{(\ell-1)}
 + \mathrm{MHA}\!\bigl(\mathrm{LN}(\mathbf{x}^{(\ell-1)})\bigr),
$$

$$
\mathbf{x}^{(\ell)}
= \mathbf{x}^{(\ell)}_{\text{mid}}
 + \mathrm{FFN}\!\bigl(\mathrm{LN}(\mathbf{x}^{(\ell)}_{\text{mid}})\bigr).
$$

Final layer norm and logits:

$$
\mathbf{h}_{t} = \mathrm{LN}(\mathbf{x}^{(L)}_{t}),
\qquad
\boldsymbol{\ell}_{t} = \mathbf{h}_{t} \, W_{\text{out}} \quad\in \mathbb{R}^{V},
$$

$$
\mathbf{p}_{t} = \mathrm{softmax}(\boldsymbol{\ell}_{t}) \quad\text{(distribution over next token)}.
$$

The linear map $W_{\text{out}}$ plus softmax matches the output projection described for language modeling in the original Transformer decoder stack [VASWANI-2017].

### Pseudocode (~30 lines, NumPy-style)

```python
def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=axis, keepdims=True)

def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    return gamma * x_hat + beta

def causal_attention(Q, K, V):  # (N, d_k), (N, d_k), (N, d_v)
    dk = Q.shape[1]
    scores = (Q @ K.T) / np.sqrt(dk)
    scores = np.triu(np.full_like(scores, -np.inf), k=1) + scores
    return softmax(scores, axis=-1) @ V

def multi_head_self_attn(ln_x, Wq, Wk, Wv, Wo, h):
    N, dm = ln_x.shape
    dk = dm // h
    Q = ln_x @ Wq; K = ln_x @ Wk; V = ln_x @ Wv
    Q = Q.reshape(N, h, dk).transpose(1, 0, 2)  # (h, N, dk)
    K = K.reshape(N, h, dk).transpose(1, 0, 2)
    V = V.reshape(N, h, dk).transpose(1, 0, 2)
    heads = []
    for hi in range(h):
        heads.append(causal_attention(Q[hi], K[hi], V[hi]))
    concat = np.concatenate(heads, axis=1)       # (N, dm)
    return concat @ Wo

def transformer_forward(ids, E, blocks, ln_f, W_out, L, h):
    x = E[ids]
    for l in range(L):
        ln = layer_norm(x, blocks[l]['ln1_g'], blocks[l]['ln1_b'])
        attn_out = multi_head_self_attn(
            ln, blocks[l]['WQ'], blocks[l]['WK'],
            blocks[l]['WV'], blocks[l]['WO'], h)
        x = x + attn_out
        ln2 = layer_norm(x, blocks[l]['ln2_g'], blocks[l]['ln2_b'])
        h_mid = gelu(ln2 @ blocks[l]['W1']) @ blocks[l]['W2']
        x = x + h_mid
    h_final = layer_norm(x, ln_f['g'], ln_f['b'])
    logits = h_final @ W_out
    return logits, softmax(logits, axis=-1)
```

(RoPE applies inside `Q`/`K` formation; SwiGLU replaces `gelu·W1·W2`; swap `layer_norm` for `rms_norm` as needed.)

---

## 8. Loss Function and Training

Language modeling trains the model to match the empirical next-token distribution via the usual softmax output head [VASWANI-2017].

### Cross-entropy (vector form)

Let $\mathbf{y}_{\text{true}}$ be the one-hot target and $\mathbf{y}_{\text{pred}} = \hat{\mathbf{p}}$ the predicted probabilities (same length $V$). Then

$$
\mathcal{L} = -\sum_{v=1}^{V} y_{\text{true},v} \,\log(y_{\text{pred},v}) = -\mathbf{y}_{\text{true}}^\top \log(\mathbf{y}_{\text{pred}}),
$$

elementwise $\log$ on $\mathbf{y}_{\text{pred}}$.

Writing the loss as an inner product emphasizes that CE is linear in the **true** distribution: only coordinates where $y_{\text{true},v}>0$ contribute. If the target is a **distribution** (soft labels from distillation or label smoothing), the same formula applies with $\mathbf{y}_{\text{true}}$ normalized to probabilities. Minimizing CE under a fixed dataset is equivalent (up to an additive constant) to minimizing KL divergence from data empirical distribution to the model, which is why cross-entropy is the default next-token objective for autoregressive LMs.

### One-hot / sparse cross-entropy

For one position with true class $c \in \{1,\ldots,V\}$ and predicted probabilities $\hat{\mathbf{p}}$:

$$
\mathcal{L}_{\text{CE}} = -\sum_{v=1}^{V} y_v \log \hat{p}_v = -\log \hat{p}_c,
$$

where $y_v = \mathbb{1}[v=c]$.

Implementations never materialize the full one-hot vector: they index the log-probability at $c$ directly as `log p[c]`, which saves memory and avoids multiplying by zeros. Mini-batch code typically packs targets as an integer tensor of shape $(B,N)$ and calls fused `cross_entropy` / `sparse_softmax_cross_entropy` kernels that combine softmax, log, and negative sampling of the correct index in one pass.

### From logits (numerically stable)

If logits are $\boldsymbol{\ell}$, $\hat{\mathbf{p}} = \mathrm{softmax}(\boldsymbol{\ell})$:

$$
\mathcal{L}_{\text{CE}}(\boldsymbol{\ell}, c)
= -\log \frac{\exp(\ell_c)}{\sum_{v} \exp(\ell_v)}
= -\ell_c + \log\sum_{v=1}^{V} \exp(\ell_v).
$$

The `log-sum-exp` term is the log-partition function; it is evaluated with the same max-shift trick as softmax so that exponentials stay finite. Autodiff libraries therefore implement **log-softmax** plus a gather of the target class, which avoids computing $\hat{\mathbf{p}}_c$ explicitly and matches the backward $(\hat{\mathbf{p}} - \mathbf{y})$ in one fused step.

### Averaged over tokens

For batch size $B$, sequence length $N$, targets $c_{b,t}$:

$$
\mathcal{L}
= \frac{1}{BN} \sum_{b=1}^{B} \sum_{t=1}^{N}
\mathcal{L}_{\text{CE}}\bigl(\boldsymbol{\ell}_{b,t},\, c_{b,t}\bigr).
$$

Often the final position is skipped or masked depending on shifting for next-token prediction.

### Perplexity

$$
\text{PPL} = \exp(\mathcal{L}).
$$

Interpretation: if $\mathcal{L}$ is average negative log-probability per token (nats if $\ln$; use matching base), perplexity is the effective branching factor—“how many equiprobable choices” would give the same uncertainty.

In practice, **lower PPL is better** on the same tokenizer and evaluation slice; benchmarks report token-level PPL on held-out corpora (often WikiText, LAMBADA-style cloze, or custom validation splits). Because PPL is monotone in loss, papers and dashboards quote both: loss for optimization curves, PPL for an intuitive scale. Comparing PPL across models requires matching context length, stride, and whether positions are masked—for LMs, always align whether $\mathcal{L}$ averages over **all** predicted positions or only non-padded tokens.

---

## 9. Backpropagation

### Chain rule

If $y = f(z)$ and $z = g(x)$,

$$
\frac{\partial y}{\partial x}
= \frac{\partial y}{\partial z}\,\frac{\partial z}{\partial x}.
$$

This scalar case is the template for reverse-mode AD: each edge in the graph multiplies a **local** derivative by the incoming adjoint. With several intermediate variables, use the multivariate chain rule—for example if $y=f(u,v)$, $u=g(x)$, $v=h(x)$, then $\mathrm{d}y/\mathrm{d}x = (\partial f/\partial u)(\mathrm{d}u/\mathrm{d}x) + (\partial f/\partial v)(\mathrm{d}v/\mathrm{d}x)$, which is why split paths **sum** their gradient contributions at forks.

In vector form: Jacobians multiply along the computation graph—$\partial \mathbf{y}/\partial \mathbf{x} = (\partial \mathbf{y}/\partial \mathbf{z})(\partial \mathbf{z}/\partial \mathbf{x})$ under appropriate shapes. Backprop stores activations at forward time and applies **vector–Jacobian products** (VJPs) in reverse mode so deep networks avoid forming full Jacobian matrices explicitly at every layer.

### Gradient through softmax + cross-entropy

Let $\hat{\mathbf{p}} = \mathrm{softmax}(\boldsymbol{\ell})$ and loss $\mathcal{L} = -\sum_v y_v \log \hat{p}_v$. Then

$$
\frac{\partial \mathcal{L}}{\partial \ell_v} = \hat{p}_v - y_v.
$$

So the upstream gradient of logits is **prediction minus target** — the central simplification for softmax classification heads [VASWANI-2017].

### Gradient through softmax alone

Let $\mathbf{s} = \mathrm{softmax}(\mathbf{z})$, upstream derivative $\frac{\partial L}{\partial s_i} = g_i$. Then

$$
\frac{\partial L}{\partial z_j}
= \sum_{i} g_i \,\frac{\partial s_i}{\partial z_j}
= s_j \left(g_j - \sum_{i} g_i s_i\right).
$$

Jacobian form:

$$
\frac{\partial \mathbf{s}}{\partial \mathbf{z}}
= \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top.
$$

### Attention backward (concept)

Attention mixes values with coefficients $\alpha_{ij} = \partial\, (\cdot) / \partial\, \text{logits}$ through softmax. Gradients flow to logits:

$$
\frac{\partial L}{\partial S_{ij}}
= \sum_{r} \frac{\partial L}{\partial A_{ir}}\,
\frac{\partial A_{ir}}{\partial S_{ij}},
$$

and through $S = Q K^\top / \sqrt{d_k}$ into $Q,K,V$ via matrix calculus:

$$
\frac{\partial L}{\partial Q}
= \frac{1}{\sqrt{d_k}}\,\frac{\partial L}{\partial S}\, K,
\quad
\frac{\partial L}{\partial K}
= \frac{1}{\sqrt{d_k}}\,\left(\frac{\partial L}{\partial S}\right)^\top Q,
$$

$$
\frac{\partial L}{\partial V}
= A^\top \frac{\partial L}{\partial O}.
$$

### Residual connections

$$
\mathbf{y} = \mathbf{x} + F(\mathbf{x})
\quad\Rightarrow\quad
\frac{\partial L}{\partial \mathbf{x}}
= \frac{\partial L}{\partial \mathbf{y}}
 + \frac{\partial L}{\partial \mathbf{y}}\,\frac{\partial F}{\partial \mathbf{x}}.
$$

The identity shortcut carries $\frac{\partial L}{\partial \mathbf{y}}$ directly backward — **mitigating vanishing gradients** through depth because at least one path per layer has Jacobian contribution $\mathbf{I}$.

---

## 10. Optimization

Let parameters be $\boldsymbol{\theta}$, learning rate $\eta_t$, mini-batch loss gradient $\mathbf{g}_t = \nabla_{\boldsymbol{\theta}} \mathcal{L}_t$.

### Adam (moment estimates)

With hyperparameters $\beta_1, \beta_2 \in [0,1)$, $\varepsilon > 0$:

$$
\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1-\beta_1)\,\mathbf{g}_t,
\qquad
\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1-\beta_2)\,\mathbf{g}_t \odot \mathbf{g}_t.
$$

Bias correction:

$$
\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^{\,t}},
\qquad
\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^{\,t}}.
$$

Adam update (standard):

$$
\boldsymbol{\theta}_{t+1}
= \boldsymbol{\theta}_t
 - \eta_t \,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \varepsilon}.
$$

### AdamW (decoupled weight decay)

AdamW fixes the interaction of L2-style penalty with Adam’s adaptive learning rates by **decoupling** weight decay from the denominator in the update [ADAMW-2019].

Separate weight decay $\lambda$ applied to **parameters**, not to the adaptive denominator:

$$
\boldsymbol{\theta}_{t+1}
= \boldsymbol{\theta}_t
 - \eta_t \!\left(
\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \varepsilon}
 + \lambda \boldsymbol{\theta}_t
\right).
$$

Equivalently: Adam step on $\mathbf{g}_t$, then **subtract** $\eta_t \lambda \boldsymbol{\theta}_t$.

### Warmup + cosine decay (schedule)

Let $T_{\text{warm}}$ be warmup steps, $T_{\max}$ total steps for the cosine phase, $\eta_{\min}$ minimum LR, $\eta_{\max}$ peak after warmup.

**Linear warmup** ($t \le T_{\text{warm}}$):

$$
\eta_t = \eta_{\max} \cdot \frac{t}{T_{\text{warm}}}.
$$

**Cosine decay** for $t \ge T_{\text{warm}}$:

$$
\eta_t
= \eta_{\min}
 + \frac{1}{2}\bigl(\eta_{\max} - \eta_{\min}\bigr)
\left(
1 + \cos\!\left(
\pi \,\frac{t - T_{\text{warm}}}{T_{\max} - T_{\text{warm}}}
\right)
\right).
$$

(variants: restart cosine, cycle lengths, polynomial decay.)

### Gradient clipping

Global norm clip threshold $\tau > 0$:

$$
\|\mathbf{g}\|_2 \leftarrow \min\!\left(1,\,\frac{\tau}{\|\mathbf{g}\|_2}\right)\|\mathbf{g}\|_2,
$$

then optimizer step uses clipped $\mathbf{g}$.

Large language-model training can produce occasional **gradient spikes** (loss outliers, sharp batches). Global norm clipping rescales the entire parameter gradient vector when its $\ell_2$ norm exceeds $\tau$, which limits single-step parameter changes without per-coordinate micromanagement. Typical global thresholds are on the order of **1.0** (often in the range **0.5–2.0**), tuned with model width, precision (FP16 may clip more aggressively), and whether loss scaling is used; some recipes clip **per-matrix** norms instead, but global clipping is the common default in Transformer codebases.

### Batch size and gradient accumulation

True mini-batch size $B_{\text{large}}$ simulated with micro-batch $B_{\text{micro}}$ and accumulation steps $S$:

$$
B_{\text{large}} = S \cdot B_{\text{micro}}.
$$

Accumulate:

$$
\tilde{\mathbf{g}} = \frac{1}{S}\sum_{s=1}^{S} \mathbf{g}^{(s)},
$$

(optionally scale each $\mathbf{g}^{(s)}$ consistently with loss averaging). One optimizer step per $S$ micro-batches **matches larger-batch gradients** under independence assumptions while fitting memory.

---

## 11. From Math to Running Model

### Quantization

Post-training and training-time quantization reduce memory bandwidth footprint; weight-only **4-bit** methods such as GPTQ fit in this picture [GPTQ-2023].

Store weights / activations in fewer bits:

- **FP16 / BF16:** narrower floats; often minimal accuracy loss with loss scaling (FP16 training).
- **INT8:** affine maps per tensor (weights activations):

$$
q = \mathrm{round}\!\left(\frac{x}{s}\right) + z,
\qquad
x \approx s\,(q - z),
$$

with scale $s$ and zero-point $z$; matrix multiply uses integer kernels.

- **INT4:** same idea with 4-bit codes; group-wise scales common (GPTQ, AWQ) [GPTQ-2023].

Tradeoff: **lower precision ⇒ smaller memory / faster ops ⇒ possible accuracy drop**.

### KV-cache

KV-cache layout and batching strategies (e.g., paging non-contiguous attention blocks) are critical for multi-user inference serving [VLLM-2023].

At decode step $t$, keys and values for past positions $1,\ldots,t-1$ are fixed. Cache:

$$
K_{:,:,1:t-1}, \quad V_{:,:,1:t-1}.
$$

Only compute new $Q_{:,:,t}$ (and new K,V slices for position $t$), append to cache, compute attention row for token $t$:

$$
S_{t,j} = \frac{\langle Q_t, K_j\rangle}{\sqrt{d_k}}, \quad j \le t.
$$

Complexity drops from $\mathcal{O}(N^2)$ full recompute per step to $\mathcal{O}(t)$ per new token for attention over history (still linear memory in $t$ for KV).

### Speculative decoding

Speculative decoding [SPEC-DECODE-2023] couples a **draft** model that quickly proposes several continuation tokens with a **target** model that scores those proposals in one (batched) forward. Concretely, the draft samples $x_{t+1}, x_{t+2}, \ldots$; the target supplies its conditional distributions along that prefix. Token $x_{t+i}$ is **accepted** with probability $\min\bigl(1,\, p_{\text{target}}(x_{t+i}\mid \text{prefix})/p_{\text{draft}}(x_{t+i}\mid \text{prefix})\bigr)$ in the usual construction; if rejected, a substitute token is drawn from a residual distribution so the **marginal over outputs matches sampling from the target alone**. A single target forward can thus validate many draft steps when agreement is high.

Rough speedup factor often **2–3×** when draft aligns well with target, bounded by acceptance rate and batch parallelism — purely inference-time; training objective unchanged. Tree-based variants batch multiple speculative branches; the central idea remains **speculate cheaply, verify in parallel, accept as long as the target would have assigned high mass to the draft’s picks**.

---

*End of math reference.*

## Sources

| ID | Topic |
|----|--------|
| `[ADAMW-2019]` | AdamW (decoupled weight decay) |
| `[BPE-2016]` | BPE tokenization |
| `[GPTQ-2023]` | Quantization (esp. low-bit / GPTQ-style weight compression) |
| `[LLAMA2-2023]` | RMSNorm, SwiGLU, Grouped-Query Attention |
| `[PRE-LN-2020]` | Pre-LayerNorm vs post-LayerNorm |
| `[ROPE-2021]` | Rotary Position Embeddings |
| `[SPEC-DECODE-2023]` | Speculative decoding |
| `[VASWANI-2017]` | Transformer attention, softmax/FFN, sinusoidal PE, LM head |
| `[VLLM-2023]` | KV-cache / serving-oriented cache management |

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
