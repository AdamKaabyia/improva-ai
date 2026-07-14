> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](../docs/ai-mechanics.md) | [Context Window](../docs/context-window.md) | [Weak Model Strategies](../docs/weak-model-strategies.md) | [Replication Guide](../docs/replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](transformer-architecture.md) | **Training** | [The Math](the-math.md)

# How Language Models Are Trained

This document walks from raw text to a deployed assistant that can call tools. It is written for someone who may need to **train or adapt models with limited hardware**, including scenarios where large-scale pre-training is impossible but **open-weight checkpoints** are still available as ordinary files.

---

## 1. The Training Stack Overview

Modern chat assistants are not produced by a single training step. They are a **pipeline**: each stage specializes the same neural network for a narrower job. Earlier stages create general competence; later stages shape behavior, preferences, and interfaces (like JSON tool calls) [INSTRUCTGPT-2022].

### End-to-end ASCII diagram

```
┌─────────────┐     ┌──────────────────┐     ┌───────────────┐     ┌─────┐     ┌─────────────────┐     ┌────────────────────────┐     ┌─────────────────┐
│  Raw Data   │ ──► │ Tokenizer Train  │ ──► │ Pre-training  │ ──► │ SFT │ ──► │ RLHF / Alignment │ ──► │ Tool-use Fine-tuning   │ ──► │ Deployed Model  │
│ (web, code, │     │ (BPE merges on   │     │ next-token    │     │ chat │     │ prefs, safety,   │     │ schemas, calling style │     │ (weights +      │
│ books, …)   │     │ huge corpora)    │     │ prediction    │     │ pairs│     │ style tuning)    │     │ multi-step patterns)   │     │ runtime stack)  │
└─────────────┘     └──────────────────┘     └───────────────┘     └─────┘     └─────────────────┘     └────────────────────────┘     └─────────────────┘
       │                      │                       │              │                  │                            │
       └──────────────────────┴───────────────────────┴──────────────┴──────────────────┴────────────────────────────┘
                                          Each stage builds on the last
```

### How to read this pipeline

- **Each stage builds on the last.** You cannot do RLHF on random initialization; you need a base model that already speaks language. Tool-use fine-tuning almost always assumes you already have something that follows instructions reasonably well (often post-SFT / post-alignment).
- **You can enter at any checkpoint.** In practice almost nobody trains tokenizers or base models from scratch outside large labs. You typically **download** a tokenizer plus weights after pre-training (and often after SFT/alignment), then add your own adapter or fine-tune.
- **Skipping stages is normal.** See [Section 7 — What You Can Skip](#7-what-you-can-skip).

Read the diagram left-to-right as **increasing specialization** and **decreasing data volume**: early boxes ingest enormous unlabeled text; later boxes ingest comparatively tiny curated sets (demos, rankings, tool transcripts) that reweight already-learned representations rather than re-deriving language from scratch. Matching **inference-time templates** (chat markers, tool fences) to what the checkpoint saw in SFT or alignment avoids fighting the model’s prior formatting. When you change only adapters (LoRA) or prompts, you are piggybacking on someone else’s completion of the heavy left side of the pipeline; your job is to align the right side with product behavior and evals.

---

## 2. Tokenizer Training (BPE)

Before a transformer sees text, text becomes **tokens**: entries in a fixed vocabulary mapped to embedding vectors. **Byte-Pair Encoding (BPE)** is the dominant family of subword tokenizers used in GPT-style models (and many open models) [BPE-2016]. Production stacks often train BPE (or Unigram) vocabularies via libraries such as [SentencePiece](https://github.com/google/sentencepiece), which standardizes pre-tokenization and detokenization across languages [SENTENCEPIECE-2018].

### What BPE does (conceptually)

1. **Start from bytes** (or Unicode code points treated as small units). Everything can be represented; there is no “unknown character” hole if you ground in bytes.
2. **Count adjacent pairs** in a large corpus (after normalizing pre-tokenization splits, e.g. splits on whitespace/punctuation depending on implementation).
3. **Iteratively merge** the **most frequent pair** into a new token symbol.
4. Stop when you reach a target **vocabulary size** (often tens of thousands).

Concretely, each merge **replaces every adjacent occurrence** of symbols `xy` with a fresh symbol `z`, updates the corpus representation, and records the rule `(x,y)→z`. The next iteration recounts pairs in the **current** segmented corpus; frequent morphemes and multi-byte fragments surface early because their pairs dominate counts [BPE-2016]. At inference time you **greedily** apply the same merge table (fixed order) to split unseen text into subwords, so training and deployment share one compact rule list.

The merges form a **deterministic stack**: encoding applies merges in the learned order until no merge applies. Decoding maps token IDs back to bytes/text.

### Tiny worked example (illustrative)

Corpus (single repeating line for pedagogy):

```
low low low low low
```

Initial symbols might be bytes or characters; pretend we start from characters separated by space boundaries:

- Vocabulary pieces: `l`, `o`, `w`, `_` (space marker), etc.

Counts of adjacent pairs inside words:

- `(l,o)` appears many times → merge to `lo`
- Then `(lo,w)` appears many times → merge to `low`

After merges, the frequent word `low` becomes **one token**. Rare words stay **multiple tokens**; very rare spellings cost more tokens.

Real BPE on billions of lines discovers merges like frequent prefixes/suffixes (`ing`, `tion`) and multi-byte UTF-8 fragments that recur in your training distribution [BPE-2016].

### Vocabulary size tradeoff: ~32k vs ~100k

Vocabulary design sits in the intersection of **compression** (fewer tokens per byte of text) and **statistics** (reliable embeddings per type) for subword methods [BPE-2016] [SENTENCEPIECE-2018].

| Vocabulary size | Typical effect |
|-----------------|----------------|
| **Smaller (~32k)** | Longer sequences for the same text (more tokens per sentence). More capacity spent on **composition** from pieces; can hurt languages/scripts underrepresented in merge statistics unless byte fallback is strong. Often cheaper per forward pass at fixed *character* throughput only if implementation-dependent — usually the dominant issue is **sequence length**, not raw vocab cardinality. |
| **Larger (~100k)** | Fewer tokens per word on average for in-distribution text; shorter contexts for the same document. Needs more embedding parameters (`vocab_dim × d_model`). Rare tokens get thinner statistical evidence during tokenizer training. |

There is no universal optimum: **tokenizer training corpus must match deployment domains**. A code-heavy tokenizer saves tokens on common keywords; a mismatched tokenizer bleeds budget into useless merges.

For example, the same Python identifier might be **one token** under a code-rich 100k vocab but **three tokens** under a general-web 32k vocab—shifting how much of a context window a stack trace consumes. Emoji-heavy chat or mixed CJK/Latin documents are similarly sensitive: smaller vocabs often **chop rare characters into byte-level shards**, lengthening sequences, while larger vocabs can absorb whole frequent phrases at the cost of a bigger embedding matrix and sparser per-token statistics [SENTENCEPIECE-2018]. Treat reported “context length” as **token** length, not character length, when comparing deployments.

### Why tokenizer quality matters for assistants and tools

- **Context window is measured in tokens.** A bad tokenizer turns your 8k window into “fewer effective characters,” shrinking how much code + trace + tool JSON fits.
- **JSON and URLs fragment.** Tool-heavy workflows spam `{`, `"`, identifiers — tokenizer granularity changes whether schemas fit comfortably.
- **Fine-tuning teaches patterns over tokens.** If `function_call` splits oddly, the model needs more examples to learn robust formatting.

**Practical guidance:** If you did not train the base model yourself, **keep its bundled tokenizer**. Mixing a random tokenizer with exported weights is invalid. If you must change tokenization, treat it as training a **new base model** problem.

---

## 3. Pre-training — Teaching the Model Language

### Objective

**Pre-training almost always reduces to:** predict the **next token** (or a masked token variant in some architectures) given previous tokens.

That single scalar objective, at scale, indirectly builds:

- Grammar and morphology
- Facts (fragile, drifting, not a database)
- Code syntax and idioms
- Heuristic reasoning patterns (“if/then” narratives)

Nothing magical is hard-coded; **capabilities are statistical structure** induced by data + scale.

### Data

Industrial pre-training mixes:

- Web crawl (filtered heavily)
- Books and papers (where licensing permits)
- Code repositories (public licenses)
- Conversation-like text (smaller fraction in pure base models)

Scale is discussed in **tokens**, not documents: **trillions of tokens** for frontier bases is normal. Publicly reported anchors include on the order of **2T** tokens for strong open 7B–70B families and **15T+** for recent flagship-scale training runs [LLAMA2-2023] [LLAMA3-2024].

### Scale (representative ballpark ranges)

Exact numbers vary by family and era; useful mental anchors:

| Model class | Parameter count (order) | Tokens seen (order) | Hardware footprint |
|-------------|-------------------------|---------------------|--------------------|
| Medium open base | ~7B | ~1–4T tokens reported in many cards | Weeks on large clusters |
| Large open base | ~70B | ~2–15T tokens (varies widely) | Thousands of GPUs × weeks–months |

These are **orders of magnitude**, not quotes for your next budget memo. The **parameter-to-token** ratios in published cards illustrate why “just add more parameters” without data rarely matches frontier loss curves [LLAMA2-2023] [LLAMA3-2024].

### Compute sanity estimates (illustrative GPU-hours)

Training cost scales roughly with **total tokens × model capacity × implementation constants**. Published literature and community lore often cite aggregates like:

- **~7B parameters:** on the order of **~10³ GPU-hours** on **A100-class** hardware for a competitive base (highly dependent on token count, MFU, parallelism — could be several× different).
- **~70B parameters:** on the order of **~10⁵ GPU-hours** on similar-class GPUs for serious pre-training.

In practice, large runs almost always use **AdamW-class** optimizers (adaptive steps with decoupled weight decay) rather than plain SGD [ADAMW-2019].

**Dollar cost:** multiply GPU-hours by **cloud spot vs reserved pricing** (rates vary by provider and region; A100-class spot pricing has dropped significantly since 2023 — check current rates before budgeting). The product spikes fast; this is why pre-training is lab territory.

### Post-apocalypse realism

If civilization loses hyperscaler-scale clusters **you generally cannot pre-train from scratch** at today’s frontier.

What remains feasible:

- **Download open weights** (legal/licensing permitting) as static artifacts.
- **Fine-tune** or **LoRA-tune** on a single machine [LORA-2021] [QLORA-2023].
- **Distill** behaviors from stronger to weaker models if you still have API access (outside scope here, but strategically relevant).

Treat **pre-trained weights** as **compressed archives of internet-scale statistics** you can copy like any other large file.

---

## 4. Supervised Fine-tuning (SFT)

### Problem SFT solves

A base LM **continues text**. It is not inherently:

- A helpful assistant
- Aligned with user intent
- Styled into chat roles (`system` / `user` / `assistant`)
- Reliable at following bracketed formats

**SFT** narrows behavior using **supervised demonstrations**, i.e. behavior cloning on curated dialogues before preference-based stages in common open commercial recipes [INSTRUCTGPT-2022].

### Data format

Training packs conversations into the same token interface the model already uses; typically **masked loss only on assistant tokens** so the model learns to produce answers conditioned on prompts [INSTRUCTGPT-2022].

Conceptually:

```
[System + User …]  →  supervise Assistant continuation tokens only
```

Concrete pairs look like:

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain why the sky is blue in two sentences."},
    {"role": "assistant", "content": "Short-wavelength light scatters more via Rayleigh scattering. Diffuse blue light reaches your eyes from many directions, so the sky appears blue."}
  ]
}
```

### Scale contrast vs pre-training

| Aspect | Pre-training | SFT |
|--------|--------------|-----|
| Examples | Trillions of tokens | Often **10k–100k** high-quality dialogs (can be more for specialty domains) |
| Compute | Cluster × weeks | Often **1–8× GPUs × hours–days** depending on model size and ambition; AdamW-class optimizers are typical [ADAMW-2019] |
| Goal | Broad competence | Behavior cloning into assistant policy |

### Tool-oriented SFT (pattern)

Teach the assistant channel to emit **canonical tool traces**:

- `(context + tool specs)` → `(assistant selects tool + arguments)`
- `(tool result)` → `(assistant integrates result into answer)`

You are still doing **next-token prediction**, just on curated transcripts where the “correct” assistant text includes structured calls.

---

## 5. RLHF and Alignment

### Beyond imitation

**SFT teaches what humans demonstrated.** **RLHF-style alignment** (reinforcement learning from human feedback) adjusts behavior toward **preferences** not fully covered by finite demos—tone, refusals, hedging, helpful-but-safe completions [INSTRUCTGPT-2022]. Demos are sparse: even huge SFT sets under-specify tradeoffs (e.g. how blunt vs. deferential to be when evidence is thin). Preference optimization pushes the policy toward **indifference-curve** behavior inferred from many cheap comparisons rather than from exhaustive expert prose.

Where SFT matches **token-level** teacher forcing on one continuation, RLHF matches **trajectory-level** scores: the same prompt can admit several fluent answers, and the training signal is which kinds of answers get higher reward. That lets the stack encode **norms** (“refuse harmful requests but stay useful”) that are easier to elicit as rankings than as perfect gold text [INSTRUCTGPT-2022].

Cartoon distinction:

- **SFT:** “Here is a good answer.”
- **RLHF:** “Among several answers, **rank** what humans prefer; generalize that preference.”

### Typical RLHF stack

1. **Prompt and task coverage:** Collect diverse instruction-style prompts (mix of natural tasks, refusals, creative asks) so the policy cannot overfit a narrow reward niche [INSTRUCTGPT-2022].
2. **Sampling:** The current policy generates **several** completions per prompt with some stochasticity so comparisons span both quality and style variation.
3. **Human (or model-assisted) comparison:** Labelers pick better/worse (pairwise rankings or broader ordering); aggregations often assume a Bradley–Terry–style latent “preference strength.”
4. **Reward model (RM):** Train a scalar scorer on `(prompt, response)` to predict **win rates** against held-out humans; the RM becomes a cheap surrogate for expensive labels [INSTRUCTGPT-2022].
5. **RL optimization:** Fine-tune the LM with **PPO-style** (or related) updates to maximize RM score while a **KL** term tethers the policy near the SFT initialization so outputs stay coherent and do not “reward-hack” into degenerate high-score strings [INSTRUCTGPT-2022].
6. **Iterate:** Refresh prompts, expand RM failure buckets, and repeat—the outer loop is as much **data engineering** as algorithm tweaks.

Algorithms vary (PPO-like loops, **DPO** and relatives that optimize preferences without an explicit online RL loop by reframing the closed-form optimum under a Bradley–Terry model [DPO-2023]), but the **economic pattern** is stable: **preference data + optimization**.

### Constitutional AI (concept)

Instead of labeling everything externally, some recipes **use model-generated critiques** checked against written principles (“constitution”), then distill improved behavior [CAI-2022]. Concretely, the **assistant** proposes a response, **critiques** it against short rules (“avoid illegal advice,” “flag uncertainty”), optionally **revises**, and a preference or loss is applied to prefer **revisions that satisfy** self-critique consistency. Human labeling shifts toward **spot-checking principles and trajectories** rather than writing every gold answer; oversight still governs which constitutions ship and how edge cases are adjudicated [CAI-2022]. It reduces certain labeling loads but does **not** remove oversight requirements in deployment.

### Practical capabilities RLHF often improves

Instruction-tuning plus preference optimization recipes report clearer **helpfulness** and **harmlessness** tradeoffs versus base LMs when evals include human judgments [INSTRUCTGPT-2022].

- More consistent **refusal** with alternatives (“I can’t help with X, but Y is okay”).
- Better **calibration surface behaviors**: admitting uncertainty, asking clarifying questions (still imperfect—never trust blindly).
- Less gratuitous toxicity or sycophancy **according to vendor preference curves**.

**Caution:** Alignment shifts distributions; it can **reduce raw capability** on edge tasks or increase verbosity. That’s an intentional trade.

---

## 6. Fine-tuning Open Models for Tool Use

This is the section you ship with **limited GPUs**: your assistant loop ([AI Mechanics](../docs/ai-mechanics.md)) needs reliable **`tool_calls`** JSON or XML snippets plus sane handling of errors.

### Option 1: Prompt engineering (zero weight updates)

**What you do**

- Put **machine-readable tool schemas** in `system` (names, arguments, constraints).
- Add **3–15 worked examples** (pseudo-dialogue showing ideal calls + follow-ups after results).
- Specify **failure modes** (“If the tool errors, print JSON error verbatim and propose fix”).

**When it works**

- Generally **more reliable at ≥ ~13B** instruction-tuned models **with strong base alignment**.
- Small models **forget constraints**, hallucinate arguments, or emit malformed JSON under slight ambiguity.

**Mitigations without training**

- Narrow tools (few parameters).
- Validate JSON against schema server-side; **bounce validation errors** back into context (“your arguments failed: … try again”).
- Reduce simultaneous tools exposed ( Progressive disclosure pattern).

### Option 2: LoRA fine-tuning (adapter weights)

**What it is**

**LoRA** (Low-Rank Adaptation) freezes base weights and trains thin additive adapters [LORA-2021]:

\[ W' = W + BA \]

where \(B \in \mathbb{R}^{d×r}\), \(A \in \mathbb{R}^{r×k}\) with **small rank** \(r\) (often 8–128). Only \(A,B\) (and sometimes biases/layer norms) update.

**Rank selection (practical):** start with **r = 8 or 16** when you only need format or tool-call tightening on a strong instruct model; raise toward **32–128** when the adapter must absorb **new domain vocabulary** or long multi-step patterns and evals plateau at low rank [LORA-2021]. Higher rank increases trainable parameters and overfit risk; pair with **more diverse data** before jumping from 64→128. If **VRAM** is the binding constraint, **QLoRA** (LoRA on 4-bit–quantized bases) preserves much of full-precision adaptation quality while fitting larger models on one consumer GPU [QLORA-2023].

**Resource envelope (rule-of-thumb)**

- **Dataset:** **1k–10k** curated examples often moves the needle for **single-domain JSON** [QLORA-2023].
- **Hardware:** Many **7B–13B** setups fine-tune with **1× 24GB GPU** using quantization + gradient checkpointing [QLORA-2023]; **70B** typically needs multi-GPU or heavy offload — still cheaper than full FT.
- **Time:** **Hours**, not months — heavily dependent on implementation (Unsloth, HF trainers, axolotl, llama.cpp fine-tune forks).

**Why LoRA is survival-grade**

- Smaller artifacts on disk (adapters may be **tens to hundreds of MB** vs full checkpoints **13GB+** per slice) [LORA-2021].
- Less **catastrophic forgetting** than full updates if kept conservative (LR, rank, early stopping).

### Option 3: Full fine-tuning

Update **all** weights.

**Pros**

- Maximum capacity to reshape behavior; can outperform LoRA if domain is huge and budget exists.

**Cons**

- **VRAM** explodes; needs sharded optimizers at scale (often still AdamW-family in modern stacks [ADAMW-2019]).
- Higher risk of **forgetting** unrelated skills unless Mixtures-of-recipes (replay data, regularization).

**Rank vs. full FT:** parameter-efficient adapters exist precisely because many adaptation tasks live in a **low intrinsic dimension**; full fine-tuning is justified when evals show **systematic residual errors** under the best LoRA/QLoRA recipe you can afford [LORA-2021] [QLORA-2023]. Reserve full FT when LoRA plateaus **and** you can afford stability diagnostics.

### Data format: schemas + training pairs

**Schema snippet you might standardize in training**

```json
{
  "name": "read_file",
  "description": "Return UTF-8 text from path.",
  "parameters": {
    "type": "object",
    "properties": {
      "path": {"type": "string", "description": "Absolute or workspace-relative path"},
      "start_line": {"type": "integer", "minimum": 1},
      "end_line": {"type": "integer", "minimum": 1}
    },
    "required": ["path"]
  }
}
```

**Synthetic transcript fragment (assistant learns emitted convention)**

```json
{
  "messages": [
    {"role": "system", "content": "Tools JSON schema:\n[{\"name\":\"read_file\",\"args\":{\"path\":\"string\",\"start_line?\":\"int\",\"end_line?\":\"int\"}}]\nEmit calls ONLY inside ```tool_calls JSON fenced block."},
    {"role": "user", "content": "Show lines 10–40 of src/server.ts"},
    {"role": "assistant", "content": "```tool_calls\n[{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/server.ts\",\"start_line\":10,\"end_line\":40}}]\n```"}
  ]
}
```

Follow it with a **tool role message** (if your template supports it) simulating file contents, then another assistant message integrating the result — mirrors production orchestration.

**Concrete sizing heuristic**

- Target **~500 curated variants per tool** (different natural-language intents + argument shapes + error rebounds).
- **13 tools × ~500 → ~6,500** dialogs — not a law, but a sane planning anchor before you compression-test smaller sets.

**Composition tricks**

- **Templates:** Generate systematic variations (“relative vs absolute paths”, “missing optional flags”).
- **Hard negatives:** Prompts where **no tool** should fire → assistant answers directly.
- **Malformed recoveries:** Pair invalid attempts with corrections after injected validator feedback.

### Evaluation that matters

Offline accuracy alone lies; track:

- **Schema-valid JSON rate**
- **Correct tool name precision**
- **Argument exactness vs fuzzy acceptance**
- **Recovery after synthetic tool errors**

---

## 7. What You Can Skip

Given downloadable checkpoints:

| Stage | Skip? | Practical consequence |
|-------|-------|----------------------|
| Tokenizer training | **Yes** | Ship upstream tokenizer; recreate only if training new base LM |
| Pre-training | **Yes** | You inherit knowledge cutoff & biases baked into weights |
| SFT / alignment | **Often yes for prototyping** | Raw bases talk oddly and stray off-format; instruction models strongly preferred |
| Tool-use fine-tuning | **Depends** | Prompt-only viable at sufficient scale & disciplined runtime |

### Recommended focus under constraint

1. Start from an **instruction-tuned open model** if possible (already assistant-shaped).
2. Layer **rigorous runtime validation + retry loops** ([Replication Guide](../docs/replication-guide.md)).
3. Add **LoRA tool tuning** when prompt reliability fails cost thresholds.

### If compute is extremely limited

- **Prompt engineering only** + accept lower reliability.
- **System design compensation:**
  - Fewer, sharper tools
  - Explicit checklists in system text (short, stable)
  - Automated validators + one retry with structured error
  - Chunk user objectives (“micro-steps”) per weak-model playbook ([Weak Model Strategies](../docs/weak-model-strategies.md))

---

## Mental Model Closing

Training stacks are **modular compression**:

1. **Tokenizer:** compress text → discrete channel code [BPE-2016] [SENTENCEPIECE-2018].
2. **Pre-training:** compress corpus → general dynamics [LLAMA2-2023] [LLAMA3-2024].
3. **SFT:** compress demonstrations → assistant-shaped policy [INSTRUCTGPT-2022].
4. **RLHF / CAI:** compress preferences → stylistic and ethical curvature [INSTRUCTGPT-2022] [CAI-2022] [DPO-2023].
5. **Tool fine-tuning:** compress operational transcripts → reliable actuator grammar [LORA-2021] [QLORA-2023].

You rarely rebuild from ore; you **forge tools starting ingots someone else smelted** — then harden the edges your deployment actually touches.

---

## Sources

| ID | Paper / report | Verifies in this document |
|----|----------------|---------------------------|
| `[BPE-2016]` | Neural Machine Translation of Rare Words with Subword Units (Sennrich et al., 2016) | BPE merge algorithm, iterative pair merging, subword tokenization behavior |
| `[SENTENCEPIECE-2018]` | SentencePiece (Kudo & Richardson, 2018) | Language-independent subword training/detokenization, whitespace handling, vocab tradeoffs |
| `[INSTRUCTGPT-2022]` | Training language models to follow instructions with human feedback (Ouyang et al., 2022) | SFT as pipeline stage, masked assistant-only loss pattern, RLHF (RM + PPO, KL to SFT), helpfulness/harmlessness themes |
| `[CAI-2022]` | Constitutional AI: Harmlessness from AI Feedback (Bai et al., 2022) | Self-critique against written principles, revising responses, redistributing human oversight |
| `[DPO-2023]` | Direct Preference Optimization (Rafailov et al., 2023) | Preference optimization without explicit online RL / Bradley–Terry framing |
| `[LORA-2021]` | LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., 2021) | Low-rank adapter decomposition, rank ranges, parameter-efficient adaptation |
| `[QLORA-2023]` | QLoRA: Efficient Finetuning of Quantized Language Models (Dettmers et al., 2023) | 4-bit-style quantized fine-tuning, single-GPU feasibility, small curated dataset scales |
| `[LLAMA2-2023]` | Llama 2 (Touvron et al., 2023) | Representative open pre-training token scale (~2T class), public recipe anchors |
| `[LLAMA3-2024]` | The Llama 3 Herd of Models (Grattafiori et al., 2024) | Larger open flagship token scale (15T+ class), vocabulary/context scale context |
| `[ADAMW-2019]` | Decoupled Weight Decay Regularization / AdamW (Loshchilov & Hutter, 2019) | Typical optimizer class for large-scale pre-training and fine-tuning |

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
