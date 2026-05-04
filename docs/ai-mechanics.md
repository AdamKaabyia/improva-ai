> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | **AI Mechanics** | [Context Window](context-window.md) | [Weak Model Strategies](weak-model-strategies.md) | [Replication Guide](replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# AI Mechanics — How a Coding Assistant Works (Black-Box View)

This document explains **mechanically** how an AI coding assistant operates when the underlying neural model is treated as a **black box**: discrete tokens go in, discrete tokens come out. Nothing here relies on mysticism or anthropomorphic “agency.” The runtime wraps the model with **tools**, **prompting**, and **context assembly**; together they produce the behavior you see.

---

## 1. The Fundamental Loop

### 1.1 Generate → Act → Observe as the single driver

At the lowest level, everything reduces to one iterative algorithm:

1. **Generate:** The model emits the **next** piece of output (almost always one token at a time), conditioned on everything visible so far.
2. **Act:** If that output completes a **tool call** (a structured region of text the harness recognizes), the harness **executes** the tool against the real world (filesystem, shell, network, IDE APIs).
3. **Observe:** The harness **appends** the tool’s result back into the **same linear transcript** the model reads on subsequent steps—typically as additional tokens (often formatted as JSON, markdown, or structured logging).

Steps 1–3 repeat until:

- the model emits an **end-of-turn** signal (protocol-specific: e.g., a stop sequence, a special marker, or simply completing the assistant message boundary), or  
- a **budget** trips (max tokens, max tool steps, timeout), or  
- the user **interrupts**.

There is no hidden internal scratchpad outside what the product chooses to store and re-feed as context (conversation history, summaries, compressed memories—still ultimately **serialized as tokens** when shown to the model).

### 1.2 ASCII diagram of the loop

```
┌─────────────────────────────────────────────────────────────────────┐
│  CONTEXT SO FAR (serialized):                                        │
│    system prompt + rules + tool specs                              │
│    + optional retrieved docs                                       │
│    + conversation + prior tool I/O                                 │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │  MODEL (black box)    │
                     │  P(next token | ctx)  │
                     └──────────┬───────────┘
                                │ autoregressive decode
                                ▼
                     ┌──────────────────────┐
                     │  STREAMING TEXT       │
                     │  (tokens accumulating)│
                     └──────────┬───────────┘
                                │
               ┌────────────────┴────────────────┐
               │                                 │
               ▼                                 ▼
    ┌────────────────────┐           ┌────────────────────┐
    │ More tokens needed │           │ Tool call complete │
    │ (incomplete JSON/  │           │ (harness recognizes │
    │  XML / fenced blk) │           │  structured call)  │
    └─────────┬──────────┘           └─────────┬──────────┘
              │                               │
              │                               ▼
              │                    ┌────────────────────┐
              │                    │ EXECUTE TOOL        │
              │                    │ (Read, Shell, …)    │
              │                    └─────────┬──────────┘
              │                               │
              │                               ▼
              │                    ┌────────────────────┐
              │                    │ OBSERVE: append      │
              │                    │ tool_result to ctx   │
              │                    └─────────┬──────────┘
              │                               │
              └───────────────────────────────┘
                                │
                                ▼
                     (loop until stop / budget / user cancel)
```

### 1.3 Concrete trace: “what is repo about?”

Assume a cold start: minimal prior conversation, small workspace, and a behavioral policy (see `PROCESS.md`) that prefers **fast structured exploration** via a **subagent** rather than many sequential reads.

The following trace is **representative**. Exact strings, tool wrappers, and minor ordering can vary by product version; the **mechanical roles** do not.

#### Phase A — User message enters the transcript

1. The UI sends a **user** message:  
   `what is repo about?`
2. The harness builds **model-visible context**:
   - **System / developer instructions** (rules, formatting constraints, tool-use grammar).
   - **Tool catalog**: names, descriptions, JSON schemas or equivalent constraints.
   - **Workspace metadata** (paths, OS, sometimes git snapshot hints).
   - **User** message text.

Conceptually, this is already tokenized. Example **sketch** (not literal IDs):

```
... <|system|> ... You have tools: Read, Write, ... Task ... <|user|> what is repo about?
```

#### Phase B — First assistant generation burst (deciding *what to do*)

3. The decoder produces tokens that spell visible “thinking” **and/or** immediately begins a tool call, depending on policy:
   - Some deployments emit **plain-language reasoning** first (“I should explore…”). Each reasoning word is a token sequence that shifts subsequent probabilities.
   - The policy may prefer immediate tool use for factual questions.

Suppose the model settles on delegating breadth-first exploration.

4. It begins emitting a **tool invocation** in the exact syntax required by the harness (commonly JSON inside a tagged region). Example shape:

```json
{
  "tool": "Task",
  "arguments": {
    "description": "Summarize repository purpose",
    "prompt": "Read key files (README, pyproject, src/) and return: purpose, entrypoints, tech stack."
  }
}
```

Mechanically:

- Early tokens might be `{`, `"`, `tool`, … — each sampled conditioned on prior tokens.
- The harness buffers until the invocation is **syntactically complete** and schema-valid.

#### Phase C — Dispatch and execution

5. The harness **parses** the call, validates arguments, and schedules execution.

6. The **Task / subagent** runs as a **nested loop** of the same generate/act/observe cycle with its own budget:

   - Subagent context typically includes a constrained tool subset (often read-only).
   - It may call `Glob` → `Read` → `Read` → `Read` … returning summaries.

7. Each subagent tool call returns **observations** that are appended **only** to the subagent’s internal transcript until it finishes.

8. When the subagent completes, the outer harness receives a **single aggregated result string** (sometimes plus structured metadata). That string becomes **outer** observation tokens.

#### Phase D — Observation injection (outer loop)

9. The harness appends something logically equivalent to:

```
<assistant_tool_call> Task(...) </assistant_tool_call>
<tool_result role="Task">
  ...multi-line text: filenames read, excerpts, bullet summary...
</tool_result>
```

Everything inside `<tool_result>` is derived from real filesystem reads—not model imagination—assuming tools succeeded.

10. The outer model **continues decoding** with this expanded prefix.

#### Phase E — Second assistant generation burst (synthesis for user)

11. The model’s next tokens are no longer “what files exist?”—they are conditioned on the injected factual observations. Statistically, that sharply raises probability of statements consistent with those excerpts.

12. It emits user-visible answer structure—often:

   - Short summary paragraph  
   - Bullet list of modules  
   - Caveats (“No README was present; inferred from pyproject.toml…”)

13. The harness terminates the assistant message when the decoding protocol hits completion.

#### Microscopic token-level view (two illustrative moments)

**Moment 1 — Choosing Task vs Read**

After the user question tokens, the hidden state assigns masses to many legal next tokens: whitespace, words like “I”, `{` starting JSON, `<` starting XML, etc. Training and RLHF-style tuning [INSTRUCTGPT-2022] heavily bias toward **valid tool syntax** when the question requires external facts. If `T` for `"Task"` beats competing continuations, the trajectory tips toward delegation.

**Moment 2 — Avoiding hallucinated filenames post-tool**

Before tool results, the distribution over filenames is **unsafe**—the model might invent paths. After `Read`/`Glob` outputs listing real paths, attention can **copy** those spellings from earlier context positions into the answer—behavior related to copy-style and induction-like head patterns [INDUCTION-2022]—reducing fabrication rate (not eliminating it).

---

## 2. Tokens — The Universal Representation

### 2.1 Everything is tokens

The model does not natively receive:

- AST nodes  
- Semantic graphs  
- “Files” as objects  
- “Understanding” as a separate data structure  

It receives **integer token IDs** representing fragments of bytes/text (via a tokenizer—commonly BPE- or [SentencePiece](https://github.com/google/sentencepiece)-derived subword units [BPE-2016] [SENTENCEPIECE-2018]). Decoders map:

```
text ↔ tokenizer ↔ [id, id, id, ...]
```

Common byte-pair encoding (BPE) [BPE-2016] and SentencePiece-style [SENTENCEPIECE-2018] tokenizers yield:

- Frequent words as single tokens  
- Rare words split into multiple tokens  
- Whitespace and punctuation often separate tokens  
- Numbers and URLs frequently split unpredictably  

Rule of thumb often cited in tooling docs: **~4 characters per token** for English-ish text **on average**, but **per-token length varies wildly**. Dense Python with short keywords can be **more token-efficient** than repetitive prose; arbitrary Base64 can be **worse**.

### 2.2 Tokenization examples

#### Natural language

Input:

```
what is repo about?
```

Possible tokenization sketch:

```
what | is | repo | about | ?
```

(`repo` might be one token if common in training corpus.)

#### Python code

Input:

```python
def hello(name: str) -> None:
    print(f"Hello, {name}!")
```

Likely splits include separated punctuation (`def`, `hello`, `(`, `name`, `:`, `str`, …). The f-string may fracture at `{`, `name`, `}` boundaries.

Implication: **editing code via model output** sometimes corrupts strings because delimiter tokens are fragile—tools like `StrReplace` exist partly to avoid retyping entire files token-by-token.

#### JSON tool calls

Input:

```json
{"tool":"Read","arguments":{"path":"/home/adam/improve-ai/PROCESS.md","limit":80}}
```

Brace, colon, and quoted keys often tokenize cleanly, but long paths may occupy multiple tokens. A **single-character corruption** (e.g., wrong slash) can invalidate JSON—hence schema-aware parsers on the harness side.

### 2.3 Context window = one linear sequence

Everything the model can attend to at once is typically packaged as **one** concatenated sequence (possibly with special segment embeddings marking roles):

```
[System instructions]
[Tool specs]
[Optional RAG / summaries]
[Conversation turns]
[Current assistant draft + partial tool calls]
[Tool results]
```

If content exceeds the **context window limit** (modern base models often use on the order of 8k--128k tokens depending on variant and extension [LLAMA3-2024]), older middle sections may be:

- truncated  
- summarized (lossy)  
- selectively dropped by heuristics  

Mechanically, dropped text **no longer exists** for attention—unless it reappears later via a new message.

### 2.4 Why “reading a file” means “file tokens in context”

`Read` does **not** grant magical filesystem APIs inside the neural weights. It:

1. Reads bytes from disk in the harness.
2. Converts them to text (encoding-aware).
3. **Serializes** them into the transcript (sometimes truncated with markers like “lines omitted”).
4. On the next forward passes, those tokens participate in attention like any other tokens.

So **comprehension depth** for that file is bounded by:

- whether it fit in context  
- whether the model **allocated attention capacity** to those positions  
- whether reasoning steps connected relevant positions  

---

## 3. Attention — How the Model “Reads” and “Connects”

### 3.1 Attention weights over all prior positions

Transformers apply **self-attention** [VASWANI-2017]: each position builds a weighted mixture of representations from **earlier** positions (with causal masking for decoders).

**Mechanism (scaled dot-product attention).** At a given layer, each token position \(i\) has a hidden vector \(h_i\). Learned linear projections produce query, key, and value vectors:

\[
q_i = W_Q h_i,\quad k_j = W_K h_j,\quad v_j = W_V h_j
\]

Attention scores compare the query at \(i\) with keys at all earlier positions \(j \le i\) (decoder causal mask zeros out \(j > i\) by setting scores to \(-\infty\) before softmax):

\[
s_{ij} = \frac{q_i^\top k_j}{\sqrt{d_k}}
\]

\[
a_{ij} = \frac{\exp(s_{ij})}{\sum_{k \le i} \exp(s_{ik})}
\]

The updated representation at \(i\) is the convex combination of value vectors:

\[
h'_i = \sum_{j \le i} a_{ij} v_j
\]

**Interpretational note:** \(a_{ij}\) behave like **dynamic pointers**—they can spike on delimiter tokens, matching identifiers, or distant headers—but they are not symbolic pointers; they arise from learned projections plus nonlinear stacks across layers.

Those weights are **not** stored as an interpretable bookmark system—they are dynamic functions of the entire prefix.

There is **no separate subroutine** that “opens a file.” When file content appears as tokens, subsequent tokens can attend back to them.

### 3.2 Attention *is* reading (with caveats)

Colloquially, people say models don’t “read.” Mechanically:

- **Reading text into working memory** ≡ bringing token representations into the hidden state via layers.
- **Looking back** at earlier tokens ≡ attention distributing mass across prior indices.

Caveats:

- Depth is finite; distant dependencies can be dropped or noisy.  
- Attention ≠ faithful quotation unless training/tooling incentivizes copying.  
- Adversarial or rare-token contexts break apparent literacy.

### 3.3 Multi-head attention as soft specialization

Heads are parallel attention mechanisms operating on **split subspaces**: if the hidden size is \(d_\text{model}\) and there are \(H\) heads, each head typically uses dimension \(d_k \approx d_\text{model}/H\) for its \(W_Q, W_K, W_V\) slices. Outputs are concatenated and mixed by another linear \(W_O\):

\[
\text{MultiHead}(h_i) = \text{Concat}(\text{head}_1,\ldots,\text{head}_H) W_O
\]

As in the original transformer formulation [VASWANI-2017], this multi-head projection increases capacity to combine distinct attentional focuses at each position.

Empirical interpretability studies show tendencies (not guarantees), including **induction**-like and copy-leaning heads [INDUCTION-2022]: some heads track **delimiter matching**, **coreference**, **literal copying**, **positional biases**, etc.

Useful mental model for coding assistants:

- **Syntax heads:** attend to brackets, indentation cues, keywords—stabilize grammar of emitted code.  
- **Semantic heads:** associate symbols across distance (`def foo` ↔ later `foo(`).  
- **Copy heads:** lift spans from context into output (critical for quoting logs, filenames, `StrReplace` blocks).  
- **Conversation heads:** maintain role boundaries and discard irrelevant earlier turns.

These aren’t labeled modules—**specialization emerges from training**.

### 3.4 Pattern recognition vs “understanding”

The model maps statistical regularities in training data:

```
(context pattern) → (distribution shift over next tokens)
```

When people say “it understands Python,” they mean: given Python-like context, it assigns high probability to syntactically valid, conventionally idiomatic continuations **most of the time**. That is not the same as **maintaining a verified internal model** of your program: the same mechanism that completes idiomatic `try`/`except` blocks can confidently complete **wrong** APIs if the local pattern resembles training noise or if attention underweights the few tokens that would contradict the guess.

“Understanding” in the folk sense bundles **comprehension, goals, and truth**; mechanically there is only **next-token statistics** plus whatever grounding tools add to the transcript. The system can behave *as if* it reasoned when it is really performing **high-bandwidth associative completion**—including multi-step chains that statistically mimic reasoning—without any step being checked for logical soundness unless an external verifier runs. Practical implication: treat fluent explanations as **hypotheses** until observations (types, tests, file contents) confirm them; fluency correlates only weakly with correctness on hard tasks.

### 3.5 Example: `StrReplace` as attention-heavy copying

Task: replace an exact function body.

Mechanically, successful `StrReplace` requires the model to reproduce **`old_string` exactly**, including whitespace—often by **attending strongly** to an earlier `Read` dump of the file and **copying** a contiguous span.

Failure modes when copying fails:

- Drift in whitespace or comment punctuation → **zero matches** or wrong match.  
- Collapsed duplicate lines → ambiguous match sets.  
- Model omits invisible characters (CRLF vs LF) present on disk.

---

## 4. Next-Token Prediction — How Decisions Happen

### 4.1 Categorical distribution over the vocabulary

Each decode step outputs logits **one vocabulary entry wide**. Typical modern chat models might use vocabularies on the order of **tens of thousands to low hundreds of thousands** of tokens (e.g., reported scales around 128k subword units in some recent families [LLAMA3-2024]; exact number varies by model). Round numbers like “~100k” are **order-of-magnitude correct**, not universal.

After softmax:

```
P(token_k | context) for k in 1..V
```

Sampling chooses **one** token (unless speculative decoding internals hide equivalent math).

**Concrete sketch:** After context `The capital of France is`, the distribution places most mass on tokens that continue common English completions (`" "` then `Paris`, or newline variants). A different context—e.g., a French lesson asking for the *department*—could reallocate mass entirely, even though the surface string up to `is` might look similar with a clever prompt. Every later token you see is one draw (or greedy step) from such a **simplex** over tens of thousands of options; “choosing the next word” in the UI is literally **one index** advancing the sequence, with no separate “edit pass” unless the process emits correction tokens or the harness restarts decoding.

### 4.2 Tool calls as probability shaping

At the moment the assistant begins a tool call, alternative valid starts exist:

- Answer immediately without tools (high risk on unseen repos).  
- Ask a clarifying question.  
- Emit `{` starting structured JSON.

Supervised and preference-based alignment (e.g., RLHF-style pipelines [INSTRUCTGPT-2022]) shapes the policy so tasks needing fresh facts shift mass toward **tool syntax**—conditional on system prompts showing tools exist.

So **mechanically**:

```
P(start JSON for Read) > P(start answering blindly)
```

when the harness and fine-tuning jointly incentivize grounding.

### 4.3 Temperature and sampling

**Temperature** scales logits before softmax:

- `T → 0+` (greedy / near-greedy): picks argmax repeatedly—deterministic, brittle but precise for formats.  
- `T > 1`: flatter distribution—more diverse, higher typo risk in code.

Many coding stacks use **low temperature** during tool JSON generation and moderate temperature for prose—sometimes dynamically.

**Top-p / top-k** truncation drops low-probability tails to reduce nonsense tokens.

**Nucleus / tail pruning mechanics:** top-p samples only from the smallest set of tokens whose cumulative probability \(\ge p\), rescaling within that set. This avoids ultra-low tail tokens without collapsing entirely to argmax.

**Why beam search rarely drives chat agents:** beam search explores multiple hypotheses to maximize joint probability; it increases latency and can produce repetitive “safe” completions. Interactive assistants usually prioritize responsive streaming + stochastic diversity controls instead—but **tool JSON** phases sometimes crank temperature down or constrain decoding toward valid structured completions.

### 4.4 Planning as generation constraining future generation

There is no persistent planner outside tokens. “Planning” means:

1. Earlier emitted tokens (explicit chain-of-thought or implicit scaffold) **condition** later tokens.  
2. Once a plan paragraph exists in context, attention can **lock onto** it, reducing deviation—similar to humans rereading their outline.

Plans therefore act as **self-fulfilling prefixes**: listing steps in order raises the probability that later tokens will cite those steps, invoke matching tool names, and avoid branches that contradict the written agenda—even when a better branch existed. In agent loops, the same mechanism implements “I’ll grep first, then read”: the grep *intent* tokens increase `P(tool call for Grep)` on subsequent positions much the way a partial JSON key steers the decoder toward valid closing syntax. Multi-step coding “strategies” are not executed by a separate executive; they are **sequential sampling commitments** where early choices narrow the feasible completion manifold for everything that follows.

If the initial plan tokens are wrong, the entire continuation trends wrong unless contradicted by strong observations (e.g., compiler errors fed back).

### 4.5 Autoregressive constraint and why chain-of-thought matters

Autoregressive decoding forces:

```
each token depends only on prior tokens (causal mask)
```

You cannot revise an earlier token without:

- continuing forward anyway (error persists), or  
- emitting a correction downstream, or  
- starting a fresh assistant message (protocol dependent).

Therefore **early misleading tokens are sticky**.

**Chain-of-thought** inserts intermediate tokens that reshuffle masses **before** committing externally impactful tokens (tool calls, edits). Even hidden scratchpads (if policy hides reasoning) still obey the same autoregressive mechanics—they’re just not shown to the user.

---

## 5. Chain of Thought — How “Thinking” Works

### 5.1 Reasoning tokens redistribute probability mass

Suppose internal thought tokens enumerate:

```
Candidate A: single Read of README  
Candidate B: Task subagent multi-file  
```

Even if the user never sees that text, once those tokens exist in the hidden prefix, later logits for `{ "tool": "Task" ...}` rise or fall.

Mechanically, it’s **extra context**—like talking yourself through a problem raises consistency of later steps **on distribution**.

### 5.2 Why thinking helps (mechanically)

Intermediate reasoning tokens are **extra conditioning context** for every subsequent forward pass—they literally extend the prefix on which the next softmax is computed.

- **Long-range hops → short-range steps:** A single jump from problem statement to patch is a hard predictive leap; spelling out intermediates turns it into a chain of easier conditional distributions (each step closer to local correlation structure the model saw in training).
- **Constraint surfacing before commitment:** Writing “must match exact path from Glob” raises attention to path tokens already in context before `{` and `"path"` lock the model into a concrete JSON string; skipping that step often yields plausible but wrong spellings.
- **Retrieval hooks in long contexts:** In wide transcripts, bullets and labels act as **high-salience positions** attention can revisit; without them, relevant tool output may sit in low-attention regions, including visually “buried” mid-sequence spans that the model underweights relative to the start and end of the packed context.
- **Error recovery affordance:** Visible reasoning makes mismatches easier for humans to catch early; hidden chains lack that external audit trail even though the mechanics are identical.
- **Tool ordering:** Enumerating order-of-operations (“read before replace”) increases consistency with harness-valid tool-call trajectories versus jumping straight to edits.
- **Calibration of verbosity:** The model can allocate more “thinking budget” to ambiguous tasks where the marginal value of another constraint sentence exceeds another sampling token from the answer distribution—still heuristic, not guaranteed optimal.

### 5.3 Limitation: reasoning can confidently propagate errors

There is **no guaranteed soundness checker**. A plausible-looking reasoning chain can:

- Mis-parse requirements  
- Lock onto wrong hypotheses  
- Increase confidence rhetorically without evidence  

Mechanically, every reasoning token is sampled like any other: a wrong “therefore” or mis-quoted number enters the prefix and **raises** the probability of later tokens that agree with that mistake (**confirmation bias in logit space**). Tool outputs help only when their tokens actually win attention mass against the entrenched narrative; if the model already committed to a detailed wrong story, it may summarize tool results selectively or stop calling tools early because the distribution says the task “feels done.”

Styles tuned for helpfulness and fluency [INSTRUCTGPT-2022] can make this worse in prose-heavy modes: confident hedging and coherent narrative arc are rewarded on distribution even when epistemic hygiene (citations, explicit uncertainty) is thin. **Mitigations** remain external: run tests, diff against `Read` snapshots, retry with “ignore prior plan and follow tool output only”—nothing in the stack proves intermediate thoughts.

### 5.4 Concrete micro-example

Task: fix off-by-one error.

Bad hidden chain:

```
“Probably an indexing bug in the loop at line 40.”
```

If line 40 is unrelated, subsequent tool calls target wrong region—each step conditioned on that mistake.

Good hidden chain:

```
“Search for slice operations touching user-reported symbol.”
```

Then `Grep` observations inject grounding tokens that contradict wrong guesses **before** edits finalize.

---

## 6. Every Tool — Exact Mechanical Specification

**Cross-cutting truths:**

- Tools execute in a **sandbox** with configurable permissions (filesystem, network).  
- Outputs become **tokens**; oversized outputs are **truncated** with explicit markers—truncation is a major failure source.  
- The model should prefer **specialized tools** over shell hacks (`cat`, `sed`) when policies forbid or discourage them—though not all deployments enforce this equally.

Unless noted, paths are workspace-relative or absolute per harness rules.

---

### 6.1 Read

**What it is:** Reads a **single file** from disk as UTF-8 text (binary files may be rejected or escaped depending on implementation).

**Reliability note:** Highly reliable when paths come from prior tool listings; fragile when the model guesses paths, omits pagination, or trusts truncated tail as “whole file.”

**Exact JSON input (representative schema):**

```json
{
  "path": "rel/or/abs/path.ext",
  "limit": 400,
  "offset": 1
}
```

- `path` (string, required): file to read.  
- `limit` (integer, optional): max lines when line-based paging used.  
- `offset` (integer, optional): 1-based line offset when paging.

**Returns:** File contents with optional line numbering metadata in the textual payload shown to the model.

**How the model generates correct inputs:**

- Copies paths discovered via `Glob` / `Grep` / prior listings (attention-mediated copying).  
- Uses conversation cues (`user attached file X`).

**When chosen over alternatives:**

- Known filename, need exact content.  
- Moderate size; fits tool limits better than shell `cat` noise.

**Failure modes:**

- Path typos → file-not-found.  
- Huge files → truncation; model believes file ends early.  
- Encoding issues → replacement chars or error.

---

### 6.2 Write

**What it is:** Creates or **overwrites** entire file with supplied contents.

**Reliability note:** Deterministic on the harness side (bytes written match payload); fragile for *intent* because one call can silently obliterate unrelated sections the model did not re-read.

**Exact JSON input:**

```json
{
  "path": "rel/or/abs/path.ext",
  "contents": "full file text…"
}
```

**Returns:** Success confirmation (and possibly metadata like bytes written).

**How inputs are produced:**

- Often after a `Read` of an existing file when rewriting wholesale (still risky).  
- Or fresh file creation when scaffold is small.

**When chosen:**

- New small files (`__init__.py`, config stubs).  
- Situations where patching is harder than full rewrite (simple generated artifacts).

**Failure modes:**

- Accidental **full replacement** destroying untouched sections—diff blowups, lost comments.  
- Path mistakes creating stray files.  
- Large contents hitting payload limits.

---

### 6.3 StrReplace

**What it is:** Applies **exact string substitution** in a file—typically **one** occurrence unless `replace_all`.

**Reliability note:** Precise surgical edits when `old_string` matches disk exactly; fragile to invisible whitespace, concurrent edits, and ambiguous duplicate matches.

**Exact JSON input:**

```json
{
  "path": "rel/or/abs/path.ext",
  "old_string": "exact contiguous substring",
  "new_string": "replacement",
  "replace_all": false
}
```

**Returns:** Patch confirmation; sometimes diff snippet.

**How inputs are produced:**

- Copy `old_string` verbatim from latest `Read` output of same revision.  
- Ensure newline style matches file reality.

**When chosen:**

- Targeted edits preserving bulk of file.  
- Refactors localized to known spans.

**Failure modes:**

- Zero matches: whitespace drift, CRLF differences, unseen concurrent edits.  
- Multiple matches when uniqueness assumed—wrong replacement site.  
- `replace_all` unintentionally broad edits.

---

### 6.4 Grep

**What it is:** Fast regex search (`ripgrep`-class engine in many deployments).

**Reliability note:** Trustworthy for “does this string exist?” on disk; fragile when regexes are wrong, scopes are too narrow, or `head_limit` hides the one match that matters.

**Exact JSON input (illustrative):**

```json
{
  "pattern": "TODO|FIXME",
  "path": "src/",
  "glob": "*.py",
  "type": "py",
  "output_mode": "content",
  "-C": 2,
  "multiline": false,
  "head_limit": 50
}
```

**Returns:** Matching lines with file paths and line numbers (per mode).

**How inputs are produced:**

- Literal symbols from stack traces or identifiers mentioned by user.  
- Regex when needing flexible patterns.

**When chosen:**

- Known needle text / symbol.  
- Audit (“who imports X?”).

**Failure modes:**

- Regex over/under escaping.  
- Huge matches truncated by `head_limit` → incomplete picture.  
- Wrong `path` scope missing occurrences elsewhere.

---

### 6.5 Glob

**What it is:** Filename pattern matching traversal (`**/*.ts`, etc.).

**Reliability note:** Reliable for filesystem truth of path lists; fragile when patterns are over-broad (truncated listings) or miss dot-directories unless explicitly included.

**Exact JSON input:**

```json
{
  "glob_pattern": "**/*.md",
  "target_directory": "docs"
}
```

**Returns:** Sorted paths list (often capped).

**How inputs are produced:**

- User mentions rough area (“all tests”).  
- Inference from project conventions (`**/test_*.py`).

**When chosen:**

- Unknown exact filenames.  
- Bulk discovery before targeted reads.

**Failure modes:**

- Pattern too broad → truncation hides matches.  
- Too narrow → empty result misleading (“repo empty”).  

---

### 6.6 SemanticSearch

**What it is:** Embedding / lexical hybrid **meaning search** over codebase chunks (often pre-indexed).

**Reliability note:** Good for discovery and navigation hints; fragile when indexes are stale, queries are vague, or snippets omit the authoritative definition among duplicates.

**Exact JSON input:**

```json
{
  "query": "Where is GPU detection implemented?",
  "target_directories": ["src/"]
}
```

**Returns:** Ranked snippets with paths and relevance text.

**How inputs are produced:**

- Natural-language intent distilled into short standalone queries (not conversational filler).

**When chosen:**

- Unknown symbol names but known behavior.  
- Architectural exploration.

**Failure modes:**

- Index stale vs disk → missing new files until reindex.  
- Concept drift (“billing” matches unrelated comments).  
- Over-trust: snippets omit conflicting definitions.

---

### 6.7 Shell

**What it is:** Executes shell commands (`bash` etc.) under sandbox policies.

**Reliability note:** High fidelity to real environment (exit codes, stdout) when commands succeed; fragile under sandboxes (missing deps/permissions), interactive hangs, and flaky network.

**Exact JSON input (illustrative):**

```json
{
  "command": "pytest -q",
  "description": "Run unit tests quietly",
  "working_directory": "/home/adam/improve-ai",
  "block_until_ms": 120000,
  "required_permissions": ["network"]
}
```

**Returns:** Stdout/stderr streams, exit code, timing metadata.

**How inputs are produced:**

- Copies commands from README/CI configs.  
- Constructs pipelines after inspecting package managers.

**When chosen:**

- Tests, builds, formatters, package installs.  
- Git operations (when allowed).

**Failure modes:**

- Interactive prompts hang until timeout.  
- Missing permissions causes failures interpreted wrongly as code bugs.  
- Non-deterministic network flakes.

**Policy tension:** shells can bypass specialized tools—good for power, bad for safety determinism.

---

### 6.8 Task (Subagent)

**What it is:** Spawns a **nested agent** with separate budget and often narrowed tool allowlist to parallelize exploration.

**Reliability note:** Strong for breadth-first recon with isolated budgets; fragile to instruction ambiguity, lossy roll-up summaries, and the parent not re-verifying claims.

**Exact JSON input (conceptual; names vary by deployment):**

```json
{
  "description": "Repo reconnaissance",
  "prompt": "Find project purpose by reading top-level metadata and src/. Return structured bullets."
}
```

**Returns:** Consolidated textual report for parent consumption.

**How inputs are produced:**

- Parent delegates breadth when sequential reads too slow—see `PROCESS.md` cold-start pattern.

**When chosen:**

- Large unknown surface area.  
- Parallelizable multi-file reconnaissance.

**Failure modes:**

- Subagent misses nuance parent would catch—lossy compression in summary.  
- Misinterpreted instructions propagate upstream.  
- Budget exhaustion mid-exploration → partial answers treated as complete.

---

### 6.9 WebSearch

**What it is:** Queries a web search API, returns summarized snippets + URLs.

**Reliability note:** Useful for steering toward primary sources; fragile to SEO spam, homonyms, and stale summaries—always verify via `WebFetch` or the user’s link.

**Exact JSON input:**

```json
{
  "search_term": "Ollama HTTP API eval_duration field meaning",
  "explanation": "Verify timing metadata fields for benchmarking plan"
}
```

**Returns:** Short answers with citations (format varies).

**How inputs are produced:**

- Distilled keywords + version hints (“Fedora 43”, library version).

**When chosen:**

- Facts absent locally (API semantics, error codes).  
- Up-to-date docs beyond training cutoff.

**Failure modes:**

- Stale SEO pages / wrong library homonyms.  
- Snippet hallucination if model extrapolates beyond returned text.

---

### 6.10 WebFetch

**What it is:** HTTP GET fetch + readability extraction (HTML → markdown-ish text).

**Reliability note:** More faithful than search snippets when the URL resolves; fragile to paywalls, bot blocks, and aggressive truncation mid-document.

**Exact JSON input:**

```json
{
  "url": "https://example.com/docs/api"
}
```

**Returns:** Page text (truncated) + maybe title.

**How inputs are produced:**

- URLs taken from WebSearch results or user-provided links.

**When chosen:**

- Need single canonical doc page body.

**Failure modes:**

- Paywalls / bot blocking → empty body.  
- Massive pages truncated mid-spec.  
- Unsafe content executed only as text—but still can socially engineer downstream steps.

---

### 6.11 AskQuestion

**What it is:** Interactive clarification UI—presents **multiple-choice** (or constrained) questions to the user and blocks until answers arrive as structured selections.

**Reliability note:** Ground truth for user preferences when options are well-formed; fragile when questions omit valid choices, over-segment the workflow, or go stale after the user changes the repo.

**Exact JSON input (conceptual):**

```json
{
  "title": "Benchmark focus",
  "questions": [
    {
      "id": "metric",
      "prompt": "Which metric matters most?",
      "options": [
        {"id": "speed", "label": "Throughput / latency"},
        {"id": "quality", "label": "Output quality scoring"}
      ],
      "allow_multiple": false
    }
  ]
}
```

**Returns:** Mapping of question IDs → selected option IDs; renders as additional **user** context on resume.

**How inputs are produced:**

- Model enumerates mutually exclusive implementation forks needing human preference.

**When chosen:**

- Ambiguity with high reversal cost.  
- Legal/product preference outside code inference.

**Failure modes:**

- Over-questioning breaks flow—users skip.  
- Wrong option sets omit viable paths (“none of the above” missing).  
- Questions stale after user edits files mid-flight.

---

### 6.12 TodoWrite

**What it is:** IDE-side task tracker update—not filesystem mutation.

**Reliability note:** Reliable as a transcript of claimed progress; fragile as a *substitute* for verification—merge/id mistakes can erase history or leave phantom `in_progress` items.

**Exact JSON input:**

```json
{
  "merge": true,
  "todos": [
    {"id": "1", "content": "Read target modules", "status": "completed"},
    {"id": "2", "content": "Implement feature X", "status": "in_progress"}
  ]
}
```

**Returns:** Confirmation snapshot echoed back.

**How inputs are produced:**

- Planner breaks multi-step coding into ordered items; statuses evolve as tools complete.

**When chosen:**

- >2 meaningful steps with branching dependencies (visibility + coordination).

**Failure modes:**

- Wrong `merge` semantics wiping prior tasks if `false`.  
- Status drift (`in_progress` never cleared).  
- Cosmetic tracking unrelated to real verification → false sense of completeness.

---

### 6.13 ReadLints

**What it is:** Pulls **diagnostic messages** (type/linter/compiler) from IDE language services.

**Reliability note:** Fast signal for syntax/types when the language server is warm; fragile when LS is uninitialized, configs differ from CI, or diagnostics lag after edits.

**Exact JSON input:**

```json
{
  "paths": ["src/foo.py", "src/bar.py"]
}
```

`paths` optional—omit for workspace-wide diagnostics in some integrations.

**Returns:** Structured issues with file, range, severity, message.

**How inputs are produced:**

- Immediately after edits to files with strong language servers (TS/Python).

**When chosen:**

- Validate edits without full test suite.  
- Catch syntax errors early.

**Failure modes:**

- LS not ready → empty diagnostics despite broken code.  
- Different diagnostics locally vs CI.  
- Focusing only on lints misses behavioral bugs.

---

## 7. What the Model Cannot Do

### 7.1 No persistent memory

Weights are **frozen** at inference; conversation state persists only as externally stored tokens. Long chats hit summarization/truncation—earlier details may be **physically absent** from attention. Products may add vector stores or “memory” features, but those are **retrieved and serialized into the same token channel**; nothing is recalled unless it is re-injected into the forward pass. Session restarts, branch switches, or compaction can drop threads of reasoning the user still remembers—plan accordingly with explicit files, tickets, or repeated quotes of critical constraints.

### 7.2 No true understanding (only pattern completion)

Internal mechanisms approximate retrieval + compression + procedural patterns learned from data. There is **no verified semantics layer** ensuring correctness. The model can mirror **useful abstractions** (types, APIs, test expectations) because training distribution correlated text with outcomes, not because it *knows* your invariant holds. Conversely, it can violate “obvious” semantics if the local completion pattern is strong—especially under distribution shift (new frameworks, internal-only DSLs, adversarially weird tokens).

### 7.3 No reliable confidence estimation

Softmax probabilities are **not** calibrated guarantees of truth—especially across domains. High fluency correlates weakly with factual accuracy. Ask-for-a-number style uncertainty from the model is itself another completion; it can be overconfident on nonsense or underconfident on trivia. Treat numeric “probabilities” as internal scores, not Bayesian credences, unless a product explicitly calibrates and documents them (rare in general chat).

### 7.4 No guaranteed self-awareness of errors

The model can assert certainty incorrectly; detecting mistakes generally requires **external** signals (tests, types, user pushback, tool errors). It cannot run an exhaustive symbolic proof of its patch against your spec inside the weights. Self-correction loops (“let me reconsider”) help only when new tokens actually **condition** on contradicting evidence—otherwise they are **more fluent completion** that may double down. Version control, CI, and deterministic tools remain the audit trail.

### 7.5 No learning during conversation

Online weight updates are uncommon in production assistants; feedback might **log** for future training, but current session doesn’t retroactively alter parameters. The model will not “remember” this bug fix tomorrow unless distilled into weights offline or re-taught via context next time. Persistent improvement is therefore a **pipeline** concern (fine-tuning, RAG indexes, prompt/templates), not something that accrues automatically from a single long chat.

---

## Closing stance

Treat the assistant as a **stochastic token interface** lashed to deterministic tools: powerful when observations continuously ground decoding; dangerous when tool use is skipped or truncated context hides contradictions. Survivability comes from **forcing observation loops** (read → edit → test → read logs) rather than trusting monologues.

## Sources (inline citations in this page)

| Source ID | Use in this document |
|-----------|----------------------|
| `[VASWANI-2017]` | Scaled dot-product and multi-head self-attention as defined for transformers. |
| `[INDUCTION-2022]` | Attention head specialization, copy-style behavior, induction-like patterns. |
| `[BPE-2016]` | Byte-pair and subword tokenization. |
| `[SENTENCEPIECE-2018]` | SentencePiece-style, language-independent subword tokenizers. |
| `[INSTRUCTGPT-2022]` | RLHF / instruction-following style tuning shaping tool use and fluent reasoning. |
| `[LLAMA3-2024]` | Order-of-magnitude context window sizes and large vocabulary scales. |

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
