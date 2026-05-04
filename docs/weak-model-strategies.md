> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](ai-mechanics.md) | [Context Window](context-window.md) | **Weak Model Strategies** | [Replication Guide](replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# Weak Model Strategies

**Scenario:** You only have a small local model (roughly 3B–7B parameters [MISTRAL-2023], [QWEN2-2024]). You cannot call a frontier closed API. You are willing to spend more wall-clock time and more compute per user message because quality matters more than latency.

**Claim:** You cannot magically turn a 3B model into a single-shot Claude. You *can* often approximate **strong-model usefulness** by treating the weak model as a **stochastic worker** inside a **verification and search harness**. This document is the blueprint.

---

## 1. The Core Insight

### One roll versus many rolls

A strong model is like a skilled craftsperson who usually nails the answer on the first try. A weak model is closer to a diligent novice: **sometimes brilliant, often mediocre, occasionally confidently wrong**.

Formalize “good enough” as a Bernoulli trial:

- Let \(p\) be the probability that **one** generation meets your quality bar (passes validators, matches intent, is safe).
- Let \(q = 1-p\) be the probability it fails.

If failures are **independent** across regenerations (not always true in practice—see caveats below), the probability that **at least one** of \(N\) tries succeeds is:

\[
P(\text{at least one success}) = 1 - q^N = 1 - (1-p)^N.
\]

**Concrete example:** Suppose a weak model produces an acceptable answer **40%** of the time (\(p = 0.4\), \(q = 0.6\)).

- \(N = 5\): \(1 - 0.6^5 = 1 - 0.07776 = 0.92224 \approx \mathbf{92.2\%}\)
- \(N = 10\): \(1 - 0.6^{10} \approx 1 - 0.0060466 \approx \mathbf{99.4\%}\)

So “run it again” is not superstition; it is **exponential probability stacking**—assuming independence.

### The central challenge: selection without a teacher model

The trap: **generating many answers is easy; knowing which one is best is hard** when you do not have Claude-in-the-loop as a judge.

This document’s evaluation strategies (Section 2) exist to answer:

> Among \(N\) candidates, which one should survive?

Without a strong judge, you lean on **structure** (schemas), **physics of code** (tests, linters), **redundancy** (voting), and **consistency checks** (cross-review).

A weak model’s own ranking (“pick your favorite of these three”) is often as biased as its first draft: the same blind spots that produced bad candidates can also mis-score them [INSTRUCTGPT-2022]. So the scalable pattern is to **outsource preference** to anything with sharper edges than logits: parsers that reject malformed JSON, compilers that reject ill-typed patches, and test runners that reject wrong behavior. When those signals disagree (two candidates pass tests but differ), you escalate to cheap model-on-model cross-checks only as a **tie-break**, not as the primary oracle.

Selection also needs **calibration**: define the bar up front (must pass property X, must not touch file Y) so “best” is not renegotiated per sample. Logging why a candidate lost (lint rule ID, failing assertion) makes the harness debuggable when the model improves but selection still feels random.

### Independence caveats (read before you trust the exponent)

Real generations are **not** always independent:

- Temperature 0 repeats mistakes.
- Same prompt biases all samples the same direction.
- Tool traces can be systematically wrong (wrong library, wrong API).

**Mitigations:** vary prompts slightly, vary ordering of examples, use diverse tools/parsers, use different random seeds, split roles (generator vs verifier), and prefer **decorative diversity** (different decomposition paths) over raw rerolls.

**Concrete failure modes:** If the base model “believes” the user’s file path is under `src/foo` but the repo uses `lib/foo`, ten rerolls may all hallucinate the same import and fail the same way. Training-style alignment can also make refusals and hedges correlate across samples when the prompt trips the same policy pattern [INSTRUCTGPT-2022]. Independence improves when you change *task structure*: one sample outlines tests first, another writes code first, a third uses a different library from an allowed list—so mistakes decohere even though the weights are identical.

Treat \(N\) as **effective** breadth: correlated errors mean the exponent in \(1-(1-p)^N\) is optimistic; decorrelation is sometimes worth more than increasing \(N\) alone.

### Time cost with parallelism

Let:

- \(T_g\) = latency of one forward pass / generation (depends on hardware, batching, context length).
- \(T_e\) = time to evaluate one candidate (often dominated by tests or sandbox runs, not the LM).

If you run \(N\) generations **sequentially**, wall-clock is roughly \(N \cdot T_g + N \cdot T_e\).

If you run \(N\) generations **in parallel** on separate copies of the weights (or batch prefill efficiently), wall-clock is closer to:

\[
T_{\text{wall}} \approx \max(T_{g,i}) + \text{evaluation pipeline}.
\]

**Survival insight:** weak-model strategies trade **serial intelligence** for **parallel breadth**. Your constraint becomes **VRAM / instances**, not “how smart is one forward pass.” Practical deployments map instances to loaded model copies or batched slots; memory per slot depends on weight quantization (for example post-training schemes that preserve accuracy at 4-bit weight grids) and on KV-cache growth with context length [LLAMA-CPP], [GPTQ-2023].

---

## 2. Evaluation Strategies (How to Pick the Best Answer)

This is the spine of the whole approach. A weak model becomes usable when **selection is mostly mechanical**.

### Deterministic validators (schemas, linters, parsers)

**What:** Anything that returns `PASS/FAIL` without asking an oracle human.

Examples:

- **JSON / protobuf / OpenAPI**: parse and validate against a schema; reject invalid payloads.
- **SQL**: `EXPLAIN`, schema checks, forbidden-keyword scanners.
- **Code:** `ruff`, `eslint`, `mypy`, `tsc --noEmit`, `cargo check`.
- **Safety filters:** regex blocklists for secrets, `curl` guards, path traversal checks.

**Strength:** Fast, cheap, auditable.  
**Weakness:** Correct code can fail style checks; incorrect code can pass trivial checks.

### Test-based evaluation

**What:** Run the artifact where truth lives: unit tests, property tests, golden-file diffs, snapshot tests, fuzz harnesses (bounded), CI scripts.

**Pattern:**

1. Candidate proposes a patch.
2. Apply patch in isolated workspace (container, git worktree).
3. Run [`pytest`](https://docs.pytest.org/) `-q`, `go test ./...`, etc.
4. Score = weighted failures + runtime regression penalties.

**Strength:** Grounded in execution.  
**Weakness:** Tests can be incomplete; flaky tests destabilize selection.

### Majority voting (for discrete choices)

**What:** For **finite** outputs (tool name, enum, plan step among alternatives), sample \(k\) votes and take plurality.

Works best when errors are **not perfectly correlated** across samples.

### Cross-verification (same weights, reviewer prompt)

**What:** After candidate \(A\) is produced, ask the model again with a **different system prompt**:

> “You are a verifier. List defects. If none, say PASS.”

This is not a stronger model—it is **role isolation**: the same checkpoint is steered by a contrasting system message, and SFT/RLHF-style instruction tuning makes that steering materially change behavior [INSTRUCTGPT-2022]. Weak models often critique better than they originate (Section 5).

Keep verifier prompts **adversarial to scope creep** (“do not rewrite; only list defects with line references”) so the second call does not silently become a second generator.

### Consistency checking

**What:** Multiple independent derivations should agree.

Examples:

- Generate answer twice with different decomposition; compare final normalized forms.
- Ask model to re-derive result using an alternate method (symbolic vs numeric).
- Check that API calls implied by prose actually appear in tool traces.

### Cascading confidence (cheap votes → expensive votes → human)

**What:** A staged gate:

1. **Auto:** schema + lint + quick tests.
2. **If disagreement or low margin:** cross-verify + broader tests.
3. **If still unresolved:** pause for human, or fall back to conservative behavior (“do nothing destructive”).

This is how you avoid paying the full \(N\)-way cost on easy messages.

---

## 3. Technique 1 — Best-of-\(N\) Sampling

### Mechanism

1. Sample \(N\) completions for the same structured task.
2. Score each with deterministic + test signals (Section 2).
3. Select argmax score; tie-break with secondary metrics (smallest diff, simplest change).

In practice you also decide **when** to stop early: if the first candidate clears all gates with a wide margin, you may skip remaining samples to save budget (cascade from Section 2). Conversely, if scores cluster tightly, extra draws or a fresh prompt mutation can break ties without hand-waving. Keep the scoring function **versioned** next to your eval logs so you can tell whether a regression came from the model or from a changed weight on `w_tests`.

Best-of-\(N\) pairs naturally with **bounded output**: capped tokens, patch hunks only, or JSON envelopes that validators can reject quickly. That keeps \(T_e\) predictable when \(N\) grows.

### Where it works vs where it hurts

**Strong fit:**

- Code edits with tests.
- Tool calls with schema validation.
- Regex extraction with parser verification.
- Config generation validated by dry-run.

**Weak fit:**

- Open-ended writing where “best style” is subjective without a rubric.
- Long-horizon planning with no executable checker.
- Novel architecture decisions with ambiguous trade-offs.

### Pseudocode

```text
function best_of_n(task_spec, N):
    candidates = []
    for i in 1..N:
        # Optional: mutate prompt slightly for diversity
        y_i = weak_model.generate(task_spec.prompt_variant(i))
        if not hard_gate(y_i):      # schema/safety
            continue
        score_i = (
            w_schema * schema_ok(y_i) +
            w_lint   * lint_ok(y_i) +
            w_tests  * test_score(y_i) +
            w_tokens * -cost(y_i)
        )
        candidates.append((score_i, y_i))

    if candidates empty:
        return ESCALATE_TO_HUMAN_OR_SAFE_FALLBACK

    return argmax(candidates)
```

### Choosing \(N\) (practical defaults)

These are **starting points**—always measure \(p\) on your harness.

| Task profile | Example | Suggested \(N\) |
|---|---|---|
| Simple | One-file tweak, obvious intent | **3** |
| Medium | Multi-file feature with decent tests | **5** |
| Complex | Cross-cutting refactor, integration surface | **10** |

If evaluation is expensive (heavy integration tests), prefer smaller \(N\) plus stronger gates, or use cascade (Section 2).

---

## 4. Technique 2 — Committee Voting for Tool Selection

### Mechanism

At a decision point (which tool? which branch?), spawn \(k\) independent **classification generations**:

- Same underlying weights.
- Optionally different prompt shuffles / temperatures / exemplars.

Take the **majority vote** over discrete tool labels.

Implementation detail: each voter should see **only** the fields needed for the decision (minimal context) so length limits and “lost in the middle” effects hurt all voters less equally. If you reuse the exact same few-shot block for every voter, systematic biases can sneak back in; shuffle exemplar order or swap in alternate tool descriptions for decorrelation. Log per-voter labels when debugging wrong majors so you can see whether failure is low \(p\) or correlated mistakes.

### Mapping to `PROCESS.md` decision steps

Think of each gate in the behavioral spec as a **finite policy decision**:

| `PROCESS.md` theme | Committee-friendly decision object |
|---|---|
| Interpret user intent (question vs build vs meta) | Vote over `{explore, implement, plan, debug, meta}` |
| Ask vs proceed | Vote over `{ask_clarifying, proceed_with_assumptions, proceed_with_safe_default}` |
| Exploration depth | Vote over `{minimal_reads, targeted_reads, broad_reads}` |
| Tool choice | Vote over `{read_file, grep, shell, web_fetch, ...}` |
| Risky ops | Vote over `{allow, deny, request_confirmation}` |

**Important:** committee voting is for **discrete** forks. For open-ended content, use best-of-\(N\) + tests or generate-verify loops.

### Majority accuracy math (independent voters)

Suppose each voter picks the **correct** label with probability \(p\), independently. For \(k\) odd voters, majority is correct when **more than half** pick correctly.

Let \(X \sim \mathrm{Binomial}(k, p)\). Then:

\[
P_{\text{maj}}(k, p) = \sum_{i=\lfloor k/2 \rfloor + 1}^{k} \binom{k}{i} p^i (1-p)^{k-i}.
\]

**Worked baseline:** \(p = 0.7\).

- \(k = 3\):  
  \(\binom{3}{2}0.7^2 0.3 + \binom{3}{3}0.7^3 = 3 \cdot 0.147 + 0.343 = \mathbf{0.784}\) (**78.4%**)
- \(k = 5\):  
  \(\sum_{i=3}^{5}\binom{5}{i}0.7^i0.3^{5-i} \approx \mathbf{0.837}\) (**83.7%**)

**Connecting to common “rule-of-thumb” targets:**  
Headline jumps like “**70% → ~84% → ~91%**” typically correspond to **slightly higher per-voter accuracy** under independence, or to **decorrelated committee members** (different prompts/seeds) making effective \(p\) higher than a single-shot naive probe suggests.

Calibrated examples:

- To reach **~84%** majority accuracy at \(k=3\), need \(p \approx 0.75\) (compute: \(P_{\text{maj}}(3,0.75)=0.84375\)).
- To reach **~91%** majority accuracy at \(k=5\), need \(p \approx 0.78\) (\(P_{\text{maj}}(5,0.78)\approx 0.926\)).

**Operational takeaway:** committees buy robustness when single-shot tool routing is your dominant failure mode—which matches many agent stacks.

---

## 5. Technique 3 — Generate-Then-Verify Loop

### Roles

- **Generator:** proposes completion / patch / plan.
- **Verifier:** checks constraints, lists defects, outputs structured verdict `{PASS, FAIL, reasons[], severity}`.

Same weights; **different instructions** and often **different context packing**. The loop is **not** “magic self-play”: it is alternating optimization under two different restricted policies—one that must produce a candidate artifact, one that must emit a structured critique of that artifact. Instruction-tuned behavior diverges sharply by system prompt and reward-style training even when logits come from the same backbone [INSTRUCTGPT-2022].

Mechanistically, you strip **verifier** context down to the artifact plus the rubric (constants, API contracts, failing test output). The **generator** round may include broader repo hints; the verifier should not need them if the spec is complete—if it does, that is a signal your spec is underspecified.

### Loop

```text
y = generator(task)
for iter in 1..max_iters:
    v = verifier(task, y)
    if v.verdict == PASS:
        return y
    y = generator(task, prior=y, feedback=v.reasons)
return SAFE_FALLBACK_OR_ESCALATE
```

Typical `max_iters`: **3** (generator → verifier → regenerate → verifier …).

### Why verification can be easier than generation

Weak models struggle with **global synthesis** (“write perfect code end-to-end”). They are often better at **local pattern recognition**:

- “This JSON key is missing.”
- “This violates the invariant stated in the prompt.”
- “Test failure indicates off-by-one.”

Verification collapses the task into **checklist scanning**, which is a narrower attention pattern than open-ended creation.

**Trap:** a weak verifier rubber-stamps failures. Mitigate with:

- forced structured output (machine-parseable verdict),
- mandatory citation of evidence (quote failing lines),
- cross-verifier disagreement triggers escalation.

---

## 6. Technique 4 — Step Decomposition

### Idea

A 3B model may be unreliable on **end-to-end** reasoning while reliable on **micro-steps**:

- extract filenames mentioned,
- classify intent,
- propose a single function signature,
- write one test,
- implement minimal code to green that test.

Each step should commit an **inspectable** artifact (JSON decision, unified diff, test list) so the orchestrator can branch without re-parsing prose. When a micro-step fails, retry just that node with tighter instructions or a smaller context slice rather than rereading the whole conversation. Families like Llama 2 and Llama 3 span 7B through much larger scales [LLAMA2-2023], [LLAMA3-2024]; the point here is not an exact tier but that **the same** small checkpoint can cover more ground when its workload is sliced into checks between calls.

### Orchestrator is deterministic code

The orchestrator should be boring Python/Go/Rust:

- state machine,
- explicit queues,
- timeouts,
- sandbox execution,
- retries with backoff.

LLM calls become **nodes** in a graph, not “please do everything.”

### Templates

Maintain decomposition templates by task type:

- **Bugfix template:** reproduce → localize → minimal patch → tests → lint.
- **Feature template:** spec bullets → API shape → tests-first → implement → docs snippet.
- **Refactor template:** behavior lock via tests → mechanical rename/move → compile → test.

### Pipeline beats bulk parameters (illustrative)

A caricatured comparison:

- **Single-shot 13B:** one prompt: “implement entire subsystem.” [LLAMA2-2023]
- **7-step 3B pipeline:** classify → route → plan skeleton → codegen slice → verify → fix → summarize.

Empirically in constrained settings, **narrow prompts + checks** often beat **one heroic completion** from a slightly larger model—because errors are caught **before** they compound. Published 7B-class models already reach surprisingly strong task scores when the task is well-scoped [MISTRAL-2023], [QWEN2-2024]; decomposition turns “one huge scope” into many such scopes.

---

## 7. Technique 5 — Tree Search

### Mechanism

Instead of committing to the first interpretation, **fan out**:

1. Generate \(b\) plausible interpretations / partial plans (branching factor \(b \approx 3\)–\(5\)).
2. Score partial nodes with cheap validators (schemas, static checks, small tests).
3. **Prune** branches that fail hard gates early.
4. Expand promising nodes until depth budget or success.

At each node, prefer **cheap** eliminations first (parse, typecheck, tiny unit tests) before paying for full integration runs; that mirrors how breadth-first search gets its name—wide shallow probes before deep commitment.

### AlphaCode-style intuition (high level)

Competitive coding systems like **AlphaCode** (DeepMind) leaned on **massive sampling + filtering + clustering / ranking**, i.e., exploring a space of programs rather than trusting one greedy decode [ALPHACODE-2022]. The published pipeline generated large candidate sets, executed them against hidden test bundles, kept programs that passed, and grouped **semantically** near-duplicates so the next stages did not waste compute on equivalent solutions.

You can picture this as **breadth-first survival of the syntactically valid and passing-simple-tests**, even if your scale is smaller than competition infrastructure: the qualitative lesson is that **coverage** (many diverse programs) plus **execution** (filters tied to real I/O) beats “one best-looking completion” from greedy decoding.

Your local analog:

- parallel samples,
- early execution-based elimination,
- optional clustering of semantically similar solutions to avoid redundant work.

### Compute vs wall-clock with parallelism

Let branching factor be \(b\) and depth \(d\). Worst-case node expansions scale like roughly \(O(b^d)\) **without pruning**.

But wall-clock with \(P\) parallel workers scales roughly like:

\[
T_{\text{wall}} \approx O\left(\frac{b^d}{P}\right) \times (\text{node evaluation time}),
\]

early pruning improves constants dramatically.

### ASCII tree diagram

```text
                         [user task]
                               │
           ┌───────────────────┼───────────────────┐
           │                   │                   │
      [interp A]           [interp B]           [interp C]
           │                   │                   │
       prune FAIL           expand               expand
                               │                   │
                          [patch B1]           [patch C1]
                               │                   │
                          tests PASS?          lint FAIL
                               │                   │
                            KEEP ✓              prune ✗
```

---

## 8. Technique 6 — Specialized Model Instances

### Same weights, different system prompts

Examples:

- **Planner:** outputs milestones + risks + unknowns (no code).
- **Tool-selector:** emits strictly structured tool plan.
- **Coder:** only writes diff hunks against a provided skeleton.
- **Reviewer:** only lists defects + severity.

Reuse the **same** checkpoint file for each role; only tokenizer special tokens, system strings, and allowed output schemas change. That keeps deployment simple while still giving each call a **single** success criterion to optimize. When a role drifts (the “planner” starts coding), tighten the system instruction and strip channel affordances (no diff format in planner prompts).

### Why specialization helps weak models

Small models lose coherence when the prompt mixes many objectives (“be creative, be safe, be terse, also choose tools, also cite sources”). **Isolation reduces interference.** Capacity is spent on one attention pattern at a time: route → extract → patch → audit [INSTRUCTGPT-2022]. Chat-tuned models follow the **steering** implied by the system/developer message more reliably when it is short and non-contradictory than when it bundles every policy you have ever wanted.

You also gain **testability**: a reviewer that only emits JSON defects can be unit-tested against synthetic bad patches; a hybrid “do everything” prompt cannot.

### Example pipeline

```text
request
   │
   ▼
 Planner (constraints + milestones)
   │
   ▼
 Tool-selector (reads minimal context only)
   │
   ▼
 Coder (narrow window; must conform to interface)
   │
   ▼
 Reviewer (structured verdict)
   │
   ▼
 if FAIL: return to Coder with bullets; else ship
```

---

## 9. Technique 7 — Iterative Refinement With Memory

### Diminishing-error intuition (example trajectory)

Suppose each **full pass** improves artifact quality on your rubric:

- Pass 1: **60%**
- Pass 2: **75%**
- Pass 3: **85%**

This is not automatic; it holds when passes have **measurable defects** and verifiers catch them reliably. If later passes cannot observe what went wrong (opaque “make it better”), gains saturate fast—you get polished wording on still-broken logic. Tie each pass to **artifacts**: failing test names, coverage gaps, linter codes.

### External memory (scratchpad files)

Instead of stuffing everything into one bloated context window:

- write intermediate artifacts to disk (`plan.md`, `tests.json`, `notes/`),
- reload only what the next role needs,
- keep prompts short and task-local.

Treat scratchpads like a **narrow waist** in a pipeline: stable filenames, small JSON schemas, and simple integrity checks (line counts, hashes) so the orchestrator notices truncation before a bad file poisons the next model call. Version or timestamp intermediates when you retry so the model does not read a stale plan after a failed test run.

### Why passes beat “one giant rewrite”

Later passes are **editing problems**:

- apply a finite defect list,
- fix failing tests,
- shrink diff size.

Editing reduces degrees of freedom; weak models behave better. A full rewrite asks for global consistency in one shot; incremental passes anchor to **existing** structure (current file layout, prior green tests) so the model edits a smaller hypothesis space. Combine with generate-verify (Section 5): each pass ends after verifier PASS or a bounded defect budget, which keeps refinement from drifting into endless prose churn [INSTRUCTGPT-2022].

---

## 10. Putting It All Together — The Weak-Model Architecture

### Combined design

Layers:

1. **Router / classifier:** committee vote on intent + risk tier (`PROCESS.md` mapping).
2. **Decomposer:** template-selected micro-steps (Technique 4).
3. **Tooling:** committee tool selection at forks (Technique 2).
4. **Work:** generate-verify loops for substantive artifacts (Technique 3).
5. **Breadth:** best-of-\(N\) on hard codegen blocks (Technique 1).
6. **Interpretation risk:** shallow tree search when ambiguity is high (Technique 5).
7. **Polish:** iterative refinement + scratchpad memory (Techniques 6–7).

### ASCII diagram (end-to-end)

```text
                         ┌─────────────────┐
                         │  User message   │
                         └────────┬────────┘
                                  │
                         ┌────────▼────────┐
                         │ Intent committee │ (vote)
                         └────────┬────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │ Risk gates + validators    │
                    └─────────────┬─────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              │                   │                   │
      low ambiguity           medium              high ambiguity
              │                   │                   │
              │                   │            ┌──────▼──────┐
              │                   │            │ Tree search │
              │                   │            │ 3–5 branches│
              │                   │            └──────┬──────┘
              │                   │                   │
              └───────────────────┼───────────────────┘
                                  │
                         ┌────────▼────────┐
                         │ Template planner │
                         │ (scratchpad out) │
                         └────────┬────────┘
                                  │
                         ┌────────▼────────┐
                         │ Tool committee   │ (per fork)
                         └────────┬────────┘
                                  │
                         ┌────────▼────────┐
                         │ Worker instances │
                         │ Planner/Coder/... │
                         └────────┬────────┘
                                  │
                    ┌─────────────▼─────────────┐
                    │ Best-of-N + tests        │
                    │ Generate-verify (≤3)       │
                    └─────────────┬─────────────┘
                                  │
                         ┌────────▼────────┐
                         │ Final reviewer   │
                         │ + cascade rules  │
                         └────────┬────────┘
                                  │
                         ┌────────▼────────┐
                         │ Answer / patch   │
                         └─────────────────┘
```

### Call budget and latency expectations

Typical ranges when implemented eagerly:

- **Total weak-LM calls per user message:** roughly **25–40** (votes + verifier iterations + shallow search + refinement).
- **Wall-clock vs single strong call:** about **3×–5×** with good parallelism and early pruning—sometimes better if strong model would otherwise iterate slowly with human.

Heavy stacks are call-count dominated: three committee votes per fork, tree search with \(b \approx 3\) and depth 2–3, plus two verifier rounds, add up quickly even when each forward pass is short. Instrument **per-stage** latency so you can trim the deepest loop first (often shallow search or redundant reviewer passes). Interactive UX may cap parallelism (user-visible streaming) even when the GPU could run more workers; batch “quiet” refinement after a first candidate ships if that fits your product.

### Hardware sketch

Quantized **7B** at Q4 often lands around **~4 GB** VRAM per instance for **weights alone**; add KV-cache memory proportional to batch, context length, and head dimensions—rule-of-thumb planning often assumes **6–8 GB** per concurrent 7B slot with moderate contexts on consumer GPUs [LLAMA-CPP]. GPTQ-class 4-bit recipes report strong perplexity retention for generative PTMs when calibrated per layer [GPTQ-2023].

- **5 parallel instances** ⇒ on the order of **~20–35 GB** VRAM budget depending on context and implementation ⇒ commonly fits **one RTX 3090 / 4090** class GPU (24 GB) for several moderate-context workers if you quantize and manage batching.

CPU-only is possible but parallelism advantages shrink; still workable with smaller \(N\) and more sequential cascades. Multi-user **throughput** may favor one larger model over five tiny ones; this doc assumes you already committed to a single-GPU or small-cluster footprint.

### Quality expectation (honest band)

With disciplined evaluation harnesses, many coding-assistant-shaped workflows can land in the neighborhood of **80%–90% of “Claude-like usefulness”** on **tasks with executable checks**. That band is aspirational, not a theorem: it emerges when tests catch wrong behavior and ambiguity is low, similar to where medium-scale open chat models are positioned relative to frontier instruction-tuned stacks on narrow benches [MISTRAL-2023], [QWEN2-2024], [LLAMA2-2023], [LLAMA3-2024].

That remaining gap shows up where frontier models shine: **ambiguous product judgment**, **long-context synthesis**, **subtle security reasoning**, **nuanced writing**, **under-tested domains**. Expect more **human-shaped** failures there—reasonable prose hiding wrong premises—even when the harness is excellent.

---

## 11. The Diminishing Returns Curve

Weak-model stacks exhibit **ceiling effects**. More sampling fixes variance; it does not grant omniscience.

| Task class | Typical plateau (well-harnessed) | Why ceilings exist |
|---|---|---|
| Simple deterministic edits | **~99%** usefulness | validators + tests dominate |
| Medium engineering tasks | **~85%–90%** | integration gaps, incomplete tests |
| Complex multi-step projects | **~70%–80%** | compounding mistakes, hidden requirements |
| Architecture / product trade-offs | **~50%–60%** | weak causal models + no ground truth oracle |

### Honest closing

**80% of Claude is still enormously useful** when it means: local-first, air-gapped survivable, reproducible, and *yours*.

Build the harness first—validators, tests, isolation, logging—then spend GPU cycles. **Compute buys attempts; structure buys judgment.** A week tightening your pytest suite often lifts usable throughput more than swapping from one 7B checkpoint to another [ALPHACODE-2022].

Treat weak-model stacks as **engineering systems**: you will know you succeeded when most regressions show up in telemetry (which gate failed) rather than as mysterious quality “feel.”

---

## Sources

| ID | Topic |
|---|---|
| `[ALPHACODE-2022]` | Competition-level code generation via large-scale sampling, filtering, and clustering |
| `[GPTQ-2023]` | Accurate post-training quantization for generative transformers |
| `[INSTRUCTGPT-2022]` | Instruction tuning and RLHF effects on alignment and behavior |
| `[LLAMA-CPP]` | GGUF inference, VRAM and KV-cache behavior in practice |
| `[LLAMA2-2023]` | Llama 2 family scales and design (e.g., 7B/13B/70B) |
| `[LLAMA3-2024]` | Llama 3 herd scales and context |
| `[MISTRAL-2023]` | Mistral 7B and strong small-scale capabilities |
| `[QWEN2-2024]` | Qwen2/2.5 family capabilities at small/mid scales |

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.

---

## Next Step: The Recursive Orchestrator

The techniques in this document treat each user request as a flat sequence of model calls. The next level: an **orchestrator agent** that decomposes complex tasks, spawns specialized sub-agents (planner, coder, reviewer, explorer), and applies these same weak-model strategies at every level — including the orchestrator itself.

This pushes the ceiling higher on Tier 2-3 tasks by isolating context, specializing prompts, and enabling parallel execution.

- **[Orchestrator Architecture](../orchestrator/architecture.md)** — how recursive delegation works, role prompts, depth limits, when to recurse vs stay flat
- **[Orchestrator Evaluation](../orchestrator/evaluation.md)** — 35-task benchmark for measuring whether orchestration actually helps
- **[Orchestrator Implementation](../orchestrator/implementation.md)** — full Python build guide (~680 lines)
