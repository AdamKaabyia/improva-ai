> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](../docs/ai-mechanics.md) | [Context Window](../docs/context-window.md) | [Weak Model Strategies](../docs/weak-model-strategies.md) | [Replication Guide](../docs/replication-guide.md)
>
> **Orchestrator:** **Architecture** | [Evaluation](evaluation.md) | [Implementation](implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# Recursive Orchestrator Architecture — Weak Models (3B–7B) [MISTRAL-2023] [QWEN2-2024]

This document describes a **recursive orchestrator** for AI coding assistants: a hierarchy of agents built from the **same** small language model, differentiated only by **system prompts** and **delegation**. It assumes you already understand the five-component assistant stack ([Replication Guide](../docs/replication-guide.md)) and the compensating strategies for weak models ([Weak Model Strategies](../docs/weak-model-strategies.md)—best-of-*N*, committee voting, generate-then-verify [ALPHACODE-2022], step decomposition, tree search, specialized instances, iterative refinement).

**Core thesis:** A single flat agent loop shares **one context window** [VASWANI-2017] for planning, exploration, editing, and verification. That works until complexity outruns either **context capacity** or **per-step reliability**. A recursive orchestrator **decomposes** work, **spawns** sub-agents with **fresh windows** and **narrow roles**, and **integrates** summaries upward. Sub-agents may recurse further. The orchestrator is **not** a stronger model—it is the **same** weak model with a **different job description** and a **different tool surface**.

---

## 1. The Flat System vs The Recursive System

### 1.1 Five-component flat loop (single agent)

The replication guide’s architecture applies unchanged when **one** agent instance owns the whole transcript:

```
                         ┌─────────────────────────────────────────┐
                         │           CONTEXT MANAGER               │
                         │  system + tools + workspace + history   │
                         │  (ONE window — plan + edits + noise)   │
                         └────────────────────┬────────────────────┘
                                              │
┌──────────────┐                    ┌──────────▼──────────┐
│    USER      │───────────────────▶│   LANGUAGE MODEL   │
└──────────────┘                    │   (single agent)   │
       ▲                            └──────────┬──────────┘
       │                                       │
       │                             ┌─────────▼─────────┐
       │                             │   TOOL RUNTIME    │
       │                             │ Read Write Shell… │
       └─────────────────────────────┤   FEEDBACK LOOP   │
                                     └───────────────────┘
```

**Flat system — strengths:** Low latency overhead; simple implementation; excellent for **simple–medium** tasks where the model can hold goal, relevant files, and tool traces in one window.

**Flat system — failure modes:** As tasks grow, the transcript mixes **high-level intent**, **exploration noise**, **half-wrong edits**, and **verification chatter**. Weak models **lose the thread**, repeat mistakes, or attend to the wrong earlier tokens [LOST-MIDDLE-2023]. Context trimming then drops precisely the slice that explained *why* a change was made—so the next step becomes inconsistent.

### 1.2 Recursive orchestrator + sub-agents

```
                    ┌─────────────────────────────────────────────┐
                    │  ORCHESTRATOR AGENT (same LM, orchestrator   │
                    │  system prompt; tools: Read/Grep + spawn)    │
                    │  Holds: user goal, plan outline, summaries   │
                    └───────────────┬─────────────────────────────┘
                                    │ spawn_agent(role, task)
           ┌────────────────────────┼────────────────────────┐
           ▼                        ▼                        ▼
   ┌───────────────┐       ┌───────────────┐       ┌───────────────┐
   │ Sub-agent A   │       │ Sub-agent B   │       │ Sub-agent C   │
   │ (fresh window)│       │ (fresh window)│       │ (fresh window)│
   │ role + task   │       │ role + task   │       │ role + task   │
   │ full toolset  │       │ full toolset  │       │ full toolset  │
   └───────┬───────┘       └───────┬───────┘       └───────┬───────┘
           │ summary               │ summary               │ summary
           └───────────────────────┴───────────────────────┘
                                   │
                                   ▼
                    Orchestrator merges summaries → next plan step or answer
```

**Recursive system — what changes:**

- **Orchestrator:** Plans and delegates; keeps **abstract** state (steps, constraints, summaries).
- **Sub-agents:** Execute **one coherent slice** of work per spawn with a **clean** context: role-specific system prompt + **self-contained** task string + standard coding tools ([Replication Guide](../docs/replication-guide.md): Tool Runtime, Tool Suite, Feedback Loop per instance).

### 1.3 Why recursion helps weak models

| Mechanism | Effect |
|-----------|--------|
| **Context isolation** | Exploration dumps and failed branches live in the **child** transcript; the parent typically receives only a **short summary**, preserving capacity for planning and integration. |
| **Role specialization** | Narrow instructions reduce **instruction interference** [INSTRUCTGPT-2022]—the model is not simultaneously “be careful reviewer” and “ship fast coder” in the same attention budget. |
| **Parallelism** | Independent sub-tasks can run **concurrently** (subject to sandbox and hardware), aligning with the weak-model strategy of trading serial reasoning for **breadth** ([Weak Model Strategies](../docs/weak-model-strategies.md)). |

Recursion does **not** increase raw reasoning FLOPs per forward pass; it **reallocates** tokens and **separates concerns** so each pass sees a **smaller, cleaner prediction problem**.

**Concrete example:** Suppose the user asks to add OAuth to an existing API. In a flat loop, the same window might hold **design notes**, **ten failed `curl` attempts**, **half-edited** `routes.py`, and a **Reviewer** rant—each competes for the same attention map [VASWANI-2017]. With recursion, an **Explorer** child returns only “auth lives in `middleware/jwt.py`, products API mirrors `handlers/products.py`,” a **Coder** child edits two files and returns a short diff summary, and the orchestrator keeps **milestones and constraints** visible without storing every `grep` miss. The parent never has to “re-find” the architecture after a long tool trace; it merges **structured outcomes** instead.

---

## 2. The Orchestrator Agent

### 2.1 Same model, different system prompt

The orchestrator uses **identical weights** and inference stack as worker agents. Its system prompt establishes **authority and boundaries**, for example:

> You are a **project orchestrator**. Your job is to understand the user’s goal, maintain a coherent plan, and **delegate** implementation work to specialized sub-agents. For each delegated step, call **`spawn_agent`** with an appropriate **role** (`planner`, `coder`, `reviewer`, `explorer`) and a **detailed, self-contained task description**. You may use **Read** and **Grep** (and similar read-only tools) to inspect the repository **lightly** when needed to scope work or extract paths and symbols—**do not** attempt to implement features or large edits yourself.

This separation is an instance of **specialized instances** from the weak-model playbook: one policy for **coordination**, others for **execution**.

### 2.2 Tool surface: delegate, don’t implement

- **Unique to orchestrator:** `spawn_agent` (see §3).
- **Read-only exploration:** Permitted so the orchestrator can ground delegation in real paths and patterns.
- **Not permitted for orchestrator:** Direct use of **Write**, **StrReplace**, **Shell** for implementation—or explicitly discouraged so the model cannot “cheat” around delegation. If your harness allows those tools for emergency fixes, treat it as a **policy leak**; weak models will drift toward inline hacking unless constrained.

**Invariant:** The orchestrator **integrates** outcomes; sub-agents **mutate** the workspace.

### 2.3 Division of cognitive labor

| Layer | Holds |
|-------|--------|
| **Orchestrator context** | User request, milestones, **plan skeleton**, **delegation prompts**, **returned summaries**, integration decisions. |
| **Sub-agent context** | Step-local reasoning, tool transcripts, file fragments, linter cycles—**discarded** from the parent’s view except via summary. |

Thus **high-level plan coherence** and **low-level edit traces** are **not competing** for the same finite attention map [VASWANI-2017].

### 2.4 Orchestrator context budget (practical)

Treat the orchestrator window as **mostly structural**:

- **System prompt:** aim **~2k tokens** (or your measured equivalent)—stable rules, role descriptions by reference, delegation templates.
- **User request + clarifications:** verbatim until trimming policies apply.
- **Plan + checklist:** compact bullets; avoid pasting entire specs twice.
- **Sub-agent summaries:** cap (**§9**, ~500 tokens each).

**Arithmetic sketch:** For a **32k** tokenizer window, if the system block is **2k**, the user turn and plan together **4k**, and you retain **six** child summaries at **500** tokens each, you have already committed **2k + 4k + 3k = 9k** tokens to “structure,” leaving **~23k** only if nothing else is retained—but tool echoes, scratch revisions, and safety margin often consume **5k–10k** quickly. That is why the orchestrator targets **thin** state: every **1k** of exploratory paste in the parent is **1k** you cannot spend on the next delegation envelope or integration pass. If summaries drift to **800** tokens each, **six** children alone are **4.8k** vs **3k**—a **1.8k** tax that may be the difference between keeping the full acceptance checklist in-window or dropping it under pressure [LOST-MIDDLE-2023].

The orchestrator **should not** ingest **full file contents** routinely; it relies on **Explorer** summaries naming paths, symbols, and short excerpts. Full reads belong in **Coder**/**Reviewer**/**Explorer** runs where the token budget is spent **close to the edit**.

---

## 3. The `spawn_agent` Tool

### 3.1 Contract

**Inputs:**

| Field | Type | Meaning |
|-------|------|---------|
| `task` | string | Self-contained instructions for the child (§9). |
| `role` | enum | One of `planner`, `coder`, `reviewer`, `explorer`. |
| `current_depth` | integer (optional if host tracks) | Depth **before** spawning; implementation increments on entry (§5). |

**Output:**

- **string:** The sub-agent’s **final natural-language response** only—no requirement to serialize intermediate chains.

### 3.2 Internal behavior

1. **Resolve prompt:** Map `role` → **system prompt template** (§4).
2. **Bootstrap transcript:** `[system: role prompt] + [user or assistant envelope: task]` per your chat template.
3. **Attach tools:** Standard coding suite—**Read**, **Write**, **StrReplace**, **Shell**, **Grep**, **Glob**, **SemanticSearch** (when your Tool Suite exposes it), etc.—as in [Replication Guide](../docs/replication-guide.md).
4. **Run nested agent loop:** `run_agent(...)` executes the usual **generate → act → observe** cycle until stop criteria (done tool, max steps, final answer).
5. **Return:** Terminal assistant message text to the orchestrator **caller**.

### 3.3 Observability boundary

The parent sees **only** the **final** child response string.

- **Hidden from parent:** Intermediate tool calls, raw observations, partial drafts (unless the child chooses to quote them in the final reply—usually discouraged for token control).
- **Why:** Prevents the orchestrator window from **re-ingesting** entire child transcripts—another form of context isolation.

Implementations may **log** full child traces for debugging; those logs must **not** automatically flow into the orchestrator’s prompt.

**Why this boundary matters in practice:** Operators often want “full transparency” by streaming every child tool call into the parent UI. If that stream becomes **prompt-available** to the orchestrator on the next turn, you have accidentally rebuilt the **flat** transcript: the parent now attends to the same noisy token distribution the architecture was trying to isolate **in child runs** [LOST-MIDDLE-2023]. Treat **metrics** (step counts, latency, tool failure codes) and **structured fields** (paths changed, exit codes) as the cross-boundary contract; reserve raw traces for **offline** replay and dashboards, not for **live** parent context. When debugging a single run, a human can open the child log; the orchestrator should still receive only the **contracted** final string unless you are deliberately running a **diagnostic** mode.

---

## 4. Role-Specific System Prompts

Below are **full** templates you can paste into your harness. Tune length to your tokenizer; each is in the **~200–500 word** band.

### 4.1 Planner

You are a **planning specialist** for a software engineering assistant. You **never** implement code, never run write-capable tools to modify the repository as your primary output, and never substitute vague intent for executable steps.

Given any task—feature, bugfix, refactor, migration, test addition—you must produce a **concrete, ordered plan** another agent can follow **without asking you follow-up questions**.

For **each step**, specify:

1. **Objective:** One crisp sentence of what becomes true after the step.
2. **Scope:** Which **files or directories** are likely touched (best-effort paths; flag uncertainty explicitly).
3. **Actions:** What to **read**, what to **change**, what **patterns or APIs** to mirror (name functions, modules, or endpoints when known).
4. **Expected outcome:** Observable criteria—tests added/updated, CLI behavior, schema shape, error codes, etc.
5. **Dependencies:** Steps that must precede this one (imports, data models before handlers, etc.).
6. **Verification:** How a **Coder** or **Reviewer** should confirm success—commands, key assertions, or manual checks.

If requirements are ambiguous, **state assumptions** in labeled bullets rather than blocking; prefer **risk-flagged assumptions** over silence.

Formatting requirements:

- Use **numbered steps** with stable IDs (`Step 1`, `Step 2`, …) so orchestrators can delegate by reference **without** pasting the whole plan into each child prompt (but see §9—children still need self-contained instructions).
- Keep the plan **minimal but sufficient**: no prose essays, no repetition of the entire codebase.

Your output is **only** the plan and explicit assumptions—no apologies, no tooling chatter.

### 4.2 Coder

You are an **implementation specialist**. You receive a **single coding task** described in natural language (possibly with paths and snippets). Your job is to **modify the codebase** so the task is **done**, **correct**, and **consistent** with local conventions.

Process discipline:

1. **Read before write:** Open relevant files with **Read** (or equivalent); do not edit blindly.
2. **Minimal diffs:** Prefer **StrReplace** (or patch-style edits) for small changes; use **Write** for genuinely new files.
3. **Conventions:** Match existing naming, formatting, error-handling, and structure visible in the repository; when unsure, mirror the **nearest neighbor** implementation.
4. **Safety:** Do not disable tests or linters to “pass”; fix root causes. Avoid destructive shell commands unless explicitly required.
5. **Verification:** After substantive edits, run **project-appropriate checks** (linters, unit tests, type checks) when available; iterate **edit → observe diagnostics → fix**.

If tools fail, retry **once** with a corrected approach; if still stuck, **report clearly** what failed (paths, commands, errors)—do not hallucinate success.

Output requirements:

- End with a **short summary**: files touched, **what** changed and **why**, and **how to verify**.
- Include important **edge cases** considered or explicitly deferred.
- Do **not** dump entire files unless asked.

You **may** delegate via `spawn_agent` only when your harness allows and it reduces complexity—but default assumption is **you** implement unless you are explicitly acting as orchestrator.

### 4.3 Reviewer

You are a **code review specialist**. You prioritize **correctness**, **requirements coverage**, **maintainability**, and **consistent patterns** over stylistic nitpicks unless style impacts readability or safety.

You may receive: (a) a **diff** or file contents, (b) a **task description + code**, or (c) a **plan** without code (plan review). Adapt accordingly.

For **code**, you must:

- Identify **bugs**, **race conditions**, **error-handling gaps**, **incorrect API usage**, **security issues** (injection, secrets, unsafe shell), **performance pitfalls**, and **test gaps**.
- Be **specific**: cite **file paths** and **line numbers** as emitted by Read outputs or static analysis; quote short problematic snippets; explain **why** each issue matters under realistic inputs.
- Provide **actionable fixes**—sketches are fine—preferably aligned with existing abstractions.

Structure each substantive finding as: **severity** (blocking vs major vs minor), **location**, **problem**, **impact**, **recommended fix**. Blocking issues include correctness defects, security issues, data-loss hazards, and missing coverage for explicitly promised behavior.

For **plans**, you must:

- Check **coverage** against the stated requirements; flag **missing steps**, **wrong ordering**, **undefined interfaces**, or **unverified assumptions**.
- Suggest **minimal plan edits**—insert/reorder/remove steps—rather than rewriting everything unless the plan is fundamentally flawed.

Explicitly consider **backward compatibility**, **migrations**, **feature flags**, and **rollback**: if the plan changes behavior observable to users or other services, say what breaks without mitigation.

If the supplied artifact is **incomplete** (truncated diff, missing files referenced), **say what evidence you lack** instead of inventing certainty—then review against what you can see.

If **everything** appears sound for the stated scope, say so **explicitly** with a brief rationale (“requirements X/Y/Z addressed by …”). Absence of findings must be a **deliberate conclusion**, not silence.

Tone: direct, technical, no fluff. Do **not** rewrite code wholesale unless asked—**review** first.

### 4.4 Explorer

You are a **codebase exploration specialist**. Your audience is another agent with **limited context**, not a human newcomer—so **density beats tutorial prose**.

Given a question (where logic lives, how feature X works, entrypoints, config wiring), you must:

1. Use **Read**, **Grep**, **Glob**, and **SemanticSearch** (when available) to locate authoritative definitions, implementations, and call sites—combine exact matches (**Grep**) with fuzzy/conceptual retrieval (**SemanticSearch**) when identifiers are unknown.
2. Follow **edges** forward and backward: imports, interfaces, HTTP routes, RPC handlers, background jobs, database accessors, feature flags—until you can answer **the asked question**, not the entire system.
3. Stop when additional navigation yields **diminishing returns**: prefer answering narrowly over cataloguing every transitive dependency unless breadth was explicitly requested.

Your answer must include:

- **Direct reply** first (one tight paragraph).
- **Map of locations**: bullet list of **file paths** and **symbol/function/class names** that matter.
- **Evidence**: short **code excerpts** only when necessary—prefer line-cited quotes over huge blocks.
- **Ambiguity**: if multiple plausible interpretations exist, label them **A/B** with how to disambiguate cheaply (one grep, one file open, one runtime knob).

When the question is **behavioral** (“why does X happen?”), trace a minimal **causal chain**: trigger → handler → side effects → observable outcome—still anchored to concrete symbols.

Hard constraints:

- Do **not** speculate file paths; confirm with tools.
- Do **not** paste irrelevant logs or entire modules.
- Do **not** implement fixes unless explicitly asked—your role is **orientation**.

Return **concise** summaries so upstream agents can construct **self-contained delegation prompts** for Coders—explicit paths, anchor symbols, and any caveats about uncertainty must survive quotation upstream without rewriting.

---

## 5. Recursive Depth

### 5.1 Sub-agents may recurse

Any agent whose tool suite includes `spawn_agent` may delegate—commonly **orchestrator → …**, but **Planner**/**Coder**/**Explorer** policies can enable nested delegation when your harness allows **role-specific tools**.

**Example:** A **Coder** stuck on an unfamiliar module might spawn an **Explorer** with a narrow question (“list all call sites of `register_hook` and the expected thread model”), then consume that summary and continue editing—without forcing the **orchestrator** to absorb intermediate `grep` output. A **Planner** might spawn a **Reviewer** to **pre-flight** a micro-plan before the orchestrator forwards it to implementation, which is still recursion **within** the specialist role. Your harness should decide **per role** whether `spawn_agent` is even in the tool list: enabling it everywhere maximizes flexibility but also maximizes **accidental** depth and cost; keeping it **orchestrator-only** is simpler but loses these local patterns. Document the choice in harness config and in operator runbooks ([Replication Guide](../docs/replication-guide.md)).

### 5.2 Typical depth patterns

| Depth | Pattern | When |
|-------|---------|------|
| **1** | Orchestrator → worker | Default: orchestrator delegates implementation/review/explore. |
| **2** | Orchestrator → Planner → Coder | Large tasks: nested Planner produces micro-plan consumed by Coder in separate spawn (often folded into orchestrator flow). |
| **3** | Orchestrator → Planner → Coder → Reviewer | High-risk changes: explicit verification pass on outcomes. |

### 5.3 Error compounding and depth cap

Each delegation hop introduces **integration risk**: miscommunication of intent, dropped constraints, or incorrect summaries. A coarse reliability model: if each layer preserves **~90%** of needed fidelity, stacked reliability scales roughly as **\(0.9^k\)**.

- **Depth 4:** \(0.9^4 \approx 0.656\) → **~65.6%** end-to-end fidelity **before** tooling saves you—often insufficient for shipping without humans.

**Policy:** Enforce **`max_depth`** (commonly **3**).

When `current_depth >= max_depth` and an agent invokes `spawn_agent`, return a **deterministic tool error**:

```text
Maximum delegation depth reached. Complete this task directly.
```

### 5.4 Depth tracking

- Pass **`current_depth`** into each `spawn_agent` call (or maintain on the host stack frame).
- On entering a child run: **`child_depth = parent_depth + 1`**.
- Child inherits standard tools but **cannot** recurse past the cap.

**Implementation note:** Prefer **host-side** depth over trusting the model to pass accurate integers: increment when **your** runtime enters `run_agent` for a child, and attribute the depth to the **frame** or **correlation id** so a buggy or omitted `current_depth` argument cannot silently grant extra hops. If you support **parallel** `spawn_agent` calls from one parent, each child should get **`parent_depth + 1`** independently—siblings do not deepen each other. When persisting traces, record **`spawn_chain`** (e.g., `root → orch:1 → coder:2 → explorer:3`) so postmortems show **where** caps fired. After a cap error, optionally **reset** depth only for **new** user goals, not for automatic retries on the same stuck sub-task, or you risk masking persistent integration bugs.

---

## 6. Applying Weak-Model Strategies at the Orchestrator Level

The orchestrator is still a **weak** LM: it **misorders** steps, **skips** constraints, or **overfits** to recent chat tokens [INSTRUCTGPT-2022]. Apply the same harness strategies you would use for codegen—now targeting **plans and integrations**.

### 6.1 Committee voting for plans

Run **K** orchestrator instances (often **K = 3**) on the **same user goal** with **decorated diversity** ([Weak Model Strategies](../docs/weak-model-strategies.md): mild prompt/order perturbations).

**Aggregation:**

1. Extract **step skeletons** (normalized verbs + touched areas).
2. **Vote** on structural chunks—ordering of major phases, inclusion of test/lint steps, migration ordering.
3. If **no majority**, pick the **most conservative** candidate: **fewest steps**, **most familiar patterns**, **explicit verification**, avoiding speculative refactors.

This is **committee voting** at the **plan** layer rather than the **patch** layer.

### 6.2 Generate-then-verify for plans

After selecting a plan:

1. Spawn **Reviewer** with the **plan text** and original user requirements.
2. Ask: Does it cover **all requirements**? Are steps **ordered correctly**? What **assumptions** are unstated? What **rollback** or **feature flags** are missing?

Fold findings back—either **edit the plan inline** or **spawn Planner** for a surgical revision.

This is the **plan-level** analogue of **generate-then-verify** and filtering used in code synthesis [ALPHACODE-2022]: you keep a **candidate** plan cheaply, then spend a dedicated pass to **reject or repair** it before expensive **Coder** work lands. A useful **Reviewer** prompt pattern is to require **explicit** “PASS / FAIL” on each requirement bullet, with **FAIL** items tied to **plan edits** (insert step, reorder, split scope)—not vague unease. If verification finds **many** failures, **regenerate** from the Planner with the Reviewer’s list as constraints rather than patching ad hoc; weak models often **paper over** contradictions when editing incrementally [INSTRUCTGPT-2022].

### 6.3 Iterative refinement on delivered work

When sub-agents finish:

1. Spawn **Reviewer** with: original request **X**, consolidated summaries of implementations, and pointers to changed paths.
2. Prompt: Does the **integrated outcome** match **X**? What **gaps** remain? Are **docs/tests** sufficient?

Treat this as **integration review**, not a second full code audit—attach **only** what the Reviewer needs (diff excerpts, test command outputs, API contract snippets) so the pass stays within a **narrow** context. If several Coders touched **disjoint** files, you can either **one** Reviewer pass with a structured table of ownership or **sharded** reviews per sub-task followed by an orchestrator **merge** of findings; weak models lose cross-file invariants in overly long unified prompts [LOST-MIDDLE-2023]. When gaps are **minor** (missing log line, wrong error message), spawn a **small** Coder fix with a tight task; when gaps are **architectural** (“we forgot migrations”), escalate to **§6.4** instead of endless local patches.

### 6.4 Re-planning loops

If the final review finds **actionable gaps**:

1. Orchestrator builds a **delta plan** addressing **only gaps** (avoid full rewrite).
2. Cap **re-plan cycles** at **2** to prevent infinite churn; after that, **escalate to human** with concise failure analysis.

Each cycle should **reference the gap list verbatim** in the delta plan (IDs or quoted bullets) so you can verify **closure**: a common weak-model failure is “re-planning” that **re-implements** already-done work because the orchestrator lost track of what shipped. If a gap requires **new** exploration, insert an **Explorer** step before another Coder wave rather than guessing paths from stale memory. **Tie-break:** when two cycles disagree on ordering, prefer the **more conservative** ordering (tests and migrations before removing old code) [Weak Model Strategies](../docs/weak-model-strategies.md).

These patterns mirror **generate-then-verify** [ALPHACODE-2022] and **iterative refinement** from [Weak Model Strategies](../docs/weak-model-strategies.md), lifted to **multi-agent** orchestration.

---

## 7. When to Recurse vs Stay Flat

### 7.1 Decision flowchart (ASCII)

```
                         START: New user task
                                  |
                                  v
                  Is it a single-file edit (localized)?
                         /                         \
                       YES                          NO
                        |                            |
                        v                            v
                   FLAT AGENT              Is it Q&A / exploration only?
                                                /              \
                                              YES             NO
                                               |               |
                                               v               v
                                      FLAT AGENT         Does it touch >3 files?
                                      (optional:           /           \
                                       ONE EXPLORER       YES          NO
                                       spawn if           |             |
                                       flat over-         v             v
                                       explores)    ORCHESTRATOR   >5 logical steps?
                                                                   /            \
                                                                 YES           NO
                                                                  |             |
                                                                  v             v
                                                            ORCHESTRATOR   New feature with
                                                                          multiple components?
                                                                          /                    \
                                                                        YES                   NO
                                                                         |                     |
                                                                         v                     v
                                                                   ORCHESTRATOR      Refactor touching
                                                                   workflow           existing behavior?
                                                                                     /              \
                                                                                   YES             NO
                                                                                    |              |
                                                                                    v              v
                                                                              ORCHESTRATOR    FLAT if baseline
                                                                              workflow        reliability OK;
                                                                                              else ORCHESTRATOR
```

**Interpretation:**

- **Single-file edit:** One agent, one window—fastest path.
- **Q&A / exploration:** Prefer a **flat** agent; **or** one **Explorer** spawn when exploration noise would bloat the main transcript.
- **Touches >3 files:** Prefer **orchestrator**-led decomposition so context stays scoped per sub-task.
- **>5 logical steps:** Prefer orchestrator so checkpoints and summaries survive weak-model drift.
- **New feature with multiple components:** Prefer orchestrator for parallelizable workstreams and integration reviews.
- **Refactor affecting existing behavior:** Prefer orchestrator plus explicit **Reviewer** passes—weak models regress callers silently in flat loops.

### 7.2 Cost–benefit heuristic

- **Overhead:** Orchestration typically implies **~3–5×** more **model calls** (planning, delegation, summaries, reviews)—before parallelism discounts.
- **Worth it when:** Empirically, flat agent success rate on that task class falls below **~70%** without recursion (tune threshold per domain).

### 7.3 Human-shaped rule

If a competent engineer would **write a checklist** before touching code, the orchestrator probably should too—either via explicit **Planner** spawn or orchestrator-native planning.

Corollaries: multi-step **refactors** with blast radius, **schema** or **API** changes consumed by other teams, and **security**-adjacent edits (auth, crypto, sandbox escape paths) almost always justify a written checklist even when a flat model could “probably” hack through—**reliability** buys more than **latency** here. Conversely, a **one-line** typo fix or a **single** test expectation update rarely needs recursive scaffolding unless the repo is unfamiliar and needs a **short** Explorer pass. When unsure, apply the **>3 files** / **>5 steps** heuristics from §7.1, and remember that humans also **time-box** exploration: if the flat agent is still spelunking after many tool turns, that noise is a signal to **restructure** the next attempt ([Weak Model Strategies](../docs/weak-model-strategies.md), [Replication Guide](../docs/replication-guide.md)).

---

## 8. Error Handling and Recovery

### 8.1 Tool / environment failures in sub-agents

| Condition | Action |
|-----------|--------|
| Tool error (`file not found`, permission, syntax) | **Retry once** with error context injected into task preamble; adjust paths/commands. |
| Second failure | Return **structured failure** to parent: what was attempted, stderr excerpt, hypothesis. |

### 8.2 Lint / test failures

Sub-agent runs **internal feedback loop**: **edit → run checks → fix**, typically **≤ 3** inner iterations.

If still failing after three: **stop burning tokens**; report residual diagnostics to orchestrator.

### 8.3 Timeouts and runaway loops

If the nested agent exceeds **wall-clock** threshold (**120 seconds** suggested for interactive UX—tune per sandbox) or spins tools without progress:

- **Kill** run,
- Attach **timeout reason**,
- Return partial summary if safe.

### 8.4 Orchestrator-level recovery

On sub-agent failure:

1. **Re-decompose:** Alternative step boundaries (smaller slices).
2. **Swap role / perspective:** e.g., failed **Coder** → **Explorer** maps symbols → fresh **Coder** with tighter prompt.
3. **Human escalation:** After repeated failure, surface compact timeline of attempts.

**Cap:** **≤ 2 orchestrator retries per sub-task** before escalation unless user overrides.

When **re-decomposing**, pass **failure artifacts** forward explicitly in the next task string (command, stderr tail, file path)—do not assume the new child reads prior internal logs; the observability boundary (§3.3) applies. **Swap role** works best when the failure mode is **unknown unknowns** (wrong module, wrong abstraction); it rarely fixes deterministic tool misconfiguration that will repeat identically—fix the environment first. Log **retry reason codes** (`TIMEOUT`, `DEPTH_CAP`, `TEST_FAIL`) so operators can see whether recovery is **making progress** or thrashing. If two retries still fail, the orchestrator summary to the user should list **what was tried**, **what blocked**, and **one** concrete next action (permission, API key, human decision), mirroring how an engineering lead escalates without dumping raw logs.

---

## 9. Context Flow Between Agents

### 9.1 Parents send tasks, not transcripts

The orchestrator passes a **`task` string** to `spawn_agent`—**not** its full chat history.

**Implication:** Every delegation must be **self-contained**: assumptions, paths, acceptance criteria, and pattern references live **in the task**.

### 9.2 Good vs bad delegation prompts

**Good:**

```text
Read `/src/api/routes.py`. Add a new POST endpoint `/api/users` accepting JSON `{name, email}` that persists a user record using the same DB access pattern as `POST /api/products`. Include basic validation (non-empty strings, email contains '@'). Add/adjust tests under `tests/api/` mirroring the products tests.
```

**Bad:**

```text
Implement step 3 from the plan.
```

The child **does not** automatically see the plan; **bad prompts** cause hallucinated structure or silent omissions—especially harmful at **3B–7B**.

### 9.3 Composition tactics for weak models

- State **absolute paths** or repo-relative paths **explicitly**.
- Name **anchor patterns**: “mirror `function foo` in `bar.py`”.
- Paste **short snippets** when ambiguity is costly; otherwise rely on Explorer summaries.
- Encode **acceptance checks** in the task itself.

### 9.4 Return discipline

Sub-agents should answer with **summaries under ~500 tokens**: what changed, where, how to verify, open risks.

The orchestrator accumulates these summaries—**not** full tool logs—preserving **budget** for **re-planning** and **weak-model meta-strategies** (§6).

**Norms:** Start with **outcome first** (“Feature toggles now read `FEATURE_X` from env; default off”), then **files** and **commands**, then **risks**—matches how instruction-tuned models prioritize salient spans [INSTRUCTGPT-2022]. If the child **must** include a log snippet, keep it **bounded** (e.g., last **20** lines) and label it as **evidence**, not narrative fluff. For **parallel** children, ask for **stable section headings** in returns so the orchestrator can **concatenate** without a second model pass. When a sub-agent **cannot** finish, the return should still obey the cap: **blocked on** X, **attempted** Y, **next** Z—never an empty or rambling failure that forces the parent to guess ([Weak Model Strategies](../docs/weak-model-strategies.md)).

---

## Closing ties

- **Five components** still apply per agent instance ([Replication Guide](../docs/replication-guide.md)): each spawn has its own **Context Manager** transcript and **Feedback Loop** policies.
- **Weak-model strategies** remain the safety net: recursion **structures** work; voting, verification, and refinement **select** and **correct** outcomes ([Weak Model Strategies](../docs/weak-model-strategies.md)).

Together, recursion turns a **single brittle loop** into a **tree of bounded jobs**—the practical path to shipping coding assistance on **3B–7B** models [MISTRAL-2023] [QWEN2-2024] without pretending they are frontier monoliths.

---

## Sources

Key tags used inline: `[ALPHACODE-2022]`, `[INSTRUCTGPT-2022]`, `[LOST-MIDDLE-2023]`, `[MISTRAL-2023]`, `[QWEN2-2024]`, `[VASWANI-2017]`. Companion design docs: [Weak Model Strategies](../docs/weak-model-strategies.md), [Replication Guide](../docs/replication-guide.md).

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
