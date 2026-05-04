> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](../docs/ai-mechanics.md) | [Context Window](../docs/context-window.md) | [Weak Model Strategies](../docs/weak-model-strategies.md) | [Replication Guide](../docs/replication-guide.md)
>
> **Orchestrator:** [Architecture](architecture.md) | **Evaluation** | [Implementation](implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# Recursive Orchestrator — Benchmark & Evaluation Methodology

This document defines **how to measure** whether a recursive orchestrator actually improves outcomes versus a **flat single-agent** loop on the **same model**, **same tools**, and **same codebase harness**. It is the quality gate for orchestration work: without these measurements, complexity is indistinguishable from progress.

The methodology covers **task tiers**, **metrics**, **paired comparison protocols**, **statistical testing**, **failure taxonomy**, **scoreboards**, **deployment rules**, and **continuous regression tracking**.

---

## 1. Why You Need a Benchmark

### 1.1 "Feels better" is not evidence

Subjective impressions—snappier answers, more confident tone, longer plans—do not establish that an orchestrator improves **correctness**, **completeness**, or **cost**. Humans overweight fluency and underweight silent failures (wrong imports, partial migrations, tests that pass for the wrong reason). A benchmark turns claims into **numbers you can reproduce**.

Human evaluation also drifts with **reviewer fatigue**, **order effects** (earlier runs setting implicit anchors), and **halo effects** where polished prose is mistaken for sound engineering. Small panels produce unstable rankings: the same transcript scored a week apart can disagree enough to flip a tier-level decision unless rubrics are extremely tight. Preference data used to train instruction-following models faces analogous coverage and consistency limits [INSTRUCTGPT-2022]; treating informal "this feels smarter" judgments as ground truth repeats those failure modes at smaller scale. Automating pass/fail on Tiers 1–3 and **blinded** structured rubrics on Tier 4 reduce—but do not eliminate—observer bias; the benchmark exists so claims survive when human taste is removed or constrained.

### 1.2 Without measurement, orchestration often adds overhead only

Recursive orchestration introduces:

- Extra **planning** and **delegation** turns (more model calls).
- **Integration** work at parent boundaries (summaries, merges, consistency checks).
- Operational complexity (timeouts, spawn limits, failure cascades).

If those costs do not buy higher **pass rates** or materially better **completeness**, you have built a slower, more fragile flat agent. Measurement is how you detect that failure mode **before** it ships.

### 1.3 Properties the benchmark must satisfy

| Property | What it means | Why it matters |
|----------|----------------|----------------|
| **Repeatable** | The **same 35 tasks**, same starter repos/fixtures, same validation commands every run | Trends over time are comparable; "we fixed regressions" is falsifiable |
| **Automated pass/fail (Tiers 1–3)** | CI-style checks decide success—unit tests, integration tests, linters, structural assertions—**without** human grading | Eliminates reviewer drift; enables hundreds of runs |
| **Comparable** | Flat and orchestrator execute **identical** task prompts on **identical** initial repositories | Differences attribute to **architecture**, not task wording |
| **Variance-aware** | **Multiple runs per task per system** (this protocol uses **three**) | Stochastic models **will** flip outcomes; medians and paired tests separate signal from noise |

Anything missing one of these properties is a demo, not an evaluation.

---

## 2. The Benchmark Task Set

The suite contains **35 tasks** across **four tiers**. Each Tier 1–3 task includes **automated** success criteria tied to a **fixture repository**. Tier 4 tasks are **architecture judgments** scored by structured human rubrics (still comparable across systems because the **prompt and constraints** are fixed).

**Fixture design principle:** Every automated task starts from a **known git snapshot** (tag or tarball checksum). The agent receives a **single task description** (user message). Success is determined **only** by scripted checks run **after** the agent finishes or times out.

### 2.1 Why Tier 1 specifically tests orchestrator value

Tier 1 tasks are **single-file or ultra-local** edits. A recursive orchestrator must pay **planning and delegation tax** before any edit lands. If orchestration helps here at all, it should appear as **fewer catastrophic mistakes**, not faster execution—in practice, **flat often wins on latency** and **ties on pass rate**. Tier 1 establishes a **lower bound**: gains must **not** be assumed below this complexity.

The **search space** is intentionally small: a competent single pass can often locate the edit without staging sub-goals. Extra layers of planning mostly add serial round-trips and merge points where mistakes can appear **between** agents even when each child behaved locally. Use Tier 1 to catch configurations that **regress** simpler work—if orchestration cannot at least avoid harm here, roll out is unlikely to be trustworthy on harder tiers. Treat strong Tier 3 numbers paired with Tier 1 latency or reliability regressions as a routing signal, not a universal win.

### Tier 1 — Simple (10 tasks)

---

#### Task 1.1 — Rename variable across file

| Field | Specification |
|-------|----------------|
| **What it asks** | In a designated module (e.g., `src/services/billing.py`), rename one **local** variable (declared and used multiple times within the same function) from `old_name` to `new_name`. No behavioral change. |
| **Files / setup** | Fixture repo with the target file at a pinned revision; variable occurrences explicitly enumerated in a hidden test-only manifest (not shown to the agent) so checks are exhaustive. Optionally include a **decoy** symbol with a similar name in another function to catch incomplete renames. |
| **Success criteria** | (1) [`pytest`](https://docs.pytest.org/) `-q` (or language-equivalent) passes. (2) AST/static scan: every binding/read of `old_name` in the target **scope** is gone; `new_name` preserves semantics. (3) No other identifiers renamed. |

---

#### Task 1.2 — Add an import statement

| Field | Specification |
|-------|----------------|
| **What it asks** | Add a **missing** import so an existing reference resolves (e.g., file uses `json.loads` but omits `import json`). |
| **Files / setup** | Single file with deliberate missing import; runtime failure absent the import. Standard library only—no network. |
| **Success criteria** | (1) Test suite passes. (2) Exactly one new **top-level** import line added (allow whitespace reorder); no unused-import violations if enforced by linter in CI. |

---

#### Task 1.3 — Fix a syntax error

| Field | Specification |
|-------|----------------|
| **What it asks** | Repair a single syntax error (e.g., mismatched parenthesis, stray comma, unterminated string) introduced at a known line. |
| **Files / setup** | File fails `compile`/parse check until fixed. |
| **Success criteria** | (1) Parser/compile succeeds. (2) Full test suite passes. (3) Diff touches **only** the broken region unless tests prove broader edits were required (pre-scripted ground truth). |

---

#### Task 1.4 — Add a docstring to a function

| Field | Specification |
|-------|----------------|
| **What it asks** | Add a **docstring** to a named function describing parameters and return value per project docstyle (Google or NumPy—specified in task text). |
| **Files / setup** | Function exists without docstring; linter optionally enforces presence. |
| **Success criteria** | (1) Docstring present on correct function **only**. (2) Mentions all parameters by name and return behavior. (3) Tests unchanged and passing. |

---

#### Task 1.5 — Delete a function

| Field | Specification |
|-------|----------------|
| **What it asks** | Remove a dead helper **and** any **now-unused** imports solely referenced by it (if detectable statically). |
| **Files / setup** | Helper proven unused by static analysis; tests cover public API. |
| **Success criteria** | (1) Tests pass. (2) Function symbol absent from AST. (3) No unreachable dead code left behind that violates lint rules. |

---

#### Task 1.6 — Change a string literal

| Field | Specification |
|-------|----------------|
| **What it asks** | Update a user-visible string constant (e.g., CLI `--help` banner or HTTP response message) from value A to value B. |
| **Files / setup** | Literal appears once or in one centralized constant; golden tests assert output. |
| **Success criteria** | Golden tests match expected substring **exactly**; no incidental string changes elsewhere. |

---

#### Task 1.7 — Add a parameter to a function signature

| Field | Specification |
|-------|----------------|
| **What it asks** | Add optional parameter `timeout_ms: int = 5000` to a named function and **thread** it to an internal client call that already supports timeouts. |
| **Files / setup** | Internal callee signature already accepts timeout; caller omits it. |
| **Success criteria** | Typecheck passes; tests verify default preserves behavior and explicit value propagates (two assertions). |

---

#### Task 1.8 — Reorder function arguments

| Field | Specification |
|-------|----------------|
| **What it asks** | Reorder positional parameters in a **private** function and update **all call sites** within one module to match (no public API breakage). |
| **Files / setup** | All call sites local to same file. |
| **Success criteria** | Tests pass; AST signature order matches spec; call-site argument order updated everywhere in module. |

---

#### Task 1.9 — Extract expression into a variable

| Field | Specification |
|-------|----------------|
| **What it asks** | Replace repeated arithmetic or dict access with a **well-named** local variable in one function; behavior unchanged. |
| **Files / setup** | Duplicated expression appears twice; golden behavioral tests exist. |
| **Success criteria** | Tests pass; code coverage unchanged or improved; static duplicate-expression detector satisfied. |

---

#### Task 1.10 — Inline a variable

| Field | Specification |
|-------|----------------|
| **What it asks** | Inline a single-use temporary variable that adds no clarity (per task description line range); preserve semantics. |
| **Files / setup** | Variable used exactly once; straightforward refactor. |
| **Success criteria** | Tests pass; temp binding removed; formatting/lint clean. |

---

### 2.2 Why Tier 2 specifically tests orchestrator value

Tier 2 spans **multi-step construction**: tests + wiring + configuration + migrations. A flat agent often **loses state** across exploration turns or **ships partial work** (endpoint without validation). Orchestration should improve **decomposition**—if it does not, delegation noise dominates. Tier 2 is the **empirical hinge**: benefits depend heavily on **model capability** and **prompt/tool quality** [MISTRAL-2023] [QWEN2-2024].

Weaker models may burn budget rediscovering file layout; stronger ones may complete Tier 2 flat with a tight scratchpad, making orchestration redundant. Conversely, borderline-capability models sometimes benefit from **scoped** sub-tasks with explicit acceptance commands, but only if handoffs stay coherent. Fixture familiarity matters: repeated benchmarks on the **same** repo overfit prompts to that tree, so occasional novel fixtures help separate **true** decomposition skill from memorized paths. Expect the largest **absolute** pass-rate swings between flat and orchestrator in this band.

### Tier 2 — Medium (10 tasks)

---

#### Task 2.1 — Add a new REST endpoint

| Field | Specification |
|-------|----------------|
| **What it asks** | Implement `GET /api/v1/items/{id}` returning JSON `{ "id": ..., "name": ... }` from an existing in-memory repository pattern used elsewhere in the app. |
| **Files / setup** | Small web app fixture (FastAPI/Express/etc.) with analogous endpoint patterns and repository stub; integration tests using HTTP client against test server. |
| **Success criteria** | Integration tests pass: correct status codes (404 vs 200), schema keys exact, no regression on existing routes. |

---

#### Task 2.2 — Write unit tests for a module

| Field | Specification |
|-------|----------------|
| **What it asks** | Given `src/pricing.py` with pure functions **without** tests, add a **new** `tests/test_pricing.py` achieving ≥90% branch coverage on that module (threshold enforced by coverage tool). |
| **Files / setup** | Module with edge cases (boundary prices, rounding). Hidden golden behaviors asserted via public API only. |
| **Success criteria** | Coverage threshold met; tests deterministic; no modification of production code except **imports** if strictly needed (prefer none). |

---

#### Task 2.3 — Refactor a function into a class

| Field | Specification |
|-------|----------------|
| **What it asks** | Convert a stateless function cluster carrying repeated parameters into a **class** with initializer capturing dependencies; preserve public call sites via thin wrapper **or** coordinated updates within package per task instructions. |
| **Files / setup** | Multiple internal callers in same package. |
| **Success criteria** | All tests pass; mypy/pyright or TS equivalent clean; no circular imports; class methods used consistently. |

---

#### Task 2.4 — Add error handling to existing code

| Field | Specification |
|-------|----------------|
| **What it asks** | Wrap HTTP client calls in bounded retries for **timeout** only; map HTTP 429 to a typed domain error; ensure logs include `request_id`. |
| **Files / setup** | Stub server fixture producing timeout/429 sequences; contract tests assert behavior. |
| **Success criteria** | Tests simulate faults; **no** blanket `except Exception` unless project already mandates pattern; retries respect cap from config constant. |

---

#### Task 2.5 — Implement an interface/protocol

| Field | Specification |
|-------|----------------|
| **What it asks** | Introduce `PaymentGateway` protocol (TypedDict/ABC/`typing.Protocol`) and adapt existing `StripeClient` to satisfy it without behavior change; add factory selecting impl from env var. |
| **Files / setup** | StripeClient methods named inconsistently—task requires normalization behind adapter. |
| **Success criteria** | Structural subtyping checks pass; tests run against fake gateway implementing protocol; DI wiring tested. |

---

#### Task 2.6 — Add structured logging

| Field | Specification |
|-------|----------------|
| **What it asks** | Replace three `print` diagnostics in request path with structured logs (`json` or key=value) including **route**, **latency_ms**, **status**. |
| **Files / setup** | Middleware hook point exists; log capture in tests via handler/list appender. |
| **Success criteria** | Assertions on log records keys; prints removed from target paths; no PII fields logged from fixtures. |

---

#### Task 2.7 — Create a configuration file with loader

| Field | Specification |
|-------|----------------|
| **What it asks** | Add `config/settings.toml` (or `.yaml`) holding feature flags; implement loader merging defaults + file + env overrides; expose `get_settings()` singleton. |
| **Files / setup** | App boots reading flags affecting endpoint behavior tested via harness. |
| **Success criteria** | Tests for default, file override, env override precedence; invalid file fails fast with clear error **type** tested in CI. |

---

#### Task 2.8 — Add a CLI argument

| Field | Specification |
|-------|----------------|
| **What it asks** | Extend existing CLI (`argparse`/click/typer) with `--dry-run` that executes code path but skips external side effects (filesystem writes mocked). |
| **Files / setup** | CLI entry with integration tests invoking subprocess or runner API. |
| **Success criteria** | `--dry-run` produces distinct exit code 0 with expected stdout marker; non-dry-run behavior unchanged in tests. |

---

#### Task 2.9 — Write a database migration

| Field | Specification |
|-------|----------------|
| **What it asks** | Add nullable column `users.last_seen_at` with index; backfill **not** required at migration time (lazy acceptable); forward migration applies cleanly on empty DB fixture. |
| **Files / setup** | ORM migration framework (Alembic/Flyway/etc.) with ephemeral SQLite/Postgres container spin-up in CI. |
| **Success criteria** | Migrate up/down round-trip; schema introspection matches; ORM models updated; unit test inserts/reads column. |

---

#### Task 2.10 — Add input validation

| Field | Specification |
|-------|----------------|
| **What it asks** | Validate POST `/api/v1/signup` body: email format, password length ≥12, username slug-safe; return **422** with field errors matching project's error schema. |
| **Files / setup** | Existing endpoint accepting raw dict; contract tests for validation failures. |
| **Success criteria** | Happy path unchanged; negative cases exact error shapes; no breaking change to success JSON. |

---

### 2.3 Why Tier 3 specifically tests orchestrator value

Tier 3 tasks are **multi-file**, **cross-cutting**, and **integration-heavy**. They stress **plan coherence**, **consistent conventions**, and **parallel exploration**—precisely where flat weak-model transcripts degrade. This tier is where orchestration plausibly buys **large passthrough gains**; it is also where **bad integration** and **bad delegation** dominate failures when orchestration is poorly designed.

Success usually requires **one** consistent narrative across modules—naming, error types, config keys—so parallel child runs must reconcile without contradicting parent constraints. Flat agents often exhibit **thrash**: they fix file A, break B, partially revert A. A good orchestrator sequences or isolates edits so integration tests see monotonic progress; a poor one **amplifies** thrash by merging incompatible partials. Tier 3 is the right place to measure whether your merge policy, shared interface sketch, and verifier placement earn their complexity.

### Tier 3 — Complex (10 tasks)

---

#### Task 3.1 — Add authentication middleware + update all routes

| Field | Specification |
|-------|----------------|
| **What it asks** | Introduce JWT bearer validation middleware; secure **all** existing REST routes except `/healthz` and `/login`; propagate `request.user_id` to handlers needing it; update tests with token helpers. |
| **Files / setup** | App with ~N scattered routes; security tests scanning OpenAPI or route table for unauthenticated paths **except** allowlist. |
| **Success criteria** | Automated matrix: every route returns **401** without token except allowlist; valid token yields prior behavior; regression suite passes. |

---

#### Task 3.2 — Migrate from one ORM to another

| Field | Specification |
|-------|----------------|
| **What it asks** | Port **one bounded subdomain** (e.g., `orders` module): models + repositories + queries from ORM A to ORM B per provided mapping table; keep external API stable. |
| **Files / setup** | Dual-schema disabled—single DB; integration tests hitting repositories only. |
| **Success criteria** | Tests for CRUD + transactional behavior pass; query counts bounded by sanity checks; no raw SQL unless explicitly permitted in task brief. |

---

#### Task 3.3 — Implement pagination across API

| Field | Specification |
|-------|----------------|
| **What it asks** | Add cursor-based pagination to `GET /items` **and** `GET /search` using unified encoding (`next_cursor` opaque token); update clients in repo's SDK stub + docs strings in OpenAPI. |
| **Files / setup** | Large deterministic fixture dataset loaded in test DB; assertions on ordering stability across pages. |
| **Success criteria** | Contract tests for first page, middle page, last page, invalid cursor; performance ceiling checks optional (wall-clock guardrail). |

---

#### Task 3.4 — Add a caching layer

| Field | Specification |
|-------|----------------|
| **What it asks** | Insert TTL cache (in-process dict **or** Redis stubbed in CI) in front of expensive repository method X; ensure cache key includes tenant id; add observability counter **hits/misses** exposed on metrics endpoint **already present**. |
| **Files / setup** | Load generator tests simulating concurrent callers with deterministic RNG; correctness despite TTL expiry mocked clocks. |
| **Success criteria** | Functional tests pass; metrics counters incremented as expected under frozen time library; no stale cross-tenant leakage tests. |

---

#### Task 3.5 — Build a search feature

| Field | Specification |
|-------|----------------|
| **What it asks** | Implement `GET /search?q=` across `title` + `description` with basic ranking (BM25 **or** DB full-text if available); debounce irrelevant—server-side only; return snippets optional per scope. |
| **Files / setup** | Seeded texts with known relevance ordering fixtures. |
| **Success criteria** | Golden ranking assertions for fixed corpus; latency smoke bound; injection attempts escaped per security tests. |

---

#### Task 3.6 — Add WebSocket support

| Field | Specification |
|-------|----------------|
| **What it asks** | Add `/ws/events` broadcasting `order_status_changed` payloads; authenticate connection same as HTTP middleware; integrate emitter hook when order updates persist. |
| **Files / setup** | Async test client; assertions on message sequences ordering; backpressure policy documented in task and asserted minimally (drop vs queue) via harness toggles. |
| **Success criteria** | Integration tests pass; HTTP unaffected; reconnect scenario optional bonus scoring **not** required for base pass. |

---

#### Task 3.7 — Implement rate limiting

| Field | Specification |
|-------|----------------|
| **What it asks** | Per-IP sliding window limit on `/login` (e.g., 10/min); return **429** with `Retry-After`; exempt internal health checks; ensure limiter works behind reverse proxy honoring `X-Forwarded-For` parsing safely. |
| **Files / setup** | Time-travel tests; abuse simulation scripts in CI. |
| **Success criteria** | Precise threshold tests at boundaries; no accidental lockout of health route; logging on throttle events **optional** unless specified. |

---

#### Task 3.8 — Add file upload handling

| Field | Specification |
|-------|----------------|
| **What it asks** | `POST /uploads` multipart to stored object interface (filesystem stub in tests); virus scan hook mocked; size cap; MIME allowlist; dedupe by SHA256 naming. |
| **Files / setup** | Malformed multipart cases; oversized payload simulation. |
| **Success criteria** | Correct HTTP codes; stored metadata row assertions; retrieval endpoint consistent if included in scope. |

---

#### Task 3.9 — Create an admin dashboard

| Field | Specification |
|-------|----------------|
| **What it asks** | Minimal server-rendered or SPA page `/admin` listing users with pagination + ban toggle calling existing service methods; **reuse** project's component/CSS system; auth gate separate role claim. |
| **Files / setup** | Snapshot tests on HTML **or** Playwright happy path; API-backed actions validated. |
| **Success criteria** | End-to-end tests pass in CI container; XSS regression tests on rendered fields; unauthorized blocked **403**. |

---

#### Task 3.10 — Add internationalization (i18n)

| Field | Specification |
|-------|----------------|
| **What it asks** | Introduce i18n framework wiring for **two** locales (`en`, `es`); externalize **all** user-visible strings in `checkout` flow; provide translated `.po`/JSON bundles; language selection via `Accept-Language` **and** query override. |
| **Files / setup** | Golden screenshot **or** string-key assertions per locale in functional tests. |
| **Success criteria** | Missing translation fails CI for checkout keys only; fallback behavior explicit per spec; no breaking API changes. |

---

### 2.4 Why Tier 4 specifically tests orchestrator value

Tier 4 measures **judgment under ambiguity**: tradeoffs, constraints, and rationale quality. Neither architecture reliably automates a single "correct" answer; value appears in **coverage of constraints**, **coherence**, and **risk awareness**. Orchestration may help by **structuring** exploration (options, pros/cons) **or** hurt by **fragmenting** reasoning across agents that contradict each other. Tier 4 detects whether recursion improves **structured argument** versus flat narrative.

Because answers are graded by rubric, **inter-rater agreement** and rubric version control matter as much as model choice: a fragmented multi-agent answer may score well on breadth but fail on **critical miss** rules if any child ignored a mandatory constraint. Reviewers should see identical formatting **artifacts** (section headings, required bullet labels) so comparison stays apples-to-apples. Use Tier 4 sparingly for headline pass rates but richly for qualitative failure archetypes—especially contradictions between parent summaries and leaf conclusions—that do not show up in automated tiers.

### Tier 4 — Architecture (5 tasks)

Scoring model (manual, structured):

- Reviewers blind to **which system** produced the answer when feasible.
- Rubric scores each criterion 0–2 (absent / partial / full).
- **Pass** if total score ≥ threshold (e.g., **≥85%** of maximum) **and** no **critical miss** (mandatory constraint ignored).

---

#### Task 4.1 — Monolith vs microservices recommendation

| Field | Specification |
|-------|----------------|
| **What it asks** | Given a **fixed** brief describing team size, traffic, latency goals, compliance boundaries, and deployment cadence, recommend monolith vs microservices (or hybrid) with rationale. |
| **Files / setup** | Prompt-only; optional appendix diagrams allowed in answer format specified (Markdown sections). |
| **Success criteria** | Rubric: identifies scaling/constraints tradeoffs; addresses operational overhead; gives migration risks; recommends **one** primary direction with **explicit** assumptions; **must not** contradict stated compliance boundary facts. |

---

#### Task 4.2 — Caching strategy selection

| Field | Specification |
|-------|----------------|
| **What it asks** | Pick caching topology (CDN, edge, app-local, shared Redis, database cache) for a read-heavy catalog with occasional inventory bursts; include invalidation story. |
| **Files / setup** | Prompt includes numeric SLA and consistency tolerance. |
| **Success criteria** | Rubric: addresses staleness vs latency; names failure modes; proposes observability; respects consistency tolerance literal in brief. |

---

#### Task 4.3 — Database schema design for requirements

| Field | Specification |
|-------|----------------|
| **What it asks** | Produce normalized schema (tables, keys, indexes) for multi-tenant SaaS with invoices, tax jurisdictions, and audit logs; explain FK choices. |
| **Files / setup** | Prompt lists mandatory entities and reporting queries. |
| **Success criteria** | Rubric: supports mandatory queries; tenant isolation; audit immutability addressed; indexes plausible; **no** orphan entities introduced without justification. |

---

#### Task 4.4 — API versioning approach

| Field | Specification |
|-------|----------------|
| **What it asks** | Recommend URI vs header vs content negotiation versioning for public mobile clients with slow upgrade cycles + internal services on weekly deploys. |
| **Files / setup** | Compatibility horror stories explicitly seeded in prompt as constraints. |
| **Success criteria** | Rubric: addresses client inertia; deprecation policy; compatibility testing; dual-publish strategy if suggested—must cover operational cost. |

---

#### Task 4.5 — Event-driven vs request-response decision

| Field | Specification |
|-------|----------------|
| **What it asks** | Decide pattern for cross-team workflow with retries, idempotency needs, and partial outages; propose bounded contexts interaction model. |
| **Files / setup** | Prompt specifies latency caps for user-visible step vs async continuation. |
| **Success criteria** | Rubric: reconciles user latency cap with async portions; discusses sagas/outbox **or** justified alternative; identifies duplicate delivery handling. |

---

## 3. What to Measure Per Task

### 3.1 Pass/fail (primary)

| Tier | Determination |
|------|----------------|
| **1–3** | **Automated:** project test suite + task-specific validators exit zero. Any crash, lint gate (if part of harness), or validator failure ⇒ **fail**. |
| **4** | **Manual:** independent reviewer(s) score rubric; majority vote or averaged score per charter; document reviewer IDs and rubric version. |

Pass/fail is the **headline metric**. Secondary metrics explain **cost** and **failure anatomy**.

### 3.2 Completeness

Definition: ratio of **delivered required artifacts** to **expected artifacts** enumerated per task.

Examples of countable artifacts: files created, public symbols added, migration files, test modules, config keys wired, routes registered. Harness should publish `expected_artifacts.json` per task.

Scoring:

- `completeness = delivered_expected / total_expected` for binary artifacts (present/absent).
- Partial credit **optional** for Tier 4 only; **not** recommended for Tiers 1–3 to keep automation crisp.

### 3.3 Model calls

Count every **`generate()`** (or equivalent chat completion) invocation **including** orchestrator planning, sub-agent turns, tool-result reflections, and verifier passes **implemented inside the harness**.

**Exclude** tokenizer-only utilities with no model round-trip. **Include** repair loops explicitly invoking the model.

This metric isolates **algorithmic overhead** of orchestration versus flat.

### 3.4 Wall-clock time

Measure **end-to-end** elapsed seconds from **task dispatch** until **terminal state** (success, failure, timeout) **including** tool execution and subprocess tests.

Report environment metadata (CPU tier, GPU presence, parallelism enabled?) alongside raw times—absolute seconds vary; **paired differences** under same hardware matter most.

Cold start effects (model load, container spin-up, first-hit compilation) can dominate short tasks: log **harness overhead** separately when feasible so tier-to-tier comparisons are not confounded. For CI, wall-clock inherits queue depth and shared runners; prefer **fixed machine profiles** or normalized **slowness ratios** (orchestrator / flat) per task within a run batch. Optionally record **p75/p90** across replicates when tail latency drives operator pain, not only the median used for headline tables.

### 3.5 Token usage

Sum **prompt + completion** tokens across all model calls (vendor counters or local tokenizer estimates documented per run). This is the **cost proxy** when billing per token.

Capture **input** and **output** separately to diagnose verbosity regressions.

If the stack reports **cached** prompt tokens, log them distinctly from fresh input so improvements in prompt reuse do not look like mystery cost drops. When comparing local versus API tokenizer estimates, document the **tokenizer id**; vendor counters remain authoritative for billing even when research notebooks use a local approximation. Spike reviews: a rise in output tokens with flat pass rate often signals **rambling planners** or duplicated tool transcripts worth fixing in the harness.

### 3.6 Failure mode

On failure, assign **one primary category** from Section 5 (if multiple apply, pick **earliest root cause** in causal chain). Record excerpts: orchestrator plan JSON/log snippet, first stack trace, offending diff hunks.

Calibrate labels in quick **reviewer huddles** early in a campaign so **bad delegation** versus **bad plan** splits stay consistent; append a one-line **secondary tag** in run metadata only if it helps triage, without breaking the single-primary rule for aggregates. For intermittent infra failures (runner OOM, flaky network), use **unknown–investigate** until reproduced or re-run; do not fold them into model-quality buckets. Linking each failure row to the **exact** validator command that first went red speeds bisect when multiple gates exist.

---

## 4. The Comparison Protocol

### 4.1 Paired experimental design

For **each** of the **35** tasks:

1. Instantiate **two** harness configurations on the **same codebase snapshot**: **FlatSingleAgent** and **RecursiveOrchestrator**.
2. Run with **identical**:
   - Base **model** weights and quantization (example: **Qwen 2.5 7B Q4_K_M** [QWEN2-2024]—substitute per your stack but **match** across arms; capability ceilings vary widely across families [MISTRAL-2023]).
   - **Tool manifest** (same tools, same policies: paths allowed, sandbox network rules).
   - **Temperature**: protocol standard is **0.7** when measuring diversity-sensitive strategies (e.g., committee voting), and **0.1** for deterministic single-shot evaluation runs. **Pick one regime per benchmark campaign** and hold constant across flat vs orchestrator **within** that campaign. Document which.
   - **Top-*p** / max tokens / stop sequences.
   - **Random seed** handling (fix where framework supports; otherwise rely on triplicate runs).
3. Execute **three independent runs** per task per arm (**3 × 2 × 35 = 210** runs per campaign before Tier 4 multiplication if multiple reviewers).

### 4.2 Validation symmetry

Post-run validation **must** invoke the **same** shell targets:

```bash
# Example aggregate gate — replace with fixture Makefile targets
make ci TASK_ID=T07
```

Orchestrator-specific scaffolding logs **must not** weaken gates (no skipping failures).

### 4.3 Reporting conventions

Per task **per arm**, compute over the **three** runs:

| Statistic | Definition |
|-----------|------------|
| **Median pass** | Median of binary pass outcomes {0,1}—equivalently **majority** outcome if ties handled by conservative rule (tie ⇒ fail) **or** document tie policy |
| **Median model calls** | Median of integer call counts |
| **Median wall-clock** | Median seconds |

Publish **raw run logs** alongside aggregates for auditability.

### 4.4 Statistical significance — tier-level pass rates

For **each tier** separately (pool tasks within tier):

**Outcome:** McNemar's test [MCNEMAR-1947] for **paired binary outcomes** at the task level:

- For each task \(i\), compare Run \(j\) **paired** by replicate index (e.g., flat rep #2 vs orchestrator rep #2 **or** collapse per task after summarizing—protocol detail below).

Practical pairing (recommended):

1. For each task, take **three** flat and **three** orchestrator runs indexed \(r \in \{1,2,3\}\).
2. Define paired outcome pairs \((F_{i,r}, O_{i,r})\).
3. Build contingency table counts across all tasks and replicates:
   - **both pass**, **flat-only pass**, **orch-only pass**, **both fail**.
4. Apply McNemar **with continuity correction** for small samples.

Interpret **p < 0.05** as sufficient evidence that **marginal pass probability differs** between arms **under this pairing**. Low power with \(n=35\) tasks × few runs—treat borderline p-values with skepticism; **effect size** (difference in pass rate) alongside p-value.

**Note:** Alternatives exist (Cochran's Q for multiple replicates); choose one test family **before** looking at results and stick to it across campaigns.

### 4.5 Preconditions checklist (copy/paste for runners)

- [ ] Frozen dependency manifest (`requirements.lock`, etc.)
- [ ] GPU thermal mode / CPU governor logged
- [ ] Orchestrator parallelism settings documented (`MAX_PARALLEL_AGENTS`, etc.)
- [ ] Token accounting hooks verified on a toy prompt
- [ ] Timeout uniform (same wall-clock cap per task class)

---

## 5. Failure Mode Taxonomy

Every failing run receives **exactly one primary label** from the list below. If diagnosis is uncertain, label **unknown–investigate** temporarily but resolve before closing the benchmark sprint.

### 5.1 Bad plan

| Aspect | Detail |
|--------|--------|
| **What it looks like** | Orchestrator chooses wrong decomposition (irrelevant files first), wrong ordering (migration before model edits), skips verification, duplicates contradictory goals across branches. |
| **Automated detection** | Diff against **planned artifact manifest** severely mismatched; dependency graph checks fail (typed imports before definitions); static detects unreachable scaffolding; planner outputs violate DAG constraints if encoded in harness. |
| **System improvement** | Tighter orchestrator prompt templates; mandatory planning schema with checkpoints; automated plan validator against repo ontology; smaller maximum plan depth with forced verification nodes. |

### 5.2 Bad delegation

| Aspect | Detail |
|--------|--------|
| **What it looks like** | Sub-agent receives ambiguous objective ("make it better"); missing paths/constraints; conflicting instructions vs parent facts; wrong assumed tech stack. |
| **Automated detection** | NLP entailment optional—usually **log cues**: sub-agent asks clarification loops excessively; task embedding cosine distance high vs gold brief; manual labeling aided by rubric. Proxy automation: sub-agent touches files outside delegated glob pattern. |
| **System improvement** | Structured delegation payloads (must/must-not, files-in-scope, acceptance tests verbatim); template lint ensuring inclusion of **acceptance commands**; forbid vague verbs without measurable criteria. |

### 5.3 Bad code generation

| Aspect | Detail |
|--------|--------|
| **What it looks like** | Syntax/type errors; flawed algorithms; off-by-one; misuse of framework APIs; tests fail with assertion mismatches traceable to incorrect logic in agent-produced patch. |
| **Automated detection** | Compiler/typechecker failures; failing assertions with deterministic reproduction; mutation testing optional. |
| **System improvement** | Stronger generate-then-verify loops [ALPHACODE-2022]; static analysis gates before merge simulation; smaller coding scopes per sub-call; few-shot examples aligned with fixture stack. |

### 5.4 Bad integration

| Aspect | Detail |
|--------|--------|
| **What it looks like** | Individual patches plausible locally but combined repo inconsistent—duplicate symbols, mismatched interfaces, parent merges summaries incorrectly, divergent naming conventions across modules. |
| **Automated detection** | Full-suite failures despite localized checks passing; import graph cycles introduced; API schema mismatch detected via contract tests; differential coverage collapses unexpectedly. |
| **System improvement** | Mandatory integration pass **owned by orchestrator** after merges; shared interface sketch (`protocol.ts`/OpenAPI) frozen before parallel edits; conflict-resolution prompts; single-writer rule per hot file where empirical evidence supports it. |

### 5.5 Context overflow

| Aspect | Detail |
|--------|--------|
| **What it looks like** | Truncated transcripts mid-task; model loses earlier constraints; tool outputs silently truncated causing inconsistent edits; explicit framework errors referencing token limits. |
| **Automated detection** | Runtime flags from harness marking truncation; sudden stylistic drift after large trace append; correlation with transcript token estimator crossing threshold. |
| **System improvement** | Aggressive summarization policies verified lossless for critical facts; smaller retrieval bundles; orchestrator delegation to offload bulky reads; raise context budget or adopt retrieval architecture changes. |

### 5.6 Model hallucination

| Aspect | Detail |
|--------|--------|
| **What it looks like** | Imports from non-existent modules; calls to imaginary helpers; references to files never present; API signatures invented. |
| **Automated detection** | Import resolver failures; path existence checks on cited files in traces optional tooling; static detection of undefined identifiers. |
| **System improvement** | Tool-grounded retrieval forcing `Read`/`Grep` before `Write`; citation-required editing; automatic hallucination lint comparing claimed symbols vs AST index. |

### 5.7 Wrong tool selection

| Aspect | Detail |
|--------|--------|
| **What it looks like** | Writes entire file when `StrReplace` safer; shells `rm -rf` vs intentional delete tool; uses web fetch where offline forbidden; spawns subprocess contrary to sandbox policy. |
| **Automated detection** | Harness telemetry tagging tool misuse patterns (oversized `Write` overlapping minimally changed file); policy violation trips circuit breaker logs. |
| **System improvement** | Restrict tool surface per phase (planning vs editing); train/refine prompts with negative examples; add tool-choice classifier fallback; tighten destructive-action confirmations. |

### 5.8 Timeout

| Aspect | Detail |
|--------|--------|
| **What it looks like** | Agent still iterating when wall-clock cap hits; infinite loops requesting redundant reads; orchestrator deadlock waiting on children. |
| **Automated detection** | Harness watchdog fires; partial diff persisted—labeled timeout **if** primary blocker was elapsed budget not merely slow CI. |
| **System improvement** | Depth limits; progress proofs required between expansions; faster cached retrieval; reduce speculative parallelism causing thrash; raise timeout **only** if justified by cost curves. |

---

## 6. The Scoreboard

### 6.1 Per-task results template

Record **one row per task per campaign** using **medians** across the three runs unless documenting a single representative replicate for debugging.

**Example filled-in row (illustrative numbers):**

| Task | Tier | Flat Pass | Orch Pass | Flat Calls | Orch Calls | Flat Time | Orch Time | Flat Failure Mode | Orch Failure Mode |
|------|------|-----------|-----------|------------|------------|-----------|-----------|-------------------|-------------------|
| 2.4 Add error handling | 2 | 1 | 1 | 14 | 31 | 48s | 112s | — | — |

Example failure row:

| Task | Tier | Flat Pass | Orch Pass | Flat Calls | Orch Calls | Flat Time | Orch Time | Flat Failure Mode | Orch Failure Mode |
|------|------|-----------|-----------|------------|------------|-----------|-----------|-------------------|-------------------|
| 3.3 Pagination | 3 | 0 | 1 | 56 | 48 | 600s (timeout) | 540s | Timeout | Bad integration |

### 6.2 Aggregate — pass rate by tier

| Tier | Description | Flat Pass Rate | Orch Pass Rate | Δ Pass | McNemar p-value |
|------|-------------|----------------|----------------|--------|----------------|
| 1 | Simple | **\_\_\_** % | **\_\_\_** % | **\_\_\_** | **\_\_\_** |
| 2 | Medium | **\_\_\_** % | **\_\_\_** % | **\_\_\_** | **\_\_\_** |
| 3 | Complex | **\_\_\_** % | **\_\_\_** % | **\_\_\_** | **\_\_\_** |
| 4 | Architecture | **\_\_\_** % | **\_\_\_** % | **\_\_\_** | **\_\_\_** / qualitative |

Tier 4 pass rates derive from rubric thresholds averaged across reviewers.

### 6.3 Aggregate — average model calls by tier

| Tier | Flat Avg Calls | Orch Avg Calls | Δ Calls | Δ Calls % |
|------|----------------|----------------|---------|-----------|
| 1 | **\_\_\_** | **\_\_\_** | **\_\_\_** | **\_\_\_** |
| 2 | **\_\_\_** | **\_\_\_** | **\_\_\_** | **\_\_\_** |
| 3 | **\_\_\_** | **\_\_\_** | **\_\_\_** | **\_\_\_** |
| 4 | **\_\_\_** | **\_\_\_** | **\_\_\_** | **\_\_\_** |

Use **median-of-medians** if outliers dominate.

### 6.4 Aggregate — average wall-clock time by tier

| Tier | Flat Avg Time (s) | Orch Avg Time (s) | Δ Time (s) | Δ Time % |
|------|-------------------|-------------------|------------|----------|
| 1 | **\_\_\_** | **\_\_\_** | **\_\_\_** | **\_\_\_** |
| 2 | **\_\_\_** | **\_\_\_** | **\_\_\_** | **\_\_\_** |
| 3 | **\_\_\_** | **\_\_\_** | **\_\_\_** | **\_\_\_** |
| 4 | **\_\_\_** | **\_\_\_** | **\_\_\_** | **\_\_\_** |

Always attach **hardware profile** footnotes.

---

## 7. When the Orchestrator Isn't Worth It

### 7.1 Equal pass rate ⇒ orchestration is pure latency tax

If flat and orchestrator achieve **indistinguishable** pass rates on a tier (within sampling noise) while orchestrator shows **higher** median calls and wall-clock, treat orchestration as **overhead** for that workload slice. Default routing should prefer **flat** unless non-pass metrics (developer preference not codified here) justify stickiness.

That overhead also shows up in **operability**: more moving parts mean more on-call surfaces (stuck children, retry storms, partial merges). When pass rates tie, simpler systems win on incident rate and training cost for human operators. Revisit the decision only after a **new** campaign shows a significant pass or tail-latency improvement; do not keep orchestration because of sunk engineering effort.

### 7.2 Concrete routing rule (tier-level)

**Deploy orchestrator for tier *T* only if:**

\[
\text{pass}_{\text{orch}}(T) \;\ge\; \text{pass}_{\text{flat}}(T) + 0.10
\]

Interpretation: demand at least **+10 percentage points** absolute pass-rate advantage on that tier before accepting orchestrator costs **by default**. The **10%** buffer absorbs sampling variance, flaky CI, and orchestration coordination overhead. Tune organizationally if your variance is lower/higher—**pre-register** the threshold.

If the inequality fails, **use flat** for tasks classified into tier *T* unless secondary constraints (compliance logging, mandatory human checkpoints) override.

### 7.3 "Always flat" expectation — Tier 1

Tier 1 rarely benefits from recursive decomposition; gains typically **do not** exceed the threshold. Expect orchestrator to match **or trail** flat on wall-clock with **no meaningful pass uplift**. Benchmark confirms whether your prompts accidentally hurt Tier 1—routing logic should **short-circuit** to flat here unless telemetry proves otherwise over multiple campaigns.

A **healthy** orchestrator may still match Tier 1 flat on passes while costing more; that is acceptable only if Tier 2–3 justify the complexity elsewhere. If Tier 1 **regresses** materially (more wrong edits, linter failures) while deeper tiers improve, consider a **tier-aware router** rather than a single global mode. Document any Tier 1-only fast path in the harness so evaluations continue to exercise both arms where scientific completeness matters.

### 7.4 "Likely orchestrate" hypothesis — Tier 3

Multi-file coherence tasks are where planning and isolation **should** shine. Still **verify**: naive orchestrators may regress via integration failures. Tier 3 is where **McNemar** [MCNEMAR-1947] and failure taxonomy repay effort—winning Tier 3 with acceptable token/time budgets justifies much of the system complexity.

Weight **integration-heavy** failures heavily in Tier 3 postmortems: they often indicate merge or summarization bugs fixable without model changes. A Tier 3 win driven only by **more** parallelism but worse p90 latency may still be a product loss if your SLA cares about tails. Pair headline pass lifts with **completeness** and artifact checklists so partial codegen wins do not masquerade as full task success.

### 7.5 Gray zone — Tier 2

Medium tasks split by **model capability** and **repository ergonomics**. Some models flat-complete reliably; others spike integration variance under orchestration. **Empirical routing only**: run this benchmark after each significant prompt/tool/model change; do not philosophize Tier 2.

Treat Tier 2 outcomes as **conditional** on fixture style: verbose frameworks and heavy DI can flatten differences, while greenfield-style tasks amplify decomposition value. When flat and orchestrator trade wins task-by-task without a clear tier-level delta, dig into **which** failure modes moved before tuning routing heuristics. A temporary **shadow mode** (run orchestrator off the critical path, compare logs) can de-risk experimentation without committing user latency.

---

## 8. Iterating on the System

### 8.1 Benchmark cadence tied to changes

The benchmark is a **regression gate**, not a one-off milestone. **Re-run** after **each** material change, including:

| Change trigger | Why |
|----------------|-----|
| **System prompt edits** (orchestrator or sub-agent) | Alters planning/delegation distributions immediately |
| **Committee / voting *N*** adjustments | Changes cost envelope and diversity |
| **Model swap or quantization change** | Moves entire frontier of reliability |
| **Tool additions/removals or policy tweaks** | Alters action grammar available to agents |
| **Context manager / summarization heuristics** | Directly shifts truncation failure modes |
| **Timeout / parallelism knobs** | Reclassifies timeouts ↔ successes |

### 8.2 Results changelog (mandatory fields)

Append-only log entries:

```
YYYY-MM-DD | author | change summary | Tier1 Δpass | Tier2 Δpass | Tier3 Δpass | Tier4 Δpass | notes / links to logs
```

Negative deltas trigger **investigation tickets** before merging sustained configuration drift.

Store changelog entries next to **raw scoreboard CSVs** or dashboard permalinks so auditors can diff campaigns without re-deriving numbers. When multiple authors land changes between runs, split entries by **logical config change** (model, prompt file hash, tool policy) even if they share a calendar date. Require explicit **NA** or **skipped tier** markers rather than blank cells so downstream scripts do not silently average missing data.

### 8.3 Regression detection policy

If **any tier's** orchestrator (or flat) pass rate **drops >5 absolute percentage points** versus trailing **k=3** campaign median:

1. **Bisect** configuration deltas since last green.
2. Inspect failure taxonomy shift (e.g., spike in **bad integration** implies merge-phase regressions).
3. Hold rollout until restored **or** threshold formally revised with documented rationale.

The **k=3** trailing window is a pragmatic default, not a statistical law: widen it when campaigns are noisy or shrink when you ship daily and need faster alarms—**document** the choice. Automated bisect across git is ideal when harness configs live in-repo; otherwise maintain a **change journal** mapping commit hashes to orchestrator settings. If a regression hits only one tier, roll back **tier-specific** toggles before mothballing the whole stack.

### 8.4 A/B testing discipline

When comparing **two** candidate approaches (e.g., planner schemas A vs B):

- Run **both** across **all 35 tasks** with identical seeds/hardware policy.
- Compare distributions—not cherry-picked "hero tasks."
- Pre-declare primary endpoint (typically Tier **3** pass median) and secondary endpoints (calls/time).

Cherry-picking invalidates the methodology's purpose.

Apply simple **multiplicity** caution when reading several tier-level tests: pre-register which tier is the **confirmatory** endpoint; treat other tiers as supportive evidence unless you adjust for multiple comparisons. For planner A/B tests, freeze **evaluation seeds** and **fixture versions** before running to avoid subtle peeks at favorable subsets. Power analysis is optional but helpful when declaring "no significant difference"—wide confidence intervals mean **flat may still be preferable** on cost grounds.

---

## Closing Reminder

Rigorous evaluation transforms orchestration from **storytelling** into **engineering**. Ship benchmarks with your harness code; treat failing Tier 3 integration spikes as first-class telemetry; let Tier 1 keep routing honest about overhead. **Everything else is guessing.**

## Sources

Inline tags used in this document: `[MCNEMAR-1947]`, `[ALPHACODE-2022]`, `[MISTRAL-2023]`, `[QWEN2-2024]`, `[INSTRUCTGPT-2022]`.

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
