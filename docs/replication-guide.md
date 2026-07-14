> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](ai-mechanics.md) | [Context Window](context-window.md) | [Weak Model Strategies](weak-model-strategies.md) | **Replication Guide**
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# Replication Guide — Build an AI Coding Assistant From Scratch

This document is **model-agnostic**: it treats the neural network as `generate(prompt_tokens) -> completion_tokens`, where “tokens” are the subword units produced by the model’s tokenizer [BPE-2016]. Everything else—tools, context assembly, feedback loops, orchestration—is **engineering** you can implement in any language. The goal is that an engineer with general backend and systems skills can ship a **working** assistant (CLI or IDE plugin) by following this guide, then iterate on prompts, models, and tools.

**Assumed stack (flexible):** a host process (Python, Go, Rust, TypeScript), an inference backend ([llama.cpp](https://github.com/ggerganov/llama.cpp) [LLAMA-CPP], [vLLM](https://github.com/vllm-project/vllm) [VLLM-2023], [Ollama](https://ollama.com/) [OLLAMA], cloud APIs), filesystem access to the workspace, and optionally LSP or linter CLIs for feedback loops.

---

## 1. Architecture Overview

### 1.1 Five components

An AI coding assistant is not “just chat.” At minimum it combines five subsystems:

| Component | Role |
|-----------|------|
| **Language Model** | Maps token history → next tokens [BPE-2016]; encodes world knowledge, coding patterns, and (when prompted or trained) tool-call syntax [INSTRUCTGPT-2022]. |
| **Tool Runtime** | Parses structured calls from model output, executes them safely, captures stdout/stderr/files, injects results back into the transcript. |
| **Tool Suite** | The concrete capabilities exposed to the model (read file, grep, shell, etc.), each with schema + implementation + policies (timeouts, cwd, allowlists). |
| **Context Manager** | Assembles system prompt, tool specs, workspace snapshot, conversation history, and trim/summarize policies so the model sees a coherent, bounded window. |
| **Feedback Loop** | Automated correction cycles (linter, tests) and human-in-the-loop conversation—rerun generation after new observations until quality gates pass or limits hit. |

### 1.2 ASCII diagram — components and relationships

```
                         ┌─────────────────────────────────────────┐
                         │           CONTEXT MANAGER               │
                         │  system + tools + workspace + history   │
                         │  trim / summarize / attach artifacts    │
                         └────────────────────┬────────────────────┘
                                              │ serialized tokens
                                              ▼
┌──────────────┐                    ┌─────────────────────┐
│    USER      │─── user message ──▶│   LANGUAGE MODEL     │
│  (IDE/CLI)   │                    │  P(next token | ctx) │
└──────────────┘                    └──────────┬──────────┘
       ▲                                       │ stream / sample
       │                                       ▼
       │                             ┌─────────────────────┐
       │                             │    TOOL RUNTIME      │
       │                             │  parse → dispatch    │
       │                             │  timeout / retry     │
       │                             │  parallel / bg jobs  │
       │                             └──────────┬──────────┘
       │                                        │
       │                             ┌──────────▼──────────┐
       │                             │     TOOL SUITE       │
       │                             │ Read Write Grep …    │
       │                             │ Shell Lints Search … │
       │                             └──────────┬──────────┘
       │                                        │
       │              tool results, lint/test   │
       │              outcomes as new tokens     │
       └────────────────────────────────────────┘
                         ┌─────────────────────┐
                         │   FEEDBACK LOOP      │
                         │ lint / test / user   │
                         │ (re-enter context)   │
                         └─────────────────────┘
```

### 1.3 Data flow (one turn)

End-to-end flow for a single user request:

1. **User message** arrives (natural language, optional attachments, cursor position, open files).
2. **Context assembly:** Context Manager merges fixed **system instructions**, **tool definitions** (names + JSON Schema–style parameters), **workspace metadata** (root path, OS, git branch if allowed), **IDE context** (open buffers, diagnostics summary), and **conversation history** (possibly trimmed). The **current user message** is appended last (or in the slot your template reserves for “latest user intent”).
3. **Model generation:** Language Model samples assistant tokens—plain text and/or a structured tool-call region depending on your protocol.
4. **Tool dispatch:** If the stream completes one or more valid tool calls, Tool Runtime validates arguments against schemas, enforces policies, runs tools (possibly in parallel), collects outputs.
5. **Result injection:** Each tool result is formatted (markdown, JSON, tagged blocks) and **appended** to the transcript as an **observation** message type (`tool`, `function`, `user`—pick one convention and stay consistent).
6. **Continuation:** The updated transcript is fed back to the model **without** a new user message; the model decides whether to call more tools, answer in natural language, or stop. Repeat until stop sequence, max steps, or user interrupt.

**Invariant:** From the model’s perspective, there is one linear sequence of roles/messages. Tool results are not magic hidden state—they are **visible tokens** on the next forward pass.

---

## 2. The Language Model

### 2.1 What you need from the model

For a coding assistant, the model must handle three overlapping demands:

1. **Natural language understanding** — parse ambiguous instructions, clarifications, and implicit goals (“make it faster” → profile? algorithmic change? caching?).
2. **Code generation** — emit syntactically valid code in the right language, matching project conventions when examples exist in context.
3. **Structured tool calls** — produce parseable invocations (JSON, XML, or custom DSL) that your Tool Runtime can validate and execute without guessing.

**What “tool calling” actually requires:** beyond emitting pretty JSON, the model must (a) **select** the right tool name when several overlap, (b) **ground** arguments in context (paths, line ranges, regexes) instead of inventing placeholders, (c) **respect** your grammar—one call per fence, no prose inside the structured region, valid types for each parameter, (d) **halt** generation cleanly so your parser sees complete payloads (stop sequences / chat templates matter), and (e) **consume** tool errors and retry with corrected arguments. Instruction-tuned behavior and tool traces in training data strongly predict reliability here [INSTRUCTGPT-2022]. Your runtime still owns validation: the model proposes; code decides.

You do **not** need a single model that “knows everything”; you need one that **plays well with your harness** (follows formatting rules, stops after a tool call when required, recovers from tool errors).

### 2.2 Size tradeoffs (rules of thumb)

These bands assume **general-purpose** instruction-tuned models circa 2024–2026 [INSTRUCTGPT-2022]; exact behavior shifts with architecture, training data, and quantization (post-training quant can alter JSON fidelity [GPTQ-2023]).

| Scale | Rough VRAM (FP16, indicative) | Strengths | Typical weaknesses |
|-------|-------------------------------|-----------|---------------------|
| **1–3B** | ~3–8 GB | Fast iteration, cheap hosting; OK for single-file edits, simple explanations, grep-driven reads | Weak multi-step planning; loses thread across long tasks; convention drift; brittle tool JSON |
| **7–13B** | ~14–28 GB | Respectable short plans (3–7 steps), common patterns (tests, CRUD, CLI parsing), usable with strong prompting | Inconsistent naming/layout vs repo style; may skip validation steps; hallucinates APIs without retrieval |
| **~34B** | ~68+ GB (or heavy quant on less) | Reliable multi-file workflows with guidance; better adherence to stated conventions; fewer catastrophic tool-args mistakes | Slower/costlier; still benefits from linter feedback |
| **70B+** | Multi-GPU or aggressive quant | Architecture-level refactors, nuanced explanations, long-horizon consistency | Infrastructure cost; diminishing returns if harness/tools are poor |

**Concrete examples:**

- **1–3B:** “Add a type hint to this function” with file already open — often succeeds. “Refactor auth across `handlers/`, `middleware/`, and tests” — frequently stalls or breaks imports.
- **7–13B:** Implements a REST handler + unit test from a spec; may forget to export the router or mis-order middleware unless reminded by lints/tests.
- **34B:** Handles “extract duplicated validation into `validators.py` and update callers” with coherent edits across several files if context includes those files or grep results.
- **70B+:** Produces migration plans with rollback notes, adjusts tone for senior vs junior audience, maintains naming symmetry across layers—but still needs tools for ground truth (file contents, compiler errors).

### 2.3 Open-weight families (strengths)

| Family | Strengths (typical) | Notes |
|--------|---------------------|--------|
| **Llama 3 / 3.x (Meta)** | Strong instruction following; good multilingual baseline; broad ecosystem (fine-tunes, quant formats) [LLAMA3-2024] | Popular for local assistants; tool formats vary by chat template |
| **Qwen 2.5 (Alibaba)** | Strong coding benchmarks on many leaderboards; good structured output discipline in several sizes [QWEN2-2024] | Watch chat template and stop tokens per deployment |
| **DeepSeek** | Competitive coding reasoning in larger variants; useful for math-heavy or algorithmic edits | License/terms vary by checkpoint—verify for your use case |
| **Mistral** | Efficient architectures (incl. MoE in larger variants); good latency/quality tradeoffs [MISTRAL-2023] | Mixtral-class MoE needs enough RAM/GPU for active experts |
| **CodeLlama** | Code-centric pretraining; strong completion bias [LLAMA2-2023] | Older line vs Llama 3+ for general chat; still viable as specialist |

**Practical selection:** pick the **best model you can host with acceptable latency**, then invest in **tooling + feedback loops** rather than chasing the last BLEU point.

### 2.4 Function calling: training vs prompting

**Native / fine-tuned tool use**

- Models trained with **assistant-style tool calls** (parallel traces of `tool_call → observation`) learn delimiters and JSON layouts reliably, in the same family of alignment techniques as RLHF-style instruction models [INSTRUCTGPT-2022].
- You can **SFT (supervised fine-tune)** on synthetic transcripts: user goal → tool sequence → final answer. Small LoRA adapters often suffice to stabilize JSON [LORA-2021].

**Few-shot prompting shortcut**

- Embedded in system prompt: 2–5 **canonical examples** of valid calls + observations.
- Explicit grammar: e.g. “When calling tools, emit a single fenced JSON block with keys `tool`, `arguments`. No prose inside the fence.”
- **JSON Schema** per tool in prompt or as a machine-readable attachment the model was trained to consume (OpenAI-style “functions”, Anthropic-style tools, etc.—mirror the pattern locally).

**Recommendation:** start with **strict schemas + validation + clear error messages** (see §3). Fine-tune only after you have logged failure modes.

### 2.5 Inference setup tradeoffs

| Backend | Pros | Cons |
|---------|------|------|
| **llama.cpp** [LLAMA-CPP] | Runs widely (CPU/GPU, Metal); GGUF quant ecosystem; great for laptops and edge | Batch throughput lower than datacenter servers; long-context perf varies by build |
| **vLLM** [VLLM-2023] | High throughput (PagedAttention); strong multi-user serving | GPU-focused setup; ops overhead |
| **Ollama** [OLLAMA] | Simple packaging for local dev; pulls models easily | Less control than raw llama.cpp/vLLM for custom scheduling |

**Latency vs quality:** smaller quantizations (Q4_K_M, etc.) speed up inference but increase malformed JSON and hallucination rates—compensate with smaller contexts, fewer parallel tools, and stronger validation. Quantized weights trade numerical fidelity for footprint [GPTQ-2023].

### 2.6 Tool reference (official docs and limitations)

#### Inference backends

| Tool | Official docs | Role in this system | Key limitations |
|------|--------------|---------------------|-----------------|
| **Ollama** | [ollama.com](https://ollama.com) | Local model serving — simplest "pull and run" path for dev/prototyping `[OLLAMA]` | CPU fallback is 10-50x slower than GPU. Limited concurrent request handling vs dedicated serving stacks. No native multi-GPU support. No streaming tool-call parsing built in — you must accumulate and parse JSON yourself. |
| **llama.cpp** | [github.com/ggerganov/llama.cpp](https://github.com/ggerganov/llama.cpp) | Low-level C/C++ inference engine — maximum control over quantization, batching, and memory layout `[LLAMA-CPP]` | Usually one model loaded per process. Quantization degrades JSON fidelity at Q4 and below (tool calls may produce malformed syntax). C++ build complexity — platform-specific GPU backends (CUDA, Metal, Vulkan) require separate compilation. Limited batched serving compared to vLLM. |
| **vLLM** | [github.com/vllm-project/vllm](https://github.com/vllm-project/vllm) | Production-grade serving with PagedAttention for high throughput `[VLLM-2023]` | GPU-focused (NVIDIA CUDA or AMD ROCm) — experimental CPU support exists but is not the primary use case. High baseline VRAM (model weights + KV-cache + PagedAttention overhead). More complex setup than Ollama (requires GPU runtime, Python env, model loading configuration). Optimized for throughput, not single-user latency — overkill for a single-agent dev loop. |

#### Code search and linting

| Tool | Official docs | Role in this system | Key limitations |
|------|--------------|---------------------|-----------------|
| **ripgrep** | [github.com/BurntSushi/ripgrep](https://github.com/BurntSushi/ripgrep) | Fast regex code search — powers the Grep tool `[RIPGREP]` | Regex-only — no semantic or fuzzy search. No AST awareness (treats code as flat text; cannot distinguish a function definition from a comment mentioning the same name). Skips binary files by default. No cross-file relationship understanding (cannot follow imports or call graphs). |
| **ruff** | [docs.astral.sh/ruff](https://docs.astral.sh/ruff/) | Python linter and formatter — powers the ReadLints tool `[RUFF]` | Python-only (and its ecosystem: pyproject.toml, setup.cfg). No type checking — not a replacement for mypy or pyright. Opinionated defaults may conflict with project conventions. Limited custom rule authoring compared to pylint plugins. |
| **pylint** | [pylint.readthedocs.io](https://pylint.readthedocs.io/) | Fallback Python linter when ruff is unavailable `[PYLINT]` | Significantly slower than ruff (10-100x on large codebases). Verbose output with many false positives on dynamic code (metaclasses, monkey-patching). Python-only. Complex configuration (.pylintrc or pyproject.toml sections). |

#### Testing

| Tool | Official docs | Role in this system | Key limitations |
|------|--------------|---------------------|-----------------|
| **pytest** | [docs.pytest.org](https://docs.pytest.org/) | Test runner for validating generated code — used by the feedback loop and benchmark harness `[PYTEST]` | Python-only (need language-specific runners for Go, JS, etc.). Fixture system has a learning curve — scope, autouse, and conftest.py interactions can be surprising. No built-in property-based testing (needs the `hypothesis` plugin). Test discovery conventions (`test_` prefix) may clash with some project layouts. |

#### Tokenization and embeddings

| Tool | Official docs | Role in this system | Key limitations |
|------|--------------|---------------------|-----------------|
| **SentencePiece** | [github.com/google/sentencepiece](https://github.com/google/sentencepiece) | Tokenizer training library — builds the vocabulary that the model uses to convert text to token IDs `[SENTENCEPIECE-2018]` | Training requires a representative corpus — if your domain (e.g., rare programming languages) is underrepresented, token splits will be suboptimal. Vocabulary size is fixed at training time (cannot add tokens later without retraining or adapter hacks). Byte-fallback produces unintuitive subword splits on rare scripts and emoji sequences. |
| **sentence-transformers** | [sbert.net](https://www.sbert.net/) | Embedding model library — powers SemanticSearch if you build one `[SBERT]` | Requires a separate embedding model (additional VRAM or CPU load on top of the chat model). Embedding quality depends heavily on model choice and domain match — a general-purpose model may miss domain-specific terminology. No built-in vector index — you need FAISS, ChromaDB, or similar for retrieval. Index must be rebuilt or incrementally updated when files change. |

---

## 3. The Tool Runtime

The Tool Runtime is the **deterministic brainstem** of your assistant: everything safety-critical and reproducible lives here.

### 3.1 Core loop (pseudocode)

```text
function run_turn(model, context_manager, tool_registry, policies):
    transcript = context_manager.build_initial_transcript(user_message)

    for step in range(1, policies.max_tool_steps + 1):
        completion = model.generate(
            transcript,
            stop_sequences=policies.stop_sequences,
            max_tokens=policies.max_completion_tokens,
        )
        transcript.append(role="assistant", content=completion.text)

        calls = parse_tool_calls(completion.text)

        if calls is empty:
            return transcript  # final natural-language answer

        batch = validate_and_schedule(calls, policies)

        results = execute_batch(batch, tool_registry, policies)

        for result in results:
            transcript.append(role="tool", name=result.tool, content=format_tool_result(result))

        if policies.should_checkpoint(step):
            context_manager.maybe_trim(transcript)

    raise ToolBudgetExceeded(policies.max_tool_steps)
```

### 3.2 Error handling

```text
function execute_single(call, registry, policies):
    tool = registry.get(call.name)
    if tool is None:
        return ToolError(call.id, "UNKNOWN_TOOL", f"No tool named {call.name}")

    schema_errors = tool.validate(call.arguments)
    if schema_errors:
        return ToolError(call.id, "INVALID_ARGUMENTS", schema_errors)

    if not policies.allow_path(tool, call.arguments.path):
        return ToolError(call.id, "POLICY_DENIED", "Path outside workspace root")

    try:
        with timeout(policies.timeout_seconds):
            stdout, stderr, artifacts = tool.run(call.arguments)
        return ToolOk(call.id, stdout, stderr, artifacts)
    except Timeout:
        return ToolError(call.id, "TIMEOUT", policies.timeout_seconds)
    except Exception as e:
        log.exception("tool_failure")
        return ToolError(call.id, "INTERNAL", str(e))
```

**Design rule:** never silently swallow errors—feed **`INTERNAL`, `TIMEOUT`, `INVALID_ARGUMENTS`** back to the model in the same structured channel as success so it can self-correct.

### 3.3 Parallel tool calls

When the model emits multiple independent calls (e.g., three `Read` paths):

```text
function execute_batch(batch, registry, policies):
    futures = []
    for call in batch:
        if call.blocks_on_prior_result:
            wait_all(futures)
            futures.clear()
        futures.append(spawn(execute_single, call, registry, policies))

    return collect_with_limits(
        futures,
        max_parallel=policies.max_parallel_tools,
        global_timeout=policies.batch_timeout_seconds,
    )
```

Use **`blocks_on_prior_result`** when parsing detects dependencies (e.g., second call uses output path from first)—many harnesses instead serialize everything for simplicity on weak models.

### 3.4 Backgrounding

Long jobs (builds, heavy tests, embedding index builds):

```text
if tool.requires_background(call.arguments):
    job_id = scheduler.start(call)
    return ToolOk(call.id, payload={"job_id": job_id, "poll_command": "job_status"})
```

The transcript records **pending** state; a later turn runs `job_status` or receives push notifications via IDE channel—in both cases the **observation** updates the same transcript.

### 3.5 Retry logic

```text
function run_with_retries(call, execute_fn, policies):
    delay = policies.retry_base_ms
    for attempt in range(policies.max_retries + 1):
        result = execute_fn(call)
        if isinstance(result, ToolOk):
            return result
        if result.code not in policies.retryable_errors:
            return result
        sleep_backoff(delay, attempt)
    return result
```

Retry transient **`TIMEOUT`** / **`RATE_LIMIT`** on network tools—not **`INVALID_ARGUMENTS`**.

### 3.6 Parsing tool calls

1. **Detect region:** tool calls may live in fenced JSON code blocks, `<tool_call>` tags, or proprietary XML. Prefer **one** primary format.
2. **Extract:** regex or incremental parser while streaming; buffer until brace balance closes for JSON.
3. **Validate:** `json.loads` then **JSON Schema** validate arguments (Python: `jsonschema`, Rust: `jsonschema` crate, etc.).
4. **Reject ambiguity:** if multiple JSON blobs appear, either take the **last** complete blob (document this) or reject with `AMBIGUOUS_TOOL_PARSE`.

**Common parsing strategies:** (a) **non-streaming:** accumulate the full assistant message, then run a single extract pass—simplest and robust for weak models that dribble tokens inconsistently; (b) **streaming with state machine:** transition on fence open/close or XML tags, append to a buffer, finalize when delimiter seen; (c) **provider-native:** some servers expose `/v1/chat/completions` with parallel `tool_calls` objects—parse those instead of free text; (d) **repair pass:** on `JSONDecodeError`, optionally retry with a tiny “fix this JSON” micro-prompt (costly—prefer strict schemas and examples first). Whichever you pick, log raw assistant text on failure so you can tune templates and stop tokens [BPE-2016].

### 3.7 Result injection

Standard pattern (illustrative):

```markdown
### Tool result: Read

**Call ID:** `call_20260502_001`

**Arguments:** `{ "path": "src/app.py", "offset": 1, "limit": 200 }`

**Outcome:** success

**Stdout / payload:**
```
1| import os
2| ...
```

**Metadata:** `bytes_read: 8421`, `truncated: false`, `duration_ms: 12`
```

Keep **call IDs** so parallel results cannot be mis-attributed.

### 3.8 Conversation management

Append messages atomically:

```text
transcript.messages.append(
    Message(role="user", content=user_text, timestamp=t0)
)
# ... assistant + tools ...
persist(transcript)  # sqlite, jsonl, or IDE session store
```

**Idempotency:** if the user retries a failed HTTP request to your server, dedupe by `client_message_id`.

---

## 4. The Tool Suite

### 4.1 Minimum viable set (5 tools)

These five cover “see repo, edit repo, search repo, run commands”—enough for many real tasks.

#### Read

**Purpose:** Ground truth file contents with optional line ranges.

**Implementation sketch (Python):**

```python
def tool_read(path: str, offset: int = 1, limit: int | None = None) -> str:
    lines = open(path, "r", encoding="utf-8", errors="replace").read().splitlines(True)
    start = max(offset - 1, 0)
    end = len(lines) if limit is None else start + limit
    chunk = lines[start:end]
    numbered = "".join(f"{i+start+1}| {line}" for i, line in enumerate(chunk))
    return numbered
```

**Policies:** resolve paths under workspace root; cap `limit` (e.g., 500 lines) and total bytes; return `truncated: true` when cutting.

#### Write

**Purpose:** Create or overwrite files.

```python
def tool_write(path: str, contents: str) -> dict:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(contents)
    return {"bytes_written": len(contents.encode("utf-8"))}
```

**Policies:** optional backup/shadow copy for undo; block writes to `.git/` or giant binaries via allowlist.

#### StrReplace

**Purpose:** Surgical edits without rewriting whole files.

```python
def tool_str_replace(path: str, old_string: str, new_string: str) -> dict:
    text = open(path, "r", encoding="utf-8").read()
    count = text.count(old_string)
    if count == 0:
        raise ValueError("old_string not found")
    if count > 1:
        raise ValueError("old_string not unique; include more context lines")
    new_text = text.replace(old_string, new_string, 1)
    open(path, "w", encoding="utf-8").write(new_text)
    return {"replacements": 1}
```

**Uniqueness constraint** prevents silent multi-site corruption—forces the model to widen context until the match is singular.

#### Grep

**Purpose:** Fast content search.

```python
def tool_grep(pattern: str, path: str = ".", glob: str | None = None) -> str:
    cmd = ["rg", "--line-number", "--color", "never", pattern, path]
    if glob:
        cmd = ["rg", "--glob", glob] + cmd[1:]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return proc.stdout + proc.stderr
```

**Policies:** prefer `rg`; fallback to Python `re` scan if `rg` missing.

#### Shell

**Purpose:** Run build/test/CLI tools.

```python
def tool_shell(command: str, cwd: str | None = None, timeout: int = 120) -> dict:
    proc = subprocess.run(
        command,
        shell=True,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {"exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
```

**Policies:** never run raw model-provided shell unsandboxed in multi-tenant setups—use **command allowlists**, **containers**, or **no-shell** mode for untrusted models.

### 4.2 Enhanced set (+8 tools)

#### Glob

```python
def tool_glob(pattern: str, root: str = ".") -> list[str]:
    return [str(p) for p in Path(root).glob(pattern)][:500]
```

Cap matches; return `truncated` flag.

#### SemanticSearch

**Implementation outline:**

1. Chunk workspace files (512–1024 tokens with overlap).
2. Embed chunks with a **small embedding model** (`sentence-transformers`, `text-embedding-3-small`-class API, etc.).
3. Store in **vector store** (LanceDB, Chroma, sqlite-vss, pgvector).
4. Query: embed user string → top-k chunks → return paths + snippets + scores.

Refresh index on file watcher events or periodic cron.

#### Task / Subagent

Run an **isolated sub-session**: fresh transcript prefix (goal + constraints), smaller max steps, cheaper model optional. Return only **summary + artifact paths** to parent to save parent context—mirrors delegation patterns in production assistants.

#### WebSearch

Thin wrapper around Brave / SerpAPI / etc.; return ranked snippets with citations.

#### WebFetch

HTTP GET with **HTML→markdown** cleanup (readability); enforce robots, rate limits, and SSRF blocks (`127.0.0.1`, metadata IPs).

#### ReadLints

Parse `read_lints(paths=[...])` by calling **LSP** `textDocument/diagnostic` or running `ruff check`, `eslint`, etc.; normalize to `{file, line, col, message, code}`.

#### TodoWrite

Structured checklist stored server-side; injected back into context each turn—helps weak models track multi-step plans without drifting.

#### AskQuestion

Blocking UI prompt in IDE: presents choices to user; resumes transcript when answered—bridges ambiguity without hallucinating requirements.

### 4.3 Tool schema design

Models read **tool descriptions** like APIs read docstrings—optimize for **when to use**, **inputs**, and **failure modes**.

**Template:**

```json
{
  "name": "str_replace",
  "description": "Replace exactly one occurrence of old_string with new_string in path. old_string must match uniquely; include 3-5 lines of surrounding context if needed. Prefer this over Write for small edits.",
  "parameters": {
    "type": "object",
    "properties": {
      "path": { "type": "string", "description": "Workspace-relative file path." },
      "old_string": { "type": "string", "description": "Exact literal substring to replace once." },
      "new_string": { "type": "string", "description": "Replacement literal." }
    },
    "required": ["path", "old_string", "new_string"]
  }
}
```

**Principles:**

- **Positive routing:** “Use Read before editing unknown files.”
- **Disambiguation:** StrReplace uniqueness rule spelled out explicitly.
- **Boundaries:** Shell—allowed commands or forbidden prefixes.
- **Output hints:** “Returns numbered source lines like `12|` prefix.”

---

## 5. Context Management

### 5.1 Prompt structure

Treat context as **layers** concatenated in a fixed template:

```
┌────────────────────────────────────────────────────────────────┐
│ SYSTEM INSTRUCTIONS (~5k tokens target, configurable)          │
│  identity, safety, tool grammar, coding standards, examples    │
└────────────────────────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────────────┐
│ TOOL DEFINITIONS (~1-3k tokens depending on tool count/detail) │
└────────────────────────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────────────┐
│ WORKSPACE / IDE SNAPSHOT (~1-3k tokens, refreshed frequently)  │
│  root path, open files, diagnostics digest, git branch           │
└────────────────────────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────────────┐
│ LONG-RANGE MEMORY / SUMMARY (optional, bounded)                │
└────────────────────────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────────────┐
│ CONVERSATION HISTORY (grows unbounded without trimming)        │
│  prior user + assistant + tool blocks                           │
└────────────────────────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────────────┐
│ CURRENT USER MESSAGE (variable)                                │
└────────────────────────────────────────────────────────────────┘
```

**Always present:** system block + tool defs + latest user message (subject to token budget). **Refreshed often:** IDE snapshot (cursor moves, errors update). **Risk:** history consumes everything.

### 5.2 Context window math

Example **128k-token** window:

| Slice | Tokens | Notes |
|-------|--------|------|
| System + tools | ~6–8k | Mostly fixed per deployment |
| Workspace snapshot | ~1–3k | Expand cautiously |
| Reserved for completion | ~8–16k | Model needs output space |
| **Remaining for history** | ~100–110k | Seems huge until you paste logs |

**Burn rate:** a single large `Read` of a generated log may inject **10–50k tokens** in one tool result. Three verbose iterations → context crisis.

**Fast exhaustion symptoms:** model forgets earlier constraints, repeats completed steps, omits imports—often fixed by **trimming**, not by “buying a bigger model.”

### 5.3 Trimming strategies

| Strategy | Behavior | Risk |
|----------|----------|------|
| **FIFO drop** | Drop oldest conversation turns until under budget | Loses original user requirements |
| **Summarize middle** | Compress turns 1…k into bullet summary | Summary errors compound |
| **Keep anchors** | Always retain first user message + latest N turns | Good default |
| **Pin task artifacts** | Keep latest successful test/lint output | Surprisingly effective |
| **Never trim system** | Hard rule | Stability across turns |

**Recommended hybrid:**

```text
budget = context_limit - completion_reserve - safety_margin
keep_fixed_blocks(system, tools, snapshot)
trim_history_fifo_except(
    pinned=[first_user_message, last_k_turns],
    summarizer=optional_llm_or_heuristic,
)
```

### 5.4 Subagent delegation as context management

Parent transcript stores **only**:

- delegation instruction  
- subagent **final summary**  
- paths to artifacts  

All intermediate reads/greps stay in the child session—this is the primary way production systems simulate “unlimited attention” without exceeding windows.

**How delegation works in practice:** the parent model (or harness) emits a **Task**-style tool call with a goal, file allowlist, and budgets (`max_steps`, `max_tokens`, optional model override). The host spawns a **child** session with a fresh system prompt and a truncated prefix: the task text plus any pins the parent chose (e.g. error snippets). The child runs the same Tool Runtime loop until it finishes, hits budget, or escalates. Only the child’s **final message** and **artifact paths** (plus structured metadata: duration, exit reason) are appended to the parent transcript as a tool result. Parent never sees intermediate token noise—so the parent’s window stays small while the child may burn tens of thousands of tokens on exploration. Guardrails: pass **policies** down (same workspace root, stricter shell on cheap models), and require the child to return **verifiable** outputs (diff summary, test command run) so the parent can sanity-check before merging.

---

## 6. The Feedback Loop

Feedback loops convert **one-shot generation** into **convergent refinement**.

### 6.1 Linter loop

**Flow:** edit → `ReadLints` (or LSP pull) → if issues, model proposes patch → repeat.

**Implementation:**

```text
for i in range(3):
    lint_messages = read_lints.changed_files()
    if not lint_messages:
        break
    inject_observation(format_lints(lint_messages))
    continue_generation()
else:
    mark_partial_success()
```

**Tips:** cap diagnostics per file; dedupe identical messages; sort by severity.

### 6.2 Test loop

```text
for i in range(3):
    test_output = shell("pytest -q")  # or project-specific
    inject_observation(test_output)
    if exit_code == 0:
        break
    continue_generation()
```

Provide **structured excerpt** (last N lines + failing test names), not necessarily full 50k log unless needed.

### 6.3 User feedback loop

Implicitly active whenever the user replies—“that broke prod”, “use pathlib”—no extra machinery besides conversation append.

Treat user messages as **first-class observations**: they override stale assumptions in the transcript, steer tool choice (“don’t use shell, use the patch tool”), and provide **acceptance criteria** that no linter encodes. Product-wise, wire **lightweight affordances**—inline comments on a diff, thumbs up/down on a rollout, or structured “what went wrong?” prompts—so feedback is easy to give; feed that text back on the next turn as a normal user role. For reliability, **explicitly pin** user corrections in the context template (“User constraint: …”) so trimming does not drop them. In multi-step threads, periodically **mirror** the agreed goal in the assistant summary so drift is visible to both human and model [INSTRUCTGPT-2022].

### 6.4 Accuracy impact (illustrative)

Rough **engineering-order** jumps when loops are wired correctly—your mileage varies by task and base model:

| Setup | Effective reliability (informal) |
|-------|-----------------------------------|
| Single-shot generation | ~80% task completion |
| + linter loop | ~90% |
| + targeted tests | ~95% |
| + both + conversational clarification | ~98% |

These numbers represent **product-feel**, not formal benchmarks: they encode reduced catastrophic merges and fewer broken imports.

---

## 7. What Requires a Model vs What's Engineering

### 7.1 Pure engineering (no neural net required)

- Tool Runtime (parse, validate, dispatch, timeouts, retries, parallelism)  
- Filesystem operations, sandboxing, process isolation  
- Shell execution policies (allowlists, cgroup limits)  
- Semantic index pipelines (embedding + vector DB refresh jobs)  
- Context assembly, trimming, summarization schedulers  
- IDE/UI glue (diff previews, apply-patch UX, auth)  
- Logging, tracing, cost accounting  
- Subagent process orchestration (spawn worker sessions)

These pieces must be **correct**; bugs here destroy trust regardless of model quality.

### 7.2 Requires a model

- Intent recognition under ambiguity  
- Tool selection among overlapping options  
- Code synthesis conforming to unstated conventions **when examples are sparse**  
- Planning decomposition (“what order should edits happen?”)  
- Tone, audience adaptation, knowing **when to stop**  
- Self-correction **given error text** (mapping compiler traceback → plausible fix)

### 7.3 Key insight — PROCESS.md is not code

Behavioral specs and decision trees (like those in `PROCESS.md`) **look** executable—they resemble nested `if` statements. In practice, predicates such as “user tone is casual” or “this change is risky” require **semantic judgments** over noisy natural language and tacit cultural context.

So:

- You **can** implement guardrails in engineering (**regex**, **static analysis**, **blocked paths**).  
- You **cannot** cheaply replace **open-ended classification** with rules without regressions.

**It’s turtles all the way down:** until each leaf predicate is purely mechanical, another model—or human—does judgment calls.

---

## 8. Working With Weak Models

Weak models fail in predictable ways: malformed JSON, wrong tool choice, skipping verification, drifting task focus—often worsened by aggressive quantization on edge devices [GPTQ-2023].

**Core mitigation:** **trade compute for quality**—more turns, smaller tasks, stronger validation, mandatory checks (grep-before-edit), summarizing parent contexts, and delegation (`Task`) so each invocation stays narrow. Shrink the **action space** (fewer tools exposed per step), require **citations** in assistant text that point to tool results, and lower **parallelism** so ordering mistakes are easier to catch.

For patterns (speculative decoding isn’t enough—system design matters), worked algorithms, and checklists, read **[Weak Model Strategies](weak-model-strategies.md)** in full; that companion doc cross-references concrete prompt patterns, harness tweaks, and when to escalate model size vs fix the loop.

---

## Closing checklist — minimal viable product

1. Pick inference backend + model size you can sustain.  
2. Implement Tool Runtime loop with schemas + error propagation.  
3. Ship **Read / Write / StrReplace / Grep / Shell** with conservative policies.  
4. Add context template + trimming + IDE snapshot.  
5. Wire **ReadLints + one test command** into bounded loops.  
6. Log transcripts; iterate prompts from real failures.

Once stable, expand tools (SemanticSearch, WebFetch, subagents) based on measured bottlenecks—not hypothetical completeness.

---

## Next Step: The Recursive Orchestrator

This guide builds a flat single-agent system. For complex tasks that exceed what a single agent loop can handle, the next step is a **recursive orchestrator** — an agent that decomposes tasks and spawns sub-agents, each with their own context window and specialized role.

- **[Orchestrator Architecture](../orchestrator/architecture.md)** — how the orchestrator delegates, role prompts, depth limits
- **[Orchestrator Evaluation](../orchestrator/evaluation.md)** — how to measure whether orchestration improves over the flat system
- **[Orchestrator Implementation](../orchestrator/implementation.md)** — extends this guide with the orchestrator layer in ~680 lines of Python

---

## Sources

| Source ID | Short title |
|-----------|-------------|
| `[BPE-2016]` | Neural machine translation with subword units (BPE tokenizer) |
| `[INSTRUCTGPT-2022]` | Training language models to follow instructions with human feedback |
| `[LORA-2021]` | LoRA: low-rank adaptation of large language models |
| `[LLAMA2-2023]` | Llama 2: open foundation and fine-tuned chat models |
| `[LLAMA3-2024]` | The Llama 3 herd of models |
| `[QWEN2-2024]` | Qwen2 technical report |
| `[MISTRAL-2023]` | Mistral 7B |
| `[GPTQ-2023]` | GPTQ: accurate post-training quantization for generative pretrained transformers |
| `[LLAMA-CPP]` | llama.cpp (GGUF inference stack) |
| `[VLLM-2023]` | PagedAttention / vLLM serving |
| `[OLLAMA]` | Ollama (local LLM runtime) |

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
