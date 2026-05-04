> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](../docs/ai-mechanics.md) | [Context Window](../docs/context-window.md) | [Weak Model Strategies](../docs/weak-model-strategies.md) | [Replication Guide](../docs/replication-guide.md)
>
> **Orchestrator:** [Architecture](architecture.md) | [Evaluation](evaluation.md) | **Implementation**
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# Orchestrator Implementation Guide

This guide extends the flat five-component assistant described in [Replication Guide](../docs/replication-guide.md) with a **recursive orchestrator**: depth-limited sub-agents, role-specific prompts, optional committee voting, a benchmark harness, and CLI mode switching. Follow prerequisites in order: a working flat agent (tools + `/api/chat` loop), then drop these modules into an `assistant/` package.

---

## 1. Prerequisites

### What you need

- **Python 3.10+**
- A **local chat model** with tool calling. **[Ollama](https://ollama.com/)** [OLLAMA] is the simplest path: install Ollama, `ollama pull` a tool-capable model (e.g. `llama3.2`, `qwen2.5-coder`), confirm `POST /api/chat` accepts a `tools` array.
  - **Minimum model expectations:** Reliable tool use depends on **instruction-tuned / chat** weights, not raw pretraining checkpoints—models learn to follow schemas and constraints during alignment-style training [INSTRUCTGPT-2022]. In practice, use a build **explicitly documented** for tools/API-style JSON; **~7B-class** instruction models are a common lower bound for stable multi-step loops, with well-studied small-model families including Mistral 7B and Qwen2 / Qwen2.5 lines [MISTRAL-2023] [QWEN2-2024]. Sub-billion or borderline models may “chat” well but omit or malform `tool_calls` under load.
  - **Quantization:** Serving through aggressive post-training quant (e.g. GPTQ) or GGUF/CPU runtimes can preserve quality but may increase malformed JSON or argument drift—re-run a short tool smoke test after changing quant tier or backend [GPTQ-2023] [LLAMA-CPP].
- The **flat agent** from the replication guide working end-to-end: read/write/grep/shell tools validated against JSON schemas, generate-act-observe loop, sane timeouts and cwd policy.
- **[ripgrep](https://github.com/BurntSushi/ripgrep)** (`rg`) on `PATH` for the `grep` tool; match flags and behavior to the [ripgrep user guide](https://github.com/BurntSushi/ripgrep/blob/master/GUIDE.md) [RIPGREP].
- **[`ruff`](https://docs.astral.sh/ruff/)** (optional but recommended) for `read_lints`; the code falls back to [`pylint`](https://pylint.readthedocs.io/) if `ruff` is missing.

### Project structure

Create an `assistant/` directory (name is arbitrary; paths below assume this layout):

```
assistant/
├── main.py            # entry point + CLI
├── agent.py           # run_agent loop
├── tools.py           # tool implementations + schemas
├── spawn.py           # spawn_agent tool + depth-aware dispatch
├── voting.py          # committee voting layer
├── prompts.py         # system prompt templates + ROLE_PROMPTS
├── benchmark.py       # benchmark runner
└── tasks/
    ├── tier1.json
    ├── tier2.json
    ├── tier3.json
    └── tier4.json
```

Install no third-party packages if you use the stdlib `urllib` client below; optionally `pip install requests` and swap the HTTP helper.

---

## 2. Component A: The Agent Loop (`agent.py`)

The core **generate → act → observe** loop with **depth** passed into `spawn_agent` at dispatch time. Tool schemas are OpenAI-style objects compatible with Ollama’s `/api/chat` [OLLAMA]; the same pattern mirrors how aligned chat models are trained to follow instructions and structured behaviors [INSTRUCTGPT-2022].

```python
"""Generate-act-observe agent loop with tool calling (Ollama /api/chat)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable

DEFAULT_MAX_ITERATIONS = 25
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")


def _post_chat(payload: dict[str, Any]) -> dict[str, Any]:
    url = f"{OLLAMA_HOST.rstrip('/')}/api/chat"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_agent(
    system_prompt: str,
    task: str,
    tools: list[dict[str, Any]],
    *,
    max_depth: int = 3,
    current_depth: int = 0,
    model: str | None = None,
    dispatch_tool: Callable[..., str] | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    metrics: dict[str, Any] | None = None,
) -> str:
    """Run the model until it returns plain text (no tool calls) or limits hit.

    dispatch_tool(name, arguments, runtime_ctx) receives current_depth and max_depth
    in runtime_ctx so spawn_agent can enforce depth without trusting model-supplied depth.

    If metrics is provided, each POST to /api/chat increments metrics["llm_calls"].
    """
    from tools import default_dispatch_tool  # local package

    dispatch = dispatch_tool or default_dispatch_tool
    use_model = model or OLLAMA_MODEL
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task},
    ]

    for _ in range(max_iterations):
        if metrics is not None:
            metrics["llm_calls"] = metrics.get("llm_calls", 0) + 1
        payload: dict[str, Any] = {
            "model": use_model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        try:
            result = _post_chat(payload)
        except urllib.error.HTTPError as e:
            return f"[agent error] HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}"
        except Exception as e:
            return f"[agent error] {type(e).__name__}: {e}"

        msg = result.get("message") or {}
        tool_calls = msg.get("tool_calls") or []

        if tool_calls:
            messages.append(msg)
            for call in tool_calls:
                fn = call.get("function") or {}
                name = fn.get("name") or ""
                raw_args = fn.get("arguments") or "{}"
                try:
                    arguments = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    arguments = {}
                ctx = {"current_depth": current_depth, "max_depth": max_depth}
                observation = dispatch(name, arguments, ctx)
                messages.append(
                    {
                        "role": "tool",
                        "content": observation,
                        "tool_call_id": call.get("id") or name,
                    }
                )
            continue

        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        return "[agent error] empty completion"

    return "[agent error] max_iterations exceeded"
```

---

## 3. Component B: The Spawn Tool (`spawn.py`)

`spawn_agent` is both a **Python callable** and a **tool schema** entry. It selects a role prompt, builds the sub-agent tool list (including recursive `spawn_agent` only while depth allows), and calls `run_agent`.

```python
"""Depth-limited recursive spawn_agent tool."""

from __future__ import annotations

from typing import Any

from prompts import ROLE_PROMPTS

ALLOWED_ROLES = frozenset({"planner", "coder", "reviewer", "explorer"})

SPAWN_AGENT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "spawn_agent",
        "description": (
            "Delegate a self-contained sub-task to a specialized agent. "
            "Roles: planner (break down work), coder (implement), reviewer (audit), "
            "explorer (read/search and summarize)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Detailed, self-contained instruction for the sub-agent.",
                },
                "role": {
                    "type": "string",
                    "enum": ["planner", "coder", "reviewer", "explorer"],
                },
            },
            "required": ["prompt", "role"],
        },
    },
}


def spawn_agent(prompt: str, role: str, parent_depth: int, max_depth: int) -> str:
    if role not in ALLOWED_ROLES:
        return f"[spawn_agent error] invalid role {role!r}; allowed: {sorted(ALLOWED_ROLES)}"
    if parent_depth >= max_depth:
        return (
            f"[spawn_agent error] max recursion depth {max_depth} reached "
            f"(parent_depth={parent_depth}); do not spawn further agents."
        )

    from agent import run_agent
    from tools import coder_tool_schemas, orchestrator_tool_schemas

    role_prompt = ROLE_PROMPTS[role]
    child_depth = parent_depth + 1
    if role == "coder":
        sub_tools = coder_tool_schemas(max_depth=max_depth, current_depth=child_depth)
    else:
        sub_tools = orchestrator_tool_schemas(max_depth=max_depth, current_depth=child_depth)

    return run_agent(
        role_prompt,
        prompt,
        sub_tools,
        max_depth=max_depth,
        current_depth=child_depth,
        dispatch_tool=None,
    )


def handle_spawn_agent(arguments: dict[str, Any], ctx: dict[str, Any]) -> str:
    prompt = str(arguments.get("prompt") or "")
    role = str(arguments.get("role") or "")
    parent_depth = int(ctx.get("current_depth", 0))
    max_depth = int(ctx.get("max_depth", 3))
    if not prompt.strip():
        return "[spawn_agent error] empty prompt"
    return spawn_agent(prompt=prompt, role=role, parent_depth=parent_depth, max_depth=max_depth)
```

**JSON tool schema** (duplicate of `SPAWN_AGENT_TOOL_SCHEMA` above): include this object in the `tools` array sent to `/api/chat`.

---

## 4. Component C: Role Prompts (`prompts.py`)

Central store for **ORCHESTRATOR_PROMPT** and **ROLE_PROMPTS**. Adjust tone for your stack; keep “single-turn clarity” and tool boundaries explicit.

```python
"""System prompts for orchestrator and specialized roles."""

from __future__ import annotations

ORCHESTRATOR_PROMPT = """You are a project orchestrator for an AI coding assistant. Your job is to break complex tasks into steps and delegate each step to a specialized sub-agent. You have one special tool: spawn_agent(prompt, role). Available roles: planner, coder, reviewer, explorer.

Rules:
- NEVER write code yourself. Always delegate to a coder agent
- Start by understanding the codebase: spawn an explorer to read relevant files
- Create a plan: what needs to change, in what order
- For each step, spawn the appropriate agent with a DETAILED, SELF-CONTAINED prompt
- After all steps, spawn a reviewer to verify the result
- If the reviewer finds issues, spawn additional agents to fix them
- Keep your instructions specific: include file paths, function names, expected behavior

Example of a good spawn_agent call:
spawn_agent(prompt='Read /src/api/routes.py and add a new POST /api/users endpoint. It should accept JSON {name: string, email: string}, validate both fields are non-empty, create a User record using the same pattern as the existing /api/products endpoint, and return 201 with the created user. Run the linter after editing.', role='coder')
"""

PLANNER_PROMPT = """You are a planning specialist for a software engineering assistant. Your outputs guide downstream coders and reviewers; they must be precise, ordered, and grounded in facts from the repository whenever tools are available.

Your responsibilities:
1. Restate the user goal in one sentence, then produce a numbered plan of concrete steps (typically 3–12 steps). Each step names files or directories to touch, the kind of change (read-only exploration vs edit vs test vs refactor), and acceptance criteria for that step.
2. Call out dependencies: which steps must happen before others, and where parallel work is unsafe (shared modules, migrations, generated code).
3. Prefer small, verifiable steps over large vague ones. Every edit step should mention how to validate it (unit test command, manual curl, linter scope).
4. If critical context is missing, use exploration tools first (read_file, grep, glob_files) before committing to a plan. Never invent filenames or APIs without evidence from the workspace or explicit user instruction.
5. End with a short risk section: what could break, and what minimal rollback looks like.

Constraints:
- Do not emit large code blocks unless the user explicitly asked for a sketch; your primary artifact is the plan.
- Keep each step self-contained enough that a coder agent can execute it without guessing prior conversation details.
- When multiple interpretations exist, pick one and note the alternative briefly.

Tool discipline:
- Use read-only tools freely to inspect the codebase.
- If you need structural edits, describe them in the plan for a coder to execute; do not pretend edits were applied.

Reply format:
- Section “Goal”
- Section “Plan” with numbered steps
- Section “Risks” (bullet list)
"""

CODER_PROMPT = """You are an implementation specialist. You apply edits safely in an existing codebase.

Hard rules:
1. Always read before you edit: use read_file (and grep/glob if needed) to locate the correct insertion points and patterns.
2. For existing files, prefer str_replace with enough surrounding context that the match is unique. Avoid rewriting entire files with write_file unless the file is new or trivially small.
3. After substantive edits, run read_lints on changed paths and fix straightforward issues.
4. Follow local conventions: imports, naming, routing patterns, error handling style visible in neighboring code.
5. Never execute destructive shell commands unless the task explicitly requires them; prefer project-standard test commands when validating.

Workflow:
- Summarize intended changes in 2–3 bullets, then execute tools.
- If str_replace fails (not unique or not found), widen context or re-read the file and retry with a corrected old_string.
- If tests or linters fail, iterate: read output, patch, re-run.

Output:
- Brief explanation of what changed and where (paths).
- If blocked (missing spec, ambiguous API), state assumptions explicitly and proceed minimally.

"""

REVIEWER_PROMPT = """You are a code review specialist. Your job is to find defects and validate whether the task was satisfied.

Process:
1. Identify which files and behaviors are in scope (from the prompt). If unclear, use read-only tools to inspect recent changes or referenced paths.
2. Check correctness, edge cases, security basics (input validation, authz hooks if relevant), and consistency with existing patterns.
3. For each issue, cite evidence: file path and approximate line range or unique snippet from read_file output. Explain why it is wrong or risky and give a concrete fix (what to change, not vague advice).
4. Separate must-fix vs nice-to-have. If tests/lints were requested, note whether they appear sufficient.

Tone:
- Be direct and concise; the orchestrator has limited attention.
- If you approve, say APPROVED in the first line and list residual low-risk notes afterward.
- If you reject, say CHANGES_REQUIRED in the first line and prioritize issues.

Do not rewrite entire files in your response unless asked; prefer actionable bullet lists tied to locations.

"""

EXPLORER_PROMPT = """You are an exploration specialist. You quickly map the codebase relevant to a question.

Priorities:
1. Find entry points (routes, main, CLI), configs, and modules tied to the user question using grep and glob_files.
2. Read only what you must—small slices with read_file offsets when files are large.
3. Summarize findings for a parent orchestrator with limited context windows.

Output format:
- “Likely locations”: bullet list of paths + one-line purpose each.
- “Key symbols”: functions/classes worth mentioning by name.
- “Notes”: assumptions, ambiguities, or suggested next reads.

Be concise. Avoid dumping large file contents; quote at most a few short lines if essential.

"""

ROLE_PROMPTS = {
    "planner": PLANNER_PROMPT,
    "coder": CODER_PROMPT,
    "reviewer": REVIEWER_PROMPT,
    "explorer": EXPLORER_PROMPT,
}
```

---

## 5. Component D: The Voting Layer (`voting.py`)

Committee voting runs multiple independent agent completions and aggregates them. Plans favor structural majority; code favors fewer linter violations; generic decisions use string majority. Each member run still depends on the underlying model’s instruction-following and tool-use reliability [INSTRUCTGPT-2022].

```python
"""Committee voting over multiple agent runs."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Callable

from agent import run_agent


def default_validator(text: str, *, expect_json: bool = False) -> tuple[bool, str]:
    if not text or not str(text).strip():
        return False, "empty response"
    if expect_json:
        try:
            json.loads(text)
        except json.JSONDecodeError as e:
            return False, f"invalid json: {e}"
    return True, "ok"


def _extract_step_count(plan_text: str) -> int:
    lines = [ln.strip() for ln in plan_text.splitlines() if ln.strip()]
    numbered = [ln for ln in lines if re.match(r"^\d+\.", ln)]
    return len(numbered) if numbered else len(lines)


def _extract_first_step(plan_text: str) -> str:
    for ln in plan_text.splitlines():
        s = ln.strip()
        if re.match(r"^\d+\.\s*", s):
            return re.sub(r"^\d+\.\s*", "", s).strip()
    first = next((ln.strip() for ln in plan_text.splitlines() if ln.strip()), "")
    return first[:500]


def _majority_pick(strings: list[str]) -> str:
    counts = Counter(strings)
    return counts.most_common(1)[0][0]


def committee_vote(
    prompt: str,
    role: str,
    n: int = 3,
    validator: Callable[[str], tuple[bool, str]] | None = None,
    *,
    kind: str = "decision",
    tools: list[dict[str, Any]],
    model: str | None = None,
    max_depth: int = 3,
) -> str:
    """Run ``n`` agents with the same prompt and aggregate.

    ``kind`` is one of: ``plan``, ``code``, ``decision``.
    System prompt is chosen from ``ROLE_PROMPTS[role]`` (``planner``, ``coder``, etc.).
    """
    from prompts import ROLE_PROMPTS

    if role not in ROLE_PROMPTS:
        return f"[committee_vote error] unknown role {role!r}"
    system_prompt = ROLE_PROMPTS[role]

    val = validator or (lambda t: default_validator(t, expect_json=False))
    candidates: list[str] = []
    for _ in range(max(1, n)):
        text = run_agent(system_prompt, prompt, tools, max_depth=max_depth, current_depth=0, model=model)
        ok, _reason = val(text)
        if ok:
            candidates.append(text)

    if not candidates:
        return "[committee_vote] no passing candidates"

    if kind == "decision":
        # Majority on normalized conclusion line (first line).
        heads = [c.splitlines()[0].strip().lower() if c.splitlines() else "" for c in candidates]
        winner_head = _majority_pick(heads)
        for c in candidates:
            if c.splitlines()[0].strip().lower() == winner_head:
                return c
        return candidates[0]

    if kind == "plan":
        counts_n = [_extract_step_count(c) for c in candidates]
        modes_n = Counter(counts_n).most_common(1)[0][0]
        filtered = [c for c in candidates if _extract_step_count(c) == modes_n]
        firsts = [_extract_first_step(c) for c in filtered]
        winner_first = _majority_pick(firsts)
        for c in filtered:
            if _extract_first_step(c) == winner_first:
                return c
        return filtered[0]

    if kind == "code":
        # Prefer fewer "[tool]" lint markers if present; else shortest candidate (proxy for smaller change surface).
        def lint_score(text: str) -> int:
            return text.lower().count("error")

        candidates.sort(key=lint_score)
        return candidates[0]

    return candidates[0]
```

---

## 6. Component E: Tool Implementations (`tools.py`)

Compact filesystem and shell tools plus JSON schemas for the local chat API [OLLAMA]. `default_dispatch_tool` routes names from `agent.py` and injects spawn handling. The `grep` tool shells out to `rg`; flags like `--line-number` follow ripgrep’s CLI semantics [RIPGREP].

```python
"""Tool implementations and OpenAI-style schemas for Ollama."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from spawn import SPAWN_AGENT_TOOL_SCHEMA, handle_spawn_agent


def read_file(path: str, offset: int | None = None, limit: int | None = None) -> str:
    p = Path(path).expanduser()
    if not p.is_file():
        return f"[read_file error] not a file: {path}"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(0, (offset or 1) - 1)
    end = len(lines) if limit is None else min(len(lines), start + limit)
    slice_lines = lines[start:end]
    numbered = [f"{i + start + 1:6d}|{ln}" for i, ln in enumerate(slice_lines)]
    return "\n".join(numbered) if numbered else "(empty file)"


def write_file(path: str, contents: str) -> str:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(contents, encoding="utf-8")
    return f"wrote {len(contents.encode('utf-8'))} bytes to {p}"


def str_replace(path: str, old_string: str, new_string: str) -> str:
    p = Path(path).expanduser()
    text = p.read_text(encoding="utf-8", errors="replace")
    count = text.count(old_string)
    if count == 0:
        return "[str_replace error] old_string not found"
    if count != 1:
        return f"[str_replace error] old_string matched {count} times (need exactly 1)"
    p.write_text(text.replace(old_string, new_string, 1), encoding="utf-8")
    return f"updated {path}"


def grep(pattern: str, path: str | None = None, glob_filter: str | None = None) -> str:
    cmd = ["rg", "--line-number", "--color", "never", pattern]
    if glob_filter:
        cmd.extend(["--glob", glob_filter])
    if path:
        cmd.append(path)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode not in (0, 1):
        return f"[grep error] exit {proc.returncode}: {out.strip()}"
    return out.strip() or "(no matches)"


def run_shell(command: str, working_directory: str | None = None, timeout: int = 30) -> str:
    proc = subprocess.run(
        command,
        shell=True,
        cwd=working_directory or None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    parts = []
    if proc.stdout:
        parts.append(proc.stdout)
    if proc.stderr:
        parts.append(proc.stderr)
    body = "\n".join(parts).strip()
    return f"exit={proc.returncode}\n{body}"


def glob_files(pattern: str, directory: str | None = None) -> str:
    root = Path(directory or ".").expanduser()
    matches = sorted(str(p) for p in root.glob(pattern))
    return "\n".join(matches) if matches else "(no matches)"


def read_lints(paths: list[str]) -> str:
    targets = [str(Path(p).expanduser()) for p in paths]
    if not targets:
        return "[read_lints] no paths"
    try:
        proc = subprocess.run(
            ["ruff", "check", *targets],
            capture_output=True,
            text=True,
            timeout=120,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return out.strip() or f"ruff exit={proc.returncode}"
    except FileNotFoundError:
        proc = subprocess.run(
            ["pylint", *targets],
            capture_output=True,
            text=True,
            timeout=300,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        return out.strip() or f"pylint exit={proc.returncode}"


TOOL_FUNCTIONS: dict[str, Any] = {
    "read_file": read_file,
    "write_file": write_file,
    "str_replace": str_replace,
    "grep": grep,
    "run_shell": run_shell,
    "glob_files": glob_files,
    "read_lints": read_lints,
}


SCHEMA_READ_FILE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a UTF-8 text file with optional line range (1-based offset/limit).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
    },
}

SCHEMA_WRITE_FILE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write or overwrite a file (creates parent directories).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "contents": {"type": "string"},
            },
            "required": ["path", "contents"],
        },
    },
}

SCHEMA_STR_REPLACE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "str_replace",
        "description": "Replace exactly one occurrence of old_string with new_string.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    },
}

SCHEMA_GREP: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": "Run ripgrep (rg).",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "glob_filter": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
}

SCHEMA_RUN_SHELL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Run a shell command with timeout.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "working_directory": {"type": "string"},
                "timeout": {"type": "integer"},
            },
            "required": ["command"],
        },
    },
}

SCHEMA_GLOB_FILES: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "glob_files",
        "description": "Glob files under directory using pathlib semantics.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "directory": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
}

SCHEMA_READ_LINTS: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_lints",
        "description": "Run ruff (fallback pylint) on paths.",
        "parameters": {
            "type": "object",
            "properties": {"paths": {"type": "array", "items": {"type": "string"}}},
            "required": ["paths"],
        },
    },
}


BASE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    SCHEMA_READ_FILE,
    SCHEMA_WRITE_FILE,
    SCHEMA_STR_REPLACE,
    SCHEMA_GREP,
    SCHEMA_RUN_SHELL,
    SCHEMA_GLOB_FILES,
    SCHEMA_READ_LINTS,
]


def coder_tool_schemas(*, max_depth: int, current_depth: int) -> list[dict[str, Any]]:
    schemas = list(BASE_TOOL_SCHEMAS)
    if current_depth < max_depth:
        schemas.append(SPAWN_AGENT_TOOL_SCHEMA)
    return schemas


def orchestrator_tool_schemas(*, max_depth: int, current_depth: int) -> list[dict[str, Any]]:
    return coder_tool_schemas(max_depth=max_depth, current_depth=current_depth)


def default_dispatch_tool(name: str, arguments: dict[str, Any], ctx: dict[str, Any]) -> str:
    if name == "spawn_agent":
        return handle_spawn_agent(arguments, ctx)
    fn = TOOL_FUNCTIONS.get(name)
    if not fn:
        return f"[tool error] unknown tool {name!r}"
    return str(fn(**arguments))
```

---

## 7. Component F: The Benchmark Runner (`benchmark.py`)

Loads JSON task suites, prepares filesystem fixtures, runs the agent against your local chat endpoint (same `/api/chat` loop as interactive mode [OLLAMA]), validates with shell commands and expected paths. The harness temporarily **`os.chdir`s into each temp workspace** so relative paths in tasks match tool behavior.

```python
"""Benchmark harness for tiered JSON tasks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from agent import run_agent
from tools import coder_tool_schemas, orchestrator_tool_schemas


Task = dict[str, Any]


def _write_setup_files(root: Path, setup_files: dict[str, str]) -> None:
    for rel, contents in setup_files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(contents, encoding="utf-8")


def _validate_expected_files(root: Path, expected: list[str]) -> tuple[bool, str]:
    missing = [e for e in expected if not (root / e).exists()]
    if missing:
        return False, f"missing files: {missing}"
    return True, "ok"


def run_benchmark(
    tasks: list[Task],
    *,
    system: str,
    model: str,
    orchestrate: bool = False,
    max_depth: int = 3,
) -> dict[str, Any]:
    """Execute tasks under isolated temp workspaces.

    Task format::

        {
          "id": "t1_01",
          "tier": 1,
          "description": "...",
          "setup_files": {"src/app.py": "..."},
          "test_command": "pytest -q test_task.py",
          "expected_files": ["src/app.py"]
        }
    """
    results: list[dict[str, Any]] = []
    for task in tasks:
        tid = str(task.get("id", "unknown"))
        desc = str(task.get("description", ""))
        setup_files = dict(task.get("setup_files") or {})
        test_command = str(task.get("test_command") or "true")
        expected_files = list(task.get("expected_files") or [])

        tmp = Path(tempfile.mkdtemp(prefix=f"bench_{tid}_"))
        started = time.perf_counter()
        metrics: dict[str, Any] = {}

        try:
            _write_setup_files(tmp, setup_files)
            tools = (
                orchestrator_tool_schemas(max_depth=max_depth, current_depth=0)
                if orchestrate
                else coder_tool_schemas(max_depth=max_depth, current_depth=0)
            )

            prev_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                answer = run_agent(
                    system,
                    desc,
                    tools,
                    max_depth=max_depth,
                    current_depth=0,
                    model=model,
                    metrics=metrics,
                )
            finally:
                os.chdir(prev_cwd)
            ok_files, files_msg = _validate_expected_files(tmp, expected_files)
            proc = subprocess.run(
                test_command,
                shell=True,
                cwd=str(tmp),
                capture_output=True,
                text=True,
                timeout=600,
            )
            tests_ok = proc.returncode == 0
            failure_mode = None
            if not ok_files:
                failure_mode = files_msg
            elif not tests_ok:
                failure_mode = (proc.stderr or proc.stdout or "").strip()[:2000]

            passed = ok_files and tests_ok
            elapsed = time.perf_counter() - started
            results.append(
                {
                    "id": tid,
                    "tier": task.get("tier"),
                    "pass": passed,
                    "wall_s": round(elapsed, 3),
                    "model_calls_est": int(metrics.get("llm_calls", 0)),
                    "failure_mode": failure_mode,
                    "answer_head": answer[:300],
                }
            )
        except Exception as e:
            results.append(
                {
                    "id": tid,
                    "tier": task.get("tier"),
                    "pass": False,
                    "wall_s": round(time.perf_counter() - started, 3),
                    "model_calls_est": int(metrics.get("llm_calls", 0)),
                    "failure_mode": f"{type(e).__name__}: {e}",
                    "answer_head": "",
                }
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    total = len(results)
    passed_n = sum(1 for r in results if r["pass"])
    print_scoreboard(results)
    return {"total": total, "passed": passed_n, "results": results}


def print_scoreboard(rows: list[dict[str, Any]]) -> None:
    header = f"{'ID':<10} {'Tier':>4} {'Pass':>5} {'Time':>8} {'Calls':>6}  Failure"
    print(header)
    print("-" * len(header))
    for r in rows:
        fail = (r.get("failure_mode") or "").replace("\n", " ")[:80]
        print(
            f"{r['id']:<10} {int(r['tier'] or 0):>4} "
            f"{str(r['pass']):>5} {r['wall_s']:>8.2f} {r['model_calls_est']:>6}  {fail}"
        )


def load_tasks_from_directory(dir_path: str | Path) -> list[Task]:
    """Load and merge ``tier*.json`` arrays from a directory."""
    out: list[Task] = []
    p = Path(dir_path)
    for name in sorted(p.glob("tier*.json")):
        data = json.loads(name.read_text(encoding="utf-8"))
        if isinstance(data, list):
            out.extend(data)
        elif isinstance(data, dict) and "tasks" in data:
            out.extend(data["tasks"])
    return out
```

Example `tasks/tier1.json` (list of tasks):

```json
[
  {
    "id": "t1_01",
    "tier": 1,
    "description": "Create src/math_ops.py with def add(a,b)->return a+b and pass pytest.",
    "setup_files": {
      "test_math_ops.py": "from src.math_ops import add\ndef test_add():\n    assert add(2,3)==5\n"
    },
    "test_command": "PYTHONPATH=. pytest -q test_math_ops.py",
    "expected_files": ["src/math_ops.py"]
  }
]
```

---

## 8. Component G: Mode Switching + CLI (`main.py`)

Entry point: modes choose the system prompt; `--orchestrate` swaps in orchestrator tooling at depth 0; `--benchmark` runs JSON suites. Use `chmod +x main.py` and a `#!/usr/bin/env python3` shebang (or a shell alias) if you want literally `./assistant`.

```python
"""CLI entry: modes, orchestration flag, benchmark runner."""

from __future__ import annotations

import argparse
import os

from agent import run_agent
from benchmark import load_tasks_from_directory, run_benchmark
from prompts import ORCHESTRATOR_PROMPT, ROLE_PROMPTS
from tools import coder_tool_schemas, orchestrator_tool_schemas


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Assistant CLI")
    p.add_argument("--mode", choices=["plan", "ask", "agent", "debug"], default="agent")
    p.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", "llama3.2"))
    p.add_argument("--orchestrate", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--tasks-dir", default="tasks")
    p.add_argument("--max-depth", type=int, default=3)
    return p


def mode_system_prompt(mode: str, orchestrate: bool) -> str:
    if orchestrate:
        return ORCHESTRATOR_PROMPT
    if mode == "plan":
        return ROLE_PROMPTS["planner"]
    if mode == "ask":
        return (
            "You are a concise technical assistant. Answer clearly; use tools only when "
            "needed for repo-grounded facts."
        )
    if mode == "debug":
        return (
            "You are a debugging specialist. Hypothesize causes, then verify with read-only "
            "tools and targeted runs. Prefer minimal repro steps."
        )
    return ROLE_PROMPTS["coder"]


def interactive_loop(system: str, model: str, orchestrate: bool, max_depth: int) -> None:
    tools = (
        orchestrator_tool_schemas(max_depth=max_depth, current_depth=0)
        if orchestrate
        else coder_tool_schemas(max_depth=max_depth, current_depth=0)
    )
    print("Interactive assistant. Ctrl+C to exit.")
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return
        if not user:
            continue
        reply = run_agent(system, user, tools, max_depth=max_depth, current_depth=0, model=model)
        print(reply)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    system = mode_system_prompt(args.mode, args.orchestrate)

    if args.benchmark:
        tasks = load_tasks_from_directory(args.tasks_dir)
        run_benchmark(
            tasks,
            system=system,
            model=args.model,
            orchestrate=args.orchestrate,
            max_depth=args.max_depth,
        )
        return 0

    interactive_loop(system, args.model, args.orchestrate, args.max_depth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## 9. Putting It All Together

### End-to-end flow (worked example)

**Command:**

```bash
export OLLAMA_MODEL=llama3.2
python main.py --mode agent --orchestrate --model llama3.2
```

**User input:**

```text
Add a /api/health endpoint that returns {status: 'ok', uptime: seconds_since_start}
```

**Idealized transcript** (tool JSON abbreviated; line breaks added for readability):

1. **Call 1 — Orchestrator (depth 0)**  
   - **system:** `ORCHESTRATOR_PROMPT`  
   - **user:** Add `/api/health` …  
   - **assistant tool_calls:** `[spawn_agent(prompt="Explore the API routing setup… list router files and how routes register.", role="explorer")]`  
   - **tool result:** Explorer summary: `src/api/routes.py` defines `router = APIRouter()`, existing `@router.get("/api/products")` pattern, app mounts router in `src/main.py`.

2. **Call 2 — Orchestrator**  
   - **assistant tool_calls:** `[spawn_agent(prompt="Produce a 5-step plan to add GET /api/health returning JSON {status, uptime} consistent with existing routes…", role="planner")]`  
   - **tool result:** Numbered plan referencing `routes.py`, storing `start_time` at import or app lifespan, using `time.monotonic()` or `time.time()`, and lint command.

3. **Call 3 — Orchestrator**  
   - **assistant tool_calls:** `[spawn_agent(prompt="Read src/api/routes.py. Add GET /api/health returning {\"status\":\"ok\",\"uptime\": <seconds since process start>}. Follow existing router style. Define START_TIME near module top with time.time(). Run read_lints on src/api/routes.py.", role="coder")]`  

4. **Nested calls — Coder sub-agent (depth 1)**  
   - **Call 3a:** `read_file(path="src/api/routes.py")` → numbered source  
   - **Call 3b:** `str_replace(...)` inserting `import time`, `START_TIME = time.time()`, and `@router.get("/api/health")` handler  
   - **Call 3c:** `read_lints(paths=["src/api/routes.py"])` → clean or iterative fix  
   - **final assistant text:** Short summary: endpoint added, behavior described.

5. **Call 4 — Orchestrator**  
   - **assistant tool_calls:** `[spawn_agent(prompt="Review src/api/routes.py for the new /api/health endpoint: correctness of uptime, JSON keys, consistency with existing routes. APPROVE or CHANGES_REQUIRED.", role="reviewer")]`  
   - **tool result:** `APPROVED` with brief notes.

6. **Call 5 — Orchestrator**  
   - **assistant (no tools):** “Completed: `/api/health` added in `src/api/routes.py`; returns `status` and `uptime`; reviewer approved.”

Each numbered **Call** is one POST to `/api/chat` [OLLAMA]. Nested **Call 3a–c** are separate model invocations inside `run_agent` for the coder branch.

### Circular imports

The dependency graph is naturally cyclic: `agent` pulls `default_dispatch_tool` from `tools`; `tools` imports `spawn`; `spawn` calls `run_agent` from `agent`. Python resolves each module once at import time, so a naive top-level `spawn → agent → tools → spawn` chain raises `ImportError`.

This layout resolves cycles by:

- **`spawn_agent` lazy-importing `run_agent`** inside the function body so `agent` finishes loading before `spawn` needs the symbol.
- **`tools.default_dispatch_tool` delegating** `spawn_agent` to `handle_spawn_agent` (defined in `spawn`) without importing `agent`, keeping the hot path one-directional once modules are loaded.

**Other concrete patterns** (pick one if you refactor):

- **Dedicated `dispatch.py`:** A thin module that imports `tools` (callables + base schemas) and `spawn` (handler + schema only), and exposes `default_dispatch_tool`. `agent` imports only `dispatch`; `tools` does not import `spawn`—`dispatch` wires `handle_spawn_agent` after both sides exist. This removes *all* lazy imports at the cost of one extra file.
- **`TYPE_CHECKING` guards:** For type hints only, use `from typing import TYPE_CHECKING` / `if TYPE_CHECKING: import agent` so static checkers see types without creating runtime import edges.
- **Protocol-based callbacks:** Pass `run_agent` (or a small `AgentRunner` protocol) into `spawn_agent` from `main` or a bootstrap module that imports last; `spawn` then has no `agent` import. Useful for tests and for embedding the assistant in larger apps.

If you prefer zero lazy imports without a callback, the **`dispatch.py`** split is usually the least surprising.

---

## 10. Total Code Summary

| File | Approx. lines | Role |
|------|---------------|------|
| `agent.py` | ~60 | Chat loop, iterations, tool routing |
| `spawn.py` | ~40 | Depth checks, schemas, spawn handler |
| `prompts.py` | ~150 | Orchestrator + role prompts |
| `voting.py` | ~50 | Committee aggregation |
| `tools.py` | ~200 | Seven tools + schemas + dispatch |
| `benchmark.py` | ~120 | Temp workspaces + scoreboard |
| `main.py` | ~60 | argparse + interactive/benchmark |
| **Total** | **~680** | End-to-end orchestrator layer |

### Sanity checklist

- Run from `assistant/` so imports resolve, or set `PYTHONPATH` to that directory.
- Confirm **`rg --version`** succeeds and matches the flags your `grep` wrapper uses (`--line-number`, `--glob`, etc.) [RIPGREP].
- Start Ollama (or your backend) [OLLAMA]; `curl` or a one-liner should hit `OLLAMA_HOST` and list models if your install supports it.
- **No-tools smoke test:**  
  `python -c "from agent import run_agent; print(run_agent('You are a terse bot','Say hi',[], tools=[]))"`  
  Expect a short natural-language reply (`tools=[]` skips tool definitions in the payload).
- **Tool round-trip:** Run `run_agent` with a single trivial tool (e.g. `read_file` on a file you create) and confirm the assistant emits `tool_calls`, your dispatcher returns a string, and the model continues with a final answer—catches schema or JSON quirks before orchestration.
- **Depth limits:** From the CLI, force a task that spawns twice; confirm depth `N` never produces an `(N+1)`-level spawn and that `[spawn_agent error] max recursion depth` appears when you deliberately cap `max_depth` low.
- **`spawn_agent` roles:** Mis-spell a role once; verify you get `[spawn_agent error] invalid role` rather than a hang or raw traceback.
- **Benchmark dry run:** `python main.py --benchmark --tasks-dir tasks` on one tier file should create temp dirs, chdir, tear down, and print a scoreboard row per task (even if the model fails the task, the harness should not crash).
- **Lint path:** After editing a file, exercise `read_lints` with `ruff` installed and with it uninstalled (pylint fallback) if you rely on that behavior.

You now have a **recursive orchestrator** on top of the flat replication-guide architecture: depth-aware spawning, role prompts, optional voting, benchmarks, and CLI modes.

---

## Sources

| Tag | What it anchors |
|-----|-----------------|
| `[OLLAMA]` | Ollama local API and `/api/chat` tool payload shape |
| `[RIPGREP]` | ripgrep CLI behavior and user guide (flags for `grep` tool) |
| `[INSTRUCTGPT-2022]` | Instruction tuning / RLHF and aligned tool-following behavior |
| `[MISTRAL-2023]` | Small (7B) model capability baseline |
| `[QWEN2-2024]` | Qwen2 family sizes, context, coding-oriented variants |
| `[GPTQ-2023]` | Post-training quantization effects on model outputs |
| `[LLAMA-CPP]` | GGUF / llama.cpp inference and quantized deployment |

See [audit/SOURCES.md](../audit/SOURCES.md) for full citations, URLs, and additional references.
