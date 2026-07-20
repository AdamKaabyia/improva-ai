> **System:** [Home](../README.md) | [Visual Overview](../overview.html) | [Behavioral Spec](../PROCESS.md) | [AI Mechanics](ai-mechanics.md) | [Context Window](context-window.md) | [Weak Model Strategies](weak-model-strategies.md) | [Replication Guide](replication-guide.md)
>
> **Orchestrator:** [Architecture](../orchestrator/architecture.md) | [Evaluation](../orchestrator/evaluation.md) | [Implementation](../orchestrator/implementation.md)
>
> **Audit:** [Claims](../audit/CLAIMS.md) | [Sources](../audit/SOURCES.md)
>
> **Model Internals:** [Transformer Architecture](../model-internals/transformer-architecture.md) | [Training](../model-internals/training.md) | [The Math](../model-internals/the-math.md)

# AI Tools Comparison — Capabilities, Limitations, and Strategy

A cross-referenced comparison of every AI tool in the stack. Honest about what works, what doesn't, where things overlap, and what to do about it.

Last updated: July 2026.

---

## 1. Technology Classification

Four layers, from bottom to top:

```
┌─────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATION LAYER                          │
│  UnifAI · ai-workflows · Bugs Buddy · Nomi                     │
├─────────────────────────────────────────────────────────────────┤
│                    APPLICATION LAYER                            │
│  ai-code-review · Open WebUI · Cursor · whisper-dictate        │
├─────────────────────────────────────────────────────────────────┤
│                    INFRASTRUCTURE LAYER                         │
│  Ollama                                                         │
├─────────────────────────────────────────────────────────────────┤
│                    ADJACENT (not AI tools)                      │
│  Karta                                                          │
└─────────────────────────────────────────────────────────────────┘
```

**Infrastructure** provides model access — the brains. **Applications** use those brains for specific tasks. **Orchestration** coordinates multiple agents or workflows. **Adjacent** is in the stack but solves a different problem.

---

## 2. Per-Tool Deep Dive

### 2.1 Ollama

**What it does:** Local LLM inference server and interactive coding agent. Downloads, runs, and serves quantized models (GGUF format) via an OpenAI-compatible API on `localhost:11434`. As of v0.32.0 (July 2026), running `ollama` bare launches a built-in interactive agent with chat, code generation, web search, and task delegation.

**Setup:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:9b       # ~6.6 GB, 256K context, multimodal
ollama pull qwen3:14b        # ~9 GB
```
Time to first use: ~5 minutes (plus model download).

**Capabilities:**
- Run any GGUF model locally (CPU or GPU)
- OpenAI-compatible REST API (`/api/chat`, `/api/generate`)
- Model management (pull, list, delete, create custom Modelfiles)
- Concurrent model serving with automatic memory management
- Works offline after model download
- Native tool calling with structured JSON (Qwen3, Gemma 4, etc.)
- Interactive agent mode (v0.32+): chat, code, web search, and task delegation from the terminal
- GUI integrations via `ollama launch chatgpt`

**Hard limitations:**
- **CPU-only on 64 GB RAM:** ~3–8 tok/s for 70B Q4 models. Fine for single queries, painfully slow for agentic loops requiring 20+ back-and-forth calls.
- **No plan-approve-execute pattern.** The interactive agent acts immediately — no plan review step.
- **No multi-model orchestration.** Serves one model at a time per request.
- **No RAG, no memory, no conversation persistence.** Stateless by design.
- **Agent mode is terminal-only.** No web dashboard — pair with Open WebUI for a browser-based chat interface.

**Maintenance:** Very low. Single binary, auto-updates. Model files are the only disk cost.

**Infrastructure:** Single process. No databases, no queues. ~40–50 GB disk for a reasonable model set.

---

### 2.2 ai-code-review

**Repo:** `gitlab.com/redhat/edge/ci-cd/ai-code-review` (upstream). Fork with patches and container image: `gitlab.com/akaabyia/ai-code-review`

**What it does:** Python CLI/CI tool that analyzes MR/PR diffs using a single AI model and posts structured review comments. Supports GitLab, GitHub, Forgejo, and local Git.

**Setup:**
```bash
# CI (primary):
# Add container image to .gitlab-ci.yml — 5-minute setup
image: quay.io/akaabyia/ai-code-review:latest

# CLI:
pipx install ai-code-review-cli
```
Time to first use: ~5 minutes (CI snippet + API key).

**Capabilities:**
- Multi-platform CI integration (GitLab CI, GitHub Actions, Forgejo Actions)
- Local review of uncommitted changes (`--local`)
- Remote MR/PR analysis from terminal
- 6 AI providers: Gemini (default), Anthropic, OpenAI, Ollama, Gemini Vertex, Anthropic Vertex
- Two-phase synthesis: fast model summarizes prior comments so review doesn't repeat stale feedback
- Smart skip: draft MRs, WIP, dependency bumps, bot PRs
- Project context via `.ai_review/project.md`
- YAML config, env vars, CLI flags (4-layer priority)
- Structured output via Pydantic models + Jinja2 templates
- Context generation tool (`ai-generate-context`)

**Hard limitations:**
- **Single-pass review.** One model, one shot. No verification, no claims audit, no adversarial debate.
- **No formal verdict.** Produces informational comments, not Approve/Request-changes.
- **No learning across reviews.** Each review is independent — no project memory, no model accuracy tracking.
- **No RAG.** Cannot ingest documentation for context-aware review beyond the static `project.md` file.
- **LangChain coupling.** 24 runtime dependencies including heavy grpc/protobuf stack. LangChain major version bumps break things.
- **Ollama context limited to 16K/24K.** Even with `--big-diffs`, local reviews are constrained compared to cloud models.
- **No agentic investigation.** Cannot fetch additional files, search code, or follow up on hypotheses.

**Maintenance:** Medium. ~8,600 LOC across 31 Python files. LangChain version management is the primary pain point. Container image needs rebuilding on dependency updates.

**Infrastructure:** Stateless. No databases, no servers. Just the CLI binary or container.

---

### 2.3 Open WebUI

**What it does:** Self-hosted web interface (ChatGPT-like) for interacting with LLMs. Connects to Ollama, OpenAI-compatible APIs, or cloud providers.

**Setup:**
```bash
# Docker (simplest):
docker run -d -p 3000:8080 \
  --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data \
  --name open-webui \
  ghcr.io/open-webui/open-webui:main
```
Time to first use: ~3 minutes.

**Capabilities:**
- ChatGPT-like web interface with conversation history
- Model management (pull/delete Ollama models from the UI)
- Native function calling is the default mode (v0.10.0+) — models autonomously decide when to use tools
- Built-in agentic tools: web search (with autonomous link-following), image generation, code interpreter, knowledge base retrieval
- RAG: document upload and retrieval with 9 vector database backends, hybrid BM25 + vector search
- Multi-user support with role-based access
- MCP server integration for external tools
- Custom tool/function/event plugins (Python)
- Open WebUI Computer (`cptr`): serves your full machine (files, terminal, git, editor) to any browser — full AI workstation from any device (v0.10.0+)
- Streamed reasoning display for models that "think" before responding (v0.10.2)
- Event functions: hooks into system events (sign-ups, config changes, file uploads) for automation

**Hard limitations:**
- **No plan-before-execute.** Tools fire immediately when the model decides. No approval workflow.
- **Agentic mode needs large models.** Under 30B parameters, models produce malformed JSON or fail multi-step tool chains. On 64 GB CPU-only, this means only 14B–30B models are reliable for tool calling.
- **No task delegation or persistent task state.** It's a chat interface, not a task runner. No "submit a goal, come back later for the result."
- **No shell access by default.** Code interpreter runs in sandbox. Real shell commands require Open WebUI Computer or custom tool plugins.
- **Tool calling is unreliable on small local models.** The docs explicitly state small models "often produce malformed JSON or fail multi-step tool chains" and the fix is "use a stronger model," not a workaround.
- **No audit trail for tool actions.** No hash-chained log of what was executed and why.

**Maintenance:** Low. Single container with persistent volume. Updates via `docker pull`. Breaking changes are rare but MCP/tool calling API is still evolving.

**Infrastructure:** One container. Optional: Ollama as backend, PostgreSQL for multi-user setups. Open WebUI Computer is a separate install (`pip install cptr`).

---

### 2.4 Cursor

**What it does:** AI-powered IDE (VS Code fork) with built-in agent mode, plan mode, ask mode, skills, rules, hooks, MCP integration, SDK, and automations. Current version: 3.11 (July 2026).

**Setup:** Download and install from cursor.com. Configure AI provider (cloud by default). SDK: `npm install @cursor/sdk` (TypeScript) or `pip install cursor-sdk` (Python).

Time to first use: ~2 minutes (IDE), ~5 minutes (SDK).

**Capabilities:**
- Agent mode: multi-file code editing, tool calling (shell, file read/write, grep, git)
- Plan mode: generates implementation plan for review before execution
- Ask mode: read-only codebase exploration
- Skills system: reusable markdown instruction packs (supports ai-workflows)
- Rules: persistent AI guidance per project (`.cursor/rules/`)
- Hooks: automation around agent events, including cloud agent hooks (`beforeSubmitPrompt`, `afterAgentResponse`, `afterAgentThought`, `stop`, `subagentStart`)
- MCP: external tool integration
- SDK: programmatic headless agent execution from TypeScript or Python — runs in CI/CD, scripts, and production services with local or cloud runtimes
- Sub-agents: task delegation to parallel workers
- Side Chats (v3.11): parallel context-aware conversations without derailing the main agent
- Agent Transcript Search: full-text search across thousands of past conversations
- Automations: always-on agents with GitHub and Slack triggers

**Hard limitations:**
- **SDK is headless but requires subscription.** The SDK enables server-side and CI agent execution, but still requires a Cursor API key and subscription.
- **Cloud model dependency.** Local models via Ollama are supported but less capable than cloud models for agent tasks.
- **IDE-bound context (without SDK).** In the IDE, the agent's understanding is limited to the open workspace. The SDK's cloud runtime clones the repo into an isolated VM.
- **Subscription required** for full agent capabilities.

**Maintenance:** Zero for the IDE itself (auto-updates). Skills, rules, and hooks need version management per project.

**Infrastructure:** Desktop application or headless SDK process. No servers required. Cloud inference by default.

---

### 2.5 UnifAI

**Repo:** `github.com/redhat-community-ai-tools/UnifAI`

**What it does:** Multi-agent enterprise AI platform with RAG pipeline, visual blueprint builder, LangGraph/Temporal orchestration, and MCP/A2A protocol support.

**Setup:**
```bash
pipx install -e local-development/
unifai-dev init   # venvs, .env, infra containers, Keycloak
unifai-dev start  # full stack in tmux
```
Time to first use: ~1–2 hours (local dev), ~45 minutes (K8s/OpenShift with Helm).

**Capabilities:**
- YAML blueprints define multi-agent workflow graphs
- Visual drag-and-drop blueprint builder in React UI
- RAG pipeline: Slack, docs → Qdrant vectors → agent retrieval
- LangGraph (local) or Temporal (production) execution engines
- MCP and A2A as first-class blueprint nodes
- Multi-user with Keycloak SSO
- Real-time NDJSON streaming of execution progress
- Blueprint versioning and session audit in MongoDB

**Hard limitations:**
- **Heavy infrastructure.** Requires MongoDB, Qdrant, RabbitMQ, Redis, Temporal, Keycloak — 5 stateful services minimum. Not viable on a single laptop for sustained production use.
- **22 Helm charts** for K8s deployment. Significant ops burden.
- **No standalone CLI mode.** Must run the full platform stack to use even a simple workflow.
- **Blueprint logic lives in the UI.** Review logic is configured in the UnifAI web interface, not in version-controlled code. This creates a split-brain problem: code in Git vs workflow config in MongoDB.
- **LLM provider integration is per-node.** Each blueprint node configures its own model — no centralized model registry.
- **Young project.** Latest commit is a Redis timeout fix and bug fixes. Expect breaking changes.

**Maintenance:** High. 7 application processes locally, 5 infra containers, Helm chart management, Keycloak SSO, Temporal workers, RabbitMQ health, Qdrant PVC management.

**Infrastructure:** MongoDB, Qdrant, RabbitMQ, Redis, Temporal, Keycloak, 5 Flask services, 2 workers, React UI. ~15–20 K8s workloads in production.

---

### 2.6 ai-workflows

**Repo:** `github.com/flightctl/ai-workflows`

**What it does:** Collection of 14 reusable AI workflow skill packs (pure markdown) that install into Cursor, Claude Code, or Gemini CLI via symlinks. No runtime, no servers — the IDE's AI executes the instructions.

**Setup:**
```bash
git clone https://github.com/flightctl/ai-workflows.git
cd ai-workflows
./install.sh cursor                    # user-level, all workflows
./install.sh cursor --workflows bugfix # selective
```
Time to first use: ~2 minutes.

**Capabilities:**
- 14 workflows: bugfix, code-review, docs-writer, triage, PRD, design, implement, e2e, cve-fix, ai-ready, kcs, rebase-stack, sizing, skill-reviewer
- Phase-based execution: each workflow has discrete steps (e.g., bugfix: assess → diagnose → reproduce → fix → test → review → document → PR)
- Unattended mode: fully automated fix-review-iterate cycles
- Zero infrastructure — pure markdown skills
- Project-level overrides via `.workflows/{name}/skills/{phase}.md`
- Portable across IDEs (Cursor, Claude Code, Gemini CLI)

**Hard limitations:**
- **No runtime of its own.** Behavior depends entirely on the host IDE's AI model quality. A weak model will execute the workflow poorly.
- **No forge integration.** Cannot post to GitLab/GitHub MRs. Local working tree only.
- **Same-model reviewer bias.** The code-review workflow uses the IDE's model to review its own output — no independent verification.
- **No persistence.** Workflow state lives only in the IDE's conversation context. Close the chat, lose the context.
- **No API.** Cannot be triggered from CI/CD or scripts. IDE-only.
- **Limited observability.** No execution logs, no audit trail, no metrics.

**Maintenance:** Very low. `git pull` to update. ~1,400 LOC of markdown plus ~574 lines of shared protocol. No dependencies to manage.

**Infrastructure:** None. Git repo + symlinks.

---

### 2.7 Karta

**Repo:** `github.com/AdamKaabyia/karta`

**What it does:** Kubernetes CRD that maps the structure of any workload type (PyTorchJob, RayCluster, JobSet, etc.) into a standard schema using JQ-based path expressions. Controllers and platforms can extract pod templates, replica counts, and status from any CRD without per-type adapters.

**Why it's here:** It's in the stack but it is **not an AI tool**. It's infrastructure for K8s workload management.

**Relevance to AI tooling:** Marginal. Only relevant if self-hosting vLLM or training workloads on K8s alongside UnifAI. Does not interact with any other tool in this comparison.

**Recommendation:** Skip unless managing diverse K8s AI workloads (PyTorchJob, RayCluster, etc.) at scale.

---

### 2.8 Nomi

**Repo:** `github.com/klarlabs-studio/nomi`

**What it does:** Local-first, state-driven AI agent platform. Generates a plan for review before execution, gates every tool call through a capability engine, sandboxes execution in containers or gVisor.

**Setup:**
```yaml
# docker-compose.yml on the AI laptop
services:
  ollama:
    image: ollama/ollama
    ports: ["11434:11434"]
    volumes: [ollama:/root/.ollama]
  nomid:
    image: ghcr.io/klarlabs-studio/nomi:latest
    environment:
      NOMI_BIND: "0.0.0.0"
    ports: ["8080:8080"]
    volumes: [nomi-data:/data]
    depends_on: [ollama]
```
Time to first use: ~15 minutes (Docker compose + Ollama model pull).

**Capabilities:**
- Plan-review-before-execute state machine — the core differentiator
- REST API: `POST /runs` with a goal, poll for `plan_review` state, approve/edit/reject
- Capability-gated tools: `allow` (auto-proceed), `ask` (pause for approval), `deny` (blocked)
- Sandboxed execution: Docker containers or gVisor, with three-layer network egress isolation (`--network=none` default, DNS allowlist, optional eBPF cgroup_skb filter)
- BYO LLM: Ollama, Anthropic, OpenAI
- Hash-chained, tamper-evident audit log (SHA-256)
- Headless mode: run on a server, access via API from anywhere
- Replan-on-failure with self-repair retry loop
- Scheduled runs (natural-language cron)
- Messaging integrations: Telegram, Slack, Discord, WhatsApp
- Browser automation via Scout as a first-class tool
- Recipe registry with built-in catalog and signed YAML bundles
- Skill induction: heuristic + embedding clustering + LLM synthesis for auto-learning preferences
- Public `pkg/agent` runtime API: embeddable agent runtime with trajectory tracking, subagents, and reflection

**Hard limitations:**
- **Extremely young project.** v0.2.4, created May 2026, 0 GitHub stars, 2 contributors. Expect breaking changes, missing features, and possible abandonment risk.
- **CPU-only agentic performance.** On 64 GB with a 70B Q4 model at ~1–2 tok/s (DDR5) or ~0.5–1 tok/s (DDR4), a 5-turn agentic workflow would take ~30 minutes. A 14B model runs at ~5–7 tok/s — tolerable but still slow for multi-step plans.
- **No built-in code review workflow.** You'd need to build this as a custom recipe/agent configuration.
- **No built-in RAG.** Unlike UnifAI, there's no vector database or document ingestion pipeline.
- **Single-user by design.** `nomid` runs as one daemon for one user. No multi-tenant support.
- **Tauri desktop UI is optional.** Headless mode works but the web dashboard is not a full-featured UI — it's the Tauri desktop app or raw API calls.
- **Tool ecosystem is growing but still limited.** Shell, files, HTTP, browser (Scout), LLM chat — but no native Git operations, no GitLab/Jira integration. You'd write those as custom tools.

**Maintenance:** Low-medium. Single Go binary + SQLite. Docker compose for the full stack. Updates via container image pull. Custom recipes and tools need manual maintenance.

**Infrastructure:** `nomid` daemon + SQLite. Optional: Docker for sandboxed execution. Pairs with Ollama for local inference.

---

### 2.9 whisper-dictate

**Repo:** `github.com/AdamKaabyia/whisper-dictate`

**What it does:** Offline voice-to-text dictation for Linux. Press a hotkey, speak, press again — transcribed text appears at the cursor. Uses whisper.cpp with the `small.en` model (~466 MB).

**Setup:**
```bash
git clone https://github.com/AdamKaabyia/whisper-dictate.git
cd whisper-dictate
./install.sh  # builds whisper.cpp, downloads model, sets up keybinding
```
Time to first use: ~5 minutes (build + model download).

**Capabilities:**
- Fully offline — no APIs, no accounts, no internet after installation
- CPU-only, ~3 second transcription on a modern laptop
- Works in any application (terminal, browser, Slack, IDE)
- Custom vocabulary via `~/.config/dictate-whisper/prompt.txt`
- Wayland (ydotool) and X11 (xdotool) support

**Hard limitations:**
- **English only** (`small.en` model). Multilingual models are available but not configured by default.
- **Linux + GNOME only** for automatic keybinding. Other DEs need manual shortcut setup.
- **Not an LLM.** Transcribes speech to text — no understanding, no reasoning, no commands.
- **No streaming transcription.** Records entire utterance, then transcribes in batch.
- **Wayland quirks.** `ydotoold` daemon must be running with accessible socket. Permission issues are common.

**Maintenance:** Very low. Bash script + compiled C++ binary. No Python dependencies. No updates needed unless whisper.cpp has a major release.

**Infrastructure:** None. Single binary + model file (~466 MB).

---

### 2.10 Bugs Buddy

**Repo:** `github.com/flightctl/jira-ai-issue-solver` (bot account: `bugs-buddy-jira-ai-issue-solver[bot]`)

**What it does:** Autonomous Jira-ticket-to-PR bot. Assign a Jira ticket to Bugs Buddy, and it diagnoses the issue, writes a fix, runs tests, opens a PR, and handles review feedback — all without human intervention. Production-active on flightctl repos (e.g., `flightctl/flightctl-ui`).

**Setup:**
- Profile-based configuration per component (one profile per repo/service)
- Container images built per project (ephemeral dev environments)
- Jira + GitHub integration credentials (webhook, API tokens)
- ai-workflows installed inside the container for the AI agent loop

Time to first use: ~1–2 hours (container images + credential wiring + profile tuning per component).

**Capabilities:**
- Containerized AI sessions — each ticket gets a fresh, isolated dev container with the full repo, deps, and tooling
- ai-workflows integration — uses the same bugfix/implement skill packs as Cursor, ensuring consistent methodology
- Session continuity — agent can resume work after interruptions or partial progress
- Crash recovery — container failures don't lose state; the bot can restart where it left off
- Per-comment PR replies — responds to individual review comments on its own PRs, iterating until approval
- Guardrails: circuit breaker (abort after N consecutive failures), cost budgets (token spend caps), retry caps, concurrency limits, bot-loop prevention (won't respond to its own comments)
- Jira attachment support — reads screenshots, logs, and files attached to tickets for diagnostic context

**Hard limitations:**
- **Claude and Gemini only.** Supports two AI providers but no Ollama or local model fallback.
- **GitHub-only.** No GitLab, no Forgejo. PRs are created on GitHub exclusively.
- **No pre-execution approval gate.** Unlike Nomi, there's no plan-review-before-execute step. The bot acts autonomously once a ticket is assigned.
- **flightctl-specific.** Built for the flightctl ecosystem. Not a general-purpose bot you can drop into any project without adaptation.
- **Write access trust surface.** The bot has full push access to the repo and creates PRs autonomously. Guardrails mitigate risk, but there's no human approval before code is written.
- **No local/offline mode.** Requires Jira, GitHub, Gemini API, and container runtime — fully cloud-dependent.

**Maintenance:** Medium-high. Container images per component need rebuilding when deps change. Profile configs need updating as repos evolve. Jira/GitHub credentials rotate. ai-workflow markdown updates need syncing.

**Infrastructure:** Jira (ticket source), GitHub (PR target), container runtime for ephemeral dev containers, Claude or Gemini API (inference).

---

## 3. Cross-Reference Feature Matrix

|                           | Ollama | ai-code-review | Open WebUI | Cursor | UnifAI | ai-workflows | Bugs Buddy | Nomi | whisper-dictate |
|---------------------------|--------|----------------|------------|--------|--------|-------------|------------|------|-----------------|
| **Runs locally**          | Yes    | Yes            | Yes        | Yes    | Partial| Yes         | No         | Yes  | Yes             |
| **Runs offline**          | Yes    | With Ollama    | With Ollama| No     | No     | Needs IDE AI| No         | Yes  | Yes             |
| **Plan-before-execute**   | No     | No             | No         | Yes    | No     | No          | No         | Yes  | N/A             |
| **Tool calling / agent**  | Yes    | No             | Yes        | Yes    | Yes    | Via IDE     | Yes        | Yes  | No              |
| **REST API**              | Yes    | No             | Yes        | SDK    | Yes    | No          | No         | Yes  | No              |
| **Multi-model**           | No     | No (1 per run) | No         | No     | Per-node| Via IDE    | Yes        | Yes  | No              |
| **Approval workflow**     | No     | No             | No         | Manual | No     | Manual      | Via PR     | Yes  | No              |
| **Code review**           | No     | Yes            | No         | Yes    | Via BP | Yes         | No         | No   | No              |
| **CI/CD integration**     | No     | Yes            | No         | SDK    | Yes    | No          | Yes        | API  | No              |
| **GitLab**                | N/A    | Yes            | N/A        | N/A    | Via BP | No          | No         | No   | N/A             |
| **GitHub**                | N/A    | Yes            | N/A        | N/A    | No     | No          | Yes        | No   | N/A             |
| **Forgejo**               | N/A    | Yes            | N/A        | N/A    | No     | No          | No         | No   | N/A             |
| **Speech input**          | No     | No             | No         | No     | No     | No          | No         | No   | Yes             |

---

## 4. Overlap and Duplication Analysis

### 4.1 Code Review — Three Tools, Complementary Stages

Three tools do code review. They cover different lifecycle stages and are complementary:

```
Developer writes code                  Ticket assigned to Bugs Buddy
    │                                      │
    ▼                                      ▼
┌─────────────────────────────┐  ┌─────────────────────────────┐
│ ai-workflows /code-review   │  │ Bugs Buddy (ai-workflows)   │  ← Autonomous: ticket to PR
│ (local uncommitted changes) │  │ (containerized dev env)     │
└──────────────┬──────────────┘  └──────────────┬──────────────┘
               │ push                           │ PR created
               ▼                                ▼
┌─────────────────────────────────────────────────────────────────┐
│ ai-code-review --post             ← CI gate: reviews all PRs   │
│ (GitLab/GitHub/Forgejo CI)          (human and bot alike)       │
└─────────────────────────────────────────────────────────────────┘
```

ai-workflows handles the local pre-commit check, Bugs Buddy automates simple tickets end-to-end, and ai-code-review gates all PRs in CI (human and bot alike).

### 4.2 Orchestration Overlap

| Dimension | UnifAI | ai-workflows | Nomi |
|-----------|--------|-------------|------|
| What it orchestrates | Server-side agent graphs | IDE agent prompt phases | Task plans with tool calls |
| Runtime | Full platform (5 DBs) | None (IDE executes) | Single daemon + SQLite |
| Persistence | MongoDB + Qdrant | Git repo | SQLite + hash-chained log |
| Plan-before-execute | No | No | Yes |
| Multi-user | Yes (Keycloak) | No | No |

These three are **not interchangeable**. ai-workflows is cheapest to run everywhere. UnifAI is the enterprise play. Nomi is the only one with true plan-approve-execute.

---

## 5. Redundancy vs Maintainability

### The Core Tension

More tools = **more resilience**. If one cloud provider goes down, Ollama keeps working locally. If ai-code-review breaks in CI, ai-workflows still covers you in the IDE. If the AI laptop is offline, Cursor + cloud models covers you.

More tools = **more maintenance**. Every tool has its own:
- Credential set (API keys, tokens)
- Update cadence (LangChain bumps, model roster changes, endpoint URL rotations)
- Failure modes (VPN drops, model unavailability, container registry auth)
- Configuration format (YAML, env vars, JSON, UI-based)

### Recommendation: What to Keep, Evaluate, and Skip

| Action | Tool | Rationale |
|--------|------|-----------|
| **KEEP** | Ollama | Foundation. Zero-maintenance local inference. |
| **KEEP** | Open WebUI | Chat interface for Ollama. Low maintenance. |
| **KEEP** | ai-code-review | Production CI gate. Multi-platform. Self-contained. |
| **KEEP** | ai-workflows | Zero-infra IDE skills. Covers pre-commit and SDLC phases. |
| **KEEP** | Cursor | Primary IDE. Already in daily use. |
| **KEEP** | whisper-dictate | Zero-maintenance voice input. Nice to have on the AI laptop. |
| **EVALUATE** | Bugs Buddy | Most mature ticket-to-PR automation. Uses ai-workflows. Currently Claude/Gemini + GitHub only. |
| **EVALUATE** | Nomi | Best candidate for the plan-approve-execute vision on the AI laptop. Worth a PoC. |
| **EVALUATE** | UnifAI | Worth running if the team adopts it. Too heavy for personal use on a laptop. |
| **SKIP** | Karta | Not relevant to AI tooling. Only matters if managing K8s AI workloads. |

---

## 6. How to Leverage — Practical Strategy

### The Layered Stack

```
┌─────────────────────────────────────────────────────┐
│              YOUR WORKFLOW (when to use what)        │
│                                                     │
│  1. Thinking out loud     → whisper-dictate         │
│  2. Exploring / chatting  → Open WebUI + Ollama     │
│  3. Writing code          → Cursor + ai-workflows   │
│  4. Pre-commit review     → ai-workflows /code-review│
│  5. Push / MR created     → ai-code-review (CI)     │
│  5b. Simple bug tickets   → Bugs Buddy (autonomous) │
│  6. Autonomous tasks      → Nomi (future)           │
└─────────────────────────────────────────────────────┘
```

### Concrete Recommendations

**For every project (zero setup):**
- Install ai-workflows into Cursor: `./install.sh cursor`
- Use `/bugfix-start`, `/code-review-start`, `/implement-start` daily

**For GitLab/GitHub projects (5-minute setup):**
- Add ai-code-review container to CI pipeline
- Set `AI_API_KEY` in CI variables
- Every MR gets an automated review comment

**For GitHub projects using ai-workflows (evaluate):**
- Bugs Buddy for autonomous ticket-to-PR on simple bug tickets
- Pair with ai-code-review in CI so the bot's PRs get the same automated review as human PRs

**For the AI laptop (new setup):**
- Ollama + Open WebUI for chat and exploration
- whisper-dictate for voice-to-text input
- Nomi (PoC) for plan-approve-execute autonomous tasks

---

## Sources

This analysis is based on:
- Direct file reads from cloned repos on disk (README, models.yaml, requirements.txt, pyproject.toml, source code)
- Cross-referenced research agents comparing code review tools, orchestration platforms, and infrastructure options
- Web research on Nomi (klarlabs-studio/nomi), Open WebUI v0.10 agentic mode, and Ollama CPU performance
- Actual experience from prior conversations and working sessions
