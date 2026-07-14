> **System:** [Home](README.md) | [Visual Overview](overview.html) | [Behavioral Spec](PROCESS.md) | [AI Mechanics](docs/ai-mechanics.md) | [Context Window](docs/context-window.md) | [Weak Model Strategies](docs/weak-model-strategies.md) | [Replication Guide](docs/replication-guide.md)
>
> **Orchestrator:** [Architecture](orchestrator/architecture.md) | [Evaluation](orchestrator/evaluation.md) | [Implementation](orchestrator/implementation.md)
>
> **Audit:** [Claims](audit/CLAIMS.md) | [Sources](audit/SOURCES.md)
>
> **Stack:** **Tools & Architecture**

# Tools & Architecture — Choosing Your Stack

How autonomous AI agent systems are structured, what tools exist at each layer, and how to choose the right combination for your hardware and goals.

This document is **hardware-agnostic**. It describes the landscape — what options exist, how they interact, and the tradeoffs between them. It does not prescribe a specific deployment or reference any particular machine. Use it to make informed decisions about what to run.

---

## 1. The 5-Layer Interaction Model

An autonomous AI agent is not one piece of software. It is a stack of five distinct layers, each with its own job and its own set of options. Confusing the layers — treating Ollama and UnifAI as the same kind of thing, or thinking "the AI" is one monolithic program — leads to bad architecture decisions.

```
┌─────────────────────────────────────────────────────────────────┐
│  Layer 1: USER INTERFACE                                         │
│  How you talk to the system.                                     │
│  Browser UI, CLI, chat app, API endpoint.                        │
├─────────────────────────────────────────────────────────────────┤
│  Layer 2: ORCHESTRATION ENGINE                                   │
│  The brain that decides what to do.                              │
│  Routes tasks to agents, manages workflows, handles failures.   │
├─────────────────────────────────────────────────────────────────┤
│  Layer 3: LLM INFERENCE                                          │
│  The thinking muscle.                                            │
│  Text in → text out. Knows nothing about tools or your system.  │
├─────────────────────────────────────────────────────────────────┤
│  Layer 4: TOOLS                                                  │
│  The hands.                                                      │
│  Shell commands, web requests, MCP servers, system programs.     │
├─────────────────────────────────────────────────────────────────┤
│  Layer 5: INFRASTRUCTURE                                         │
│  The plumbing.                                                   │
│  Databases, queues, vector stores, message brokers.              │
└─────────────────────────────────────────────────────────────────┘
```

### How a request flows through the layers

```
You type: "Write a script that counts words in a file, save it, run it"

Layer 1 (UI):     Your message arrives via browser/CLI/API
       │
       ▼
Layer 2 (Orch):   Orchestrator reads the task, decides:
                  "First delegate to Coder agent to write the script"
       │
       ▼
Layer 3 (LLM):   Coder agent's model generates:
                  "I'll write a Python script and save it with ssh_exec"
                  Outputs tool call: ssh_exec("cat > count.py << 'EOF' ...")
       │
       ▼
Layer 4 (Tools):  ssh_exec runs the command on the host machine.
                  File is created. Script is executed. Output captured.
       │
       ▼
Layer 5 (Infra):  Workflow state persisted. Session logged. Result cached.
       │
       ▼
Layer 2 (Orch):   Orchestrator routes to Reviewer agent.
                  Reviewer verifies output, says PASS.
       │
       ▼
Layer 1 (UI):     Final answer delivered to you.
```

### The critical distinction

These are **not** interchangeable components:

| What people confuse | What it actually is | Layer |
|---|---|---|
| "Ollama is my AI tool" | Ollama is an **inference server** — it turns text into text | Layer 3 |
| "UnifAI is my AI" | UnifAI is an **orchestration engine** — it decides what to ask the model | Layer 2 |
| "ssh_exec is part of the model" | ssh_exec is a **tool** — the model tells it what to run, it runs it | Layer 4 |
| "Qdrant is for AI" | Qdrant is **infrastructure** — it stores vectors for search/caching | Layer 5 |

The model (Layer 3) is a **dumb pipe**. It has no idea what machine it's on, what tools are available, or what time it is. The orchestrator (Layer 2) tells it what to think about via prompts. The tools (Layer 4) are what actually interact with reality.

---

## 2. Orchestration Engine Comparison

The orchestration engine is the most consequential choice. It determines how agents are defined, how they communicate, what tools they can use, and how workflows are managed.

### The Options (July 2026)

| Engine | What It Is | License | GitHub Stars | Backed By |
|---|---|---|---|---|
| **UnifAI** | Multi-agent orchestration with YAML blueprints, Temporal execution, drag-and-drop UI | Apache 2.0 | ~40 | Red Hat community |
| **Synapse AI** | Deterministic DAG orchestration, per-step model override, Docker-sandboxed execution | AGPL-3.0 | ~300 | Independent |
| **CrewAI** | Role-based multi-agent collaboration, declarative Python | MIT | 55K+ | CrewAI Inc |
| **LangGraph** | State machine for agent workflows, explicit control, checkpoints | MIT | 37K+ | LangChain |
| **Dify** | Visual low-code platform, RAG built-in, model routing, REST API | Apache 2.0 (modified; commercial SaaS restrictions) | 148K+ | Dify.AI |
| **OpenHands** | Autonomous coding agent, sandboxed Docker, multi-agent delegation | MIT (core); enterprise source-available | 80K+ | All Hands AI |
| **Custom Python** | Build your own loop: call Ollama API, parse response, execute tools | N/A | N/A | You |

### Feature Comparison

| Feature | UnifAI | Synapse | CrewAI | LangGraph | Dify | OpenHands | Custom |
|---|---|---|---|---|---|---|---|
| **Ollama native** | Yes (OpenAI-compat) | Yes | Yes (`ollama/` prefix) | Yes (`langchain-ollama`) | Yes | Yes | Yes (HTTP API) |
| **Self-hosted** | Yes | Yes (Docker) | Yes | Yes | Yes (Docker) | Yes (Docker) | Yes |
| **Built-in UI** | Yes (drag-and-drop) | Yes (web) | Yes (Crew Studio / AMP) | No (LangSmith Studio optional) | Yes (visual builder) | Yes (web + VSCode) | No |
| **Multi-agent** | Yes (blueprints) | Yes (DAGs) | Yes (crews) | Yes (graph nodes) | Yes (workflows) | Yes (delegation) | You build it |
| **MCP support** | Yes | Yes | Via tools | Via tools | Limited | No | You build it |
| **Tool execution** | SSH, web_fetch, MCP | Docker sandbox, MCP, HTTP | Python functions | Python functions | Built-in nodes | Docker sandbox | You build it |
| **Per-step model** | Yes (per node) | Yes (per step) | Yes (per agent) | Yes (per node) | Yes (per node) | No (one model) | Yes |
| **Cost caps** | No | Yes (per run) | No | No | No | No | You build it |
| **Air-gap capable** | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| **Workflow durability** | Yes (Temporal) | Yes (Postgres checkpoints) | No | Yes (checkpoints) | Managed | No | You build it |
| **Maturity** | Pre-1.0 (early stage) | Newer, active | Production-ready | Production-ready | Production-ready | Production-ready | N/A |

### Matrix A: CPU-Only / Low-Resource

When you have no GPU, limited RAM, and a single machine, the orchestration engine itself must be lightweight. Every LLM call serializes through one Ollama endpoint — the engine cannot parallelize inference even if it supports parallel workflows.

| Criterion | UnifAI | Synapse | CrewAI | LangGraph | Dify | Custom |
|---|---|---|---|---|---|---|
| **Memory overhead** | Heavy (Temporal + MongoDB + Redis + RabbitMQ) | Moderate (Redis + Postgres) | Minimal (Python only) | Minimal (Python only) | Moderate (Docker stack) | Minimal |
| **Serialized inference OK?** | Yes | Yes | Yes | Yes | Yes | Yes |
| **Setup complexity** | High (7 services) | Medium (Docker Compose) | Low (pip install) | Low (pip install) | Medium (Docker Compose) | Low |
| **Offline / air-gap** | Yes | Yes | Yes | Yes | Yes | Yes |
| **Infrastructure deps** | MongoDB, RabbitMQ, Qdrant (required); Temporal, Redis (optional) | Redis, Postgres | None required | None required | PostgreSQL, Redis, Nginx | None required |
| **Fit for single CPU machine** | Poor — too many services for the benefit | Good | Best | Good | Acceptable | Best |

**CPU-only recommendation:** CrewAI or custom Python. The overhead of running 5-7 infrastructure services on a CPU-only box is hard to justify when inference is already the bottleneck at 2-4 tok/s. Keep it simple.

### Matrix B: GPU / Cloud-Hybrid

With GPU acceleration or cloud API access, inference is fast and parallelizable. The orchestration engine's ability to run agents concurrently and manage costs becomes important.

| Criterion | UnifAI | Synapse | CrewAI | LangGraph | Dify | Custom |
|---|---|---|---|---|---|---|
| **Parallel agents** | Yes (Temporal workers) | Yes (Redis workers) | Limited | Yes (graph branches) | Yes (workflow branches) | You build it |
| **Multi-model routing** | Yes (per-node LLM) | Yes (per-step model) | Yes (per-agent) | Yes (per-node) | Yes (per-node) | You build it |
| **Cost management** | No | Yes (per-run budgets) | No | No | No | You build it |
| **Scale-out** | Yes (Temporal + K8s) | Yes (Redis + workers) | Limited | Yes (LangServe) | Yes (Docker scale) | You build it |
| **vLLM / TGI support** | Via OpenAI-compat API | Via OpenAI-compat API | Via LiteLLM | Via langchain | Via provider config | Direct HTTP |
| **Cloud API support** | OpenRouter, OpenAI | 14+ providers | OpenAI, Anthropic, etc. | All via LangChain | 12+ providers | Direct HTTP |
| **Fit for GPU / cloud** | Good (designed for scale) | Best (cost caps + scale) | Good | Best (production-grade) | Good (visual + monitoring) | Depends on effort |

**GPU / cloud recommendation:** LangGraph for maximum control and production readiness. Synapse AI for the best combination of features (cost caps, per-step model, scale mode, UI). CrewAI for fast prototyping.

### Decision Guide

```
What is your hardware?
│
├─ CPU-only, < 32GB RAM
│  └─ CrewAI or custom Python. Keep it minimal.
│
├─ CPU-only, 32-64GB RAM
│  └─ CrewAI (fast start) or LangGraph (more control).
│     Add Qdrant only if you need semantic caching.
│
├─ Discrete GPU (NVIDIA)
│  └─ LangGraph or Synapse AI. Use vLLM for inference instead of Ollama.
│     Parallel agents become viable.
│
├─ Cloud API access (OpenRouter / direct)
│  └─ Any engine works. Synapse AI or LangGraph for production.
│     CrewAI for prototyping. Cost management matters now.
│
└─ Hybrid (local + cloud fallback)
   └─ Synapse AI (built-in per-step model override + cost caps) or
      LangGraph with custom routing logic.
```

---

## 3. Infrastructure Component Justification

Not every system needs every component. The right infrastructure depends on your scale and what features you actually use.

### Inference Server

The inference server runs the LLM. It is Layer 3 — everything else talks to it via API.

| Server | Best When | Limitations |
|---|---|---|
| **Ollama** | Single machine, CPU or single GPU, want simplicity. OpenAI-compatible API, huge model library, one command install. | Concurrent request batching (since v0.2.0) but no tensor parallelism. Multiple models can be loaded simultaneously with sufficient RAM (`OLLAMA_MAX_LOADED_MODELS`). |
| **vLLM** | GPU available, need throughput. Continuous batching, tensor parallelism, PagedAttention for efficient memory. | Requires GPU (NVIDIA CUDA or AMD ROCm). No CPU fallback. More complex setup. |
| **llama.cpp** | Maximum control over quantization and memory. Direct GGUF loading, fine-grained tuning. | Includes `llama-server` (OpenAI-compatible API) but requires manual build. Lower-level than Ollama. |
| **text-generation-inference (TGI)** | Production GPU deployment. Hugging Face models, tensor parallelism, speculative decoding. | GPU required (NVIDIA CUDA, AMD ROCm, or Intel). Heavier than Ollama. Note: HF now recommends vLLM/SGLang for new deployments. |

**Rule of thumb:** Ollama for development and CPU. vLLM for GPU production. llama.cpp when you need to squeeze every byte of RAM.

### Vector Store

Vector stores enable semantic search — the backbone of solution caching and RAG.

| Store | Best When | Limitations |
|---|---|---|
| **Qdrant** | Dedicated vector workload, need payload filtering (keyword + vector hybrid search), Rust performance. | Another service to run. |
| **pgvector** | Already running PostgreSQL, want vectors without another service. | Improving rapidly (v0.8 added iterative index scans); still slower than dedicated engines at very large scale (50M+ vectors) with high-cardinality filters. |
| **Chroma** | Prototyping, small-to-medium datasets, embedded in Python process. | Single-node only, RAM-limited HNSW. Stable to ~7M embeddings per Chroma docs. No HA or horizontal scaling. |
| **FAISS** | In-memory search, batch operations, research. | No persistence by default, no payload filtering, library not a service. |
| **Milvus** | Large-scale distributed vector search (billions of vectors). | Heavy — designed for clusters, overkill for single-machine. |

**Rule of thumb:** Qdrant if you need a dedicated vector service. pgvector if you already have Postgres and want to avoid another dependency. Chroma for quick experiments.

### Workflow Engine

Workflow engines provide durability — if the system crashes mid-task, it can resume.

| Engine | Best When | Limitations |
|---|---|---|
| **Temporal** | Multi-step workflows that take minutes, must survive crashes, need visibility into workflow state. Enterprise-grade (Netflix/Uber/Stripe). | Heavy — requires its own server + database. Overkill for simple pipelines. |
| **Celery** | Background task queue with retry logic. | Not designed for multi-step stateful workflows. |
| **Custom loop** | Simple sequential agent pipeline. Python `while` loop with checkpoint files. | No crash recovery unless you build it. No visibility dashboard. |
| **None** | Single-shot agent calls, no multi-step workflows. | Fine for simple systems. |

**Rule of thumb:** You probably don't need Temporal unless you're running workflows that take 10+ minutes and must resume after crashes. Start with a custom loop, add durability when you hit the pain.

### State Store

Where the orchestrator persists blueprints, sessions, and configuration.

| Store | Best When | Limitations |
|---|---|---|
| **MongoDB** | Document-oriented data (blueprints, session transcripts), flexible schema. | Another service. Some versions require AVX CPU instructions. |
| **PostgreSQL** | Structured data, need transactions, already running for pgvector. | More rigid schema. |
| **SQLite** | Single-machine, low concurrency, want zero-service dependency. Embedded in the application. | No concurrent writes. Not suitable for multi-worker setups. |

**Rule of thumb:** SQLite for single-machine simplicity. PostgreSQL if you need pgvector anyway. MongoDB only if the orchestration engine requires it (UnifAI does).

### Cache and Messaging

| Component | Best When | Limitations |
|---|---|---|
| **Redis** | Session store, pub/sub, job queues, fast key-value cache. | Another service to run. |
| **In-memory** | Single-process, don't need persistence across restarts. | Lost on crash. |
| **Filesystem** | Checkpoint files, simple state persistence. | Slow for high-throughput pub/sub. |

**Rule of thumb:** Redis if your orchestrator needs pub/sub or distributed messaging. Filesystem checkpoints for simple single-process systems.

### Minimum Viable Infrastructure by Hardware Tier

| Hardware | Inference | Vector | Workflow | State | Cache |
|---|---|---|---|---|---|
| **CPU, < 16GB** | Ollama | None (skip caching) | Custom loop | SQLite | Filesystem |
| **CPU, 32-64GB** | Ollama | Qdrant or Chroma | Custom loop | SQLite | Filesystem or Redis |
| **Single GPU** | vLLM | Qdrant | Custom loop or Temporal | PostgreSQL + pgvector | Redis |
| **Multi-GPU / cluster** | vLLM (tensor parallel) | Qdrant or Milvus | Temporal | PostgreSQL | Redis |
| **Cloud hybrid** | Ollama (local) + OpenRouter (cloud) | Qdrant | Depends on engine | Depends on engine | Redis |

---

## 4. Tool Access Patterns

An agent without tools is a chatbot. Tools are what make it an **agent** — the ability to interact with reality instead of just guessing from training data.

### Shell Execution

The most powerful tool pattern: give the agent access to a shell, and every program installed on the host becomes an agent capability.

```
Agent says:  ssh_exec("python3 -c 'print(2+2)'")
System runs: python3 -c 'print(2+2)'
Returns:     4
```

This means the agent's capabilities grow with the host system:

| Installed Program | Agent Can Now... |
|---|---|
| `python3` | Write and run Python scripts |
| `node` | Execute JavaScript |
| `curl` / `wget` | Fetch any URL, call any API |
| `git` | Clone repos, create commits, push changes |
| `bc` | Perform arbitrary-precision math |
| `ffmpeg` | Process audio and video |
| `podman` / `docker` | Manage containers |
| `systemctl` | Control system services |
| `pip` / `npm` | Install packages |
| `gcc` / `rustc` | Compile code |
| Any CLI tool | Whatever that tool does |

**The principle:** the more software installed on the host, the more capable the agent. Adding a tool is as simple as `apt install` or `pip install`.

**The risk:** shell access is powerful. An agent with unrestricted shell access can `rm -rf /`, reboot the machine, or exfiltrate data. Sandboxing (containers, restricted shells, chroot) mitigates this. See the security considerations below.

### MCP Servers (Model Context Protocol)

MCP provides structured, schema-defined access to external services. Instead of the agent constructing raw HTTP requests, it calls typed functions with validated parameters.

| MCP Server | Gives the Agent Access To |
|---|---|
| GitHub | Repositories, issues, pull requests, CI checks |
| Jira | Tickets, sprints, boards |
| Slack | Channels, messages, threads |
| Databases | Structured queries with schema awareness |
| File system | Read/write with access controls |

MCP is safer than raw shell access because the server defines exactly what operations are allowed and validates all inputs.

### Web Fetch

Raw HTTP GET for reading web content. Simpler than MCP but less structured.

Use cases:
- Fetch documentation pages
- Read API responses
- Check if a URL is alive
- Download content for analysis

Limitations:
- No POST/PUT/DELETE (read-only by design in most implementations)
- No authentication (unless the URL is public)
- Content may need parsing (HTML → text)

### Search Engines

Web search tools (DuckDuckGo, Google, etc.) let agents find information before generating from scratch. This is the "search before solve" pattern described in [Weak Model Strategies](docs/weak-model-strategies.md):

1. User asks a question
2. Agent searches the web for existing solutions
3. If found: adapt the existing solution (cheaper than generating)
4. If not found: generate from scratch

Search is also critical for **verification** — when one agent makes a factual claim, another agent can search to confirm or refute it. This is part of the generate-then-verify loop (see [Weak Model Strategies, Section 5](docs/weak-model-strategies.md#5-technique-3--generate-then-verify-loop)).

### Security Considerations

Tool access is the most dangerous part of the system. The agent can only do what its tools allow, but shell access is nearly unlimited.

| Risk | Mitigation |
|---|---|
| Agent runs destructive commands (`rm -rf`, `reboot`) | Run the agent inside a container; it can destroy its own sandbox but not the host |
| Agent exfiltrates data | Network policies on the container; restrict outbound connections |
| Agent installs malware | Read-only filesystem except for designated working directories |
| Agent modifies its own code | Mount agent code as read-only; use separate volumes for working data |
| Agent runs forever (infinite loop) | Timeout on all tool calls; max execution time per task |

**The container pattern:** Run the entire agent system inside a container (Docker/Podman). The agent's shell access is scoped to the container, not the host. If the agent runs `reboot`, the container restarts — the host is unaffected.

---

## 5. Verification and Search — Where Theory Meets Tools

The [Weak Model Strategies](docs/weak-model-strategies.md) document describes the **theory** of verification:

- **Generate-then-verify loops** (Section 5): one agent generates, another verifies
- **Cross-verification** (Section 2): same model, different prompt, adversarial review
- **Deterministic validators** (Section 2): schemas, linters, parsers, test runners

The **tools** that make this real:

| Verification Strategy | Required Tools |
|---|---|
| "Run the code and check it works" | Shell execution (ssh_exec) |
| "Verify this claim against real sources" | Web search + web fetch |
| "Check the output matches the schema" | JSON validator, linter (via shell) |
| "Run the existing test suite" | Shell execution (pytest, npm test, etc.) |
| "Confirm the file exists where claimed" | Shell execution (ls, stat) |
| "Confirm the service is responding" | Shell execution (curl) or web fetch |

Without tools, verification is just "one model reading another model's output and guessing" — which has the same hallucination risk as the original generation. Tools ground verification in reality.

---

## Related Documents

- [Weak Model Strategies](docs/weak-model-strategies.md) — The theory: how to approximate strong-model quality with weak models using verification harnesses, best-of-N, voting, and decomposition.
- [Replication Guide](docs/replication-guide.md) — Step-by-step guide to building a coding assistant from these principles.
- [Orchestrator Architecture](orchestrator/architecture.md) — The recursive orchestrator pattern for multi-agent delegation.
- [AI Mechanics](docs/ai-mechanics.md) — How the generate-act-observe loop works, all 13 tools fully specified.
