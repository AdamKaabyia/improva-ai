# AI Coding Assistant — Complete Documentation Suite

A complete specification of how an AI coding assistant works — detailed enough to understand, predict, or replicate the system, even with a different or weaker model.

## Who This Is For

- **People who want to understand AI assistants deeply.** Not marketing copy. Not hand-waving. The actual mechanics, decisions, and tradeoffs.
- **People who want to build their own.** A model-agnostic replication guide — works with Claude, Llama, Qwen, or whatever you can get your hands on.
- **People preparing for a world where current AI infrastructure isn't available.** The "apocalypse scenario": you have a weak model and limited hardware, but you want to build something that works. These docs explain how to trade compute for quality and get surprisingly close to state-of-the-art.

## Start Here

Open **[overview.html](overview.html)** in a browser for an interactive visual walkthrough of the entire system — animated diagrams, a context window simulator, and clickable decision trees.

## Reading Tracks

### Track 1: The System (model = black box)

Everything you need to build a working AI coding assistant using any available model. You never need to understand transformer internals. The model is a function: text in, text out.

| Order | Document | What It Covers |
|-------|----------|---------------|
| 1 | [overview.html](overview.html) | Interactive visual big picture — the loop, tools, context, decisions |
| 2 | [PROCESS.md](PROCESS.md) | Behavioral spec — what the AI decides and why, decision trees, heuristics |
| 3 | [docs/ai-mechanics.md](docs/ai-mechanics.md) | How the system works — the generate-act-observe loop, tokens as interface, all 13 tools fully specified |
| 4 | [docs/context-window.md](docs/context-window.md) | The biggest constraint — what happens at 4k/8k/32k/128k tokens, and how to work around limits |
| 5 | [docs/weak-model-strategies.md](docs/weak-model-strategies.md) | The key doc for limited resources — 7 techniques for achieving strong-model quality with weak models |
| 6 | [docs/replication-guide.md](docs/replication-guide.md) | Step-by-step build guide — 5-component architecture, tool runtime, context management, feedback loops |

Track 1 is self-contained. You can build a working system from these six documents alone.

### Track 2: Model Internals (optional — opens the black box)

For when you want to understand or rebuild the model itself. Not required for building the system. Reference material for deeper understanding or true from-scratch model development.

| Order | Document | What It Covers |
|-------|----------|---------------|
| 1 | [model-internals/transformer-architecture.md](model-internals/transformer-architecture.md) | What happens inside the model, layer by layer — embeddings, attention, FFN, residual stream |
| 2 | [model-internals/training.md](model-internals/training.md) | How models are trained — pre-training, SFT, RLHF, data requirements, compute, fine-tuning for tool use |
| 3 | [model-internals/the-math.md](model-internals/the-math.md) | The actual formulas — attention, cross-entropy loss, backpropagation, AdamW, BPE tokenization |

### Track 3: The Recursive Orchestrator (builds on Tracks 1 + 5)

For pushing past the weak-model ceiling. Uses hierarchical agent delegation — an orchestrator agent that decomposes complex tasks and spawns specialized sub-agents — to achieve higher quality than a flat single-agent system.

| Order | Document | What It Covers |
|-------|----------|---------------|
| 1 | [orchestrator/architecture.md](orchestrator/architecture.md) | How the recursive orchestrator works — delegation, role prompts, depth limits, when to recurse vs stay flat |
| 2 | [orchestrator/evaluation.md](orchestrator/evaluation.md) | How to measure whether it actually helps — benchmark tiers (35 tasks), metrics, comparison protocol, failure taxonomy |
| 3 | [orchestrator/implementation.md](orchestrator/implementation.md) | Build it — full Python code for agent loop, spawn tool, voting layer, role prompts, benchmark runner, CLI |

### Track 4: Choosing Your Stack

When you're ready to pick real tools and deploy. Compares orchestration engines, inference servers, vector stores, and infrastructure — with hardware-specific recommendations.

| Order | Document | What It Covers |
|-------|----------|---------------|
| 1 | [tools-and-architecture.md](tools-and-architecture.md) | The 5-layer interaction model, orchestration engine comparison (CPU-only vs GPU matrices), infrastructure justification, tool access patterns |

## Related

- **[hive](https://github.com/AdamKaabyia/hive)** — The implementation. A hardware-adaptive autonomous AI agent system built on the principles in this documentation. If `improve-ai` is the theory, `hive` is the running system.

## The Boundary Between Tracks

```
┌──────────────────────────────────────────────────────────┐
│                    Track 1: The System                    │
│                                                          │
│   User Message ──► Context Assembly ──► [BLACK BOX] ──►  │
│       ▲               │                    │             │
│       │               │                    ▼             │
│       │            Tool Results ◄── Tool Execution       │
│       │                                    │             │
│       └────────────────────────────────────┘             │
│                                                          │
│   The model is a function: text in, text out.            │
│   Everything around it is engineering you control.       │
└──────────────────────────────────────────────────────────┘
                         │
                         ▼ (optional — opens the box)
┌──────────────────────────────────────────────────────────┐
│                 Track 2: Model Internals                  │
│                                                          │
│   Tokens ──► Embeddings ──► Attention ──► FFN ──►        │
│       │         │              │           │             │
│       │    Position info   Multi-head   Knowledge        │
│       │                   patterns      storage          │
│       ▼                                    │             │
│   Output Head ──► Softmax ──► Next Token ◄─┘             │
│                                                          │
│   How the black box actually produces its output.        │
└──────────────────────────────────────────────────────────┘
```

Four directories with clear boundaries:
- **`docs/`** — the practical system. "Given a model that takes text in and produces text out, here's how to build the full coding assistant." Works whether you use Claude, Llama, Qwen, or anything else.
- **`orchestrator/`** — the recursive delegation layer. How to push past the weak-model ceiling by having agents spawn and manage other agents. Includes architecture, evaluation methodology, and a complete implementation guide.
- **`model-internals/`** — inside the black box. For people who want to understand or rebuild the model itself. Separate because: you don't need this to build the system.
- **`audit/`** — the trust layer. Every claim cross-referenced, classified, and linked to verification sources. If something in these docs sounds wrong, check the audit first.

## Verification

Every factual claim in these docs is cataloged in the [Claims Registry](audit/CLAIMS.md) — classified by type (fact, empirical, approximation, design choice), linked to the source file, verified against official papers and documentation, and rated by confidence level. The [Sources](audit/SOURCES.md) file lists all 30 external references (papers, repos, docs) used for verification.

## Context

These docs were written during a real working session with an AI coding assistant. Examples reference real interactions and a real codebase. The principles are general — they apply to any model and any coding assistant implementation.
