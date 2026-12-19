# frack-router

**Trajectory Routing for Long-Horizon Coding Agents** — a stateful, cache-first LLM router and OpenAI/Anthropic-compatible proxy built for multi-turn agent loops (`OpenCode`, `Claude Code`, `Codex CLI`, `Aider`, `Cline`, and custom tool agents).

> Research paper & interactive simulator: [**Trajectory Routing: Why Single-Turn LLM Routers Fail Multi-Turn Agents**](https://fracktron.com/research/trajectory-routing/) (`FL-TR-2026-04`)

![Adversarial Trajectory Replay across 1,161 real agent sessions (51,518 turns)](docs/adversarial-comparison.png)

## Why Trajectory Routing?

Standard LLM routers (`RouteLLM`, `NadirClaw`, `RouterBench`) classify prompts turn-by-turn. In real multi-turn coding agents, **95.1% of prompt tokens are prefix-cache reads** — switching models mid-session pays a **7x–15x cold-prefill penalty** (~9 turns of normal spend), and jumping on the first tool failure causes **escalation capture** (locking a 200-turn session onto a 5x pricier model).

Across **1,161 real multi-turn sessions (51,518 turns, 510.5M prompt tokens)** and **live paired Docker/Chromium coding benchmarks**:

- **vs. Pinned Frontier (`$10/$50`):** **−79.7% spend** across 1,161 replayed sessions (`95% CI [79.6%, 79.8%]`); **8/11 vs 8/11** verified completions in live paired multi-turn loops (**−74.3% list cost**, **−32.3% wall time**).
- **vs. Adversarial Per-Turn Semantic Router:** **−62.3% lower cost** (`95% CI [56.1%, 66.4%]`) — per-turn switching triggered **12,757 model switches** and **1,297 warm-cache breaks**.
- **vs. Jump-on-First-Failure (Escalation Capture):** **−76.5% lower cost** (`$1,030` vs `$4,381`).
- **Online Bandit under Silent Model Drift (88% → 42% clean rate):** Automatically switched away within **27 episodes**, lifting post-drift clean rate from **42.5% → 79.4%** (**+59 clean episodes recovered**).

## Try It in 2 Seconds (No API Key Needed)

```bash
uv sync
uv run python demo.py
uv run frack-router stats --demo
```

![frack-router ASCII startup banner and live terminal savings dashboard](docs/terminal-dashboard.png)

## Drop-In Setup for Coding Agents

Start the proxy (displays the ASCII startup banner + 30-day savings summary):

```bash
cp config.example.toml config.toml
export FRACK_ADMIN_TOKEN="change-me"
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
uv run frack-router serve --host 127.0.0.1 --port 8110
```

Watch live savings, prefix-cache hit rate, model mix, and recent turns in a second terminal pane:

```bash
uv run frack-router stats --watch
```

Point any coding agent at `http://127.0.0.1:8110/v1` with model `auto`:

| Agent | How to connect |
|---|---|
| **OpenCode** | Set `provider.fracktron.options.baseURL = "http://127.0.0.1:8110/v1"` and pick `auto` |
| **Claude Code** | `ANTHROPIC_BASE_URL=http://127.0.0.1:8110` |
| **Codex CLI** | `OPENAI_BASE_URL=http://127.0.0.1:8110/v1` |
| **Aider / Cline / OpenAI-compat** | Base URL `http://127.0.0.1:8110/v1`, model `auto` |

## Key Capabilities

- **Cache-first trajectory state machine (`B2/B4/B5`):** Per-provider TTL tracking, cold-moment detection, and break-even down-switching (`release_to_workhorse`).
- **Execution-grounded streak escalation (`B7+/B9/B3`):** Parses real test/tool verdicts (filtering read-only inspection commands and mixed pytest summaries), holds 1–2 hiccups on a warm workhorse, escalates at 3 consecutive verified failures (**2 above 90k tokens**), with a cross-provider circuit breaker.
- **Stateless auxiliary offloading:** Routes title generation, compaction summaries, commit messages, and short diff/log summaries to local vLLM/Ollama (`$0`) or cheap tiers without touching session caches.
- **Cold-start Turn-0 classifier + Online contextual bandit:** Zero-dependency `<1ms` classifier trained on your own rollouts (`tools/train_turn0_classifier.py`, with `cost`/`balanced`/`intelligence` modes) + bounded UCB bandit (`src/frack_router/bandit.py`) for automatic model-drift adaptation.
- **Standard API keys + Local GPUs + BYO Adapters:** Works out of the box with OpenAI, Anthropic, Gemini API, xAI API, OpenRouter, local vLLM/Ollama, and any custom `Backend` via `src/frack_router/adapters.py`.
- **Lossless rollout capture:** Records full compressed JSONL rollouts (`data/rollouts.jsonl.gz`) for evaluation and router training.

## Adding a Custom Backend (BYO Adapter)

Implement `frack_router.backends.base.Backend` and point a `[backends.<name>]` block at `module:Factory`:

```toml
[backends.my_gateway]
type = "custom"
base_url = "https://my-gateway.internal/v1"
api_key_env = "MY_GATEWAY_API_KEY"
flavor = "my_pkg.my_adapter:MyCustomBackend"
```

## License & Citation

MIT — see [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
