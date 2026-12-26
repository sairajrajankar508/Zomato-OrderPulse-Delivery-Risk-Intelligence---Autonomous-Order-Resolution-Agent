# OrderPulse

Delivery risk intelligence and an autonomous order-resolution agent: a Pandas feature pipeline, a
two-head PyTorch network with calibration, hybrid policy retrieval, a guarded LangGraph agent and a
FastAPI service.

## Setup

```bash
python -m venv .venv && . .venv/Scripts/activate      # Linux/macOS: . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,llm]"
python -m orderpulse all                              # download, data, train, index, eval, report
python -m orderpulse serve                            # http://127.0.0.1:8000/docs
```

`make` targets (`data`, `train`, `index`, `eval`, `serve`, `test`, `lint`) wrap the same commands.
The first run downloads the Kaggle dataset and the MiniLM model. Full training runs 14
configurations; `python -m orderpulse train --quick` trains one.

## Architecture

```mermaid
flowchart LR
  R[Kaggle CSV] --> E[enrich + feature pipeline] --> M[OrderPulseNet + calibration]
  P[12 policy SOPs] --> I[FAISS + BM25 index]
  M --> A
  I --> A[agent: intake → investigate → retrieve → decide → guardrail → execute]
  A --> L[(ledger + audit log)]
  A --> API[FastAPI]
  M --> API
```

The network estimates risk, the policy says what is allowed, the agent chooses the action. The
credit amount is always bounded in code (`agent/guardrails.py`), whatever the LLM proposes.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/risk/score` | delay and calibrated breach probability |
| POST | `/v1/agent/resolve` | investigate a complaint and act |
| POST | `/v1/agent/resolve/stream` | same, reply streamed as text |
| GET | `/v1/health`, `/metrics` | status, Prometheus latency histograms |

`ResolveRequest` accepts an optional `as_of` timestamp to treat an order as still in progress.
Use an `order_id` and `customer_id` from `eval_sets/agent_cases.jsonl` to try it. Set
`ORDERPULSE_API_KEY` before exposing the service: without it, anyone who can reach it can
write credits to the ledger.

## Choosing an LLM

Copy `.env.example` to `.env`. `offline` (default) is a deterministic rule table, not a language
model. `anthropic` uses `claude-opus-5-6` unless `MODEL_NAME` is set. `openai` works with any
`/chat/completions` endpoint, including Ollama through `LLM_BASE_URL`. If a call fails, takes more
than 2.5 s or returns invalid output twice, the rule table answers instead. A large model at that
timeout may fall back often; check `fallback_rate` in the evaluation and adjust
`ORDERPULSE_LLM_TIMEOUT_S`.

## Results

See [reports/final_report.md](reports/final_report.md) for the scorecard, including the targets
that were missed and what is synthetic.

## Differences from the spec

- ETA uses 0.6 min/km instead of 2.6 (see `reports/week1.md`).
- Zone IDs are grid cells (`BLR-GRID03-05`), not area names.
- The policy corpus was written for this project.
- Probability calibration removes the `pos_weight` shift before temperature scaling.
- The reply stream starts after the guardrails have checked the full text.

## Layout

`orderpulse/` package · `scripts/` corpus, eval sets, notebook, slides · `tests/` · `eval_sets/` ·
`reports/` · `artifacts/` model registry and policy index.
