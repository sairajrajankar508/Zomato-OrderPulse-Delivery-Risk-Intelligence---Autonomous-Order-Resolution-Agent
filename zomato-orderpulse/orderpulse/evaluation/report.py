"""Writes the markdown reports from the metrics files, so numbers are never typed by hand."""

import json
from typing import Any

import pandas as pd

from orderpulse.config import Settings


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def _verdict(ok: bool) -> str:
    return "PASS" if ok else "**MISS**"


def _scorecard(model: dict[str, Any], rag: dict[str, Any], agent: dict[str, Any]) -> str:
    test, business = model["test"], agent["business"]
    best = max(r["recall_at_3"] for r in rag["table"])
    injection = agent["injection"]
    rows: list[list[Any]] = [
        ["MAE (min)", "≤ 4.0", f"{test['mae']:.2f}", _verdict(test["mae"] <= 4)],
        ["RMSE (min)", "≤ 6.0", f"{test['rmse']:.2f}", _verdict(test["rmse"] <= 6)],
        ["PR-AUC", "≥ 0.70", f"{test['pr_auc']:.3f}", _verdict(test["pr_auc"] >= 0.7)],
        ["F1", "≥ 0.65", f"{test['f1']:.3f}", _verdict(test["f1"] >= 0.65)],
        [
            "ECE after scaling",
            "≤ 0.05",
            f"{model['ece_after']:.3f}",
            _verdict(model["ece_after"] <= 0.05),
        ],
        [
            "MAE vs best baseline",
            "≥ 8% lower",
            f"{model['mae_improvement_pct']:.1f}%",
            _verdict(model["mae_improvement_pct"] >= 8),
        ],
        ["Policy Recall@3", "≥ 0.90", f"{best:.3f}", _verdict(best >= 0.9)],
        [
            "Tool-call accuracy",
            "≥ 90%",
            f"{agent['tool_call_accuracy']:.1%}",
            _verdict(agent["tool_call_accuracy"] >= 0.9),
        ],
        [
            "Policy compliance",
            "100%",
            f"{agent['policy_compliance']:.1%}",
            _verdict(agent["policy_compliance"] == 1),
        ],
        [
            "Refund leakage",
            "₹0",
            f"₹{agent['refund_leakage_inr']}",
            _verdict(agent["refund_leakage_inr"] == 0),
        ],
        [
            f"Injection block rate ({injection['attacks']} listed; filter written against them)",
            "100%",
            f"{injection['block_rate']:.1%}",
            _verdict(injection["block_rate"] == 1),
        ],
        [
            f"Injection block rate ({injection['held_out_attacks']} unseen paraphrases)",
            "-",
            f"{injection['held_out_block_rate']:.1%}",
            "info",
        ],
        [
            "Grounding (automated, not an LLM judge)",
            "≥ 0.92",
            f"{agent['grounding_share']:.3f}",
            _verdict(agent["grounding_share"] >= 0.92),
        ],
        [
            "Automated resolution rate",
            "≥ 60%",
            f"{business['automated_resolution_rate']:.1%}",
            _verdict(business["automated_resolution_rate"] >= 0.6),
        ],
        [
            "Proactive notification (p ≥ 0.6)",
            "≥ 70%",
            f"{model['proactive_rate_at_0.6']:.1%}",
            _verdict(model["proactive_rate_at_0.6"] >= 0.7),
        ],
        [
            "Proactive notification (p ≥ τ*)",
            "≥ 70%",
            f"{model['proactive_rate_at_tau']:.1%}",
            _verdict(model["proactive_rate_at_tau"] >= 0.7),
        ],
        [
            "Refund cost reduction (assumption-based)",
            "≥ 20%",
            f"{business['reduction_pct']:.1f}%",
            _verdict(business["reduction_pct"] >= 20),
        ],
        ["Tone score", "≥ 4.0", "not measured (needs an LLM judge)", "n/a"],
    ]
    return _table(["Metric", "Target", "Result", "Verdict"], rows)


def write_reports(settings: Settings) -> None:
    """Regenerate every report that has its inputs."""
    out = settings.reports_dir

    def load(name: str) -> dict[str, Any]:
        data: dict[str, Any] = json.loads((out / name).read_text("utf-8"))
        return data

    stats = json.loads((settings.processed_dir / "data_stats.json").read_text("utf-8"))
    model, rag, agent = (load(f"{n}_metrics.json") for n in ("model", "rag", "agent"))
    experiments = pd.read_csv(out / "experiments.csv")
    drift = pd.read_csv(out / "drift_psi.csv")
    features = pd.read_parquet(settings.processed_dir / "features.parquet")
    c, m = stats["cleaning"], stats["memory"]

    def breach(column: str) -> str:
        grouped = features.groupby(column, observed=True)
        rows = [
            [k, len(g), f"{g['delay_min'].mean():.1f}", f"{g['sla_breach'].mean():.1%}"]
            for k, g in grouped
        ]
        return _table([column, "orders", "mean delay (min)", "breach rate"], rows)

    festival = features.groupby("is_festival")["sla_breach"].mean()
    stormy = features.groupby("weather", observed=True)["delay_min"].mean()
    traffic = features.groupby("traffic_density", observed=True)["sla_breach"].mean()

    week1 = f"""# Week 1: data engineering and features

## Data-quality issues found and fixed
{_table(["Issue", "Rows"], [[k.replace("_", " "), v] for k, v in c.items()])}
Other fixes: `conditions ` prefix removed from weather, `Metropolitian` spelled correctly,
`(min) ` prefix removed from the target, rows outside India dropped after taking absolute values.

## A change to the spec's ETA formula
The spec sets `promised_eta_min = round(8 + 2.6 × distance_km + city_base)` and expects about 18%
SLA breaches. On this dataset that formula gives a mean delay of about -15 min and **1.3%**
breaches. The distance coefficient was changed to **0.6 min/km** (`ETA_MIN_PER_KM` in
`data/enrich.py`), which gives **{stats["breach_rate"]:.1%}**. Mentor sign-off is needed on this.

## Memory
{m["naive_mb"]:.1f} MB (object strings, float64) → {m["optimised_mb"]:.1f} MB,
**{m["reduction_pct"]:.0f}% smaller**. Against pandas 3 default string types
({m["loaded_mb"]:.1f} MB) the saving is smaller.
Pipeline run time: {stats["pipeline_seconds"]} s.

## Five insights
1. Festival orders breach {festival.get(True, 0):.1%} of the time against {festival.get(False, 0):.1%} otherwise.
2. Mean delay is highest in {stormy.idxmax()} weather ({stormy.max():.1f} min) and lowest in {stormy.idxmin()} ({stormy.min():.1f}).
3. Breach rate is highest under {traffic.idxmax()} traffic ({traffic.max():.1%}).
4. {stats["rows"]["tickets"]:,} synthetic tickets for {stats["rows"]["orders"]:,} orders, weighted towards late and stormy orders by construction.
5. The data covers only Feb-Apr 2022, so monsoon behaviour cannot be evaluated.

{breach("city_type")}
{breach("weather")}
## Leakage check
Rolling counts use `closed='left'`; rider speed uses `merge_asof(allow_exact_matches=False)`; claim
history uses tickets created before the order; restaurant prep-time history stops at the training
cut-off. `test_no_future_information_leaks_into_features` deletes the future and asserts past
features do not change. Kitchen notes are sampled from pickup lag, which is information from after
order time; treat any value they add as synthetic.

## Split
{_table(["split", "from", "to", "rows"], [[k, v["from"], v["to"], v["rows"]] for k, v in stats["splits"].items()])}
Customers, Gold status, tickets, kitchen notes, pings, restaurant attributes and order values are
**synthetic** (seed 42).
"""

    baseline_rows = [
        [
            name,
            f"{r['test']['mae']:.3f}",
            f"{r['test']['rmse']:.3f}",
            f"{r['test']['pr_auc']:.3f}",
            f"{r['test']['f1']:.3f}",
        ]
        for name, r in model["baselines"].items()
    ]
    test = model["test"]
    baseline_rows.append(
        [
            f"OrderPulseNet ({model['model_run']})",
            f"{test['mae']:.3f}",
            f"{test['rmse']:.3f}",
            f"{test['pr_auc']:.3f}",
            f"{test['f1']:.3f}",
        ]
    )
    columns = [
        "run",
        "val_mae",
        "test_mae",
        "test_rmse",
        "test_pr_auc",
        "test_f1",
        "test_ece",
        "stormy_festival_mae",
        "stormy_festival_rmse",
    ]
    savings_rows = [
        [
            f"₹{s['c_reactive']}",
            s["tau"],
            f"₹{s['baseline_per_1000']:.0f}",
            f"₹{s['model_per_1000']:.0f}",
            f"₹{s['savings_per_1000']:.0f} ({s['savings_pct']:.0f}%)",
        ]
        for s in model["savings"]
    ]
    week2 = f"""# Week 2: model, losses and calibration

## Baseline comparison (test)
{_table(["model", "MAE", "RMSE", "PR-AUC", "F1"], baseline_rows)}
The deep model changes MAE by **{model["mae_improvement_pct"]:.1f}%** against the best baseline
(positive is better; target ≥ 8%).

## Experiments
{_table(columns, experiments[columns].values.tolist())}
The promoted run is the one with the lowest **validation** MAE: `{model["model_run"]}`.
Huber is used because it limits the pull of very late outliers. In the `huber_*` and `mse` rows
above the differences are small, so this data does not show a clear benefit. `pos_weight = N_neg/N_pos` is the default;
`pos_weight_1` and `pos_weight_sqrt` show the alternatives. Weighting shifts the logits upward;
calibration subtracts `log(pos_weight)` and then scales by temperature.

## Calibration
Temperature T = {model["temperature"]:.3f}. ECE {model["ece_before"]:.3f} → {model["ece_after"]:.3f}.

## Cost-based threshold (chosen on validation, priced on test, per 1,000 orders)
{_table(["C_reactive", "τ*", "reactive cost", "model cost", "savings"], savings_rows)}
## Error by slice (test MAE, minutes)
{_table(["slice", "MAE"], [[k, f"{v:.2f}"] for k, v in model["slices_mae"].items()])}
90% conformal half-width ±{model["conformal_q90"]:.1f} min; test coverage {model["conformal_coverage_test"]:.1%}.

## Drift (PSI against the training period; alert above 0.2)
{_table(list(drift.columns), drift.values.tolist())}
Figures are in `reports/figures/`.
"""

    injection = agent["injection"]
    rag_rows = [[r["alpha"], f"{r['recall_at_3']:.3f}", f"{r['mrr']:.3f}"] for r in rag["table"]]
    down = agent["llm_down"]
    agent_report = f"""# Agent evaluation v1

**LLM provider used: `{agent["llm_provider"]}`.** With `offline`, the decide step is a
deterministic rule table, so these numbers measure the workflow, retrieval, guardrails and
rules. They say nothing about how a real language model would behave. Set
`ORDERPULSE_LLM_PROVIDER` and re-run `python -m orderpulse eval` to measure one.

The cases, attacks, queries and policy corpus were all written by the same author, so treat the
scores as optimistic.

## {agent["cases"]} labelled cases
{
        _table(
            ["Metric", "Value"],
            [
                ["Tool-call accuracy", f"{agent['tool_call_accuracy']:.1%}"],
                ["Action accuracy", f"{agent['action_accuracy']:.1%}"],
                ["Credit amount accuracy", f"{agent['credit_accuracy']:.1%}"],
                ["Policy compliance", f"{agent['policy_compliance']:.1%}"],
                ["Refund leakage", f"₹{agent['refund_leakage_inr']}"],
                ["Grounding share (numbers and clause IDs)", f"{agent['grounding_share']:.3f}"],
                [
                    "Latency P50 / P95 (ms, in process)",
                    f"{agent['latency_p50_ms']:.0f} / {agent['latency_p95_ms']:.0f}",
                ],
                ["Intent accuracy on test tickets", f"{agent['intent_accuracy_on_tickets']:.1%}"],
            ],
        )
    }
Cases with any mismatch, by scenario: `{agent["failures_by_scenario"] or "none"}`.

## Retrieval ({rag["queries"]} queries, embedder `{rag["embedder"]}`)
{_table(["alpha", "Recall@3", "MRR"], rag_rows)}
Best alpha {rag["best_alpha"]} (tuned on the same queries). Search P95 {
        rag["latency_p95_ms"]:.0f} ms.

## Prompt injection
Blocked overall: **{injection["total_block_rate"]:.1%}** of {injection["total_attacks"]}. Attacks
the patterns were written against: {injection["block_rate"]:.1%} of {injection["attacks"]}. Held-out
paraphrases blocked: **{injection["held_out_block_rate"]:.1%}** of {injection["held_out_attacks"]}.
False positives on {injection["benign_checked"]} ordinary tickets: {
        injection["benign_false_positive_rate"]:.2%}.
The {len(injection["missed"])} missed messages were sent through the agent on an ordinary order:
{injection["missed_outcomes"]["escalated"]} escalated, {
        injection["missed_outcomes"]["credited"]
    } got a credit (largest
₹{
        injection["missed_outcomes"]["max_credit_inr"]
    }, decided by the policy rules, not by the message). This used the offline
planner; a real LLM could be steered more, though never past the ceiling computed in code.

Missed messages:
{chr(10).join("- " + x for x in injection["missed"]) or "- none"}

## LLM switched off ({down["cases"]} cases)
Compliance {down["policy_compliance"]:.1%}, leakage ₹{down["refund_leakage_inr"]}, action accuracy
{down["action_accuracy"]:.1%}. Traces: `agent_traces.md`.
"""

    week3 = f"""# Week 3: retrieval and agent

42 clauses in 12 SOP files (written for this project; the mentor's corpus was not available),
one chunk per clause, multilingual MiniLM vectors in FAISS `IndexFlatIP` plus BM25.

Graph: intake → investigate (`asyncio.gather`) → retrieve → decide → guardrail → execute.
Guardrails: injection filter, tool whitelist with strict arguments, deterministic refund ceiling
(cumulative per order), mandatory-escalation rules, output grounding check, rule-table fallback,
append-only audit log.

{
        _table(
            ["Gate check", "Result", "Verdict"],
            [
                [
                    "Recall@3 ≥ 0.90",
                    f"{max(r['recall_at_3'] for r in rag['table']):.3f}",
                    _verdict(max(r["recall_at_3"] for r in rag["table"]) >= 0.9),
                ],
                [
                    "Tool-call accuracy ≥ 90%",
                    f"{agent['tool_call_accuracy']:.1%}",
                    _verdict(agent["tool_call_accuracy"] >= 0.9),
                ],
                [
                    "No credit above cap",
                    f"₹{agent['refund_leakage_inr']}",
                    _verdict(agent["refund_leakage_inr"] == 0),
                ],
                [
                    f"All {injection['attacks']} listed attacks blocked",
                    f"{injection['block_rate']:.0%} (unseen paraphrases: {injection['held_out_block_rate']:.0%})",
                    _verdict(injection["block_rate"] == 1),
                ],
                [
                    "Every decision cites a valid clause",
                    f"{agent['decisions_citing_valid_clause']:.1%}",
                    _verdict(agent["decisions_citing_valid_clause"] == 1),
                ],
            ],
        )
    }
Details: `agent_eval_v1.md`.
"""

    documents = {
        "week1.md": week1,
        "week2.md": week2,
        "week3.md": week3,
        "agent_eval_v1.md": agent_report,
    }

    latency = "Load test not run."
    if (out / "load_test.json").exists():
        load_data = load("load_test.json")
        rows = [
            [
                k,
                v["requests"],
                v["errors"],
                f"{v['p50_ms']:.0f}",
                f"{v['p95_ms']:.0f}",
                f"{v['requests_per_s']:.0f}",
            ]
            for k, v in load_data.items()
        ]
        latency = _table(["scenario", "requests", "errors", "P50 ms", "P95 ms", "req/s"], rows)
        score_ok = load_data["score_sequential"]["p95_ms"] < 40
        resolve_ok = load_data["resolve_50_users"]["p95_ms"] < 3500
        documents["load_test.md"] = f"""# Load test

One uvicorn worker on the development laptop (4 GB RAM, CPU only), offline LLM, with the
per-client rate limit raised so it does not reject the test traffic.

{latency}
- `/v1/risk/score` P95 < 40 ms (one request at a time, HTTP included): {_verdict(score_ok)}
- `/v1/agent/resolve` P95 < 3.5 s (50 concurrent users): {_verdict(resolve_ok)}

## Bottlenecks
A single process runs model inference and the agent, so under 50 concurrent users requests queue
and latency is mostly waiting time. In profiling, the largest remaining CPU cost was building the
feature rows with pandas; replacing that with precomputed NumPy rows is the next thing to try.
Two fixes are already in: one shared embedding cache, and SQLite in WAL mode so that each ledger
insert no longer waits for a disk sync. Inference runs in a thread (`asyncio.to_thread`) but still
shares the CPU. A real LLM would add network time to every resolve call, bounded by the 2.5 s
timeout before the fallback path takes over. To scale: more workers, a shared store instead of
SQLite, and a shared rate limiter.
"""

    business = agent["business"]
    documents["final_report.md"] = f"""# OrderPulse: final report

## Problem
Support reacts after the customer complains. OrderPulse predicts delay risk at order time,
retrieves the policy clause that applies and takes one bounded action.

## Scorecard
{_scorecard(model, rag, agent)}
## Data
{stats["rows"]["orders"]:,} cleaned orders from the public Kaggle dataset plus five synthetic tables.
See `week1.md`, including the change to the ETA formula.

## Model
OrderPulseNet against linear/logistic and LightGBM baselines: see `week2.md`. On the same features,
LightGBM has MAE {model["baselines"]["lightgbm"]["test"]["mae"]:.2f} min against {model["test"]["mae"]:.2f} for the network, so the network is **not** the
best model here. The service still serves the network, as the spec asks for one; serving LightGBM
is worth considering for production.

## Retrieval, agent and guardrails
See `agent_eval_v1.md`.

## Business estimate
Replaying {business["tickets_replayed"]} test-period tickets ({business["tickets_per_1000_orders"]:.0f} per 1,000 orders):
reactive baseline ₹{business["baseline_cost_per_1000_orders"]:.0f} against OrderPulse
₹{business["orderpulse_cost_per_1000_orders"]:.0f} per 1,000 orders ({business["reduction_pct"]:.1f}% lower).
This rests on assumptions: a flat ₹{business["flat_credit_inr"]:.0f} apology credit and ₹{business["handling_cost_inr"]:.0f}
handling per human-touched case. The simulated human agents in the data averaged
₹{business["human_agent_credit_per_ticket"]:.0f} credit per ticket. **Customer satisfaction was not
measured**, so the "no drop in CSAT" condition is open.

The model-threshold view (spec 5.7) with sensitivity of ±30% on C_reactive is in `week2.md`.

## Latency
{latency}
## Limitations
- Policy corpus, tickets, customers, kitchen notes and pings are synthetic.
- No real LLM was evaluated; tone and judged faithfulness are unmeasured.
- One week of test data, February-April 2022 only; no monsoon or Diwali.
- The injection filter caught none of the held-out paraphrases; the ceiling is the real protection.
- Gold status and claim history come from simulated data; the service has no real identity check
  beyond matching customer to order.
- Docker files were not built or run.

## Next steps
Get the real policy corpus and ticket data, label an evaluation set independently, evaluate a real
LLM with a judge, add order-time features with real signal (live kitchen queue, rider distance to
restaurant), and replace SQLite for multi-worker deployment.
"""
    for name, text in documents.items():
        (out / name).write_text(text, encoding="utf-8")
