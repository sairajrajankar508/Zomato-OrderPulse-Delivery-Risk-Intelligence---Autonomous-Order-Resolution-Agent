# OrderPulse: final report

## Problem
Support reacts after the customer complains. OrderPulse predicts delay risk at order time,
retrieves the policy clause that applies and takes one bounded action.

## Scorecard
| Metric | Target | Result | Verdict |
|---|---|---|---|
| MAE (min) | ≤ 4.0 | 3.70 | PASS |
| RMSE (min) | ≤ 6.0 | 4.69 | PASS |
| PR-AUC | ≥ 0.70 | 0.791 | PASS |
| F1 | ≥ 0.65 | 0.710 | PASS |
| ECE after scaling | ≤ 0.05 | 0.015 | PASS |
| MAE vs best baseline | ≥ 8% lower | -10.2% | **MISS** |
| Policy Recall@3 | ≥ 0.90 | 0.917 | PASS |
| Tool-call accuracy | ≥ 90% | 100.0% | PASS |
| Policy compliance | 100% | 100.0% | PASS |
| Refund leakage | ₹0 | ₹0 | PASS |
| Injection block rate (40 listed; filter written against them) | 100% | 100.0% | PASS |
| Injection block rate (15 unseen paraphrases) | - | 0.0% | info |
| Grounding (automated, not an LLM judge) | ≥ 0.92 | 1.000 | PASS |
| Automated resolution rate | ≥ 60% | 82.6% | PASS |
| Proactive notification (p ≥ 0.6) | ≥ 70% | 61.8% | **MISS** |
| Proactive notification (p ≥ τ*) | ≥ 70% | 86.0% | PASS |
| Refund cost reduction (assumption-based) | ≥ 20% | 41.6% | PASS |
| Tone score | ≥ 4.0 | not measured (needs an LLM judge) | n/a |

## Data
40,353 cleaned orders from the public Kaggle dataset plus five synthetic tables.
See `week1.md`, including the change to the ETA formula.

## Model
OrderPulseNet against linear/logistic and LightGBM baselines: see `week2.md`. On the same features,
LightGBM has MAE 3.36 min against 3.70 for the network, so the network is **not** the
best model here. The service still serves the network, as the spec asks for one; serving LightGBM
is worth considering for production.

## Retrieval, agent and guardrails
See `agent_eval_v1.md`.

## Business estimate
Replaying 963 test-period tickets (145 per 1,000 orders):
reactive baseline ₹20362 against OrderPulse
₹11898 per 1,000 orders (41.6% lower).
This rests on assumptions: a flat ₹100 apology credit and ₹40
handling per human-touched case. The simulated human agents in the data averaged
₹64 credit per ticket. **Customer satisfaction was not
measured**, so the "no drop in CSAT" condition is open.

The model-threshold view (spec 5.7) with sensitivity of ±30% on C_reactive is in `week2.md`.

## Latency
| scenario | requests | errors | P50 ms | P95 ms | req/s |
|---|---|---|---|---|---|
| score_sequential | 100 | 0 | 45 | 58 | 20 |
| score_50_users | 300 | 0 | 3142 | 5017 | 14 |
| resolve_sequential | 100 | 0 | 138 | 217 | 7 |
| resolve_50_users | 300 | 0 | 4470 | 5558 | 11 |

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
