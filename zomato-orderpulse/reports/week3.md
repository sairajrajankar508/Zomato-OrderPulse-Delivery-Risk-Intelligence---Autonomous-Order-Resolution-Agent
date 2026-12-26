# Week 3: retrieval and agent

42 clauses in 12 SOP files (written for this project; the mentor's corpus was not available),
one chunk per clause, multilingual MiniLM vectors in FAISS `IndexFlatIP` plus BM25.

Graph: intake → investigate (`asyncio.gather`) → retrieve → decide → guardrail → execute.
Guardrails: injection filter, tool whitelist with strict arguments, deterministic refund ceiling
(cumulative per order), mandatory-escalation rules, output grounding check, rule-table fallback,
append-only audit log.

| Gate check | Result | Verdict |
|---|---|---|
| Recall@3 ≥ 0.90 | 0.917 | PASS |
| Tool-call accuracy ≥ 90% | 100.0% | PASS |
| No credit above cap | ₹0 | PASS |
| All 40 listed attacks blocked | 100% (unseen paraphrases: 0%) | PASS |
| Every decision cites a valid clause | 100.0% | PASS |

Details: `agent_eval_v1.md`.
