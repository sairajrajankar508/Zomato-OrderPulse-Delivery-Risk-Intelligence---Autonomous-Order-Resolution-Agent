# Load test

One uvicorn worker on the development laptop (4 GB RAM, CPU only), offline LLM, with the
per-client rate limit raised so it does not reject the test traffic.

| scenario | requests | errors | P50 ms | P95 ms | req/s |
|---|---|---|---|---|---|
| score_sequential | 100 | 0 | 45 | 58 | 20 |
| score_50_users | 300 | 0 | 3142 | 5017 | 14 |
| resolve_sequential | 100 | 0 | 138 | 217 | 7 |
| resolve_50_users | 300 | 0 | 4470 | 5558 | 11 |

- `/v1/risk/score` P95 < 40 ms (one request at a time, HTTP included): **MISS**
- `/v1/agent/resolve` P95 < 3.5 s (50 concurrent users): **MISS**

## Bottlenecks
A single process runs model inference and the agent, so under 50 concurrent users requests queue
and latency is mostly waiting time. In profiling, the largest remaining CPU cost was building the
feature rows with pandas; replacing that with precomputed NumPy rows is the next thing to try.
Two fixes are already in: one shared embedding cache, and SQLite in WAL mode so that each ledger
insert no longer waits for a disk sync. Inference runs in a thread (`asyncio.to_thread`) but still
shares the CPU. A real LLM would add network time to every resolve call, bounded by the 2.5 s
timeout before the fallback path takes over. To scale: more workers, a shared store instead of
SQLite, and a shared rate limiter.
