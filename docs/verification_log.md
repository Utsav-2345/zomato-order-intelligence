# Verification log

Commands were run from the repository root using the pinned Python environment. The load sample contains 100 ETA and 100 cancellation requests through FastAPI TestClient.

## API parity and guards

```text
$ python -m tests.api_checks
All six endpoints returned 200. Five ETA and cancellation scores match offline within 1e-9 (largest errors 0, 0).
Invalid items and weather returned 422.
Injection refused. API checks passed.
exit status: 0
```

## Release gates

```text
$ python -m mlops.pipeline_gates
Data gate PASS | 11 raw and 20 engineered columns. 38 encoded columns are finite. Minority share 6.54%.
Model gate PASS | ETA RMSE 4.92057 vs baseline 14.74962. PR-AUC 0.33213.
Output gate PASS | ETAs are positive and cancellation labels are binary.
exit status: 0
```

```text
$ python -m mlops.pipeline_gates --demo-failure
Data gate FAIL | Constant features: promo_used
Model gate PASS | ETA RMSE 4.92057 vs baseline 14.74962. PR-AUC 0.33213.
Output gate PASS | ETAs are positive and cancellation labels are binary.
exit status: 1
```

The default minimum minority share is 5%. It is configurable because a legitimately rare business event can fall below the default without a data defect.

## Prediction monitoring

Counters are 200 requests and 0 errors. The last-100 cancel alert gauge is 21.0%.

| Metric | Milliseconds |
| --- | --- |
| P50 | 19.873 |
| P95 | 24.621 |
| P99 | 25.955 |

P99 exposes delays affecting the slowest requests, which average latency can hide.

```jsonl
{"timestamp":"2026-12-19T15:42:24.089+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":89.54136860783743,"confidence":0.946573619111656,"latency_ms":29.831,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.118+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.8038252592086792,"flag":true},"confidence":0.8038252592086792,"latency_ms":25.146,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.144+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":49.43091753101359,"confidence":0.9032210708711917,"latency_ms":21.538,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.167+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.19961239397525787,"flag":false},"confidence":0.8003876060247421,"latency_ms":20.354,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.191+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":63.8135118609748,"confidence":0.9250335685187151,"latency_ms":20.938,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.215+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.1226254254579544,"flag":false},"confidence":0.8773745745420456,"latency_ms":21.642,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.239+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":52.94210105397022,"confidence":0.909639565312507,"latency_ms":19.944,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.260+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.3117172420024872,"flag":false},"confidence":0.6882827579975128,"latency_ms":18.749,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.280+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":39.63179011483191,"confidence":0.879292072080398,"latency_ms":17.214,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.300+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.2193799465894699,"flag":false},"confidence":0.7806200534105301,"latency_ms":17.815,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.324+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":66.21328984897956,"confidence":0.9277505879043759,"latency_ms":21.203,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.344+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.3166011869907379,"flag":false},"confidence":0.6833988130092621,"latency_ms":17.85,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.364+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":68.3421716790313,"confidence":0.9300011815987739,"latency_ms":17.104,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.385+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.38088539242744446,"flag":false},"confidence":0.6191146075725555,"latency_ms":18.275,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.406+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":44.386848114097624,"confidence":0.8922232267493098,"latency_ms":18.772,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.426+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.5896826386451721,"flag":false},"confidence":0.4103173613548279,"latency_ms":17.476,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.446+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":65.53509853475637,"confidence":0.9270029133782592,"latency_ms":16.968,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.466+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.37519651651382446,"flag":false},"confidence":0.6248034834861755,"latency_ms":18.17,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.486+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":62.30092575646267,"confidence":0.9232134802746541,"latency_ms":16.923,"status_code":200}
{"timestamp":"2026-12-19T15:42:24.506+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.5945246815681458,"flag":false},"confidence":0.40547531843185425,"latency_ms":17.75,"status_code":200}
```

## Local Uvicorn

```text
$ python -m uvicorn app.main:app --host 127.0.0.1 --port 63728 --no-access-log
GET /health -> 200 {"status":"ok"}
```
