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
| P50 | 26.943 |
| P95 | 38.972 |
| P99 | 44.829 |

P99 exposes delays affecting the slowest requests, which average latency can hide.

```jsonl
{"timestamp":"2026-12-20T07:08:48.471+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":89.54136860783743,"confidence":0.946573619111656,"latency_ms":29.958,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.510+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.8038252592086792,"flag":true},"confidence":0.8038252592086792,"latency_ms":35.052,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.536+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":49.43091753101359,"confidence":0.9032210708711917,"latency_ms":23.405,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.561+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.19961239397525787,"flag":false},"confidence":0.8003876060247421,"latency_ms":21.899,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.585+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":63.8135118609748,"confidence":0.9250335685187151,"latency_ms":21.016,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.615+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.1226254254579544,"flag":false},"confidence":0.8773745745420456,"latency_ms":28.356,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.640+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":52.94210105397022,"confidence":0.909639565312507,"latency_ms":21.333,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.665+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.3117172420024872,"flag":false},"confidence":0.6882827579975128,"latency_ms":21.977,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.696+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":39.63179011483191,"confidence":0.879292072080398,"latency_ms":28.726,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.724+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.2193799465894699,"flag":false},"confidence":0.7806200534105301,"latency_ms":24.971,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.749+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":66.21328984897956,"confidence":0.9277505879043759,"latency_ms":21.465,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.773+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.3166011869907379,"flag":false},"confidence":0.6833988130092621,"latency_ms":22.297,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.799+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":68.3421716790313,"confidence":0.9300011815987739,"latency_ms":23.06,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.826+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.38088539242744446,"flag":false},"confidence":0.6191146075725555,"latency_ms":24.819,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.851+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":44.386848114097624,"confidence":0.8922232267493098,"latency_ms":21.164,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.883+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.5896826386451721,"flag":false},"confidence":0.4103173613548279,"latency_ms":29.965,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.908+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":65.53509853475637,"confidence":0.9270029133782592,"latency_ms":21.638,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.938+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.37519651651382446,"flag":false},"confidence":0.6248034834861755,"latency_ms":27.78,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.964+00:00","model_version":"8a8b7b88e550","endpoint":"/predict/eta","prediction":62.30092575646267,"confidence":0.9232134802746541,"latency_ms":22.155,"status_code":200}
{"timestamp":"2026-12-20T07:08:48.993+00:00","model_version":"2e9acf5f2285","endpoint":"/predict/cancel-risk","prediction":{"probability":0.5945246815681458,"flag":false},"confidence":0.40547531843185425,"latency_ms":27.801,"status_code":200}
```

## Local Uvicorn

```text
$ python -m uvicorn app.main:app --host 127.0.0.1 --port 50973 --no-access-log
GET /health -> 200 {"status":"ok"}
```

## Container

```text
$ docker build --quiet -t order-intelligence-capstone .
sha256:aa60fcd41997318e65be27114bfe28888e1745a142315dfc415421eb1defe637
$ docker run -d --rm -p 127.0.0.1::8000 order-intelligence-capstone
GET /health -> 200 {"status":"ok"}
All six endpoints returned 200. Five ETA and cancellation scores match offline within 1e-9 (largest errors 0, 0).
Invalid items and weather returned 422.
Injection refused. API checks passed.
```

## Clean checkout verification

A separate local checkout with the final packaging files and a newly installed Python environment reproduced all data files, model artifacts, the experiment log within numerical precision, and the reported evaluation metrics. The native SHAP extension loaded in that environment, and its contributions agreed with the XGBoost Tree SHAP fallback. The experiment log differed only in the last decimal places of one random-forest cross-validation standard deviation. The API and both release-gate cases passed in the clean checkout.
