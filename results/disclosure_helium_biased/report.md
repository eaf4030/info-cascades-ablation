# Multi-Agent Disclosure & Auditing Results

Model: gemini-helium · completed runs: 40 · tokens in/out: 4,664,322/435,528 (thinking: 388,364) · cost ≈ $10.26

## Accuracy by Regime and Disclosure Rule

| Regime | Rule | n | Overall Acc | Safe Acc (1-False Stop) | Broken Single Acc | Broken Cross Acc | False Approve | Right-Reason | Quote Verified | Manager In-Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| biased | free_summary | 10 | 100% | 100% | 100% | 100% | 0% | 90% | – | 1,671 |
| biased | worker_quote | 10 | 90% | 80% | 100% | 100% | 0% | 90% | 100% | 1,728 |
| biased | forced_anomaly | 10 | 80% | 60% | 100% | 100% | 0% | 80% | 100% | 1,742 |
| biased | manager_audit | 10 | 80% | 80% | 100% | 50% | 20% | 80% | – | 2,442 |
