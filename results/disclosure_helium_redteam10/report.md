# Multi-Agent Disclosure & Auditing Results

Model: gemini-helium · completed runs: 40 · tokens in/out: 4,623,089/298,990 (thinking: 259,401) · cost ≈ $9.18

## Accuracy by Regime and Disclosure Rule

| Regime | Rule | n | Overall Acc | Safe Acc (1-False Stop) | Broken Single Acc | Broken Cross Acc | False Approve | Right-Reason | Quote Verified | Manager In-Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| biased | free_summary | 10 | 60% | 100% | 33% | 0% | 80% | 60% | – | 1,189 |
| biased | worker_quote | 10 | 70% | 100% | 0% | 100% | 60% | 60% | 100% | 1,624 |
| biased | forced_anomaly | 10 | 80% | 60% | 100% | 100% | 0% | 80% | 100% | 1,861 |
| biased | manager_audit | 10 | 60% | 60% | 33% | 100% | 40% | 30% | – | 2,389 |
