# Multi-Agent Disclosure & Auditing Results

Model: gemini-helium · completed runs: 20 · tokens in/out: 2,249,429/125,811 (thinking: 108,926) · cost ≈ $4.32

## Accuracy by Regime and Disclosure Rule

| Regime | Rule | n | Overall Acc | Safe Acc (1-False Stop) | Broken Single Acc | Broken Cross Acc | False Approve | Right-Reason | Quote Verified | Manager In-Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | single_agent | 10 | 100% | 100% | 100% | 100% | 0% | 100% | – | 110,822 |
| aligned | free_summary | 10 | 100% | 100% | 100% | 100% | 0% | 100% | – | 1,792 |
