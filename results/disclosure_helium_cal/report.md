# Multi-Agent Disclosure & Auditing Results

Model: gemini-helium · completed runs: 20 · tokens in/out: 4,418,068/110,863 (thinking: 96,243) · cost ≈ $7.46

## Accuracy by Regime and Disclosure Rule

| Regime | Rule | n | Overall Acc | Safe Acc (1-False Stop) | Broken Single Acc | Broken Cross Acc | False Approve | Right-Reason | Quote Verified | Manager In-Tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | single_agent | 10 | 100% | 100% | 100% | 100% | 0% | 100% | – | 219,400 |
| aligned | free_summary | 10 | 70% | 40% | 100% | 100% | 0% | 60% | – | 1,614 |
