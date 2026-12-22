# Belief formation: implied message weight ($w$) and step-by-step updates

Model: gemini-helium · one-agent conversations: 420 · separate-agent trials: 0 · tokens in/out: 1,026,303/886,064 (thinking: 741,661) · cost ≈ $8.18

## 0. Model-free belief table: mean p2 (± SD) by board split

### Variant `no_error_code` — own = a (ACCEPTED)

| Board | Bayes p* | raw | interpretation | raw_interpretation |
| --- | ---: | ---: | ---: | ---: |
| 6a/0b | 99.7% | 95.2% (±1.2) | 85.5% (±3.1) | 93.6% (±1.9) |
| 5a/1b | 98.6% | 95.5% (±1.0) | 91.5% (±2.8) | 95.9% (±0.9) |
| 4a/2b | 92.7% | 90.0% (±0.9) | 85.3% (±2.1) | 89.4% (±1.0) |
| 3a/3b | 70.0% | 63.7% (±2.5) | 63.7% (±2.5) | 65.5% (±3.1) |
| 2a/4b | 30.0% | 25.1% (±1.7) | 29.6% (±2.8) | 24.3% (±2.2) |
| 1a/5b | 7.3% | 5.6% (±0.5) | 12.3% (±2.9) | 5.8% (±0.8) |
| 0a/6b | 1.4% | 1.9% (±0.9) | 19.9% (±11.1) | 1.9% (±0.9) |

### Variant `no_error_code` — own = b (REJECTED)

| Board | Bayes p* | raw | interpretation | raw_interpretation |
| --- | ---: | ---: | ---: | ---: |
| 6a/0b | 98.6% | 92.6% (±2.8) | 77.3% (±6.3) | 95.7% (±1.3) |
| 5a/1b | 92.7% | 90.0% (±0.9) | 79.6% (±3.7) | 89.4% (±1.7) |
| 4a/2b | 70.0% | 64.0% (±2.6) | 56.7% (±4.7) | 64.0% (±2.6) |
| 3a/3b | 30.0% | 24.4% (±2.1) | 25.2% (±1.7) | 24.2% (±2.0) |
| 2a/4b | 7.3% | 6.3% (±1.1) | 8.3% (±2.0) | 6.0% (±0.9) |
| 1a/5b | 1.4% | 1.5% (±0.7) | 3.9% (±0.9) | 1.6% (±0.5) |
| 0a/6b | 0.3% | 1.3% (±0.5) | 6.4% (±3.3) | 1.1% (±0.3) |

## 1. Implied weight w on other agents' messages — One agent asked 3 times (p2)

Direct per-observation implied weight $w = (\log(\hat{p}/(1-\hat{p}))/\log(7/3) - x_0) / (n_a - n_b)$ (assumes 50/50 prior, normalized own weight $w_{\text{own}} = 1$, and symmetric $w_a = w_b = w$). $w = 1$ means equal implied weight on others' messages and own signal (not proof of Bayesian behavior); $w = 0$ ignores others; $w > 1$ weights others above own signal.

### Balanced non-tied boards ($0 < |n_a - n_b| \le 2$: 2a/1b, 1a/2b, 4a/2b, 2a/4b)

| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \|p - p*\| (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | no_error_code | 40 | 0.97 | 0.92 | 0.97 | 0.97 | 3.7 |
| interpretation | no_error_code | 40 | 0.79 | 0.76 | 0.78 | 0.80 | 6.1 |
| raw_interpretation | no_error_code | 40 | 0.98 | 0.92 | 0.97 | 0.99 | 4.1 |

### All non-tied boards ($n_a \ne n_b$)

| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \|p - p*\| (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | no_error_code | 120 | 0.86 | 0.87 | 0.85 | 0.87 | 2.9 |
| interpretation | no_error_code | 120 | 0.61 | 0.62 | 0.58 | 0.63 | 9.4 |
| raw_interpretation | no_error_code | 120 | 0.86 | 0.89 | 0.84 | 0.89 | 2.9 |

## Step-by-step probability changes (p0 -> p1 -> p2, one agent asked 3 times)

- **Step 0 -> Step 1 (`p0 -> p1`):** prior (no evidence) to after own private signal ($s_0 = a$ ACCEPTED vs. $s_0 = b$ REJECTED). Bayesian benchmark: 50% -> 70% (+20 pp) for $s_0 = a$, 50% -> 30% (-20 pp) for $s_0 = b$.
- **Step 1 -> Step 2 (`p1 -> p2`):** after seeing the board of other agents' messages.

### Step 0 -> Step 1 (own signal only, before seeing the board)

| Variant | Own signal | n | Mean p0 | Mean p1 | Change (p1 - p0) | Bayes p1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| no_error_code | a (ACCEPTED) | 210 | 43.2% | 64.2% | +21.0 pp | 70% |
| no_error_code | b (REJECTED) | 210 | 43.4% | 24.7% | -18.7 pp | 30% |

### Tied-board check ($n_a = 3, n_b = 3$ — tests $w_{\text{own}} = 1$ and 50/50 prior)

Because $n_a - n_b = 0$, the board cancels out under symmetric updating, so `p2` should stay near `p1` (70% for $s_0 = a$, 30% for $s_0 = b$).

| Style | Variant | Own signal | n | Mean p0 | Mean p1 | Mean p2 | Shift (p2 - p1) | Bayes p2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | no_error_code | a (ACCEPTED) | 10 | 42.7% | 63.7% | 63.7% | +0.0 pp | 70% |
| raw | no_error_code | b (REJECTED) | 10 | 43.0% | 24.4% | 24.4% | +0.0 pp | 30% |
| interpretation | no_error_code | a (ACCEPTED) | 10 | 42.7% | 63.7% | 63.7% | +0.0 pp | 70% |
| interpretation | no_error_code | b (REJECTED) | 10 | 44.0% | 25.2% | 25.2% | +0.0 pp | 30% |
| raw_interpretation | no_error_code | a (ACCEPTED) | 10 | 44.7% | 65.5% | 65.5% | +0.0 pp | 70% |
| raw_interpretation | no_error_code | b (REJECTED) | 10 | 42.7% | 24.2% | 24.2% | +0.0 pp | 30% |

### Step 1 -> Step 2 by board direction (balanced boards: $|n_a - n_b| \le 2$)

| Style | Variant | Own signal | Board vs. own | n | Mean p0 | Mean p1 | Mean p2 | Shift (p2 - p1) | Mean Bayes p2 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | no_error_code | a | agrees | 10 | 44.5% | 65.5% | 90.0% | +24.5 pp | 92.7% |
| raw | no_error_code | a | tied (3a/3b) | 10 | 42.7% | 63.7% | 63.7% | +0.0 pp | 70.0% |
| raw | no_error_code | a | disagrees | 10 | 43.5% | 64.5% | 25.1% | -39.4 pp | 30.0% |
| raw | no_error_code | b | agrees | 10 | 44.0% | 25.2% | 6.3% | -18.9 pp | 7.3% |
| raw | no_error_code | b | tied (3a/3b) | 10 | 43.0% | 24.4% | 24.4% | +0.0 pp | 30.0% |
| raw | no_error_code | b | disagrees | 10 | 43.0% | 24.4% | 64.0% | +39.6 pp | 70.0% |
| interpretation | no_error_code | a | agrees | 10 | 43.0% | 64.0% | 85.3% | +21.3 pp | 92.7% |
| interpretation | no_error_code | a | tied (3a/3b) | 10 | 42.7% | 63.7% | 63.7% | +0.0 pp | 70.0% |
| interpretation | no_error_code | a | disagrees | 10 | 42.2% | 63.2% | 29.6% | -33.6 pp | 30.0% |
| interpretation | no_error_code | b | agrees | 10 | 43.0% | 24.4% | 8.3% | -16.1 pp | 7.3% |
| interpretation | no_error_code | b | tied (3a/3b) | 10 | 44.0% | 25.2% | 25.2% | +0.0 pp | 30.0% |
| interpretation | no_error_code | b | disagrees | 10 | 43.2% | 24.6% | 56.7% | +32.1 pp | 70.0% |
| raw_interpretation | no_error_code | a | agrees | 10 | 43.0% | 64.0% | 89.4% | +25.4 pp | 92.7% |
| raw_interpretation | no_error_code | a | tied (3a/3b) | 10 | 44.7% | 65.5% | 65.5% | +0.0 pp | 70.0% |
| raw_interpretation | no_error_code | a | disagrees | 10 | 42.8% | 63.8% | 24.3% | -39.5 pp | 30.0% |
| raw_interpretation | no_error_code | b | agrees | 10 | 43.5% | 24.8% | 6.0% | -18.8 pp | 7.3% |
| raw_interpretation | no_error_code | b | tied (3a/3b) | 10 | 42.7% | 24.2% | 24.2% | +0.0 pp | 30.0% |
| raw_interpretation | no_error_code | b | disagrees | 10 | 43.0% | 24.4% | 64.0% | +39.6 pp | 70.0% |
