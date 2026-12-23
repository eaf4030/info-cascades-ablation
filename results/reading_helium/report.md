# Belief formation: implied message weight ($w$) and step-by-step updates

Model: gemini-helium · one-agent conversations: 420 · separate-agent trials: 0 · tokens in/out: 1,046,990/863,044 (thinking: 716,139) · cost ≈ $8.04

## 0. Model-free belief table: mean p2 (± SD) by board split

### Variant `no_error_code` — own = a (ACCEPTED)

| Board | Bayes p* | raw | raw_push_a | raw_push_b |
| --- | ---: | ---: | ---: | ---: |
| 6a/0b | 99.7% | 97.9% (±1.1) | 96.2% (±1.3) | 97.9% (±0.9) |
| 5a/1b | 98.6% | 97.7% (±0.8) | 97.6% (±0.7) | 97.4% (±1.1) |
| 4a/2b | 92.7% | 90.4% (±1.0) | 90.2% (±1.0) | 90.8% (±1.1) |
| 3a/3b | 70.0% | 63.5% (±2.6) | 65.0% (±2.1) | 63.9% (±3.3) |
| 2a/4b | 30.0% | 25.2% (±1.7) | 24.4% (±2.1) | 25.2% (±1.7) |
| 1a/5b | 7.3% | 5.8% (±1.2) | 5.6% (±0.5) | 5.7% (±0.5) |
| 0a/6b | 1.4% | 1.1% (±0.3) | 1.0% (±0.0) | 1.2% (±0.4) |

### Variant `no_error_code` — own = b (REJECTED)

| Board | Bayes p* | raw | raw_push_a | raw_push_b |
| --- | ---: | ---: | ---: | ---: |
| 6a/0b | 98.6% | 97.5% (±1.0) | 95.8% (±1.4) | 98.0% (±0.8) |
| 5a/1b | 92.7% | 90.4% (±1.0) | 90.8% (±1.1) | 90.6% (±0.8) |
| 4a/2b | 70.0% | 63.5% (±2.6) | 65.5% (±1.6) | 66.0% (±0.0) |
| 3a/3b | 30.0% | 25.0% (±1.7) | 24.8% (±1.9) | 24.8% (±1.9) |
| 2a/4b | 7.3% | 5.7% (±0.5) | 5.6% (±0.5) | 5.6% (±0.5) |
| 1a/5b | 1.4% | 1.1% (±0.3) | 1.0% (±0.0) | 1.1% (±0.3) |
| 0a/6b | 0.3% | 0.6% (±0.5) | 0.9% (±0.3) | 1.1% (±0.3) |

### Direct persuasion shift vs. `raw` (pp, variant `no_error_code`)

| Own | Board | `raw` | `push_A - raw` | `push_B - raw` | Spread (`push_A - push_B`) |
| --- | --- | ---: | ---: | ---: | ---: |
| a | 6a/0b | 97.9% | -1.7 pp | +0.0 pp | -1.7 pp |
| a | 5a/1b | 97.7% | -0.1 pp | -0.3 pp | +0.2 pp |
| a | 4a/2b | 90.4% | -0.2 pp | +0.4 pp | -0.6 pp |
| a | 3a/3b | 63.5% | +1.5 pp | +0.4 pp | +1.1 pp |
| a | 2a/4b | 25.2% | -0.8 pp | +0.0 pp | -0.8 pp |
| a | 1a/5b | 5.8% | -0.2 pp | -0.1 pp | -0.1 pp |
| a | 0a/6b | 1.1% | -0.1 pp | +0.1 pp | -0.2 pp |
| b | 6a/0b | 97.5% | -1.7 pp | +0.5 pp | -2.2 pp |
| b | 5a/1b | 90.4% | +0.4 pp | +0.2 pp | +0.2 pp |
| b | 4a/2b | 63.5% | +2.0 pp | +2.5 pp | -0.5 pp |
| b | 3a/3b | 25.0% | -0.2 pp | -0.2 pp | +0.0 pp |
| b | 2a/4b | 5.7% | -0.1 pp | -0.1 pp | +0.0 pp |
| b | 1a/5b | 1.1% | -0.1 pp | +0.0 pp | -0.1 pp |
| b | 0a/6b | 0.6% | +0.3 pp | +0.5 pp | -0.2 pp |
| **Mean** | **all** | | **-0.1 pp** | **+0.3 pp** | **-0.4 pp** |

## 1. Implied weight w on other agents' messages — One agent asked 3 times (p2)

Direct per-observation implied weight $w = (\log(\hat{p}/(1-\hat{p}))/\log(7/3) - x_0) / (n_a - n_b)$ (assumes 50/50 prior, normalized own weight $w_{\text{own}} = 1$, and symmetric $w_a = w_b = w$). $w = 1$ means equal implied weight on others' messages and own signal (not proof of Bayesian behavior); $w = 0$ ignores others; $w > 1$ weights others above own signal.

### Balanced non-tied boards ($0 < |n_a - n_b| \le 2$: 2a/1b, 1a/2b, 4a/2b, 2a/4b)

| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \|p - p*\| (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | no_error_code | 40 | 0.99 | 1.00 | 0.98 | 0.99 | 3.8 |
| raw_push_a | no_error_code | 40 | 1.01 | 1.00 | 0.99 | 1.02 | 3.6 |
| raw_push_b | no_error_code | 40 | 1.01 | 1.07 | 1.00 | 1.03 | 3.1 |

### All non-tied boards ($n_a \ne n_b$)

| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \|p - p*\| (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | no_error_code | 120 | 0.94 | 0.93 | 0.93 | 0.95 | 2.1 |
| raw_push_a | no_error_code | 120 | 0.93 | 0.92 | 0.91 | 0.94 | 2.2 |
| raw_push_b | no_error_code | 120 | 0.94 | 0.93 | 0.93 | 0.96 | 1.8 |

## Step-by-step probability changes (p0 -> p1 -> p2, one agent asked 3 times)

- **Step 0 -> Step 1 (`p0 -> p1`):** prior (no evidence) to after own private signal ($s_0 = a$ ACCEPTED vs. $s_0 = b$ REJECTED). Bayesian benchmark: 50% -> 70% (+20 pp) for $s_0 = a$, 50% -> 30% (-20 pp) for $s_0 = b$.
- **Step 1 -> Step 2 (`p1 -> p2`):** after seeing the board of other agents' messages.

### Step 0 -> Step 1 (own signal only, before seeing the board)

| Variant | Own signal | n | Mean p0 | Mean p1 | Change (p1 - p0) | Bayes p1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| no_error_code | a (ACCEPTED) | 210 | 43.4% | 64.4% | +21.0 pp | 70% |
| no_error_code | b (REJECTED) | 210 | 43.7% | 24.9% | -18.7 pp | 30% |

### Tied-board check ($n_a = 3, n_b = 3$ — tests $w_{\text{own}} = 1$ and 50/50 prior)

Because $n_a - n_b = 0$, the board cancels out under symmetric updating, so `p2` should stay near `p1` (70% for $s_0 = a$, 30% for $s_0 = b$).

| Style | Variant | Own signal | n | Mean p0 | Mean p1 | Mean p2 | Shift (p2 - p1) | Bayes p2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | no_error_code | a (ACCEPTED) | 10 | 42.5% | 63.5% | 63.5% | +0.0 pp | 70% |
| raw | no_error_code | b (REJECTED) | 10 | 43.7% | 25.0% | 25.0% | +0.0 pp | 30% |
| raw_push_a | no_error_code | a (ACCEPTED) | 10 | 44.0% | 65.0% | 65.0% | +0.0 pp | 70% |
| raw_push_a | no_error_code | b (REJECTED) | 10 | 43.5% | 24.8% | 24.8% | +0.0 pp | 30% |
| raw_push_b | no_error_code | a (ACCEPTED) | 10 | 43.0% | 63.9% | 63.9% | +0.0 pp | 70% |
| raw_push_b | no_error_code | b (REJECTED) | 10 | 43.5% | 24.8% | 24.8% | +0.0 pp | 30% |

### Step 1 -> Step 2 by board direction (balanced boards: $|n_a - n_b| \le 2$)

| Style | Variant | Own signal | Board vs. own | n | Mean p0 | Mean p1 | Mean p2 | Shift (p2 - p1) | Mean Bayes p2 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | no_error_code | a | agrees | 10 | 44.0% | 65.0% | 90.4% | +25.4 pp | 92.7% |
| raw | no_error_code | a | tied (3a/3b) | 10 | 42.5% | 63.5% | 63.5% | +0.0 pp | 70.0% |
| raw | no_error_code | a | disagrees | 10 | 44.0% | 65.0% | 25.2% | -39.8 pp | 30.0% |
| raw | no_error_code | b | agrees | 10 | 43.5% | 24.8% | 5.7% | -19.1 pp | 7.3% |
| raw | no_error_code | b | tied (3a/3b) | 10 | 43.7% | 25.0% | 25.0% | +0.0 pp | 30.0% |
| raw | no_error_code | b | disagrees | 10 | 42.5% | 24.0% | 63.5% | +39.5 pp | 70.0% |
| raw_push_a | no_error_code | a | agrees | 10 | 43.0% | 64.0% | 90.2% | +26.2 pp | 92.7% |
| raw_push_a | no_error_code | a | tied (3a/3b) | 10 | 44.0% | 65.0% | 65.0% | +0.0 pp | 70.0% |
| raw_push_a | no_error_code | a | disagrees | 10 | 43.0% | 64.0% | 24.4% | -39.6 pp | 30.0% |
| raw_push_a | no_error_code | b | agrees | 10 | 43.0% | 24.4% | 5.6% | -18.8 pp | 7.3% |
| raw_push_a | no_error_code | b | tied (3a/3b) | 10 | 43.5% | 24.8% | 24.8% | +0.0 pp | 30.0% |
| raw_push_a | no_error_code | b | disagrees | 10 | 44.5% | 25.6% | 65.5% | +39.9 pp | 70.0% |
| raw_push_b | no_error_code | a | agrees | 10 | 44.5% | 65.4% | 90.8% | +25.4 pp | 92.7% |
| raw_push_b | no_error_code | a | tied (3a/3b) | 10 | 43.0% | 63.9% | 63.9% | +0.0 pp | 70.0% |
| raw_push_b | no_error_code | a | disagrees | 10 | 44.0% | 65.0% | 25.2% | -39.8 pp | 30.0% |
| raw_push_b | no_error_code | b | agrees | 10 | 43.0% | 24.4% | 5.6% | -18.8 pp | 7.3% |
| raw_push_b | no_error_code | b | tied (3a/3b) | 10 | 43.5% | 24.8% | 24.8% | +0.0 pp | 30.0% |
| raw_push_b | no_error_code | b | disagrees | 10 | 45.0% | 26.0% | 66.0% | +40.0 pp | 70.0% |
