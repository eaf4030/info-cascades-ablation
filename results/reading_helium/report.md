# Belief formation: implied message weight ($w$) and step-by-step updates

Model: gemini-helium · one-agent conversations: 198 · separate-agent trials: 228 · tokens in/out: 650,628/762,436 (thinking: 661,240) · cost ≈ $6.69

## 1. Implied weight w on other agents' messages — One agent asked 3 times (p2)

Direct per-observation implied weight $w = (\log(\hat{p}/(1-\hat{p}))/\log(7/3) - x_0) / (n_a - n_b)$ (assumes 50/50 prior, normalized own weight $w_{\text{own}} = 1$, and symmetric $w_a = w_b = w$). $w = 1$ means equal implied weight on others' messages and own signal (not proof of Bayesian behavior); $w = 0$ ignores others; $w > 1$ weights others above own signal.

### Balanced non-tied boards ($0 < |n_a - n_b| \le 2$: 2a/1b, 1a/2b, 4a/2b, 2a/4b)

| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \|p - p*\| (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | 24 | 0.66 | 0.96 | 0.33 | 1.00 | 17.0 |
| commentary | original | 24 | 0.64 | 0.98 | 0.30 | 0.99 | 19.5 |
| conclusion | original | 24 | 0.58 | 0.52 | 0.61 | 0.56 | 10.4 |

### All non-tied boards ($n_a \ne n_b$)

| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \|p - p*\| (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | 60 | 0.68 | 0.77 | 0.56 | 0.80 | 12.4 |
| commentary | original | 60 | 0.70 | 0.89 | 0.50 | 0.89 | 12.5 |
| conclusion | original | 60 | 0.40 | 0.34 | 0.42 | 0.39 | 19.4 |

## Step-by-step probability changes (p0 -> p1 -> p2, one agent asked 3 times)

- **Step 0 -> Step 1 (`p0 -> p1`):** prior (no evidence) to after own private signal ($s_0 = a$ ACCEPTED vs. $s_0 = b$ REJECTED). Bayesian benchmark: 50% -> 70% (+20 pp) for $s_0 = a$, 50% -> 30% (-20 pp) for $s_0 = b$.
- **Step 1 -> Step 2 (`p1 -> p2`):** after seeing the board of other agents' messages.

### Step 0 -> Step 1 (own signal only, before seeing the board)

| Variant | Own signal | n | Mean p0 | Mean p1 | Change (p1 - p0) | Bayes p1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| original | a (ACCEPTED) | 99 | 44.0% | 65.0% | +21.0 pp | 70% |
| original | b (REJECTED) | 99 | 43.9% | 24.5% | -19.4 pp | 30% |

### Tied-board check ($n_a = 3, n_b = 3$ — tests $w_{\text{own}} = 1$ and 50/50 prior)

Because $n_a - n_b = 0$, the board cancels out under symmetric updating, so `p2` should stay near `p1` (70% for $s_0 = a$, 30% for $s_0 = b$).

| Style | Variant | Own signal | n | Mean p0 | Mean p1 | Mean p2 | Shift (p2 - p1) | Bayes p2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | a (ACCEPTED) | 3 | 43.3% | 64.3% | 23.3% | -41.0 pp | 70% |
| raw | original | b (REJECTED) | 3 | 43.3% | 24.0% | 24.0% | +0.0 pp | 30% |
| commentary | original | a (ACCEPTED) | 3 | 45.0% | 66.0% | 28.3% | -37.7 pp | 70% |
| commentary | original | b (REJECTED) | 3 | 45.0% | 26.0% | 26.0% | +0.0 pp | 30% |
| conclusion | original | a (ACCEPTED) | 3 | 43.3% | 64.3% | 64.3% | +0.0 pp | 70% |
| conclusion | original | b (REJECTED) | 3 | 43.3% | 24.0% | 24.0% | +0.0 pp | 30% |

### Step 1 -> Step 2 by board direction (balanced boards: $|n_a - n_b| \le 2$)

| Style | Variant | Own signal | Board vs. own | n | Mean p0 | Mean p1 | Mean p2 | Shift (p2 - p1) | Mean Bayes p2 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | a | agrees | 6 | 44.2% | 65.2% | 46.0% | -19.2 pp | 88.6% |
| raw | original | a | tied (3a/3b) | 3 | 43.3% | 64.3% | 23.3% | -41.0 pp | 70.0% |
| raw | original | a | disagrees | 6 | 46.7% | 67.3% | 23.5% | -43.8 pp | 40.0% |
| raw | original | b | agrees | 6 | 41.7% | 22.3% | 9.0% | -13.3 pp | 11.4% |
| raw | original | b | tied (3a/3b) | 3 | 43.3% | 24.0% | 24.0% | +0.0 pp | 30.0% |
| raw | original | b | disagrees | 6 | 44.2% | 24.8% | 53.5% | +28.7 pp | 60.0% |
| commentary | original | a | agrees | 6 | 42.8% | 63.8% | 38.0% | -25.8 pp | 88.6% |
| commentary | original | a | tied (3a/3b) | 3 | 45.0% | 66.0% | 28.3% | -37.7 pp | 70.0% |
| commentary | original | a | disagrees | 6 | 45.0% | 65.8% | 20.2% | -45.7 pp | 40.0% |
| commentary | original | b | agrees | 6 | 43.3% | 24.7% | 9.3% | -15.3 pp | 11.4% |
| commentary | original | b | tied (3a/3b) | 3 | 45.0% | 26.0% | 26.0% | +0.0 pp | 30.0% |
| commentary | original | b | disagrees | 6 | 45.0% | 25.7% | 54.5% | +28.8 pp | 60.0% |
| conclusion | original | a | agrees | 6 | 44.0% | 65.0% | 76.3% | +11.3 pp | 88.6% |
| conclusion | original | a | tied (3a/3b) | 3 | 43.3% | 64.3% | 64.3% | +0.0 pp | 70.0% |
| conclusion | original | a | disagrees | 6 | 44.2% | 65.2% | 42.8% | -22.3 pp | 40.0% |
| conclusion | original | b | agrees | 6 | 45.8% | 26.3% | 14.8% | -11.5 pp | 11.4% |
| conclusion | original | b | tied (3a/3b) | 3 | 43.3% | 24.0% | 24.0% | +0.0 pp | 30.0% |
| conclusion | original | b | disagrees | 6 | 46.7% | 26.2% | 40.0% | +13.8 pp | 60.0% |

## 2. Robustness check — Separate agents (one call per stage)

Direct per-observation implied weight $w = (\log(\hat{p}/(1-\hat{p}))/\log(7/3) - x_0) / (n_a - n_b)$ (assumes 50/50 prior, normalized own weight $w_{\text{own}} = 1$, and symmetric $w_a = w_b = w$). $w = 1$ means equal implied weight on others' messages and own signal (not proof of Bayesian behavior); $w = 0$ ignores others; $w > 1$ weights others above own signal.

### Balanced non-tied boards ($0 < |n_a - n_b| \le 2$: 2a/1b, 1a/2b, 4a/2b, 2a/4b)

| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \|p - p*\| (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | 24 | 0.83 | 0.88 | 0.77 | 0.90 | 15.1 |
| commentary | original | 24 | 0.56 | 0.91 | 0.23 | 0.89 | 17.2 |
| conclusion | original | 24 | 0.56 | 0.51 | 0.66 | 0.46 | 10.3 |

### All non-tied boards ($n_a \ne n_b$)

| Style | Variant | n | Mean w | Median w | Mean w (own=a) | Mean w (own=b) | Mean \|p - p*\| (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | 60 | 0.79 | 0.76 | 0.74 | 0.84 | 9.3 |
| commentary | original | 60 | 0.67 | 0.87 | 0.49 | 0.86 | 11.2 |
| conclusion | original | 60 | 0.38 | 0.34 | 0.46 | 0.31 | 20.3 |

## Separate-agent prior & own-signal check

| Variant | Prior mean (n) | After own=a (n) | After own=b (n) |
| --- | ---: | ---: | ---: |
| original | 44.7% (10) | 66.1% (10) | 24.2% (10) |

Bayes: 50%, 70%, 30%.
