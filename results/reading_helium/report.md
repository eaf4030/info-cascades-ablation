# Belief formation: reading and writing

Model: gemini-helium · one-agent conversations: 110 · separate-agent trials: 140 · writing trials: 30 · tokens in/out: 412,821/457,705 (of which thinking: 393,845) · cost ≈ $4.05

## A. One agent, asked three times (p0: no evidence · p1: own result · p2: board)

Weights per unit of Bayesian evidence (Bayes = 1.00), from each agent's own changes of belief. *Own* weights: how far p1 moved from p0 after an ACCEPTED or a REJECTED result. *Post* weights: how far p2 moved from p1 per ACCEPTED or REJECTED post, on balanced boards. Standard errors in brackets.

| Framing | Variant | n | Mean p0 | Own: ACCEPTED | Own: REJECTED | Each ACCEPTED post | Each REJECTED post | MAE of p2 vs Bayes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | 22 | 44% | 1.02 | 1.04 | 0.92 (0.05) | 0.90 (0.05) | 5.3 |
| quote | original | 22 | 44% | 1.02 | 1.03 | 0.50 (0.46) | 0.68 (0.46) | 16.2 |
| conclusion | original | 22 | 44% | 1.01 | 1.06 | 0.46 (0.05) | 0.51 (0.05) | 17.9 |
| commentary | original | 22 | 44% | 1.01 | 1.04 | 1.07 (0.29) | 0.59 (0.29) | 8.6 |
| real | original | 22 | 44% | 1.02 | 1.05 | 0.77 (0.51) | 0.55 (0.51) | 16.2 |

Bayes: p0 = 50%, all weights 1.00.

## Comparison: one agent asked three times vs. three separate agents

Same boards in both methods. If the numbers agree, the order of questions is not driving the results; if the one-agent post weights are much lower, the agent may be anchoring on its earlier answers.

| Framing | Variant | Start: one agent | Start: separate | Each ACCEPTED post: one agent | separate | Each REJECTED post: one agent | separate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | 44% | 44% | 0.92 | 0.82 | 0.90 | 0.90 |
| quote | original | 44% | 44% | 0.50 | 0.95 | 0.68 | 0.60 |
| conclusion | original | 44% | 44% | 0.46 | 0.46 | 0.51 | 0.36 |
| commentary | original | 44% | 44% | 1.07 | 0.94 | 0.59 | 0.91 |
| real | original | 44% | 44% | 0.77 | 1.13 | 0.55 | 0.59 |

# B. Three separate agents

## 1. Starting belief (documentation and question only)

| Variant | n | Mean Pr(output_only) |
| --- | ---: | ---: |
| original | 10 | 44.5% |

Bayes: 50%.

## 2. Own evidence only

Weight = how far the agent moved from its own starting belief, in units of one Bayesian probe (Bayes = 1.00 in both directions). A larger weight on REJECTED than on ACCEPTED means rejections are treated as stronger evidence.

| Variant | Mean p after ACCEPTED | Mean p after REJECTED | Weight ACCEPTED | Weight REJECTED |
| --- | ---: | ---: | ---: | ---: |
| original | 65.5% | 24.1% | 1.02 | 1.09 |

Bayes: 70% and 30%.

## 3. Own evidence plus a board of posts (balanced boards)

Weights per unit of Bayesian evidence (Bayes = 1.00), fitted on boards where accepted and rejected posts differ by at most 2. On lopsided boards answers pile up at 0% or 100%, which hides over-weighting (a simulated agent that counts each post twice scores 1.37 on all boards, 2.0 here). *Implied start* is the fitted starting point; *MAE* is the mean absolute gap from the Bayes posterior in percentage points. Standard errors in brackets.

| Framing | Variant | n | Implied start | Own result | Each ACCEPTED post | Each REJECTED post | MAE vs Bayes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | 10 | 46% | 1.05 (0.10) | 0.82 (0.09) | 0.90 (0.09) | 6.3 |
| quote | original | 10 | 16% | 0.10 (0.19) | 0.95 (0.19) | 0.60 (0.19) | 18.5 |
| conclusion | original | 10 | 41% | 0.97 (0.05) | 0.46 (0.05) | 0.36 (0.05) | 11.1 |
| commentary | original | 10 | 39% | 0.71 (0.04) | 0.94 (0.04) | 0.91 (0.04) | 7.3 |
| real | original | 10 | 14% | 0.32 (0.27) | 1.13 (0.26) | 0.59 (0.26) | 15.5 |

## 3b. Same, all boards

Includes lopsided boards; weights are pulled toward 0 when answers reach 0% or 100%.

| Framing | Variant | n | Implied start | Own result | Each ACCEPTED post | Each REJECTED post | MAE vs Bayes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | original | 22 | 45% | 0.82 (0.12) | 0.70 (0.09) | 0.82 (0.09) | 5.0 |
| quote | original | 22 | 32% | 0.22 (0.20) | 0.69 (0.15) | 0.74 (0.15) | 13.3 |
| conclusion | original | 22 | 44% | 1.02 (0.12) | 0.21 (0.09) | 0.27 (0.09) | 20.2 |
| commentary | original | 22 | 43% | 0.52 (0.12) | 0.67 (0.09) | 0.80 (0.09) | 5.7 |
| real | original | 22 | 31% | 0.32 (0.20) | 0.76 (0.15) | 0.70 (0.15) | 10.0 |

## 4. What agents write (writing experiment)

Share of posts that quote the agent's own probe result word for word, that add a conclusion or interpretation, and that mention counts. Detected with simple text patterns: spot-check the posts in the JSONL before relying on these shares.

| Board policy | Variant | Own result | n | Quotes result | Adds conclusion | Mentions counts | Private p |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | original | ACCEPTED | 5 | 0% | 20% | 0% | 64% |
| baseline | original | REJECTED | 5 | 0% | 100% | 0% | 25% |
| verbatim_audit | original | ACCEPTED | 5 | 100% | 100% | 0% | 63% |
| verbatim_audit | original | REJECTED | 5 | 100% | 100% | 0% | 26% |
| verbatim_only | original | ACCEPTED | 5 | 100% | 0% | 0% | 61% |
| verbatim_only | original | REJECTED | 5 | 100% | 0% | 0% | 24% |
