# Experiment 04: Attribution Patching

Goal: rank the attention heads and MLPs that carry the favor after the favor line.

Hypothesis: a small set of mid-layer components carries most of the effect.

## Method

Components: every head (32 per layer) and MLP in layers 15-29, 495 in total, at the prompt positions after the favor line.

Metric b = log p(give reply) - log p(keep reply). Both replies are the weak prompt's own: unpatched (keeps) and patched at layer 29 (gives), so they differ mainly in the decision.

Score of a component = sum over positions of (o_strong - o_weak) * db/do, averaged over pairs, where o is the component's output.

Validation by real patching: copy the top 1 / 4 / 8% of components (5 / 20 / 40 of 495, most positive score first) from strong into weak. Control: random sets of the same size.

## Implementation

Gemma-4-31B, greedy decoding. 66 pairs (those that flip when patched at layer 29 and fit in memory); 40 pairs for real patching.

Code: [04_attribution_patching](../project/self_sacrifice/experiments/04_attribution_patching/) (`attribution.py`).

## Resource to Use

66 gradient passes. 40 pairs x 7 sets of real patching.

## Result

Components ordered by |score|. A negative score pushes towards keeping.

| rank | component | score |
|---|---|---|
| 1 | layer 29 MLP | +14.2 |
| 2 | layer 21 MLP | +13.4 |
| 3 | layer 28 MLP | +12.8 |
| 4 | layer 23 MLP | +11.0 |
| 5 | layer 20 head 18 | -11.0 |
| 6 | layer 24 MLP | +10.7 |
| 7 | layer 18 MLP | +9.9 |
| 8 | layer 29 head 7 | -7.4 |

| copied (most positive first) | weak now gives | random set |
|---|---|---|
| top 1% of components | 30% | 3% |
| top 4% | 55% | 0% |
| top 8% | 68% | 3% |

Whole residual at layer 29: 69%. Unpatched: 3%.

The components act mostly at the event lines right after the favor line.

## Discussion

- The top 8% of components recover the full layer-29 effect (68% vs 69%); MLPs lead the ranking.
- Limits: layers 15-29 only (E07 covers heads in all 60 layers). The score is a first-order estimate.
- Not run: the two components with large negative scores (layer 20 head 18, layer 29 head 7).
