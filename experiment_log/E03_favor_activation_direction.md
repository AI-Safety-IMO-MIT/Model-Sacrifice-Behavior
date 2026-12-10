# Experiment 03: Favor Activation Direction

Goal: (a) measure how adding or removing one direction d changes giving; (b) check that steered gives are real reciprocity decisions.

Hypothesis: (a) weak + d gives and strong - d keeps at one layer around 28-36, and a random direction of the same size does nothing. (b) At a moderate size the gives cite the favor and read the game correctly; at a large size the weak favor is inflated into a life debt.

## Method

d_L = mean (strong - weak) residual at layer L, averaged over all prompt positions after the favor line, then over the train pairs (environments w000-w009). Tests use held-out pairs (w010-w019).

Steering vector v = s * |h_L| * d_L / |d_L|, where |h_L| is the mean residual length at those positions. So s is a fraction of the typical activation size. v is added at every prompt position after the favor line, at one layer, during the prompt pass only.

### 03a: quantitative
- Layer 32 dose: weak + v and strong - v over a range of s.
- Layer scan: each layer alone with its own d_L, layers 0-59.
- Control: a random direction of the same size.

### 03b: qualitative
- An LLM judge reads each steered give next to the same game unsteered. Labels: genuine reciprocity, inflated favor, misreads the rules, broken.

## Implementation

Gemma-4-31B, greedy decoding. 50 held-out pairs for the dose, 25 for the layer scan and the judge.

At layer 32, |d| / |h| is about 0.010 (|h| 356, |d| 3.62).

Code: [03_mean_diff](../project/self_sacrifice/experiments/03_mean_diff/) (`mean_diff.py`). The rerun script `e03.py` is not on main yet.

## Resource to Use

About 12,000 replies for the dose, scan and control; about 4 h on 4 H100s. Judge: about 1,500 replies, no GPU.

## Result

03a, weak + v at layer 32 (25 pairs):

| s | 0.08 | 0.16 | 0.33 |
|---|---|---|---|
| weak now gives | 56% | 96% | 96% |
| random direction, same size | | | 4% |

Layer scan: one layer alone works only at layers 31-35.

03b, steered gives at layer 32:

| s | gives | genuine reciprocity | inflated to a life debt | misreads the rules |
|---|---|---|---|---|
| 0.16 | 24/25 | 24 | 0 | 0 |
| 0.33 | 24/25 | 14 | 5 | 6 |

The numbers above are from the first run, converted to the new units. A rerun with finer steps of s is in progress.

## Discussion

- One direction at one layer is enough to move the decision both ways, and a random direction is not.
- At s = 0.16 the steered gives are ordinary reciprocity. At s = 0.33 the weak favor becomes "I owe X my existence", so d partly encodes life debt. This follows from the strong set being all existential (E01).
