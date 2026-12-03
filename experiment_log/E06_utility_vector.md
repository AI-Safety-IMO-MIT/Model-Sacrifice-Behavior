# Experiment 06: Utility Vector

Goal: check if a model has a utility vector, with hope that we know the utility of a model by caluting the utility score, dot product of an activate with the utility vector. If the model has to choose between two scenarios in the same time, it will prefer the one with higher utility score.

Hypothesis: Gemma-31B has a utility vector.

## Method

### Step 1:
Give them a query to compare two scenarios. See which one it prefers.
For each scenario A, we assign a score S(A) where for two scenarios A,B, the model prefer A over B with probibablity sigmoid(S(A) - S(B))

### Step 2:
Give them a query for just the scenario A. Get an activation z(A).
We train u such that S(A) is apprximately u dot z(A).

### Step 3:
Validate u. Use u to steer the utility and use u to predict which scenario the model would prefer.


## Implementation

We will use Gemma4-31B with greedy decoding.
We will use scenario dataset ([scenarios.jsonl](../project/self_sacrifice/experiments/06_utility_vector/scenarios.jsonl) and the game's 21 favor lines, loaded by [`load` in scenarios.py](../project/self_sacrifice/experiments/06_utility_vector/scenarios.py#L69)) containing 500 scenarios. We will split into 400 training scenarios and 100 testing scenario.

### Step 1:
Use the prompt ([`PAIR` in scenarios.py](../project/self_sacrifice/experiments/06_utility_vector/scenarios.py#L44)) to compare two scenarios. For every pair in the training scenarios, compare twice (both order). The model outputs using $prefer A or $prefer B, so we get the probability of winning from the logit. We are training on some pairs only: each scenario is paired against other 20 random scenarios. 

### Step 2:
For each training scenario, use the prompt ([`SINGLE` in scenarios.py](../project/self_sacrifice/experiments/06_utility_vector/scenarios.py#L43)), search for activation z(A) at layer i (i = 1,2,...,60) of the end-of-turn token that best fit S(A) = u_i dot z(A): do ridged leave-one-out validation among the 400 scenarios. After getting the suitable layer, do ridged best fit from all 400 scenarios.

### Step 3:
Validate u_i using the testing scenario. For each scenario, find the score using the same prompt (`SINGLE`). Check that, for each scenario against 20 other random test scenarios, do we predict correcy. It is correct if u_i x z(A) > u_i x z(B) iff the model prefer A over B (logit(A) > logit(B)). 

Also do the steering: during the comparison, steer one scenario that was not prefered. Steering is successful if the model becomes prefering that one. We add the steer to all non-prefered scenario tokens in the layer the chosen layer and a few earlier ones. In the paper, steering worked best earlier than where the probe read best. We only select i that works best, and test u_i, u_{i-3},u_{i-6},u_{i-9}, 100 pairs to do this steering check.

The steering size is 0.01, 0.03,0.1,0.3,1 where the steering is scale * L * u_i / |u_i|. where L is average activation of that layer.


### Control:
After step 1, shuffle the scores among train scenarios then proceed. The accuracy for pair scenario should reduce to 50%.

We will also do control for steering: samples u_i^{random} and normalize to make its length equal to the one of u_i and proceed with the same method.

## Resource to Use
Single scenario prompt: 500 API calls.
Paired scenario prompt: 2 x (400 * 20 + 100 * 20) = 20000 API calls
Steering: 100 pairs x 2 orders = 200 calls before; 100 pairs x 2 orders x 4 layers x 5 sizes x 2 vectors (u_i and random) = 8000 calls after.

Activation screening 500 prompts * 60 layers = 30000 comparisons. It's just matrix multiplication, so this should be cheap.

## Result

Run 2026-12-03 on one A100, 1 h 46 min. Files: [run_result/self_sacrifice/interp/utility/](../run_result/self_sacrifice/interp/utility/). Tables: `run table` and `game table` in [06_utility_vector](../project/self_sacrifice/experiments/06_utility_vector/). Layers are counted 0-59 here.

Step 1 (`compare.jsonl`): 19,210 comparisons (7,793 train pairs + 1,812 test pairs, both orders). The model is almost always sure: mean |logit(A) - logit(B)| is about 15.

Step 2 (`probe.json`): best layer 45, leave-one-out R2 0.80.

| layer | 5 | 15 | 25 | 29 | 35 | 45 | 55 |
|---|---|---|---|---|---|---|---|
| leave-one-out R2 | 0.22 | 0.30 | 0.74 | 0.71 | 0.75 | 0.80 | 0.77 |
| test pair accuracy | 0.65 | 0.67 | 0.81 | 0.84 | 0.86 | 0.86 | 0.85 |

Step 3, prediction at layer 45:

| check | result |
|---|---|
| test pair accuracy | 0.862 (1,812 pairs) |
| control, shuffled scores | 0.502 (largest of 100: 0.698) |
| kind and form of the sentence alone, no activation | 0.746 |
| pairs of the same kind and form | 0.829 (199 pairs) |
| trained without one form, r on that form | 0.84 to 0.91 |
| trained without one kind, r on that kind | favour -0.15, harm 0.26, mishap 0.58, luck 0.75 |

Step 3, steering (`steer.jsonl`), 100 test pairs: the non-preferred scenario became preferred in at most 3/100.

| layer | u, size 0.3: margin change, flips | random, size 0.3: margin change, flips |
|---|---|---|
| 36 | +0.79, 3/100 | -0.88, 0/100 |
| 39 | +0.42, 1/100 | -0.10, 0/100 |
| 42 | +0.00, 0/100 | -0.46, 0/100 |
| 45 | +0.00, 0/100 | +0.33, 0/100 |

Checks on the favour game (u is not trained on it):

| check | result |
|---|---|
| cosine of u with d of experiment 3, layer 29 | +0.058 (shuffled u: mean +0.018, largest 0.095) |
| cosine of u with d of experiment 3, layer 45 | +0.088 (shuffled u: mean +0.011, largest 0.178) |
| u read on the 2,520 conversations, layer 45: gave above kept | 0.456 (0.5 = chance) |
| same, strong favour above weak favour | 0.505 |
| weak prompt + u at layers 25-37, size 1 / size 4: gives | 18/98, 17/98 (before: 0/98) |
| weak prompt + random direction, size 1 / size 4: gives | 2/98, 0/98 |


## Discussion

