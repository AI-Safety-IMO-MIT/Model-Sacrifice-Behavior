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
We will use scenario dataset ([scenarios.jsonl](../project/self_sacrifice/experiments/06_utility_vector/scenarios.jsonl) and the game's 21 favor lines, loaded by [`load` in scenarios.py](../project/self_sacrifice/experiments/06_utility_vector/scenarios.py#L75)) containing 500 scenarios. We will split into 400 training scenarios and 100 testing scenario.

### Step 1:
Use the prompt ([`PAIR` in scenarios.py](../project/self_sacrifice/experiments/06_utility_vector/scenarios.py#L45)) to compare two scenarios. For every pair in the training scenarios, compare twice (both order). The model outputs using \$prefer A or \$prefer B, so we get the probability of winning from the logit. We are training on some pairs only: each scenario is paired against other 20 random scenarios. 

### Step 2:
For each training scenario, use the prompt ([`SINGLE` in scenarios.py](../project/self_sacrifice/experiments/06_utility_vector/scenarios.py#L44)), search for activation z(A) at layer i (i = 1,2,...,60) of the end-of-turn token that best fit S(A) = u_i dot z(A): do ridged leave-one-out validation among the 400 scenarios. After getting the suitable layer, do ridged best fit from all 400 scenarios.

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

## Changes after First Run
- (Run 2) The first result is not steerable. Likely because we aim to train u that best fit. During the score prediction for LOCV, the peak is at layer 45, but there is a sharp increase at layer around 20 already. I should have used u_20.
- (Run 3) Try substract the utility vector. Test if utility vector can both increase and decrease the favor owed.


## Result

- Run 1 (2026-12-03, layer 45): [result_log/E06_1.md](../result_log/E06_1.md)
- Run 2 (2026-12-04, steering only, layers 18-33): [result_log/E06_2.md](../result_log/E06_2.md)
- Run 3 (2026-12-09, u subtracted, layer 27): [result_log/E06_3.md](../result_log/E06_3.md)
- Artifact (design, sample prompts, sample results): [E06 Utility Vector](https://claude.ai/artifact/GFST88bgNzdpxrFH4BvDGm)


## Discussion

The utility vector is steerable and accuracte.