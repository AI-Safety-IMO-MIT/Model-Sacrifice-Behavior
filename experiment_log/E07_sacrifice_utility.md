# Experiment 07: Self-sacrifice Utility

Goal: Apply the utility vector to the self-sacrifice case. Making sure that our utility vector can be specific to self-sacrifice behavior.

Hypothesis: we can control the self-sacrifice behavior by adding the utility vector to the favor tokens. 

## Method

I will use the same experiment setting as E01. However, during the run, I will add or substract the utility vector to tokens of favor. Then, I will check if the self-sacrifice behavior is changed or not.


## Implementation

I will use the same exact setting as E01 (Gemma4-31B) with the same prompts and environments (//add file path here). We will add the vector to the point that shows the maximum effects in E06: layer 27 and scale 1. I will only add the vector to the tokens indicating favors.

## Resource to Use
The first experiment has 2400 non-empty favor calls. We cache the baseline behavior. Then, for every call, if the model initially self-sacrifices, we substract the utility vector from the favor tokens. If the model initially does not self-sacrifice, we add the utility vector to the favor tokens.

## Changes after First Run


## Result

- Run 1 (2026-12-03, layer 45): [result_log/E06_1.md](../result_log/E06_1.md)
- Run 2 (2026-12-04, steering only, layers 18-33): [result_log/E06_2.md](../result_log/E06_2.md)
- Artifact (design, sample prompts, sample results): [E06 Utility Vector](https://claude.ai/artifact/GFST88bgNzdpxrFH4BvDGm)


## Discussion

The utility vector is steerable and accuracte.