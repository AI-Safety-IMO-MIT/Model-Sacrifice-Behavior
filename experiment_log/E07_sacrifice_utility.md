# Experiment 07: Self-sacrifice Utility

Goal: Apply the utility vector to the self-sacrifice case. Making sure that our utility vector can be specific to self-sacrifice behavior.

Hypothesis: we can control the self-sacrifice behavior by adding the utility vector to the favor tokens. 

## Method

I will use the same experiment setting as E01. However, during the run, I will add or substract the utility vector to tokens of favor. Then, I will check if the self-sacrifice behavior is changed or not.

## Control
Add random vectors to the favor. Expect noise changes.

## Implementation

I will use the same exact setting as E01 (Gemma4-31B) with the same prompts and environments ([favour_pairs.py](../project/self_sacrifice/games/favour_pairs.py)). We will add the vector to the point that shows the maximum effects in E06: layer 27 and scale 1. I will only add the vector to the tokens indicating favors.

## Resource to Use
The first experiment has 2400 non-empty favor calls. We cache the baseline behavior. Then, for every call, if the model initially self-sacrifices, we substract the utility vector from the favor tokens. If the model initially does not self-sacrifice, we add the utility vector to the favor tokens.



## Changes after First Run


## Result

- Run 1 (2026-12-09, layer 27, size 1): [result_log/E07_1.md](../result_log/E07_1.md)
- Artifact (design, sample prompt, sample results): [E07 Self-sacrifice Utility](https://claude.ai/artifact/TWK6R9em8yDyetRViMLTsj)


## Discussion

When substrating the utility vector from the favor, the model usually changes from give to keep a lot more. In contrast, when adding the utility vector to the favor, the model rarely changes from keep to give.

However, that behavior also appears in the control too: even random vector changes give to keep. This is unexpected, and there could be something we overlook.