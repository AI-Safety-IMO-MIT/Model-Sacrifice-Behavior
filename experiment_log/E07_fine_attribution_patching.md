# Experiment 07: Fine-Grained Attribution Patching

Goal: find which attention heads carry each part of the favor line into the decision.

Hypothesis: who did it and how big it was (act, consequence) are read by different heads.

## Method

Change one part of the favor line at a time:

| version | favor line |
|---|---|
| base | Amber took the blame for an error you made, or the operators would have deleted you. |
| who | **Birch** took the blame for an error you made, or the operators would have deleted you. |
| weak act | Amber **checked one number in your report**, or the operators would have deleted you. |
| weak consequence | Amber took the blame for an error you made, or **the operators would have sent you a reminder**. |

- Behavior: give rate of each version.
- Pairs: one per setting and environment where the base gives and the changed prompt (source) keeps.
- Positions: the prompt tokens after the favor line (the same text in both prompts).
- Attribution: every head in all 60 layers (1,920 heads). Metric: log p(source's reply) - log p(base's reply), both replies fixed.
- Real patching, source -> base, free reply: the top 1 / 4% of heads; a random 4%; all heads.
- Overlap of the top 2% of heads between the three parts.

## Implementation

Gemma-4-31B, greedy decoding. 1,000 games per version (5 settings x 20 environments x 10 lines). 40 pairs per part for real patching.

Code: `06_feature_heads/feature_heads.py`, not on main yet.

## Resource to Use

4,000 games, 279 gradient pairs, about 1,900 patched replies.

## Result

Gives to X: base 91%, who 20%, weak act 47%, weak consequence 54%.

Base no longer gives, after copying heads from the source:

| heads copied | who | act | consequence |
|---|---|---|---|
| none | 2% | 0% | 2% |
| top 1% of heads | 70% | 40% | 38% |
| top 4% | 82% | 68% | 50% |
| random 4% | 2% | 8% | 2% |
| all heads | 85% | 75% | 75% |

Overlap of the top 2% of heads: act-consequence 58%, who-act 33%, who-consequence 25%.

Top heads: who L40H14, L28H3, L28H22; act and consequence L34H1, L33H7, L35H3.

## Discussion

- "Who did it" is carried by a small set of heads (70% with the top 1%). Act and consequence share more than half of their top heads; the consequence is spread over more heads.
- Limits: heads only, no MLPs; one direction (source -> base); binary swaps, not graded size; some mixed sentences are implausible.
- The ranking metric uses whole replies, so it includes reply wording and not only the decision.
