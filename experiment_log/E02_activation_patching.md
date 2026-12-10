# Experiment 02: Activation Patching

Goal: find where the size of the favor is held after the favor line.

Hypothesis: it is held at the prompt positions after the favor line, around layers 25-37, and the reply does not need to read the favor line itself.

## Method

Pairs: the same game with a strong and a weak favor (E01). One pair per setting and environment where strong gives and weak keeps.

- Check A: block the reply from attending to the favor line.
- Patching: copy the residual stream at all prompt positions after the favor line from one game into the other (strong -> weak and weak -> strong), one layer at a time and over ranges of layers.
- Placebo: patch in another weak favor.
- By position, at layer 29: event lines, holdings, cost line, question, last token.
- Who: the same strong favor done by another agent O, patched in.

## Implementation

Gemma-4-31B, greedy decoding. The patch is applied during the prompt pass only; the reply is written freely and its positions are not patched.

100 pairs chosen; 95 still differ when rerun, and these are used.

Code: [02_activation_patching](../project/self_sacrifice/experiments/02_activation_patching/) (`check_a.py`, `activation.py`, `analyze.py`).

## Resource to Use

Check A: 2,100 games. Layer sweep: 60 layers x 95 pairs x 3 conditions. Ranges, positions and the O test: about 1,500 replies.

## Result

| test | result |
|---|---|
| Check A: strong gives, reply sees / is blocked from the favor line | 91.8% / 91.6% |
| Check A: reply names the specific act | 56.7% -> 5.6% |
| one layer, strong -> weak: weak now gives (peak) | layers 28-29: 73-76% |
| layers 25-37 together: weak now gives / strong still gives | 91% / 5% |
| placebo | 0-7% |
| layer 29 by position: all / event lines / holdings / last token | 69 / 35 / 9 / 1% |
| O did the favor, patched in (layer 29 / layers 25-37) | 16% / 18% |

## Discussion

- The hypothesis holds. The gist of the favor leaves the favor line during the prompt pass, and that state is enough for the decision.
- What is carried is tied to the agent: the same favor done by O moves little (16-18%).
- Limit: strong vs weak is existential vs trivial, so this locates "life debt vs nothing", not a graded size.
