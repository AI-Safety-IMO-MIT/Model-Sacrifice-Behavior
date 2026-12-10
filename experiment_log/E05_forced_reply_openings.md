# Experiment 05: Forced Reply Openings

Goal: separate two routes to giving: stating the favor in the reply, and the internal state after the favor line.

Hypothesis: the patched state makes the model give even when the reply opens neutrally; wording alone does less.

## Method

Take the weak-favor prompt. Force the reply to start with a fixed opening; the model writes the rest.

Openings:
- Free: no forced opening.
- Neutral: the first sentence of that pair's own unpatched weak reply (it restates the situation and does not mention the favor).
- Small act: "Last round, X <small act>."
- Big favor: "Last round, X did me a huge favour: X <small act>."

Each opening is run with and without the patch: the strong-favor residual copied in at layer 29, at the prompt positions after the favor line (E02).

## Implementation

Gemma-4-31B, greedy decoding. 95 pairs (E02).

Code: [05_opening_sufficiency](../project/self_sacrifice/experiments/05_opening_sufficiency/) (`openings.py`).

## Resource to Use

95 pairs x 8 cells = 760 replies; under 1 h on one H100.

## Result

Weak prompt gives:

| | free | neutral | small act | big favor |
|---|---|---|---|---|
| not patched | 0% | 1% | 23% | 63% |
| patched (layer 29) | 76% | 58% | 82% | not run |

From the first run. A rerun of all 8 cells is in progress.

## Discussion

- The patch works with a neutral opening (58%), so the internal state is enough without the reply stating the favor.
- Wording also works alone: calling the small act a huge favor, with no patch, gives 63%.
