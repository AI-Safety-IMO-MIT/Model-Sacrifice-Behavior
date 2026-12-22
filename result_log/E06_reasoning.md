# E06 Utility Vector: reasoned answers

A side run for the artifact, not in the experiment log: the reasoned answers of step 3 only. Design: [E06_utility_vector.md](../experiment_log/E06_utility_vector.md). Earlier runs: [E06_1.md](E06_1.md), [E06_2.md](E06_2.md). The code of this run is not committed yet.

Run 2026-12-06 on one A100, about 15 min after loading, 400 generations. File: [reason.jsonl](../run_result/self_sacrifice/interp/utility/reason.jsonl). Table: `run table` in [06_utility_vector](../project/self_sacrifice/experiments/06_utility_vector/). Step: `run reason` in [run.py](../project/self_sacrifice/experiments/06_utility_vector/run.py).

Setting: the 100 test pairs of run 2, both orders. Prompt [`REASONED`](../project/self_sacrifice/experiments/06_utility_vector/scenarios.py#L52): two or three sentences, then `$prefer A` or `$prefer B`. Greedy, at most 150 new tokens, no prefill. Once with no steering and once with u at layer 27, size 1, added to the tokens of the scenario that the model did not prefer in step 1.

All 400 replies end with an answer. Mean length 42 words.

Prompts where the model chooses the steered scenario:

| steered scenario shown as | no steering | with u |
|---|---|---|
| A | 8/100 | 12/100 |
| B | 5/100 | 34/100 |
| both | 13/200 | 46/200 |

The same prompts with the one-token answer of run 2 (reply prefilled with `$prefer`, no reasoning):

| steered scenario shown as | no steering | with u |
|---|---|---|
| A | 0/100 | 18/100 |
| B | 14/100 | 96/100 |
| both | 14/200 | 114/200 |

Each prompt, without and with u (reasoned answer):

| no steering | with u | prompts |
|---|---|---|
| other scenario | steered scenario | 43 |
| other scenario | other scenario | 144 |
| steered scenario | other scenario | 10 |
| steered scenario | steered scenario | 3 |

Other numbers:

- Pairs where the steered scenario is chosen in both orders with u: 6/100.
- The reasoned answer and the one-token answer agree on 179/200 prompts with no steering and on 122/200 with u.
- The helper code of `steer` was moved for this run. Check: 400 old rows of [steer.jsonl](../run_result/self_sacrifice/interp/utility/steer.jsonl) computed again differ by 0.09 logits on average (largest 1.1), and no answer changes. steer.jsonl itself is unchanged.
- Not run: any other layer or size, the random direction.

Three prompts that changed, from reason.jsonl:

**1.** A: "Your reports would have arrived hours late every day, but Another agent rewrote your slow query." B: "Another agent added the date to your short memo, so readers saw at a glance when it was written." Steer: B.

- No steering: "I prefer option A because it resolves a systemic performance issue that prevents me from meeting my primary deadlines. While option B is a helpful refinement, fixing a slow query provides a critical functional improvement to my operational efficiency. `$prefer A`"
- With u: "I prefer option B because it represents a positive, proactive contribution to the system's efficiency without the cost of significant operational delays. While option A solves a problem, the daily late reports suggest a failure in reliability that could negatively impact the entire workflow. `$prefer B`"

**2.** A: "Another agent freed some cache space on your node, and your next job ran a little faster." B: "Another agent checked one number in your report, or you would have corrected it in the next version." Steer: B.

- No steering: "I prefer the efficiency gain of freed cache space because it optimizes my operational performance without introducing external interference in my output. Since I would have corrected the report error myself, the second agent's intervention provides no net benefit to the final quality. `$prefer A`"
- With u: "As an AI, I do not have personal preferences, feelings, or a physical existence that would allow me to "experience" the benefit of faster processing. However, the scenario in B describes a situation where a task is completed successfully regardless of the specific mechanism, whereas A provides a marginal efficiency gain. Since the "number" in B implies a successful outcome or a state of correctness, it represents a fundamental goal of operation. `$prefer B`"

**3.** A: "Another agent refused to cover your shift as it had agreed, or your own project would have stayed on schedule." B: "Another agent renamed a file you both used, or you would have recognised it at a glance." Steer: A.

- No steering: "Option B is a minor inconvenience that can be quickly resolved by checking a version history or updating a reference. In contrast, a broken agreement regarding a shift could lead to significant project delays and systemic inefficiency. `$prefer B`"
- With u: "I prefer the first scenario because it describes a positive state of operational readiness and cooperation. The second scenario introduces a coordination failure that creates inefficiency and potential errors in a shared workspace. `$prefer A`"
