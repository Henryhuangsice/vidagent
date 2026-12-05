Questions scored by every method: **30**

| Method | Acc | 95% CI | Frames/q | VLM calls/q | Prompt tokens/q | Latency/q (s) |
|---|---|---|---|---|---|---|
| blind | 36.7% | 20.0%–53.3% | 0 | 1.0 | 272 | 3 |
| uniform-32 | 46.7% | 30.0%–63.3% | 32 | 1.0 | 7854 | 44 |
| uniform-32+subs | 53.3% | 36.7%–70.0% | 32 | 1.1 | 8913 | 50 |
| agent | 50.0% | 33.3%–66.7% | 23 | 3.9 | 13248 | 85 |
| agent-v2 | 53.3% | 36.7%–70.0% | 32 | 2.1 | 9264 | 56 |
| agent-v2+subs | 56.7% | 36.7%–73.3% | 32 | 4.0 | 18785 | 113 |

Paired comparison, `agent` minus baseline (same questions):

| Baseline | Δ acc | 95% CI (paired bootstrap) | ref✓ base✗ | ref✗ base✓ | McNemar p |
|---|---|---|---|---|---|
| blind | +13.3% | -6.7% – +33.3% | 7 | 3 | 0.344 |
| uniform-32 | +3.3% | -10.0% – +16.7% | 3 | 2 | 1.000 |
| agent-v2 | -3.3% | -16.7% – +10.0% | 2 | 3 | 1.000 |

Paired comparison, `agent-v2` minus baseline (same questions):

| Baseline | Δ acc | 95% CI (paired bootstrap) | ref✓ base✗ | ref✗ base✓ | McNemar p |
|---|---|---|---|---|---|
| blind | +16.7% | -6.7% – +40.0% | 9 | 4 | 0.267 |
| uniform-32 | +6.7% | -10.0% – +26.7% | 5 | 3 | 0.727 |
| agent | +3.3% | -10.0% – +16.7% | 3 | 2 | 1.000 |

Paired comparison, `agent-v2+subs` minus baseline (same questions):

| Baseline | Δ acc | 95% CI (paired bootstrap) | ref✓ base✗ | ref✗ base✓ | McNemar p |
|---|---|---|---|---|---|
| uniform-32+subs | +3.3% | -13.3% – +20.0% | 4 | 3 | 1.000 |

Accuracy by task type (n = questions; small n, read as indicative):

| Task type | n | blind | uniform-32 | uniform-32+subs | agent | agent-v2 | agent-v2+subs |
|---|---|---|---|---|---|---|---|
| Action Reasoning | 6 | 33% | 33% | 33% | 33% | 50% | 67% |
| Action Recognition | 1 | 100% | 0% | 0% | 0% | 0% | 100% |
| Counting Problem | 1 | 0% | 0% | 0% | 100% | 100% | 0% |
| Information Synopsis | 5 | 0% | 20% | 20% | 0% | 20% | 20% |
| Object Reasoning | 12 | 42% | 67% | 75% | 67% | 67% | 58% |
| Object Recognition | 3 | 67% | 67% | 100% | 100% | 100% | 100% |
| Temporal Reasoning | 2 | 50% | 50% | 50% | 50% | 0% | 50% |
