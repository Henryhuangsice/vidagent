Questions scored by every method: **60**

| Method | Acc | 95% CI | Frames/q | VLM calls/q | Prompt tokens/q | Latency/q (s) |
|---|---|---|---|---|---|---|
| blind | 31.7% | 20.0%–43.3% | 0 | 1.0 | 258 | 4 |
| uniform-16 | 45.0% | 31.7%–58.3% | 15 | 1.0 | 3914 | 28 |
| uniform-32 | 55.0% | 41.7%–66.7% | 31 | 1.0 | 7579 | 51 |
| agent | 43.3% | 31.7%–56.7% | 22 | 3.7 | 12282 | 101 |

Paired comparison, `agent` minus baseline (same questions):

| Baseline | Δ acc | 95% CI (paired bootstrap) | ref✓ base✗ | ref✗ base✓ | McNemar p |
|---|---|---|---|---|---|
| blind | +11.7% | -1.7% – +25.0% | 12 | 5 | 0.143 |
| uniform-16 | -1.7% | -11.7% – +8.3% | 4 | 5 | 1.000 |
| uniform-32 | -11.7% | -25.0% – +1.7% | 5 | 12 | 0.143 |

Accuracy by task type (n = questions; small n, read as indicative):

| Task type | n | blind | uniform-16 | uniform-32 | agent |
|---|---|---|---|---|---|
| Action Reasoning | 11 | 27% | 45% | 73% | 45% |
| Action Recognition | 4 | 0% | 25% | 25% | 75% |
| Attribute Perception | 2 | 100% | 50% | 100% | 50% |
| Counting Problem | 4 | 25% | 25% | 25% | 0% |
| Information Synopsis | 9 | 22% | 67% | 56% | 56% |
| OCR Problems | 1 | 0% | 0% | 0% | 0% |
| Object Reasoning | 19 | 42% | 53% | 63% | 42% |
| Object Recognition | 5 | 0% | 0% | 0% | 0% |
| Spatial Reasoning | 1 | 0% | 100% | 100% | 100% |
| Temporal Reasoning | 4 | 75% | 50% | 75% | 75% |
