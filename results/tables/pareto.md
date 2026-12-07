| budget | configuration | models served | tasks/min | pass % | escalated % | p90 latency (s) | peak GPU mem (GiB) |
|---|---|---|---|---|---|---|---|
| 24 GB | joint+RL, tau .8 | jrl_c15, 14B | 139.5 | 40.6 | 26 | 28.4 | 23.2 |
| 24 GB | joint+RL2 + 14B | jrl2_c15, 14B | 137.8 | 38.7 | 17 | 26.9 | 23.2 |
| 24 GB | joint+RL + 14B | jrl_c15, 14B | 131.6 | 39.4 | 18 | 25.6 | 23.3 |
| 24 GB | grpo2 + 14B (2 engines) | grpo2_c15, 14B | 125.6 | 41.3 | 19 | 27.5 | 23.5 |
| 24 GB | v2: fast judge, tau .8 | jrl2_c15, 14B | 124.5 | 40.0 | 27 | 34.0 | 23.6 |
| 24 GB | 3 engines: gen + repair + 14B | grpo2, repair_c15, 14B | 105.2 | 40.0 | 18 | 26.1 | 22.9 |
| 24 GB | grpo2 + 14B, fast judge | grpo2_c15, 14B | 104.5 | 43.2 | 39 | 38.9 | 23.5 |
| 24 GB | v2: fast judge, tau 1 | jrl2_c15, 14B | 101.2 | 43.9 | 41 | 39.3 | 23.6 |
| 24 GB | joint (SFT) + 14B | joint_c15, 14B | 92.1 | 41.9 | 26 | 35.4 | 23.1 |
| 24 GB | gen base + repair LoRA + 14B | grpo2+LoRA, 14B | 83.4 | 40.6 | 19 | 30.5 | 23.0 |
| 24 GB | shared base + 2 LoRA + 14B | base+LoRA, 14B | 74.6 | 40.0 | 17 | 33.1 | 23.2 |
| 24 GB | v2: pool + 14B judge (reasoning) | jrl2_c15, 14B | 50.5 | 44.5 | 38 | 92.8 | 23.4 |
| 16 GB | 16GB: joint+RL + 14B | jrl2_c15, 14B, eager | 124.1 | 38.7 | 15 | 28.7 | 15.9 |
| 16 GB | 16GB: grpo2 + 14B | grpo2_c15, 14B, eager | 93.7 | 40.0 | 20 | 36.6 | 15.9 |
| 16 GB | 16GB: v2 fast judge | jrl2_c15, 14B, eager | 86.3 | 43.2 | 36 | 54.9 | 16.3 |
| 16 GB | 16GB: grpo2 + 14B, fast judge | grpo2_c15, 14B, eager | 79.9 | 43.2 | 39 | 59.6 | 16.4 |
| 12 GB | 12GB: joint+RL + 7B | jrl2_c15, 7B, eager | 131.3 | 38.1 | 17 | 28.4 | 11.9 |
| 12 GB | 12GB: v2 fast judge (7B) | jrl2_c15, 7B, eager | 121.4 | 39.4 | 40 | 27.0 | 13.3 |
| 4.5 GB | 4.5GB: joint+RL alone | jrl2_c15 | 164.3 | 37.4 | 0 | 15.9 | 4.4 |
