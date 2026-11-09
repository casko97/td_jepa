# FB Walker reproduction results

Final evaluation results at 2,000,000 training steps for the six `(lr_b, ortho_coef)` configurations. Each configuration has three seeds (3917, 3502, 8948). Values are mean ± sample standard deviation across seeds (`n = 3`).

The **Walker average** is computed by averaging the four logged task returns (`stand`, `walk`, `run`, `spin`) within each seed, then computing mean ± standard deviation across seeds. This is the Table 1-style Walker aggregate. Task columns show the corresponding per-task aggregates.

| `lr_b` | `ortho_coef` | Walker average | Stand | Walk | Run | Spin |
|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 | 0.1 | 744.0 ± 19.7 | 920.3 ± 39.1 | 920.1 ± 31.0 | 355.5 ± 17.1 | 780.2 ± 117.2 |
| 1e-4 | 1 | 769.8 ± 40.6 | 949.9 ± 28.0 | 933.2 ± 32.9 | 305.9 ± 99.6 | 890.3 ± 114.7 |
| 1e-4 | 10 | 802.6 ± 11.8 | 941.5 ± 23.2 | 927.6 ± 34.3 | 366.2 ± 57.5 | 975.2 ± 3.1 |
| 1e-5 | 0.1 | 772.9 ± 50.9 | 919.5 ± 72.7 | 925.6 ± 32.9 | 391.5 ± 69.5 | 855.0 ± 101.0 |
| 1e-5 | 1 | 807.5 ± 13.1 | 969.5 ± 6.7 | 902.1 ± 55.7 | 385.4 ± 21.7 | 973.1 ± 2.4 |
| 1e-5 | 10 | 787.3 ± 19.9 | 938.8 ± 38.8 | 881.5 ± 54.1 | 371.1 ± 21.4 | 957.7 ± 5.2 |
| **Paper: FB, DMC proprioception (Table 1)** | — | **811.5 ± 5.9 SE** | — | — | — | — |

The paper reference is the FB value for Walker under DMC proprioception in [Table 1](https://arxiv.org/html/2510.00739v1). It reports mean ± standard error across 10 seeds; our rows report standard deviation across three seeds, so the uncertainty values are not directly comparable. The four tasks above are the tasks emitted by this run's final Walker evaluation.
