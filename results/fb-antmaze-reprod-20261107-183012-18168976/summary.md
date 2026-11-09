# FB AntMaze reproduction results

Final evaluation results at 1,000,000 training steps for the four `(lr_b, ortho_coef)` configurations. Each configuration has five seeds (3917, 3502, 8948, 9460, 4729). Values are mean ± sample standard deviation across seeds (`n = 5`), in success-rate percentage points.

The **AntMaze medium-navigate average** is computed by averaging the five logged task success rates (`task1`–`task5`) within each seed, then computing mean ± standard deviation across seeds. The task columns show the corresponding per-task aggregates.

| `lr_b` | `ortho_coef` | AntMaze medium-navigate average | Task 1 | Task 2 | Task 3 | Task 4 | Task 5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 | 100 | 84.0 ± 16.7 | 60.0 ± 54.8 | 100.0 ± 0.0 | 80.0 ± 44.7 | 80.0 ± 44.7 | 100.0 ± 0.0 |
| 1e-4 | 1000 | 76.0 ± 21.9 | 80.0 ± 44.7 | 80.0 ± 44.7 | 60.0 ± 54.8 | 60.0 ± 54.8 | 100.0 ± 0.0 |
| 1e-5 | 100 | 64.0 ± 16.7 | 60.0 ± 54.8 | 80.0 ± 44.7 | 20.0 ± 44.7 | 60.0 ± 54.8 | 100.0 ± 0.0 |
| 1e-5 | 1000 | 64.0 ± 16.7 | 40.0 ± 54.8 | 100.0 ± 0.0 | 20.0 ± 44.7 | 60.0 ± 54.8 | 100.0 ± 0.0 |
| **Paper: FB, OGBench proprioception, antmaze-mn (Table 1)** | — | **73.0 ± 2.72 SE** | — | — | — | — | — |

The paper reference is the FB value for AntMaze medium-navigate under OGBench proprioception in [Table 1](https://arxiv.org/html/2510.00739v1). It reports mean ± standard error across 10 seeds; our rows report standard deviation across five seeds, so the uncertainty values are not directly comparable. The five task columns are the tasks emitted by this run's final AntMaze medium-navigate evaluation.
