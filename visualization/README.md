# Presentation figures

Scripts that draw every figure in the 5-minute project talk. All numbers are read from the project's
result files (nothing is typed in by hand); figures go to `figures/`.

```bash
conda activate cellagent
cd visualization
python make_all.py            # all figures (~1 min the first time; program outputs are cached in cache/)
```

| script | figure | data it reads |
|---|---|---|
| `plot_task.py` | `fig_task.png` – three train embryos (8 / 16 / 61 nuclei), GT filled | train volumes |
| `plot_pipeline.py` | `fig_pipeline.png` – method flowchart with real thumbnails | train volume F33_071; runs frozen A and D |
| `plot_agent_round.py` | `fig_agent_round.png` – one real agent round (F1 0.12 → 1.00) with the agent's own diagnosis | `runs/D_s0/workspace/program_00{1,2}.py` on train F33_071 |
| `plot_main_results.py` | `fig_main_results.png` – F1@0.5 with 95% CI, test & test_low | `results/final_test*.json` |
| `plot_iteration.py` | `fig_iteration.png` – D's train/val per round vs. 10 one-shot programs | `runs/D_s0/eval/*.json`, `runs/{C,D}_s0/summary.json` |
| `plot_error_types.py` | `fig_error_types.png` – error counts by type on test (backup slide) | final rows of `results/evaluations.jsonl` |
| `plot_qualitative.py [VOL] [SPLIT]` | `fig_qualitative_<VOL>.png`, `fig_problem_<VOL>.png` – XY/XZ overlays | re-runs `programs/frozen/{A,C,D}_s0.py` on one test volume via the sandboxed evaluator (allowed only after `results/final_test.lock`); predictions cached in `cache/` |

`seg_utils.py` loads volumes, runs programs in the sandbox (cached) and draws outlines. `style.py` holds the shared palette: D (ours) blue, C (one-shot) orange, baselines A/B gray.

Note: the default qualitative volume, F41_056, is one where D does much better than C (0.97 vs 0.60).
It is an illustration, not a typical case: on test, D beats C on 11 of 21 volumes and loses on 7.
