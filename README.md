# Self-improving coding agent for 3D nucleus instance segmentation (16-824 project)

Frozen **Cellpose-SAM** (Cellpose 4.2, `cpsam`) is run once, plane by plane, on BlastoSPIM 1.0 light-sheet
volumes of preimplantation mouse embryos. Its outputs are cached. Every method then only changes the
*refinement program* `refine_segmentation(image, cache, spacing) -> labels` that turns the cache into 3D instances.
The benchmark protocol (splits, selection rule, validity, freezing, one-shot test run, bootstrap) is ported from
the team's 2D `nucleus_bench` (github.com/Ada4321/nucleus_bench; not vendored here).

## What is compared

| Method | Program | How it is chosen |
|---|---|---|
| A | none: Cellpose-SAM 2.5D output (`programs/A_identity.py`) | fixed |
| B | human pipeline `programs/B_human.py`: re-stitch, merge, tighten by cellprob, filter | 10 fixed configurations on train, one selected on val -> `programs/B_selected.py` |
| C | one-shot agent program (no feedback), one per seed | the first of the seed's 10 independent one-shot calls, used as is |
| C10 | best of the same 10 one-shot programs | selected on val per seed (same candidates count and rule as D) |
| D | agent program revised with train feedback, at most 10 train evaluations per seed | selected on val per seed |
| (E) | optional reference: Cellpose-SAM fine-tuned on N annotated volumes (`src/finetune.py`) | not part of the protocol |

The question of interest is **D vs. C**: does iterative feedback help beyond one-shot generation?
D - C (pre-registered, primary) measures the whole loop: feedback *plus* 10 attempts with val selection.
D - C10 (descriptive) holds the number of attempts and the selection fixed, so it isolates feedback itself;
C10 - C shows how much "try 10 times and keep the best" alone is worth.

## Program interface

```python
def refine_segmentation(image, cache, spacing) -> np.ndarray
    # image   (Z, Y, X) uint16; spacing (dz, dy, dx) um ~ (2.0, 0.416, 0.416)
    # cache   'cellprob' (Z,Y,X) float32, 'dP' (2,Z,Y,X) float32 per-plane flows,
    #         'masks2d' per-plane 2D labels, 'masks_init' Cellpose stitched 3D labels
    # returns (Z, Y, X) integer labels, 0 = background
```

Any post-processing is allowed (re-stitching, merging, splitting, boundary refinement, filtering).
Imports: numpy, scipy, skimage and a few stdlib modules; no file or network access; 180 s of CPU time per volume (single-threaded workers; a CPU-time limit does not depend on machine load, a 900 s wall-clock cap only guards against hangs).

## Splits (embryo-disjoint, `splits.json`, frozen)

The official BlastoSPIM split is by time point and **every embryo appears in train**; consecutive time points
are nearly identical, so we re-split by embryo. No embryo is shared between train, val, test and test_low.
`python src/make_splits.py --check` rebuilds the split from the official zips (seeded, see its docstring) and
verifies that it matches `splits.json`; `--write` is refused once methods are frozen.

| split | source | volumes | role |
|---|---|---|---|
| `train` | official train, 16 embryos (1 volume each, >= 8 nuclei) | 16 | agent feedback (scores + overlays), B's configurations |
| `val` | official val, embryos not in train/test | 11 | selection only (hidden from the agent) |
| `test` | official test_modSNR, embryos not in train | 21 | **primary result** |
| `test_low` | official test_lowSNR, embryos not in train | 33 | secondary result (noisier condition), reported separately |
| `ft` | official train, embryos not in val/test | 18 | annotated pool for the optional method E |

## Protocol (`src/protocol.py`; fixed before any test annotation is read)

- Primary comparison: **D - C on mean per-volume F1@0.5 on `test`**. Everything else (incl. D - C10) is descriptive.
- Metrics: mean per-volume F1@0.5, precision, recall, F1@0.5:0.95, |count error|, runtime; relative to the
  initial masks: nuclei fixed / damaged, merges fixed, spurious predictions removed; error taxonomy.
- Budget: at most 10 train evaluations per run for B, C, D (`protocol.BUDGET`). Every evaluation is appended to
  `results/evaluations.jsonl`.
- Validity: during development a crash / timeout / invalid output on **any** volume makes the candidate INVALID
  (a failed execution); invalid candidates are not evaluated on val and cannot be selected.
- Selection on val: highest mean F1@0.5, ties broken by fewer damaged nuclei, then lower candidate index.
- C: per seed, `protocol.K_ONESHOT = 10` independent one-shot calls, all seeing D's first-round package and no
  feedback; C = the first call's program, C10 = the best of the 10 on val.
- Seeds: C and D use the same number of seeds (`protocol.N_SEEDS = 3`); a multi-seed method scores the
  per-volume mean over its programs.
- Final run: failed volumes fall back to the initial masks and are counted as failures. 95% CIs are percentile
  bootstrap (10000 draws), volumes paired across methods, programs of multi-seed methods resampled.
- `final.py run --final` runs `test` and `test_low` **once**: it refuses unless A, B, C, D are frozen and the
  program hashes, `splits.json`, `backbone.json` and the cache fingerprint are unchanged, and it writes
  `results/final_test.lock`. If it crashes midway, deleting the lock allows a re-run, but report it.
- CLI guards: `evaluator.py --split val` needs `--selection`; test splits need `--final` (use `final.py`).

## Isolation

- Candidate programs: AST filter + Landlock sandbox (`src/sandbox.py`); the annotation is never loaded into the
  worker process.
- Coding agent: each call works on a temporary copy of the workspace mounted at `/tmp/work` inside `bwrap`;
  the project tree, data tree, `/tmp` and Claude Code transcripts/history are masked, `/proc` is private;
  Claude Code `--restricted` confines file tools to the cwd; only `program_XXX.py` is copied back; every tool
  call is logged (`runs/<name>/agent/transcript_XXX.jsonl`) and audited (`log.json` -> `agent.audit`).
  `CELLAGENT_EXTRA_HIDE=dir1:dir2` masks further directories.
- Runs made before this isolation existed (`runs/D_run1`, `runs/D_run2`, `runs_oneshot/`, `runs/B_search_*`,
  `runs/C_bestof10`, `runs/C_single1`) are preliminary; they used the old split names (dev/sel) and the old selection rule.
  A post-hoc check (2026-11-29) found no sign that they used the missing isolation (all 42 candidates pass the
  strict AST check and reproduce their val scores inside the sandbox; no post-write read of any eval/log file).

## Layout

| path | content |
|---|---|
| `src/protocol.py` | splits, budget, selection rule, seeds, bootstrap settings |
| `src/make_splits.py` | rebuild / verify the frozen embryo-disjoint `splits.json` from the official zips |
| `src/data_prep.py` | extract volumes (train zip read remotely with `remotezip`), XY downsample x2 |
| `src/backbone.py` | frozen Cellpose-SAM inference and caching (`backbone.json` records the configuration) |
| `src/metrics.py` | 3D one-to-one matching, F1/AP @ IoU 0.5:0.95, P/R, error taxonomy, `compare` vs initial masks, oracle bounds |
| `src/evaluator.py` | sandboxed execution + scoring of a candidate; validity rule; evaluation log; split guards |
| `src/sandbox.py` | Landlock process sandbox |
| `src/render.py` | XY/XZ/YZ overlays coloured by error type (agent feedback, train only) |
| `src/agent_loop.py` | method D (and the single round of C); coding agent = `claude -p --model sonnet` |
| `src/run_oneshot.py` | methods C and C10: 10 one-shot calls per seed (`runs/C_s*/k00..k09`), summary per seed |
| `src/search_human.py` | method B: 10 fixed configurations, val selection, writes `programs/B_selected.py` |
| `src/final.py` | freeze methods, dry runs on train/val, the single final run on test/test_low |
| `src/headroom.py` | Cellpose baseline + oracle upper bounds (train/val) |
| `src/finetune.py` | optional method E |
| `tests/` | unit tests (`python -m pytest -q tests`) |
| `data/` | symlinks into `/mnt/data/users/xiaolong/16824_blastospim` (raw zips, volumes, caches, models); not tracked |
| `results/` | evaluation log, B selection, dry runs, analyses (not tracked); only `final_*` from the single final run is tracked |

## Run

```bash
conda activate cellagent              # python 3.11, cellpose 4.2.1, torch 2.x, pytest
python -m pytest -q tests
cd src
python backbone.py --split test_low --gpu 1         # cache any split not cached yet
python headroom.py --splits train val
python search_human.py                              # B
python run_oneshot.py --seeds 0 1 2                 # C, C10 -> runs/C_s0..2/summary.json
for s in 0 1 2; do python agent_loop.py --name D_s$s; done   # D -> runs/D_s0..2
python final.py freeze A ../programs/A_identity.py
python final.py freeze B ../programs/B_selected.py
python final.py freeze C   <C_single.program of runs/C_s0..2/summary.json>
python final.py freeze C10 <C10_bestof.program of runs/C_s0..2/summary.json>
python final.py freeze D <selected_program of runs/D_s0..2/summary.json>
python final.py run --split val                     # dry run, repeatable
python final.py run --final                         # test + test_low, ONCE
```
