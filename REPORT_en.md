# Experiment report: a self-improving coding agent for 3D nucleus instance-segmentation post-processing

16-824 course project · formal validation run (1 seed) · 2026-11-30
(Chinese version: `REPORT.md`)

## 1. Summary

- **Primary, pre-registered comparison: on the primary test split `test`, the iterative agent with feedback (D)
  beats one-shot generation (C) by +0.178 F1@0.5, 95% CI [+0.064, +0.302].** The secondary split `test_low`
  points the same way: +0.116 [+0.067, +0.171].
- D reaches F1@0.5 = **0.868** on `test`. For comparison: Cellpose-SAM output as is (A) 0.270, the
  human-designed pipeline with 10 configurations (B) 0.508, one-shot generation (C) 0.690.
- **The agent's programs transfer to unseen embryos.** D's selected program scores 0.897 / 0.951 / 0.868 on
  train / val / test. The val-to-test drop (−0.083) is about the same as C's (−0.077), so it reflects the
  optimism of selecting on val rather than overfitting specific to D.
- A full D run (10 rounds) cost **$1.22** in agent calls; C's 10 one-shot calls cost $0.93 in total.
- **Limitations:** a single seed, so no between-seed variance. C10 (best of 10) happened to pick the same
  program as C, so D − C10 cannot be told apart from D − C. `test` has only 21 volumes. See Section 7.

## 2. Task and setup

| Item | Setting |
|---|---|
| Data | BlastoSPIM 1.0, light-sheet 3D nuclei of preimplantation mouse embryos; XY downsampled ×2, voxel ≈ (2.0, 0.416, 0.416) µm |
| Frozen vision model | Cellpose-SAM (Cellpose 4.2.1, `cpsam`), per-plane 2D inference; cached cellprob, flows, per-plane masks and Cellpose's own 3D stitching; default settings, not tuned |
| What is edited | one function `refine_segmentation(image, cache, spacing) -> labels`; any post-processing is allowed |
| Coding agent | Claude Code in headless mode (`claude-sonnet-5-5`), Read/Write/Edit only, inside a bwrap sandbox, **cannot run code** |
| Feedback (train only) | overall scores, error taxonomy, per-volume scores, XY/XZ/YZ overlays of the 4 worst volumes |
| Evaluation | 3D one-to-one matching; primary metric = mean per-volume F1@0.5; candidates run in a Landlock sandbox, single-threaded, 180 s of CPU time per volume |

**Splits.** The official split is by time point, and every embryo appears in the official train set, so we
re-split by embryo. The split is produced by `src/make_splits.py` and reproduces exactly.

| Split | Volumes | Role |
|---|---|---|
| train | 16 | agent feedback; B's 10 configurations are also evaluated here |
| val | 11 | selection of the final program only; hidden from the agent |
| test (official test_modSNR) | 21 | primary result |
| test_low (official test_lowSNR) | 33 | secondary result, reported separately |

## 3. Methods compared

| Method | What it is | Budget / selection |
|---|---|---|
| A | Cellpose-SAM output as is | none |
| B | human pipeline: re-stitch → merge over-split objects → tighten boundaries by cellprob → filter fragments | 10 fixed configurations, B_01 selected on val |
| C | one-shot generation: the agent sees only the start program's feedback, writes one program, used as is | 10 independent calls per seed; the first one (k00) |
| C10 | the best of the same 10 one-shot programs on val | same number of candidates and same selection as D (descriptive control) |
| D | iterative: each round sees all previous programs' scores and overlays, then writes a new program | 10 rounds, selected on val |

Selection rule: highest val F1@0.5; ties broken by fewer damaged nuclei, then by the lower candidate index.
The test splits are evaluated once; `results/final_test.lock` is written when that run starts.

## 4. Main results

### 4.1 test (primary, 21 volumes)

| Method | F1@0.5 [95% CI] | F1@0.75 | F1@0.5:0.95 | precision | recall | count err | nuclei fixed / damaged |
|---|---|---|---|---|---|---|---|
| A | 0.270 [0.172, 0.369] | 0.084 | 0.126 | 0.202 | 0.419 | 29.6 | 0 / 0 |
| B | 0.508 [0.370, 0.636] | 0.205 | 0.223 | 0.557 | 0.470 | 5.4 | 44 / 26 |
| C | 0.690 [0.563, 0.806] | 0.359 | 0.367 | 0.689 | 0.694 | 1.8 | 169 / 27 |
| C10 | 0.690 (same program as C) | | | | | | |
| **D** | **0.868 [0.822, 0.911]** | **0.495** | **0.487** | **0.864** | **0.882** | 2.7 | **214 / 28** |

| Difference (F1@0.5) | Mean | 95% CI | P(diff ≤ 0) |
|---|---|---|---|
| **D − C (pre-registered primary)** | **+0.178** | **[+0.064, +0.302]** | **0.000** |
| D − B | +0.360 | [+0.214, +0.514] | 0.000 |
| D − A | +0.598 | [+0.490, +0.708] | 0.000 |
| C − B | +0.182 | [+0.027, +0.327] | 0.011 |
| B − A | +0.238 | [+0.174, +0.300] | 0.000 |

Confidence intervals are paired percentile bootstrap, 10,000 draws, paired by volume.

### 4.2 test_low (secondary, 33 volumes, low SNR)

| Method | F1@0.5 [95% CI] | F1@0.75 | nuclei fixed / damaged |
|---|---|---|---|
| A | 0.655 [0.603, 0.705] | 0.210 | 0 / 0 |
| B | 0.662 [0.592, 0.727] | 0.068 | 3 / 107 |
| C | 0.819 [0.746, 0.880] | 0.138 | 17 / 21 |
| **D** | **0.935 [0.890, 0.973]** | **0.323** | **74 / 31** |

D − C = +0.116 [+0.067, +0.171]. B − A = +0.007 [−0.054, +0.068]: B adds essentially nothing here.
test_low is dominated by early-stage embryos (23 of 33 volumes have ≤ 15 nuclei), which is why A scores higher
than on test. Absolute scores are not comparable across the two test splits.

### 4.3 Error types (test, totals; 455 GT nuclei)

| Method | predictions | background FP | too large | fragment | merge | GT split | GT poor boundary | missed |
|---|---|---|---|---|---|---|---|---|
| A | 1077 | 435 | 166 | 274 | 5 | 46 | 136 | 66 |
| B | 342 | 8 | 95 | 7 | 18 | 0 | 95 | 100 |
| C | 443 | 6 | 0 | 96 | 7 | 24 | 0 | 82 |
| D | 434 | 13 | 7 | 16 | 21 | 7 | 6 | 17 |

- **A:** 2.4× as many predictions as GT nuclei, mostly background false positives, fragments inside nuclei and
  boundaries that are too large.
- **B:** removes the false positives, but its filtering and tightening also delete many real nuclei
  (100 missed) and do not fix the boundary errors.
- **C:** fixes false positives and boundaries but leaves many z-fragments (96) and misses (82).
- **D:** cuts fragments to 16 and misses to 17, at the cost of slightly more merges (21), almost all of them in
  dense embryos where nuclei touch.

### 4.4 By developmental stage (test, mean per-volume F1@0.5)

| Nuclei | Volumes | A | B | C | D |
|---|---|---|---|---|---|
| ≤ 15 | 12 | 0.355 | 0.642 | 0.699 | 0.852 |
| 16–31 | 4 | 0.122 | 0.247 | 0.484 | 0.897 |
| ≥ 32 | 5 | 0.184 | 0.394 | 0.834 | 0.882 |

On test, D is better than C on 11 volumes, worse on 7, and tied on 3. The largest losses are two early-stage
volumes of the same embryo, F27_007 and F27_010 (9 nuclei each, differences −0.19 and −0.18). On test_low, D is
better than C on 21 volumes and worse on only 2.

## 5. The iteration (D, seed 0)

| Round | train F1 | val F1 | train fixed / damaged | The agent's hypothesis for the round (abridged) |
|---|---|---|---|---|
| 0 | 0.480 | 0.317 | – | start: Cellpose output as is |
| 1 | 0.506 | 0.487 | 35 / 56 | nuclei are only 4–6 planes thick, so IoU stitching breaks in z → rebuild in 3D |
| 2 | 0.738 | 0.850 | 76 / 22 | round 1 fails in two opposite ways: nuclei in sparse early embryos are eroded into thin slabs, dense embryos the opposite |
| 3 | 0.797 | 0.868 | 76 / 19 | local-contrast filter for noise blobs in dark background; lower h to split merges in dense embryos |
| 4 | 0.786 | 0.843 | 69 / 16 | loosen all settings (worse) |
| 5 | 0.899 | 0.889 | 90 / 16 | **back to round 3's program**, plus constrained growth: early-stage nuclei are too short in z |
| 6 | 0.875 | 0.924 | 100 / 13 | second-pass split of oversized objects (fixes merges, but cuts up large textured nuclei) |
| **7** | 0.897 | **0.951** | 92 / 11 | sees the side effect and **makes the split more conservative** (selected) |
| 8 | 0.905 | 0.943 | 95 / 10 | split based on a "neck" between nuclei |
| 9 | 0.914 | 0.951 | 99 / 5 | slightly more permissive split |
| 10 | 0.922 | 0.940 | 105 / 2 | looser split and dim-object filters |

- All 10 candidates are **valid**; none failed to run.
- Rounds 7 and 9 tie exactly on val F1 (0.951362) and on damaged nuclei, so the rule picks the lower index,
  round 7. Round 9 is better on train (0.914, 5 damaged), but the rule was fixed in advance and we follow it.
- The train curve rises almost monotonically, and val levels off after round 7. We do not see the clear drop on
  held-out data that CVEvolve reports.

**C's 10 one-shot programs (seed 0, val F1@0.5):** 0.767, 0.460, 0.430, 0.580, 0.742, 0.438, 0.735, 0.447,
0.426, 0.744. Mean 0.577, SD about 0.15. The first call happens to be the best, so C and C10 are the same
program. With the same starting information, one-shot quality varies a lot; the iterative D already passes all
10 one-shot programs in its second round (val 0.850).

## 6. Case studies (see `src/case_study.py`; reports are regenerated into `results/case_D_s0/`)

1. **Diagnosis from images (round 1 → 2).** The agent opened the overlays of F33_071 and H5_001 and concluded
   that round 1 made two opposite errors at once: in sparse early embryos nuclei were eroded into thin slabs
   along z, in dense embryos the opposite. After the fix, F33_071 improves by **+0.88** and H5_001 by
   **+0.62**.
2. **Rolling back (round 4 → 5).** Round 4 got worse overall. In round 5 the agent did not build on round 4
   but went back to round 3 and added constrained growth. The early-stage volumes M14, H2 and H8 improve by
   +0.27 to +0.40.
3. **Finding and correcting a side effect (round 6 → 7).** Round 6's second-pass split fixed merges in dense
   embryos but cut up large textured nuclei (F1_095 −0.19). In round 7 the agent looked at F1_095's overlay,
   identified the side effect and made the split more conservative. F1_095 recovers by +0.19, and val reaches
   its best value, 0.951.

## 7. Limitations and disclosures

1. **One seed.** There is no between-seed variance. In the pilot runs (old protocol, Section 8), two
   independent D runs scored 0.851 and 0.767 on val, so the variance between seeds may be large.
2. **C10 = C by coincidence.** The first call was the best of the 10, so this run **cannot separate the
   effect of feedback itself from the effect of "try many times and keep the best"**. That needs more seeds.
3. **Small samples.** val has 11 volumes, test 21 and test_low 33, so the confidence intervals are wide.
4. **The backbone uses default settings and was not tuned,** which makes A weak. B's search space includes the
   stitching and cellprob thresholds, so B can be read as a "tuned Cellpose" baseline.
5. **Annotation convention.** BlastoSPIM labels cover only the bright core of a nucleus, while Cellpose
   predictions are larger. Part of the gain comes from tightening boundaries by intensity, i.e. from fitting
   this labelling convention.
6. **One earlier look at the test labels.** Before the protocol was fixed, A's scores and oracle bounds were
   computed once on test (a headroom analysis). This did not influence the design of any method and the agent
   never saw it, but we disclose it. That file was deleted. The test oracle numbers in item 7 were recomputed
   **after** the final run (`results/headroom_cpsam.json`, not tracked), which the protocol allows.
7. **The oracle bounds do not bound D.** On test, the "merge + split + filter" oracle reaches only 0.547 while
   D reaches 0.868. These oracles may only edit the objects Cellpose already produced, whereas D re-segments
   from cellprob and the per-plane masks. D's gain comes mainly from **re-segmentation**, not from repairing the
   initial result.
8. **Runtime.** D's program needs about 24 s of CPU time per volume, versus under 0.1 s for A and about 0.6 s
   for C.

## 8. Pilot and aborted runs (not part of the formal results)

- `runs/D_run1`, `runs/D_run2`, `runs_oneshot/`, `runs/B_search_*`: pilot runs under the old protocol (old
  split names; the agent was not sandboxed and not audited). A post-hoc check found no sign of out-of-bounds
  access. D scored 0.851 and 0.767 on val, and C's best of 10 scored 0.719, in the same direction as the formal
  results.
- `runs/_aborted_walltimeout_2026-11-29/`: the first formal attempt. The evaluator then used a wall-clock limit
  and did not pin threads, so on a heavily loaded machine it wrongly marked candidates as timed out. The run was
  stopped; after the fix (single-threaded workers, CPU-time limit) everything was re-run, and all formal results
  come from the fixed version.
- Method E (fine-tuning Cellpose-SAM): with N = 1 it scored below A, so its training setup is still wrong. It
  was stopped and is out of scope.
- These run directories are not tracked in git (`.gitignore`); they stay on the machine for reference.

## 9. Reproduction

```bash
conda activate cellagent && python -m pytest -q tests        # 24 unit tests
cd src
python make_splits.py --check                                # reproduce the split
python search_human.py                                       # B
python run_oneshot.py --seeds 0                              # C / C10
python agent_loop.py --name D_s0                             # D
python final.py freeze ... && python final.py run --split val
python final.py run --final                                  # already done; the lock file exists
python case_study.py ../runs/D_s0                            # case-study report
```

Formal result files (tracked): `results/final_test.md/json`, `results/final_test_low.md/json`,
`results/final_test.lock`, `frozen.json`, `final_methods.json`, `programs/frozen/`.
