# A Self-Improving Coding Agent for 3D Nucleus Instance Segmentation Post-Processing

Course project for 16-824 Visual Learning and Recognition.

**In one sentence:** the vision model stays frozen. A coding agent (an LLM) repeatedly revises a post-processing program using scores and visual feedback. We test whether it can beat the raw model output, a human-designed pipeline, and one-shot code generation, and whether the gains carry over to unseen embryos.

---

## 1. Task Design

### The problem
- **Data:** BlastoSPIM 1.0, light-sheet 3D images of preimplantation mouse embryos (8- to 64-cell stage) with nucleus instance annotations.
- **Goal:** produce a 3D instance segmentation with one ID per nucleus.
- **Challenges:**
  - The images are strongly anisotropic: z resolution is about 1/5 of xy.
  - Nuclei are tightly packed inside the embryo.
  - The signal-to-noise ratio is low.

> Note: the proposal originally planned to use the 2D BBBC039 dataset. We switched to 3D BlastoSPIM because 3D post-processing (stitching across planes, trimming along z, and so on) leaves more room for improvement and makes the task harder.

### Task constraints
- **The vision backbone is frozen.** We use pretrained Cellpose-SAM (Cellpose 4.2), run once, plane by plane, on every volume. Its outputs are cached:
  - foreground probability
  - flow field
  - per-plane 2D masks
  - Cellpose's own 3D stitched result

  No method touches the network after this.
- **Only one function changes.** Every method edits the same function, `refine_segmentation(image, cache, spacing) -> labels`. This is the step from cached network outputs to final 3D instances.
- **Standard libraries only.** The function may only use standard libraries such as numpy, scipy and skimage. It has no file or network access and a limit of 180 seconds per volume.
- **The agent cannot run code.** A fixed evaluator executes every submitted program. The agent only gets back scores and images.

### Data splits (by embryo, to prevent leakage)
The official split is by time point, so the same embryo appears in both train and test. Consecutive time points are nearly identical, so this leaks information. We therefore **re-split by embryo**:

| Split | Volumes | Use |
|---|---|---|
| `dev` | 16 | Development: the agent sees scores and overlays here; the human baseline's parameters are also searched here |
| `sel` | 11 | Selection: picks the final candidate; **hidden from the agent** |
| `test` | 21 | Final test: each method is evaluated once |
| `ft` | 18 | Fine-tuning pool, used only by the reference method E (network fine-tuning) |

---

## 2. Solution

### Core idea: feedback-driven code iteration (method D)

```
 raw image + cached network outputs ──► [editable post-processing program] ──► 3D instances
                                                ▲                                  │
                                                │ revise code                      ▼
                                         [coding agent] ◄── [fixed evaluator + dev annotations]
                                                     scores + error taxonomy + 3-view overlays
```

In each round the agent sees:
1. **Previous programs and scores:** every earlier candidate program and its dev scores (`history.md`).
2. **Detailed per-volume results**, including an **error taxonomy**:
   - Prediction side: spurious (false positive in background), loose (boundary too large), fragment (piece of a nucleus), merge (touching nuclei fused).
   - Ground-truth side: split (nucleus cut into pieces), poor_iou, missed.
3. **Overlays:** XY / XZ / YZ views of the worst volumes, coloured by error type.

From this feedback the agent **first states a hypothesis, then edits the code**, and submits a new `program_XXX.py`. The evaluator runs it in a sandbox and returns the next round of feedback. Each run allows at most 10 candidates.

The agent is Claude Code with the Sonnet model. It can only read and write files; it cannot execute code.

### Isolation and fairness
- **Candidate programs:** first an AST whitelist check, then execution in a Linux Landlock sandbox with no file reads, no file writes and no network. Annotations are **never loaded** into the process that runs a candidate.
- **The agent itself:** works on a temporary copy of the workspace inside a `bwrap` container. It cannot see the project tree, the data tree or the annotations. Every tool call is logged and audited.

### What the agent actually learned
In the best run (D_run1), the agent found the main problems step by step:
1. Cellpose's 3D masks have **boundaries that are too large and stretched along z**, so it added intensity-based boundary tightening and z trimming.
2. Stitching across planes cut single nuclei into several pieces, so it rewrote the **cross-plane linking rules**: overlap ratios, linking across a one-plane gap, and merging thin "cap" pieces back into their neighbours.
3. The remaining main error was merged nuclei in dense regions, so it added **watershed splitting from seed points** and gradually tuned how aggressively it splits.

The top of each final program records the agent's own hypothesis and reasoning, which makes the programs fairly easy to read.

---

## 3. Experimental Design

### Methods compared
| Method | Description | Evaluation budget |
|---|---|---|
| **A** Raw output | Cellpose's 3D result as is (identity post-processing) | — |
| **B** Human pipeline | Hand-designed four steps: re-stitch, merge over-split objects, tighten boundaries by probability, filter fragments. Random search over 7 parameters on dev | 10 (a 40-evaluation version was also run to measure the effect of budget) |
| **C** One-shot generation | The agent sees the initial feedback once and writes one program, with no iteration. C-1 takes a single generation; C-best-of-10 makes 10 independent generations and keeps the best on sel | 1 / 10 |
| **D** Iterative improvement (ours) | As described above, at most 10 candidates | 10 |
| **E** Network fine-tuning (reference) | Fine-tune Cellpose-SAM on N annotated volumes, no post-processing | — |

C-best-of-10 and D have the same evaluation budget and similar API cost (about $1 each). The difference between them can therefore be attributed to feedback iteration itself, not to simply trying more times.

### Protocol
- **Primary metric:** per-volume F1 at 3D IoU > 0.5 with one-to-one matching, averaged over volumes.
- **Secondary metrics:** F1@0.75, mAP@0.5:0.9, absolute cell-count error, per-type error counts, runtime, and number of failed candidates.
- **Selection and testing:** each method produces candidates on dev, the final program is chosen on sel, and it is evaluated **once** on test.
- **Headroom estimate:** before the experiments, we estimated how much post-processing could fix in principle. The "oracle" assumes perfect filtering, merging, splitting or shrinking of Cellpose's initial instances and reports the best F1 that achieves.

---

## 4. Results

> ⚠️ **Current status:** the table below reports results on the **sel (selection) split**. The final test evaluation (`src/final_eval.py`) **has not been run yet**. Because the final programs were chosen on sel, the sel numbers are optimistic. Conclusions should rest on the test results.

### Headroom (raw Cellpose output, before the experiments)
| Split | F1@0.5 | Predicted / true nuclei | Oracle bound (filter + merge + split + shrink) |
|---|---|---|---|
| dev | 0.480 | 662 / 363 | 0.725 |
| sel | 0.317 | 469 / 180 | 0.541 |
| test | 0.270 | 1077 / 455 | 0.547 |

Cellpose's raw 3D output is **heavily over-segmented**: it predicts more than twice as many objects as there are nuclei. The main errors are background false positives, fragments and boundaries that are too large.

### Main results (sel split)
| Method | F1@0.5 | F1@0.75 | mAP.5:.9 | Count error | Cost |
|---|---|---|---|---|---|
| A Raw output | 0.317 | 0.097 | 0.102 | 26.3 | — |
| B Human pipeline (10 searches) | 0.477 | 0.096 | 0.149 | 4.9 | — |
| B Human pipeline (40 searches) | 0.493 | 0.117 | 0.155 | 2.5 | — |
| C One-shot (single) | 0.459 | 0.223 | 0.192 | 1.9 | ~$0.11 |
| C One-shot (best-of-10) | 0.719 | 0.320 | 0.301 | 1.2 | ~$1.10 |
| **D Iterative, run1** | **0.851** | **0.463** | **0.407** | 1.4 | ~$1.26 |
| D Iterative, run2 | 0.767 | 0.321 | 0.305 | 2.2 | ~$1.05 |

### Preliminary conclusions
1. **Post-processing has far more headroom than expected.** D reaches F1 0.85 on sel, **above the pre-computed oracle bound of 0.54**. The oracle only filters, merges, splits or shrinks the instances Cellpose already produced. The agent instead **rebuilds the 3D instances** from the per-plane 2D masks and probability maps, and most of the gain comes from better cross-plane linking rules. For anisotropic 3D data, how the planes are stitched is the main bottleneck.
2. **Feedback iteration helps, and the gain is not just from more attempts.** At similar cost, D (0.77–0.85) beats C-best-of-10 (0.72) and is far ahead of a single generation (0.46).
3. **The human pipeline gains little.** B goes from 0.32 to about 0.48–0.49. Raising its budget from 10 to 40 evaluations adds only 0.016.
4. **Variance is substantial.**
   - The two D runs score 0.851 and 0.767.
   - Run2 has regressions along the way; for example, one candidate's dev count error jumps to 34.
   - The 10 single C generations range from 0.42 to 0.72.
5. **Generalization from dev to sel looks reasonable.** Across D_run1's candidates, dev and sel scores rise together. The final program scores 0.873 on dev and 0.851 on sel, with no clear sign of overfitting.

### Pending work / caveats
- **The final test evaluation has not been run**, including paired comparisons across all methods.
- **Method E (fine-tuning):**
  - The N=1 and N=18 models are trained and their caches regenerated, but they have not been evaluated yet.
  - N=5 failed with a GPU out-of-memory error and needs to be rerun.
- **Strict isolation came later.** All current C and D results were produced **before** strict isolation (Landlock + bwrap + auditing) was added on 2026-11-29. At that time there was only the AST check, and the agent's Read tool was unconfined. Before the final report, D (and C) should be rerun under the new isolation to confirm the results hold.
- D has only 2 runs so far; the proposal planned 3 random seeds.

---

## Directory overview
- `src/`: data preparation, backbone inference, evaluator, sandbox, and run scripts for each method
- `programs/`: programs for methods A and B
- `runs/`, `runs_oneshot/`: every candidate program, feedback, overlays, logs and costs for each run
- `results/`: summary results
- Technical notes and run commands: `README.md`; Chinese version of this report: `README_zh.md`
