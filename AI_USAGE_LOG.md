# AI usage log

One entry per phase: what the AI generated, what the humans checked, what was changed.
No code was copied from other repositories unless noted below with source and licence.

## Phases 0-2 (environment, data, metrics and losses) and phase 3 preparation
- **Tool:** Claude Code (Claude Opus 5.5), 1 Dec 2026.
- **Generated:** repository layout; `src/utils.py`; `src/data.py` (rewrite of our earlier draft:
  cleaning rules, masks, splits, flip rule, conversion); `src/metrics.py`; `src/losses.py`;
  `src/models/*`; `src/train.py`; `src/analysis/summarize.py`; all tests; scripts for data
  preparation, inspection, flip check, trivial baselines, smoke test and running jobs;
  drafts of `docs/phase0_environment.md`, `docs/phase1_data.md`, `docs/phase2_metrics.md`,
  `RUN_BASELINES.md`, `README.md`.
- **Checks the AI ran:** 32 unit tests (known-answer metric and loss cases, masks, flip rule on a
  synthetic plane, model shapes and parameter counts); inspection of all 1449 images; flip rule
  checked against geometry on 100 real images; SHA-256 of the downloaded files against Hugging
  Face; CPU dry runs of the training loop for the three tasks, including resume after an interruption.
- **Humans checked:** _(fill in: e.g. read metrics.py against the lecture definitions, looked at
  the example and flip figures, ran RUN_BASELINES.md on the GPU)_
- **Changed after review:** _(fill in)_
- **Copied code:** none. The cross-stitch unit follows Misra et al. (2016) and uncertainty
  weighting follows Kendall et al. (2018); both were written from the papers' equations.

## Analysis tooling and overview notebook (2 Dec 2026)
- **Tool:** Claude Code (Claude Opus 5.5).
- **Generated:** `src/analysis/results.py` (tables, delta_m, seed statistics), `src/analysis/plots.py`
  (all figures), `src/analysis/predict.py`, `scripts/build_notebook.py` and the generated
  `notebooks/project_overview.ipynb`, `tests/test_analysis.py`.
- **Checks the AI ran:** tables and every plot type tested on fake results shaped like all planned phases;
  the full notebook executed once on fake results (then deleted) and once on the real data; figures inspected.
- **Humans checked:** _(fill in)_
- **Changed after review:** _(fill in)_

## Code review before the GPU runs (2 Dec 2026)
- **Tool:** Claude (Claude Opus 5.5), 2 Dec 2026, reviewing the code against the lecture slides
  and practicals P1-P8.
- **Found and fixed:**
  1. `src/train.py`: a student's best epoch is now always chosen on its main task. Before, V4
     (real labels of A and B) picked its epoch by the joint delta_m while V1-V3 used task A only,
     which made the V3 vs V4 comparison unfair.
  2. `src/train.py`: after resuming from `last.pt`, `best.pt` could still hold weights from the
     interrupted epochs, so the final evaluation and `best_epoch` could disagree. The best weights
     are now stored inside `last.pt` and restored on resume.
  3. `src/train.py`: cached teacher outputs at a lower resolution are bilinearly upsampled to the
     student output (normals re-normalised), so the cache can be stored small.
- **Added:** soft parameter sharing as defined in Lecture 5 (`SoftSharingNet`, `--model mtl_soft_l2`,
  L2 penalty between task encoders weighted by `--soft_lambda`). Cross-stitch stays as an extra row.
  Uncertainty weighting is kept only as an option; it was not covered in the lectures and is not
  used for reported results.
- **Checks the AI ran:** all 37 tests pass (5 new: soft-sharing penalty value and gradient, flip of
  cached teacher depth/normals, eval-task defaults for V1/V3/V4, teacher upsampling); CPU dry runs on
  synthetic data of single-task, V3 with a low-resolution teacher cache, V4 and soft sharing; a
  simulated crash and resume confirming that `best.pt` is restored from `last.pt`.
- **Humans checked:** _(fill in)_
- **Changed after review:** _(fill in)_

## Phase 6 code: DINOv2 teachers (2 Dec 2026)
- **Tool:** Claude (Claude Opus 5.5), 2 Dec 2026.
- **Generated:** `src/models/dino_teacher.py` (frozen DINOv2 ViT-B/14 wrapper: resize to 280x378,
  last 4 blocks with DINOv2's final LayerNorm, CLS dropped, row-major 20x27 grid; full teacher for
  latency/figures), `src/cache_dino.py` (feature cache incl. truly flipped images; teacher prediction
  cache), `src/train_teacher.py` (head training on cached features, same losses, selection on val,
  test once at the end), `configs/teacher.yaml`, `jobs/phase6_teachers.txt`, `tests/test_dino.py`;
  `DinoHead(low_res=True)` in `src/models/heads.py` so segmentation logits are cached at 80x108.
- **Design choices to be able to explain:** frozen backbone = feature extraction (Transfer Learning
  lecture); DINO = self-distillation without labels (Lecture 3); seg logits cached at low resolution
  are exact because the head's last operation is bilinear upsampling (checked by a test); depth and
  normals are cached at full resolution because softplus / normalisation come after the upsampling.
- **Checks the AI ran:** 42 tests pass (5 new, with a tiny random DINOv2 because the real weights
  could not be downloaded in the AI's sandbox: token-to-grid order, frozen backbone stays in eval,
  exact low-res logits, labels flipped together with flipped features, both caches). Full pipeline on
  synthetic 288x384 data: features -> 3 heads -> prediction cache -> V2 and V3 in both directions.
  **Not yet run with the real DINOv2 weights; do this first on the GPU.**
- **Humans checked:** _(fill in)_
- **Changed after review:** _(fill in)_

## Phases 4-5 tooling: multi-task runs, lambda choice, summary (7 Dec 2026)
- **Tool:** Claude (Claude Opus 5.5), 7 Dec 2026, on top of the `dev` branch of 7 Dec (phase 3 results included).
- **Generated:** `jobs/phase4_mtl_hard.txt` (hard sharing, 3 seeds, then the E6 task pairs),
  `jobs/phase5_mtl_soft_lambda.txt` (soft sharing lambda sweep, seed 0), `src/analysis/select_lambda.py`
  (lambda chosen on val delta_m only; writes `jobs/phase5_mtl_soft_seeds.txt` and
  `docs/phase5_lambda_selection.md`; warns if the best lambda is at the edge of the grid),
  phase 4-5 section of `src/analysis/summarize.py`, `pair_transfer_matrix` and `lambda_sweep` in
  `src/analysis/plots.py`, `notebooks/multitask_colab.ipynb` (built from `phase3_colab.ipynb`),
  `tests/test_multitask.py`.
- **Design choices to be able to explain:** naive summed loss (Lecture 5 "loss scaling": manual weighting is
  often enough; we report the loss scales instead of tuning weights); lambda grid {0.001, 0.01, 0.1, 1} spans
  "almost independent networks" to "encoders forced to stay equal"; epochs and lambda are chosen on val only,
  test is read only for the final tables; gradient cosines logged every 50 steps (logging only, no effect on training).
- **Checks the AI ran:** 47 tests pass (3 new: lambda is chosen on val even when another lambda is better on test,
  summary tables and all 7 figures on fake results, signs in the pair matrix). CPU dry runs of the real training
  loop for hard sharing (3 tasks and a pair, with gradient logging) and soft sharing (all 4 lambdas), then
  `select_lambda.py` and `summarize.py` on those results; the notebook's job runner (skip finished runs, pair filter).
- **Humans checked:** _(fill in)_
- **Changed after review:** _(fill in)_
- **Added later the same day:** cross-stitch runs for phase 5 (`jobs/phase5_cross_stitch.txt`, section in the notebook and in
  the quick check), and a table + figure of the learned alpha matrices in `summarize.py` (sum of off-diagonal alpha per
  task and stage = how much each task borrows from the others). The cross-stitch model itself was already in the repo.
