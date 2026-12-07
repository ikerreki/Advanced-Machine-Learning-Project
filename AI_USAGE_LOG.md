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

## Phase 3 review and phases 4-5 preparation (7 Dec 2026)
- **Tool:** Claude Code (Claude Opus 5.5).
- **Phase 3 runs:** trained by Joan on Colab with his own notebook (`notebooks/phase3_colab.ipynb`); the AI
  checked that all 9 result files used the frozen protocol and the pushed code, and drafted `docs/phase3_baselines.md`.
- **Generated:** `scripts/run_jobs.py` (cross-platform job runner), `jobs/phase4_5_mtl.txt`,
  `scripts/make_colab_notebook.py` and `notebooks/phase4_5_colab.ipynb` (derived from Joan's notebook).
- **Checks the AI ran:** short CPU runs of hard sharing (sum and uncertainty weighting) and cross-stitch,
  confirming that gradient cosines, uncertainty weights and cross-stitch matrices are logged; the runner's
  skip/resume logic; the Colab notebook validates and its code cells parse.
- **Humans checked:** _(fill in)_
