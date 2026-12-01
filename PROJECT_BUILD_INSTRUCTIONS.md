# Project build instructions for Claude Code

Project: cross-task knowledge distillation and multi-task learning on NYUv2.
Course: Advanced Machine Learning, UAB. Report due 12 Dec, presentations 17 and 19 Dec.

Read this whole file before writing any code. Build the project phase by phase, in order.

---

## 0. What we are building, in plain words

NYUv2 has photos of indoor rooms. For each photo we want three outputs:

1. **Semantic segmentation**: which object class each pixel belongs to (13 classes).
2. **Depth**: how far each pixel is from the camera, in metres.
3. **Surface normals**: the direction each surface points to (a 3D unit vector per pixel).

The research question from our tutor: **how much does knowing one task help another?**

We answer it with these steps:

- Train three separate models, one per task (baselines).
- Train multi-task models that share weights between tasks, with hard sharing and with soft sharing.
- Train a strong teacher (frozen DINOv2 backbone, only small heads trained), one head per task.
- **Core experiment, cross-task distillation**: train a small student on one task (for example segmentation) while a teacher of a different task (for example depth) guides it. The student never receives that other task's ground-truth labels directly. Then do the reverse direction.

Everything must be easy to explain in the report and in a presentation. Prefer simple, readable code over clever code.

---

## 1. Ground rules

### Allowed and not allowed
- No generative models anywhere (project rule).
- Pretrained discriminative backbones are fine: ResNet18 (ImageNet) and DINOv2.
- The test set is used only for final numbers. Never pick hyperparameters or checkpoints with it.

### Code style (so we can explain it)
- Plain PyTorch. No Lightning, no Hydra, no heavy frameworks. Use `argparse` plus small YAML or JSON configs.
- Every file starts with a short docstring saying what it does and why it exists.
- Small functions with clear names. Comment the "why", not the "what".
- Tensor shapes in comments where they are not obvious, for example `# (B, 13, H, W)`.
- One small test file per module for anything with arithmetic (metrics, losses, flips).

### Reproducibility and fairness
- A `set_seed(seed)` function used by every script. Run each final experiment with **3 seeds** (0, 1, 2) and report mean and standard deviation.
- **All models that we compare use the same training protocol** (optimizer, epochs, learning rates, augmentation, batch size) unless a phase says otherwise. Differences between models must come from the method, not from tuning.
- Every run writes a JSON file to `results/` with: config, seed, metrics on val and test, parameter count, inference latency, training time, git commit hash.

### Documentation after every phase
At the end of each phase write `docs/phaseN_<name>.md` (one page, plain language) with:
1. What we did.
2. Why we did it that way.
3. What we found (numbers, a figure).
4. Anything that surprised us or that we are unsure about.

These files become the raw material for the report.

### AI usage log
The report needs an AI-usage section. Maintain `AI_USAGE_LOG.md`: for each phase, one short entry saying what the AI generated, what the humans checked, and what was changed. Do not copy code from other repositories without noting the source and license in that file.

### Git
Initialise a git repo. One commit per finished phase with a clear message. Add `data/`, `cache/`, `checkpoints/`, `.venv/` and `*.pt` to `.gitignore`. Commit the `results/*.json` files and the docs.

### When to stop and ask the human
- The cluster details in section 3 are missing.
- A phase check fails and you cannot fix it in a reasonable time.
- A result contradicts what the plan expects (for example the DINOv2 teacher is worse than the ResNet baseline). Do not hide it and do not tune until it "works". Report it and ask.

---

## 2. Repository layout

```
aml-crosstask/
  PROJECT_BUILD_INSTRUCTIONS.md   (this file)
  AI_USAGE_LOG.md
  README.md                       (how to set up and run, written last)
  requirements.txt
  configs/                        (one YAML per experiment family)
  src/
    data.py                       (dataset, cleaning, augmentation)
    metrics.py                    (mIoU, depth errors, normal angle errors)
    losses.py                     (per-task losses, masked)
    models/
      encoder.py                  (ResNet18 encoder)
      heads.py                    (decoder heads, shared by all models)
      single_task.py
      mtl_hard.py
      mtl_soft.py                 (cross-stitch)
      dino_teacher.py
      student.py                  (student with main head and auxiliary head)
    train.py                      (generic training and evaluation loop)
    cache_dino.py                 (compute and store DINOv2 features and teacher outputs)
    analysis/                     (tables, plots, gradient analysis)
  tests/
  docs/
  results/
  slurm/                          (job scripts for the cluster)
```

---

## 3. Environment and cluster (do this first)

The code runs on the university cluster. We do not know yet how it is set up. **Before anything else, ask the human for:**

- How to log in and where to store data (home quota, scratch, shared project folder).
- Whether it uses Slurm (partition names, GPU type, memory, time limit per job, max concurrent jobs).
- Whether compute nodes have internet access. If not, datasets and pretrained weights must be downloaded on a login node or locally and copied over.
- Whether to use `venv`, `conda`, or modules for Python and CUDA.

Then:

1. Create the environment and a `requirements.txt` with pinned versions (torch, torchvision, numpy, matplotlib, pyyaml, tqdm, pytest, datasets, transformers).
2. Write `slurm/run_job.sbatch` as a template with placeholders for partition, GPU, time and memory. It should activate the environment, `cd` to the repo, and run a command passed as an argument. Support job arrays so that seeds 0, 1, 2 run in parallel.
3. Make training **resumable**: save a checkpoint every N epochs and resume if one exists. Cluster jobs get killed by time limits.
4. Log to files under `logs/` with the Slurm job id in the name. Never run heavy jobs on the login node.
5. Run a 1-minute smoke test on a GPU node (`nvidia-smi`, a tiny forward pass) and record GPU model, memory and the PyTorch version in `docs/phase0_environment.md`.

Pre-download everything that needs internet and store it under a shared cache folder:
- The dataset (see phase 1).
- ResNet18 ImageNet weights (`torchvision`).
- DINOv2 ViT-B/14 weights (`facebook/dinov2-base` on Hugging Face, about 86M parameters).

**Definition of done:** a smoke-test job ran on the cluster, and the environment can be recreated from `requirements.txt`.

---

## 4. Phase 1: data, cleaning and checks

Goal: a dataset class that returns clean, correctly aligned tensors for the three tasks, and a written record of what the data really looks like.

### 4.1 Get the data
We believe the dataset is on Hugging Face as `tanganke/nyuv2` (about 795 train and 654 test images at 288x384, fields `image`, `segmentation`, `depth`, `normal`, `noise`). **Treat all of this as unverified.** Check it by loading the data, and correct this file if something differs.

### 4.2 Inspect and verify (write down the real answers)
For a sample of at least 100 images, check and record:
- Image: dtype, shape, value range.
- Segmentation: dtype, shape, unique values, number of classes, whether there is an "ignore" label (we believe `-1` or `255`), fraction of ignored pixels, class frequency table.
- Depth: unit (metres?), min, max, fraction of invalid pixels (probably 0), whether it is float.
- Normals: shape and channel order, whether vectors have norm close to 1, fraction of invalid pixels (probably all zeros), value range.
- Whether the `noise` field is relevant (probably not; ignore it and note why).

Make `notebooks/01_data_inspection.ipynb` or `scripts/inspect_data.py` that saves a figure with 6 examples: photo, segmentation (colored), depth (colormap), normals (RGB mapping of xyz). We need this figure for the report.

### 4.3 Cleaning rules
Decide and document these, then implement them in `data.py`:
- A boolean **valid mask per task**: segmentation ignores the ignore label, depth ignores zeros or non-finite values, normals ignore zero vectors. Every loss and metric uses these masks.
- Replace NaN or inf by 0 and mark the pixel invalid.
- Normalise images with ImageNet mean and std.
- Keep depth in metres. Do not normalise it.
- Re-normalise normals to unit length where the vector is valid.

### 4.4 Splits
- Official test set: the 654 images. Touch it only for final evaluation.
- Split the official train set into **train and val with a fixed seed**: about 90% train, 10% val. The val set is for choosing the best epoch and for light hyperparameter checks.
- Save the split indices to `data/splits.json` so every experiment uses the same split.

### 4.5 Augmentation
Only horizontal flip and, optionally, mild colour jitter on the image. **Careful with the flip:** flipping horizontally changes the x component of the normal vector, so it must be negated (the exact sign depends on the dataset convention). **Verify empirically** that your flip rule is right: flip an image, flip its normals with your rule, and check the result with a visual check and with a unit test on a synthetic plane.

### 4.6 Tests
- Dataset item shapes and dtypes.
- Valid masks have the expected values on a hand-made example.
- Flip rule for the three tasks.
- Splits do not overlap and are saved.

**Definition of done:** `docs/phase1_data.md` has the verified facts, the figure, class frequencies, and the list of cleaning rules, and tests pass.

---

## 5. Phase 2: metrics and losses

Implement and test these before training anything.

### Metrics (all computed only on valid pixels)
- Segmentation: confusion matrix accumulated over the whole split, then **mIoU** and **pixel accuracy**. Do not average per-image mIoU.
- Depth: absolute error, relative error (abs rel = mean |pred - gt| / gt), RMSE, and delta < 1.25.
- Normals: mean and median angular error in degrees, and the share of pixels within 11.25, 22.5 and 30 degrees.
- **delta_m**: average relative change of each task's metric compared to the single-task baseline, with a sign so that positive always means better than baseline (flip the sign for "lower is better" metrics).

### Losses (masked)
- Segmentation: cross-entropy with the ignore mask.
- Depth: L1 on valid pixels.
- Normals: `1 - cosine similarity` on valid pixels.

### Tests
Hand-made tensors where the right answer is known (a perfect prediction gives mIoU 1, abs rel 0, angle 0; a random one gives a sensible value; masks really exclude pixels).

**Definition of done:** all tests pass and `docs/phase2_metrics.md` explains each metric in two lines.

---

## 6. Phase 3: single-task baselines

Goal: three models that each solve one task. They are the reference for everything else.

### Architecture
- **Encoder**: ResNet18 pretrained on ImageNet, with all layers trainable (full fine-tuning). Keep the feature maps at strides 4, 8, 16 and 32.
- **Head**: a light decoder in the FPN style: lateral 1x1 convs, upsample and add, a 3x3 conv, then a final 1x1 conv to the output channels (13 for segmentation, 1 for depth, 3 for normals), upsampled to the input size. The same head design is used by every model in the project.
- For depth, use a positive output (for example softplus or ReLU). For normals, L2-normalise the output.

### Training protocol (shared by all comparable experiments)
- AdamW, learning rate 1e-4 for the encoder and 1e-3 for the head, weight decay 1e-4.
- Cosine schedule with a short warmup.
- Batch size 16, 100 epochs (the dataset is small, so this is fast).
- Evaluate on val each epoch and keep the checkpoint with the best val metric for that task.
- Light tuning is allowed **once**, on val, for single-task segmentation and depth. Then freeze the protocol for everything. Record what you tried.

### Outputs
- `results/single_<task>_seed<k>.json` for each task and seed.
- Training curves (loss and val metric).
- Parameter count (about 11.5M each, so about 34.5M for the three) and inference latency.

**Sanity checks before moving on:** segmentation mIoU clearly above a "predict the most frequent class" baseline; depth abs rel clearly better than predicting the mean depth; normals error clearly better than predicting a constant normal. If a baseline looks broken, fix it now.

**Definition of done:** 3 tasks x 3 seeds finished on the cluster, `docs/phase3_baselines.md` has a results table with mean and standard deviation.

---

## 7. Phase 4: multi-task, hard parameter sharing

Goal: see whether training the three tasks together with one shared encoder hurts or helps.

### Model
One ResNet18 encoder, three heads (the same head design as phase 3). Parameters: about 11.5M in total.

### Training
- Naive loss: `L = L_seg + L_depth + L_normals` (plain sum, no weights). This is the "naive MTL" reference.
- Same protocol as phase 3. Each batch contains all three labels.
- Pick the best checkpoint by the average of the val metrics (state the rule you use).

### Extra analysis (cheap and valuable for the report)
- **Loss scales**: log the three loss values during training. If one dominates, say so.
- **Gradient conflict**: every few hundred steps, compute the gradient of each task loss with respect to the shared encoder, and log the cosine similarity between each pair of tasks. Negative values mean the tasks are pulling the shared weights in opposite directions. Plot it over training.
- Optionally try one simple balancing method (for example uncertainty weighting) and report it as an extra row. Do not spend more than a small amount of time here.

### Outputs
- `results/mtl_hard_seed<k>.json`, delta_m against the single-task baselines, a table, the gradient-cosine plot.

**Do not assume the result.** Negative transfer may or may not appear. Report what the numbers say.

**Definition of done:** `docs/phase4_mtl_hard.md` with the table, the delta_m per task, and the plot.

---

## 8. Phase 5: multi-task, soft parameter sharing (cross-stitch)

Goal: compare with hard sharing. Each task keeps its own network, and the networks exchange information through small learned units.

### Model
- Three ResNet18 encoders (one per task), each with its own head.
- After each of the four ResNet stages, insert a **cross-stitch unit**: for the feature maps `x_seg, x_depth, x_norm` of that stage, compute new feature maps as learned linear combinations, with a 3x3 matrix of scalar weights (one matrix per stage, optionally one per channel).
  `x_i' = sum_j alpha_ij * x_j`
- Initialise alpha with about 0.9 on the diagonal and 0.05 elsewhere, so each network starts almost independent.
- Parameters: about 3x one ResNet18. State this clearly when comparing with hard sharing.

### Training and outputs
Same protocol as phase 3 and the same naive summed loss as phase 4. Log the learned alpha matrices: they show which tasks borrow from which, and that is an interesting figure for the report.

**Definition of done:** `docs/phase5_mtl_soft.md` with the comparison table of single task vs hard vs soft (accuracy, parameters, latency).

If time is short, this phase is the first one to simplify. Phases 6 and 7 matter more.

---

## 9. Phase 6: DINOv2 teachers (frozen backbone, only heads trained)

Goal: strong teachers, one per task, that we later use for distillation.

### Model
- **Backbone**: DINOv2 ViT-B/14, **completely frozen**. No fine-tuning, no unfrozen layers.
- **Input size**: the patch size is 14, and 288x384 is not divisible by 14. Resize the image to 280x378 (20x27 patches) for the backbone.
- **Features**: take the patch tokens of the last 4 transformer blocks, concatenate them (4 x 768 channels), and reshape to a 20x27 grid.
- **One head per task, trained independently** (no interference between tasks by construction): 1x1 conv to 256 channels, BatchNorm, ReLU, upsample, 3x3 conv, final conv to the output channels, then bilinear upsampling to 288x384.

### Cache the features (important for speed)
Since the backbone is frozen, run it once and store the features:
- Save features for every train, val and test image, and for the horizontally flipped version of the train images, as float16 files under `cache/dino/`. A rough size estimate: 540 tokens x 3072 channels x 2 bytes is about 3.3 MB per image. Check disk space first.
- Head training then takes minutes instead of hours.

### Training
- Same optimizer idea (AdamW, cosine), heads only, with the same losses as phase 3. Choose the epoch count by val.
- 3 seeds for the head training.

### Teacher outputs for distillation
After training, store the teacher predictions for every train, val and test image (and the flipped train images), under `cache/teacher/<task>/`:
- Segmentation: the logits (13 channels, float16), so that we can apply a temperature later.
- Depth: the predicted depth map in metres.
- Normals: the predicted unit vectors.

### Checks
- Compare each teacher with the corresponding ResNet18 single-task baseline on the test set. We expect the teacher to be better, but check. If it is not, stop and report before going on (it is a result that changes the plan).
- The report must say how many parameters the teacher backbone has (about 86M) and how many are trained (only the heads).

**Definition of done:** `docs/phase6_teachers.md` with teacher vs baseline numbers and example predictions.

---

## 10. Phase 7: cross-task distillation (the core of the project)

Goal: measure how much a teacher of one task helps a student of another task.

### Definitions
- A **student** is a ResNet18 with the standard head for its main task A (the same as in phase 3), plus an **auxiliary head** for another task B.
- The student is trained with the real labels of task A.
- The auxiliary head is trained to imitate the **teacher of task B** (from `cache/teacher/B/`), not the real labels of B.
- The auxiliary head is used only for training. At test time we evaluate only task A.

### Variants (run for both directions: A = segmentation with B = depth, and A = depth with B = segmentation)

| Variant | Student training signal | Purpose |
|---|---|---|
| V1 | real labels of A only | baseline (same as phase 3) |
| V2 | real labels of A + KD from the teacher of A | standard same-task distillation |
| V3 | real labels of A + KD from the teacher of **B** | **cross-task distillation (core)** |
| V4 | real labels of A + real labels of B | ordinary MTL with real labels (reference) |

Comparisons that matter:
- V3 vs V1: is there any cross-task transfer?
- V3 vs V4: do we need the real labels of B, or is the teacher enough?
- V3 vs V2: is cross-task better than plain distillation?

### Distillation losses
- Segmentation teacher to a segmentation target: KL divergence between the softened distributions, with temperature T, multiplied by T squared, averaged over valid pixels. Try T in {2, 4}.
- Depth teacher: L1 between the student depth and the teacher depth on valid pixels.
- Normals teacher (optional extra): cosine loss between student and teacher normals.
- Total: `L = L_A(real) + alpha * L_KD`, with alpha in {0.1, 0.5, 1.0}. Choose alpha and T on the **val** set, with seed 0 only, then fix them and run 3 seeds.

### Rules that must be enforced in code
- In V3, the student must never receive the real labels of B. Add an `assert` or a clear separation in the data loader so this cannot happen by accident.
- Horizontal flips must be applied identically to the image and to the cached teacher outputs. For normals, negate the x component according to the rule verified in phase 1. State in the docs that flipping the cached outputs is an approximation of running the teacher on the flipped image, and that it is acceptable.

### Honest caveat (put it in the report)
The teacher of B was trained with real labels of B on the training images. So a V3 student gets information about B indirectly. The correct claim is "no direct supervision from the labels of B". Say this explicitly.

### Optional second mechanism (only if time remains)
Feature or affinity distillation: match the pixel-to-pixel similarity matrix of an intermediate student feature map to that of the teacher head's intermediate features. It does not need the output spaces to match. Report it as an extra row, not as a replacement for the output-level method above.

### Optional extra
Normals as the third task: add teacher-normals to student-seg and student-depth, to fill the 3x3 table of "teacher task to student task". Do this only if the pipeline is already generic.

### Outputs
- `results/distill_<A>_from_<B>_<variant>_seed<k>.json` and a main table of all variants for both directions, with mean and std over seeds.
- delta_m of V2, V3 and V4 against V1.
- Qualitative figure: photo, ground truth, V1 prediction, V3 prediction, teacher prediction, for a few test images where V3 changes the result.

**Definition of done:** `docs/phase7_crosstask.md` answers in plain words: does depth help segmentation, does segmentation help depth, how much, and how that compares with using real labels.

---

## 11. Phase 8: final analysis and report material

- One master table: single-task, hard MTL, soft MTL, teachers, and all distillation variants. Columns: metrics per task, parameters, latency.
- Bar charts with error bars (std over seeds). For small differences, say whether they are larger than the seed variation.
- Training curves for two or three representative runs.
- The gradient-cosine plot from phase 4 and the alpha matrices from phase 5.
- A short "limitations" list: single dataset, small test set, indirect label leakage in V3, number of seeds, anything that was simplified.
- Assemble `docs/report_material.md`: for each section of the report (introduction, method, experiments, results, discussion), the key sentences, tables and figures to include.
- Finish `README.md` with setup and run instructions, and update `AI_USAGE_LOG.md`.

The report has a 10 page limit and needs an AI-usage section. Keep the writing for the humans. Provide only the material and the numbers.

---

## 12. Suggested schedule

| Dates | Phases |
|---|---|
| 1 to 3 Dec | 0 (environment), 1 (data), 2 (metrics and losses) |
| 3 to 5 Dec | 3 (baselines), 4 (hard sharing) |
| 4 to 6 Dec | 6 (DINOv2 teachers, in parallel) |
| 6 to 9 Dec | 7 (cross-task distillation) |
| 9 to 10 Dec | 5 (soft sharing, if time remains), 8 (analysis) |
| 10 to 12 Dec | Writing the report (humans) |

If we fall behind, cut in this order: soft sharing, normals as third task, feature-level distillation. Never cut phase 7, since it is the core of the project.

---

## 13. Items to confirm with the tutor (the humans will do this)

1. What exactly "different data mixtures" means (different fractions of labels per task, different task combinations, or different sampling weights). If he confirms, add a small sweep to phase 4 or phase 7.
2. Whether a teacher made of frozen DINOv2 plus a head trained on NYUv2 depth counts as "a model that did not train depth before" for the student, as the plan assumes.
