# Running the phase 3 baselines on your own GPU machine

This trains the three single-task models (segmentation, depth, normals), each with
seeds 0, 1 and 2, with the shared protocol in `configs/protocol.yaml`
(ResNet18 ImageNet encoder, FPN head, AdamW, cosine schedule, batch 16, 100 epochs).
You need an NVIDIA GPU with at least 6 GB of memory, Python 3.10 to 3.12, git, and about 10 GB of free disk.

Commands are for Windows PowerShell; Linux/macOS equivalents are given where they differ.
To run on the course GPU VM instead, see "Running on the course GPU VM" at the end.

## 1. Get the code

```powershell
git clone https://github.com/ikerreki/Advanced-Machine-Learning-Project.git
cd Advanced-Machine-Learning-Project
git checkout dev
```

## 2. Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
```

Install PyTorch with CUDA. Run `nvidia-smi` and read **CUDA Version** in the top-right corner:

| `nvidia-smi` CUDA Version | command |
|---|---|
| 13.2 or higher | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132` |
| 12.6 to 13.1   | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` |
| lower | update the NVIDIA driver first |

Then the rest, and check that the GPU is visible:

```powershell
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
```

The last line must print `True` and your GPU name. If it prints `False`, the CPU build of torch was installed: run `pip uninstall -y torch torchvision` and repeat the CUDA install line.

## 3. Data (about 3 GB download, 10 to 30 minutes)

```powershell
python scripts/prepare_data.py
```

It downloads NYUv2, cleans and converts it into `data/nyuv2/`, and checks it. It must end with
`data ready`. If the network drops, run it again: it resumes. Do not delete or regenerate
`data/splits.json`; it is the fixed train/val split that everyone uses.

## 4. Quick checks (2 minutes)

```powershell
python -m pytest -q
python scripts/smoke_test.py
```

The tests must all pass. Copy the JSON printed by the smoke test into `docs/phase0_environment.md`
(GPU name, memory, torch version); we need it for the report.

## 5. Train the 9 baselines

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_phase3.ps1     # Linux/macOS: bash scripts/run_phase3.sh
```

- Order: seg, depth, normal for seed 0, then seed 1, then seed 2. Each run prints one line per epoch.
- Expected time: roughly 10 to 25 minutes per run on a recent GPU, so 1.5 to 4 hours in total.
  To get one seed of everything first, run with `-Seeds 0`, then later without it.
- If anything stops (crash, reboot, Ctrl+C), just run the same command again: finished runs are
  skipped and the interrupted one resumes from its last checkpoint (every 5 epochs).
- Logs: `logs/<run>_<time>.log`. Results: `results/single_<task>_seed<k>.json`.

At the end the script automatically
- runs `src/analysis/summarize.py`: `docs/results_phase3.md`, `docs/tables/phase3_single.tex`,
  `docs/figures/phase3_curves_<task>.png`;
- rebuilds the overview notebook with the new results: `notebooks/project_overview.ipynb`
  and `docs/figures/nb_*.png`.

If you pulled the repo again after installing, run `pip install -r requirements.txt` once more
(the notebook needs a few extra packages).

## 6. Sanity checks before sharing

Open `docs/results_phase3.md` and compare with the trivial baselines column. Expect the models to be
clearly better than predicting a constant:

| task | trivial baseline (test) | a working model should reach roughly |
|---|---|---|
| seg mIoU | 2.0% (always "wall"; pixel acc 25.6%) | well above it (around 30 to 45%) |
| depth abs rel | 0.44 (always the mean depth, 2.76 m) | well below it (around 0.15 to 0.25) |
| normal mean angle | 49.7 degrees (always the mean normal) | well below it (around 25 to 35 degrees) |

The "roughly" column is only a rough expectation from the literature for this kind of model, not a target.
If a model is close to the trivial baseline, something is broken: do not tune, tell the group.

## 7. Share the results

Commit only the small files (the large ones are already ignored by git):

```powershell
git add results/single_*.json docs/results_phase3.md docs/tables docs/figures notebooks docs/phase0_environment.md
git commit -m "Phase 3: single-task baselines, 3 seeds"
git push origin dev
```

Keep the `checkpoints/` folder on your machine for now (not in git); later phases do not need it,
but it lets us re-evaluate without retraining.

## Running on the course GPU VM (Linux, through the jump host)

Before anything (only a person can do this part):
- Be on the UAB network or the UAB VPN.
- Have passwordless SSH to the jump host and to the VM (SSH keys). An AI assistant will not type
  passwords for you, so set the keys up first. Test it: `ssh -o BatchMode=yes <your VM host> nvidia-smi`
  must print the GPU without asking for anything.

Then, on the VM:

```bash
git clone https://github.com/ikerreki/Advanced-Machine-Learning-Project.git
cd Advanced-Machine-Learning-Project && git checkout dev
nvidia-smi                                   # read "CUDA Version", pick the tag as in step 2
bash scripts/setup_vm.sh cu126               # venv + torch for that CUDA tag + packages + pretrained weights
source .venv/bin/activate
python scripts/prepare_data.py               # needs internet on the VM (see below if it has none)
python -m pytest -q && python scripts/smoke_test.py
```

Start the training **detached**, so it keeps running when SSH disconnects:

```bash
mkdir -p logs && nohup bash scripts/run_phase3.sh > logs/phase3_runner.out 2>&1 &
tail -f logs/phase3_runner.out               # Ctrl+C stops watching, not the training
```

Check progress later with `tail logs/phase3_runner.out` and `ls results/`. If the VM rebooted or the
runner died, start the same `nohup` line again: finished runs are skipped, the interrupted one resumes.
Do not start it twice at the same time.

**If the VM has no internet:** run `python scripts/prepare_data.py` on a laptop, then copy the converted
data (about 2.4 GB) and the ResNet18 weights to the VM through the jump host, e.g.
`scp -r data/nyuv2 cache/torch <your VM host>:Advanced-Machine-Learning-Project/` (create
`data/` first and move `nyuv2` into it), and install packages from a pip wheel folder copied the same way.

When the 9 runs are done, commit and push the small result files from the VM exactly as in step 7
(or copy `results/` and `docs/` back to a laptop and push from there).

## Next: phases 4 and 5 (multi-task models)

Same machine setup as above. The multi-task runs need the phase 3 result files (they are in git), because
each run picks its best epoch by comparing with the single-task val numbers. Nine runs, in this order:
hard sharing and cross-stitch for seed 0, then seeds 1 and 2, then hard sharing with uncertainty weighting
(an optional extra row). Rough time on a T4: about 15 minutes per hard-sharing run and 40 per cross-stitch
run (estimate, not measured yet), so about 3.5 hours in total.

- **Your own GPU or the VM:** `git pull`, `pip install -r requirements.txt`, then
  `python scripts/run_jobs.py jobs/phase4_5_mtl.txt` (on the VM, wrap it in `nohup ... &` as above).
  It skips finished runs, resumes interrupted ones, and rebuilds the overview notebook at the end.
- **Colab:** make a new `aml_repo_dev.bundle` from the latest dev (`git pull`, then
  `git bundle create aml_repo_dev.bundle dev`), upload it to `MyDrive/aml_project/`, open
  `notebooks/phase4_5_colab.ipynb` and Run all. It zips the files to commit into
  `MyDrive/aml_project/phase4_5_mtl_results.zip`.

Then commit `results/mtl_*.json`, `docs/figures/nb_*.png` and `notebooks/project_overview.ipynb`, and push to `dev`.
