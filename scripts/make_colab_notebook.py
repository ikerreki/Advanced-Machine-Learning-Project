"""Makes a Colab notebook for any job list, from the phase 3 Colab notebook Joan wrote.

  python scripts/make_colab_notebook.py jobs/phase4_5_mtl.txt notebooks/phase4_5_colab.ipynb "Phases 4 and 5: multi-task models"

The setup cells (GPU check, Drive, code from a git bundle, packages, data, tests, smoke test) are kept as
they are. The training cell runs every line of the job file instead of the fixed single-task loop, and the
results cells rebuild the overview notebook and zip the new files for committing.
Checkpoints and logs live on Drive, and result files are copied to Drive after every run, so after a
disconnect "Run all" continues where it stopped.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "notebooks" / "phase3_colab.ipynb"


def main(job_file, out, title):
    nb = nbf.read(TEMPLATE, 4)
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    tag = Path(job_file).stem

    nb.cells[0].source = f"""# {title} (Colab)

Runs every job in `{job_file}` from the dev branch on a Colab GPU, with the same protocol as the baselines.
Same setup as `notebooks/phase3_colab.ipynb`: the code comes from `aml_repo_dev.bundle` (a git bundle of dev,
**made after pulling the latest dev**, so it includes the phase 3 results that multi-task runs need to pick
their best epoch), and data, checkpoints, logs and results live in Google Drive (`MyDrive/aml_project/`).
After a disconnect, "Run all" again: finished runs are skipped and the interrupted one resumes."""
    nb.cells[1].source = f'''# ---- Settings ----
BRANCH = "dev"
JOB_FILE = "{job_file}"            # one `python src/train.py ...` per line
DRIVE_DIR = "/content/drive/MyDrive/aml_project"
BUNDLE = f"{{DRIVE_DIR}}/aml_repo_dev.bundle"
REPO_DIR = "/content/Advanced-Machine-Learning-Project"'''

    src = nb.cells[8].source
    src = src.replace('''    for rel in ("docs/results_phase3.md", "docs/phase0_environment.md"):''',
                      '''    for rel in ("docs/phase0_environment.md", "notebooks/project_overview.ipynb"):''')
    src = src.replace('''    for pattern in ("docs/tables/phase3_*", "docs/figures/phase3_*"):''',
                      '''    for pattern in ("docs/figures/nb_*",):''')
    src = src.replace('''print("results already on Drive:", sorted(p.name for p in (REPO / "results").glob("single_*.json")) or "none")''',
                      '''print("results available:", sorted(p.name for p in (REPO / "results").glob("*.json")))''')
    assert "notebooks/project_overview.ipynb" in src and "nb_*" in src, "phase 3 notebook changed; update this script"
    nb.cells[8].source = src

    nb.cells[14].source = f"""## Training
Runs the lines of `{job_file}` one after another. Runs that already have a results file are skipped, and an
interrupted run resumes from its last checkpoint (every 5 epochs). On a T4 training runs in fp32."""
    nb.cells[15].source = '''import os, time
sys.path.insert(0, str(REPO / "scripts"))
from run_jobs import read_jobs

env = dict(os.environ, TORCH_HOME=str(REPO / "cache" / "torch"), HF_HOME=str(REPO / "cache" / "hf"),
           PYTHONUNBUFFERED="1")
jobs = read_jobs(REPO / JOB_FILE)
print(len(jobs), "jobs:", [n for n, _ in jobs])

failed = []
for name, cmd in jobs:
    if (REPO / "results" / f"{name}.json").exists():
        print(f"skip {name} (already done)")
        continue
    print(f"=== {name} {time.strftime('%H:%M:%S')}", flush=True)
    t0 = time.time()
    p = subprocess.Popen([sys.executable] + cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        failed.append(name)
        print(f"FAILED {name} (see logs/ on Drive)")
    else:
        print(f"=== {name} done in {(time.time() - t0) / 60:.1f} min")
    backup_results()

print("failed runs:", failed or "none")'''
    nb.cells[16].source = "## Results\nRebuilds the overview notebook with the new results (its figures go to `docs/figures/nb_*.png`)."
    nb.cells[17].source = '''!python scripts/build_notebook.py --execute
backup_results()
print("copied to", DRIVE / "docs")'''
    nb.cells[19].source = f'''import zipfile
names = [n for n, _ in read_jobs(REPO / JOB_FILE)]
files = [REPO / "results" / f"{{n}}.json" for n in names if (REPO / "results" / f"{{n}}.json").exists()]
files += list(REPO.glob("docs/figures/nb_*.png"))
files += [REPO / f for f in ("notebooks/project_overview.ipynb", "docs/phase0_environment.md") if (REPO / f).exists()]
zip_path = DRIVE / "{tag}_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, p.relative_to(REPO).as_posix())
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
print(f"{{len(files)}} files -> {{zip_path}} (trained on commit {{commit}})")
for p in sorted(files):
    print("  ", p.relative_to(REPO).as_posix())'''
    nbf.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
