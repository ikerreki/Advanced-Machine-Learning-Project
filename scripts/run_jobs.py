"""Runs a job list one run after another, on any machine (Windows, Linux, Colab, the VM).

  python scripts/run_jobs.py jobs/phase4_5_mtl.txt

Each non-empty, non-comment line of the job file is one `python src/train.py ...` command.
- A run whose results/<name>.json already exists is skipped, and an interrupted run resumes
  from its last checkpoint, so after a crash or disconnect just start the same command again.
- At the end it rebuilds the overview notebook (notebooks/project_overview.ipynb), which also
  writes the figures to docs/figures/. Use --no_notebook to skip that.
It uses the Python that runs this script, so activate the project's environment first.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_jobs(path):
    jobs = []
    for line in Path(path).read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        args = shlex.split(line)
        if args[0] in ("python", "python3"):
            args = args[1:]
        name = re.search(r"--name\s+(\S+)", line)
        assert name, f"job without --name: {line}"
        jobs.append((name.group(1), args))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_file")
    ap.add_argument("--no_notebook", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
    env.setdefault("HF_HOME", str(ROOT / "cache" / "hf"))

    jobs = read_jobs(args.job_file)
    done = [n for n, _ in jobs if (ROOT / "results" / f"{n}.json").exists()]
    print(f"{len(jobs)} jobs, {len(done)} already done", flush=True)
    failed = []
    for name, cmd in jobs:
        if (ROOT / "results" / f"{name}.json").exists():
            print(f"skip {name} (already done)", flush=True)
            continue
        print(f"=== {name}  {time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.time()
        rc = subprocess.run([sys.executable] + cmd, env=env).returncode
        status = "done" if rc == 0 else f"FAILED (exit {rc}, see logs/)"
        print(f"=== {name} {status} in {(time.time() - t0) / 60:.1f} min", flush=True)
        if rc != 0:
            failed.append(name)

    if not args.no_notebook:
        rc = subprocess.run([sys.executable, "scripts/build_notebook.py", "--execute"], env=env).returncode
        if rc != 0:
            print("Notebook not rebuilt: run 'pip install -r requirements.txt', then "
                  "'python scripts/build_notebook.py --execute'. Training results are fine.")
    print("failed runs:", failed or "none")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
