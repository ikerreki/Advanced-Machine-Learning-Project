# Phase 3 on a Windows machine with an NVIDIA GPU: trains the 9 single-task baselines
# (3 tasks x 3 seeds) one after another, then writes the results table.
# Runs that already have results\<name>.json are skipped; a run that was interrupted
# resumes from checkpoints\<name>\last.pt. So after any crash, just run this again.
#
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File scripts\run_phase3.ps1
param([int[]]$Seeds = @(0, 1, 2), [string[]]$Tasks = @("seg", "depth", "normal"))
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:TORCH_HOME = "$PWD\cache\torch"
$py = ".\.venv\Scripts\python.exe"
foreach ($seed in $Seeds) {
    foreach ($task in $Tasks) {
        $name = "single_${task}_seed$seed"
        if (Test-Path "results\$name.json") { Write-Host "skip $name (already done)"; continue }
        Write-Host "=== $name  $(Get-Date -Format T)"
        & $py src\train.py --name $name --model single --tasks $task --seed $seed
        if ($LASTEXITCODE -ne 0) { Write-Host "FAILED $name (see logs\)" }
    }
}
& $py src\analysis\summarize.py
# Rebuild the overview notebook with the new results (needs the notebook packages from requirements.txt).
& $py scripts\build_notebook.py --execute
if ($LASTEXITCODE -ne 0) { Write-Host "Notebook not rebuilt: run 'pip install -r requirements.txt', then 'python scripts\build_notebook.py --execute'. Training results are fine." }
