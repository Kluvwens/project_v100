# Copy the V100 server's small, irreplaceable state to this PC: server-backup\<date>\ in the project folder.
# Run from anywhere:   powershell -ExecutionPolicy Bypass -File E:\desktop\ClaudeProjects\project_v100\setup\backup-server.ps1
#
# What it takes (about 10 MB): the bot's config, job log and old code backups, the temperature log, ComfyUI's
# settings and sidebar workflows, the custom nodes, the built attention kernel, every script in the server's home
# folder, the systemd units, and version lists (pip freeze of both venvs, ComfyUI commit, driver, installed model
# files). What it leaves: models, venvs, outputs, and the Discord token. See backup-collect.sh.
# It also refreshes setup\server-versions\, which is in git, so "git diff" shows what changed on the server.
param([string]$Server = "alara@v100.local")
$ErrorActionPreference = "Stop"
$setup = $PSScriptRoot
$root = Split-Path -Parent $setup
$dest = Join-Path $root ("server-backup\" + (Get-Date -Format "yyyy-MM-dd_HHmm"))
$tgz = Join-Path $root "server-backup\v100-backup.tgz"
New-Item -ItemType Directory -Force $dest | Out-Null

function Run($what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" }
}

Run "copying the collect script" { scp -q "$setup\backup-collect.sh" "${Server}:backup-collect.sh" }
Run "packing on the server" { ssh $Server "bash ~/backup-collect.sh" }
Run "downloading" { scp -q "${Server}:/tmp/v100-backup.tgz" $tgz }
Run "cleaning up on the server" { ssh $Server "rm -f /tmp/v100-backup.tgz" }
Run "unpacking" { tar -xzf $tgz -C $dest }
Remove-Item $tgz

$versions = Join-Path $setup "server-versions"
New-Item -ItemType Directory -Force $versions | Out-Null
Copy-Item (Join-Path $dest "versions\*") $versions -Force

$files = Get-ChildItem $dest -Recurse -File
"{0} files, {1:N1} MB in {2}" -f $files.Count, (($files | Measure-Object Length -Sum).Sum / 1MB), $dest
