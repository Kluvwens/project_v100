# Copy a V100 snapshot (any time, the bot can keep working) to a fresh private staging directory and verify before publishing.
param([string]$Server = "alara@v100.local")
$ErrorActionPreference = "Stop"
$setup = $PSScriptRoot
$root = Join-Path (Split-Path -Parent $setup) "server-backup"
$name = (Get-Date -Format "yyyy-MM-dd_HHmmss") + "_" + [guid]::NewGuid().ToString("N").Substring(0,8)
$stage = Join-Path $root "$name.partial"
$dest = Join-Path $root $name
$tgz = Join-Path $stage "backup.tgz"
New-Item -ItemType Directory -Path $stage -Force | Out-Null

function Invoke-BackupStep($what, [scriptblock]$cmd) {
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" }
}

$remote = Invoke-BackupStep "Creating remote staging directory" { ssh $Server "umask 077; mktemp -d /tmp/v100-backup.XXXXXXXX" }
if ($remote -isnot [string] -or $remote -cnotmatch '^/tmp/v100-backup\.[a-zA-Z0-9]{8}$') { throw "Unexpected staging path" }
try {
    Invoke-BackupStep "Uploading collector" { scp -q "$setup\backup-collect.sh" "${Server}:$remote/collect.sh" }
    Invoke-BackupStep "Collecting" { ssh $Server "bash '$remote/collect.sh' '$remote'" }
    Invoke-BackupStep "Downloading archive" { scp -q "${Server}:$remote/backup.tgz" $tgz }
    Invoke-BackupStep "Downloading checksum" { scp -q "${Server}:$remote/sha256" "$stage\sha256" }
    $digest = (Get-Content -LiteralPath "$stage\sha256" -Raw).Split(' ')[0]
    if ($digest -ne (Get-FileHash -LiteralPath $tgz -Algorithm SHA256).Hash) { throw "Archive checksum mismatch" }
    Invoke-BackupStep "Unpacking" { & "$env:SystemRoot\System32\tar.exe" -xzf $tgz -C $stage }
    foreach ($path in @("discord-bot\config.toml","discord-bot\state.json","discord-bot\jobs.jsonl","discord-bot\bot.py",
                        "versions\comfyui-commit.txt","system\v100-bot.service","system\fancurve.service","fancurve\fancurve.json",
                        "llm\bench\qwen4_bench.py","h3attn\build.py","start-comfy.sh","versions\llm-files.tsv")) {
        if ((Get-Item -LiteralPath (Join-Path $stage $path)).Length -le 0) { throw "Missing or empty $path" }
    }
    $state = Get-Content -LiteralPath "$stage\discord-bot\state.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($state.jobs -isnot [array]) { throw "Bad state.json in the backup" }
    if (Get-ChildItem -LiteralPath $stage -Recurse -Force -Filter "token.txt*") { throw "Token in backup" }
    Remove-Item -LiteralPath $tgz
    Rename-Item -LiteralPath $stage -NewName $name
} finally {
    Invoke-BackupStep "Removing remote staging files" {
        ssh $Server "rm -f -- '$remote/backup.tgz' '$remote/sha256' '$remote/collect.sh' && rmdir -- '$remote'"
    }
}

# Keep the private patch in the backup. Only publish the historical inventory files to the checkout.
$versions = Join-Path $setup "server-versions"
New-Item -ItemType Directory -Force -Path $versions | Out-Null
foreach ($file in @("versions.txt","bot-venv-freeze.txt","comfyui-venv-freeze.txt","llm-files.tsv","model-files.tsv")) {
    Copy-Item -LiteralPath (Join-Path "$dest\versions" $file) -Destination $versions -Force
}
$files = Get-ChildItem -LiteralPath $dest -Recurse -File
"{0} files, {1:N1} MB in {2}" -f $files.Count, (($files | Measure-Object Length -Sum).Sum / 1MB), $dest
