<#
casmi26 <-> Rachel automation through WinSCP's command-line tool (WinSCP.com) and a login saved in WinSCP.
No password is stored or typed by this script: WinSCP uses the site you saved (and its password, if you chose to save it).

One-time setup:
  1. In WinSCP: New Site -> SFTP, Rachel's host name, your user name (tick "Save password" if you want unattended runs)
     -> Save, with the site name e.g. "rachel". Log in once in the WinSCP window to accept the host key.
  2. powershell -ExecutionPolicy Bypass -File hpc\rachel.ps1 setup -Site rachel      (checks that the saved login works)
Then:
  ... hpc\rachel.ps1 all        upload + verify + unpack, acceptance (must PASS), submit V1/V2/V3, wait, fetch results
  ... hpc\rachel.ps1 status     queue + progress of each run
  ... hpc\rachel.ps1 fetch      copy finished runs' fp_model.npz / training.json / history.json into data\processed\exp25\<variant>\
Steps can also be run one by one: upload | accept | train | wait
Settings: hpc\rachel.local.json (git-ignored); job ids: hpc\rachel_state.json; log: hpc\rachel.log
#>
param(
    [Parameter(Position = 0)][ValidateSet("setup", "upload", "accept", "train", "wait", "fetch", "status", "all", "ce", "exp31", "exp35")][string]$Action = "status",
    [string]$Site
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$CfgPath = "hpc\rachel.local.json"
$StatePath = "hpc\rachel_state.json"
$LogPath = "hpc\rachel.log"
$Tgz = "data\processed\casmi26_hpc_fp.tgz"
$Variants = @("V1_small", "V2_wide", "V3_deep")
$WinScp = "${env:ProgramFiles(x86)}\WinSCP\WinSCP.com"
if (-not (Test-Path $WinScp)) { $WinScp = "$env:ProgramFiles\WinSCP\WinSCP.com" }

function Log($m) { $l = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m; Write-Host $l; Add-Content -Path $LogPath -Value $l -Encoding utf8 }

function W([string[]]$lines, [string]$SiteName) {
    # run WinSCP.com commands against the saved site; returns its console output lines
    $f = [System.IO.Path]::GetTempFileName()
    @("option batch abort", "option confirm off", "open `"$SiteName`"") + $lines + @("exit") | Set-Content $f -Encoding ascii
    $out = & $WinScp /script="$f" 2>&1
    $rc = $LASTEXITCODE
    Remove-Item $f -Force
    if ($rc -ne 0) { $out | Select-Object -Last 15 | ForEach-Object { Write-Host "  winscp | $_" }; throw "WinSCP failed (exit $rc)" }
    return $out
}

if ($Action -eq "setup") {
    if (-not $Site) { throw "setup needs -Site <name of the site saved in WinSCP>" }
    if (-not (Test-Path $WinScp)) { throw "WinSCP.com not found" }
    @{ site = $Site } | ConvertTo-Json | Set-Content $CfgPath -Encoding utf8
    $o = W @("call echo LOGIN_''OK; hostname; which qsub") $Site
    $o | Select-Object -Last 4 | ForEach-Object { Write-Host "  $_" }
    if (($o -join "`n") -match "LOGIN_OK") { Write-Host "Saved WinSCP login works." } else { throw "could not run a command on Rachel through WinSCP" }
    exit 0
}

if (-not (Test-Path $CfgPath)) { throw "run setup first: hpc\rachel.ps1 setup -Site <saved WinSCP site>" }
$Cfg = Get-Content $CfgPath -Raw | ConvertFrom-Json
$SiteName = $Cfg.site
$State = if (Test-Path $StatePath) { Get-Content $StatePath -Raw | ConvertFrom-Json } else { [pscustomobject]@{} }
function SaveState { $State | ConvertTo-Json -Depth 5 | Set-Content $StatePath -Encoding utf8 }
function Invoke-Rachel([string]$cmd) {
    # run a command on the Rachel login node in a login shell (PBS tools on PATH); returns its stdout lines
    $q = $cmd.Replace("'", "'\''")
    $o = W @("call echo __B''EGIN__; bash -lc '$q'; echo __E''ND__") $SiteName
    $t = @($o | ForEach-Object { "$_".Trim() })
    $i = [array]::IndexOf($t, "__BEGIN__"); $j = [array]::LastIndexOf($t, "__END__")
    if ($i -lt 0 -or $j -lt $i) { throw "unexpected WinSCP output for: $cmd" }
    if ($j -eq $i + 1) { return @() }
    return $t[($i + 1)..($j - 1)]
}
function Queued([string]$id) { if (-not $id) { return $false }; $q = Invoke-Rachel "qstat $id 2>/dev/null | tail -n +3"; return [bool]($q -join "").Trim() }

function Upload {
    $local = (Get-FileHash $Tgz -Algorithm SHA256).Hash.ToLower()
    $remote = (Invoke-Rachel "sha256sum ~/casmi26_hpc_fp.tgz 2>/dev/null | cut -c1-64") -join ""
    if ($remote -ne $local) {
        Log "uploading $Tgz ($([int]((Get-Item $Tgz).Length/1MB)) MB)"
        W @("put -transfer=binary `"$((Resolve-Path $Tgz).Path)`" ./casmi26_hpc_fp.tgz") $SiteName | Out-Null
        $remote = (Invoke-Rachel "sha256sum ~/casmi26_hpc_fp.tgz | cut -c1-64") -join ""
        if ($remote -ne $local) { throw "uploaded file hash differs: $remote" }
    } else { Log "tarball already on Rachel (sha256 $($local.Substring(0,16)))" }
    Invoke-Rachel "mkdir -p ~/casmi26 && tar -xzf ~/casmi26_hpc_fp.tgz -C ~/casmi26 && ls ~/casmi26/hpc_payload_fp/MANIFEST.json" | Out-Null
    $venv = (Invoke-Rachel "test -f ~/envs/exp02/bin/activate && echo yes || echo no") -join ""
    Log "unpacked to ~/casmi26/hpc_payload_fp; venv ~/envs/exp02 present: $venv"
    if ($venv -ne "yes") { Log "WARNING: ~/envs/exp02 missing - jobs fall back to the conda env 'deeplearning' only" }
}

function Accept {
    if ($State.PSObject.Properties["accepted"] -and $State.accepted) { Log "acceptance already passed"; return }
    $id = (Invoke-Rachel "cd ~/casmi26/hpc_payload_fp/code && qsub hpc/rachel_acceptance.sh") -join ""
    Log "acceptance submitted: $id"
    $State | Add-Member -Force accept_job $id; SaveState
    while (Queued $id) { Start-Sleep 60 }
    $num = ($id -split "\.")[0]
    $logtxt = Invoke-Rachel "cat ~/casmi26/hpc_payload_fp/code/c26_accept.o$num 2>/dev/null || cat ~/c26_accept.o$num"
    $logtxt | Set-Content "hpc\rachel_acceptance_$num.log" -Encoding utf8
    $logtxt | Select-Object -Last 25 | ForEach-Object { Log "  | $_" }
    if (($logtxt -join "`n") -match "ACCEPTANCE PASS") {
        $State | Add-Member -Force accepted $true; SaveState
        Log "ACCEPTANCE PASS"
    } else { throw "acceptance did not pass - see hpc\rachel_acceptance_$num.log (no training submitted)" }
}

function Train {
    if (-not ($State.PSObject.Properties["accepted"] -and $State.accepted)) { throw "acceptance has not passed" }
    if (-not $State.PSObject.Properties["jobs"]) { $State | Add-Member -Force jobs ([pscustomobject]@{}) }
    foreach ($v in $Variants) {
        $done = (Invoke-Rachel "test -f ~/casmi26/runs/exp25_$v/fp_model.npz && echo yes || echo no") -join ""
        $prev = if ($State.jobs.PSObject.Properties[$v]) { $State.jobs.$v } else { $null }
        if ($done -eq "yes") { Log "$v already finished"; continue }
        if ($prev -and (Queued $prev)) { Log "$v already queued/running ($prev)"; continue }
        $id = (Invoke-Rachel "cd ~/casmi26/hpc_payload_fp/code && qsub -v CFG=hpc/configs/exp25_$v.json hpc/rachel_train_fp.sh") -join ""
        $State.jobs | Add-Member -Force $v $id; SaveState
        Log "$v submitted: $id"
    }
}

function Status {
    Invoke-Rachel "qstat -u `$USER 2>/dev/null" | ForEach-Object { Log "  qstat | $_" }
    foreach ($v in $Variants) {
        $tmpl = 'd=~/casmi26/runs/exp25_VARIANT; if [ -f $d/fp_model.npz ]; then echo DONE; else echo epochs_done $(ls $d/fp_epoch*.npz 2>/dev/null | wc -l); fi'
        $s = Invoke-Rachel ($tmpl.Replace("VARIANT", $v))
        Log "$v : $($s -join ' ')"
    }
}

function Fetch {
    $n = 0
    foreach ($v in $Variants) {
        $done = (Invoke-Rachel "test -f ~/casmi26/runs/exp25_$v/fp_model.npz && echo yes || echo no") -join ""
        if ($done -ne "yes") { continue }
        $dst = "data\processed\exp25\$v"
        New-Item -ItemType Directory -Force $dst | Out-Null
        $abs = (Resolve-Path $dst).Path
        W @("get -transfer=binary ./casmi26/runs/exp25_$v/fp_model.npz `"$abs\`"", "get -transfer=binary ./casmi26/runs/exp25_$v/training.json `"$abs\`"",
            "get -transfer=binary ./casmi26/runs/exp25_$v/history.json `"$abs\`"") $SiteName | Out-Null
        $want = (Get-Content "$dst\training.json" -Raw | ConvertFrom-Json).fp_model_sha256
        $got = (Get-FileHash "$dst\fp_model.npz" -Algorithm SHA256).Hash.ToLower()
        if ($want -ne $got) { throw "$v fp_model.npz hash mismatch after copy" }
        Log "$v fetched to $dst (sha256 $($got.Substring(0,12)))"; $n++
    }
    return $n
}

function WaitAll {
    while ($true) {
        $pending = @()
        foreach ($v in $Variants) {
            $done = (Invoke-Rachel "test -f ~/casmi26/runs/exp25_$v/fp_model.npz && echo yes || echo no") -join ""
            if ($done -eq "yes") { continue }
            $q = (Invoke-Rachel "qstat -u `$USER 2>/dev/null | grep -c c26_fp || true") -join ""
            $pending += $v
            if ([int]$q -eq 0) { Log "$v not finished and no c26_fp job queued - check: hpc\rachel.ps1 status"; return }
        }
        if (-not $pending) { Log "all variants finished"; return }
        Log ("waiting for: " + ($pending -join ", "))
        Start-Sleep 900
    }
}

function CeAll {
    $code = "./casmi26/hpc_payload_fp/code"
    $files = @(@("src\casmi\cembed.py", "casmi/cembed.py"), @("hpc\train_contrastive_torch.py", "hpc/train_contrastive_torch.py"),
               @("hpc\rachel_train_ce.sh", "hpc/rachel_train_ce.sh"), @("hpc\configs\exp29_C1.json", "hpc/configs/exp29_C1.json"))
    $cmds = @()
    foreach ($f in $files) { $cmds += "put -transfer=binary `"$((Resolve-Path $f[0]).Path)`" $code/$($f[1])" }
    W $cmds $SiteName | Out-Null
    foreach ($f in $files) {
        $l = (Get-FileHash $f[0] -Algorithm SHA256).Hash.ToLower()
        $r = (Invoke-Rachel "sha256sum ~/casmi26/hpc_payload_fp/code/$($f[1]) | cut -c1-64") -join ""
        if ($r -ne $l) { throw "upload mismatch for $($f[1])" }
    }
    Invoke-Rachel "sed -i 's/\r`$//' ~/casmi26/hpc_payload_fp/code/hpc/rachel_train_ce.sh" | Out-Null
    Log "exp29 code pushed (sha256 verified)"
    $v3 = (Invoke-Rachel "sha256sum ~/casmi26/runs/exp25_V3_deep/fp_model.npz | cut -c1-64") -join ""
    if (-not $v3.StartsWith("dc3719b13aec")) { throw "V3_deep weights on Rachel missing or changed: $v3" }
    if (-not ($State.PSObject.Properties["ce_smoke_ok"] -and $State.ce_smoke_ok)) {
        $id = (Invoke-Rachel "cd ~/casmi26/hpc_payload_fp/code && qsub -v CFG=hpc/configs/exp29_C1.json,SMOKE=300 hpc/rachel_train_ce.sh") -join ""
        Log "exp29 smoke submitted: $id"
        while (Queued $id) { Start-Sleep 60 }
        $num = ($id -split "\.")[0]
        $o = Invoke-Rachel "cat ~/casmi26/hpc_payload_fp/code/c26_ce.o$num 2>/dev/null || cat ~/c26_ce.o$num"
        $o | Set-Content "hpc\rachel_ce_smoke_$num.log" -Encoding utf8
        $o | Select-Object -Last 12 | ForEach-Object { Log "  | $_" }
        if (-not (($o -join "`n") -match "smoke monitor loss")) { throw "exp29 smoke test failed - see hpc\rachel_ce_smoke_$num.log" }
        $State | Add-Member -Force ce_smoke_ok $true; SaveState
    }
    $done = (Invoke-Rachel "test -f ~/casmi26/runs/exp29_C1/ce_model.npz && echo yes || echo no") -join ""
    if ($done -ne "yes") {
        $prev = if ($State.PSObject.Properties["ce_job"]) { $State.ce_job } else { $null }
        if (-not ($prev -and (Queued $prev))) {
            $id = (Invoke-Rachel "cd ~/casmi26/hpc_payload_fp/code && qsub -v CFG=hpc/configs/exp29_C1.json hpc/rachel_train_ce.sh") -join ""
            $State | Add-Member -Force ce_job $id; SaveState
            Log "exp29_C1 submitted: $id"
        }
        while ($true) {
            $done = (Invoke-Rachel "test -f ~/casmi26/runs/exp29_C1/ce_model.npz && echo yes || echo no") -join ""
            if ($done -eq "yes") { break }
            $q = (Invoke-Rachel "qstat -u `$USER 2>/dev/null | grep -c c26_ce || true") -join ""
            $ep = (Invoke-Rachel "ls ~/casmi26/runs/exp29_C1/ce_epoch*.npz 2>/dev/null | wc -l") -join ""
            if ([int]$q -eq 0) { Log "exp29_C1 not finished and no c26_ce job queued (epochs done $ep) - check the job log"; return }
            Log "exp29_C1 running: epochs done $ep"
            Start-Sleep 600
        }
    }
    $dst = "data\processed\exp29\C1"
    New-Item -ItemType Directory -Force $dst | Out-Null
    $abs = (Resolve-Path $dst).Path
    W @("get -transfer=binary ./casmi26/runs/exp29_C1/ce_model.npz `"$abs\`"", "get -transfer=binary ./casmi26/runs/exp29_C1/training.json `"$abs\`"",
        "get -transfer=binary ./casmi26/runs/exp29_C1/history.json `"$abs\`"") $SiteName | Out-Null
    $want = (Get-Content "$dst\training.json" -Raw | ConvertFrom-Json).ce_model_sha256
    $got = (Get-FileHash "$dst\ce_model.npz" -Algorithm SHA256).Hash.ToLower()
    if ($want -ne $got) { throw "exp29 ce_model.npz hash mismatch after copy" }
    Log "exp29_C1 fetched to $dst (sha256 $($got.Substring(0,12)))"
    Log "CE DONE"
}

function Exp31Run([string]$name, [string]$script, [string]$jobtag, [string]$artifact) {
    # submit (unless finished or queued) and wait for ~/casmi26/runs/<name>/<artifact>
    $done = (Invoke-Rachel "test -f ~/casmi26/runs/$name/$artifact && echo yes || echo no") -join ""
    if ($done -eq "yes") { Log "$name already finished"; return }
    $key = "job_$name"
    $prev = if ($State.PSObject.Properties[$key]) { $State.$key } else { $null }
    if (-not ($prev -and (Queued $prev))) {
        $id = (Invoke-Rachel "cd ~/casmi26/hpc_payload_fp/code && qsub -v CFG=hpc/configs/$name.json hpc/$script") -join ""
        $State | Add-Member -Force $key $id; SaveState
        Log "$name submitted: $id"
    }
    while ($true) {
        $done = (Invoke-Rachel "test -f ~/casmi26/runs/$name/$artifact && echo yes || echo no") -join ""
        if ($done -eq "yes") { Log "$name finished"; return }
        $q = (Invoke-Rachel "qstat -u `$USER 2>/dev/null | grep -c $jobtag || true") -join ""
        $ep = (Invoke-Rachel "ls ~/casmi26/runs/$name/*epoch*.npz 2>/dev/null | wc -l") -join ""
        if ([int]$q -eq 0) { throw "$name not finished and no $jobtag job queued (epochs done $ep) - check the job log" }
        Log "$name running: epoch files $ep"
        Start-Sleep 600
    }
}

function Exp31Fetch([string]$name, [string]$dst, [string]$npz, [string]$shaKey) {
    New-Item -ItemType Directory -Force $dst | Out-Null
    $abs = (Resolve-Path $dst).Path
    W @("get -transfer=binary ./casmi26/runs/$name/$npz `"$abs\`"", "get -transfer=binary ./casmi26/runs/$name/training.json `"$abs\`"",
        "get -transfer=binary ./casmi26/runs/$name/history.json `"$abs\`"") $SiteName | Out-Null
    $want = (Get-Content "$dst\training.json" -Raw | ConvertFrom-Json).$shaKey
    $got = (Get-FileHash "$dst\$npz" -Algorithm SHA256).Hash.ToLower()
    if ($want -ne $got) { throw "$name $npz hash mismatch after copy" }
    Log "$name fetched to $dst (sha256 $($got.Substring(0,12)))"
}

function Exp31S1 {
    # exp31 S1: V3b (exp25 V3_deep spec) then C1b (exp29 C1 spec from V3b), both on exp31_rows (E11 families blocked)
    $pay = "./casmi26/hpc_payload_fp"
    $files = @(@("data\processed\exp31\hpc_rows\train_rows.npy", "exp31_rows/train_rows.npy"), @("data\processed\exp31\hpc_rows\monitor_rows.npy", "exp31_rows/monitor_rows.npy"),
               @("data\processed\exp31\hpc_rows\rows_info.json", "exp31_rows/rows_info.json"), @("hpc\configs\exp31_V3b.json", "code/hpc/configs/exp31_V3b.json"))
    Invoke-Rachel "mkdir -p ~/casmi26/hpc_payload_fp/exp31_rows" | Out-Null
    $cmds = @(); foreach ($f in $files) { $cmds += "put -transfer=binary `"$((Resolve-Path $f[0]).Path)`" $pay/$($f[1])" }
    W $cmds $SiteName | Out-Null
    foreach ($f in $files) {
        $l = (Get-FileHash $f[0] -Algorithm SHA256).Hash.ToLower()
        $r = (Invoke-Rachel "sha256sum ~/casmi26/hpc_payload_fp/$($f[1]) | cut -c1-64") -join ""
        if ($r -ne $l) { throw "upload mismatch for $($f[1])" }
    }
    Log "exp31 rows and V3b config pushed (sha256 verified)"
    Exp31Run "exp31_V3b" "rachel_train_fp.sh" "c26_fp" "fp_model.npz"
    Exp31Fetch "exp31_V3b" "data\processed\exp31\V3b" "fp_model.npz" "fp_model_sha256"
    & ".venv\Scripts\python.exe" "experiments\exp31\make_c1b_config.py"
    if ($LASTEXITCODE -ne 0) { throw "C1b config not written" }
    W @("put -transfer=binary `"$((Resolve-Path 'hpc\configs\exp31_C1b.json').Path)`" $pay/code/hpc/configs/exp31_C1b.json") $SiteName | Out-Null
    $l = (Get-FileHash "hpc\configs\exp31_C1b.json" -Algorithm SHA256).Hash.ToLower()
    $r = (Invoke-Rachel "sha256sum ~/casmi26/hpc_payload_fp/code/hpc/configs/exp31_C1b.json | cut -c1-64") -join ""
    if ($r -ne $l) { throw "upload mismatch for exp31_C1b.json" }
    Exp31Run "exp31_C1b" "rachel_train_ce.sh" "c26_ce" "ce_model.npz"
    Exp31Fetch "exp31_C1b" "data\processed\exp31\C1b" "ce_model.npz" "ce_model_sha256"
    Log "EXP31 S1 DONE"
}

function Exp35S1 {
    # exp35 S1: V3c (exp25 V3_deep spec) then C1c (exp29 C1 spec from V3c), both on exp35_rows (E5/TRPa/TRPb + E11 families blocked)
    $pay = "./casmi26/hpc_payload_fp"
    $files = @(@("data\processed\exp35\hpc_rows\train_rows.npy", "exp35_rows/train_rows.npy"), @("data\processed\exp35\hpc_rows\monitor_rows.npy", "exp35_rows/monitor_rows.npy"),
               @("data\processed\exp35\hpc_rows\rows_info.json", "exp35_rows/rows_info.json"), @("hpc\configs\exp35_V3c.json", "code/hpc/configs/exp35_V3c.json"))
    Invoke-Rachel "mkdir -p ~/casmi26/hpc_payload_fp/exp35_rows" | Out-Null
    $cmds = @(); foreach ($f in $files) { $cmds += "put -transfer=binary `"$((Resolve-Path $f[0]).Path)`" $pay/$($f[1])" }
    W $cmds $SiteName | Out-Null
    foreach ($f in $files) {
        $l = (Get-FileHash $f[0] -Algorithm SHA256).Hash.ToLower()
        $r = (Invoke-Rachel "sha256sum ~/casmi26/hpc_payload_fp/$($f[1]) | cut -c1-64") -join ""
        if ($r -ne $l) { throw "upload mismatch for $($f[1])" }
    }
    Log "exp35 rows and V3c config pushed (sha256 verified)"
    Exp31Run "exp35_V3c" "rachel_train_fp.sh" "c26_fp" "fp_model.npz"
    Exp31Fetch "exp35_V3c" "data\processed\exp35\V3c" "fp_model.npz" "fp_model_sha256"
    & ".venv\Scripts\python.exe" "experiments\exp35\make_c1c_config.py"
    if ($LASTEXITCODE -ne 0) { throw "C1c config not written" }
    W @("put -transfer=binary `"$((Resolve-Path 'hpc\configs\exp35_C1c.json').Path)`" $pay/code/hpc/configs/exp35_C1c.json") $SiteName | Out-Null
    $l = (Get-FileHash "hpc\configs\exp35_C1c.json" -Algorithm SHA256).Hash.ToLower()
    $r = (Invoke-Rachel "sha256sum ~/casmi26/hpc_payload_fp/code/hpc/configs/exp35_C1c.json | cut -c1-64") -join ""
    if ($r -ne $l) { throw "upload mismatch for exp35_C1c.json" }
    Exp31Run "exp35_C1c" "rachel_train_ce.sh" "c26_ce" "ce_model.npz"
    Exp31Fetch "exp35_C1c" "data\processed\exp35\C1c" "ce_model.npz" "ce_model_sha256"
    Log "EXP35 S1 DONE"
}

switch ($Action) {
    "upload" { Upload }
    "accept" { Accept }
    "train" { Train }
    "wait" { WaitAll }
    "fetch" { Fetch | Out-Null }
    "status" { Status }
    "all" { Upload; Accept; Train; Status; WaitAll; Fetch | Out-Null; Status; Log "ALL DONE" }
    "ce" { CeAll }
    "exp31" { Exp31S1 }
    "exp35" { Exp35S1 }
}
