# Removes d4r from a game on native Windows (the Windows counterpart of uninstall.sh): beside the release's d4r\, or
# inside an ASI add-on's d4r\ beside d4r.asi. Asks for one of two kinds of uninstall:
#   partial  d4r in this game only. The shared cache (%LOCALAPPDATA%\d4r: NVIDIA's DLLs, the engine models, the
#            Python for the model builder, the DLSS-G kernels) stays, so other games with d4r keep working and
#            installing again is quick.
#   full     the same, plus that cache. Other games with d4r then need install.cmd again for Frame Generation (their
#            d4r.ini points at kernels in it). Its share-id stays: without it, times shared from the D4R tab could
#            not be deleted any more.
# What is d4r's: d4r\ as a whole; beside it, the files listed with their SHA-256 in d4r\package-files.sha256 (the
# release zip) and d4r\installed-files.sha256 (what install.cmd added), each removed only while it still has that
# content. OptiScaler.ini, which OptiScaler and install.cmd rewrite, goes with the OptiScaler that came with d4r.
# The plugin package (d4r.asi in the plugin folder of an OptiScaler the user already had): d4r.asi and d4r\ there, and
# d4r's keys in OptiScaler.ini go back to what they were (d4r\plugin-install.txt). OptiScaler and other plugins stay.
# Run uninstall.cmd (double-click), or: powershell -ExecutionPolicy Bypass -File uninstall.ps1 [options] [folder]
[CmdletBinding()]
param(
    [switch]$Partial,   # d4r in this game only; keep the shared cache (the default with -Yes)
    [switch]$Full,      # also delete the shared cache (%LOCALAPPDATA%\d4r, or D4R_CACHE_DIR)
    [switch]$Yes,       # do not ask (also the behaviour without a console)
    [switch]$DryRun,    # only list what would be removed
    [string]$Folder = $PSScriptRoot,
    [Alias('Game')][string]$GamePath   # plugin package: the game's folder, when it is not above this script's
)
if (-not $Folder) { $Folder = Split-Path -Parent $MyInvocation.MyCommand.Path }
$ErrorActionPreference = 'Stop'

function Fail([string]$Message) { Write-Host "uninstall.ps1: $Message" -ForegroundColor Red; exit 1 }
function Sha256([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Interactive { -not $Yes -and [Environment]::UserInteractive -and -not [Console]::IsInputRedirected }
function Ask([string]$Question, [bool]$Default) {
    if (-not (Interactive)) { return $Default }
    while ($true) {
        $answer = (Read-Host "$Question [$(if ($Default) { 'Y/n' } else { 'y/N' })]").Trim().ToLowerInvariant()
        if ($answer -eq '') { return $Default }
        if ($answer.StartsWith('y')) { return $true }
        if ($answer.StartsWith('n')) { return $false }
        Write-Host '  Please answer y or n (or press Enter for the default).'
    }
}
# FILE contains TEXT (ASCII, any case): how a DLL is told apart from the game's own
function Has([string]$Path, [string]$Text) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($Path)).IndexOf($Text, [StringComparison]::OrdinalIgnoreCase) -ge 0
}
function Inside([string]$Path, [string]$Dir) {
    $Path.StartsWith($Dir.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase) -or $Path -eq $Dir
}

if ($Partial -and $Full) { Fail 'choose -Partial or -Full, not both' }
$Root = (Resolve-Path -LiteralPath $Folder).Path
$Runtime = Join-Path $Root 'd4r'
if (Test-Path -LiteralPath (Join-Path $Root 'd4r.ini')) { $Runtime = $Root }
$PluginHelper = Join-Path $Runtime 'optiscaler_plugin.ps1'
$Plugin = Test-Path -LiteralPath $PluginHelper
if (-not $Plugin -and (-not (Test-Path -LiteralPath (Join-Path $Runtime 'nvngx.dll')) -or -not (Test-Path -LiteralPath (Join-Path $Runtime 'd4r.ini')))) {
    Fail "no d4r runtime found in $Root"
}
$Base = Split-Path -Parent $Runtime   # the release folder, the one holding d4r\
$Packages = @()   # plugin: extracted packages inside the game folder, removed too
if ($Plugin) {
    . $PluginHelper
    # run from the installed plugin (d4r\uninstall.cmd), or from an extracted package, which may be anywhere
    $PluginGame = $(if ($GamePath) { Find-GameIn $GamePath } else { Find-GameAbove $Base })
    $installed = $Root -eq $Runtime -or (Test-Path -LiteralPath (Join-Path $Runtime $RecordName))
    if (-not $PluginGame -and $installed) {
        # a plugin folder outside the game: the INI the installer changed names it
        $PluginGame = Read-Record $Runtime | ForEach-Object { $_ } | Where-Object { $_[0] -eq 'ini' -and (Is-File $_[1]) } |
            ForEach-Object { Split-Path -Parent $_[1] } | Select-Object -First 1
    }
    if (-not $installed) {
        if (-not $PluginGame -and -not $GamePath) { $PluginGame = Ask-Game }
        if (-not $PluginGame) { Fail 'which game? Run uninstall.cmd in the game''s OptiScaler\plugins\d4r folder, or: uninstall.cmd -Game "C:\path\to\the game"' }
        $target = Plugin-Folder $PluginGame (Read-Ini (Join-Path $PluginGame 'OptiScaler.ini'))
        if ((Is-File (Join-Path $target 'd4r.asi')) -or (Is-Dir (Join-Path $target 'd4r'))) {
            if (-not (Is-Same $target $Base) -and (Is-Inside $Base $PluginGame)) { $Packages += $Base }
            $Base = $target
            $Runtime = Join-Path $Base 'd4r'
        } elseif (-not (Is-Inside $Base $PluginGame)) { Fail "d4r is not installed in $PluginGame (no d4r.asi in $target)" }
    }
    $Packages += @(Read-Record $Runtime | ForEach-Object { $_ } | Where-Object { $_[0] -eq 'package' -and (Is-File (Join-Path $_[1] 'd4r\optiscaler_plugin.ps1')) } | ForEach-Object { $_[1] })
    foreach ($f in @(Join-Path $Base 'd4r.asi') + @(Get-Dlls $Runtime)) {
        if (-not $DryRun -and (In-Use $f)) { Fail "$f is in use. Close the game, then run this again. Nothing was changed." }
    }
    # this may run in the folder it removes
    [Environment]::CurrentDirectory = $Base
    Set-Location -LiteralPath $Base
} elseif ($GamePath) { Fail '-Game is for the plugin package (d4r.asi)' }
$Cache = if ($env:D4R_CACHE_DIR) { $env:D4R_CACHE_DIR } else { Join-Path $env:LOCALAPPDATA 'd4r' }

# The plan: paths to remove, files to restore (backup -> destination), INIs whose d4r route is reset, and notes.
$Remove = New-Object 'Collections.Generic.List[string]'
$Planned = New-Object 'Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
$Restore = New-Object 'Collections.Generic.List[object]'
$Inis = New-Object 'Collections.Generic.List[string]'
$Notes = New-Object 'Collections.Generic.List[string]'
function Plan([string]$Path) {
    if ((Test-Path -LiteralPath $Path) -and $Planned.Add($Path)) { $Remove.Add($Path) }
}
function Planned-Dir([string]$Path) {   # PATH or a folder above it is already being removed
    for ($d = $Path; $d; $d = Split-Path -Parent $d) { if ($Planned.Contains($d)) { return $true } }
    return $false
}

$Asi = $Plugin -or (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $Runtime) 'd4r.asi'))
$Undo = @()   # plugin: d4r's keys in OptiScaler.ini
if ($Asi) {
    # --- ASI: d4r.asi + d4r\ in OptiScaler's plugin folder; the installer may have put a D3D12 pair beside the game -
    $PluginDir = Split-Path -Parent $Runtime
    Plan (Join-Path $PluginDir 'd4r.asi')
    $Game = $null
    for ($d = $PluginDir; $d; $d = Split-Path -Parent $d) {
        if (Test-Path -LiteralPath (Join-Path $d 'OptiScaler.ini')) { $Game = $d; break }
    }
    if ($Plugin -and $PluginGame) { $Game = $PluginGame }
    if ($Game) {
        foreach ($name in 'd3d12.dll', 'd4r12core.dll') {
            $dst = Join-Path $Game $name
            # the oldest backup that is not one of d4r's own (an update backs up the previous d4r version too)
            $original = $null
            foreach ($backup in @(Get-ChildItem -LiteralPath $Game -Filter "$name.d4r-backup*" -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime)) {
                if (-not $original -and $name -eq 'd3d12.dll' -and -not (Has $backup.FullName 'd4r12core')) { $original = $backup.FullName }
                else { Plan $backup.FullName }
            }
            if ($original) { $Restore.Add(@($original, $dst)); [void]$Planned.Add($dst) }
            elseif ($name -eq 'd4r12core.dll' -or (Has $dst 'd4r12core')) { Plan $dst }
        }
        # OptiScaler.ini routes NvngxPath to d4r.asi, or with Frame Generation to d4r's DLSS-G host: back to auto
        $ini = Join-Path $Game 'OptiScaler.ini'
        if ($Plugin) { $Undo = @(Plan-IniUndo $Runtime $Game) }
        else {
        $route = (Select-String -LiteralPath $ini -Pattern '^\s*NvngxPath\s*=\s*(.*)$' | Select-Object -Last 1)
        if ($route) {
            $value = $route.Matches[0].Groups[1].Value.Trim().Replace('/', '\').ToLowerInvariant()
            if ($value.EndsWith('d4r.asi') -or $value.Contains('\d4r\fg\dlssg\')) { $Inis.Add($ini) }
        }
        }
    } else {
        $Notes.Add("no OptiScaler.ini found above $PluginDir; only the plugin folder's d4r files are removed")
        $Game = $PluginDir
    }
    Plan $Runtime
    foreach ($package in $Packages) { Plan (Join-Path $package 'd4r.asi'); Plan (Join-Path $package 'd4r') }
} else {
    # --- the release: OptiScaler as dxgi.dll and d4r\ in the game folder --------------------------------------------
    $Game = Split-Path -Parent $Runtime
    Plan $Runtime
}

# --- the file lists: the release's files and what install.cmd added, each removed while it still matches ----------
# A line is "SHA256  PATH", PATH relative to the release folder or absolute, with / or \. A path listed more than
# once (installs of different versions) is d4r's if it matches any of its hashes.
$Sums = @{}
$Listed = New-Object 'Collections.Generic.List[string]'
$Lists = @(@((Join-Path $Runtime 'package-files.sha256'), $Base), @((Join-Path $Runtime 'installed-files.sha256'), $Base))
foreach ($package in $Packages) { $Lists += , @((Join-Path $package 'd4r\package-files.sha256'), $package) }
foreach ($entry in $Lists) {
    $list, $from = $entry
    if (-not (Test-Path -LiteralPath $list)) { continue }
    foreach ($line in [IO.File]::ReadAllLines($list)) {
        if ($line -notmatch '^([0-9a-f]{64})  (.+)$') { continue }
        $sum = $Matches[1]; $path = $Matches[2].Replace('/', '\')
        if (-not [IO.Path]::IsPathRooted($path)) { $path = Join-Path $from $path }
        if ((Inside $path $Runtime) -or ((Split-Path -Leaf $path) -like '*.d4r-backup*')) { continue }
        $key = $path.ToLowerInvariant()
        if (-not $Sums.ContainsKey($key)) { $Sums[$key] = @(); $Listed.Add($path) }
        $Sums[$key] += $sum
    }
}
$HaveLists = $Listed.Count -gt 0
# The OptiScaler that came with d4r: dxgi.dll as the release shipped it (or, from a release without the lists, a
# dxgi.dll that is OptiScaler). It takes its INI, log and folder along, whatever they hold now.
$dxgi = Join-Path $Game 'dxgi.dll'
if (-not $Asi -and (Test-Path -LiteralPath $dxgi)) {
    $key = $dxgi.ToLowerInvariant()
    $ours = $(if ($Sums.ContainsKey($key)) { $Sums[$key] -contains (Sha256 $dxgi) } else { -not $HaveLists -and (Has $dxgi 'OptiScaler') })
    if ($ours) {
        foreach ($name in 'dxgi.dll', 'OptiScaler.ini', 'OptiScaler.log', 'OptiScaler') { Plan (Join-Path $Game $name) }
        Get-ChildItem -LiteralPath $Game -Filter 'OptiScaler.ini.*backup*' -File -ErrorAction SilentlyContinue | ForEach-Object { Plan $_.FullName }
    } else {
        $Notes.Add("kept $dxgi, OptiScaler.ini and OptiScaler\: that dxgi.dll is not the OptiScaler d4r shipped (it changed since)")
    }
}
if (-not $HaveLists -and -not $Plugin) {   # a release without the lists: its files beside d4r\ by name
    foreach ($name in 'D4R_README.txt', 'install.cmd', 'install.ps1') { Plan (Join-Path $Base $name) }
}
$Changed = New-Object 'Collections.Generic.List[string]'
foreach ($path in $Listed) {
    if ((Planned-Dir $path) -or -not (Test-Path -LiteralPath $path -PathType Leaf)) { continue }
    if ($Sums[$path.ToLowerInvariant()] -contains (Sha256 $path)) { Plan $path } else { $Changed.Add($path) }
}
if ($Changed.Count) {
    $Notes.Add("kept, changed since d4r installed them (delete them yourself if they are not yours):`n    " + ($Changed -join "`n    "))
}
# this script and its launcher (Windows PowerShell has read the whole script; uninstall.cmd runs it on one line)
if (-not $Plugin) { foreach ($name in 'uninstall.ps1', 'uninstall.cmd') { Plan (Join-Path $Base $name) } }
# the folders those files leave empty (OptiScaler\plugins, OptiScaler\streamline), never the game's own
$Dirs = New-Object 'Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
foreach ($path in $Listed) {
    for ($d = Split-Path -Parent $path; $d -and ((Inside $d $Base) -or ($Plugin -and (Inside $d $Game))) -and $d -ne $Base -and $d -ne $Game; $d = Split-Path -Parent $d) { [void]$Dirs.Add($d) }
}

# --- the shared cache (full uninstall) ------------------------------------------------------------------------------
$Caches = New-Object 'Collections.Generic.List[string]'
if (Test-Path -LiteralPath $Cache) { $Caches.Add($Cache) }
$kc = $(if (Test-Path -LiteralPath (Join-Path $Runtime 'd4r.ini')) { Join-Path $Runtime 'd4r.ini' } else { @() }) |
    ForEach-Object { Select-String -LiteralPath $_ -Pattern '^\s*KernelCache\s*=\s*(.+)$' } | Select-Object -Last 1
if ($kc) {
    $dir = $kc.Matches[0].Groups[1].Value.Trim()
    if ([IO.Path]::IsPathRooted($dir) -and (Test-Path -LiteralPath $dir) -and -not (Inside $dir $Cache)) { $Caches.Add($dir) }
}

if ($Asi) { Write-Host "d4r (ASI plugin in $PluginDir, game folder $Game):" } else { Write-Host "d4r (in $Game):" }
$Kind = $(if ($Full) { 'full' } else { 'partial' })
if (-not $Full -and -not $Partial -and (Interactive) -and $Caches.Count) {
    $bytes = 0
    foreach ($c in $Caches) { $bytes += (Get-ChildItem -LiteralPath $c -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum }
    Write-Host ''
    Write-Host 'Which uninstall?'
    Write-Host '  1) Partial: d4r in this game only. Keeps the shared cache, so other games with d4r keep working and'
    Write-Host '     installing again is quick (no downloads, no model builds).'
    Write-Host ("  2) Full: d4r in this game and the shared cache ({0:N1} GB):" -f ($bytes / 1GB))
    foreach ($c in $Caches) { Write-Host "       $c" }
    Write-Host '     Other games with d4r then need install.cmd again for Frame Generation.'
    while ($true) {
        $answer = (Read-Host 'Choose 1 or 2 [1]').Trim().ToLowerInvariant()
        if ($answer -in '', '1', 'p', 'partial') { $Kind = 'partial'; break }
        if ($answer -in '2', 'f', 'full') { $Kind = 'full'; break }
        Write-Host '  Please answer 1 or 2 (or press Enter for partial).'
    }
}
if ($Kind -ne 'full') { $Caches.Clear() }
$ShareId = Join-Path $env:LOCALAPPDATA 'd4r\share-id'   # the plugin's (d4r_nvngx_shim_share.cpp), wherever the cache is
$KeepId = (Test-Path -LiteralPath $ShareId) -and @($Caches | Where-Object { Inside $ShareId $_ }).Count
if ($KeepId) { $Notes.Add("$ShareId stays: it is the key to the times you shared (D4R tab: Delete my results). Delete it yourself if you do not need it") }
Write-Host ''
if ($Remove.Count) { Write-Host 'Remove:'; foreach ($p in $Remove) { Write-Host "  $p" } }
foreach ($r in $Restore) { Write-Host "Restore the game's own $($r[1])"; Write-Host "  from $($r[0])" }
if ($Inis.Count) { Write-Host 'Set [Libraries] NvngxPath=auto (a backup is kept beside it) in:'; foreach ($f in $Inis) { Write-Host "  $f" } }
if ($Undo.Count) {
    Write-Host 'Set back in OptiScaler.ini (a backup is kept beside it):'
    foreach ($u in $Undo) { Write-Host "  [$($u.Name.Replace('.', '] ')): $($u.Ours) -> $($u.Before)  ($($u.File))" }
    # false from before the install: OptiScaler loads no plugins then, as it was
    $others = @(Get-ChildItem -LiteralPath $Base -Filter '*.asi' -File -ErrorAction SilentlyContinue | Where-Object { -not $Planned.Contains($_.FullName) } | ForEach-Object { $_.Name })
    if ($others -and ($Undo | Where-Object { $_.Name -eq 'Plugins.LoadAsiPlugins' -and $_.Before -eq 'false' })) {
        $Notes.Add("[Plugins] LoadAsiPlugins goes back to false, as it was before d4r. Set it to true if you use $($others -join ', ')")
    }
}
if ($Caches.Count) { Write-Host 'Remove the shared cache:'; foreach ($c in $Caches) { Write-Host "  $c" } }
foreach ($n in $Notes) { Write-Host "Note: $n" }
if ($DryRun) { Write-Host 'Dry run: nothing changed.'; exit 0 }
if (-not (Ask "Uninstall d4r now ($Kind)?" $true)) { Write-Host 'Nothing changed.'; exit 0 }

# KEY=auto in [SECTION] of FILE, keeping the file's line endings
function Ini-Reset([string]$File, [string]$Section, [string]$Key) {
    $lines = [IO.File]::ReadAllText($File) -split "`n"
    $current = ''
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i].TrimEnd("`r")
        $cr = $(if ($lines[$i].EndsWith("`r")) { "`r" } else { '' })
        if ($line.Trim() -match '^\[(.+)\]') { $current = $Matches[1].Trim() }
        elseif ($current -eq $Section -and $line -match "^\s*$([regex]::Escape($Key))\s*=") { $lines[$i] = "$Key=auto$cr" }
    }
    [IO.File]::WriteAllText($File, ($lines -join "`n"), (New-Object Text.UTF8Encoding $false))
}
$failed = 0
foreach ($f in $Inis) {
    Copy-Item -LiteralPath $f -Destination "$f.d4r-uninstall-backup" -Force
    $dlssg = [bool](Select-String -LiteralPath $f -Pattern '^\s*NvngxPath\s*=.*d4r.fg.dlssg' -Quiet)
    Ini-Reset $f 'Libraries' 'NvngxPath'
    # Frame Generation as install.cmd set it (OptiScaler's DLSS-G output through d4r's host): back to OptiScaler's own
    if ($dlssg) { foreach ($k in 'Enabled', 'FGInput', 'FGOutput') { Ini-Reset $f 'FrameGen' $k } }
    Write-Host "Reset d4r's route: $f"
}
if ($Undo.Count) { Undo-Ini $Undo }
foreach ($r in $Restore) { Move-Item -LiteralPath $r[0] -Destination $r[1] -Force; Write-Host "Restored: $($r[1])" }
foreach ($p in $Remove) {
    try { Remove-Item -LiteralPath $p -Recurse -Force }
    catch { $failed++; Write-Host "Could not remove $p ($($_.Exception.Message))" -ForegroundColor Yellow }
}
foreach ($d in @($Dirs | Sort-Object Length -Descending)) {
    if ((Test-Path -LiteralPath $d) -and -not (Get-ChildItem -LiteralPath $d -Force)) {
        try { Remove-Item -LiteralPath $d -Force } catch { if (-not $Plugin) { throw } }   # plugin: a window may be open in it
    }
}
foreach ($c in $Caches) {
    try {
        if ($KeepId -and (Inside $ShareId $c)) {
            Get-ChildItem -LiteralPath $c -Force | Where-Object { $_.FullName -ne $ShareId } | Remove-Item -Recurse -Force
        } else { Remove-Item -LiteralPath $c -Recurse -Force }
        Write-Host "Removed the shared cache: $c"
    }
    catch { $failed++; Write-Host "Could not remove $c ($($_.Exception.Message))" -ForegroundColor Yellow }
}
Write-Host ''
if ($failed) {
    Write-Host "Some files are in use: close the game (and OptiScaler's overlay), then run uninstall.cmd again." -ForegroundColor Yellow
    exit 1
}
Write-Host "Removed $($Remove.Count) d4r item(s). d4r is uninstalled."
if ($Plugin) { Write-Host 'OptiScaler and its other plugins and settings are still there.'; exit 0 }
Write-Host "If the game shipped its own dxgi.dll, verify the game's files in its launcher (Steam: Properties > Installed Files)."
exit 0
