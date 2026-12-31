# NVIDIA installer for native Windows (the Windows counterpart of install.sh): beside the release's d4r\ or inside it.
# Installs NVIDIA's DLLs and then builds the native engine's models from them on this machine. Both are kept in
# %LOCALAPPDATA%\d4r, so the next game's install copies them instead of downloading or building again.
# Run install.cmd (double-click), or: powershell -ExecutionPolicy Bypass -File install.ps1 [options] [folder]
# In the plugin package (d4r.asi, for an OptiScaler the user already has) it first puts the plugin into OptiScaler's
# plugin folder and, once NVIDIA's DLLs are there, sets d4r's keys in OptiScaler.ini (d4r\optiscaler_plugin.ps1).
[CmdletBinding()]
param(
    [switch]$Yes,            # accept every default (also the behaviour without a console)
    [switch]$NoEngine,       # only the NVIDIA DLLs, no engine models
    [switch]$EngineOnly,     # only the engine models (the DLLs are already installed)
    [switch]$RebuildEngine,  # build the models again even when a cached build fits
    [switch]$NoFrameGeneration,  # leave DLSS Frame Generation (RDNA3 / RDNA4) as it is
    [switch]$NoFsrRr,        # do not download AMD's FSR Ray Regeneration denoiser (Ray Reconstruction's FSR RR choice)
    [switch]$NoOptiPatcher,  # do not add OptiPatcher (OptiScaler's ASI plugin for DLSS inputs in supported games)
    [string]$Folder = $PSScriptRoot,
    [Alias('Game')][string]$GamePath,  # plugin package: the game's folder, when it is not above this installer's
    [ValidateSet('normal', 'driver')]
    [string]$FramePacing,    # who times the generated frames: the game, or on RDNA4 AMD's driver; without it, as the last run left it
    [switch]$Universal       # install/cache once in %LOCALAPPDATA%\d4r (or D4R_HOME); copy only d4r.asi + d4r.ini to games
)
# Windows PowerShell 5.1 (what install.cmd runs) leaves $PSScriptRoot empty in parameter defaults
if (-not $Folder) { $Folder = Split-Path -Parent $MyInvocation.MyCommand.Path }
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is many times slower with its progress bar

# The same pins as install.sh
$DlssUrl = 'https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel/nvngx_dlss.dll'
$DlssSha256 = 'd00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e'
$DlssdUrl = 'https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel/nvngx_dlssd.dll'
$DlssdSha256 = 'b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee'
$DriverUrl = 'https://us.download.nvidia.com/Windows/621.47/621.47-desktop-win10-win11-64bit-international-dch-whql.exe'
$DriverSha256 = '8b85d8d1b3012b98b153fa7709e807656c44fdccf7ea470f68b02399cd8d7cd5'
$NgxSha256 = '2c951332a889fb33d73f7a1e5c0ce6096f3a2ba0a51acd1b9f3f396d6091b727'
# The NGX cores of the drivers pinned before (596.36, 617.14): DLSS runs the same with them, and a copy that is already
# here saves the 1 GB driver download
$NgxEarlierSha256 = '0e3423b3b7afa1019c7ecac053a8408df8e5d9d9d904434705c6aaeacec02fef', '66767018c36b3bab46398dade3adf173daa3730fda75965689ea848c9bc4e79b'
# The installer's own Python: python.org's embeddable build and numpy's wheel from PyPI, unmodified. The release has both
# in d4r\python (scripts/package_release_windows.sh reads these pins)
$PythonVersion = '3.14.8'
$PythonUrl = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
$PythonSha256 = 'a93abe456ab01bd96d7a085b3cdb6566b3063f4241360d114142fbdb07f0a310'
$NumpyUrl = 'https://files.pythonhosted.org/packages/52/9a/e1e512ebc948d5b9dd33b08736760f0ebbed2848fd4eda1f553088a6dcee/numpy-2.5.4-cp314-cp314-win_amd64.whl'
$NumpySha256 = '2ca144f15135b6212a5c47b1e2aeca6e412f102f95a2d5d88d8aec77eb255de3'
# DLSS Frame Generation (d4r\fg\dlssg): Streamline 2.14.16's DLSS-G 310.9.16 (the full model and FG Lite) with its
# DLLs for OptiScaler's DLSS-G output, as install.sh pins them
$SlUrl = 'https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip'
$SlSha256 = '32041e51db0cab709a271b72a352281b690c2abbd669a827809401a5dd23956b'
$SlFiles = [ordered]@{
    'nvngx_dlssg.dll' = '8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7'
    'sl.interposer.dll' = 'b1d7395aebd7b9722841d64dcf7433680020b6a8e421f851c16d5ba0c2182edf'
    'sl.common.dll' = '38eea3b4209afc455636ea372b5933d65fcc13becec6c84d101dcfc4d8648f75'
    'sl.dlss_g.dll' = '3ed9538df724993bea8a050195a6a78b9c8c8a566d5b05ade477aab3c390e90f'
    'sl.reflex.dll' = '443577e869352436ff7ec8f4d9c90418d3e95368436ce219261e0f4f07a38122'
    'sl.pcl.dll' = '5698c38e722318681f215c9fe68e45b9bedd51378acc699d8eee26e961e57770'
}
# AMD's FSR Ray Regeneration denoiser (FidelityFX SDK 2.4.0, AMD's signed binary 1.2.1.4555): the FSR RR
# choice for Ray Reconstruction ([RayReconstruction] Backend, or OptiScaler's d4r plugin tab while the game runs)
$FsrRrUrl = 'https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/v2.4.0/Kits/FidelityFX/signedbin/amd_fidelityfx_denoiser_dx12.dll'
$FsrRrSha256 = '4ca5182d5c8a855441e0c82673716e4776f9afcfadfdb4225d2fc6113b0f853c'
$FsrRrLicense = 'https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/v2.4.0/Kits/FidelityFX/docs/license.md'
# OptiPatcher (MIT, github.com/optiscaler/OptiPatcher): an OptiScaler ASI plugin that makes supported games hand
# OptiScaler their DLSS inputs on AMD without spoofing. Spider-Man 2 on its FFX inputs smears trails (#73); with it the
# game sends DLSS's own inputs. In games it does not support it does nothing.
$OptiPatcherVersion = '0.42'
$OptiPatcherUrl = "https://github.com/optiscaler/OptiPatcher/releases/download/v$OptiPatcherVersion/OptiPatcher_v$OptiPatcherVersion.asi"
$OptiPatcherSha256 = '2a6e033aeda72d63281889480b2380da830530cf6e1e448e2056d451ade75f1b'

# Stops with MESSAGE and what a bug report needs
function Fail([string]$Message) {
    Write-Host "install.ps1: $Message" -ForegroundColor Red
    Write-Host 'If you ask for help, send all of this window, with these details:'
    Write-Host "  installer: $Folder"
    if ($Runtime) { Write-Host "  d4r folder: $Runtime" }
    if ($Game) { Write-Host "  game: $Game" }
    $list = $(if ($Runtime) { Join-Path $Runtime 'package-files.sha256' })
    if ($list -and (Test-Path -LiteralPath $list -PathType Leaf)) { Write-Host "  package: $((Sha256 $list).Substring(0, 12))" }
    $gpus = try { @(Get-CimInstance Win32_VideoController -OperationTimeoutSec 5 -ErrorAction Stop | ForEach-Object { "$($_.Name) (driver $($_.DriverVersion))" }) -join ', ' } catch { 'unknown' }
    Write-Host "  GPU: $gpus"
    Write-Host "  Windows $([Environment]::OSVersion.Version), PowerShell $($PSVersionTable.PSVersion)"
    exit 1
}
function Sha256([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Valid([string]$Path, [string]$Hash) { (Test-Path -LiteralPath $Path -PathType Leaf) -and (Sha256 $Path) -eq $Hash }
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
function Download([string]$Url, [string]$Path) {
    try { Invoke-WebRequest -Uri $Url -OutFile $Path -UseBasicParsing }
    catch { Fail "Download failed: $Url ($($_.Exception.Message)). Run the installer again to retry." }
}
function Verify([string]$Path, [string]$Hash) { if (-not (Valid $Path $Hash)) { Fail "SHA-256 mismatch for $Path; nothing installed." } }
# Runs a native program; its exit code ($LASTEXITCODE) is what the caller checks. Windows PowerShell 5.1 (what
# install.cmd runs) turns a native program's redirected stderr into a terminating error under 'Stop'.
function Native([scriptblock]$Block) {
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { & $Block } finally { $ErrorActionPreference = $saved }
}

$Root = (Resolve-Path -LiteralPath $Folder).Path
$PluginTemplateDir = Join-Path $Root 'OptiScaler\plugins'
$HasUniversalLayout = (Test-Path -LiteralPath (Join-Path $PluginTemplateDir 'd4r.asi') -PathType Leaf) -and
                      (Test-Path -LiteralPath (Join-Path $PluginTemplateDir 'd4r.ini') -PathType Leaf)
$Runtime = Join-Path $Root 'd4r'
if (-not $HasUniversalLayout -and (Test-Path -LiteralPath (Join-Path $Root 'd4r.ini'))) { $Runtime = $Root }
if ($Universal -and $HasUniversalLayout) {
    $absent = @('nvngx.dll' | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Runtime $_) -PathType Leaf) })
    if ($absent.Count -and -not (Test-Path -LiteralPath (Join-Path $Root 'nvngx.dll') -PathType Leaf)) {
        Fail "missing nvngx.dll in $Runtime. Extract the whole installer folder and run install.cmd again."
    }
} else {
    $absent = @('nvngx.dll', 'd4r.ini' | Where-Object { -not (Test-Path -LiteralPath (Join-Path $Runtime $_) -PathType Leaf) })
    if ($absent.Count) {
        if (-not (Test-Path -LiteralPath $Runtime -PathType Container)) {
            Fail "there is no d4r folder beside this installer (looked for $Runtime). Extract the whole zip, not only the installer, and run install.cmd from the extracted folder."
        }
        Fail ("missing from ${Runtime}: $($absent -join ', ').`n" +
            "If the files are still being extracted or copied, wait until that is done and run install.cmd again.`n" +
            "Otherwise extract the whole zip again. If a file disappears again, look in your virus scanner's quarantine and restore it.")
    }
}
# The plugin package: in -Universal mode all heavy files, models and caches stay in $Cache (%LOCALAPPDATA%\d4r or
# D4R_HOME), and only d4r.asi + d4r.ini are copied to a game's OptiScaler\plugins\ folder.
$Cache = if ($env:D4R_HOME) { $env:D4R_HOME } elseif ($env:D4R_CACHE_DIR) { $env:D4R_CACHE_DIR } else { Join-Path $env:LOCALAPPDATA 'd4r' }
$PluginHelper = Join-Path $Runtime 'optiscaler_plugin.ps1'
$Plugin = $null
if ($Universal) {
    if ($GamePath -and -not (Test-Path -LiteralPath (Join-Path $GamePath 'OptiScaler.ini'))) {
        Fail "no OptiScaler.ini found in $GamePath. Install OptiScaler there first, or omit -Game."
    }
    # Promote runtime support files into the universal folder ($Cache) so it is self-contained and re-runnable.
    # The user-facing drag-and-drop payload lives ONLY at $Cache\OptiScaler\plugins\{d4r.asi, d4r.ini}; no d4r.ini in d4r\.
    $cachePlugins = Join-Path $Cache 'OptiScaler\plugins'
    New-Item -ItemType Directory -Force -Path $Cache, $cachePlugins | Out-Null
    $srcAsi = @(Join-Path $PluginTemplateDir 'd4r.asi'; Join-Path $Root 'd4r.asi'; Join-Path $Runtime 'd4r.asi') |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if ($srcAsi -and ([IO.Path]::GetFullPath($srcAsi) -ne [IO.Path]::GetFullPath((Join-Path $cachePlugins 'd4r.asi')))) {
        Copy-Item -LiteralPath $srcAsi -Destination (Join-Path $cachePlugins 'd4r.asi') -Force
    }
    $srcIni = @(Join-Path $PluginTemplateDir 'd4r.ini'; Join-Path $Runtime 'd4r.ini') |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    $dstIni = Join-Path $cachePlugins 'd4r.ini'
    if ($srcIni -and -not (Test-Path -LiteralPath $dstIni -PathType Leaf)) {
        Copy-Item -LiteralPath $srcIni -Destination $dstIni -Force
    }
    # Remove any legacy stray d4r.ini directly in $Cache root (it belongs only in OptiScaler\plugins\d4r.ini)
    $strayIni = Join-Path $Cache 'd4r.ini'
    if ((Test-Path -LiteralPath $strayIni -PathType Leaf) -and (Test-Path -LiteralPath $dstIni -PathType Leaf)) {
        Remove-Item -LiteralPath $strayIni -Force
    }
    $srcRuntime = if ((Test-Path -LiteralPath $Runtime -PathType Container) -and
                      ([IO.Path]::GetFullPath($Runtime) -ne [IO.Path]::GetFullPath($Cache))) { $Runtime } else { $null }
    if ($srcRuntime) {
        foreach ($name in 'nvngx.dll', 'nvcuda.dll', 'd4r_hip_net.dll', 'amd_fidelityfx_denoiser_dx12.dll') {
            $s = Join-Path $srcRuntime $name
            $d = Join-Path $Cache $name
            if (Test-Path -LiteralPath $s -PathType Leaf) {
                if ($name -eq 'nvngx.dll' -or -not (Test-Path -LiteralPath $d -PathType Leaf)) {
                    Copy-Item -LiteralPath $s -Destination $d -Force
                }
            }
        }
        # Always refresh tools\ when running from a package folder so scripts and model compilers never fall out of sync
        $srcTools = Join-Path $srcRuntime 'tools'
        $dstTools = Join-Path $Cache 'tools'
        if (Test-Path -LiteralPath $srcTools -PathType Container) {
            if (Test-Path -LiteralPath $dstTools) { Remove-Item -Recurse -Force -LiteralPath $dstTools }
            Copy-Item -LiteralPath $srcTools -Destination $dstTools -Recurse -Force
        }
        foreach ($sub in 'kernels', 'nvapi', 'zluda', 'python', 'fg') {
            $s = Join-Path $srcRuntime $sub
            $d = Join-Path $Cache $sub
            if ((Test-Path -LiteralPath $s -PathType Container) -and -not (Test-Path -LiteralPath $d -PathType Container)) {
                Copy-Item -LiteralPath $s -Destination $d -Recurse -Force
            }
        }
        foreach ($script in 'install.ps1', 'install.cmd') {
            $s = @(Join-Path $Root $script; Join-Path $srcRuntime $script) |
                Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
            if ($s -and ([IO.Path]::GetFullPath($s) -ne [IO.Path]::GetFullPath((Join-Path $Cache $script)))) {
                Copy-Item -LiteralPath $s -Destination (Join-Path $Cache $script) -Force
            }
        }
    }
    $Root = $Cache
    $Runtime = $Cache
} elseif (Test-Path -LiteralPath $PluginHelper) {
    . $PluginHelper
    $Plugin = Install-PluginFiles (Split-Path -Parent $Runtime) $Root $GamePath
    $Root = $Plugin.Plugins
    $Runtime = Join-Path $Root 'd4r'
} elseif ($GamePath) { Fail '-Game is for the plugin package (d4r.asi) or -Universal. Extract this release into the game folder and run install.cmd there.' }
# What games need here to offer DLSS, which an OptiScaler.ini from an earlier Windows release may lack: without an
# NVAPI (AMD's driver has no nvapi64.dll) games such as Cyberpunk 2077 offer FSR, and OptiScaler's fakenvapi answers
# them; OptiScaler treats non-NVIDIA GPUs as not DLSS capable unless told otherwise (ForceNvidia, d4r's patch).
# ASI package (d4r.asi beside this installer): the game folder is the one with OptiScaler.ini, above the plugin folder
$Game = $Root
if (Test-Path -LiteralPath (Join-Path $Root 'd4r.asi')) {
    for ($dir = $Root; $dir; $dir = Split-Path -Parent $dir) {
        if (Test-Path -LiteralPath (Join-Path $dir 'OptiScaler.ini')) { $Game = $dir; break }
    }
}
if ($Plugin) { $Game = $Plugin.Game }
$optiIni = Join-Path $Game 'OptiScaler.ini'
# OptiScaler.ini KEY in [SECTION]: its value ($null when unset), or with VALUE, set it (only when unset, or also over
# another value with -Overwrite). Returns whether it changed the file. Keeps the file's line endings.
function Opti-Key([string]$Section, [string]$Key, [string]$Value = $null, [switch]$Overwrite) {
    if (-not (Test-Path -LiteralPath $optiIni)) { return $null }
    $lines = [Collections.Generic.List[string]]([IO.File]::ReadAllText($optiIni) -split "`n")
    $current = ''; $header = -1; $at = -1; $old = $null
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i].Trim()
        if ($line -match '^\[(.+)\]') { $current = $Matches[1].Trim(); if ($current -eq $Section -and $header -lt 0) { $header = $i } }
        elseif ($current -eq $Section -and $line -match "^$([regex]::Escape($Key))\s*=\s*(.*)$") { $at = $i; $old = $Matches[1].Trim(); break }
    }
    if (-not $PSBoundParameters.ContainsKey('Value')) { return $old }
    if ($at -ge 0 -and ($old -eq $Value -or -not $Overwrite)) { return $false }
    $cr = $(if ($lines.Count -and $lines[0].EndsWith("`r")) { "`r" } else { '' })
    if ($at -ge 0) { $lines[$at] = "$Key=$Value$cr" }
    elseif ($header -ge 0) { $lines.Insert($header + 1, "$Key=$Value$cr") }
    else { $lines.Add("[$Section]$cr"); $lines.Add("$Key=$Value$cr") }
    [IO.File]::WriteAllText($optiIni, ($lines -join "`n"), (New-Object Text.UTF8Encoding $false))
    return $true
}
function Opti-True([string]$Value) { $Value -match '^(true|1|yes|on)$' }
# d4r's OptiScaler values (d4r\optiscaler.settings: the release ships OptiScaler's own OptiScaler.ini): each key that is
# missing or auto, so a value the user chose stays on a second run
$optiSettings = Join-Path $Runtime 'optiscaler.settings'
if ((Test-Path -LiteralPath $optiIni) -and (Test-Path -LiteralPath $optiSettings)) {
    $set = @()
    foreach ($line in Get-Content -LiteralPath $optiSettings) {
        $line = $line.Trim()
        if (-not $line -or $line.StartsWith('#') -or $line -notmatch '^([^.=]+)\.([^=]+)=(.*)$') { continue }
        $section, $key, $value = $Matches[1], $Matches[2], $Matches[3]
        $old = Opti-Key $section $key
        if ($null -ne $old -and $old -ne '' -and $old -ne 'auto') { continue }
        if (Opti-Key $section $key $value -Overwrite) { $set += "[$section] $key=$value" }
    }
    if ($set) { Write-Host "OptiScaler.ini: set d4r's values: $($set -join ', ')" }
}
if (-not $Plugin -and (Test-Path -LiteralPath $optiIni) -and -not (Test-Path -LiteralPath "$env:SystemRoot\System32\nvapi64.dll")) {
    $changed = @()
    foreach ($want in @(@('fakenvapi', 'UseFakenvapi'), @('Spoofing', 'ForceNvidia'))) {
        $old = Opti-Key $want[0] $want[1]
        # only in a section the file has (an older OptiScaler without ForceNvidia keeps its file as it is)
        if ($null -eq $old -and -not (Select-String -LiteralPath $optiIni -SimpleMatch "[$($want[0])]" -Quiet)) { continue }
        if (-not (Opti-True $old) -and (Opti-Key $want[0] $want[1] 'true' -Overwrite)) { $changed += "[$($want[0])] $($want[1])=true" }
    }
    if ($changed) { Write-Host "OptiScaler.ini: set $($changed -join ', '), which games need to offer DLSS here." }
}

$Nvidia = Join-Path $Cache 'nvidia'
$Tmp = Join-Path ([IO.Path]::GetTempPath()) ("d4r-install-" + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $Tmp, $Nvidia | Out-Null

# Files this run adds beside the game (outside d4r\: OptiPatcher, the Streamline DLLs for OptiScaler's DLSS-G output,
# the ASI's D3D12 pair) are logged with their SHA-256 in d4r\installed-files.sha256, as the release's own files are in
# d4r\package-files.sha256. uninstall.cmd removes a logged file only while it still has that content.
$InstalledLog = Join-Path $Runtime 'installed-files.sha256'
function List-GameFiles {
    $inside = $Runtime.TrimEnd('\') + '\'
    @(Get-ChildItem -LiteralPath $Game -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { -not $_.FullName.StartsWith($inside, [StringComparison]::OrdinalIgnoreCase) } |
        ForEach-Object { $_.FullName }
      # a plugin folder outside the game ([Plugins] Path)
      if ($Plugin -and -not (Is-Inside $Root $Game)) { Get-ChildItem -LiteralPath $Root -File -Force | ForEach-Object { $_.FullName } })
}
$FilesBefore = New-Object 'Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
foreach ($f in (List-GameFiles)) { [void]$FilesBefore.Add($f) }
# The plugin's update replaces files an earlier run logged (Streamline): those are logged again with their new content
$LoggedLines = @()
if ($Plugin -and (Test-Path -LiteralPath $InstalledLog)) {
    $LoggedLines = [IO.File]::ReadAllLines($InstalledLog)
    foreach ($line in $LoggedLines) {
        if ($line -notmatch '^([0-9a-f]{64})  (.+)$') { continue }
        $sum = $Matches[1]; $f = Full-Path $Root $Matches[2]
        if ((Valid $f $sum)) { [void]$FilesBefore.Remove($f) }
    }
}
function Record-NewFiles {
    $inside = (Split-Path -Parent $Runtime).TrimEnd('\') + '\'   # the release folder, the one holding d4r\
    $lines = @(@(foreach ($f in (List-GameFiles)) {
        if ($FilesBefore.Contains($f)) { continue }
        $path = $(if ($f.StartsWith($inside, [StringComparison]::OrdinalIgnoreCase)) { $f.Substring($inside.Length) } else { $f })
        "$(Sha256 $f)  $($path.Replace('\', '/'))"
    }) | Where-Object { $LoggedLines -notcontains $_ })
    if ($lines.Count) { [IO.File]::AppendAllLines($InstalledLog, [string[]]$lines, (New-Object Text.UTF8Encoding $false)) }
}
$EngineFailed = $null

# Replace DST with SRC through a staged copy beside it; a differing previous file is kept as a backup.
function Place([string]$Source, [string]$Destination) {
    New-Item -ItemType Directory -Force -Path (Split-Path $Destination) | Out-Null
    $staged = "$Destination.install.$([Guid]::NewGuid().ToString('N').Substring(0, 8))"
    Copy-Item -LiteralPath $Source -Destination $staged
    if (Test-Path -LiteralPath $Destination) {
        $backup = "$Destination.backup.$([Guid]::NewGuid().ToString('N').Substring(0, 8))"
        Copy-Item -LiteralPath $Destination -Destination $backup
        Write-Host "Saved previous DLL: $backup"
    }
    Move-Item -LiteralPath $staged -Destination $Destination -Force
    Write-Host "Installed: $Destination"
}
function Cached([string]$Name, [string]$Hash) { $f = Join-Path $Nvidia $Name; if (Valid $f $Hash) { $f } else { $null } }
function Keep([string]$Path, [string]$Name) {
    Copy-Item -LiteralPath $Path -Destination (Join-Path $Nvidia "$Name.tmp") -Force
    Move-Item -LiteralPath (Join-Path $Nvidia "$Name.tmp") -Destination (Join-Path $Nvidia $Name) -Force
}
function Valid-Ngx([string]$Path) { foreach ($sum in @($NgxSha256) + $NgxEarlierSha256) { if (Valid $Path $sum) { return $true } }; $false }

function Install-Dlls {
    $dlss = Join-Path $Runtime 'nvngx_dlss.dll'
    $dlssd = Join-Path $Runtime 'nvngx_dlssd.dll'
    $ngx = Join-Path $Runtime 'ngx\_nvngx.dll'
    $needDlss = -not (Valid $dlss $DlssSha256)
    $needDlssd = -not (Valid $dlssd $DlssdSha256)
    $needNgx = -not (Valid-Ngx $ngx)
    if (-not $needDlss -and -not $needDlssd -and -not $needNgx) { Write-Host 'NVIDIA DLLs are already installed and verified.'; return }
    $dlssSource = if ($needDlss) { Cached 'nvngx_dlss.dll' $DlssSha256 } else { $null }
    $dlssdSource = if ($needDlssd) { Cached 'nvngx_dlssd.dll' $DlssdSha256 } else { $null }
    $ngxCached = Join-Path $Nvidia '_nvngx.dll'
    $ngxSource = if ($needNgx -and (Valid-Ngx $ngxCached)) { $ngxCached } else { $null }
    $size = 0
    if ($needDlss -and -not $dlssSource) { $size += 57 }
    if ($needDlssd -and -not $dlssdSource) { $size += 47 }
    if ($needNgx -and -not $ngxSource) { $size += 988 }
    if ($size -gt 0) {
        Write-Host "D4R needs NVIDIA's DLSS files, downloaded from NVIDIA under NVIDIA's license terms:"
        Write-Host '  DLSS: https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt'
        Write-Host '  Driver: https://www.nvidia.com/en-us/drivers/nvidia-license/'
        if (-not (Ask "Download them now (~$size MiB, once: later installs use $Nvidia)?" $true)) {
            Fail 'Not downloaded. D4R needs these files; run the installer again when you want to install them.'
        }
    }
    if ($needDlss -and -not $dlssSource) {
        Write-Host 'Downloading DLSS 310.9.16...'
        $dlssSource = Join-Path $Tmp 'nvngx_dlss.dll'
        Download $DlssUrl $dlssSource
        Verify $dlssSource $DlssSha256
        Keep $dlssSource 'nvngx_dlss.dll'
    }
    if ($needDlssd -and -not $dlssdSource) {
        Write-Host 'Downloading DLSS Ray Reconstruction 310.9.16...'
        $dlssdSource = Join-Path $Tmp 'nvngx_dlssd.dll'
        Download $DlssdUrl $dlssdSource
        Verify $dlssdSource $DlssdSha256
        Keep $dlssdSource 'nvngx_dlssd.dll'
    }
    if ($needNgx -and -not $ngxSource) {
        Write-Host 'Downloading NVIDIA driver 621.47 (~988 MiB); extracting NGX without running the installer...'
        $driver = Join-Path $Tmp 'driver.exe'
        Download $DriverUrl $driver
        Verify $driver $DriverSha256
        # The driver package is a 7-Zip self-extractor: Windows' own tar (libarchive) reads it; 7-Zip if installed
        $out = Join-Path $Tmp 'ngx'
        New-Item -ItemType Directory -Force -Path $out | Out-Null
        Native { & "$env:SystemRoot\System32\tar.exe" -x -f $driver -C $out 'Display.Driver/_nvngx.dll' 2>$null }
        $ngxSource = Join-Path $out 'Display.Driver\_nvngx.dll'
        if (-not (Test-Path -LiteralPath $ngxSource)) {
            $sevenZip = @("$env:ProgramFiles\7-Zip\7z.exe", "${env:ProgramFiles(x86)}\7-Zip\7z.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
            if ($sevenZip) { Native { & $sevenZip e -y -bso0 -bsp0 "-o$out" $driver 'Display.Driver/_nvngx.dll' | Out-Null }; $ngxSource = Join-Path $out '_nvngx.dll' }
        }
        Remove-Item -LiteralPath $driver -Force
        if (-not (Test-Path $ngxSource)) { Fail 'Could not extract NGX from the driver package; nothing installed.' }
        Verify $ngxSource $NgxSha256
        Keep $ngxSource '_nvngx.dll'
    }
    # Everything is verified before any destination changes.
    if ($needDlss) { Place $dlssSource $dlss }
    if ($needDlssd) { Place $dlssdSource $dlssd }
    if ($needNgx) { Place $ngxSource $ngx }
    Write-Host 'NVIDIA DLLs installed and verified.'
}

# The installer's own Python with numpy, for the model builder, the DLSS-G translator and the ASI setup: d4r\python's two
# archives, unpacked once into the cache. The PC's own Python is never used, whatever it has installed. The same files are
# downloaded if the archives are gone.
function Get-Python {
    if ($script:PythonExe) { return $script:PythonExe }
    # the user's settings for their own Python would lead this one to other modules
    foreach ($name in 'PYTHONHOME', 'PYTHONPATH', 'PYTHONSTARTUP') { [Environment]::SetEnvironmentVariable($name, $null) }
    $env:PYTHONNOUSERSITE = '1'
    $dir = Join-Path $Cache "python-$PythonVersion"
    if (-not (Test-Python $dir)) {
        Write-Host "Unpacking the installer's Python $PythonVersion (once: $dir)..."
        $zip = Get-PythonArchive $PythonUrl $PythonSha256
        $wheel = Get-PythonArchive $NumpyUrl $NumpySha256
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        foreach ($old in $dir, "$dir.tmp") { if (Test-Path -LiteralPath $old) { Remove-Item -Recurse -Force -LiteralPath $old } }
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, "$dir.tmp")
        [IO.Compression.ZipFile]::ExtractToDirectory($wheel, "$dir.tmp\Lib\site-packages")
        # without its ._pth file the embeddable build is a normal Python: the builder's scripts import the modules
        # beside them, which the ._pth's isolated mode leaves off sys.path; site adds Lib\site-packages
        Get-ChildItem -LiteralPath "$dir.tmp" -Filter 'python*._pth' | Remove-Item -Force
        Move-Item -LiteralPath "$dir.tmp" -Destination $dir
        if (-not (Test-Python $dir)) { Fail "the installer's Python in $dir does not start, or cannot import numpy and zstd" }
    }
    $script:PythonExe = Join-Path $dir 'python.exe'
    return $script:PythonExe
}
function Test-Python([string]$Dir) {
    $python = Join-Path $Dir 'python.exe'
    if (-not (Test-Path -LiteralPath $python)) { return $false }
    # a damaged python.exe throws instead of failing
    try { Native { & $python -c 'import numpy; from compression import zstd' 2>$null | Out-Null } } catch { return $false }
    return $LASTEXITCODE -eq 0
}
function Get-PythonArchive([string]$Url, [string]$Hash) {   # the release's copy, else a download; verified
    $name = $Url.Split('/')[-1]
    $file = Join-Path $Runtime "python\$name"
    if (Valid $file $Hash) { return $file }
    Write-Host "  d4r\python\$name is missing or damaged: downloading it..."
    $file = Join-Path $Tmp $name
    Download $Url $file; Verify $file $Hash
    return $file
}

function Install-Engine {
    $builder = Join-Path $Runtime 'tools\build-engine-models.py'
    if (-not (Test-Path -LiteralPath $builder)) {
        if ($EngineOnly) { Fail "missing $builder (this release has no engine-model builder)" }
        return
    }
    if ($NoEngine) { Write-Host 'No engine models: run the installer again to build them later.'; return }
    $python = Get-Python
    $env:PYTHONUNBUFFERED = '1'   # the builder's progress in order with its tools' errors
    # what the native D3D12 engine runs on this GPU, as the builder decides it: Ray Reconstruction D/E/F and Super
    # Resolution K, M and L; nothing on RDNA2 (its shaders need WMMA: the shim takes the ZLUDA route there). Every
    # model when the GPU cannot be read.
    $models = @('rr-d', 'rr-e', 'rr-f', 'rr-d-gfx11', 'rr-e-gfx11', 'rr-f-gfx11', 'rr-f-gfx11-fast', 'k', 'k-ldr', 'm', 'm-ldr', 'l', 'l-ldr')
    $listed = Native { & $python $builder --list-models $Runtime 2>$null }
    if ($LASTEXITCODE -eq 0 -and "$listed".Trim() -eq 'none') {
        Write-Host 'No engine models for this GPU: the native engine needs RDNA 3 or later, so D4R runs DLSS through ZLUDA here.'
        return
    }
    if ($LASTEXITCODE -eq 0 -and "$listed".Trim() -match '^[a-z0-9-]+(,[a-z0-9-]+)*$') { $models = "$listed".Trim() -split ',' }
    # Probe GPU target once so RR/SR builds do not each spawn their own HIP check subprocess.
    if (-not $env:D4R_GPU_ARCH) {
        $detectedArch = Native { & $python -c "import importlib.util, sys; s = importlib.util.spec_from_file_location('bem', sys.argv[1]); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.hip_device_only(quiet=True))" $builder 2>$null }
        if ($LASTEXITCODE -eq 0 -and "$detectedArch".Trim() -match '^gfx[0-9a-z]+$') { $env:D4R_GPU_ARCH = "$detectedArch".Trim() }
    }
    $rrModels = @($models | Where-Object { $_ -like 'rr-*' })
    $srModels = @($models | Where-Object { $_ -notlike 'rr-*' })
    # One build serves every game with the same DLLs, compiler sources and models (docs/notes excluded from key).
    $parts = @("models=$($models -join ',')", (Sha256 (Join-Path $Runtime 'nvngx_dlss.dll')),
        (Sha256 (Join-Path $Runtime 'nvngx_dlssd.dll')))
    $tools = Join-Path $Runtime 'tools'
    Get-ChildItem -LiteralPath $tools -Recurse -File |
        Where-Object { $_.Extension -notin '.pyc', '.md', '.txt' -and $_.FullName -notmatch '\\__pycache__\\' } |
        Sort-Object { $_.FullName.Substring($tools.Length) } | ForEach-Object { $parts += (Sha256 $_.FullName) }
    $sha = [Security.Cryptography.SHA256]::Create()
    $key = ([BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($parts -join "`n"))) -replace '-', '').Substring(0, 16).ToLowerInvariant()
    $engine = Join-Path $Runtime 'engine'
    $stamp = Join-Path $engine '.d4r-models'
    $modelTools = Join-Path $tools 'models\model_tools.py'
    $have = { param($dir) Native { & $python $modelTools validate $dir @models 2>$null }; $LASTEXITCODE -eq 0 }
    $shared = Join-Path $Cache "engine-models\$key"
    if ($Universal) {
        if (-not $RebuildEngine -and (Test-Path -LiteralPath $shared) -and (& $have $shared)) {
            Write-Host "Universal engine models are up to date ($shared)."
            return
        }
        Write-Host "Building the universal engine models directly into $shared ($($models -join ', '))."
        Write-Host 'This runs once for all games at low CPU priority; more free memory builds more models side by side.'
        $failed = @()
        if ($rrModels) {
            Native { & $python $builder --models ($rrModels -join ',') --output-engine $shared $Runtime }
            if ($LASTEXITCODE -ne 0) { $failed += 'Ray Reconstruction' }
        }
        if ($srModels) {
            Native { & $python $builder --models ($srModels -join ',') --output-engine $shared $Runtime }
            if ($LASTEXITCODE -ne 0) { $failed += 'Super Resolution' }
        }
        if ($failed) {
            $script:EngineFailed = $failed -join '/'
            Write-Host "The engine models for $script:EngineFailed were not built (reason above)." -ForegroundColor Yellow
            return
        }
        Write-Host "Universal engine models are in $shared."
        return
    }
    if (-not $RebuildEngine -and (Test-Path -LiteralPath $stamp) -and (Get-Content -LiteralPath $stamp) -eq $key -and (& $have $engine)) {
        Write-Host 'The engine models in this folder are up to date.'; return
    }
    if (-not $RebuildEngine -and (Test-Path -LiteralPath $shared) -and (& $have $shared)) {
        Write-Host "Using the engine models built earlier ($shared)."
        foreach ($m in $models) {
            Remove-Item -Recurse -Force -LiteralPath (Join-Path $engine $m) -ErrorAction SilentlyContinue
            New-Item -ItemType Directory -Force -Path $engine | Out-Null
            Copy-Item -Recurse -LiteralPath (Join-Path $shared $m) -Destination (Join-Path $engine $m)
        }
    } else {
        Write-Host "Building the engine's models from NVIDIA's DLLs on this machine ($($models -join ', '))."
        Write-Host 'This takes a few minutes, once for all games. It uses the whole processor at low priority; more free memory makes it faster.'
        # separately, as install.sh does: one set failing still builds the other
        $failed = @()
        if ($rrModels) {
            Native { & $python $builder --models ($rrModels -join ',') $Runtime }
            if ($LASTEXITCODE -ne 0) { $failed += 'Ray Reconstruction' }
        }
        if ($srModels) {
            Native { & $python $builder --models ($srModels -join ',') $Runtime }
            if ($LASTEXITCODE -ne 0) { $failed += 'Super Resolution' }
        }
        if ($failed) {
            # not fatal: the rest of the install goes on, and d4r runs what has no engine model on its normal path
            $script:EngineFailed = $failed -join '/'
            Write-Host "The engine models for $script:EngineFailed were not built (reason above); d4r runs those on its normal path." -ForegroundColor Yellow
            return
        }
        Remove-Item -Recurse -Force -LiteralPath "$shared.tmp" -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path "$shared.tmp" | Out-Null
        foreach ($m in $models) { Copy-Item -Recurse -LiteralPath (Join-Path $engine $m) -Destination "$shared.tmp\" }
        Remove-Item -Recurse -Force -LiteralPath $shared -ErrorAction SilentlyContinue
        Move-Item -LiteralPath "$shared.tmp" -Destination $shared
    }
    Set-Content -LiteralPath $stamp -Value $key -NoNewline
    Write-Host "The engine models are in $engine."
}

# DLSS Frame Generation (d4r\fg\dlssg) on RDNA3 / RDNA4: NVIDIA's DLSS-G DLLs (cached in %LOCALAPPDATA%\d4r\nvidia),
# their kernels translated for this GPU, and OptiScaler's NGX route through the DLSS-G host (d4r\tools\fg_install.py).
# A failure here leaves the upscaling set up; it is reported, not fatal.
function Install-FrameGeneration {
    $setup = Join-Path $Runtime 'tools\fg_install.py'
    if ($NoFrameGeneration -or -not (Test-Path -LiteralPath $setup) -or -not (Test-Path -LiteralPath (Join-Path $Runtime 'fg\dlssg\nvngx.dll_dlssg_host.dll'))) { return }
    if (-not (Test-Path -LiteralPath (Join-Path $Game 'OptiScaler.ini'))) { return }
    $python = Get-Python
    Native { & $python $setup $Runtime --check }
    if ($LASTEXITCODE -ne 0) { return }
    $dir = Join-Path $Nvidia 'dlssg'
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $missing = @($SlFiles.Keys | Where-Object { -not (Valid (Join-Path $dir $_) $SlFiles[$_]) })
    if ($missing) {
        Write-Host "DLSS Frame Generation uses NVIDIA's DLSS-G 310.9.16 from the Streamline SDK 2.14.16, under NVIDIA's license terms:"
        Write-Host '  https://github.com/NVIDIA-RTX/Streamline/blob/main/license.txt'
        if (-not (Ask "Download it now (~263 MiB, once: later installs use $Nvidia)?" $true)) {
            Write-Host 'DLSS Frame Generation: not set up (not downloaded). Run the installer again to set it up.'; return
        }
        Write-Host 'Downloading NVIDIA Streamline SDK 2.14.16 (~263 MiB)...'
        $zip = Join-Path $Tmp 'streamline.zip'
        Download $SlUrl $zip; Verify $zip $SlSha256
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::OpenRead($zip)
        try {
            foreach ($name in $SlFiles.Keys) {
                $entry = $archive.GetEntry("bin/x64/$name")
                if (-not $entry) { Fail "Streamline SDK archive has no bin/x64/$name" }
                $out = Join-Path $Tmp $name
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $out, $true)
                Verify $out $SlFiles[$name]
            }
        } finally { $archive.Dispose() }
        Remove-Item -LiteralPath $zip -Force
        foreach ($name in $SlFiles.Keys) {
            Copy-Item -LiteralPath (Join-Path $Tmp $name) -Destination (Join-Path $dir "$name.tmp") -Force
            Move-Item -LiteralPath (Join-Path $dir "$name.tmp") -Destination (Join-Path $dir $name) -Force
        }
    }
    $dlssg = Join-Path $dir 'nvngx_dlssg.dll'   # one DLL holds both models
    # the plugin's last choice is in OptiScaler.ini, also one made in OptiScaler's menu
    if ($Plugin -and -not $FramePacing -and (Get-Key (Read-Ini $optiIni) 'FrameGen.FGOutput') -eq 'flipmeter' -and
        (Get-Key (Read-Ini $optiIni) 'FrameGen.FGInput') -eq 'dlssg') { $FramePacing = 'driver' }
    $route = @(if ($Plugin) { '--plugin', '--opti-dir', $Plugin.Opti, '--game', $Game }
               if ($FramePacing) { '--frame-pacing', $FramePacing })
    Native { & $python $setup $Runtime --full $dlssg --lite $dlssg --streamline $dir @route }
    $keys = $(if ($LASTEXITCODE -eq 0) { 'fg' } elseif ($Plugin) { @{ 4 = 'native'; 5 = 'driver' }[$LASTEXITCODE] })   # 4, 5: the game has its own DLSS-G
    if (-not $keys) { Write-Host 'DLSS Frame Generation: not set up (reason above). Upscaling is unaffected.' -ForegroundColor Yellow }
    elseif ($Plugin) { Set-PluginKeys $optiIni $Runtime $keys }
}

# AMD's FSR Ray Regeneration denoiser in d4r\ (cached in %LOCALAPPDATA%\d4r\amd), on RDNA3 and RDNA4: FSR RR is then one
# of Ray Reconstruction's two denoisers. Not fatal: without it Ray Reconstruction uses DLSS RR.
function Install-FsrRr {
    if ($NoFsrRr) { return }
    $dst = Join-Path $Runtime 'amd_fidelityfx_denoiser_dx12.dll'
    if (Valid $dst $FsrRrSha256) { return }
    # RDNA2 (the model builder builds nothing there): FSR RR needs RDNA3's or RDNA4's matrix instructions
    $builder = Join-Path $Runtime 'tools\build-engine-models.py'
    if (-not $NoEngine -and (Test-Path -LiteralPath $builder)) {
        $listed = Native { & (Get-Python) $builder --list-models $Runtime 2>$null }
        if ($LASTEXITCODE -eq 0 -and "$listed".Trim() -eq 'none') { return }
    }
    $cached = Join-Path $Cache 'amd\amd_fidelityfx_denoiser_dx12-1.2.1.4555.dll'
    if (-not (Valid $cached $FsrRrSha256)) {
        Write-Host "FSR Ray Regeneration: AMD's denoiser lets Ray Reconstruction use FSR RR instead of DLSS RR (switchable in"
        Write-Host "  OptiScaler's menu). AMD's FidelityFX SDK 2.4.0 binary, under AMD's license: $FsrRrLicense"
        if (-not (Ask 'Download it now (~9 MiB, once)?' $true)) {
            Write-Host 'FSR Ray Regeneration: not downloaded (-NoFsrRr skips this question).'; return
        }
        $file = Join-Path $Tmp 'fsr-rr.dll'
        try { Invoke-WebRequest -Uri $FsrRrUrl -OutFile $file -UseBasicParsing }
        catch { Write-Host "FSR Ray Regeneration: download failed ($($_.Exception.Message)); Ray Reconstruction uses DLSS RR." -ForegroundColor Yellow; return }
        if (-not (Valid $file $FsrRrSha256)) {
            Write-Host "FSR Ray Regeneration: SHA-256 mismatch for $FsrRrUrl; not installed." -ForegroundColor Yellow; return
        }
        New-Item -ItemType Directory -Force -Path (Split-Path $cached) | Out-Null
        Move-Item -LiteralPath $file -Destination $cached -Force
    }
    Copy-Item -LiteralPath $cached -Destination "$dst.tmp" -Force
    Move-Item -LiteralPath "$dst.tmp" -Destination $dst -Force
    Write-Host "Installed: $dst"
}

# OptiPatcher in OptiScaler's plugin folder ([Plugins] Path: d4r.asi's folder in an ASI install, else v10's default
# OptiScaler\plugins), with OptiScaler's ASI loading on. When it applies, OptiScaler turns DXGI spoofing off for that
# game by itself ("(OP) Yes, Spoof No" in its menu). Cached in %LOCALAPPDATA%\d4r like NVIDIA's files. A failure is
# reported, not fatal.
function Install-OptiPatcher {
    if ($NoOptiPatcher -or -not (Test-Path -LiteralPath $optiIni)) { return }
    # the plugin package knows OptiScaler's plugin folder, has set LoadAsiPlugins, and leaves an OptiPatcher that is there
    if ($Plugin -and (Get-ChildItem -LiteralPath $Root -Filter 'OptiPatcher*.asi' -File -ErrorAction SilentlyContinue)) { Write-Host 'OptiPatcher is already installed.'; return }
    $path = Opti-Key 'Plugins' 'Path'
    $plugins = $(if ($Plugin) { $Root } elseif (-not $path -or $path -eq 'auto') { Join-Path $Game 'OptiScaler\plugins' }
                 elseif ([IO.Path]::IsPathRooted($path)) { $path } else { Join-Path $Game $path })
    $target = Join-Path $plugins 'OptiPatcher.asi'
    if ((Valid $target $OptiPatcherSha256) -and (Opti-True (Opti-Key 'Plugins' 'LoadAsiPlugins'))) {
        Write-Host "OptiPatcher $OptiPatcherVersion is already installed."; return
    }
    $cached = Join-Path $Cache "optipatcher\OptiPatcher_v$OptiPatcherVersion.asi"
    if (-not (Valid $cached $OptiPatcherSha256)) {
        Write-Host 'OptiPatcher (MIT, https://github.com/optiscaler/OptiPatcher) makes supported games, such as Spider-Man 2,'
        Write-Host "hand OptiScaler DLSS's own inputs on AMD GPUs; other games are left as they are."
        if (-not (Ask "Download OptiPatcher $OptiPatcherVersion (~105 KiB) and add it to OptiScaler's plugins?" $true)) {
            Write-Host 'OptiPatcher: not installed (-NoOptiPatcher skips this question).'; return
        }
        $file = Join-Path $Tmp 'OptiPatcher.asi'
        try { Invoke-WebRequest -Uri $OptiPatcherUrl -OutFile $file -UseBasicParsing }
        catch { Write-Host "OptiPatcher: not installed, download failed ($($_.Exception.Message))." -ForegroundColor Yellow; return }
        if (-not (Valid $file $OptiPatcherSha256)) {
            Write-Host "OptiPatcher: not installed, SHA-256 mismatch for $OptiPatcherUrl." -ForegroundColor Yellow; return
        }
        New-Item -ItemType Directory -Force -Path (Split-Path $cached) | Out-Null
        Move-Item -LiteralPath $file -Destination $cached -Force
    }
    New-Item -ItemType Directory -Force -Path $plugins | Out-Null
    Copy-Item -LiteralPath $cached -Destination $target -Force
    if ($Plugin) { Write-Host "Installed: $target"; return }
    [void](Opti-Key 'Plugins' 'LoadAsiPlugins' 'true' -Overwrite)
    Write-Host "Installed: $target (OptiScaler.ini [Plugins] LoadAsiPlugins=true)"
}

# d4r.asi beside this installer: connect it to OptiScaler (the plugin package: d4r's keys in OptiScaler.ini; the Linux
# add-on's files: D3D12 pair, OptiScaler.ini)
function Install-Asi {
    if ($Plugin) { Set-PluginKeys $optiIni $Runtime 'base'; return }
    if (-not (Test-Path -LiteralPath (Join-Path $Root 'd4r.asi'))) { return }
    $python = Get-Python
    Native { & $python (Join-Path $Runtime 'd4r_asi_install.py') $Root }
    if ($LASTEXITCODE -ne 0) { Fail 'could not set up d4r.asi (see above).' }
}

try {
    if ($EngineOnly) { $NoEngine = $false } else { Install-Dlls }
    Install-Engine
    if (-not $Universal) {
        Install-Asi
        Install-FsrRr
        Install-OptiPatcher
        Install-FrameGeneration
        Write-Host 'Done.'
    } else {
        Install-FsrRr
        $optiDrop = Join-Path $Cache 'OptiScaler'
        $asiDst = Join-Path $optiDrop 'plugins\d4r.asi'
        $iniDst = Join-Path $optiDrop 'plugins\d4r.ini'
        if ($GamePath) {
            $gameIni = Join-Path $GamePath 'OptiScaler.ini'
            $prevIni = $optiIni
            $optiIni = $gameIni
            $optiSub = Opti-Key 'Libraries' 'OptiDllPath'
            if (-not $optiSub -or $optiSub -eq 'auto') { $optiSub = 'OptiScaler' }
            $optiBase = if ([IO.Path]::IsPathRooted($optiSub)) { $optiSub } else { Join-Path $GamePath $optiSub }
            if (-not (Test-Path -LiteralPath $optiBase -PathType Container)) { $optiBase = $GamePath }
            $plugSub = Opti-Key 'Plugins' 'Path'
            $pluginsDir = if (-not $plugSub -or $plugSub -eq 'auto') { Join-Path $optiBase 'plugins' }
                          elseif ([IO.Path]::IsPathRooted($plugSub)) { $plugSub }
                          else { Join-Path $GamePath $plugSub }
            $optiIni = $prevIni
            New-Item -ItemType Directory -Force -Path $pluginsDir | Out-Null
            if (Test-Path -LiteralPath $asiDst) { Copy-Item -LiteralPath $asiDst -Destination (Join-Path $pluginsDir 'd4r.asi') -Force }
            if (Test-Path -LiteralPath $iniDst) { Copy-Item -LiteralPath $iniDst -Destination (Join-Path $pluginsDir 'd4r.ini') -Force }
            Write-Host "Installed clean 2-file plugin into $pluginsDir (d4r.asi + d4r.ini only)."
        }
        Write-Host 'Done.'
        Write-Host "Universal D4R is ready in: $Cache"
        Write-Host 'Drag & drop this folder into any game folder (next to the .exe, merging with OptiScaler\):'
        Write-Host "  $optiDrop"
        Write-Host 'It contains only:'
        Write-Host '  - OptiScaler\plugins\d4r.asi'
        Write-Host '  - OptiScaler\plugins\d4r.ini'
        Write-Host "Models and caches stay in $Cache (no duplication per game)."
    }
    if (-not $Universal -and $Plugin) {
        # OptiScaler makes games offer DLSS on AMD only while it finds an nvngx_dlss.dll below its folder
        if (-not (Test-Path -LiteralPath (Join-Path $Runtime 'nvngx_dlss.dll'))) {
            Write-Host "Warning: $Runtime\nvngx_dlss.dll is missing. Without it games do not offer DLSS. Run install.cmd again without -EngineOnly." -ForegroundColor Yellow
        }
        Write-Host "Start the game and choose DLSS in its settings. OptiScaler's menu (Insert) shows D4R as the upscaler."
        Write-Host "D4R's settings: $Runtime\d4r.ini. To remove D4R: $Runtime\uninstall.cmd"
    }
    if ($EngineFailed) {
        Write-Host "Note: the engine models for $EngineFailed were not built (reason above). D4R runs those on its normal path." -ForegroundColor Yellow
        Write-Host 'Fix the cause and run: install.cmd -EngineOnly' -ForegroundColor Yellow
    }
    $finished = $true
} finally {
    if (-not $Universal) {
        try { Record-NewFiles } catch { Write-Host "Could not update $InstalledLog ($($_.Exception.Message)); uninstall.cmd still finds d4r's files by name." }
    }
    Remove-Item -Recurse -Force -LiteralPath $Tmp -ErrorAction SilentlyContinue
}
# install.cmd's window would close before this can be read
if ($finished -and $env:D4R_INSTALL_CMD -and (Interactive)) { [void](Read-Host 'Finished. Press Enter to close') }
