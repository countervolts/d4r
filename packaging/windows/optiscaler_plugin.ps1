# d4r as a plugin of an OptiScaler the user already has: what install.ps1 and uninstall.ps1 share in the Windows plugin
# package (d4r\optiscaler_plugin.ps1; the proxy release does not contain it). Both dot-source it, and it uses their
# Fail, Interactive and Sha256. OptiScaler's own files are only read; of OptiScaler.ini only d4r's keys are changed.
# How OptiScaler finds a plugin (its dllmain.cpp and Config.cpp, nightly-20261224): it loads *.asi from [Plugins] Path,
# else from "plugins" in [Libraries] OptiDllPath (default OptiScaler), and takes relative paths from its own folder,
# which also holds OptiScaler.ini.
$OptiNightlyUrl = 'https://github.com/optiscaler/OptiScaler-nightly/releases'
# The names OptiScaler works under, and OptiScaler.dll as its archive has it
$OptiNames = 'dxgi.dll', 'winmm.dll', 'version.dll', 'dbghelp.dll', 'd3d12.dll', 'wininet.dll', 'winhttp.dll', 'OptiScaler.asi', 'OptiScaler.dll'
# d4r\plugin-install.txt, for the uninstaller; tab separated:
#   package  FOLDER                                   an extracted package inside the game folder
#   ini      FILE  Section.Key  OUR-VALUE  BEFORE     a key the installer changed
$RecordName = 'plugin-install.txt'
$Missing = '<missing>'
# Every byte is one character, so an INI in any 8-bit encoding is written back as it was
$Bytes = [Text.Encoding]::GetEncoding(28591)
$Utf8 = New-Object Text.UTF8Encoding $false

function Full-Path([string]$Dir, [string]$Path) {   # PATH from DIR, or $null when it is no path
    try { [IO.Path]::GetFullPath([IO.Path]::Combine($Dir, $Path)).TrimEnd('\') } catch { $null }
}
function Is-Inside([string]$Path, [string]$Dir) {
    ($Path.TrimEnd('\') + '\').StartsWith($Dir.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)
}
function Is-Same([string]$A, [string]$B) { $A.TrimEnd('\') -eq $B.TrimEnd('\') }
function Is-Dir([string]$Path) { $Path -and [IO.Directory]::Exists($Path) }
function Is-File([string]$Path) { $Path -and [IO.File]::Exists($Path) }

# --- OptiScaler.ini ---------------------------------------------------------------------------------------------------
# Read as OptiScaler does: names in any case, the last one counts when a key is there twice, "auto" is the default
function Read-Ini([string]$File) {
    $data = [IO.File]::ReadAllBytes($File)
    if ($data.Length -ge 2 -and (($data[0] -eq 0xFF -and $data[1] -eq 0xFE) -or ($data[0] -eq 0xFE -and $data[1] -eq 0xFF))) {
        Fail "$File is saved as UTF-16, which OptiScaler cannot read. Save it as UTF-8 and run this again."
    }
    , [Collections.Generic.List[string]]($Bytes.GetString($data) -split "`n")
}
function Find-Key($Lines, [string]$Section, [string]$Key) {   # the key's line, the line to insert it after, its value
    $current = ''; $found = @{ Line = -1; After = -1; Value = $null }
    for ($i = 0; $i -lt $Lines.Count; $i++) {
        $line = $Lines[$i]
        if ($i -eq 0 -and $line.StartsWith([string]$Bytes.GetString([byte[]](0xEF, 0xBB, 0xBF)), [StringComparison]::Ordinal)) { $line = $line.Substring(3) }
        $line = $line.Trim()
        if (-not $line -or $line[0] -eq ';' -or $line[0] -eq '#') { continue }
        if ($line[0] -eq '[') {
            $current = $line.Substring(1).Split(']')[0].Trim()
            if ($current -eq $Section) { $found.After = $i }
            continue
        }
        if ($current -ne $Section) { continue }
        $found.After = $i
        $at = $line.IndexOf('=')
        if ($at -gt 0 -and $line.Substring(0, $at).Trim() -eq $Key) {
            $found.Line = $i
            $found.Value = $Utf8.GetString($Bytes.GetBytes($line.Substring($at + 1).Trim()))
        }
    }
    $found
}
function Get-Key($Lines, [string]$Name) { $section, $key = $Name -split '\.', 2; (Find-Key $Lines $section $key).Value }
function Set-Key($Lines, [string]$Name, [string]$Value) {   # VALUE, or $Missing to take the key out
    $section, $key = $Name -split '\.', 2
    $found = Find-Key $Lines $section $key
    $text = "$key=$($Bytes.GetString($Utf8.GetBytes($Value)))"
    if ($found.Line -ge 0) {
        if ($Value -eq $Missing) { $Lines.RemoveAt($found.Line); return }
        $Lines[$found.Line] = $text + $(if ($Lines[$found.Line].EndsWith("`r")) { "`r" } else { '' })
        return
    }
    if ($Value -eq $Missing) { return }
    $cr = $(if ($Lines.Count -gt 1 -and $Lines[0].EndsWith("`r")) { "`r" } else { '' })
    $new = @($text)
    $at = $found.After + 1
    if ($found.After -lt 0) { $new = @("[$section]", $text); $at = $Lines.Count }
    # the file's last line has no line end of its own ('' after a final newline)
    if ($at -eq $Lines.Count) {
        if ($Lines[$at - 1] -eq '') { $at-- } else { $Lines[$at - 1] = $Lines[$at - 1].TrimEnd("`r") + $cr; $Lines.Add('') }
    }
    for ($i = 0; $i -lt $new.Count; $i++) { $Lines.Insert($at + $i, $new[$i] + $cr) }
}
function Is-Auto([string]$Value) { -not $Value -or $Value -eq 'auto' }   # also a key that is missing or empty
# Writes the INI after copying it to BACKUP; a read-only file stays read-only
function Write-Ini([string]$File, $Lines, [string]$Backup) {
    [IO.File]::Copy($File, $Backup, $true)
    $attributes = [IO.File]::GetAttributes($File)
    [IO.File]::SetAttributes($Backup, [IO.FileAttributes]::Normal)
    if ($attributes -band [IO.FileAttributes]::ReadOnly) { [IO.File]::SetAttributes($File, [IO.FileAttributes]::Normal) }
    try { [IO.File]::WriteAllBytes($File, $Bytes.GetBytes($Lines -join "`n")) }
    finally { if ($attributes -band [IO.FileAttributes]::ReadOnly) { [IO.File]::SetAttributes($File, $attributes) } }
}
# [Libraries] NvngxPath names d4r's shim, its ASI or its DLSS-G host: how installs without the Plugin API ran d4r
function Is-D4rRoute([string]$Value) {
    $path = '\' + $Value.Trim().Trim('"').Replace('/', '\').ToLowerInvariant()
    $path.EndsWith('\d4r.asi') -or $path.EndsWith('\d4r\nvngx.dll') -or $path.Contains('\d4r\fg\dlssg\')
}

# --- the game folder, OptiScaler and its plugin folder ----------------------------------------------------------------
# The OptiScaler DLL in DIR: Path, Api (it has RegisterProvider, Plugin API v3), or $null. Its bytes are only read:
# "OptiPluginInit" is the export it looks up in plugins, "Registering provider" is RegisterProvider's log line.
function Find-OptiScaler([string]$Dir) {
    $old = $null
    foreach ($name in $OptiNames) {
        $file = Join-Path $Dir $name
        if (-not (Is-File $file)) { continue }
        $stream = [IO.File]::Open($file, 'Open', 'Read', 'ReadWrite, Delete')
        try { $data = New-Object byte[] $stream.Length; $read = 0
              while ($read -lt $data.Length) { $n = $stream.Read($data, $read, $data.Length - $read); if ($n -le 0) { break }; $read += $n } }
        finally { $stream.Dispose() }
        $text = $Bytes.GetString($data)
        if ($text.IndexOf('OptiScaler', [StringComparison]::Ordinal) -lt 0) { continue }
        if ($text.IndexOf('OptiPluginInit', [StringComparison]::Ordinal) -ge 0 -and
            $text.IndexOf('Registering provider', [StringComparison]::Ordinal) -ge 0) { return @{ Path = $file; Api = $true } }
        if (-not $old) { $old = @{ Path = $file; Api = $false } }
    }
    $old
}
# The folder with OptiScaler.ini in or above DIR; one that also holds OptiScaler itself is preferred
function Find-GameAbove([string]$Dir) {
    $first = $null
    for ($d = $Dir; $d; $d = Split-Path -Parent $d) {
        if (-not (Is-File (Join-Path $d 'OptiScaler.ini'))) { continue }
        if (Find-OptiScaler $d) { return $d }
        if (-not $first) { $first = $d }
    }
    $first
}
# The folder with OptiScaler.ini for a path the user gave: the game's folder, a folder above it, or a file in it.
# Prints why when there is none, and returns $null.
function Find-GameIn([string]$Path) {
    $path = Full-Path (Get-Location -PSProvider FileSystem).ProviderPath $Path.Trim([char[]]" `"'")
    if (Is-File $path) { $path = Split-Path -Parent $path }
    if (-not (Is-Dir $path)) { Write-Host "  There is no folder $Path"; return $null }
    if (Is-File (Join-Path $path 'OptiScaler.ini')) { return $path }
    $found = @(Get-ChildItem -LiteralPath $path -Recurse -Depth 6 -Filter 'OptiScaler.ini' -File -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -eq 'OptiScaler.ini' } | ForEach-Object { $_.DirectoryName })
    if ($found.Count -eq 1) { return $found[0] }
    if ($found.Count) {
        Write-Host "  There is more than one OptiScaler.ini in ${path}. Give the folder of the one to use:"
        $found | ForEach-Object { Write-Host "    $_" }
        return $null
    }
    if (Find-OptiScaler $path) {
        Write-Host "  $path has OptiScaler, but no OptiScaler.ini. Copy the one from OptiScaler's zip there."
    } else { Write-Host "  There is no OptiScaler in $path (no OptiScaler.ini)." }
    return $null
}
# The folders Steam, Epic and GOG installed games in
function Game-Roots {
    $roots = @()
    try {
        $steam = (Get-ItemProperty 'HKCU:\Software\Valve\Steam' -ErrorAction Stop).SteamPath
        $libraries = @($steam) + @([regex]::Matches([IO.File]::ReadAllText((Join-Path $steam 'steamapps\libraryfolders.vdf')), '"path"\s+"([^"]+)"') |
            ForEach-Object { $_.Groups[1].Value.Replace('\\', '\') })
        foreach ($library in $libraries) {
            $common = Join-Path $library 'steamapps\common'
            if (Is-Dir $common) { $roots += [IO.Directory]::GetDirectories($common) }
        }
    } catch {}
    foreach ($item in @(Get-ChildItem "$env:ProgramData\Epic\EpicGamesLauncher\Data\Manifests\*.item" -ErrorAction SilentlyContinue)) {
        try { $roots += (ConvertFrom-Json ([IO.File]::ReadAllText($item.FullName))).InstallLocation } catch {}
    }
    $roots += @(Get-ItemProperty 'HKLM:\SOFTWARE\WOW6432Node\GOG.com\Games\*' -ErrorAction SilentlyContinue | ForEach-Object { $_.path })
    @($roots | Where-Object { Is-Dir $_ } | ForEach-Object { [IO.Path]::GetFullPath($_).TrimEnd('\') } | Sort-Object -Unique)
}
# The folders with OptiScaler.ini in ROOTS, at most four levels down; stops looking after SECONDS
function Find-Games([string[]]$Roots, [int]$Seconds = 15) {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    foreach ($root in $Roots) {
        $level = @($root)
        for ($depth = 0; $depth -le 4 -and $level.Count; $depth++) {
            $found = @($level | Where-Object { Is-File (Join-Path $_ 'OptiScaler.ini') })
            if ($found.Count) { $found; break }
            if ($clock.Elapsed.TotalSeconds -gt $Seconds) { return }
            $level = @(foreach ($dir in $level) { try { [IO.Directory]::GetDirectories($dir) } catch {} })
        }
    }
}
# ANSWER is a number from the list GAMES, or a folder
function Pick-Game([string]$Answer, [string[]]$Games) {
    $number = 0
    if ([int]::TryParse($Answer, [ref]$number) -and -not (Is-Dir $Answer)) {
        if ($number -ge 1 -and $number -le $Games.Count) { return $Games[$number - 1] }
        Write-Host "  There is no number $number in the list."
        return $null
    }
    Find-GameIn $Answer
}
function Ask-Game {
    if (-not (Interactive)) { return $null }
    Write-Host 'Looking for games with OptiScaler...'
    $games = @(Find-Games (Game-Roots))
    if ($games.Count) {
        Write-Host 'Which game?'
        for ($i = 0; $i -lt $games.Count; $i++) {
            $there = $(if (Is-File (Join-Path $games[$i] 'OptiScaler\plugins\d4r.asi')) { '   (has d4r: updates it)' } else { '' })
            Write-Host "  $($i + 1). $($games[$i])$there"
        }
        Write-Host "Not in the list? Give the folder that holds OptiScaler (OptiScaler.ini, next to the game's .exe)."
    } else {
        Write-Host "Which game? Give the folder that holds OptiScaler (OptiScaler.ini, next to the game's .exe)."
    }
    while ($true) {
        $answer = (Read-Host $(if ($games.Count) { 'Number or folder (Enter to stop)' } else { 'Folder (or drag it into this window; Enter to stop)' })).Trim()
        if (-not $answer) { return $null }
        $game = Pick-Game $answer $games
        if ($game) { return $game }
    }
}
function Opti-Folder([string]$Game, $Lines) {   # [Libraries] OptiDllPath: OptiScaler's DLLs, and streamline\
    $value = Get-Key $Lines 'Libraries.OptiDllPath'
    if ($null -eq $value -or $value -eq 'auto') { $value = 'OptiScaler' }
    $dir = Full-Path $Game $value
    if (Is-Dir $dir) { $dir } else { $Game }
}
function Plugin-Folder([string]$Game, $Lines) {   # where OptiScaler looks for *.asi; it may not exist yet
    $value = Get-Key $Lines 'Plugins.Path'
    if (-not (Is-Auto $value)) {
        $dir = Full-Path $Game $value
        if (Is-Dir $dir) { return $dir }
        Write-Host "OptiScaler.ini: [Plugins] Path=$value is not a folder, so OptiScaler uses its default one."
    }
    Join-Path (Opti-Folder $Game $Lines) 'plugins'
}

# --- files ------------------------------------------------------------------------------------------------------------
# FILE is in use by a running program: a loaded DLL cannot be opened for writing
function In-Use([string]$File) {
    if (-not (Is-File $File) -or ([IO.File]::GetAttributes($File) -band [IO.FileAttributes]::ReadOnly)) { return $false }
    try { [IO.File]::Open($File, 'Open', 'ReadWrite', 'ReadWrite, Delete').Dispose(); $false }
    catch {
        $e = $_.Exception.GetBaseException()
        $e -is [IO.IOException] -and ($e.HResult -band 0xFFFF) -in 32, 33, 1224
    }
}
function Assert-Writable([string]$Dir) {
    $probe = Join-Path $Dir ".d4r-write-test-$([Guid]::NewGuid().ToString('N').Substring(0, 8))"
    try { [IO.File]::WriteAllText($probe, ''); [IO.File]::Delete($probe) }
    catch { Fail "cannot write to $Dir ($($_.Exception.GetBaseException().Message)). Run install.cmd as administrator, or give your user write access to the game folder." }
}
function Copy-Over([string]$Source, [string]$Destination) {   # also over a read-only file; the copy is writable
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $Destination))
    if (Is-File $Destination) { [IO.File]::SetAttributes($Destination, [IO.FileAttributes]::Normal) }
    [IO.File]::Copy($Source, $Destination, $true)
    [IO.File]::SetAttributes($Destination, [IO.FileAttributes]::Normal)
}
# d4r\package-files.sha256: path (with \, relative to the folder holding d4r\) -> SHA-256
function Read-PackageList([string]$Runtime) {
    $list = [ordered]@{}
    $file = Join-Path $Runtime 'package-files.sha256'
    if (Is-File $file) {
        foreach ($line in [IO.File]::ReadAllLines($file)) {
            if ($line -match '^([0-9a-f]{64}) [ *](.+)$') { $list[$Matches[2].Replace('/', '\')] = $Matches[1] }
        }
    }
    $list
}
# d4r.ini on an update: the new file with the values the user changed. DEFAULTS is the d4r.ini the old version shipped
# ($null when unknown: then every value that differs from the new file counts as the user's).
function Merge-D4rIni([string]$New, [string]$Old, [string]$Defaults) {
    $lines = Read-Ini $New; $user = Read-Ini $Old
    $shipped = $(if ($Defaults) { Read-Ini $Defaults } else { $null })
    $kept = @(); $section = ''
    foreach ($raw in $user) {
        $line = $raw.Trim()
        if (-not $line -or $line[0] -eq ';' -or $line[0] -eq '#') { continue }
        if ($line[0] -eq '[') { $section = $line.Substring(1).Split(']')[0].Trim(); continue }
        $at = $line.IndexOf('=')
        if ($at -le 0 -or -not $section) { continue }
        $name = "$section.$($line.Substring(0, $at).Trim())"
        $value = Get-Key $user $name
        if ($null -ne $shipped -and $value -ceq (Get-Key $shipped $name)) { continue }
        if ($value -ceq (Get-Key $lines $name)) { continue }
        Set-Key $lines $name $value
        $kept += "[$section] $($line.Substring(0, $at).Trim())=$value"
    }
    @{ Lines = $lines; Kept = $kept }
}

# --- the install record -----------------------------------------------------------------------------------------------
function Read-Record([string]$Runtime) {
    $file = Join-Path $Runtime $RecordName
    $rows = New-Object Collections.Generic.List[object]
    if (Is-File $file) { foreach ($line in [IO.File]::ReadAllLines($file, $Utf8)) { if ($line) { $rows.Add([string[]]($line -split "`t")) } } }
    , $rows
}
# NAME's row, or nothing
function Find-Row($Rows, [string]$Ini, [string]$Name) {
    foreach ($row in $Rows) { if ($row[0] -eq 'ini' -and $row.Count -eq 5 -and $row[1] -eq $Ini -and $row[2] -eq $Name) { return , $row } }
}
# VALUE is what CURRENT says; OptiScaler's menu saves its own defaults (0, nofg) as auto
function Holds([string]$Current, [string]$Value) { $Current -eq $Value -or ((Is-Auto $Current) -and $Value -in '0', 'nofg') }
function Write-Record([string]$Runtime, $Rows) {
    [IO.File]::WriteAllLines((Join-Path $Runtime $RecordName), [string[]]@($Rows | ForEach-Object { $_ -join "`t" }), $Utf8)
}
# Sets NAME=VALUE in LINES and notes it in ROWS; the value from before the first install stays the one to go back to
function Set-RecordedKey($Lines, $Rows, [string]$Ini, [string]$Name, [string]$Value, $Before) {
    if ($null -eq $Before) { $Before = $Missing }
    Set-Key $Lines $Name $Value
    $row = Find-Row $Rows $Ini $Name
    if ($row) { $row[3] = $Value; return }
    $Rows.Add([string[]]('ini', $Ini, $Name, $Value, $Before))
}

# --- install ----------------------------------------------------------------------------------------------------------
# d4r\plugin.settings, the one table of d4r's keys: When (need, default, fg, native, driver, linux), Name (Section.Key), Value
function Read-PluginTable([string]$Runtime) {
    foreach ($line in [IO.File]::ReadAllLines((Join-Path $Runtime 'plugin.settings'))) {
        if ($line -match '^\s*(need|default|fg|native|driver|linux)\s+([^=\s]+)\s*=\s*(.*?)\s*$') { [pscustomobject]@{ When = $Matches[1]; Name = $Matches[2]; Value = $Matches[3] } }
    }
}
function Stop-NoOptiScaler([string]$Why) {
    Fail ("$Why`nThis package is a plugin for OptiScaler and does not contain it. Put a current OptiScaler nightly in the game first:`n" +
        "  $OptiNightlyUrl`nExtract it next to the game's .exe and run its setup_windows.bat. Then run this installer again.")
}
# Finds the game and its OptiScaler, checks both, and puts the plugin (PACKAGE\d4r.asi, PACKAGE\d4r) into OptiScaler's
# plugin folder. SCRIPTS holds this installer's own files. Returns Game, Ini, Plugins (the folder) and Opti (its DLLs).
function Install-PluginFiles([string]$Package, [string]$Scripts, [string]$GamePath) {
    $source = Join-Path $Package 'd4r'
    $list = Read-PackageList $source
    $absent = @($list.Keys | Where-Object { -not (Is-File (Join-Path $Package $_)) })
    if (-not $list.Count -or $absent.Count) {
        Fail "this package is not complete ($(if ($absent.Count) { "$($absent.Count) of $($list.Count) files missing: $(($absent | Select-Object -First 5) -join ', ')$(if ($absent.Count -gt 5) { ', ...' })" } else { 'd4r\package-files.sha256 is missing' })). Extract the whole zip again; if a virus scanner removed files, restore them."
    }
    $game = $(if ($GamePath) { Find-GameIn $GamePath } else { Find-GameAbove $Package })
    if (-not $game -and -not $GamePath) { $game = Ask-Game }
    if (-not $game) {
        Stop-NoOptiScaler $(if ($GamePath) { "no OptiScaler to add d4r to in $GamePath." } else {
            "no OptiScaler.ini found in or above $Package. Name the game's folder: install.cmd -Game `"C:\path\to\the game`"" })
    }
    $opti = Find-OptiScaler $game
    if (-not $opti) { Stop-NoOptiScaler "$game has an OptiScaler.ini, but not OptiScaler itself ($(($OptiNames | Select-Object -First 8) -join ', '))." }
    # d4r's own release brings a patched OptiScaler: that install has its own route to d4r and its own uninstaller
    $proxy = Read-PackageList (Join-Path $game 'd4r')
    if ($proxy.Contains('dxgi.dll') -and $proxy['dxgi.dll'] -eq (Sha256 $opti.Path)) {
        Stop-NoOptiScaler "$($opti.Path) is the OptiScaler from d4r's own full release, not a stock one. Run uninstall.cmd in $game first."
    }
    if (-not $opti.Api) {
        Stop-NoOptiScaler "$($opti.Path) is too old: it has no Plugin API v3, which the current nightlies have. If it came with d4r's own full release, run that release's uninstall.cmd first."
    }
    $ini = Join-Path $game 'OptiScaler.ini'
    $lines = Read-Ini $ini
    $plugins = Plugin-Folder $game $lines
    $target = Join-Path $plugins 'd4r'
    Write-Host "OptiScaler: $($opti.Path)"
    Write-Host "Plugin folder: $plugins"
    if ((Split-Path -Leaf $opti.Path) -eq 'OptiScaler.dll') {
        Write-Host 'Note: OptiScaler.dll still has its original name, so the game does not load it by itself. Run its setup_windows.bat.' -ForegroundColor Yellow
    }
    foreach ($file in @($opti.Path, (Join-Path $plugins 'd4r.asi')) + @(Get-Dlls $target)) {
        if (In-Use $file) { Fail "$file is in use. Close the game, then run this installer again. Nothing was changed." }
    }
    Assert-Writable $game
    $created = -not (Is-Dir $plugins)
    [void][IO.Directory]::CreateDirectory($plugins)
    Assert-Writable $plugins

    if (-not (Is-Same $Package $plugins)) {
        # .NET and OptiScaler itself stop at 259 characters
        $long = $list.Keys | Where-Object { $_ -match '^d4r(\\|\.asi$)' } | Sort-Object Length -Descending | Select-Object -First 1
        if ((Join-Path $plugins $long).Length -gt 259) {
            if ($created) { [IO.Directory]::Delete($plugins) }
            Fail "the game's path is too long for Windows: $(Join-Path $plugins $long) has more than 259 characters. Move the game to a shorter path."
        }
        Copy-Plugin $Package $plugins $list
    } elseif ((Sha256 (Join-Path $target 'd4r.ini')) -eq $list['d4r\d4r.ini']) {
        Copy-Over (Join-Path $target 'd4r.ini') (Join-Path $target 'd4r.ini.default')   # what an update compares with
    }
    if (-not (Is-Same $Scripts $target)) {
        foreach ($name in 'install.cmd', 'install.ps1', 'uninstall.cmd', 'uninstall.ps1') { Copy-Over (Join-Path $Scripts $name) (Join-Path $target $name) }
    }
    if (-not (Is-Same $Package $plugins) -and (Is-Inside $Package $game)) {
        $rows = Read-Record $target
        if (-not ($rows | Where-Object { $_[0] -eq 'package' -and $_[1] -eq $Package })) { $rows.Add([string[]]('package', $Package)); Write-Record $target $rows }
    }
    if (-not (Is-Same (Join-Path $game 'd4r') $target) -and -not (Is-Same $Package $game) -and (Is-File (Join-Path $game 'd4r\nvngx.dll'))) {
        Write-Host "Note: $game\d4r is left from another d4r install and is not used by the plugin. If you changed settings in its d4r.ini, set them in $target\d4r.ini too; then you can delete that folder." -ForegroundColor Yellow
    }
    @{ Game = $game; Ini = $ini; Plugins = $plugins; Opti = (Opti-Folder $game $lines) }
}
function Get-Dlls([string]$Dir) {
    if (Is-Dir $Dir) { Get-ChildItem -LiteralPath $Dir -Recurse -File -Force | Where-Object { $_.Extension -in '.dll', '.asi' } | ForEach-Object { $_.FullName } }
}
# The package's files into PLUGINS, over an older d4r there: only what differs is copied, files only the old version
# had go, and what the installer and the user added (NVIDIA's DLLs, the models, logs) stays. d4r.asi comes last.
function Copy-Plugin([string]$Package, [string]$Plugins, $List) {
    $target = Join-Path $Plugins 'd4r'
    $old = Read-PackageList $target
    foreach ($name in $old.Keys) {
        $file = Join-Path $Plugins $name
        if ($name -like 'd4r\*' -and -not $List.Contains($name) -and $name -ne 'd4r\d4r.ini' -and (Is-File $file) -and (Sha256 $file) -eq $old[$name]) {
            [IO.File]::SetAttributes($file, [IO.FileAttributes]::Normal); [IO.File]::Delete($file)
        }
    }
    $names = @($List.Keys | Where-Object { $_ -like 'd4r\*' -and $_ -ne 'd4r\d4r.ini' }) + 'd4r.asi'
    $copied = 0
    if (-not $old.Count) { Write-Host 'Copying the plugin...' }
    # the d4r.ini first: a run that is interrupted later must not take the new one for the user's
    $newIni = Join-Path $Package 'd4r\d4r.ini'; $userIni = Join-Path $target 'd4r.ini'; $defaults = Join-Path $target 'd4r.ini.default'
    if ((Is-File $userIni) -and -not ($old.Contains('d4r\d4r.ini') -and (Sha256 $userIni) -eq $old['d4r\d4r.ini'])) {
        $merged = Merge-D4rIni $newIni $userIni $(if (Is-File $defaults) { $defaults } else { $null })
        [IO.File]::SetAttributes($userIni, [IO.FileAttributes]::Normal)
        [IO.File]::WriteAllBytes($userIni, $Bytes.GetBytes($merged.Lines -join "`n"))
        if ($merged.Kept.Count) { Write-Host "d4r.ini: kept your settings: $($merged.Kept -join ', ')" }
    } else { Copy-Over $newIni $userIni }
    Copy-Over $newIni $defaults
    foreach ($name in $names) {
        $file = Join-Path $Plugins $name
        if ((Is-File $file) -and (Sha256 $file) -eq $List[$name]) { continue }
        Copy-Over (Join-Path $Package $name) $file
        $copied++
    }
    # what is here now: without the package's files beside d4r\, which stay in the package
    [IO.File]::WriteAllLines((Join-Path $target 'package-files.sha256'), [string[]]@($List.Keys |
        Where-Object { $_ -like 'd4r\*' -or $_ -eq 'd4r.asi' } | ForEach-Object { "$($List[$_])  $($_.Replace('\', '/'))" }), $Utf8)
    Write-Host $(if ($copied) { "Installed: $Plugins\d4r.asi and $target ($copied of $($names.Count) files new or changed)" } else { "$Plugins\d4r.asi and $target are up to date." })
}
# d4r's keys in OptiScaler.ini (GROUP: base, or after frame generation was set up fg, or native
# for a game with its own DLSS-G, or driver where AMD's driver times its frames), with one backup and the record
function Set-PluginKeys([string]$Ini, [string]$Runtime, [string]$Group) {
    $lines = Read-Ini $Ini; $rows = Read-Record $Runtime
    $before = $lines -join "`n"; $set = @(); $recorded = $rows.Count; $taken = $false
    $table = @(Read-PluginTable $Runtime)
    if ($Group -eq 'base') {
        # From a d4r proxy install, or an ASI install from before the Plugin API: NvngxPath's route to d4r goes, "dlss",
        # which meant d4r through that route, becomes the plugin's name, and its frame generation choice is made anew
        $route = Get-Key $lines 'Libraries.NvngxPath'
        if ($route -and (Is-D4rRoute $route)) {
            Set-Key $lines 'Libraries.NvngxPath' 'auto'
            $set += "[Libraries] NvngxPath=auto (was $route)"
            if ((Get-Key $lines 'Upscalers.Dx12Upscaler') -eq 'dlss') { Set-Key $lines 'Upscalers.Dx12Upscaler' 'auto' }
            $host_ = $route.Replace('/', '\') -like '*d4r\fg\dlssg\*'
            foreach ($key in 'Enabled', 'FGInput', 'FGOutput', 'FGNvngxReplacement') {
                $value = Get-Key $lines "FrameGen.$key"
                if ($null -ne $value -and ($host_ -or $value -in 'false', 'nofg')) {
                    Set-Key $lines "FrameGen.$key" 'auto'
                    $row = Find-Row $rows $Ini "FrameGen.$key"
                    if ($row) { $row[3] = 'auto' }   # not a choice of the user's
                }
            }
        }
        # keys earlier versions set here that only Linux needs: back to the value from before, unless changed since
        foreach ($old in @($table | Where-Object { $_.When -eq 'linux' })) {
            foreach ($row in @($rows | Where-Object { $_[0] -eq 'ini' -and $_.Count -eq 5 -and $_[1] -eq $Ini -and $_[2] -eq $old.Name })) {
                if ((Get-Key $lines $old.Name) -eq $row[3]) {
                    $section, $key = $old.Name -split '\.', 2
                    Set-Key $lines $old.Name $row[4]
                    $set += "[$section] $key=$($row[4]) (an earlier version set $($row[3]), which hid DLSS in some games)"
                }
                [void]$rows.Remove($row)
            }
        }
        $wanted = @($table | Where-Object { $_.When -in 'need', 'default' })
    } else {
        $native = @($table | Where-Object { $_.When -eq 'native' })
        $wanted = @($table | Where-Object { $_.When -eq 'fg' })
        foreach ($when in @{ fg = @(); native = @('native'); driver = 'native', 'driver' }[$Group]) {
            $over = @($table | Where-Object { $_.When -eq $when })
            $wanted = @($wanted | Where-Object { $_.Name -notin $over.Name }) + $over
        }
        $route = @($wanted | Where-Object { $_.Name -in 'FrameGen.FGInput', 'FrameGen.FGOutput' })
        $there = -not ($route | Where-Object { -not (Holds (Get-Key $lines $_.Name) $_.Value) })
        $picked = @($route | Where-Object { $row = Find-Row $rows $Ini $_.Name; -not (Holds (Get-Key $lines $_.Name) $(if ($row) { $row[3] } else { 'nofg' })) })
        # nothing more to set when the route is there, unless the user picked the game's own DLSS-G before d4r did
        if ($(if ($there) { $Group -eq 'fg' -or 'FrameGen.FGInput' -notin $picked.Name } else { $picked })) {
            $wanted = @($wanted | Where-Object { $_.Name -eq 'FrameGen.FGNvngxReplacement' })
            if (-not $there) {
                Write-Host 'OptiScaler.ini already has a frame generation choice, so it stays. To use d4r''s DLSS Frame Generation: in OptiScaler''s'
                Write-Host "  menu (Insert) pick the FG $(switch ($Group) { native { 'input "DLSSG via Nvngx"' } driver { 'input "DLSSG via Streamline", the FG output "Flip Meter"' } default { 'output DLSSG' } }) and `"d4r`" as the FG Nvngx replacement, save the INI and restart the game."
            }
        } else {
            # what only the other route has goes back to the value from before
            foreach ($old in @($native | Where-Object { $_.Name -notin $wanted.Name })) {
                $row = Find-Row $rows $Ini $old.Name
                if (-not $row -or -not (Holds (Get-Key $lines $old.Name) $row[3])) { continue }
                $section, $key = $old.Name -split '\.', 2
                Set-Key $lines $old.Name $row[4]
                $set += "[$section] $key=$($row[4])"
                [void]$rows.Remove($row)
            }
        }
    }
    foreach ($want in $wanted) {
        $value = Get-Key $lines $want.Name
        if ($value -eq $want.Value) {
            # the driver's route, picked in OptiScaler's menu since: d4r's from here on, so -FramePacing normal goes back from it
            $row = $(if ($Group -eq 'driver') { Find-Row $rows $Ini $want.Name })
            if ($row -and $row[3] -ne $value) { $row[3] = $value; $taken = $true }
            continue
        }
        $free = (Is-Auto $value) -or $want.When -eq 'need' -or ($want.Name -in 'FrameGen.FGInput', 'FrameGen.FGOutput' -and $value -eq 'nofg')
        # set by d4r before: the user's when changed since (OptiScaler saves an FGNvngxReplacement it does not use as auto)
        $row = $(if ($Group -ne 'base' -and $want.Name -ne 'FrameGen.FGNvngxReplacement') { Find-Row $rows $Ini $want.Name })
        if ($row) {
            if (Holds $value $want.Value) { continue }
            $free = Holds $value $row[3]
        }
        $section, $key = $want.Name -split '\.', 2
        if (-not $free) { Write-Host "OptiScaler.ini: kept your [$section] $key=$value (d4r's would be $($want.Value))"; continue }
        Set-RecordedKey $lines $rows $Ini $want.Name $want.Value $value
        $set += "[$section] $key=$($want.Value)"
    }
    if ($taken -or $rows.Count -lt $recorded) { Write-Record $Runtime $rows }
    if (($lines -join "`n") -ceq $before) { Write-Host "OptiScaler.ini: nothing to change$(if ($Group -ne 'base') { ' for frame generation' })."; return }
    $backup = "$Ini.d4r-backup.$(Get-Date -Format 'yyyyMMdd-HHmmss')"
    for ($i = 1; Is-File $backup; $i++) { $backup = "$($backup -replace '-\d$', '')-$i" }
    Write-Record $Runtime $rows
    Write-Ini $Ini $lines $backup
    Write-Host "OptiScaler.ini: set $($set -join ', ')"
    Write-Host "  The file from before is $backup"
}

# --- uninstall --------------------------------------------------------------------------------------------------------
# What to set back in the INIs: File, Name, Ours, Before. A key is only listed while it still has d4r's value; an
# upscaler or FG replacement that names d4r in any other way goes back to auto, since d4r is gone.
function Plan-IniUndo([string]$Runtime, [string]$Game) {
    $here = $(if ($Game) { Join-Path $Game 'OptiScaler.ini' } else { $null })
    $seen = @{}
    $rows = @(Read-Record $Runtime | ForEach-Object { $_ } | Where-Object { $_[0] -eq 'ini' -and $_.Count -eq 5 } | ForEach-Object {
        # a game folder that was moved since: the INI found from here
        @{ File = $(if (Is-File $_[1]) { $_[1] } else { $here }); Name = $_[2]; Ours = $_[3]; Before = $_[4] } })
    if (Is-File $here) {
        foreach ($name in 'Upscalers.Dx11Upscaler', 'Upscalers.Dx12Upscaler', 'Upscalers.VulkanUpscaler', 'Upscalers.RRUpscaler', 'FrameGen.FGNvngxReplacement') {
            $rows += @{ File = $here; Name = $name; Ours = 'd4r'; Before = 'auto' }
        }
        $route = Get-Key (Read-Ini $here) 'Libraries.NvngxPath'
        if ($route -and (Is-D4rRoute $route)) { $rows += @{ File = $here; Name = 'Libraries.NvngxPath'; Ours = $route; Before = 'auto' } }
    }
    foreach ($row in $rows) {
        if (-not (Is-File $row.File) -or $seen["$($row.File)|$($row.Name)"]) { continue }
        if ((Get-Key (Read-Ini $row.File) $row.Name) -ne $row.Ours) { continue }
        $seen["$($row.File)|$($row.Name)"] = $true
        $row
    }
}
function Undo-Ini($Undo) {
    foreach ($file in @($Undo | ForEach-Object { $_.File } | Select-Object -Unique)) {
        $lines = Read-Ini $file
        foreach ($row in $Undo) { if ($row.File -eq $file) { Set-Key $lines $row.Name $row.Before } }
        Write-Ini $file $lines "$file.d4r-uninstall-backup"
        Write-Host "Set d4r's keys back: $file"
    }
}
