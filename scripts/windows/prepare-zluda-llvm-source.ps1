[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$LlvmSourceRoot)
$ErrorActionPreference='Stop'
$repo=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$expected='ff4dc1f7c9e1c64d4d69e40f4ed30c2280a96dfd'
$actual=(& git -C $LlvmSourceRoot rev-parse HEAD).Trim()
if ($LASTEXITCODE -or $actual -ne $expected) { throw "Expected audited ZLUDA LLVM source $expected, found $actual; review the patch against this revision." }
$patches=@(Get-ChildItem (Join-Path $repo 'patches/zluda-llvm') -Filter *.patch | Sort-Object Name)
foreach ($patch in $patches) {
    $oldPreference=$ErrorActionPreference
    try {
        $ErrorActionPreference='Continue'
        & git -C $LlvmSourceRoot apply --reverse --check $patch.FullName 2>$null
        $applied=($LASTEXITCODE -eq 0)
    } finally { $ErrorActionPreference=$oldPreference }
    if (!$applied) {
        & git -C $LlvmSourceRoot apply --check $patch.FullName
        if ($LASTEXITCODE) { throw "LLVM source patch conflicts: $($patch.Name)" }
        & git -C $LlvmSourceRoot apply $patch.FullName
        if ($LASTEXITCODE) { throw "LLVM source patch failed: $($patch.Name)" }
    }
    Write-Host "LLVM source patch present: $($patch.Name)"
}
# The audited patches are the entire intended LLVM delta: the source must equal the base with exactly these applied
# (0001 the gfx1154 backport; 0002 patches/zluda 0009's strict floating-point division operand selection and sinking
# fixes, which the Linux build applies to the same submodule, issue #68). Checked against a temporary index that holds
# the base plus the patches, so the audit does not depend on how the diffs are formatted.
$index=Join-Path $repo ('build/llvm-source-audit-'+[Guid]::NewGuid().ToString('N')+'.index')
New-Item -ItemType Directory -Force (Split-Path $index) | Out-Null
$oldIndex=$env:GIT_INDEX_FILE
try {
    $env:GIT_INDEX_FILE=$index
    & git -C $LlvmSourceRoot read-tree HEAD
    if ($LASTEXITCODE) { throw 'Cannot audit the LLVM source (read-tree).' }
    foreach ($patch in $patches) {
        & git -C $LlvmSourceRoot apply --cached $patch.FullName
        if ($LASTEXITCODE) { throw "Cannot audit the LLVM source: $($patch.Name) does not apply to the base." }
    }
    # the temporary index has no stat data: refresh it so that only content differences count
    & git -C $LlvmSourceRoot update-index -q --refresh | Out-Null
    & git -C $LlvmSourceRoot diff --quiet
    if ($LASTEXITCODE -eq 1) { throw 'LLVM source contains changes outside the audited patches (patches/zluda-llvm).' }
    if ($LASTEXITCODE) { throw 'Cannot audit the LLVM source diff.' }
} finally {
    $env:GIT_INDEX_FILE=$oldIndex
    if (Test-Path -LiteralPath $index) { Remove-Item -LiteralPath $index }
}
