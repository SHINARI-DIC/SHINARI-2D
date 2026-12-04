<#
.SYNOPSIS
Install the optional SHINARI-2D GPU worker environment.
.DESCRIPTION
Normal installation calls this script through setup.ps1. It installs pinned
Python packages and the bundled GPU worker in a separate venv. An existing
64-bit Python 3.14 interpreter and access to the package index are required.
The default location is SHINARI-2D\gpu under the user's local application data.
Existing environments without the SHINARI marker are left unchanged and rejected.

At the end, the script checks dependencies and runs a small CUDA calculation.
With -SkipCuda, the final check imports the worker instead of running CUDA.
These checks do not establish DIC accuracy; qualify_product.ps1 performs
product qualification.
Close SHINARI-2D before running this script directly.
.PARAMETER SkipCuda
Use the CPU dependency list and check the worker import instead of CUDA.
Existing CUDA packages are not removed; use -Recreate for a fresh environment.
.PARAMETER Recreate
Delete and recreate only RuntimeRoot\venv after checking its SHINARI management
marker and filesystem links. Other files under RuntimeRoot are retained.
An interrupted installation may leave a partial environment that needs a retry.
.PARAMETER RuntimeRoot
Dedicated parent folder for the GPU venv. For later use of a custom location,
set SHINARI_GPU_RUNTIME to RuntimeRoot\venv before qualification or app launch.
.EXAMPLE
.\scripts\gpu_qualification\setup_runtime.ps1 -SkipCuda
#>
param(
    [switch]$SkipCuda,
    [switch]$Recreate,
    [string]$RuntimeRoot
)

$ErrorActionPreference = 'Stop'
$ProductRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
$WorkerPackageRoot = Join-Path $ProductRoot 'src\gpu_worker'
$DefaultRuntimeRoot = Join-Path ([Environment]::GetFolderPath(
        [Environment+SpecialFolder]::LocalApplicationData)) 'SHINARI-2D\gpu'
if ([string]::IsNullOrWhiteSpace($RuntimeRoot)) {
    $RuntimeRoot = $DefaultRuntimeRoot
}
function Get-NormalizedRuntimePath([string]$Path) {
    $absolute = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path)
    $full = [System.IO.Path]::GetFullPath($absolute)
    $driveRoot = [System.IO.Path]::GetPathRoot($full)
    if ($full.Length -gt $driveRoot.Length) { return $full.TrimEnd('\', '/') }
    return $driveRoot
}
$RuntimeRoot = Get-NormalizedRuntimePath $RuntimeRoot
$Venv = [System.IO.Path]::GetFullPath((Join-Path $RuntimeRoot 'venv'))
$Python = Join-Path $Venv 'Scripts\python.exe'
$RuntimeMarker = Join-Path $RuntimeRoot '.shinari-gpu-runtime'
$RuntimeMarkerContent = 'SHINARI-2D GPU runtime root; managed by setup_runtime.ps1'

# Windows PowerShell 5.1 wraps native stderr lines in ErrorRecords; under
# $ErrorActionPreference = 'Stop' the first such line aborts this script even
# when the tool succeeds, and pip prints benign WARNINGs to stderr while
# installing the large CUDA wheels.  Run every native tool with the preference
# temporarily lowered and judge success by exit code alone.  Kept local so the
# script stays runnable on its own.
function Invoke-NativeShowOutput([string]$FilePath, [string[]]$ArgumentList = @()) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $global:LASTEXITCODE = 0
        & $FilePath @ArgumentList 2>&1 | ForEach-Object { Write-Host ([string]$_) }
        return $global:LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousPreference
    }
}

function Invoke-NativeCaptureStdout([string]$FilePath, [string[]]$ArgumentList = @()) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $global:LASTEXITCODE = 0
        $stdout = & $FilePath @ArgumentList 2>$null
        return @($stdout)
    } finally {
        $ErrorActionPreference = $previousPreference
    }
}

function Assert-NoPathComponentReparse {
    param([Parameter(Mandatory = $true)][string]$Path)

    # GetFullPath does not resolve links. Inspect every existing ancestor
    # before creating or deleting anything below it.
    $current = [System.IO.Path]::GetFullPath($Path).TrimEnd('\').TrimEnd('/')
    while ($current) {
        $item = Get-Item -LiteralPath $current -Force -ErrorAction SilentlyContinue
        if ($item) {
            if (-not ($item -is [System.IO.FileSystemInfo]) -or
                    -not $item.PSIsContainer) {
                throw "runtime path component is not a normal directory: $current"
            }
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "runtime path contains a symbolic link/reparse point: $current"
            }
        }
        $parent = Split-Path -Parent $current
        if (-not $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}

function Assert-NoRuntimeTreeReparse {
    param([Parameter(Mandatory = $true)][string]$VenvPath)

    $rootItem = Get-Item -LiteralPath $VenvPath -Force -ErrorAction Stop
    if (-not ($rootItem -is [System.IO.FileSystemInfo]) -or
            -not $rootItem.PSIsContainer) {
        throw "runtime is not a normal directory: $VenvPath"
    }
    if (($rootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "runtime is a symbolic link/reparse point: $($rootItem.FullName)"
    }
    $pending = New-Object 'System.Collections.Generic.Stack[string]'
    $pending.Push($rootItem.FullName)
    while ($pending.Count -gt 0) {
        $directory = $pending.Pop()
        foreach ($child in @(Get-ChildItem -LiteralPath $directory -Force -ErrorAction Stop)) {
            if (-not ($child -is [System.IO.FileSystemInfo])) {
                throw "runtime contains a non-filesystem item: $($child.FullName)"
            }
            if (($child.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "runtime contains a symbolic link/reparse point: $($child.FullName)"
            }
            if ($child.PSIsContainer) { $pending.Push($child.FullName) }
        }
    }
}

function Assert-ExistingRuntimeMarker {
    $markerItem = Get-Item -LiteralPath $RuntimeMarker -Force -ErrorAction SilentlyContinue
    if (-not $markerItem) {
        throw "SHINARI GPU runtime marker is missing: $RuntimeMarker"
    }
    if (-not ($markerItem -is [System.IO.FileInfo]) -or
            (($markerItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
        throw "SHINARI GPU runtime marker is not a normal file: $RuntimeMarker"
    }
    $actualContent = [System.IO.File]::ReadAllText(
        $RuntimeMarker, [System.Text.Encoding]::ASCII)
    if ($actualContent -ne $RuntimeMarkerContent) {
        throw "SHINARI GPU runtime marker content is invalid: $RuntimeMarker"
    }
}

function Ensure-RuntimeMarker {
    if (Get-Item -LiteralPath $RuntimeMarker -Force -ErrorAction SilentlyContinue) {
        Assert-ExistingRuntimeMarker
        return
    }
    $bytes = [System.Text.Encoding]::ASCII.GetBytes($RuntimeMarkerContent)
    $stream = [System.IO.File]::Open(
        $RuntimeMarker,
        [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::Write,
        [System.IO.FileShare]::None)
    try {
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Flush($true)
    } finally {
        $stream.Dispose()
    }
}

if ($RuntimeRoot -eq [System.IO.Path]::GetPathRoot($RuntimeRoot)) {
    throw "runtime root must not be a drive root: $RuntimeRoot"
}
$ForbiddenRoots = @(
    [Environment]::GetFolderPath([Environment+SpecialFolder]::UserProfile),
    [Environment]::GetFolderPath([Environment+SpecialFolder]::LocalApplicationData),
    $ProductRoot
) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
    ForEach-Object { Get-NormalizedRuntimePath $_ }
if ($RuntimeRoot -in $ForbiddenRoots) {
    throw "runtime root must be a dedicated subfolder: $RuntimeRoot"
}
Assert-NoPathComponentReparse -Path $RuntimeRoot
if (Test-Path -LiteralPath $RuntimeRoot) {
    $rootItem = Get-Item -LiteralPath $RuntimeRoot -Force
    if (($rootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "runtime root must not be a linked directory: $RuntimeRoot"
    }
}

function Test-Python314X64 {
    param([Parameter(Mandatory = $true)][string]$Candidate)

    if ([string]::IsNullOrWhiteSpace($Candidate)) { return $null }
    try {
        # Windows PowerShell 5.1 drops double quotes from native arguments, so
        # the Python code uses single quotes only.  @() keeps a one-line result
        # an array; otherwise [-1] would select its last character.
        $probeLines = @(Invoke-NativeCaptureStdout -FilePath $Candidate -ArgumentList @(
            '-c', "import json, struct, sys; print(json.dumps({'executable': sys.executable, 'major': sys.version_info.major, 'minor': sys.version_info.minor, 'bits': struct.calcsize('P') * 8}))"))
        $probeExitCode = $LASTEXITCODE
        if ($probeExitCode -ne 0 -or $probeLines.Count -lt 1) { return $null }
        $probe = $probeLines[-1] | ConvertFrom-Json
        if ([int]$probe.major -ne 3 -or [int]$probe.minor -ne 14 -or
                [int]$probe.bits -ne 64) {
            return $null
        }
        $resolved = [System.IO.Path]::GetFullPath([string]$probe.executable)
        if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) {
            return $null
        }
        return $resolved
    } catch {
        return $null
    }
}

function Find-CompatibleBasePython {
    # Keep this order stable: the Python launcher is the explicit 3.14 source,
    # then the existing SHINARI-2D runtime, then a PATH fallback.
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        try {
            $launcherLines = @(Invoke-NativeCaptureStdout -FilePath $launcher.Source `
                -ArgumentList @('-3.14', '-c', 'import sys; print(sys.executable)'))
            if ($LASTEXITCODE -eq 0 -and $launcherLines.Count -ge 1) {
                $launcherCandidate = ([string]$launcherLines[-1]).Trim()
                $validated = Test-Python314X64 $launcherCandidate
                if ($validated) { return $validated }
            }
        } catch {}
    }

    $localAppData = [Environment]::GetFolderPath(
        [Environment+SpecialFolder]::LocalApplicationData)
    if (-not [string]::IsNullOrWhiteSpace($localAppData)) {
        $productPython = Join-Path $localAppData 'SHINARI-2D\venv\Scripts\python.exe'
        if (Test-Path -LiteralPath $productPython -PathType Leaf) {
            $validated = Test-Python314X64 $productPython
            if ($validated) { return $validated }
        }
    }

    $pathPython = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pathPython) {
        $validated = Test-Python314X64 $pathPython.Source
        if ($validated) { return $validated }
    }
    return $null
}

# Never install into an existing environment before checking its ownership.
if (Get-Item -LiteralPath $Venv -Force -ErrorAction SilentlyContinue) {
    Assert-NoPathComponentReparse -Path $Venv
    Assert-ExistingRuntimeMarker
}

$BasePython = $null
# Resolve a usable creator before a requested replacement removes the old venv.
# Reusing an existing venv does not require a separate base interpreter.
if ($Recreate -and (Test-Path -LiteralPath $Venv)) {
    $BasePython = Find-CompatibleBasePython
    if (-not $BasePython) {
        throw '64-bit CPython 3.14 was not found; the existing GPU runtime was preserved.'
    }
}

if ($Recreate -and (Test-Path -LiteralPath $Venv)) {
    $resolved = [System.IO.Path]::GetFullPath($Venv)
    $expected = [System.IO.Path]::GetFullPath((Join-Path $RuntimeRoot 'venv'))
    $insideRuntime = $resolved.StartsWith(
        $RuntimeRoot + [System.IO.Path]::DirectorySeparatorChar,
        [System.StringComparison]::OrdinalIgnoreCase)
    if ($resolved -ne $expected -or -not $insideRuntime -or
            (Split-Path -Leaf $resolved) -ne 'venv') {
        throw "refusing to remove unexpected runtime: $resolved"
    }
    $runtimeItem = Get-Item -LiteralPath $resolved -Force
    if (($runtimeItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "refusing to remove a linked runtime: $resolved"
    }
    try {
        Assert-ExistingRuntimeMarker
    } catch {
        throw "refusing to recreate an unmarked SHINARI GPU runtime or one with an unsafe marker: $resolved ($($_.Exception.Message))"
    }
    Assert-NoPathComponentReparse -Path $resolved
    Assert-NoRuntimeTreeReparse -VenvPath $resolved
    Remove-Item -LiteralPath $resolved -Recurse -Force
}

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    New-Item -ItemType Directory -Force -Path $RuntimeRoot | Out-Null
    Ensure-RuntimeMarker
    if (-not $BasePython) { $BasePython = Find-CompatibleBasePython }
    if (-not $BasePython) {
        throw ('64-bit CPython 3.14 was not found. Checked py -3.14, ' +
            'the existing SHINARI-2D venv, and PATH python, in that order.')
    }
    $venvExit = Invoke-NativeShowOutput -FilePath $BasePython -ArgumentList @('-m', 'venv', $Venv)
    if ($venvExit -ne 0) { throw 'failed to create isolated runtime' }
}

$ValidatedRuntimePython = Test-Python314X64 $Python
if (-not $ValidatedRuntimePython) {
    throw "GPU runtime must use 64-bit CPython 3.14: $Python"
}
$Python = $ValidatedRuntimePython

$pipExit = Invoke-NativeShowOutput -FilePath $Python -ArgumentList @('-m', 'pip', 'install', 'pip==26.2.1')
if ($pipExit -ne 0) { throw 'failed to install pinned pip' }
$LockFile = if ($SkipCuda) {
    Join-Path $WorkerPackageRoot 'requirements-cpu.lock'
} else {
    Join-Path $WorkerPackageRoot 'requirements-gpu.lock'
}
$lockExit = Invoke-NativeShowOutput -FilePath $Python -ArgumentList @('-m', 'pip', 'install', '-r', $LockFile)
if ($lockExit -ne 0) { throw "failed to install pinned runtime: $LockFile" }
$workerExit = Invoke-NativeShowOutput -FilePath $Python -ArgumentList @(
    '-m', 'pip', 'install', '--no-deps', '--force-reinstall', $WorkerPackageRoot)
if ($workerExit -ne 0) { throw 'failed to install the SHINARI-2D GPU worker package' }
$checkExit = Invoke-NativeShowOutput -FilePath $Python -ArgumentList @('-m', 'pip', 'check')
if ($checkExit -ne 0) { throw 'dependency check failed' }
if (-not $SkipCuda) {
    $cudaExit = Invoke-NativeShowOutput -FilePath $Python -ArgumentList @(
        '-c', "import cupy as cp; from shinari_gpu_zncc.capability import probe_cuda; r=probe_cuda(); assert r.available, r.to_json(); assert int(cp.arange(10).sum().get()) == 45; print(r.to_json())")
    if ($cudaExit -ne 0) { throw 'real CUDA/CuPy verification failed' }
} else {
    $importExit = Invoke-NativeShowOutput -FilePath $Python -ArgumentList @(
        '-c', "import shinari_gpu_zncc; print(shinari_gpu_zncc.__version__)")
    if ($importExit -ne 0) { throw 'CPU-only package import failed' }
}

Ensure-RuntimeMarker

Write-Host "SHINARI-2D GPU runtime ready: $Python" -ForegroundColor Green
