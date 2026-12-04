<#
.SYNOPSIS
  Run the fixed GPU qualification cases for this SHINARI-2D installation.

.DESCRIPTION
  Setup uses -InstallationCheck to measure known fractional displacements in a
  reference and two shifted images with the product's default GPU route (fixed
  reference with the incremental initial guess, IC-GN bspline5). With no switch, this script runs the full validation.
  Requires the product Python under LOCALAPPDATA and the GPU Python under
  SHINARI_GPU_RUNTIME (default: LOCALAPPDATA\SHINARI-2D\gpu\venv).
  This script installs no packages. Full validation creates a guarded candidate, runs one
  integer-peak audit, nineteen product-path comparisons against known truth,
  ten progressive comparisons (four of them with IC-GN at several intermediate
  sizes of one analysis), forty-four reference-mode comparisons (sixteen
  of them with the quadratic IC-GN shape function on a curved displacement
  field), five input/geometry/rejection groups (two for the quadratic shape
  function), state-transition/protocol checks, a 1000-frame stateful
  comparison, three 100-frame CUDA repeatability checks (parabola,
  IC-GN, quadratic IC-GN), and six comparisons of progressive analysis
  combined with the incremental initial guess.
  Failed checks do not prevent remaining checks from running. The final record
  holds ninety reports and exposes fifty-six mode capabilities separately;
  speed is reported but is never a pass/fail condition.

  record_product_qualification.py validates fresh reports, source/environment
  identity and the one-time session before publishing qualification.json.
  Passing covers these synthetic cases on this computer and installed sources.

  Full validation removes the older record after acquiring the exclusive lock.
  A failure in full validation removes its candidate/final record; reports remain for
  diagnosis. A run that cannot acquire the lock leaves the other run's record
  alone. Failure of preliminary file/path or parameter checks also leaves any
  existing record alone. The product independently checks record validity.
  Child errors propagate to setup.ps1, which can continue with CPU analysis.
  The short installation check preserves the previous record until successful
  replacement and never overwrites a matching full record.

.PARAMETER IntegrationSize
  Legacy compatibility parameter (at least 96); the fixed matrix ignores it.

.PARAMETER IntegrationFrames
  Legacy compatibility parameter (at least 1); the fixed matrix ignores it.

.PARAMETER InstallationCheck
  Measure the known displacements of a reference and two shifted images on this
  PC and publish the local installation record if successful. An existing valid record, including method-specific
  failures found by full validation, is preserved.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gpu_qualification\qualify_product.ps1
#>
param(
    [ValidateRange(96, [int]::MaxValue)]
    [int]$IntegrationSize = 384,
    [ValidateRange(1, [int]::MaxValue)]
    [int]$IntegrationFrames = 3,
    [switch]$InstallationCheck
)

$ErrorActionPreference = 'Stop'
$ProductRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
$ProductPython = Join-Path $env:LOCALAPPDATA 'SHINARI-2D\venv\Scripts\python.exe'
$RuntimeRoot = if (-not [string]::IsNullOrWhiteSpace($env:SHINARI_GPU_RUNTIME)) {
    [System.IO.Path]::GetFullPath($env:SHINARI_GPU_RUNTIME)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA 'SHINARI-2D\gpu\venv'))
}
$RuntimePython = Join-Path $RuntimeRoot 'Scripts\python.exe'
$QualificationDirectory = Join-Path $env:LOCALAPPDATA 'SHINARI-2D\gpu'
$QualificationRecord = Join-Path $QualificationDirectory 'qualification.json'
$QualificationLockPath = Join-Path $QualificationDirectory 'qualification.lock'
$InstallationCandidate = Join-Path $QualificationDirectory 'installation-candidate.json'
$InstallationScript = Join-Path $PSScriptRoot 'check_installation.py'
$Results = Join-Path $QualificationDirectory 'qualification-reports'
$Recorder = Join-Path $PSScriptRoot 'record_product_qualification.py'
$RequiredReports = @(
    foreach ($number in 1..19) { Join-Path $Results ('case_C{0:D2}.json' -f $number) }
    Join-Path $Results 'case_K.json'
    Join-Path $Results 'case_L-parabola.json'
    Join-Path $Results 'case_L-icgn.json'
    Join-Path $Results 'case_L-icgn-quadratic.json'
    foreach ($number in 1..10) { Join-Path $Results ('case_P{0:D2}.json' -f $number) }
    foreach ($number in 1..44) { Join-Path $Results ('case_X{0:D2}.json' -f $number) }
    foreach ($name in @('dtype', 'capacity', 'fallback', 'capacity-quadratic', 'fallback-quadratic')) { Join-Path $Results ('case_E-{0}.json' -f $name) }
    Join-Path $Results 'case_stateful_transitions.json'
    Join-Path $Results 'case_stateful_long.json'
    foreach ($number in 1..6) { Join-Path $Results ('case_Q{0:D2}.json' -f $number) }
)

# Windows PowerShell 5.1 wraps native stderr lines in ErrorRecords; under
# $ErrorActionPreference = 'Stop' the first such line aborts the whole
# qualification even when the child tool succeeds (progress meters and benign
# warnings commonly go to stderr).  Run every native tool with the preference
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
    $previousEncoding = [Console]::OutputEncoding
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $global:LASTEXITCODE = 0
        $stdout = & $FilePath @ArgumentList 2>$null
        return @($stdout)
    } finally {
        [Console]::OutputEncoding = $previousEncoding
        $ErrorActionPreference = $previousPreference
    }
}

# Announce each fixed stage before its child runs.
$StageCount = 13
$script:StageNumber = 0
function Write-Stage([string]$Name) {
    $script:StageNumber += 1
    Write-Host ''
    Write-Host ('[GPU {0}/{1}] {2}' -f $script:StageNumber, $StageCount, $Name) `
        -ForegroundColor Cyan
}

function Assert-NormalFileSystemItem {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][bool]$Directory
    )
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if (-not ($item -is [System.IO.FileSystemInfo])) {
        throw "path is not a filesystem item: $Path"
    }
    if ([bool]$item.PSIsContainer -ne $Directory) {
        throw "path has an unexpected item type: $Path"
    }
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "path is a symbolic link/reparse point: $Path"
    }
}

function Assert-NoDirectoryComponentReparse {
    param([Parameter(Mandatory = $true)][string]$Path)
    $current = [System.IO.Path]::GetFullPath($Path).TrimEnd('\').TrimEnd('/')
    while ($current) {
        $item = Get-Item -LiteralPath $current -Force -ErrorAction SilentlyContinue
        if ($item) {
            if (-not ($item -is [System.IO.FileSystemInfo]) -or
                    -not $item.PSIsContainer) {
                throw "path component is not a normal directory: $current"
            }
            if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "path contains a symbolic link/reparse point: $current"
            }
        }
        $parent = Split-Path -Parent $current
        if (-not $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}

function Remove-SafeGeneratedFile {
    param([Parameter(Mandatory = $true)][string]$Path)
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
    if (-not $item) { return }
    Assert-NormalFileSystemItem -Path $Path -Directory $false
    Remove-Item -LiteralPath $Path -Force
}

foreach ($required in @($ProductPython, $RuntimePython, $Recorder)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "required file is missing: $required"
    }
}
if ($InstallationCheck -and -not (Test-Path -LiteralPath $InstallationScript -PathType Leaf)) {
    throw "required file is missing: $InstallationScript"
}
Assert-NoDirectoryComponentReparse -Path $QualificationDirectory
if (-not (Test-Path -LiteralPath $QualificationDirectory -PathType Container)) {
    New-Item -ItemType Directory -Path $QualificationDirectory | Out-Null
}
Assert-NormalFileSystemItem -Path $QualificationDirectory -Directory $true
if (-not $InstallationCheck) {
    if (-not (Test-Path -LiteralPath $Results -PathType Container)) {
        New-Item -ItemType Directory -Path $Results | Out-Null
    }
    Assert-NormalFileSystemItem -Path $Results -Directory $true
}

$PreviousQualificationPath = $env:SHINARI_GPU_QUALIFICATION
$PreviousSelftestMode = $env:SHINARI_GPU_QUALIFICATION_SELFTEST
$PreviousQualificationReports = $env:SHINARI_GPU_QUALIFICATION_REPORTS
$PreviousPythonEnvironment = @{}
Get-ChildItem Env: | Where-Object { $_.Name -match '^PYTHON' } | ForEach-Object {
    $PreviousPythonEnvironment[$_.Name] = $_.Value
}
$QualificationLock = $null
$Completed = $false
try {
    # Qualification must not inherit caller-controlled import or interpreter
    # settings. Each child is also launched in Python isolated mode below.
    foreach ($name in @($PreviousPythonEnvironment.Keys)) {
        [System.Environment]::SetEnvironmentVariable(
            [string]$name,
            $null,
            [System.EnvironmentVariableTarget]::Process
        )
    }

    $existingLock = Get-Item -LiteralPath $QualificationLockPath -Force `
        -ErrorAction SilentlyContinue
    if ($existingLock) {
        Assert-NormalFileSystemItem -Path $QualificationLockPath -Directory $false
    }
    try {
        $QualificationLock = [System.IO.File]::Open(
            $QualificationLockPath,
            [System.IO.FileMode]::OpenOrCreate,
            [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None
        )
    } catch {
        throw 'could not acquire the SHINARI GPU qualification lock; another run may be active or the lock file may be inaccessible'
    }

    # The recorder and product must use the dedicated local record. A caller-
    # controlled path must not redirect cleanup or final publication.
    $env:SHINARI_GPU_QUALIFICATION = $QualificationRecord
    $env:SHINARI_GPU_QUALIFICATION_REPORTS = $Results
    Remove-Item Env:\SHINARI_GPU_QUALIFICATION_SELFTEST `
        -ErrorAction SilentlyContinue
    if ($InstallationCheck) {
        if (Test-Path -LiteralPath $QualificationRecord) {
            Assert-NormalFileSystemItem -Path $QualificationRecord -Directory $false
        }
        Remove-SafeGeneratedFile -Path $InstallationCandidate
        $checkExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList @(
            '-I', '-X', 'utf8', '-B', $InstallationScript, '--staged-record', $InstallationCandidate)
        if ($checkExit -eq 3) {
            # A compatible record was already present when the lock became available.
            $global:LASTEXITCODE = 0
            return
        }
        if ($checkExit -ne 0) {
            throw 'GPUの動作確認を完了できませんでした。上の理由を確認して setup.bat を再実行してください。 / The GPU check did not complete. Check the message above and rerun setup.bat.'
        }
        Assert-NormalFileSystemItem -Path $InstallationCandidate -Directory $false
        if ([IO.File]::Exists($QualificationRecord)) {
            [IO.File]::Replace($InstallationCandidate, $QualificationRecord,
                [System.Management.Automation.Language.NullString]::Value)
        } else {
            [IO.File]::Move($InstallationCandidate, $QualificationRecord)
        }
        return
    }
    Remove-SafeGeneratedFile -Path $QualificationRecord

    $SessionToken = [Guid]::NewGuid().ToString('N')
    foreach ($report in $RequiredReports) {
        Remove-SafeGeneratedFile -Path $report
    }

    Write-Stage '実装の照合値 / Source fingerprints'
    # Keep a one-line response as an array; indexing a scalar string with [-1]
    # would select only its final character instead of the final output line.
    $FingerprintLines = @(Invoke-NativeCaptureStdout -FilePath $ProductPython `
        -ArgumentList @('-I', '-X', 'utf8', '-B', $Recorder, '--print-source-fingerprint'))
    if ($LASTEXITCODE -ne 0 -or $FingerprintLines.Count -lt 1) {
        throw '実装の確認情報を取得できません。setup.bat を再実行してください。 / Could not read the source fingerprint; rerun setup.bat'
    }
    $Fingerprint = $FingerprintLines[-1] | ConvertFrom-Json
    $StartedLines = @(Invoke-NativeCaptureStdout -FilePath $ProductPython `
        -ArgumentList @('-I', '-X', 'utf8', '-B', '-c', 'import time; print(time.time_ns())'))
    if ($LASTEXITCODE -ne 0 -or $StartedLines.Count -lt 1) {
        throw 'GPU確認の開始時刻を取得できません。setup.bat を再実行してください。 / Could not record the check start time; rerun setup.bat'
    }
    [Int64]$StartedAtNs = [Int64]$StartedLines[-1]

    Write-Stage '仮の確認記録 / Candidate qualification record'
    $candidateExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList @(
        '-I', '-X', 'utf8', '-B', $Recorder,
        '--candidate-token', $SessionToken,
        '--started-at-ns', $StartedAtNs,
        '--expected-product-hash', ([string]$Fingerprint.product_integration_hash),
        '--expected-worker-source-hash', ([string]$Fingerprint.worker_identity.source_hash))
    if ($candidateExit -ne 0) {
        throw 'GPU確認の記録を作成できません。setup.bat を再実行してください。 / Could not create the GPU check record; rerun setup.bat'
    }

    Write-Stage '整数位置の数値検査 / Integer-peak numerical audit'
    $auditExit = Invoke-NativeShowOutput -FilePath $RuntimePython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $PSScriptRoot 'audit_wide_fast_math.py'),
        '--output', (Join-Path $Results 'case_K.json'))
    if ($auditExit -ne 0) {
        Write-Warning '整数位置の検査は不合格です。残りの確認を続けます。 / The integer-peak audit failed; remaining checks will continue.'
    }

    # The product-path children below (truth-image, progressive, reference-mode, state-transition and long-sequence checks) receive the one-time candidate token in the environment; the GPU-runtime children (audit, soak) do not.
    $env:SHINARI_GPU_QUALIFICATION_SELFTEST = $SessionToken
    Write-Stage '正解画像19通りの比較 / Nineteen truth-image comparisons'
    $selfcheckExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $ProductRoot 'scripts\gpu_selfcheck.py'),
        '--matrix', '--output-dir', $Results,
        '--qualification-session', $SessionToken)
    Write-Stage '段階的解析10通りの比較 / Ten progressive comparisons'
    $progressiveExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $ProductRoot 'scripts\gpu_selfcheck.py'),
        '--progressive-matrix', '--output-dir', $Results,
        '--qualification-session', $SessionToken)
    if ($progressiveExit -ne 0) {
        Write-Warning '段階的解析の比較を完了できませんでした。 / Progressive comparisons were incomplete.'
    }
    Write-Stage '参照更新・動き補償と拡張条件の比較 / Reference updates, motion compensation and extended conditions'
    $extensionExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $PSScriptRoot 'qualify_reference_modes.py'),
        '--output-dir', $Results, '--qualification-session', $SessionToken)
    if ($extensionExit -ne 0) {
        Write-Warning '参照更新・拡張条件の比較を完了できませんでした。 / Reference-mode or extended-condition comparisons were incomplete.'
    }
    Write-Stage '参照更新と中断・再実行の検査 / State transitions, interruption and restart'
    $stateExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $PSScriptRoot 'qualify_stateful_transitions.py'),
        '--output-dir', $Results, '--qualification-session', $SessionToken)
    if ($stateExit -ne 0) {
        Write-Warning '参照状態の安全確認を完了できませんでした。 / State transition checks were incomplete.'
    }
    Write-Stage '長系列の参照更新検査 / Long reference-update sequence'
    $longStateExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $PSScriptRoot 'qualify_stateful_long.py'),
        '--output-dir', $Results, '--qualification-session', $SessionToken)
    if ($longStateExit -ne 0) {
        Write-Warning '長系列の参照状態確認を完了できませんでした。 / Long state checks were incomplete.'
    }
    Remove-Item Env:\SHINARI_GPU_QUALIFICATION_SELFTEST `
        -ErrorAction SilentlyContinue
    if ($selfcheckExit -ne 0) {
        Write-Warning '正解画像の比較を完了できませんでした。残りの確認を続けます。 / Truth-image comparisons were incomplete; remaining checks will continue.'
    }

    Write-Stage 'GPUの連続計算（放物線、100フレーム） / Repeated GPU calculations (parabola, 100 frames)'
    $soakExit = Invoke-NativeShowOutput -FilePath $RuntimePython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $PSScriptRoot 'soak_cuda.py'),
        '--frames', '100', '--warmup', '10', '--subset', '17', '--search', '50',
        '--numerical-mode', 'fast',
        '--output', (Join-Path $Results 'case_L-parabola.json'))
    if ($soakExit -ne 0) {
        Write-Warning '放物線の連続計算は不合格です。残りの確認を続けます。 / The parabola repeatability check failed; remaining checks will continue.'
    }

    Write-Stage 'GPUの連続計算（IC-GN、100フレーム） / Repeated GPU calculations (IC-GN, 100 frames)'
    $icgnSoakExit = Invoke-NativeShowOutput -FilePath $RuntimePython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $PSScriptRoot 'soak_cuda.py'),
        '--frames', '100', '--warmup', '10', '--subset', '9', '--search', '45',
        '--numerical-mode', 'fast', '--subpixel', 'icgn', '--icgn-interp', 'bspline5',
        '--output', (Join-Path $Results 'case_L-icgn.json'))
    if ($icgnSoakExit -ne 0) {
        Write-Warning 'IC-GNの連続計算は不合格です。残りの確認を続けます。 / The IC-GN repeatability check failed; remaining checks will continue.'
    }

    Write-Stage 'GPUの連続計算（IC-GN 二次形状関数、100フレーム） / Repeated GPU calculations (quadratic IC-GN, 100 frames)'
    $quadraticSoakExit = Invoke-NativeShowOutput -FilePath $RuntimePython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $PSScriptRoot 'soak_cuda.py'),
        '--frames', '100', '--warmup', '10', '--subset', '9', '--search', '45',
        '--numerical-mode', 'fast', '--subpixel', 'icgn', '--icgn-interp', 'bspline5',
        '--icgn-shape', 'quadratic',
        '--output', (Join-Path $Results 'case_L-icgn-quadratic.json'))
    if ($quadraticSoakExit -ne 0) {
        Write-Warning 'IC-GN（二次形状関数）の連続計算は不合格です。残りの確認を続けます。 / The quadratic IC-GN repeatability check failed; remaining checks will continue.'
    }

    # The product path again, so this child alone also knows the session token.
    $env:SHINARI_GPU_QUALIFICATION_SELFTEST = $SessionToken
    Write-Stage '段階的解析と逐次初期値更新の併用6通りの比較 / Six comparisons of progressive analysis with the incremental initial guess'
    $combinedExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList @(
        '-I', '-X', 'utf8', '-B',
        (Join-Path $PSScriptRoot 'qualify_progressive_carryover.py'),
        '--output-dir', $Results, '--qualification-session', $SessionToken)
    Remove-Item Env:\SHINARI_GPU_QUALIFICATION_SELFTEST `
        -ErrorAction SilentlyContinue
    if ($combinedExit -ne 0) {
        Write-Warning '段階的解析と逐次初期値更新の併用の比較を完了できませんでした。 / Comparisons of progressive analysis with the incremental initial guess were incomplete.'
    }

    $ReportArguments = @()
    foreach ($report in $RequiredReports) {
        $ReportArguments += @('--report', $report)
    }
    Write-Stage '確認記録の確定 / Finalize qualification record'
    $finalizeExit = Invoke-NativeShowOutput -FilePath $ProductPython -ArgumentList (@(
        '-I', '-X', 'utf8', '-B', $Recorder,
        '--finalize-token', $SessionToken) + $ReportArguments)
    if ($finalizeExit -ne 0) {
        throw 'GPU確認の最終記録を作成できません。setup.bat を再実行してください。 / Could not create the final GPU check record; rerun setup.bat'
    }
    Assert-NormalFileSystemItem -Path $QualificationRecord -Directory $false
    $finalRecord = Get-Content -LiteralPath $QualificationRecord -Raw -Encoding UTF8 | ConvertFrom-Json
    Write-Host '方法ごとのGPU確認結果 / GPU qualification by method'
    foreach ($property in $finalRecord.capabilities.PSObject.Properties) {
        Write-Host ('{0}: {1}' -f $property.Name, [bool]$property.Value)
    }
    Write-Host 'CPU秒・GPU秒・比（合否には使いません） / CPU seconds, GPU seconds, ratio (not used for pass/fail)'
    foreach ($number in 1..19) {
        $caseId = 'C{0:D2}' -f $number
        $speed = $finalRecord.speed.$caseId
        Write-Host ('{0}: CPU={1:F6} s, GPU={2:F6} s, ratio={3:F6}' -f `
            $caseId, [double]$speed.cpu_s, [double]$speed.gpu_s, [double]$speed.ratio)
    }
    Write-Host ('所要時間 / Duration: {0:F3} s' -f [double]$finalRecord.duration_s)
    $Completed = $true
} catch {
    # Only the lock owner may remove the shared record. A competing invocation
    # must not destroy the active run's candidate or completed qualification.
    if ($null -ne $QualificationLock -and -not $InstallationCheck) {
        Remove-SafeGeneratedFile -Path $QualificationRecord
    }
    throw
} finally {
    if ($null -ne $QualificationLock) {
        try {
            if ($InstallationCheck) {
                Remove-SafeGeneratedFile -Path $InstallationCandidate
            }
        } finally {
            $QualificationLock.Dispose()
        }
    }
    if ($null -eq $PreviousQualificationPath) {
        Remove-Item Env:\SHINARI_GPU_QUALIFICATION -ErrorAction SilentlyContinue
    } else {
        $env:SHINARI_GPU_QUALIFICATION = $PreviousQualificationPath
    }
    if ($null -eq $PreviousSelftestMode) {
        Remove-Item Env:\SHINARI_GPU_QUALIFICATION_SELFTEST `
            -ErrorAction SilentlyContinue
    } else {
        $env:SHINARI_GPU_QUALIFICATION_SELFTEST = $PreviousSelftestMode
    }
    if ($null -eq $PreviousQualificationReports) {
        Remove-Item Env:\SHINARI_GPU_QUALIFICATION_REPORTS `
            -ErrorAction SilentlyContinue
    } else {
        $env:SHINARI_GPU_QUALIFICATION_REPORTS = $PreviousQualificationReports
    }
    Get-ChildItem Env: | Where-Object { $_.Name -match '^PYTHON' } |
        ForEach-Object {
            [System.Environment]::SetEnvironmentVariable(
                $_.Name,
                $null,
                [System.EnvironmentVariableTarget]::Process
            )
        }
    foreach ($entry in $PreviousPythonEnvironment.GetEnumerator()) {
        [System.Environment]::SetEnvironmentVariable(
            [string]$entry.Key,
            [string]$entry.Value,
            [System.EnvironmentVariableTarget]::Process
        )
    }
}

if (-not $Completed) {
    throw 'GPUの確認が完了しませんでした。CPUを使用し、setup.bat を再実行してください。 / GPU checks did not complete; use CPU processing and rerun setup.bat'
}
Write-Host 'SHINARI-2D GPU qualification record was written for the passing methods on this computer.' -ForegroundColor Green
