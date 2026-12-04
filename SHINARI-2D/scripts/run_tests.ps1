<#
.SYNOPSIS
  SHINARI-2D の自動試験を、選択した範囲と制限時間で実行する。

.DESCRIPTION
  Windows の setup.ps1 で作成した Python 環境を使う。pytest を使うモードでは、
  同じ環境に requirements-test.txt の依存パッケージをインストールしておく。
  各テストファイルを別プロセスで実行し、GUI 状態がファイル間で混ざるのを防ぐ。

  既定では slow（長時間）と codec（動画圧縮・再読込）の試験を除く。
  -Full は slow を含むが、codec と前処理の起動確認は含まない。
  -Smoke は前処理の起動確認、-Codec は動画圧縮・再読込の試験を実行する。
  -Critical は解析・保存・表示など主要機能の回帰試験を実行し、slow と codec は除く。
  対象ファイルは本文の $CriticalFiles に列挙している。
  -Ci は公開リポジトリの自動試験（GitHub Actions）の範囲で、-Critical から
  本文の $CiExcludedFiles（1 ファイルで時間のかかる試験）を除いて同じ方法で実行する。
  各モードのスイッチは併用できない。

  SOURCE_COMMIT ファイルがある場合、各モードの開始前に固定した依存版と
  実際の変位計算を確認する。不一致または実行失敗時は他の試験を開始しない。
  終了コードは、実行した試験がすべて成功した場合に0、失敗時に1となる。

.PARAMETER Full
  slow を含む tests/**/test_*.py を実行する。codec と前処理の起動確認は除く。

.PARAMETER Smoke
  tests/smoke_preprocess_*.py による前処理の起動確認を実行する。

.PARAMETER Critical
  主要機能の回帰試験を、共通の制限時間内でファイルごとに実行する。
  制限時間を使い切った場合は失敗とし、後続ファイルは未実行として表示する。

.PARAMETER Ci
  公開リポジトリの自動試験の範囲を -Critical と同じ方法（共通の制限時間）で実行する。
  除いたファイルは -Critical と保守者用の全試験で実行する。
.PARAMETER Codec
  本文の $CodecTestFiles に列挙したファイルの codec 試験を実行する。
  利用できる動画圧縮器に依存する。

.PARAMETER TimeoutSec
  通常はファイルごと、-Critical は全対象ファイルで共通の制限時間（秒、既定1800）。
  実行環境の事前確認は別枠で同じ制限時間を使う。

.PARAMETER ShardCount
  標準または -Full の対象ファイルを、この数に分ける（既定1）。別々のプロセスで
  -ShardIndex を 0 から順に変えて同時に実行すると、全件を重複なく並列に流せる。

.PARAMETER ShardIndex
  分けたうちのどれを実行するか（0 から ShardCount-1）。

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -Full -ShardCount 6 -ShardIndex 0
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -Full
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -Smoke
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -Critical
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -Codec
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_tests.ps1 -Ci -TimeoutSec 360
#>
param(
    [switch]$Full,
    [switch]$Smoke,
    [switch]$Critical,
    [switch]$Ci,
    [switch]$Codec,
    [int]$TimeoutSec = 1800,
    [int]$ShardCount = 1,
    [int]$ShardIndex = 0
)

$ErrorActionPreference = 'Stop'

if ((@($Full, $Smoke, $Critical, $Ci, $Codec) | Where-Object { $_ }).Count -gt 1) {
    throw "-Full, -Smoke, -Critical, -Ci, -Codec は併用できません。"
}
if ($TimeoutSec -le 0 -or $TimeoutSec -gt [Math]::Floor([int]::MaxValue / 1000)) { throw '制限時間は1〜2147483秒で指定してください。' }
if ($ShardCount -lt 1 -or $ShardIndex -lt 0 -or $ShardIndex -ge $ShardCount) { throw '分割の指定は 0 <= ShardIndex < ShardCount にしてください。' }
if ($ShardCount -gt 1 -and ($Smoke -or $Critical -or $Ci -or $Codec)) { throw '分割できるのは標準と -Full だけです。' }

# repo root = この scripts/ フォルダの親
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = Join-Path $env:LOCALAPPDATA 'SHINARI-2D\venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    throw "venv python が見つかりません: $Python (先に setup.ps1 を実行してください)"
}

$env:PYTHONUTF8 = '1'
$env:QT_QPA_PLATFORM = 'offscreen'

$CodecTestFiles = @(
    'test_video_export_integration.py',
    'test_video_exporter.py',
    'test_preprocess_export.py'
)

# -Critical で実行する主要機能の回帰試験。
$CriticalFiles = @(
    'test_windows_launchers.py',
    'test_runtime_verifier.py',
    'test_startup_resilience.py',
    'test_startup_splash.py',
    'test_user_errors.py',
    'test_first_run_sample.py',
    'test_memory_boundaries.py',
    'test_project_streaming_save.py',
    'test_color_range.py',
    'test_deep_combo_regressions.py',
    'test_feature_combination_regressions.py',
    'test_heatmap_geometry_contract.py',
    'test_app_window_state_regressions.py',
    'test_result_session_guard.py',
    'test_result_export_provenance.py',
    'test_atomic_file_exports.py',
    'test_export_destination_safety.py',
    'test_project_io.py',
    'test_project_save_ui_lock.py',
    'test_temporal_filter.py',
    'test_batch_output_naming.py',
    'test_batch_frame_dimensions.py',
    'test_global_motion.py',
    'test_i18n.py',
    'test_incompressibility.py',
    'test_ghost_cell_repair.py',
    'test_gpu_execution.py',
    'test_strain_measure_at_analysis.py',
    'test_subset_csv_export.py',
    'test_video_export_contract.py',
    'test_video_export_integration.py',
    'test_image_loader_analysis_input.py',
    'test_analysis_thread_input_mode.py'
)

function Test-IsModuleSlow([System.IO.FileInfo]$File) {
    return [bool](Select-String -LiteralPath $File.FullName `
        -Pattern '^\s*pytestmark\s*=\s*pytest\.mark\.slow\s*$' -Quiet)
}


# -Ci（公開リポジトリの自動試験）で除くファイル。どれも 1 ファイルで 30 秒を超え
# （2026-11-14 の研究室の共有ワークステーションで 1 本ずつ流して 33〜233 秒）、
# 公開の自動試験は 10 分以内に終える（著者 2026-11-14）。-Critical と保守者用の
# 全試験では今までどおり実行する。
$CiExcludedFiles = @(
    'test_app_window_state_regressions.py',
    'test_result_session_guard.py',
    'test_analysis_thread_input_mode.py',
    'test_windows_launchers.py',
    'test_color_range.py'
)
if ($Ci) {
    $unknown = @($CiExcludedFiles | Where-Object { $CriticalFiles -notcontains $_ })
    if ($unknown) { throw "-Ci で除くファイルが Critical にありません: $($unknown -join ', ')" }
    $CriticalFiles = @($CriticalFiles | Where-Object { $CiExcludedFiles -notcontains $_ })
    # The rest runs exactly as -Critical: one process per file, one shared deadline.
    $Critical = $true
}

function Invoke-TestFile {
    param(
        [Parameter(Mandatory)] [string]$FilePath,
        [Parameter(Mandatory)] [string[]]$Arguments,
        [Parameter(Mandatory)] [int]$TimeoutSeconds,
        [Parameter(Mandatory)] [string]$Label,
        [switch]$Pytest
    )

    # Every file runs through the job-object runner below, with its own clock.
    # All descendant processes must end before the next file starts.
    Initialize-CriticalProcess
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    $result = Invoke-CriticalTestFile -Arguments $Arguments -Label $Label `
        -Clock $clock -BudgetMilliseconds ([long]$TimeoutSeconds * 1000)
    $result.Pytest = [bool]$Pytest
    if ($result.BlockSuccessor) {
        throw "試験を継続できません: $Label / $($result.Reason)"
    }
    return $result
}

function Initialize-CriticalProcess {
    if ('ShinariCriticalProcess' -as [type]) { return }
    # A suspended process enters its own non-breakaway job before
    # any Python code runs. The venv redirector and its descendants stay owned
    # even if their parent exits; no PID/name based discovery or termination.
    # Process IDs and names are read only to report leftovers before cleanup.
    # https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects
    # https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-createprocessw
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
public sealed class ShinariCriticalProcess : IDisposable {
    IntPtr job, process, thread;
    bool assigned;
    public bool Started { get { return process != IntPtr.Zero; } }
    public bool ForcedCleanup { get; private set; }
    public uint ProcessId { get; private set; }
    public long CreationTime { get; private set; }
    [StructLayout(LayoutKind.Sequential)] struct Limits {
        public long ProcessTime, JobTime;
        public uint Flags;
        public UIntPtr MinWorkingSet, MaxWorkingSet;
        public uint ProcessLimit;
        public UIntPtr Affinity;
        public uint Priority, Scheduling;
    }
    [StructLayout(LayoutKind.Sequential)] struct ExtendedLimits {
        public Limits Basic;
        public ulong ReadOps, WriteOps, OtherOps, ReadBytes, WriteBytes, OtherBytes;
        public UIntPtr ProcessMemory, JobMemory, PeakProcessMemory, PeakJobMemory;
    }
    [StructLayout(LayoutKind.Sequential)] struct Accounting {
        public long UserTime, KernelTime, PeriodUserTime, PeriodKernelTime;
        public uint PageFaults, TotalProcesses, ActiveProcesses, TerminatedProcesses;
    }
    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)] struct Startup {
        public int Size;
        public string Reserved, Desktop, Title;
        public uint X, Y, XSize, YSize, XChars, YChars, Fill, Flags;
        public ushort Show, ReservedSize;
        public IntPtr ReservedBytes, Input, Output, Error;
    }
    [StructLayout(LayoutKind.Sequential)] struct StartupEx { public Startup Info; public IntPtr Attributes; }
    [StructLayout(LayoutKind.Sequential)] struct ProcessInfo { public IntPtr Process, Thread; public uint Pid, Tid; }
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr security, string name);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetInformationJobObject(IntPtr job, int kind, ref ExtendedLimits info, int size);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool QueryInformationJobObject(IntPtr job, int kind, out Accounting info, int size, IntPtr returned);
    [DllImport("kernel32.dll", SetLastError=true, EntryPoint="QueryInformationJobObject")] static extern bool QueryJobProcessIds(IntPtr job, int kind, IntPtr info, int size, IntPtr returned);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool TerminateJobObject(IntPtr job, uint code);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)] static extern bool CreateProcessW(string exe, StringBuilder command, IntPtr ps, IntPtr ts, bool inherit, uint flags, IntPtr env, string cwd, ref StartupEx startup, out ProcessInfo info);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool InitializeProcThreadAttributeList(IntPtr list, int count, uint flags, ref IntPtr size);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool UpdateProcThreadAttribute(IntPtr list, uint flags, IntPtr kind, IntPtr value, IntPtr size, IntPtr old, IntPtr returned);
    [DllImport("kernel32.dll")] static extern void DeleteProcThreadAttributeList(IntPtr list);
    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr GetStdHandle(int kind);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool DuplicateHandle(IntPtr source, IntPtr handle, IntPtr target, out IntPtr copy, uint access, bool inherit, uint options);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint ResumeThread(IntPtr thread);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint WaitForSingleObject(IntPtr handle, uint milliseconds);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetExitCodeProcess(IntPtr process, out uint code);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetProcessTimes(IntPtr process, out long created, out long exited, out long kernel, out long user);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool TerminateProcess(IntPtr process, uint code);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool CloseHandle(IntPtr handle);
    static void Check(bool ok, string operation) {
        if (!ok) throw new Win32Exception(Marshal.GetLastWin32Error(), operation);
    }
    public ShinariCriticalProcess() {
        job = CreateJobObject(IntPtr.Zero, null); // Anonymous and not inheritable.
        Check(job != IntPtr.Zero, "CreateJobObject");
        try {
            var limits = new ExtendedLimits();
            limits.Basic.Flags = 0x2000; // KILL_ON_JOB_CLOSE; no BREAKAWAY flags.
            Check(SetInformationJobObject(job, 9, ref limits, Marshal.SizeOf(limits)), "SetInformationJobObject");
        } catch { Dispose(); throw; }
    }
    public void StartSuspended(string executable, string arguments, string cwd) {
        var startup = new StartupEx();
        var copies = new IntPtr[3];
        IntPtr handleList = IntPtr.Zero, size = IntPtr.Zero;
        bool initialized = false;
        try {
            // Inherit only duplicates of stdin/stdout/stderr, never the job,
            // process, thread, or unrelated inheritable handles in PowerShell.
            for (int i = 0; i < copies.Length; i++) {
                IntPtr standard = GetStdHandle(-10-i);
                if (standard == IntPtr.Zero || standard == new IntPtr(-1))
                    throw new InvalidOperationException("Standard handle is missing or invalid");
                Check(DuplicateHandle(GetCurrentProcess(), standard, GetCurrentProcess(), out copies[i], 0, true, 2), "Duplicate standard handle");
            }
            InitializeProcThreadAttributeList(IntPtr.Zero, 1, 0, ref size);
            Check(size != IntPtr.Zero, "Size attribute list");
            startup.Attributes = Marshal.AllocHGlobal(size);
            Check(InitializeProcThreadAttributeList(startup.Attributes, 1, 0, ref size), "Initialize attribute list");
            initialized = true;
            handleList = Marshal.AllocHGlobal(IntPtr.Size * copies.Length);
            for (int i = 0; i < copies.Length; i++) Marshal.WriteIntPtr(handleList, i * IntPtr.Size, copies[i]);
            Check(UpdateProcThreadAttribute(startup.Attributes, 0, new IntPtr(0x20002), handleList, new IntPtr(IntPtr.Size * copies.Length), IntPtr.Zero, IntPtr.Zero), "Restrict inherited handles");
            startup.Info.Size = Marshal.SizeOf(startup);
            startup.Info.Flags = 0x100; // STARTF_USESTDHANDLES
            startup.Info.Input = copies[0]; startup.Info.Output = copies[1]; startup.Info.Error = copies[2];
            ProcessInfo info;
            // EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_NO_WINDOW.
            Check(CreateProcessW(executable, new StringBuilder("\"" + executable + "\" " + arguments), IntPtr.Zero, IntPtr.Zero, true, 0x8080004, IntPtr.Zero, cwd, ref startup, out info), "CreateProcessW suspended");
            process = info.Process; thread = info.Thread; ProcessId = info.Pid;
            long created, exited, kernel, user;
            Check(GetProcessTimes(process, out created, out exited, out kernel, out user), "GetProcessTimes");
            CreationTime = created;
            Check(AssignProcessToJobObject(job, process), "AssignProcessToJobObject");
            assigned = true;
        } finally {
            if (initialized) DeleteProcThreadAttributeList(startup.Attributes);
            if (startup.Attributes != IntPtr.Zero) Marshal.FreeHGlobal(startup.Attributes);
            if (handleList != IntPtr.Zero) Marshal.FreeHGlobal(handleList);
            foreach (IntPtr copy in copies) if (copy != IntPtr.Zero) CloseHandle(copy);
        }
    }
    public void Resume() {
        if (!assigned) throw new InvalidOperationException("Process is not assigned to its owned job");
        Check(ResumeThread(thread) != UInt32.MaxValue, "ResumeThread");
    }
    public bool WaitForExit(int milliseconds) {
        if (milliseconds < 0 || !Started) throw new ArgumentOutOfRangeException("milliseconds");
        uint result = WaitForSingleObject(process, (uint)milliseconds);
        Check(result != UInt32.MaxValue, "WaitForSingleObject");
        return result == 0;
    }
    public int ExitCode {
        get {
            if (!WaitForExit(0)) throw new InvalidOperationException("Process has not exited");
            uint code;
            Check(GetExitCodeProcess(process, out code), "GetExitCodeProcess");
            return unchecked((int)code);
        }
    }
    public uint ActiveProcesses {
        get {
            Accounting info;
            Check(QueryInformationJobObject(job, 1, out info, Marshal.SizeOf(typeof(Accounting)), IntPtr.Zero), "Query owned processes");
            return info.ActiveProcesses;
        }
    }
    public long GraceElapsedMilliseconds { get; private set; }
    // Waits up to the grace period; processes that end within it are not forced.
    public bool WaitForOwnedExit(int graceMilliseconds) {
        var clock = Stopwatch.StartNew();
        while (Started && (!WaitForExit(0) || ActiveProcesses != 0) && clock.ElapsedMilliseconds < graceMilliseconds) Thread.Sleep(10);
        GraceElapsedMilliseconds = clock.ElapsedMilliseconds;
        return (!Started || WaitForExit(0)) && ActiveProcesses == 0;
    }
    // Count and names of the processes still in the job, for the report only.
    public string DescribeOwned() {
        const int capacity = 64;
        int size = 8 + capacity * IntPtr.Size;
        IntPtr buffer = Marshal.AllocHGlobal(size);
        try {
            for (int i = 0; i < size; i++) Marshal.WriteByte(buffer, i, 0);
            QueryJobProcessIds(job, 3, buffer, size, IntPtr.Zero); // May return a partial list.
            int active = Marshal.ReadInt32(buffer, 0);
            int listed = Math.Min(Marshal.ReadInt32(buffer, 4), capacity);
            var names = new StringBuilder();
            for (int i = 0; i < listed; i++) {
                long pid = Marshal.ReadIntPtr(buffer, 8 + i * IntPtr.Size).ToInt64();
                string name = "?";
                try { using (var item = Process.GetProcessById((int)pid)) name = item.ProcessName; } catch { }
                if (names.Length > 0) names.Append(',');
                names.Append(name).Append('(').Append(pid).Append(')');
            }
            return "count=" + active + " names=" + (names.Length > 0 ? names.ToString() : "-");
        } catch (Exception error) {
            return "count=unknown names=unknown (" + error.GetType().Name + ")";
        } finally { Marshal.FreeHGlobal(buffer); }
    }
    public bool Terminate(int cleanupMilliseconds) {
        var clock = Stopwatch.StartNew();
        ForcedCleanup = true;
        // Assignment failure leaves only a suspended process, unable to spawn.
        if (Started && !assigned) {
            if (!WaitForExit(0)) Check(TerminateProcess(process, 125), "Terminate suspended process");
        } else { Check(TerminateJobObject(job, 124), "Terminate owned job"); }
        long deadline = clock.ElapsedMilliseconds + cleanupMilliseconds;
        while (clock.ElapsedMilliseconds < deadline) {
            if ((!Started || WaitForExit(0)) && ActiveProcesses == 0) return true;
            Thread.Sleep(10);
        }
        return false;
    }
    public void Dispose() {
        // Closing the sole non-inheritable job handle also bounds abort paths.
        // A not-yet-assigned child is still suspended, so cannot have descendants.
        if (process != IntPtr.Zero && !assigned) TerminateProcess(process, 125);
        if (thread != IntPtr.Zero) { CloseHandle(thread); thread = IntPtr.Zero; }
        if (job != IntPtr.Zero) { CloseHandle(job); job = IntPtr.Zero; }
        if (process != IntPtr.Zero) { CloseHandle(process); process = IntPtr.Zero; }
    }
}
'@ -ErrorAction Stop
}

function New-CriticalResult([string]$Label) {
    return [pscustomobject]@{
        Name = $Label; ExitCode = 125; Seconds = 0; TimedOut = $false; Pytest = $true
        Started = $false; NotRun = $true; BlockSuccessor = $false; Reason = ''
    }
}

function Invoke-CriticalTestFile {
    param([string[]]$Arguments, [string]$Label,
          [System.Diagnostics.Stopwatch]$Clock, [long]$BudgetMilliseconds)
    $result = New-CriticalResult $Label
    $begin = $Clock.ElapsedMilliseconds
    $owned = $null
    try {
        $quoted = foreach ($a in $Arguments) {
            '"' + [regex]::Replace([regex]::Replace($a, '(\\*)"', '$1$1\"'), '(\\+)$', '$1$1') + '"'
        }
        $owned = New-Object ShinariCriticalProcess
        if ($Clock.ElapsedMilliseconds -ge $BudgetMilliseconds) {
            $result.TimedOut = $true
        } else {
            $owned.StartSuspended($Python, ($quoted -join ' '), $RepoRoot)
            $result.Started = $owned.Started
            $result.NotRun = -not $result.Started
            if ($Clock.ElapsedMilliseconds -ge $BudgetMilliseconds) {
                $result.TimedOut = $true
            } else {
                $owned.Resume()
                $remaining = $BudgetMilliseconds - $Clock.ElapsedMilliseconds
                if ($remaining -le 0) { $result.TimedOut = $true }
                else {
                    # Use the remaining milliseconds from the shared monotonic clock.
                    $finished = $owned.WaitForExit([int][Math]::Min($remaining, [int]::MaxValue))
                    $result.TimedOut = -not $finished -or $Clock.ElapsedMilliseconds -ge $BudgetMilliseconds
                    if ($finished) { $result.ExitCode = $owned.ExitCode }
                }
            }
        }
    } catch {
        if ($owned) { $result.Started = $owned.Started; $result.NotRun = -not $owned.Started }
        $result.Reason = "START/PROCESS ERROR: $($_.Exception.Message)"
        $result.BlockSuccessor = $true
    } finally {
        if ($owned) {
            if ($owned.Started) { Write-Host "  owned_process_id=$($owned.ProcessId) creation_ticks=$($owned.CreationTime)" }
            try {
                # Give descendants a few seconds to exit on their own, within the
                # remaining budget. Those that exit in time do not fail the file.
                $grace = [int][Math]::Max(0, [Math]::Min(5000, $BudgetMilliseconds - $Clock.ElapsedMilliseconds))
                $clean = $owned.WaitForOwnedExit($grace)
                if (-not $clean) {
                    Write-Host "  owned_processes_lingering $($owned.DescribeOwned()) grace_elapsed_ms=$($owned.GraceElapsedMilliseconds) action=terminate"
                    $clean = $owned.Terminate(5000)
                }
                if (-not $clean) {
                    $result.Reason += ' CLEANUP ERROR: 試験プロセスとその子プロセスの終了を確認できません。'
                    $result.ExitCode = 125; $result.BlockSuccessor = $true
                } elseif ($owned.ForcedCleanup -and -not $result.TimedOut) {
                    $result.Reason += ' CHILD RESIDUE: 試験の終了後、猶予を過ぎても残った子プロセスを強制終了しました。'
                    if ($result.ExitCode -eq 0) { $result.ExitCode = 125 }
                }
                if ($clean) { Write-Host '  owned_processes_remaining=0 confirmed=true' }
                else { Write-Host '  owned_processes_remaining=unknown confirmed=false' }
            } catch {
                $result.Reason += " CLEANUP ERROR: $($_.Exception.Message)"
                $result.ExitCode = 125; $result.BlockSuccessor = $true
            } finally { $owned.Dispose() }
        }
        if ($Clock.ElapsedMilliseconds -ge $BudgetMilliseconds) { $result.TimedOut = $true }
        if ($result.TimedOut) {
            $result.ExitCode = 124; $result.BlockSuccessor = $true
            $result.Reason += ' TIMEOUT: 指定された制限時間を使い切りました。'
        }
        $result.Seconds = [int](($Clock.ElapsedMilliseconds - $begin) / 1000)
    }
    if ($result.ExitCode -eq 5) { Write-Host '  NO TESTS: pytest がテストを1件も収集・選択できませんでした。' -ForegroundColor Red }
    if ($result.Reason) { Write-Host "  $($result.Reason)" -ForegroundColor Red }
    return $result
}

$results = @()
$HasSourceCommit = Test-Path -LiteralPath (Join-Path $RepoRoot 'SOURCE_COMMIT')

# In a copy with SOURCE_COMMIT, every mode first runs the supported
# Python 3.14 and exact direct-dependency check and stops if it fails,
# although setup.ps1 has already run the same check.
if ($HasSourceCommit) {
    $runtimeVerifier = Join-Path $RepoRoot 'scripts\verify_runtime.py'
    if (-not (Test-Path -LiteralPath $runtimeVerifier -PathType Leaf)) {
        throw "実行環境の検査ファイルがありません: $runtimeVerifier"
    }
    Write-Host "==> 固定依存版と実際の変位計算を事前確認" -ForegroundColor Cyan
    $runtimeResult = Invoke-TestFile -FilePath $Python `
        -Arguments @('-B', $runtimeVerifier) `
        -TimeoutSeconds $TimeoutSec -Label '[runtime] Python 3.14 + pinned dependencies'
    $results += $runtimeResult
    if ($runtimeResult.ExitCode -ne 0) {
        Write-Host "Python 3.14または固定依存版の検査に失敗したため、試験を開始しません。" `
            -ForegroundColor Red
        exit 1
    }
}

if ($Smoke) {
    $smokeFiles = Get-ChildItem (Join-Path $RepoRoot 'tests\smoke_preprocess_*.py') | Sort-Object Name
    if (-not $smokeFiles) {
        throw "tests\smoke_preprocess_*.py が見つかりません。"
    }
    foreach ($f in $smokeFiles) {
        Write-Host "==> $($f.Name)" -ForegroundColor Cyan
        $args = @('-B', $f.FullName)
        $results += Invoke-TestFile -FilePath $Python -Arguments $args -TimeoutSeconds $TimeoutSec -Label $f.Name
    }
}
elseif ($Codec) {
    foreach ($name in $CodecTestFiles) {
        $path = Join-Path $RepoRoot "tests\$name"
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "codec テストがありません: $path"
        }
        $args = @('-B', '-m', 'pytest', '-p', 'no:cacheprovider', $path, '-q',
                  '-rs', '-m', 'codec')
        $results += Invoke-TestFile -FilePath $Python -Arguments $args `
            -TimeoutSeconds $TimeoutSec -Label "[codec] $name" -Pytest
    }
}
elseif ($Critical) {
    # The runtime check above has its own time limit. Everything in this
    # branch, including compiling the C# helper, counts against this clock.
    $criticalClock = [System.Diagnostics.Stopwatch]::StartNew()
    $criticalBudgetMilliseconds = [long]$TimeoutSec * 1000
    # Match PYTHONUTF8 for redirected native output and Japanese diagnostics.
    [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
    $missing = $CriticalFiles | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $RepoRoot "tests\$_"))
    }
    if ($missing) {
        throw "Critical test file がありません: $($missing -join ', ')"
    }
    $criticalPaths = @($CriticalFiles | Where-Object {
        Test-Path -LiteralPath (Join-Path $RepoRoot "tests\$_")
    } | ForEach-Object { Join-Path $RepoRoot "tests\$_" })
    if ($criticalPaths.Count -eq 0) {
        throw "実行可能なCritical test fileがありません。"
    }
    Write-Host ("==> 主要機能の回帰試験: {0} ファイルを別プロセスで実行 / 全体上限 {1} 秒" -f `
        $criticalPaths.Count, $TimeoutSec) -ForegroundColor Cyan
    Write-Host "    スキップがある場合は、実行後に理由を表示します。" -ForegroundColor Yellow
    $criticalStopReason = ''
    try { Initialize-CriticalProcess }
    catch { $criticalStopReason = "Critical 起動管理を準備できません: $($_.Exception.Message)" }
    foreach ($criticalPath in $criticalPaths) {
        $label = '[critical] ' + (Split-Path -Leaf $criticalPath)
        if ($criticalStopReason -or $criticalClock.ElapsedMilliseconds -ge $criticalBudgetMilliseconds) {
            $result = New-CriticalResult $label
            $result.Reason = if ($criticalStopReason) { $criticalStopReason } else { 'Critical 全体の制限時間終了' }
            Write-Host "  NOT RUN: $label / $($result.Reason)" -ForegroundColor Red
        } else {
            Write-Host "==> $label" -ForegroundColor Cyan
            $args = @('-B', '-m', 'pytest', '-p', 'no:cacheprovider', $criticalPath,
                      '-q', '-rs', '-m', 'not slow and not codec')
            $result = Invoke-CriticalTestFile -Arguments $args -Label $label `
                -Clock $criticalClock -BudgetMilliseconds $criticalBudgetMilliseconds
            if ($result.BlockSuccessor) { $criticalStopReason = $result.Reason }
        }
        $results += $result
    }
    # Even a final exit 0 is not success if the shared deadline has passed.
    if ($criticalClock.ElapsedMilliseconds -ge $criticalBudgetMilliseconds -and $results[-1].ExitCode -eq 0) {
        $results[-1].ExitCode = 124; $results[-1].TimedOut = $true
    }
    $criticalClock.Stop()
}
else {
    $allFiles = Get-ChildItem (Join-Path $RepoRoot 'tests') -Recurse -File -Filter 'test_*.py' |
        Sort-Object Name

    if (-not $Full) {
        $moduleSlow = @($allFiles | Where-Object { Test-IsModuleSlow $_ })
        $allFiles = $allFiles | Where-Object { -not (Test-IsModuleSlow $_) }
        Write-Host ("標準スイート: {0} ファイル (全体が slow のファイル {1} 本を除外)" -f $allFiles.Count, $moduleSlow.Count) -ForegroundColor Green
    }
    else {
        Write-Host ("フルスイート: {0} ファイル (slowを含む、codecのみ除外)" -f $allFiles.Count) -ForegroundColor Green
    }

    if (@($allFiles).Count -eq 0) {
        throw '選択したモードで実行するテストファイルがありません。'
    }
    if ($ShardCount -gt 1) {
        $ordered = @($allFiles)
        $allFiles = @(0..($ordered.Count - 1) | Where-Object { $_ % $ShardCount -eq $ShardIndex } |
            ForEach-Object { $ordered[$_] })
        Write-Host ("分割 {0}/{1}: {2} ファイル" -f ($ShardIndex + 1), $ShardCount, $allFiles.Count) -ForegroundColor Green
    }
    $selection = if ($Full) { 'not codec' } else { 'not slow and not codec' }

    foreach ($f in $allFiles) {
        Write-Host "==> $($f.Name)" -ForegroundColor Cyan
        $args = @('-B', '-m', 'pytest', '-p', 'no:cacheprovider', $f.FullName, '-q',
                  '-rs', '-m', $selection)
        $results += Invoke-TestFile -FilePath $Python -Arguments $args `
            -TimeoutSeconds $TimeoutSec -Label $f.Name -Pytest
    }
}

Write-Host ""
Write-Host "===== summary =====" -ForegroundColor Green
$results | ForEach-Object {
    $status = if ($_.NotRun) {
        'NOT RUN'
    }
    elseif ($_.TimedOut) {
        'TIMEOUT'
    }
    elseif ($_.ExitCode -eq 0) {
        'ok'
    }
    elseif ($_.Pytest -and $_.ExitCode -eq 5) {
        'NO TESTS'
    }
    else {
        "FAIL($($_.ExitCode))"
    }
    "{0,-60} {1,-8} {2,5}s" -f $_.Name, $status, $_.Seconds
} | Write-Host

$failed = @($results | Where-Object { $_.ExitCode -ne 0 })
$totalSec = ($results | Measure-Object -Property Seconds -Sum).Sum
if ($Critical) {
    $criticalResults = @($results | Where-Object { $_.Name.StartsWith('[critical] ') })
    $startedCount = @($criticalResults | Where-Object Started).Count
    $notRunCount = @($criticalResults | Where-Object NotRun).Count
    $plannedLabels = @($criticalPaths | ForEach-Object { '[critical] ' + (Split-Path -Leaf $_) })
    if ($criticalResults.Count -eq 0 -or $criticalResults.Count -ne $criticalPaths.Count -or
        $startedCount + $notRunCount -ne $criticalPaths.Count -or
        ($criticalResults.Name -join "`n") -cne ($plannedLabels -join "`n")) {
        Write-Host 'CRITICAL INVENTORY ERROR: 予定した全ファイルの実行・未実行記録が揃っていません。' -ForegroundColor Red
        exit 1
    }
    Write-Host ("Critical 合計: 予定 {0} ファイル / {1} 実行プロセス / 未実行 {2} / 未合格 {3} / {4} ms (上限 {5} ms)" -f `
        $criticalPaths.Count, $startedCount, $notRunCount, $failed.Count,
        $criticalClock.ElapsedMilliseconds, $criticalBudgetMilliseconds)
} else {
    Write-Host ("合計: {0} 実行プロセス / 失敗 {1} 件 / {2} 秒" -f `
        $results.Count, $failed.Count, $totalSec)
}

if ($failed.Count -gt 0) {
    exit 1
}
exit 0
