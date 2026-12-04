# Windows launcher for SHINARI-2D and its image preprocessing application.
# Use Start_SHINARI-2D.bat or Start_Preprocess.bat for normal interactive startup.
# Error reporting uses Windows PowerShell and .NET before Python is available.
# Keep UTF-8 BOM for Windows PowerShell 5.1.
[CmdletBinding()]
param(
    [ValidateSet('main', 'preprocess')][string]$Application = 'main',
    [switch]$NoDialog,
    [switch]$NoRepair,
    [switch]$Monitor,
    [ValidateRange(1, 600)][int]$ProbeTimeoutSeconds = 120
)
$ErrorActionPreference = 'Stop'
try { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) } catch {}
$Root = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$language = [System.Globalization.CultureInfo]::CurrentUICulture.TwoLetterISOLanguageName
$script:cancelled = $false
$script:progressForm = $null
$script:logPath = ''
$script:notifiedPath = ''
try {
    $preferencePath = Join-Path $Root 'config\app_preferences.json'
    if (Test-Path -LiteralPath $preferencePath -PathType Leaf) {
        $preferences = Get-Content -LiteralPath $preferencePath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($preferences.language -in @('ja', 'en', 'fr')) { $language = $preferences.language }
    }
} catch {}

function Text([string]$Japanese, [string]$English, [string]$French) {
    if ($language -eq 'ja') { return $Japanese }
    if ($language -eq 'fr') { return $French }
    return $English
}
function Quote-Argument([string]$Value) {
    # Windows command-line quoting, including paths ending in a backslash.
    return '"' + [regex]::Replace([regex]::Replace($Value, '(\\*)"', '$1$1\"'), '(\\+)$', '$1$1') + '"'
}
function Show-Failure([string]$Message) {
    if ($script:logPath) {
        $Message += "`n`n" + (Text '詳しい記録:' 'Diagnostic log:' 'Journal de diagnostic :') + "`n$script:logPath"
    }
    $Message += "`n`n" + (Text '対処方法と報告先は GETTING_STARTED_JA.md を確認してください。記録を送る前に個人情報を確認してください。' 'See README.md for recovery steps and report contacts. Review logs for personal information before sharing.' 'Consultez README.md pour les étapes de dépannage et les coordonnées du projet. Vérifiez les informations personnelles dans le journal avant de le partager.')
    Write-Host $Message
    if (-not $NoDialog) {
        try {
            Add-Type -AssemblyName System.Windows.Forms
            [void][System.Windows.Forms.MessageBox]::Show($Message, 'SHINARI-2D', 'OK', 'Error')
        } catch {
            # The monitor has no visible console. Try the independent Windows
            # Script Host dialog if the .NET dialog cannot be created.
            try {
                $popup = New-Object -ComObject WScript.Shell
                [void]$popup.Popup($Message, 0, 'SHINARI-2D', 16)
            } catch {
                Write-Host (Text 'setup.bat を実行して表示内容を確認してください。' 'Run setup.bat and read the message shown there.' 'Exécutez setup.bat et lisez le message affiché.')
            }
        }
    }
}
function Get-FailureGuidance([int]$Code, [string]$Details = '', [switch]$Running) {
    # Exit codes: 20 missing package, 21 unsupported Python build, 22 unsupported CPU,
    # 23 native or GUI load failure. These four come from check_startup.py; keep the
    # two files in step. 124 (time limit) and 125 (cancelled) are set in this script.
    # -1073741795 is 0xC000001D, the Windows illegal-instruction crash.
    if ($Code -eq 124) {
        return Text '起動準備が制限時間内に終わりませんでした。PCを再起動してやり直してください。職場のPCでは、保護機能がアプリの実行を止めていないか管理担当者へ確認してください。保護機能を無効にする必要はありません。' 'Startup checks did not finish within the time limit. Restart the PC and try again. On a managed PC, ask your administrator whether application protection is blocking SHINARI-2D; do not disable protection.' 'La vérification du démarrage a dépassé le délai prévu. Redémarrez le PC et réessayez. Sur un poste géré, demandez à votre administrateur si une protection bloque SHINARI-2D. Laissez cette protection activée.'
    }
    if ($Code -eq 22 -or $Code -eq -1073741795 -or $Details -match '(?i)baseline optimizations|CPU.*not support|illegal instruction') {
        return Text 'このPCのプロセッサー（CPU）は、現在の配布版が必要とする命令に対応していません。設定変更や待ち時間では解決できません。対応するPCを使うか、古いPC向けの配布版について開発者へ相談してください。' 'This processor does not support instructions required by the current distribution. Waiting or changing analysis settings cannot fix this. Use a supported PC or ask the maintainer about an older-PC build.' 'Ce processeur ne prend pas en charge les instructions nécessaires à cette version. Utilisez un PC compatible ou contactez la personne responsable du projet pour une version compatible avec les anciens PC.'
    }
    if ($Code -eq 21) {
        return Text '実行環境のPythonの種類が、この配布版に対応していません。Python 3.14の通常版・64ビット（x64）を入れ、setup.bat を実行してください。ARM版とfree-threaded版は使用できません。' 'This Python build is not supported by this distribution. Install standard 64-bit (x64) Python 3.14, then run setup.bat. Native ARM and free-threaded Python builds are not supported.' 'Cette version de Python est incompatible. Installez Python 3.14 standard pour Windows 64 bits (x64), puis exécutez setup.bat. Les versions ARM et sans verrou global (« free-threaded ») sont incompatibles.'
    }
    # After startup (-Running), a word such as "permission" in the output does not
    # show that the extraction folder is the cause.
    if (-not $Running -and $Details -match '(?i)access.*denied|permission|WinError 5|アクセス.*拒否') {
        return Text '必要なファイルを開く権限がありません。アプリを「ドキュメント」など自分が編集できるフォルダへ展開し直してください。職場のPCでは管理担当者へこの表示内容を見せてください。' 'SHINARI-2D cannot access a required file. Extract the application into a folder you can edit, such as Documents. On a managed PC, show this message to your administrator.' 'SHINARI-2D ne peut pas accéder à un fichier nécessaire. Extrayez à nouveau l''application dans un dossier où vous pouvez écrire, par exemple Documents. Sur un poste géré, montrez ce message à votre administrateur.'
    }
    if ($Details -match 'LOCALAPPDATA is unavailable') {
        return Text 'Windowsのユーザー用保存先を取得できません。管理担当者にLOCALAPPDATAの設定を確認してもらってください。' 'The Windows user data location is unavailable. Ask your administrator to check LOCALAPPDATA.' 'Le dossier des données utilisateur de Windows est introuvable. Demandez à votre administrateur de vérifier LOCALAPPDATA.'
    }
    if ($Details -match 'startup check is missing') {
        return Text '起動の確認に必要なファイルが見つかりません。配布ファイル（ZIP）をすべて展開し直してから起動してください。' 'A file needed for the startup check is missing. Extract the complete application archive again, then start the application.' 'Un fichier nécessaire au démarrage est introuvable. Extrayez à nouveau toute l''archive de l''application avant de la lancer.'
    }
    if ($Code -eq 23 -or $Details -match '(?i)DLL load failed|platform plugin|qwindows|0xc0000135') {
        return Text '画面や計算に必要なWindows部品を読み込めませんでした。PCを再起動し、setup.bat を実行してください。直らない場合は管理担当者へ、Microsoft Visual C++ 2015–2022再頒布可能パッケージ（x64）とアプリの実行制限を確認してもらってください。' 'A Windows display or calculation component could not be loaded. Restart the PC and run setup.bat. If this persists, ask your administrator to check the Microsoft Visual C++ 2015–2022 Redistributable (x64) and application restrictions.' 'Un composant Windows nécessaire à l''affichage ou au calcul n''a pas pu être chargé. Redémarrez le PC et exécutez setup.bat. Si le problème persiste, demandez à votre administrateur de vérifier le redistribuable Microsoft Visual C++ 2015–2022 (x64) et les restrictions d''exécution.'
    }
    if ($Running) {
        return Text 'アプリが予期せず終了しました。もう一度起動し、直らない場合は setup.bat を実行してください。同じことが続く場合は、この表示内容を開発者へ知らせてください。' 'The application closed unexpectedly. Start it again; if that does not help, run setup.bat. If this continues, tell the maintainer what is shown here.' 'L''application s''est arrêtée de façon inattendue. Relancez-la et, si le problème persiste, exécutez setup.bat. Si elle s''arrête encore, transmettez ce message à la personne responsable du projet.'
    }
    return Text 'アプリを起動できませんでした。setup.bat を実行し、原因と対処の表示を確認してください。同じことが続く場合は、この表示内容を開発者へ知らせてください。' 'The application could not start. Run setup.bat and follow the cause and recovery instructions. If this continues, tell the maintainer what is shown here.' 'L''application n''a pas pu démarrer. Exécutez setup.bat et suivez les instructions affichées. Si le problème persiste, transmettez ce message à la personne responsable du projet.'
}
function Close-Progress {
    if ($script:progressForm) {
        $script:progressForm.Dispose()
        $script:progressForm = $null
    }
}
function Update-Progress {
    if ($NoDialog) { return }
    if (-not $script:progressForm) {
        Add-Type -AssemblyName System.Windows.Forms
        $form = New-Object System.Windows.Forms.Form
        $form.Text = 'SHINARI-2D'
        $form.ClientSize = New-Object System.Drawing.Size(440, 125)
        $form.StartPosition = 'CenterScreen'
        $form.FormBorderStyle = 'FixedDialog'
        $form.MaximizeBox = $false
        $label = New-Object System.Windows.Forms.Label
        $label.Text = Text '起動の準備を確認しています。古いPCでは少し時間がかかります。' 'Checking startup components. This may take longer on an older PC.' 'Vérification des composants de démarrage. Cette opération peut prendre plus de temps sur un ancien PC.'
        $label.SetBounds(15, 15, 410, 45)
        $button = New-Object System.Windows.Forms.Button
        $button.Text = Text 'キャンセル' 'Cancel' 'Annuler'
        $button.SetBounds(320, 78, 100, 30)
        $button.Add_Click({ $script:cancelled = $true })
        $form.Add_FormClosing({ $script:cancelled = $true })
        $form.Controls.Add($label)
        $form.Controls.Add($button)
        $script:progressForm = $form
        $form.Show()
    }
    [System.Windows.Forms.Application]::DoEvents()
}
function Stop-OwnedProcessTree($Process) {
    if (-not $Process.HasExited) {
        # python.exe in a venv may be a redirector with one child. Kill only
        # this launcher's known process tree, never all Python processes.
        try {
            $kill = Start-Process -FilePath "$env:SystemRoot\System32\taskkill.exe" -ArgumentList "/PID $($Process.Id) /T /F" -WindowStyle Hidden -PassThru
            if (-not $kill.WaitForExit(5000)) { $kill.Kill() }
            $kill.Dispose()
        } catch {}
        if (-not $Process.HasExited) { try { $Process.Kill() } catch {} }
    }
}
function Initialize-BoundedCapture {
    if ('ShinariStartupCapture' -as [type]) { return }
    Add-Type -TypeDefinition @'
using System;
using System.IO;
using System.Text;
using System.Threading.Tasks;
public sealed class ShinariStartupCapture {
    private readonly object gate = new object();
    private string tail = "";
    public readonly Task Completion;
    public string Tail { get { lock (gate) { return tail; } } }
    private static TextWriter OpenWriter(string path) {
        if (!String.IsNullOrEmpty(path)) {
            try { return new StreamWriter(path, false, new UTF8Encoding(false)); }
            catch { }
        }
        return null;
    }
    public ShinariStartupCapture(StreamReader reader, string path) : this(reader, OpenWriter(path)) { }
    public ShinariStartupCapture(StreamReader reader, TextWriter writer) {
        Completion = Task.Run(() => {
            int written = 0;
            char[] buffer = new char[4096];
            try {
                int count;
                while ((count = reader.Read(buffer, 0, buffer.Length)) > 0) {
                    string chunk = new string(buffer, 0, count);
                    lock (gate) {
                        tail += chunk;
                        if (tail.Length > 8192) tail = tail.Substring(tail.Length - 8192);
                    }
                    // At most 262,144 UTF-16 characters per output stream
                    // (under 1 MiB in UTF-8). Always continue draining after
                    // reaching the limit or encountering a full/locked disk.
                    if (writer != null) {
                        try {
                            int keep = Math.Min(count, 262144 - written);
                            if (keep > 0) { writer.Write(buffer, 0, keep); written += keep; }
                            writer.Flush();
                        } catch {
                            try { writer.Dispose(); } catch { }
                            writer = null;
                        }
                    }
                }
            } catch { }
            finally { if (writer != null) { try { writer.Dispose(); } catch { } } }
        });
    }
}
'@
}
function Invoke-ProductProcess([string[]]$Arguments, [string]$Stage, [int]$Timeout = 0) {
    Initialize-BoundedCapture
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $script:python
    $info.Arguments = ($Arguments | ForEach-Object { Quote-Argument $_ }) -join ' '
    $info.WorkingDirectory = $Root
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    $info.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    $info.StandardErrorEncoding = [System.Text.Encoding]::UTF8
    # These variables belong to other Python/Qt installations. Isolate only
    # the product child; preserve proxy, GPU, thread and test display settings.
    foreach ($name in @('PYTHONHOME', 'PYTHONPATH', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH')) {
        $info.EnvironmentVariables.Remove($name)
    }
    $info.EnvironmentVariables['PYTHONUTF8'] = '1'
    $info.EnvironmentVariables['PYTHONDONTWRITEBYTECODE'] = '1'
    $info.EnvironmentVariables['SHINARI_STARTUP_ERROR_NOTIFIED_FILE'] = $script:notifiedPath
    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $info
    # Stream long-running analysis output to files instead of retaining every
    # line in RAM for the lifetime of the application.
    $streamSuffix = [regex]::Replace($Stage, '[^a-zA-Z0-9]', '-')
    $outPath = if ($script:logPath) { $script:logPath + '.' + $streamSuffix + '.stdout' } else { '' }
    $errPath = if ($script:logPath) { $script:logPath + '.' + $streamSuffix + '.stderr' } else { '' }
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    $code = 0
    $started = $false
    try {
        [void]$process.Start()
        $started = $true
        $stdout = New-Object ShinariStartupCapture($process.StandardOutput, $outPath)
        $stderr = New-Object ShinariStartupCapture($process.StandardError, $errPath)
        while (-not $process.WaitForExit(100)) {
            if ($Timeout -gt 0 -and $watch.Elapsed.TotalSeconds -ge 2) { Update-Progress }
            if ($script:cancelled) { Stop-OwnedProcessTree $process; $code = 125; break }
            if ($Timeout -gt 0 -and $watch.Elapsed.TotalSeconds -ge $Timeout) {
                Stop-OwnedProcessTree $process; $code = 124; break
            }
        }
        if (-not $process.WaitForExit(5000)) { $code = 124 }
        if ($code -eq 0) { $code = $process.ExitCode }
        # An unrelated child may have inherited a pipe handle. Never let it
        # keep the launcher waiting after the actual application has exited.
        [void]$stdout.Completion.Wait(2000)
        [void]$stderr.Completion.Wait(2000)
        $details = $stdout.Tail + "`n" + $stderr.Tail
        if ($script:logPath) {
            try { [System.IO.File]::AppendAllText($script:logPath, "`n[$Stage] exit=$code`n$details", [System.Text.Encoding]::UTF8) } catch {}
        }
        return [pscustomobject]@{ Code = $code; Details = $details }
    } finally {
        Close-Progress
        $script:cancelled = $false
        if ($started -and -not $process.HasExited) { Stop-OwnedProcessTree $process }
        $process.Dispose()
    }
}
function Invoke-SetupRepair {
    if ($NoRepair) { return $false }
    Write-Host (Text '必要な実行環境を準備します。開いたセットアップ画面の案内を確認してください。' 'Preparing the required runtime. Follow the instructions in the setup window.' 'Préparation de l''environnement d''exécution. Suivez les instructions dans la fenêtre de configuration.')
    $setupArguments = '-NoProfile -ExecutionPolicy Bypass -File ' + (Quote-Argument (Join-Path $Root 'setup.ps1')) + ' -NoLaunch'
    if ($NoDialog) { $setupArguments += ' -NoPause' }
    $windowStyle = if ($NoDialog) { 'Hidden' } else { 'Normal' }
    $setup = Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -ArgumentList $setupArguments -WindowStyle $windowStyle -PassThru -Wait
    return $setup.ExitCode -eq 0
}

try {
    if (-not $NoDialog -and -not $Monitor) {
        # Keep the first script invocation visible until PowerShell has parsed
        # and accepted it. A policy-blocked script must not disappear silently.
        $monitorArguments = '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ' + (Quote-Argument $PSCommandPath) + ' -Monitor -Application ' + $Application
        $monitorArguments += ' -ProbeTimeoutSeconds ' + $ProbeTimeoutSeconds
        if ($NoRepair) { $monitorArguments += ' -NoRepair' }
        Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -ArgumentList $monitorArguments -WindowStyle Hidden | Out-Null
        exit 0
    }
    if (-not $env:LOCALAPPDATA) { throw 'LOCALAPPDATA is unavailable' }
    $runtime = Join-Path $env:LOCALAPPDATA 'SHINARI-2D'
    $script:python = Join-Path $runtime 'venv\Scripts\python.exe'
    $token = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fff') + '-' + $PID
    foreach ($logFolder in @((Join-Path $runtime 'logs'), (Join-Path ([System.IO.Path]::GetTempPath()) 'SHINARI-2D\logs'))) {
        try {
            New-Item -ItemType Directory -Path $logFolder -Force | Out-Null
            $candidateLog = Join-Path $logFolder ('startup-' + $token + '.log')
            [System.IO.File]::WriteAllText($candidateLog, "SHINARI-2D $Application`n$Root`n", [System.Text.Encoding]::UTF8)
            $script:logPath = $candidateLog
            $script:notifiedPath = Join-Path $logFolder ('startup-' + $token + '.notified')
            break
        } catch {}
    }
    $check = Join-Path $PSScriptRoot 'check_startup.py'
    if (-not (Test-Path -LiteralPath $check -PathType Leaf)) { throw 'The startup check is missing; extract the complete application archive again.' }
    $repaired = $false
    if (-not (Test-Path -LiteralPath $script:python -PathType Leaf)) {
        if (-not (Invoke-SetupRepair)) { Show-Failure (Get-FailureGuidance 20); exit 1 }
        $repaired = $true
    }
    $probe = Invoke-ProductProcess @('-B', $check) 'startup check' $ProbeTimeoutSeconds
    if ($probe.Code -eq 125) { exit 0 }
    $repairable = $probe.Code -eq 20 -or $probe.Details -match '(?i)No Python at|could not find.*Python|failed to locate.*Python|failed to create process'
    if ($probe.Code -ne 0 -and $repairable -and -not $repaired) {
        if (Invoke-SetupRepair) { $probe = Invoke-ProductProcess @('-B', $check) 'startup check after repair' $ProbeTimeoutSeconds }
    }
    if ($probe.Code -eq 125) { exit 0 }
    if ($probe.Code -ne 0) { Show-Failure (Get-FailureGuidance $probe.Code $probe.Details); exit 1 }
    $arguments = if ($Application -eq 'preprocess') { @('-B', (Join-Path $PSScriptRoot 'preprocess_app.py')) } else { @('-B', '-m', 'src.main') }
    $result = Invoke-ProductProcess $arguments 'application'
    if ($result.Code -ne 0) {
        $alreadyNotified = $result.Details.Contains('SHINARI_STARTUP_ERROR_NOTIFIED') -or ($script:notifiedPath -and (Test-Path -LiteralPath $script:notifiedPath -PathType Leaf))
        if (-not $alreadyNotified) {
            Show-Failure (Get-FailureGuidance $result.Code $result.Details -Running)
        }
        exit 1
    }
    exit 0
} catch {
    if ($script:logPath) {
        try { [System.IO.File]::AppendAllText($script:logPath, "`n" + $_.Exception.ToString(), [System.Text.Encoding]::UTF8) } catch {}
    }
    Show-Failure (Get-FailureGuidance 1 $_.Exception.Message)
    exit 1
} finally { Close-Progress }
