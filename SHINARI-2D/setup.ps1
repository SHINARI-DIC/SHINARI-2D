<#
.SYNOPSIS
Install or update the SHINARI-2D application environment.
.DESCRIPTION
Run from the extracted application folder. Existing .venv, venv and node_modules
folders in that folder are retained; only Python and pytest caches are cleaned.
.PARAMETER NoLaunch
Do not start the application when setup finishes.
.PARAMETER NoPause
Do not wait for Enter before closing.
.PARAMETER NoShortcut
Do not create or change desktop shortcuts.
.PARAMETER SkipGpuSetup
Skip optional GPU environment setup and checks.
.PARAMETER CreatePreprocessShortcut
Also create a shortcut for the image-processing window.
.PARAMETER ForceRecreateVenv
Recreate the dedicated CPU environment under LOCALAPPDATA after the path checks.
.PARAMETER KeepLegacyVenv
Accepted for compatibility. Local .venv and venv folders are always retained.
.EXAMPLE
.\setup.ps1 -NoLaunch -NoPause
.EXAMPLE
.\setup.ps1 -SkipGpuSetup -NoShortcut
#>
# Save this file as UTF-8 with BOM for Windows PowerShell 5.1 Japanese output.

[CmdletBinding()]
param(
    [switch]$NoLaunch,
    [switch]$NoPause,
    [switch]$NoShortcut,
    [switch]$SkipGpuSetup,
    [switch]$CreatePreprocessShortcut,
    [switch]$ForceRecreateVenv,
    [switch]$KeepLegacyVenv
)

$ErrorActionPreference = 'Stop'
$script:GpuSetupStatus = 'skipped'
# Set when the CUDA check of the GPU runtime fails (old driver or unsupported GPU).
$script:GpuCudaCheckFailed = $false

try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
} catch {}

try {
    $Host.UI.RawUI.WindowTitle = "SHINARI-2D セットアップ / 更新"
} catch {}

$Root = $PSScriptRoot
if (-not $Root) {
    $Root = (Get-Location).Path
}

# Child Python processes (venv creation, pip, the runtime verifier) print
# Japanese text and UTF-8 package metadata.  Pin them to UTF-8 so a cp932
# console uses the same encoding for that output.
$env:PYTHONUTF8 = '1'
# Do not pass Python or Qt path settings from other installations to the commands below.
foreach ($name in @('PYTHONHOME', 'PYTHONPATH', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH')) {
    [System.Environment]::SetEnvironmentVariable($name, $null, 'Process')
}

function Write-Header {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  SHINARI-2D セットアップ / 更新" -ForegroundColor Cyan
    Write-Host "  インストール先: $Root" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host ""
}

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host $Text -ForegroundColor Yellow
}

function Wait-BeforeExit {
    if (-not $NoPause) {
        Write-Host ""
        try {
            [void](Read-Host "Enter キーを押して閉じる / Press Enter to close")
        } catch {
            # Non-interactive console (redirected stdin): nothing to wait for.
        }
    }
}

# ---------------------------------------------------------------------------
# Native-command invocation that survives Windows PowerShell 5.1 stderr rules.
#
# powershell.exe wraps every line a native tool writes to stderr in an
# ErrorRecord.  Under $ErrorActionPreference = 'Stop' the first such line
# aborts the whole setup even when the tool exits with code 0 -- and pip
# routinely writes benign WARNINGs to stderr, for example when told to
# uninstall a package that is not installed on a clean machine.  Every native
# call below therefore runs with the preference temporarily lowered, keeps
# stderr text visible as ordinary output, and judges success by exit code
# alone.
# ---------------------------------------------------------------------------
function Invoke-NativeShowOutput([string]$FilePath, [string[]]$ArgumentList = @()) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $global:LASTEXITCODE = 0
        $script:LastNativeOutput = ''
        & $FilePath @ArgumentList 2>&1 | ForEach-Object {
            $line = [string]$_
            Write-Host $line
            $script:LastNativeOutput += $line + "`n"
            if ($script:LastNativeOutput.Length -gt 16000) {
                $script:LastNativeOutput = $script:LastNativeOutput.Substring($script:LastNativeOutput.Length - 16000)
            }
        }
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

function Get-PythonFromCommand([string]$Command, [string[]]$CommandArgs) {
    try {
        $code = "import sys,sysconfig; v=sys.version_info; ok=v[:2] == (3, 14) and sys.maxsize > 2**32 and sys.implementation.name == 'cpython' and sysconfig.get_platform() == 'win-amd64' and not sysconfig.get_config_var('Py_GIL_DISABLED'); print(sys.executable if ok else '')"
        $out = Invoke-NativeCaptureStdout -FilePath $Command `
            -ArgumentList ($CommandArgs + @('-c', $code))
        if ($LASTEXITCODE -eq 0 -and $out) {
            $path = ($out | Select-Object -First 1).Trim()
            if ($path -and (Test-Path -LiteralPath $path -PathType Leaf)) {
                return $path
            }
        }
    } catch {}
    return $null
}

function Find-Python {
    $candidates = @(
        @{ Command = "py"; Args = @("-3.14") },
        @{ Command = "python"; Args = @() }
    )

    foreach ($candidate in $candidates) {
        $command = $candidate["Command"]
        $commandArgs = $candidate["Args"]
        if (-not (Get-Command $command -ErrorAction SilentlyContinue)) {
            continue
        }
        $py = Get-PythonFromCommand -Command $command -CommandArgs $commandArgs
        if ($py) {
            return $py
        }
    }

    # A python.org install without the "Add python.exe to PATH" tick and a
    # winget install whose PATH change has not reached this console are both
    # common on first setup.  Probe the default install locations directly.
    $directCandidates = @()
    if ($env:LOCALAPPDATA) {
        $directCandidates += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python314\python.exe')
    }
    $directCandidates += 'C:\Program Files\Python314\python.exe'
    foreach ($direct in $directCandidates) {
        if (Test-Path -LiteralPath $direct -PathType Leaf) {
            $py = Get-PythonFromCommand -Command $direct -CommandArgs @()
            if ($py) {
                return $py
            }
        }
    }
    return $null
}

function Install-PythonWithWinget {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        return $false
    }

    Write-Host "検証済みの Python 3.14 が見つかりません。winget で自動インストールを試みます... / No supported Python 3.14 was found. Trying to install it with winget..." -ForegroundColor Yellow
    Write-Host "数分かかることがあります。 / This can take a few minutes." -ForegroundColor Gray
    $wingetExit = Invoke-NativeShowOutput -FilePath 'winget' -ArgumentList @(
        'install', 'Python.Python.3.14', '--silent',
        '--accept-package-agreements', '--accept-source-agreements', '--scope', 'user', '--architecture', 'x64')
    if ($wingetExit -ne 0) {
        return $false
    }

    $machinePath = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machinePath;$userPath"
    return $true
}

function Get-ValidatedDirectChildPath(
    [string]$Path,
    [string]$ExpectedParent,
    [string]$Purpose
) {
    if ([string]::IsNullOrWhiteSpace($Path) -or
        [string]::IsNullOrWhiteSpace($ExpectedParent)) {
        throw "$Purpose の場所が指定されていません。"
    }

    # GetFullPath normalizes dot segments but does not resolve links.
    # Deletions, renames and overwrites must use this unresolved path.
    $parentPath = [System.IO.Path]::GetFullPath($ExpectedParent).TrimEnd('\').TrimEnd('/')
    $childPath = [System.IO.Path]::GetFullPath($Path).TrimEnd('\').TrimEnd('/')
    $actualParent = Split-Path -Parent $childPath
    if (-not $actualParent.Equals(
            $parentPath, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "$Purpose は想定した親フォルダの直下ではありません: $childPath"
    }

    # Checking only the child is not enough when an ancestor is a junction.
    # Check every existing ancestor before the child is changed.
    $current = $parentPath
    while ($current) {
        $component = Get-Item -LiteralPath $current -Force -ErrorAction Stop
        if (-not ($component -is [System.IO.FileSystemInfo]) -or
            -not $component.PSIsContainer) {
            throw "$Purpose の上位のフォルダが通常のフォルダではありません: $current"
        }
        if (($component.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw "$Purpose の上位のフォルダにリンク（シンボリックリンク/reparse point）があるため、安全を確認できず中止しました: $current"
        }
        $next = Split-Path -Parent $current
        if (-not $next -or $next -eq $current) { break }
        $current = $next
    }
    return $childPath
}

function Remove-LegacyRuntimeDir([string]$Name) {
    $allowedNames = @('.venv', 'venv', '.pytest_cache', '__pycache__')
    if ($allowedNames -notcontains $Name) {
        throw "削除対象として許可されていない古い実行環境の名前です: $Name"
    }

    $candidate = Join-Path $Root $Name
    if (-not (Get-Item -LiteralPath $candidate -Force -ErrorAction SilentlyContinue)) { return }
    $target = Get-ValidatedDirectChildPath `
        -Path $candidate -ExpectedParent $Root `
        -Purpose '古い実行環境の削除対象'
    $targetItem = Get-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue
    if ($null -eq $targetItem) {
        return
    }
    if (-not ($targetItem -is [System.IO.FileSystemInfo]) -or
        -not $targetItem.PSIsContainer) {
        throw "古い実行環境の削除対象が通常のフォルダではありません: $target"
    }
    if (($targetItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "古い実行環境の削除対象自体がリンク（シンボリックリンク/reparse point）のため、安全を確認できず中止しました: $target"
    }

    # Validate the complete tree before Remove-Item.  The validator walks one
    # directory at a time and never descends into a reparse point.
    Assert-NoRuntimeTreeReparse -VenvPath $target
    Write-Host "アプリフォルダ内のキャッシュを削除します: $Name" -ForegroundColor Gray
    Remove-Item -LiteralPath $target -Recurse -Force
}

function Remove-LegacyRuntimeTrees([string]$BaseName, [string[]]$Names) {
    $allowedBaseNames = @('src', 'tests', 'scripts', 'presets')
    $allowedTargetNames = @('__pycache__', '.pytest_cache', '.venv', 'venv', 'node_modules')
    if ($allowedBaseNames -notcontains $BaseName) {
        throw "検索対象として許可されていないフォルダ名です: $BaseName"
    }
    foreach ($name in $Names) {
        if ($allowedTargetNames -notcontains $name) {
            throw "削除対象として許可されていない実行環境・キャッシュの名前です: $name"
        }
    }

    $candidate = Join-Path $Root $BaseName
    if (-not (Get-Item -LiteralPath $candidate -Force -ErrorAction SilentlyContinue)) { return }
    $base = Get-ValidatedDirectChildPath `
        -Path $candidate -ExpectedParent $Root `
        -Purpose '古い実行環境・キャッシュの検索対象'
    $baseItem = Get-Item -LiteralPath $base -Force -ErrorAction SilentlyContinue
    if ($null -eq $baseItem) {
        return
    }
    if (-not ($baseItem -is [System.IO.FileSystemInfo]) -or
        -not $baseItem.PSIsContainer) {
        throw "古い実行環境・キャッシュの検索対象が通常のフォルダではありません: $base"
    }
    if (($baseItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "古い実行環境・キャッシュの検索対象自体がリンク（シンボリックリンク/reparse point）のため、安全を確認できず中止しました: $base"
    }

    # Phase 1: inspect the whole base without -Recurse.  A link is rejected
    # before it can be pushed onto the stack, so its target is never traversed.
    $pending = New-Object 'System.Collections.Generic.Stack[string]'
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    $pending.Push($base)
    while ($pending.Count -gt 0) {
        $directory = $pending.Pop()
        foreach ($child in @(Get-ChildItem -LiteralPath $directory -Force -ErrorAction Stop)) {
            if (-not ($child -is [System.IO.FileSystemInfo])) {
                throw "通常のファイルまたはフォルダではないため検査を中止します: $($child.FullName)"
            }
            if (($child.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "古い実行環境・キャッシュの検索範囲にリンク（シンボリックリンク/reparse point）があるため、安全を確認できず中止しました: $($child.FullName)"
            }
            if ($child.PSIsContainer) {
                if ($child.Name -in @('.venv', 'venv', 'node_modules') -and
                        $Names -notcontains $child.Name) { continue }
                $childPath = [System.IO.Path]::GetFullPath($child.FullName).TrimEnd('\').TrimEnd('/')
                if (-not $childPath.StartsWith(
                        $base + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
                    throw "古い実行環境・キャッシュの検索範囲の外にある項目のため中止しました: $childPath"
                }
                if ($Names -contains $child.Name) {
                    $candidates.Add($childPath)
                }
                $pending.Push($childPath)
            }
        }
    }

    # De-duplicate by the complete path first.  Using -Unique together with the
    # Length sort would incorrectly collapse different paths of equal length.
    $targets = @($candidates | Sort-Object -Unique | Sort-Object { $_.Length } -Descending)

    # Phase 2a: validate every deletion tree before deleting even one target.
    foreach ($target in $targets) {
        $targetName = Split-Path -Leaf $target
        if ($Names -notcontains $targetName -or
            -not $target.StartsWith($base + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "検証済み範囲外の削除対象を拒否しました: $target"
        }
        Assert-NoRuntimeTreeReparse -VenvPath $target
    }

    # Phase 2b: only raw, validated paths are removed; link destinations are
    # never obtained via Resolve-Path.
    foreach ($target in $targets) {
        $targetParent = Split-Path -Parent $target
        $validatedTarget = Get-ValidatedDirectChildPath `
            -Path $target -ExpectedParent $targetParent `
            -Purpose '古い実行環境・キャッシュの最終削除対象'
        if (-not $validatedTarget.Equals(
                $target, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "最終検証で削除対象の場所が変化したため中止しました: $target"
        }
        Assert-NoRuntimeTreeReparse -VenvPath $target
        Write-Host "アプリフォルダ内のキャッシュを削除します: $($target.Substring($Root.Length + 1))" -ForegroundColor Gray
        Remove-Item -LiteralPath $target -Recurse -Force
    }
}

function Convert-PngToIcoIfNeeded {
    try {
        $pngPath = Get-ValidatedDirectChildPath `
            -Path (Join-Path $Root 'icon.png') -ExpectedParent $Root `
            -Purpose 'アイコン変換元'
        $icoPath = Get-ValidatedDirectChildPath `
            -Path (Join-Path $Root 'icon.ico') -ExpectedParent $Root `
            -Purpose 'アイコン変換先'
        $pngItem = Get-Item -LiteralPath $pngPath -Force -ErrorAction SilentlyContinue
        if ($null -eq $pngItem) { return }
        if (-not ($pngItem -is [System.IO.FileInfo]) -or
            (($pngItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw "icon.pngが通常ファイルではありません: $pngPath"
        }
        $icoItem = Get-Item -LiteralPath $icoPath -Force -ErrorAction SilentlyContinue
        if ($icoItem -and
            ((-not ($icoItem -is [System.IO.FileInfo])) -or
             (($icoItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0))) {
            throw "icon.icoが通常ファイルではありません: $icoPath"
        }
    } catch {
        Write-Warning "安全性を確認できないためアイコン変換をスキップしました: $_"
        return
    }

    $regen = $true
    if ($icoItem) {
        # Extraction timestamps do not determine whether a bundled ICO is valid.
        $bytes = [System.IO.File]::ReadAllBytes($icoPath)
        if ($bytes.Length -ge 6 -and [BitConverter]::ToUInt16($bytes, 0) -eq 0 -and
                [BitConverter]::ToUInt16($bytes, 2) -eq 1) {
            $count = [BitConverter]::ToUInt16($bytes, 4)
            $directoryEnd = 6 + 16 * $count
            $valid = $count -gt 0 -and $bytes.Length -ge $directoryEnd
            for ($i = 0; $valid -and $i -lt $count; $i++) {
                $entry = 6 + 16 * $i
                $size = [long][BitConverter]::ToUInt32($bytes, $entry + 8)
                $offset = [long][BitConverter]::ToUInt32($bytes, $entry + 12)
                $valid = $size -gt 0 -and $offset -ge $directoryEnd -and
                    $offset + $size -le $bytes.Length
            }
            $regen = -not $valid
        }
    }
    if (-not $regen) {
        return
    }

    try {
        Add-Type -AssemblyName System.Drawing
        $src = [System.Drawing.Image]::FromFile($pngPath)
        try {
            $resized = New-Object System.Drawing.Bitmap 256, 256
            $g = [System.Drawing.Graphics]::FromImage($resized)
            $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
            $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
            $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
            $g.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality
            $g.Clear([System.Drawing.Color]::Transparent)
            $g.DrawImage($src, 0, 0, 256, 256)
            $g.Dispose()

            $ms = New-Object System.IO.MemoryStream
            $resized.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
            $pngBytes = $ms.ToArray()
            $ms.Dispose()
            $resized.Dispose()
        } finally {
            $src.Dispose()
        }

        $fs = New-Object System.IO.FileStream($icoPath, [System.IO.FileMode]::Create)
        $bw = New-Object System.IO.BinaryWriter($fs)
        try {
            $bw.Write([uint16]0)
            $bw.Write([uint16]1)
            $bw.Write([uint16]1)
            $bw.Write([byte]0)
            $bw.Write([byte]0)
            $bw.Write([byte]0)
            $bw.Write([byte]0)
            $bw.Write([uint16]1)
            $bw.Write([uint16]32)
            $bw.Write([uint32]$pngBytes.Length)
            $bw.Write([uint32]22)
            $bw.Write($pngBytes)
        } finally {
            $bw.Close()
            $fs.Close()
        }
    } catch {
        Write-Host "アイコン変換をスキップしました: $_" -ForegroundColor DarkYellow
    }
}

function Test-IsOwnedShinari2DShortcutMetadata(
    [string]$TargetPath,
    [string]$Arguments,
    [string]$WorkingDirectory,
    [string]$ExpectedLauncher = 'Start_SHINARI-2D.bat'
) {
    if (-not $TargetPath -or -not $WorkingDirectory -or ([string]$Arguments).Trim()) {
        return $false
    }
    try {
        $target = [System.IO.Path]::GetFullPath($TargetPath).TrimEnd('\')
        $working = [System.IO.Path]::GetFullPath($WorkingDirectory).TrimEnd('\')
    } catch {
        return $false
    }
    if ([System.IO.Path]::GetFileName($target) -ine $ExpectedLauncher -or
        [System.IO.Path]::GetDirectoryName($target).TrimEnd('\') -ine $working) {
        return $false
    }
    # Another application may ship a launcher with the same file name.  While
    # the launcher exists, claim the shortcut only when its folder also holds
    # the SHINARI-2D main launcher.  A shortcut whose launcher is gone starts
    # nothing, and its name belongs to SHINARI-2D, so it may be replaced.
    if ((Test-Path -LiteralPath $target -PathType Leaf) -and
        -not (Test-Path -LiteralPath (Join-Path $working 'Start_SHINARI-2D.bat') -PathType Leaf)) {
        return $false
    }
    return $true
}

function Test-IsOwnedShinari2DShortcut(
    [string]$ShortcutPath,
    [string]$ExpectedLauncher = 'Start_SHINARI-2D.bat'
) {
    try {
        $shortcutItem = Get-Item -LiteralPath $ShortcutPath -Force -ErrorAction Stop
        if (-not ($shortcutItem -is [System.IO.FileInfo]) -or
            (($shortcutItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            Write-Warning "通常ファイルではないショートカットは所有元を確認せず残します: $ShortcutPath"
            return $false
        }
        $wsh = New-Object -ComObject WScript.Shell
        $shortcut = $wsh.CreateShortcut($ShortcutPath)
        return Test-IsOwnedShinari2DShortcutMetadata `
            -TargetPath ([string]$shortcut.TargetPath) `
            -Arguments ([string]$shortcut.Arguments) `
            -WorkingDirectory ([string]$shortcut.WorkingDirectory) `
            -ExpectedLauncher $ExpectedLauncher
    } catch {
        Write-Warning "ショートカットの所有元を確認できないため上書きしません: $ShortcutPath ($($_.Exception.Message))"
        return $false
    }
}

function New-Shortcut(
    [string]$Name,
    [string]$TargetPath,
    [string]$Arguments,
    [string]$WorkingDirectory,
    [string]$Description,
    [string]$DesktopPath = ''
) {
    $desktop = if ($DesktopPath) {
        [System.IO.Path]::GetFullPath($DesktopPath)
    } else {
        [Environment]::GetFolderPath("Desktop")
    }
    $shortcutPath = Join-Path $desktop $Name
    $icoPath = Join-Path $Root "icon.ico"

    $expectedLauncher = if ($Name -eq 'SHINARI-2D.lnk') {
        'Start_SHINARI-2D.bat'
    } elseif ($Name -eq 'SHINARI-2D Image Preprocessing.lnk') {
        'Start_Preprocess.bat'
    } else {
        throw "許可されていないショートカット名です: $Name"
    }
    if ((Test-Path -LiteralPath $shortcutPath) -and
        (-not (Test-IsOwnedShinari2DShortcut `
            -ShortcutPath $shortcutPath -ExpectedLauncher $expectedLauncher))) {
        # A shortcut from an older setup may have another form. Show which
        # file was kept and why it matters.
        Write-Warning "SHINARI-2Dが作成した形式と確認できない既存ショートカットは上書きしませんでした: $shortcutPath"
        Write-Warning 'このショートカットは、古いフォルダのSHINARI-2Dを起動し続けるおそれがあります。不要なら手動で削除してから、setup.bat を再実行してください。'
        Write-Warning 'This existing shortcut may keep starting SHINARI-2D from the old folder. Delete it manually if you no longer need it, then run setup.bat again.'
        throw "SHINARI-2Dが作成した形式と確認できない既存ショートカットは上書きしません: $shortcutPath"
    }

    $wsh = New-Object -ComObject WScript.Shell
    $shortcut = $wsh.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = $TargetPath
    $shortcut.Arguments = $Arguments
    $shortcut.WorkingDirectory = $WorkingDirectory
    $shortcut.Description = $Description
    if (Test-Path -LiteralPath $icoPath) {
        $shortcut.IconLocation = "$icoPath,0"
    }
    $shortcut.Save()
    Write-Host "ショートカットを作成しました: $shortcutPath" -ForegroundColor Green
}

function Get-UniqueObsoletePath([string]$Path) {
    $parent = Split-Path -Parent $Path
    $leaf = Split-Path -Leaf $Path
    $baseName = "_OBSOLETE_$leaf"
    $candidate = Join-Path $parent $baseName
    if (-not (Test-Path -LiteralPath $candidate)) {
        return $candidate
    }

    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $index = 1
    do {
        $suffix = if ($index -eq 1) { $stamp } else { "${stamp}_$index" }
        $candidate = Join-Path $parent ("{0}_{1}" -f $baseName, $suffix)
        $index++
    } while (Test-Path -LiteralPath $candidate)
    return $candidate
}

function Move-LegacyItemToObsolete([string]$Path, [string]$ExpectedParent) {
    $itemPath = Get-ValidatedDirectChildPath `
        -Path $Path -ExpectedParent $ExpectedParent -Purpose '旧資産の退避対象'
    $item = Get-Item -LiteralPath $itemPath -Force -ErrorAction SilentlyContinue
    if ($null -eq $item) {
        return
    }
    if (-not ($item -is [System.IO.FileSystemInfo])) {
        throw "旧資産の退避対象が通常のファイルまたはフォルダではありません: $itemPath"
    }
    if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "旧資産の退避対象自体がリンク（シンボリックリンク/reparse point）のため、安全を確認できず中止しました: $itemPath"
    }

    $obsoletePath = Get-UniqueObsoletePath -Path $itemPath
    $obsoletePath = Get-ValidatedDirectChildPath `
        -Path $obsoletePath -ExpectedParent $ExpectedParent -Purpose '旧資産の退避先'
    if ($null -ne (Get-Item -LiteralPath $obsoletePath -Force -ErrorAction SilentlyContinue)) {
        throw "旧資産の退避先が既に存在します: $obsoletePath"
    }
    Rename-Item -LiteralPath $itemPath -NewName (Split-Path -Leaf $obsoletePath)
    Write-Host "古い項目を削除せず、名前を変えて残しました: $obsoletePath / The old item was renamed, not deleted: $obsoletePath" -ForegroundColor DarkYellow
}

function Test-IsOwnedPreprocessShortcut([string]$ShortcutPath) {
    if (-not (Test-IsOwnedShinari2DShortcut `
        -ShortcutPath $ShortcutPath -ExpectedLauncher 'Start_Preprocess.bat')) {
        Write-Warning "無関係なショートカットの可能性があるため残します: $ShortcutPath"
        return $false
    }
    return $true
}

function Assert-SafeCanonicalRuntime(
    [string]$RuntimeBasePath,
    [string]$VenvPath,
    [string]$ProductName
) {
    if (-not $env:LOCALAPPDATA) {
        throw "LOCALAPPDATA が設定されていません。"
    }
    $localAppData = [System.IO.Path]::GetFullPath($env:LOCALAPPDATA).TrimEnd('\').TrimEnd('/')
    $expectedBase = [System.IO.Path]::GetFullPath(
        (Join-Path $localAppData $ProductName)
    ).TrimEnd('\').TrimEnd('/')
    $actualBase = [System.IO.Path]::GetFullPath($RuntimeBasePath).TrimEnd('\').TrimEnd('/')
    $expectedVenv = [System.IO.Path]::GetFullPath(
        (Join-Path $expectedBase 'venv')
    ).TrimEnd('\').TrimEnd('/')
    $actualVenv = [System.IO.Path]::GetFullPath($VenvPath).TrimEnd('\').TrimEnd('/')
    if (-not $actualBase.Equals($expectedBase, [System.StringComparison]::OrdinalIgnoreCase) -or
        -not $actualVenv.Equals($expectedVenv, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "SHINARI-2D専用に決めた場所以外の実行環境を拒否しました: base=$actualBase venv=$actualVenv"
    }

    # venv から上位へ、パス上に既にある各要素を調べ、リンクがあれば中止する。
    $current = $actualVenv
    while ($current) {
        $item = Get-Item -LiteralPath $current -Force -ErrorAction SilentlyContinue
        if ($item -and (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw "実行環境の保存先の途中にリンク（シンボリックリンク/reparse point）があるため、安全を確認できず中止しました: $current"
        }
        if ($item -and
            ($current.Equals($actualBase, [System.StringComparison]::OrdinalIgnoreCase) -or
             $current.Equals($localAppData, [System.StringComparison]::OrdinalIgnoreCase)) -and
            (-not $item.PSIsContainer)) {
            throw "実行環境の保存先の上位が、フォルダではなくファイルなどになっています: $current"
        }
        $parent = Split-Path -Parent $current
        if (-not $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}

function Assert-NoRuntimeTreeReparse([string]$VenvPath) {
    $rootItem = Get-Item -LiteralPath $VenvPath -Force -ErrorAction Stop
    if (-not ($rootItem -is [System.IO.FileSystemInfo])) {
        throw "実行環境が通常のファイルまたはフォルダではありません: $VenvPath"
    }
    if (($rootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "実行環境のフォルダ自体がリンク（シンボリックリンク/reparse point）のため、安全を確認できず中止しました: $($rootItem.FullName)"
    }
    if (-not $rootItem.PSIsContainer) {
        throw "実行環境がフォルダではありません: $($rootItem.FullName)"
    }
    $pending = New-Object 'System.Collections.Generic.Stack[string]'
    $pending.Push($rootItem.FullName)
    while ($pending.Count -gt 0) {
        $directory = $pending.Pop()
        foreach ($child in @(Get-ChildItem -LiteralPath $directory -Force -ErrorAction Stop)) {
            if (-not ($child -is [System.IO.FileSystemInfo])) {
                throw "実行環境の中に、通常のファイルまたはフォルダではない項目があります: $($child.FullName)"
            }
            if (($child.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw "実行環境の中にリンク（シンボリックリンク/reparse point）があるため、安全を確認できず中止しました: $($child.FullName)"
            }
            if ($child.PSIsContainer) { $pending.Push($child.FullName) }
        }
    }
}

function Remove-AppVenv([string]$VenvPath, [string]$RuntimeBasePath) {
    Assert-SafeCanonicalRuntime `
        -RuntimeBasePath $RuntimeBasePath -VenvPath $VenvPath -ProductName 'SHINARI-2D'
    if (-not (Test-Path -LiteralPath $VenvPath)) {
        return
    }
    Assert-NoRuntimeTreeReparse -VenvPath $VenvPath
    Remove-Item -LiteralPath $VenvPath -Recurse -Force
}

function Test-VenvInterpreter([string]$PythonPath) {
    if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
        return $false
    }
    try {
        [void](Invoke-NativeCaptureStdout -FilePath $PythonPath -ArgumentList @(
            '-c', "import sys, sysconfig, pip; assert sys.version_info[:2] == (3, 14) and sys.maxsize > 2**32 and sysconfig.get_platform() == 'win-amd64' and not sysconfig.get_config_var('Py_GIL_DISABLED')"))
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function New-AppVenv([string]$BasePython, [string]$VenvPath, [string]$RuntimeBasePath) {
    Assert-SafeCanonicalRuntime `
        -RuntimeBasePath $RuntimeBasePath -VenvPath $VenvPath -ProductName 'SHINARI-2D'
    New-Item -ItemType Directory -Force -Path $RuntimeBasePath | Out-Null
    $venvExit = Invoke-NativeShowOutput -FilePath $BasePython `
        -ArgumentList @('-m', 'venv', $VenvPath)
    if ($venvExit -ne 0) {
        throw "仮想環境の作成に失敗しました: $VenvPath"
    }
}

function Get-InstallFailureGuidance([string]$Details) {
    if ($Details -match '(?i)no space left|disk.*full|WinError 112|空き領域') {
        return '保存先の空き容量が足りません。不要なファイルを整理して空きを増やし、setup.bat をやり直してください。 / The destination disk is full. Free some space, then run setup.bat again.'
    }
    if ($Details -match '(?i)access.*denied|permission|WinError 5|アクセス.*拒否') {
        return '必要なファイルへ書き込めません。アプリを閉じてやり直してください。職場のPCでは管理担当者へ、実行環境フォルダへの書き込み制限を確認してもらってください。 / A required file cannot be written. Close the application and retry; on a managed PC ask the administrator about write restrictions.'
    }
    if ($Details -match '(?i)No matching distribution|Could not find a version') {
        return 'このPC向けの必要な部品を取得できませんでした。Python 3.14の通常版・64ビット（x64）を使用してください。職場のPCでは、利用できるダウンロード先が制限されていないか管理担当者へ確認してください。 / Required packages are unavailable. Use standard x64 Python 3.14 and ask your administrator whether package downloads are restricted.'
    }
    return '必要な部品をダウンロードできませんでした。インターネット接続を確認して setup.bat をやり直してください。職場や学校のPCでは、この画面を管理担当者へ見せて通信制限や接続設定を確認してもらってください。 / Required components could not be downloaded. Check the internet connection and retry setup.bat. On a managed PC show this window to your administrator to check network restrictions.'
}

function Install-AppRequirements([string]$PythonPath, [string]$RequirementsPath) {
    $packagingToolPins = @(
        'pip==26.2.1',
        'setuptools==84.1.0',
        'wheel==0.48.0'
    )
    $pinExit = Invoke-NativeShowOutput -FilePath $PythonPath `
        -ArgumentList (@('-m', 'pip', 'install', '--upgrade', '--only-binary=:all:', '--retries', '2', '--timeout', '30') + $packagingToolPins)
    if ($pinExit -ne 0) {
        throw (Get-InstallFailureGuidance $script:LastNativeOutput)
    }

    # Multiple OpenCV wheel variants share the same cv2 package and cannot
    # safely coexist. Remove non-product variants before installing the exact
    # validated opencv-python pin from requirements.txt.  On a clean machine
    # none of them exist and pip merely warns with a successful exit. A real
    # removal failure must stop setup before incompatible cv2 variants remain.
    $uninstallExit = Invoke-NativeShowOutput -FilePath $PythonPath -ArgumentList @(
        '-m', 'pip', 'uninstall', '-y',
        'opencv-contrib-python', 'opencv-python-headless', 'opencv-contrib-python-headless')
    if ($uninstallExit -ne 0) {
        throw '古い画像処理部品を取り除けませんでした。SHINARI-2Dを閉じて setup.bat を再実行してください。 / Conflicting image-processing packages could not be removed. Close SHINARI-2D and run setup.bat again.'
    }

    $installExit = Invoke-NativeShowOutput -FilePath $PythonPath `
        -ArgumentList @('-m', 'pip', 'install', '--upgrade', '--only-binary=:all:', '--retries', '2', '--timeout', '30', '-r', $RequirementsPath)
    if ($installExit -ne 0) {
        throw (Get-InstallFailureGuidance $script:LastNativeOutput)
    }

    $checkExit = Invoke-NativeShowOutput -FilePath $PythonPath `
        -ArgumentList @('-m', 'pip', 'check')
    if ($checkExit -ne 0) {
        throw "インストールしたパッケージ間に互換性の問題があります (pip check failed)"
    }
}

function Test-ApplicationRuntime([string]$PythonPath, [string]$VerifierPath) {
    Push-Location -LiteralPath $Root
    try {
        $verifyExit = Invoke-NativeShowOutput -FilePath $PythonPath `
            -ArgumentList @('-B', $VerifierPath)
        $script:RuntimeVerificationExit = $verifyExit
        return ($verifyExit -eq 0)
    } catch {
        return $false
    } finally {
        Pop-Location
    }
}

function Get-GpuRuntimeRoot {
    $configured = [string]$env:SHINARI_GPU_RUNTIME
    if ([string]::IsNullOrWhiteSpace($configured)) {
        return [System.IO.Path]::GetFullPath(
            (Join-Path $env:LOCALAPPDATA 'SHINARI-2D\gpu'))
    }
    $venv = [System.IO.Path]::GetFullPath($configured)
    if (-not (Split-Path -Leaf $venv).Equals(
            'venv', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'SHINARI_GPU_RUNTIME はGPU用venvフォルダを指定してください。'
    }
    return [System.IO.Path]::GetFullPath((Split-Path -Parent $venv))
}

function Initialize-OptionalGpuRuntime([string]$ProductPython) {
    $script:GpuSetupStatus = 'check_failed'
    $gpuTools = Join-Path $Root 'scripts\gpu_qualification'
    $detector = Join-Path $gpuTools 'detect_nvidia_gpu.py'
    $readinessCheck = Join-Path $gpuTools 'check_current.py'
    $runtimeSetup = Join-Path $gpuTools 'setup_runtime.ps1'
    $qualification = Join-Path $gpuTools 'qualify_product.ps1'
    $retryFailedMethods = $false

    if (-not (Test-Path -LiteralPath $detector -PathType Leaf)) {
        Write-Warning 'GPU自動確認ファイルがありません。CPU解析は利用できます。'
        return
    }
    try {
        $gpuRoot = Get-GpuRuntimeRoot
        # Keep a one-line JSON response as an array; indexing a scalar string
        # with [-1] would select its final character instead of the JSON line.
        $detectionLines = @(Invoke-NativeCaptureStdout -FilePath $ProductPython `
            -ArgumentList @('-I', '-X', 'utf8', '-B', $detector))
        if ($LASTEXITCODE -ne 0 -or $detectionLines.Count -lt 1) {
            throw 'GPUの有無を確認できませんでした'
        }
        $detection = $detectionLines[-1] | ConvertFrom-Json
        if (-not [bool]$detection.available) {
            if ($detection.reason_code -eq 'nvidia_smi_not_found') {
                $script:GpuSetupStatus = 'not_detected'
                Write-Host 'CPU解析を使用できます。NVIDIA GPUを使用する場合は、ドライバーを導入して setup.bat を再実行してください。 / CPU analysis is available. To use an NVIDIA GPU, install its driver and run setup.bat again.'
            } elseif ($detection.reason_code -eq 'no_nvidia_gpu') {
                $script:GpuSetupStatus = 'not_detected'
                Write-Host 'NVIDIA GPUは検出されませんでした。CPU解析を使用します。 / No NVIDIA GPU was detected. CPU analysis will be used.' `
                    -ForegroundColor Green
            } else {
                Write-Warning 'NVIDIA GPUの有無を確認できませんでした。CPU解析を使用します。GPUを使う場合はNVIDIAドライバーを確認して setup.bat を再実行してください。'
            }
            return
        }

        $script:GpuSetupStatus = 'unavailable'
        Write-Host ("NVIDIA GPUを検出しました（解析への利用可否は続けて確認します）: {0}" -f `
            [string]$detection.devices[0].name) -ForegroundColor Green

        if (Test-Path -LiteralPath $readinessCheck -PathType Leaf) {
            $readyLines = @(Invoke-NativeCaptureStdout -FilePath $ProductPython `
                -ArgumentList @('-I', '-X', 'utf8', '-B', $readinessCheck))
            $readyExit = $LASTEXITCODE
            if ($readyExit -eq 0 -and $readyLines.Count -ge 1) {
                $ready = $readyLines[-1] | ConvertFrom-Json
                if ([bool]$ready.available) {
                    $failedCapabilities = @($ready.capabilities.PSObject.Properties |
                        Where-Object { $_.Value -is [bool] -and -not $_.Value } |
                        ForEach-Object { $_.Name })
                    if ($failedCapabilities.Count -gt 0) {
                        $retryFailedMethods = $true
                        $failedKeys = $failedCapabilities -join ', '
                        Write-Host ("GPUの確認で不合格だった方法があります: {0}。これらの方法は自動モードではCPUで解析し、GPU必須モードでは解析を開始しません。" -f $failedKeys)
                        Write-Host '後で確認をやり直すには、setup.bat をもう一度実行してください。'
                        Write-Host ("Some methods failed the GPU check: {0}. Automatic mode uses the CPU for these methods. GPU-required mode cannot start them." -f $failedKeys)
                        Write-Host 'To repeat the check later, run setup.bat again.'
                        Write-Host '不合格だった方法を含め、GPUの確認をやり直します。 / Rechecking GPU support, including the failed methods.'
                    } else {
                        $script:GpuSetupStatus = 'ready'
                        Write-Host 'OK: 現行版で確認済みのGPU環境をそのまま使用します' `
                            -ForegroundColor Green
                        return
                    }
                }
            }
        }

        foreach ($required in @($runtimeSetup, $qualification, $readinessCheck)) {
            if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
                throw "GPU自動準備ファイルがありません: $required"
            }
        }
        Write-Host 'GPU用の実行環境を自動で準備しています。初回は時間がかかります...' `
            -ForegroundColor Gray
        & $runtimeSetup -RuntimeRoot $gpuRoot
        if ($LASTEXITCODE -ne 0) {
            throw 'GPU用の実行環境を準備できませんでした'
        }
        if ($retryFailedMethods) {
            # A short installation check cannot clear a failure observed for a specific method.
            & $qualification
        } else {
            Write-Host 'GPUで、画素の端数を含む既知の移動を与えた画像3枚（基準と2枚）を［逐次初期値更新］とIC-GNで解析し、移動を正しく測定できるか確認します。' -ForegroundColor Gray
            Write-Host 'Setup checks that the GPU measures known displacements, including fractions of a pixel, in three images (a reference and two shifted images) analyzed with “Incremental initial guess” and IC-GN.' -ForegroundColor Gray
            Write-Host '初回はGPUの準備に時間がかかることがあります。 / Preparing the GPU for first use may take a while.' -ForegroundColor Gray
            & $qualification -InstallationCheck
        }
        if ($LASTEXITCODE -ne 0) {
            throw 'GPUの実機確認に合格しませんでした'
        }
        # Qualification can finish with only some methods enabled. Check the
        # resulting product readiness before reporting GPU setup as successful.
        $readyLines = @(Invoke-NativeCaptureStdout -FilePath $ProductPython `
            -ArgumentList @('-I', '-X', 'utf8', '-B', $readinessCheck))
        if ($LASTEXITCODE -ne 0 -or $readyLines.Count -lt 1) {
            throw 'GPUの利用準備を確認できませんでした'
        }
        $ready = $readyLines[-1] | ConvertFrom-Json
        if (-not [bool]$ready.available) {
            throw 'GPUの検査後も、この端末ではGPUを利用できません'
        }
        $failedCapabilities = @($ready.capabilities.PSObject.Properties |
            Where-Object { $_.Value -is [bool] -and -not $_.Value } |
            ForEach-Object { $_.Name })
        if ($failedCapabilities.Count -gt 0) {
            $script:GpuSetupStatus = 'partial'
            Write-Warning ("GPUの確認で不合格だった方法があります: {0}。これらの方法は自動モードではCPUで解析し、GPU必須モードでは解析を開始しません。" -f ($failedCapabilities -join ', '))
            return
        }
        $script:GpuSetupStatus = 'ready'
        Write-Host 'OK: この端末では対応条件の解析にGPUを自動使用できます' `
            -ForegroundColor Green
    } catch {
        # qualify_product.ps1 owns the qualification lock and failure cleanup.
        # Setup must preserve records belonging to a concurrent qualification;
        # the product checks their source/environment identity before use.
        # qualify_product.ps1 reports most failures in Japanese and English (file and lock checks in English only);
        # its message is shown unchanged.
        # setup_runtime.ps1 throws this message when CuPy cannot run on the GPU.
        if ([string]$_.Exception.Message -like '*real CUDA/CuPy verification failed*') {
            $script:GpuCudaCheckFailed = $true
        }
        Write-Warning ("GPUだけを準備できませんでした。CPU解析はそのまま利用できます。理由: {0}" `
            -f [string]$_.Exception.Message)
    }
}

function Write-GpuSetupCompletion {
    $nextJa = '起動中のアプリを閉じ、上のエラー内容を確認して、このフォルダの setup.bat をもう一度実行してください。'
    $nextEn = 'Close the application, review the errors above, and run setup.bat in this folder again.'
    switch ($script:GpuSetupStatus) {
        'unavailable' {
            if ($script:GpuCudaCheckFailed) {
                $messageJa = 'GPU設定エラー: NVIDIA GPUは見つかりましたが、CUDAの動作確認に失敗したためGPU解析は利用できません。'
                $messageEn = 'GPU SETUP ERROR: An NVIDIA GPU was detected, but the CUDA check failed. GPU analysis is unavailable.'
                $nextJa = 'NVIDIAドライバーを更新して、このフォルダの setup.bat をもう一度実行してください。GPU解析には、Turing世代以降（演算能力7.5以上）のNVIDIA製GPUと、580以降のNVIDIAドライバーが必要です。'
                $nextEn = 'Update the NVIDIA driver and run setup.bat in this folder again. GPU analysis requires an NVIDIA GPU of the Turing generation or later (compute capability 7.5 or higher) and NVIDIA driver 580 or later.'
            } else {
                $messageJa = 'GPU設定エラー: NVIDIA GPUは見つかりましたが、準備または検査に失敗したためGPU解析は利用できません。'
                $messageEn = 'GPU SETUP ERROR: An NVIDIA GPU was detected, but preparation or checks failed. GPU analysis is unavailable.'
            }
        }
        'partial' {
            $messageJa = 'GPU設定エラー: 一部の解析方法がGPU検査に不合格でした。その方法ではGPUを利用できません。'
            $messageEn = 'GPU SETUP ERROR: Some analysis methods failed GPU checks. Those methods cannot use the GPU.'
        }
        'check_failed' {
            $messageJa = 'GPU設定エラー: GPUを利用できるか確認できませんでした。GPU解析の準備は完了していません。'
            $messageEn = 'GPU SETUP ERROR: GPU availability could not be checked. GPU setup is incomplete.'
        }
        default { return }
    }
    Write-Host ''
    Write-Host $messageJa -ForegroundColor Red
    Write-Host 'ソフトウェアのセットアップは完了しており、CPU解析は利用できます。' -ForegroundColor Red
    Write-Host $nextJa -ForegroundColor Red
    Write-Host $messageEn -ForegroundColor Red
    Write-Host 'Software setup has completed. CPU analysis is available.' -ForegroundColor Red
    Write-Host $nextEn -ForegroundColor Red
}

function Assert-AppNotRunning([string]$RuntimeBasePath) {
    try {
        $running = @(
            Get-CimInstance Win32_Process -ErrorAction Stop |
                Where-Object {
                    $_.Name -match '^(python|pythonw)\.exe$' -and
                    $_.CommandLine -and
                    $_.CommandLine.IndexOf(
                        $RuntimeBasePath,
                        [System.StringComparison]::OrdinalIgnoreCase
                    ) -ge 0 -and
                    $_.CommandLine -match '(?i)(?:^|\s)"?-m"?\s+"?src\.main"?(?=\s|$)|[\\/]scripts[\\/]preprocess_app\.py"?(?=\s|$)'
                }
        )
    } catch {
        throw '起動中アプリを確認できないため、実行環境の更新を中止しました。PCを再起動して setup.bat をやり直し、同じエラーが続く場合は管理担当者へプロセス情報の参照制限を確認してください。 / Setup could not inspect running applications and stopped before changing the runtime. Restart the PC and retry; if this continues, ask your administrator about process-inspection restrictions.'
    }
    if ($running.Count -gt 0) {
        $ids = ($running | ForEach-Object { $_.ProcessId }) -join ', '
        throw "SHINARI-2Dが起動中です (PID: $ids)。アプリを完全に閉じてから setup.bat をもう一度実行してください。 / SHINARI-2D is running (PID: $ids). Close the application completely, then run setup.bat again."
    }
}

function Test-InteractiveConsole {
    # Setup opens the application window only for a person at this console.
    # A run that cannot be answered from the keyboard is an automated run and
    # must not open a window by itself: PowerShell was started with
    # -NonInteractive, console input is redirected, or the Windows session has
    # no desktop for the user.
    try {
        if (-not [Environment]::UserInteractive) { return $false }
        if ([Console]::IsInputRedirected) { return $false }
        foreach ($argument in [Environment]::GetCommandLineArgs()) {
            # powershell.exe accepts -NonInteractive shortened down to -NonI,
            # with either - or / in front.
            $option = ([string]$argument).Trim().ToLowerInvariant()
            if ($option.Length -ge 5 -and
                ($option[0] -eq '-' -or $option[0] -eq '/') -and
                'noninteractive'.StartsWith($option.Substring(1), [System.StringComparison]::Ordinal)) {
                return $false
            }
        }
        return $true
    } catch {
        return $false
    }
}

function Start-ApplicationLauncher([string]$LauncherPath, [string]$WorkingDirectory) {
    # Start-Process -WorkingDirectory reads square brackets in a folder name as
    # a wildcard pattern and then cannot find the folder. ProcessStartInfo takes
    # both paths as written, and starts the launcher in its own window.
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $LauncherPath
    $startInfo.WorkingDirectory = $WorkingDirectory
    $startInfo.UseShellExecute = $true
    $startInfo.WindowStyle = [System.Diagnostics.ProcessWindowStyle]::Normal
    $process = [System.Diagnostics.Process]::Start($startInfo)
    if ($process) { $process.Dispose() }
}

function Get-UserOutputRoot {
    # Same rule as delivery_root in src/gui/save_locations.py: beside the
    # SHINARI-2D folder of a delivered copy, otherwise inside this folder.
    $outer = Split-Path -Parent $Root
    if ($outer -and ((Split-Path -Leaf $Root) -ieq 'SHINARI-2D') -and
        (Test-Path -LiteralPath (Join-Path $outer 'setup.bat') -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $outer 'INSTALL.txt') -PathType Leaf)) {
        return (Join-Path $outer 'User_Analysis_Output')
    }
    return (Join-Path $Root 'User_Analysis_Output')
}

function Initialize-UserOutputFolders([string]$BasePath) {
    # The user's saved files live here, so this only adds a missing folder:
    # nothing here may copy, replace or remove anything. A failure must not stop
    # setup, because the application tries again when it saves.
    foreach ($name in @('Snapshots', 'Projects', 'Presets', 'CSV', 'Videos', 'Processed_Images', 'Reports')) {
        $folder = Join-Path $BasePath $name
        try {
            [void][System.IO.Directory]::CreateDirectory($folder)
        } catch {
            Write-Warning "保存用フォルダを作成できませんでした。保存するときにアプリが作成を試みます: $folder"
            Write-Warning "Could not create this folder. SHINARI-2D tries again when you save: $folder"
        }
    }
}

function Start-ApplicationAfterSetup {
    # Setup has already succeeded when this runs. Whatever happens here changes
    # only the closing messages, never the exit code.
    if (-not (Test-InteractiveConsole)) {
        Write-Host "キー入力を受け付けない状態で実行されたため、SHINARI-2D は自動では起動しません。使うときは、デスクトップの SHINARI-2D、または Start_SHINARI-2D.bat を開いてください。"
        Write-Host "Setup was run without an interactive console, so SHINARI-2D is not started automatically. To use it, open the SHINARI-2D desktop shortcut or Start_SHINARI-2D.bat."
        return
    }
    try {
        Start-ApplicationLauncher `
            -LauncherPath (Join-Path $Root 'Start_SHINARI-2D.bat') `
            -WorkingDirectory $Root
    } catch {
        Write-Warning 'SHINARI-2D を自動で起動できませんでした。セットアップは完了しています。'
        Write-Host 'デスクトップの SHINARI-2D、または SHINARI-2D フォルダの中の Start_SHINARI-2D.bat を開いてください。'
        Write-Host 'SHINARI-2D could not be started automatically. Setup itself has completed. Open the SHINARI-2D desktop shortcut, or Start_SHINARI-2D.bat in the SHINARI-2D folder.'
        Write-Verbose ("Application launch failed: {0}" -f $_.Exception.Message)
        return
    }
    Write-Host "SHINARI-2D を起動しました。" -ForegroundColor Green
    Write-Host "SHINARI-2D のウィンドウが表示されたら、セットアップは成功です。初回の起動では同梱のサンプルが開きます。"
    Write-Host "このセットアップの画面は閉じて構いません。"
    Write-Host "SHINARI-2D has been started." -ForegroundColor Green
    Write-Host "When the SHINARI-2D window appears, setup has succeeded. On the first start, the bundled sample opens."
    Write-Host "You can close this setup window."
}

try {
    Write-Header
    $windowsVersion = [Environment]::OSVersion.Version
    if ($windowsVersion.Major -lt 10 -or ($windowsVersion.Major -eq 10 -and $windowsVersion.Build -lt 17763)) {
        throw 'この配布版にはWindows 10 バージョン1809以降、またはWindows 11が必要です。このPCではWindowsを更新するか、対応するPCを使ってください。 / This distribution requires Windows 10 version 1809 or later, or Windows 11. Update Windows or use a supported PC.'
    }

    if ($NoShortcut -and $CreatePreprocessShortcut) {
        throw "-NoShortcut と -CreatePreprocessShortcut は同時に指定できません。"
    }

    Write-Step "[1/6] Python を確認しています / Checking Python"
    $PythonExe = Find-Python
    if (-not $PythonExe) {
        [void](Install-PythonWithWinget)
        $PythonExe = Find-Python
    }

    if (-not $PythonExe) {
        Write-Host ""
        Write-Host "検証済みの Python 3.14 が見つかりませんでした。 / No supported Python 3.14 was found." -ForegroundColor Red
        Write-Host "Python公式サイトのWindows向けページ（https://www.python.org/downloads/windows/）から、Python 3.14.xの「Windows installer (64-bit)」を入れ、インストーラーで 'Add python.exe to PATH' を選択してから setup.bat をもう一度実行してください。ARM版とfree-threaded版には対応していません。"
        Write-Host 'Open the Windows page of python.org (https://www.python.org/downloads/windows/), choose the Python 3.14.x "Windows installer (64-bit)", select Add python.exe to PATH in the installer, then run setup.bat again. Native ARM and free-threaded builds are not supported.'
        Wait-BeforeExit
        exit 1
    }

    $PythonVersion = ((Invoke-NativeCaptureStdout -FilePath $PythonExe `
        -ArgumentList @('--version')) -join ' ').Trim()
    Write-Host "OK: $PythonVersion ($PythonExe)" -ForegroundColor Green

    if (-not $env:LOCALAPPDATA) {
        throw "LOCALAPPDATA が設定されていないため、SHINARI-2D 実行環境を作成できません。 / LOCALAPPDATA is not set, so the SHINARI-2D runtime environment cannot be created."
    }
    $runtimeBase = Join-Path $env:LOCALAPPDATA "SHINARI-2D"
    $Venv = Join-Path $runtimeBase "venv"

    # A deep LOCALAPPDATA redirection (corporate roaming, test harnesses) can
    # push the deepest runtime file past the classic Windows 260-character
    # path limit, which then surfaces as a cryptic pip "No such file or
    # directory" in the middle of the install. PySide6_Essentials 6.11.0's
    # longest recorded theme asset adds 142 characters to runtimeBase, including
    # the separator and venv\Lib\site-packages. Check that known lower bound;
    # temporary files or future dependency updates can need longer paths.
    $longPathsEnabled = $false
    try {
        $filesystemPolicy = Get-ItemProperty `
            -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' `
            -Name 'LongPathsEnabled' -ErrorAction Stop
        $longPathsEnabled = ([int]$filesystemPolicy.LongPathsEnabled -eq 1)
    } catch {}
    if (-not $longPathsEnabled -and (($runtimeBase.Length + 142) -gt 259)) {
        throw ("実行環境のフォルダが深すぎるため、Windows の260文字パス上限を超えるファイルを作成できません: $runtimeBase`n" +
            "Windows の「Win32 の長いパスを有効にする」設定を有効にするか、LOCALAPPDATA を短いパスへ戻してから setup.bat を再実行してください。`n" +
            "The runtime folder is too deep: Windows cannot create files beyond its 260-character path limit ($runtimeBase). Enable the Windows setting 'Enable Win32 long paths' or set LOCALAPPDATA back to a shorter path, then run setup.bat again.")
    }

    Assert-AppNotRunning -RuntimeBasePath $runtimeBase
    Assert-SafeCanonicalRuntime `
        -RuntimeBasePath $runtimeBase -VenvPath $Venv -ProductName 'SHINARI-2D'

    Write-Step "[2/6] Python 実行環境を準備しています / Preparing the Python environment"
    Write-Host "実行環境: $Venv" -ForegroundColor Gray
    New-Item -ItemType Directory -Force -Path $runtimeBase | Out-Null
    $VenvPython = Join-Path $Venv "Scripts\python.exe"
    $venvIsHealthy = Test-VenvInterpreter -PythonPath $VenvPython
    if ($ForceRecreateVenv -or ((Test-Path -LiteralPath $Venv) -and (-not $venvIsHealthy))) {
        $reason = if ($ForceRecreateVenv) { "指定により" } else { "壊れた実行環境を検出したため" }
        Write-Host "$reason、実行環境を作り直しています..." -ForegroundColor DarkYellow
        Remove-AppVenv -VenvPath $Venv -RuntimeBasePath $runtimeBase
        $venvIsHealthy = $false
    }
    if (-not $venvIsHealthy) {
        New-AppVenv -BasePython $PythonExe -VenvPath $Venv -RuntimeBasePath $runtimeBase
        if (-not (Test-VenvInterpreter -PythonPath $VenvPython)) {
            throw "作成した仮想環境を実行できません: $Venv"
        }
    }

    Write-Host "OK: 実行環境を準備しました" -ForegroundColor Green

    Write-Step "[3/6] 必要なパッケージをインストール / 更新しています / Installing required packages"
    $requirements = Join-Path $Root "requirements.txt"
    if (-not (Test-Path -LiteralPath $requirements -PathType Leaf)) {
        throw "requirements.txt が見つかりません: $requirements"
    }
    $runtimeVerifier = Join-Path $Root "scripts\verify_runtime.py"
    if (-not (Test-Path -LiteralPath $runtimeVerifier -PathType Leaf)) {
        throw "実行環境の動作検査ファイルが見つかりません: $runtimeVerifier"
    }
    Install-AppRequirements -PythonPath $VenvPython -RequirementsPath $requirements

    if (-not (Test-ApplicationRuntime -PythonPath $VenvPython -VerifierPath $runtimeVerifier)) {
        if ($script:RuntimeVerificationExit -in @(-1073741795, -1073741515) -or $script:LastNativeOutput -match '(?i)GUI startup|baseline optimizations|CPU.*not support|DLL load failed|platform plugin') {
            throw '画面または計算に必要なPCの部品を読み込めませんでした。上にCPUの非対応と出る場合は対応するPCが必要です。それ以外はPCを再起動し、職場のPCでは管理担当者へMicrosoft Visual C++再頒布可能パッケージ（x64）とアプリ実行制限を確認してもらってください。 / A display or calculation component failed. If the output above says the CPU is not supported, a supported PC is required. Otherwise, restart the PC and ask your administrator to check the x64 Microsoft Visual C++ runtime and application restrictions.'
        }
        Write-Warning "実行環境のDIC動作検査に失敗しました。実行環境を一度だけ再構築します。"
        Remove-AppVenv -VenvPath $Venv -RuntimeBasePath $runtimeBase
        New-AppVenv -BasePython $PythonExe -VenvPath $Venv -RuntimeBasePath $runtimeBase
        Install-AppRequirements -PythonPath $VenvPython -RequirementsPath $requirements
        if (-not (Test-ApplicationRuntime -PythonPath $VenvPython -VerifierPath $runtimeVerifier)) {
            throw "実行環境を再構築してもDIC動作検査に失敗しました。上に表示された [ERROR] 行を開発者へ送ってください。 / The DIC operation check still failed after rebuilding the runtime environment. Send the [ERROR] lines shown above to the developer."
        }
    }

    Write-Host "OK: 必要な部品を導入し、画面表示の初期化と、既知の平行移動を使った画像照合を確認しました" -ForegroundColor Green

    if (-not $SkipGpuSetup) {
        Write-Step "[4/6] GPUを使用できるか自動確認しています / Checking GPU support"
        Initialize-OptionalGpuRuntime -ProductPython $VenvPython
    } else {
        Write-Step "[4/6] GPUの自動準備を省略しています / Skipping GPU setup"
        Write-Host "CPU用の実行環境だけを準備します。" -ForegroundColor Gray
    }

    if (-not $NoShortcut) {
        Write-Step "[5/6] デスクトップショートカットを作成しています / Creating desktop shortcuts"
        $preprocessApp = Join-Path $Root "scripts\preprocess_app.py"
        if ($CreatePreprocessShortcut -and
            (-not (Test-Path -LiteralPath $preprocessApp -PathType Leaf))) {
            throw "前処理ランチャーが見つかりません: $preprocessApp"
        }
        # Desktop access is optional: a verified runtime remains usable through
        # the bundled BAT files even if shortcut creation is restricted.
        try {
            $desktop = [Environment]::GetFolderPath("Desktop")
            Convert-PngToIcoIfNeeded
            New-Shortcut -Name "SHINARI-2D.lnk" `
                -TargetPath (Join-Path $Root 'Start_SHINARI-2D.bat') `
                -Arguments '' `
                -WorkingDirectory $Root `
                -Description "SHINARI-2D - Software Harnessing Images for Numerical Analysis and Result Interpretation (2D DIC)"

            $currentPreprocessShortcut = Join-Path $desktop "SHINARI-2D Image Preprocessing.lnk"
            try {
                if ((-not $CreatePreprocessShortcut) -and
                    (Test-Path -LiteralPath $currentPreprocessShortcut -PathType Leaf) -and
                    (Test-IsOwnedPreprocessShortcut -ShortcutPath $currentPreprocessShortcut)) {
                    Move-LegacyItemToObsolete `
                        -Path $currentPreprocessShortcut `
                        -ExpectedParent $desktop
                }
            } catch {
                Write-Warning "画像前処理のショートカットを安全に退避できないため残します: $_"
            }
            if ($CreatePreprocessShortcut) {
                New-Shortcut -Name "SHINARI-2D Image Preprocessing.lnk" `
                    -TargetPath (Join-Path $Root 'Start_Preprocess.bat') `
                    -Arguments '' `
                    -WorkingDirectory $Root `
                    -Description "SHINARI-2D Image Preprocessing"
            }
        } catch {
            Write-Warning 'デスクトップの保存制限、または既存ショートカットの保護により、ショートカットを作成できませんでした。アプリ本体の準備は完了しています。'
            Write-Host 'SHINARI-2D フォルダの中の Start_SHINARI-2D.bat から起動できます。画像前処理だけを開く場合は Start_Preprocess.bat を使ってください。'
            Write-Host 'The application is ready, but a desktop shortcut could not be created. Open Start_SHINARI-2D.bat in the SHINARI-2D folder; use Start_Preprocess.bat for preprocessing only.'
            Write-Verbose ("Desktop shortcut creation failed: {0}" -f $_.Exception.Message)
        }
    } else {
        Write-Step "[5/6] デスクトップショートカットの作成を省略しています / Skipping desktop shortcuts"
        Write-Host "デスクトップ上の既存ショートカットも変更しません。" -ForegroundColor Gray
    }

    Write-Step "[6/6] Pythonのキャッシュを整理しています / Cleaning Python caches"
    # Environment folders may belong to the user; retain them regardless of age.
    foreach ($cacheName in @('.pytest_cache', '__pycache__')) {
        try { Remove-LegacyRuntimeDir $cacheName } catch {
            Write-Warning "古いキャッシュを安全に削除できないため残します ($cacheName): $_"
        }
    }
    $runtimeTreeNames = @("__pycache__", ".pytest_cache")
    foreach ($baseName in @("src", "tests", "scripts", "presets")) {
        try {
            Remove-LegacyRuntimeTrees -BaseName $baseName -Names $runtimeTreeNames
        } catch {
            Write-Warning "古い実行環境・キャッシュを安全に削除できないため残します ($baseName): $_"
        }
    }

    $userOutputRoot = Get-UserOutputRoot
    Initialize-UserOutputFolders -BasePath $userOutputRoot

    Write-Host ""
    Write-Host "セットアップ / 更新が完了しました。 / Setup / update completed." -ForegroundColor Green
    Write-Host "Python 実行環境はこのフォルダの外に置きます:"
    Write-Host "  $Venv" -ForegroundColor Gray
    Write-Host "保存するファイルの既定のフォルダです。setup.bat を再実行しても中身は変わりません:"
    Write-Host "  $userOutputRoot" -ForegroundColor Gray
    Write-Host ""
    Write-Host "次回更新時は、起動中の SHINARI-2D をすべて閉じ、新しい ZIP を別のフォルダへ展開して、その中の setup.bat を実行してください。"
    Write-Host "新しいフォルダでは、言語、テーマ、解析モード、画像保存先などのアプリの設定が初期値に戻ります。"
    Write-Host "古いフォルダを削除する前に、その User_Analysis_Output の中身を新しい展開先の User_Analysis_Output へ移してください。"
    Write-Host "古いフォルダの中の SHINARI-2D フォルダ（output と presets を含む）にも、実験画像や保存済みプロジェクトなど残したいものが無いか確認し、必要なものはコピーしてください。"
    Write-Host "To update later, close all SHINARI-2D windows, extract the new ZIP into a different folder, and run setup.bat there."
    Write-Host "The new folder starts with default application preferences, such as the language, theme, analysis mode, and image output folder."
    Write-Host "Before deleting the old folder, move the contents of its User_Analysis_Output to User_Analysis_Output in the new folder."
    Write-Host "Also check the SHINARI-2D folder inside the old folder, including its output and presets folders, for images, saved projects, and anything else you want to keep, and copy what you need."

    if (-not $NoLaunch) {
        Write-Host ""
        Start-ApplicationAfterSetup
    }

    Write-GpuSetupCompletion
    Wait-BeforeExit
    exit 0
} catch {
    Write-Host ""
    Write-Host "セットアップに失敗しました。" -ForegroundColor Red
    Write-Host "Setup failed." -ForegroundColor Red
    Write-Host $_.Exception.Message -ForegroundColor Red
    if ($_.InvocationInfo -and $_.InvocationInfo.PositionMessage) {
        # Show the file and line so that a photo of this window is enough
        # for a bug report.
        Write-Host $_.InvocationInfo.PositionMessage -ForegroundColor DarkGray
    }
    Write-Host ""
    Write-Host "上の赤いメッセージを確認してください。アプリ起動中の場合は完全に閉じてから setup.bat を再実行してください。"
    Write-Host "同じエラーが続く場合は、「セットアップに失敗しました。」の下のエラーメッセージとファイル名・行番号を開発者へ送ってください。このウィンドウの写真でも構いません。"
    Write-Host "Check the red message above. If the application is running, close it completely and run setup.bat again."
    Write-Host "If the same error continues, send the error message below 'Setup failed.' with its file name and line number to the developer. A photo of this window is also fine."
    Wait-BeforeExit
    exit 1
}
