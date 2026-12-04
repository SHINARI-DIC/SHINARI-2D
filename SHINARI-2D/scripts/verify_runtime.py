"""Check the installed SHINARI-2D runtime and bundled sample.

Check Python and direct package versions, initialize Qt, run the
template matching with parabola and IC-GN refinement on a translated
synthetic image pair, and read the bundled project.
These checks cover installation and basic operation on this machine; they do
not validate every feature or establish accuracy on other images.

setup.ps1 runs this check after installation and may rebuild the environment
before retrying a failed check.
"""

from __future__ import annotations

import importlib.metadata
import sys
import subprocess
import traceback
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


VALIDATED_DISTRIBUTIONS = {
    "numpy": "2.4.1",
    "scipy": "1.17.0",
    "opencv-python": "4.13.0.92",
    "PySide6": "6.11.0",
    "matplotlib": "3.10.8",
    "tifffile": "2026.3.3",
    "imagecodecs": "2026.5.10",
    "psutil": "7.2.1",
    "threadpoolctl": "3.6.0",
}


def verify_python_and_distributions() -> None:
    """Require 64-bit Python 3.14 and the listed direct package versions."""
    if sys.version_info[:2] != (3, 14):
        raise RuntimeError(
            "Python 3.14 is required; found "
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        )
    if sys.maxsize <= 2**32:
        raise RuntimeError("64-bit Python is required")

    mismatches: list[str] = []
    for name, expected in VALIDATED_DISTRIBUTIONS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            mismatches.append(f"{name}: missing (expected {expected})")
            continue
        if actual != expected:
            mismatches.append(f"{name}: {actual} (expected {expected})")
    if mismatches:
        raise RuntimeError("dependency lock mismatch: " + "; ".join(mismatches))


def translated_installation_images():
    """Return the setup fixture and its known translation (+4, +3 pixels)."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(42)
    reference = (rng.random((160, 160)) * 255).astype(np.uint8)
    matrix = np.float32([[1, 0, 4], [0, 1, 3]])
    target = cv2.warpAffine(
        reference,
        matrix,
        (reference.shape[1], reference.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return reference, target


def gpu_installation_images(shifts, size: int = 256, seed: int = 20261119):
    """Return the GPU setup fixture: a float32 reference and one image per shift.

    The reference is a periodic, band-limited speckle pattern made in Fourier
    space from white noise with a fixed seed: a Gaussian envelope (speckles of
    about 4 px) cut off at 0.4 cycles per pixel, so the Nyquist terms are zero
    and every shift stays real. Each image moves the same periodic field by
    the exact Fourier phase shift (u, v) in pixels: the image's value at
    (x + u, y + v) is the reference value at (x, y), so u is +x and v is +y.
    Values lie near 0.1-0.9. The CPU check (verify_dic_backends) does not use it.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    radius2 = fx * fx + fy * fy
    sigma = 1.2
    envelope = np.exp(-2.0 * (np.pi * sigma) ** 2 * radius2)
    envelope[radius2 > 0.4 ** 2] = 0.0
    envelope[0, 0] = 0.0
    spectrum = np.fft.fft2(rng.standard_normal((size, size))) * envelope
    field = np.fft.ifft2(spectrum).real
    scale = 0.8 / float(field.max() - field.min())
    offset = 0.1 - scale * float(field.min())

    def image(spectrum_values):
        values = np.fft.ifft2(spectrum_values).real
        return (scale * values + offset).astype(np.float32)

    shifted = [
        image(spectrum * np.exp(-2j * np.pi * (fx * float(u) + fy * float(v))))
        for u, v in shifts
    ]
    return image(spectrum), shifted


def verify_dic_backends() -> None:
    """Check median displacement for a (4, 3) pixel synthetic translation.

    After omitting NaN values, each median component must differ from the
    prescribed displacement by less than 0.75 pixels. This installation
    tolerance is not a general accuracy specification.
    """
    import numpy as np
    import PySide6  # noqa: F401 - verifies the GUI binding can load
    import src.preprocess  # noqa: F401 - verifies the preprocessing package
    from src.core.dic_engine import DICEngine, DICParameters

    reference, target = translated_installation_images()
    for subpixel in ("parabola", "icgn"):
        engine = DICEngine(
            DICParameters(
                method="TplMatch",
                subpixel_method=subpixel,
                icgn_interp="bspline5",
                subset_size=21,
                step_size=20,
                search_range=12,
                n_workers=1,
            )
        )
        try:
            engine.set_reference_image(reference)
            result = engine.process_frame(target)
        finally:
            engine.close()
        median_u = float(np.nanmedian(result.u))
        median_v = float(np.nanmedian(result.v))
        if not (abs(median_u - 4.0) < 0.75 and abs(median_v - 3.0) < 0.75):
            raise RuntimeError(
                f"TplMatch/{subpixel} displacement check failed: "
                f"measured ({median_u:.3f}, {median_v:.3f}), expected (4, 3)"
            )


def verify_gui_startup(timeout: float = 120.0) -> None:
    """Initialize Qt and its platform plugin in a child process."""
    import os

    env = os.environ.copy()
    for name in ("PYTHONHOME", "PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH"):
        env.pop(name, None)
    process = subprocess.Popen(
        [sys.executable, "-B", str(REPO_ROOT / "scripts/check_startup.py"), "--gui-only"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        if os.name == "nt":
            try:
                subprocess.run(
                    [str(Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"), "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True, timeout=5,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        if process.poll() is None:
            process.kill()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise RuntimeError("GUI startup check timed out") from exc
    if process.returncode:
        stage = "Runtime components are missing" if process.returncode == 20 else "GUI startup check failed"
        raise RuntimeError(f"{stage} (exit_code={process.returncode}): " + stdout + stderr)


def verify_bundled_sample() -> None:
    """Read the bundled project, restore its settings, and check image count."""

    from src.core.io_handler import ImageLoader, ProjectFile
    from src.gui.batch_panel import dic_parameters_from_preset

    project_path = REPO_ROOT / "samples" / "SHINARI-Logo-2D.dicproj"
    source_path = REPO_ROOT / "samples" / "SHINARI-Logo-2D.tif"
    if not project_path.is_file() or not source_path.is_file():
        raise RuntimeError("bundled first-run sample is missing")

    project = ProjectFile.load(str(project_path))
    params = dic_parameters_from_preset(
        project.preset,
        include_research_features=True,
    )
    if params.strain_source != "grid":
        raise RuntimeError(
            "bundled sample restored an unexpected strain source: "
            f"{params.strain_source}"
        )
    if len(project.results) != 10:
        raise RuntimeError(
            "bundled sample result count mismatch: "
            f"{len(project.results)} (expected 10)"
        )
    if Path(project.source_path).name != source_path.name:
        raise RuntimeError(
            "bundled sample source reference mismatch: "
            f"{project.source_path}"
        )

    loader = ImageLoader(str(source_path))
    try:
        frame_count = loader.total_frames()
    finally:
        loader.close()
    if frame_count != 11:
        raise RuntimeError(
            f"bundled sample source has {frame_count} frames (expected 11)"
        )


def main() -> int:
    print(
        "SHINARI-2D: 必要なパッケージの版、画面表示に必要な部品、"
        "既知の移動を与えた画像2枚での計算、同梱サンプルを確認しています..."
    )
    try:
        verify_python_and_distributions()
        verify_gui_startup()
        verify_dic_backends()
        verify_bundled_sample()
    except Exception as exc:
        print(f"[ERROR] SHINARI-2D runtime verification failed: {exc}")
        traceback.print_exc()
        return 1
    versions = ", ".join(
        f"{name}={version}" for name, version in VALIDATED_DISTRIBUTIONS.items()
    )
    print(f"[OK] runtime versions: Python {sys.version_info.major}.{sys.version_info.minor}; {versions}")
    print("[OK] 既知の移動を与えた画像2枚で、ZNCCの放物線・IC-GN計算を確認しました")
    print("[OK] 画面表示に必要な部品の初期化を確認しました")
    print("[OK] 同梱サンプルの設定と画像を読み込めました")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
