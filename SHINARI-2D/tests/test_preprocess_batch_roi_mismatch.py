"""Check pixel-region mismatch guidance for two differently sized image series.

The cases cover Display range measurement and Fixed pattern subtraction when
an area selected for 160 x 120 images exceeds 64 x 48 images. TIFF-only batch
runs check failure classification, dialog guidance, and English command output.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import preprocess_batch as batch_cli  # noqa: E402

from src.gui.preprocess.batch_dialog import BatchThread, batch_failure_message  # noqa: E402
from src.i18n import get_language, set_language, tr  # noqa: E402
from src.preprocess import batch as batch_module  # noqa: E402
from src.preprocess.batch import (  # noqa: E402
    ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE,
    ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE,
    BatchTask,
    run_batch,
)
from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.steps import BCAdjustStep, FixedPatternRemovalStep  # noqa: E402


MEASUREMENT_MESSAGE = (
    "［表示輝度範囲の測定］の範囲が、この系列の画像からはみ出しています。\n"
    "左端・上端・幅・高さをすべて0（画像全体）にするか、同じ大きさの画像の系列だけで実行してください。"
)
FIXED_SPOT_MESSAGE = (
    "［固定パターン除去］の範囲が、この系列の画像からはみ出しています。\n"
    "範囲は画素の位置で決まるため、同じ大きさの画像の系列だけで実行してください。"
)
GENERIC_TEXT = "予期しない問題"
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")

# An area picked on the 160 x 120 series; it does not fit 64 x 48 images.
_AREA = dict(roi_x=10, roi_y=10, roi_width=100, roi_height=80)
CASES = [
    pytest.param(
        lambda: BCAdjustStep(**_AREA), ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE,
        MEASUREMENT_MESSAGE, id="display-range",
    ),
    pytest.param(
        # Width 0 measures from the corner to the edge; the corner itself is
        # outside the smaller images.
        lambda: BCAdjustStep(roi_x=100, roi_y=0), ERROR_MEASUREMENT_ROI_OUTSIDE_IMAGE,
        MEASUREMENT_MESSAGE, id="display-range-corner",
    ),
    pytest.param(
        # Exercise the ROI check in subtract mode.
        lambda: FixedPatternRemovalStep(
            n_sample_frames=4, mode="subtract", baseline_mode="global", **_AREA
        ),
        ERROR_FIXED_PATTERN_ROI_OUTSIDE_IMAGE, FIXED_SPOT_MESSAGE, id="fixed-spot",
    ),
]




@pytest.fixture(autouse=True)
def _restore_process_runtime_settings():
    """Restore settings changed by worker helpers and CLI signal registration."""
    import cv2
    import os
    import signal
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    threads = cv2.getNumThreads()
    interrupt_handler = signal.getsignal(signal.SIGINT)
    try:
        yield
    finally:
        cv2.setNumThreads(threads)
        signal.signal(signal.SIGINT, interrupt_handler)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

def _write_series(folder: Path, name: str, height: int, width: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.tif"
    rng = np.random.default_rng(height)
    tifffile.imwrite(
        str(path),
        rng.uniform(1.0, 8.0, size=(4, height, width)).astype(np.float32),
        photometric="minisblack",
    )
    return path


def _two_sizes(tmp_path: Path) -> tuple[list[BatchTask], Path]:
    source = tmp_path / "in"
    out = tmp_path / "out"
    out.mkdir()
    tasks = [
        BatchTask(name="large", input_path=_write_series(source, "large", 120, 160),
                  output_tiff=out / "large.tif"),
        BatchTask(name="small", input_path=_write_series(source, "small", 48, 64),
                  output_tiff=out / "small.tif"),
    ]
    return tasks, out


@pytest.mark.parametrize(("make_step", "kind", "_message"), CASES)
def test_smaller_series_fails_with_a_kind_that_names_the_step(
    tmp_path, make_step, kind, _message,
):
    tasks, out = _two_sizes(tmp_path)
    pipeline = ProcessingPipeline(steps=[make_step()])
    large, small = run_batch(pipeline, tasks)

    assert large.status == "ok"
    assert (out / "large.tif").is_file()
    assert small.status == "failed"
    assert small.error_kind == kind
    assert "extends beyond the image" in small.message
    assert not (out / "small.tif").exists()

    # The parallel worker helper returns the same error kind when called directly.
    task = tasks[1]
    as_dict = batch_module._run_one_task_in_subprocess(
        pipeline.to_json(),
        {"name": task.name, "input_path": str(task.input_path),
         "output_tiff": str(task.output_tiff), "output_avi": None,
         "output_tiff_folder": None, "ref_slice": None},
        False, 30.0, 1,
    )
    assert as_dict["status"] == "failed"
    assert as_dict["error_kind"] == kind


def test_whole_image_area_fits_both_series(tmp_path):
    # The default of a newly added Display range step (all values 0).
    tasks, _out = _two_sizes(tmp_path)
    results = run_batch(ProcessingPipeline(steps=[BCAdjustStep()]), tasks)
    assert [result.status for result in results] == ["ok", "ok"]
    assert all(result.error_kind is None for result in results)


@pytest.mark.parametrize(("make_step", "kind", "message"), CASES)
def test_dialog_log_names_the_step_and_the_next_action(
    app, tmp_path, make_step, kind, message,
):
    tasks, _out = _two_sizes(tmp_path)
    thread = BatchThread(
        ProcessingPipeline(steps=[make_step()]), tasks,
        overwrite=False, fps=30.0, log_path=None,
    )
    lines: list[str] = []
    thread.log_message.connect(lines.append, Qt.DirectConnection)
    thread.run()

    [failed_line] = [line for line in lines if line.startswith("small:")]
    assert message in failed_line
    assert GENERIC_TEXT not in failed_line
    assert all("RoiOutsideImageError" not in line for line in lines)
    assert batch_failure_message(kind) == message


def test_area_guidance_is_translated():
    previous = get_language()
    try:
        set_language("en")
        assert tr(MEASUREMENT_MESSAGE) == (
            "The “Display range” area extends beyond the images of this series.\n"
            "Set Left X, Top Y, Width, and Height all to 0 (whole image), "
            "or run only series with images of the same size."
        )
        assert tr(FIXED_SPOT_MESSAGE) == (
            "The “Fixed-pattern removal” area extends beyond the images of this series.\n"
            "The area is set in pixel positions, so run only series with images of the same size."
        )
        # The guidance quotes the step titles shown in the processing window.
        assert tr("表示輝度範囲の測定") == "Display range"
        assert tr("固定パターン除去") == "Fixed-pattern removal"
    finally:
        set_language(previous)


@pytest.mark.parametrize(
    ("make_step", "sentence"),
    [
        pytest.param(
            lambda: BCAdjustStep(**_AREA),
            "The Display range area extends beyond the images of this series.",
            id="display-range",
        ),
        pytest.param(
            lambda: FixedPatternRemovalStep(
                n_sample_frames=4, mode="subtract", baseline_mode="global", **_AREA
            ),
            "The Fixed pattern area extends beyond the images of this series.",
            id="fixed-pattern",
        ),
    ],
)
def test_command_explains_the_mismatch_in_english(tmp_path, capsys, make_step, sentence):
    tasks, _out = _two_sizes(tmp_path)
    preset = tmp_path / "pipeline.json"
    preset.write_text(
        ProcessingPipeline(steps=[make_step()]).to_json(), encoding="utf-8"
    )
    processed = tmp_path / "processed"
    code = batch_cli.main([
        "--preset", str(preset),
        "--inputs", str(tasks[0].input_path), str(tasks[1].input_path),
        "--output-dir", str(processed), "--no-avi",
    ])
    out = capsys.readouterr().out

    assert code == 1
    assert sentence in out
    assert "failed=1" in out
    # User-supplied paths may contain Japanese; check only fixed CLI prose.
    guidance = out.replace(str(preset), "").replace(str(processed), "")
    for task in tasks:
        guidance = guidance.replace(str(task.input_path), "")
    assert JAPANESE.search(guidance) is None
