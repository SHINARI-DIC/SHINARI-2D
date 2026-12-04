"""Regression tests for incompatible settings in batch preprocessing.

Cases cover an out-of-range reference image number, a background image with
different dimensions, and a missing background image. Tests check error kinds,
localized dialog guidance, English command-line error messages, and the
reference image override for the generated image series.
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
    ERROR_BACKGROUND_IMAGE_MISSING,
    ERROR_BACKGROUND_SIZE_MISMATCH,
    ERROR_REFERENCE_IMAGE_OUT_OF_RANGE,
    BatchTask,
    run_batch,
)
from src.preprocess.pipeline import ProcessingPipeline  # noqa: E402
from src.preprocess.steps import (  # noqa: E402
    BackgroundImageMissingError,
    BackgroundSizeMismatchError,
    BCAdjustStep,
    I0CorrectionStep,
    ReferenceImageOutOfRangeError,
)


REFERENCE_MESSAGE = (
    "［表示輝度範囲の測定］の［基準画像番号］が、この系列の画像の枚数以上です。\n"
    "基準画像番号を0にするか、すべての系列にある番号にしてください。"
)
BACKGROUND_SIZE_MESSAGE = (
    "［I0 補正］または［光学濃度（OD）］の背景画像の大きさが、この系列の画像と違います。\n"
    "背景画像と同じ大きさの画像の系列だけで実行してください。"
)
BACKGROUND_MISSING_MESSAGE = (
    "［I0 補正］の背景画像が見つかりません。\n"
    "［背景画像］でファイルを選び直してから実行してください。"
)
# The batch result names both steps that read a background (I0 and OD).
BATCH_BACKGROUND_MISSING_MESSAGE = (
    "［I0 補正］または［光学濃度（OD）］の背景画像・フォルダが見つかりません。\n"
    "背景設定でファイルまたはフォルダを選び直してから実行してください。"
)
GENERIC_TEXT = "予期しない問題"
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")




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

def _write_series(folder: Path, name: str, frames: int, height: int, width: int) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.tif"
    rng = np.random.default_rng(frames * 1000 + height)
    tifffile.imwrite(
        str(path),
        rng.uniform(1.0, 8.0, size=(frames, height, width)).astype(np.float32),
        photometric="minisblack",
    )
    return path


def _background(folder: Path, height: int = 48, width: int = 64) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "background.tif"
    tifffile.imwrite(
        str(path), np.full((height, width), 4.0, dtype=np.float32),
        photometric="minisblack",
    )
    return path


def _tasks(tmp_path: Path, shapes: dict[str, tuple[int, int, int]]) -> list[BatchTask]:
    source = tmp_path / "in"
    out = tmp_path / "out"
    out.mkdir()
    return [
        BatchTask(
            name=name, input_path=_write_series(source, name, *shape),
            output_tiff=out / f"{name}.tif",
        )
        for name, shape in shapes.items()
    ]


def _long_and_short(tmp_path: Path) -> list[BatchTask]:
    # 8 and 3 images of the same size; reference image 5 exists only in "long".
    return _tasks(tmp_path, {"long": (8, 24, 32), "short": (3, 24, 32)})


def _two_sizes(tmp_path: Path) -> list[BatchTask]:
    # The background is 48 x 64; "small" has 24 x 32 images.
    return _tasks(tmp_path, {"large": (4, 48, 64), "small": (4, 24, 32)})


def _reference_pipeline(_tmp_path: Path) -> ProcessingPipeline:
    return ProcessingPipeline(steps=[BCAdjustStep(ref_slice=5)])


def _background_pipeline(tmp_path: Path) -> ProcessingPipeline:
    # Without a Display range step, the size check happens while writing.
    return ProcessingPipeline(
        steps=[I0CorrectionStep(bg_path=str(_background(tmp_path / "bg")))]
    )


def _background_and_range_pipeline(tmp_path: Path) -> ProcessingPipeline:
    # With a Display range step, the same check happens while measuring it.
    return ProcessingPipeline(steps=[
        I0CorrectionStep(bg_path=str(_background(tmp_path / "bg"))),
        BCAdjustStep(),
    ])


# (pipeline factory, tasks factory, name of the series that fits, error_kind,
#  GUI message, exception class)
MISMATCH_CASES = [
    pytest.param(
        _reference_pipeline, _long_and_short, "long", ERROR_REFERENCE_IMAGE_OUT_OF_RANGE,
        REFERENCE_MESSAGE, ReferenceImageOutOfRangeError, id="reference-image",
    ),
    pytest.param(
        _background_pipeline, _two_sizes, "large", ERROR_BACKGROUND_SIZE_MISMATCH,
        BACKGROUND_SIZE_MESSAGE, BackgroundSizeMismatchError, id="background-size",
    ),
    pytest.param(
        _background_and_range_pipeline, _two_sizes, "large",
        ERROR_BACKGROUND_SIZE_MISMATCH, BACKGROUND_SIZE_MESSAGE,
        BackgroundSizeMismatchError, id="background-size-with-display-range",
    ),
]


@pytest.mark.parametrize(
    ("make_pipeline", "make_tasks", "fits", "kind", "_message", "error_class"),
    MISMATCH_CASES,
)
def test_series_that_does_not_fit_fails_with_a_kind_that_names_the_step(
    tmp_path, make_pipeline, make_tasks, fits, kind, _message, error_class,
):
    tasks = make_tasks(tmp_path)
    pipeline = make_pipeline(tmp_path)
    results = {result.task.name: result for result in run_batch(pipeline, tasks)}

    [fitting] = [task for task in tasks if task.name == fits]
    [misfit] = [task for task in tasks if task.name != fits]
    assert results[fits].status == "ok"
    assert Path(fitting.output_tiff).is_file()
    failed = results[misfit.name]
    assert failed.status == "failed"
    assert failed.error_kind == kind
    assert not Path(misfit.output_tiff).exists()
    # Existing callers that catch ValueError keep working.
    assert issubclass(error_class, ValueError)

    # Call the parallel worker directly to check its returned error kind.
    as_dict = batch_module._run_one_task_in_subprocess(
        pipeline.to_json(),
        {"name": misfit.name, "input_path": str(misfit.input_path),
         "output_tiff": str(misfit.output_tiff), "output_avi": None,
         "output_tiff_folder": None, "ref_slice": None},
        False, 30.0, 1,
    )
    assert as_dict["status"] == "failed"
    assert as_dict["error_kind"] == kind


def test_missing_background_fails_every_series_with_its_own_kind(tmp_path):
    tasks = _two_sizes(tmp_path)
    pipeline = ProcessingPipeline(
        steps=[I0CorrectionStep(bg_path=str(tmp_path / "moved" / "background.tif"))]
    )
    results = run_batch(pipeline, tasks)
    assert [result.status for result in results] == ["failed", "failed"]
    assert all(result.error_kind == ERROR_BACKGROUND_IMAGE_MISSING for result in results)
    # Still a FileNotFoundError, so the single window keeps its file message.
    assert issubclass(BackgroundImageMissingError, FileNotFoundError)


def test_reference_image_zero_fits_every_series(tmp_path):
    tasks = _long_and_short(tmp_path)
    results = run_batch(ProcessingPipeline(steps=[BCAdjustStep(ref_slice=0)]), tasks)
    assert [result.status for result in results] == ["ok", "ok"]
    assert all(result.error_kind is None for result in results)


def test_reference_image_number_is_checked_where_it_is_used():
    frames = np.ones((3, 8, 8), dtype=np.float32)
    # Full-stack application of the step uses the same exception.
    with pytest.raises(ReferenceImageOutOfRangeError) as caught:
        BCAdjustStep(ref_slice=3).apply(frames, {})
    assert (caught.value.ref_slice, caught.value.n_frames) == (3, 3)
    # A negative number cannot come from the window and stays a plain error.
    with pytest.raises(ValueError) as negative:
        BCAdjustStep(ref_slice=-1).apply(frames, {})
    assert not isinstance(negative.value, ReferenceImageOutOfRangeError)


@pytest.mark.parametrize(
    ("make_pipeline", "make_tasks", "fits", "kind", "message", "_error_class"),
    MISMATCH_CASES,
)
def test_dialog_log_names_the_step_and_the_next_action(
    app, tmp_path, make_pipeline, make_tasks, fits, kind, message, _error_class,
):
    tasks = make_tasks(tmp_path)
    thread = BatchThread(
        make_pipeline(tmp_path), tasks, overwrite=False, fps=30.0, log_path=None,
    )
    lines: list[str] = []
    thread.log_message.connect(lines.append, Qt.DirectConnection)
    thread.run()

    [misfit] = [task.name for task in tasks if task.name != fits]
    [failed_line] = [line for line in lines if line.startswith(f"{misfit}:")]
    assert message in failed_line
    assert GENERIC_TEXT not in failed_line
    assert all("Error" not in line and "out of range" not in line for line in lines)
    assert batch_failure_message(kind) == message


def test_dialog_explains_a_missing_background(app, tmp_path):
    thread = BatchThread(
        ProcessingPipeline(
            steps=[I0CorrectionStep(bg_path=str(tmp_path / "moved" / "background.tif"))]
        ),
        _two_sizes(tmp_path), overwrite=False, fps=30.0, log_path=None,
    )
    lines: list[str] = []
    thread.log_message.connect(lines.append, Qt.DirectConnection)
    thread.run()

    failed_lines = [line for line in lines if line.startswith(("large:", "small:"))]
    assert len(failed_lines) == 2
    assert all(BATCH_BACKGROUND_MISSING_MESSAGE in line for line in failed_lines)
    assert all(GENERIC_TEXT not in line for line in failed_lines)
    assert batch_failure_message(ERROR_BACKGROUND_IMAGE_MISSING) == BATCH_BACKGROUND_MISSING_MESSAGE


def test_guidance_is_translated_with_the_window_labels():
    previous = get_language()
    try:
        set_language("en")
        assert tr(REFERENCE_MESSAGE) == (
            "The “Image index” in “Display range” is equal to or larger "
            "than the number of images in this series.\n"
            "Set it to 0 or to a number that every series has."
        )
        assert tr(BACKGROUND_SIZE_MESSAGE) == (
            "The background image of “Flat-field correction (I/I0)” or “Optical density (OD)” "
            "differs in size from the images of this series.\n"
            "Run only series whose images match the background size."
        )
        assert tr(BACKGROUND_MISSING_MESSAGE) == (
            "The flat-field image for “Flat-field correction (I/I0)” was not found.\n"
            "Select the file again in “Flat-field image (I0)” before running."
        )
        # The guidance quotes the titles and labels of the processing window.
        assert tr("表示輝度範囲の測定") == "Display range"
        assert tr("基準画像番号:") == "Image index:"
        assert tr("I0 補正") == "Flat-field correction (I/I0)"
        assert tr("背景画像:") == "Flat-field image (I0):"
    finally:
        set_language(previous)


def _run_command(tmp_path: Path, pipeline: ProcessingPipeline, tasks, capsys):
    preset = tmp_path / "pipeline.json"
    preset.write_text(pipeline.to_json(), encoding="utf-8")
    code = batch_cli.main([
        "--preset", str(preset),
        "--inputs", *[str(task.input_path) for task in tasks],
        "--output-dir", str(tmp_path / "processed"), "--no-avi",
    ])
    return code, capsys.readouterr().out


@pytest.mark.parametrize(
    ("make_pipeline", "make_tasks", "expected", "failures"),
    [
        pytest.param(
            _reference_pipeline, _long_and_short,
            "The reference image number of the Display range step is equal to or "
            "larger than the number of images in this series.", 1,
            id="reference-image",
        ),
        pytest.param(
            _background_pipeline, _two_sizes,
            "The I0 correction background image differs in size from the images "
            "of this series.", 1,
            id="background-size",
        ),
        pytest.param(
            lambda tmp: ProcessingPipeline(steps=[
                I0CorrectionStep(bg_path=str(tmp / "moved" / "background.tif"))
            ]),
            _two_sizes,
            "The I0 correction background image was not found.", 2,
            id="background-missing",
        ),
    ],
)
def test_command_explains_the_setting_in_english(
    tmp_path, capsys, make_pipeline, make_tasks, expected, failures,
):
    tasks = make_tasks(tmp_path)
    code, out = _run_command(tmp_path, make_pipeline(tmp_path), tasks, capsys)

    assert code == 1
    assert out.count(expected) == failures
    assert f"failed={failures}" in out
    # Restrict language checks to fixed prose; supplied paths retain user characters.
    guidance = out.replace(str(tmp_path), "")
    assert JAPANESE.search(guidance) is None


def test_command_ref_slice_option_can_fix_the_reference_image(tmp_path, capsys):
    tasks = _long_and_short(tmp_path)
    preset = tmp_path / "pipeline.json"
    preset.write_text(_reference_pipeline(tmp_path).to_json(), encoding="utf-8")
    code = batch_cli.main([
        "--preset", str(preset),
        "--inputs", *[str(task.input_path) for task in tasks],
        "--output-dir", str(tmp_path / "processed"), "--no-avi", "--ref-slice", "0",
    ])
    out = capsys.readouterr().out
    assert code == 0
    assert "failed=0" in out
