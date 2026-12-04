"""Translate exceptions into recovery guidance for GUI messages.

Generic messages omit raw exception details. ImagingUserError can carry
preformatted guidance, which is returned unchanged. Callers log technical
details separately and keep supplied guidance free of paths and error codes.
"""

from __future__ import annotations

import errno
import json
import sys
import zipfile
from typing import Final, Optional

from src.i18n import tr


OPEN_DATA: Final = "open_data"
LOAD_SETTINGS: Final = "load_settings"
SAVE_FILE: Final = "save_file"
ANALYSIS: Final = "analysis"
EXPORT: Final = "export"
PREVIEW: Final = "preview"
OPEN_FOLDER: Final = "open_folder"
GENERAL: Final = "general"
STARTUP: Final = "startup"


def _input_error_class(class_name: str) -> Optional[type]:
    """Return an already loaded class of ``src.core.input_errors``, or None.

    Importing that module here would first run ``src/core/__init__.py``, which
    loads NumPy, OpenCV and tifffile. ``src.main`` imports this module before
    it shows the startup splash, so the lookup uses ``sys.modules`` instead.
    An instance of the class can exist only after its module was imported.
    """

    return getattr(sys.modules.get("src.core.input_errors"), class_name, None)


def _image_processing_error(
    error: BaseException, class_name: str,
) -> Optional[BaseException]:
    """Find a processing exception in the error's cause/context chain.

    ``class_name`` names an exception of ``src.preprocess.steps.base``.
    """

    # Use an already loaded exception class without importing processing steps.
    base = sys.modules.get("src.preprocess.steps.base")
    error_class = getattr(base, class_name, None)
    if error_class is None:
        return None
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, error_class):
            return current
        current = current.__cause__ or current.__context__
    return None


def _roi_outside_image_step(error: BaseException) -> Optional[str]:
    """Return the step name from a chained RoiOutsideImageError, if present."""

    found = _image_processing_error(error, "RoiOutsideImageError")
    if found is None:
        return None
    return str(getattr(found, "step_name", "") or "")


def roi_outside_image_message(error: BaseException) -> Optional[str]:
    """Return guidance for a recognized processing region outside the image.

    Messages address one input; image-processing batch results use separate
    wording for several series. Unrecognized failures return None.
    """

    step = _roi_outside_image_step(error)
    if step == "bc_adjust":
        return tr(
            "［表示輝度範囲の測定］の範囲が、入力の画像からはみ出しています。\n"
            "左端・上端・幅・高さをすべて0（画像全体）にするか、画像処理画面で範囲を選び直してください。"
        )
    if step == "fixed_pattern_removal":
        return tr(
            "［固定パターン除去］の範囲が、入力の画像からはみ出しています。\n"
            "画像処理画面の［補正範囲を選択］で範囲を選び直すか、この工程を無効にしてください。"
        )
    return None


def background_image_message(error: BaseException) -> Optional[str]:
    """Return guidance for a missing, invalid, or mismatched background image.

    The message addresses one input; unrelated failures return None.
    """

    invalid = _image_processing_error(error, "InvalidBackgroundPixelsError")
    if invalid is not None:
        count = int(getattr(invalid, "invalid_count", 0))
        coords = getattr(invalid, "sample_coords", ()) or ()
        sample = ", ".join(f"({x}, {y})" for x, y in coords[:5]) or "-"
        return tr(
            "［光学濃度（OD）］の背景に0以下または無効な値の画素が{count}個あります（例: {coords}）。\n"
            "すべて正の検出器カウントを持つ背景ファイル・フォルダを選び直してください。"
        ).format(count=count, coords=sample)
    mismatch = _image_processing_error(error, "BackgroundSizeMismatchError")
    if mismatch is not None:
        if getattr(mismatch, "step_name", "i0_correction") == "optical_density":
            return tr(
                "［光学濃度（OD）］の背景画像の大きさが、入力の画像と違います。\n"
                "入力と同じ大きさの背景ファイル・フォルダを選び直してください。"
            )
        return tr(
            "［I0 補正］の背景画像の大きさが、入力の画像と違います。\n"
            "入力と同じ大きさの背景画像を［背景画像］で選び直してください。"
        )
    missing = _image_processing_error(error, "BackgroundImageMissingError")
    if missing is not None:
        if getattr(missing, "step_name", "i0_correction") == "optical_density":
            if getattr(missing, "unspecified", False):
                return tr(
                    "［光学濃度（OD）］の背景が未指定です。\n"
                    "［背景パス:］で背景の画像かフォルダを選んでください。"
                )
            return tr(
                "［光学濃度（OD）］の背景ファイルまたはフォルダが見つかりません。\n"
                "［背景パス:］で選び直してから実行してください。"
            )
        return tr(
            "［I0 補正］の背景画像が見つかりません。\n"
            "［背景画像］でファイルを選び直してから実行してください。"
        )
    out_of_range = _image_processing_error(error, "BackgroundRangeError")
    if out_of_range is not None:
        return tr(
            "［光学濃度（OD）］の背景フォルダは{total}枚ですが、設定の範囲は{start}〜{end}です。\n"
            "［開始番号:］［終了番号:］をフォルダの枚数に合わせてください。"
        ).format(
            total=int(getattr(out_of_range, "total", 0)),
            start=int(getattr(out_of_range, "start", 0)),
            end=_range_end_text(getattr(out_of_range, "end", 0)),
        )
    return None


def _range_end_text(end) -> str:
    """Show a 1-based range end; 0 means the last image or frame."""
    value = int(end or 0)
    return tr("末尾") if value == 0 else str(value)


def frame_range_message(start, end, total) -> str:
    """Return guidance for a 1-based export range that does not fit the input."""
    return tr(
        "書出し範囲 {start}〜{end} が、入力の枚数（{total}枚）に合いません。\n"
        "開始は1以上、終了は{total}以下（0は末尾）にしてください。"
    ).format(start=int(start), end=_range_end_text(end), total=int(total))


def frame_range_error_message(error: BaseException) -> Optional[str]:
    """Return guidance for a chained FrameRangeError, or None."""
    found = _image_processing_error(error, "FrameRangeError")
    if found is None:
        return None
    return frame_range_message(
        getattr(found, "start", 0), getattr(found, "end", 0), getattr(found, "total", 0)
    )


# Reason codes of src.preprocess.integer_output.IntegerOutputUnavailableError.
INTEGER_OUTPUT_OTHER_STEP: Final = "other_step"
INTEGER_OUTPUT_MULTIPLE_I0: Final = "multiple_i0"
INTEGER_OUTPUT_INPUT_TYPE: Final = "input_type"
INTEGER_OUTPUT_BACKGROUND_TOO_LARGE: Final = "background_too_large"
INTEGER_OUTPUT_BACKGROUND_NO_POSITIVE: Final = "background_no_positive"


def _step_title(step_name: str) -> str:
    """Return the image-processing step title shown in the step settings."""

    titles = {
        "i0_correction": tr("I0 補正"),
        "optical_density": tr("光学濃度（OD）"),
        "log_transform": tr("対数変換"),
        "outlier_removal": tr("外れ値除去"),
        "temporal_spike_removal": tr("時間方向外れ値除去"),
        "temporal_average": tr("時間方向平均"),
        "spatial_self_background": tr("ガウシアンブラー減算"),
        "gaussian_blur": tr("ガウシアンブラー"),
        "bc_adjust": tr("表示輝度範囲の測定"),
        "fixed_pattern_removal": tr("固定パターン除去"),
        "clahe": tr("局所コントラスト調整"),
        "fixed_uint16_encoding": tr("固定スケール16 bit OD保存"),
    }
    return titles.get(step_name, step_name)


def _format_background_max(value: Optional[float]) -> str:
    if value is None:
        return "?"
    number = float(value)
    return str(int(number)) if number.is_integer() else f"{number:.2f}"


def integer_output_message(
    reason: str,
    *,
    step_name: str = "",
    background_max: Optional[float] = None,
) -> Optional[str]:
    """Return guidance for an unusable ［16 bit整数で保存］ option, or None.

    ``reason`` is a reason code of IntegerOutputUnavailableError; ``step_name``
    is the registry name of the step that cannot be combined with it.
    """

    if reason == INTEGER_OUTPUT_OTHER_STEP:
        return tr(
            "［16 bit整数で保存］は、［{step}］と一緒には使えません。\n"
            "［{step}］を無効にするか、［I0 補正］の［16 bit整数で保存］をOFFにしてください。"
        ).format(step=_step_title(step_name))
    if reason == INTEGER_OUTPUT_MULTIPLE_I0:
        return tr(
            "［16 bit整数で保存］は、有効な［I0 補正］が 1 つのときだけ使えます。\n"
            "［I0 補正］を 1 つにするか、［16 bit整数で保存］をOFFにしてください。"
        )
    if reason == INTEGER_OUTPUT_INPUT_TYPE:
        return tr(
            "［16 bit整数で保存］は、入力がグレースケールの整数の画像のときだけ使えます。\n"
            "［I0 補正］の［16 bit整数で保存］をOFFにしてください。"
        )
    if reason == INTEGER_OUTPUT_BACKGROUND_TOO_LARGE:
        return tr(
            "背景画像の最大値（{max}）が大きく、16 bit整数では比を保存できません。\n"
            "［I0 補正］の［16 bit整数で保存］をOFFにしてください。"
        ).format(max=_format_background_max(background_max))
    if reason == INTEGER_OUTPUT_BACKGROUND_NO_POSITIVE:
        return tr(
            "［16 bit整数で保存］は、背景画像に正の値が無いと使えません。\n"
            "［I0 補正］の背景画像を確認してください。"
        )
    return None


def integer_output_error_message(error: BaseException) -> Optional[str]:
    """Return guidance for a chained IntegerOutputUnavailableError, or None."""

    module = sys.modules.get("src.preprocess.integer_output")
    error_class = getattr(module, "IntegerOutputUnavailableError", None)
    if error_class is None:
        return None
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, error_class):
            return integer_output_message(
                getattr(current, "reason", ""),
                step_name=getattr(current, "step_name", ""),
                background_max=getattr(current, "background_max", None),
            )
        current = current.__cause__ or current.__context__
    return None


def integer_output_failure_message(error_kind: Optional[str], pipeline=None) -> Optional[str]:
    """Return guidance for an image-processing batch result's integer-output failure.

    ``error_kind`` is a ``BatchResult.error_kind``; other kinds return None.
    The step name and background maximum are not part of the result, so they
    are taken again from ``pipeline`` (the settings the batch ran with).
    """

    prefix = "integer_output_"
    if not error_kind or not error_kind.startswith(prefix):
        return None
    reason = error_kind[len(prefix):]
    step_name = ""
    background_max: Optional[float] = None
    steps = list(getattr(pipeline, "steps", []) or [])
    if reason == INTEGER_OUTPUT_OTHER_STEP:
        step_name = next(
            (step.name for step in steps
             if step.enabled and step.name not in ("i0_correction", "bc_adjust")),
            "",
        )
    elif reason == INTEGER_OUTPUT_BACKGROUND_TOO_LARGE:
        for step in steps:
            if step.enabled and step.name == "i0_correction":
                try:
                    background_max = float(step.background_max())
                except Exception:
                    background_max = None
                break
    return integer_output_message(
        reason, step_name=step_name, background_max=background_max,
    )


def fixed_uint16_error_message(error: BaseException) -> Optional[str]:
    """Return two-line Japanese guidance for fixed 16-bit OD errors, or None."""
    range_err = _image_processing_error(error, "FixedUint16RangeError")
    if range_err is not None:
        if getattr(range_err, "reason", "") == "nonfinite":
            return tr(
                "［固定スケール16 bit OD保存］に無効な値（NaN・無限大）が含まれました。\n"
                "入力画像と［光学濃度（OD）］の背景設定を確認してください。"
            )
        return tr(
            "［固定スケール16 bit OD保存］の量子化値が 0〜65535 の範囲を超えました。\n"
            "背景画像の範囲または倍率・オフセット設定を確認してください。"
        )
    combo_err = _image_processing_error(error, "FixedUint16CombinationError")
    if combo_err is not None:
        reason = getattr(combo_err, "reason", "")
        step = getattr(combo_err, "conflict_step_name", "") or getattr(combo_err, "step_name", "")
        if reason == "conflict_i0_uint16":
            return tr(
                "［固定スケール16 bit OD保存］は、［I0 補正］の［16 bit整数で保存］と併用できません。\n"
                "どちらか一方を無効にしてから実行してください。"
            )
        if reason == "other_step_after":
            return tr(
                "［固定スケール16 bit OD保存］の後ろに［{step}］は置けません。\n"
                "［{step}］を削除し、［追加:］から足し直してください（保存の前に入ります）。"
            ).format(step=_step_title(step))
        if reason == "multiple_fixed":
            return tr(
                "［固定スケール16 bit OD保存］は 1 つのパイプラインに 1 つだけ有効にできます。\n"
                "重複しているステップを削除または無効にしてください。"
            )
        if reason == "imagecodecs_unavailable":
            return tr(
                "TIFF圧縮（{mode}）に必要な部品（imagecodecs）を読み込めませんでした。\n"
                "［TIFF圧縮:］を［非圧縮］にするか、アプリを閉じて setup.bat で環境を修復してください。"
            ).format(mode=_compression_title(step or "deflate_pred2"))
    return None


def _compression_title(mode: str) -> str:
    """Return the ［TIFF圧縮:］ item shown for a compression key."""
    titles = {
        "deflate_pred2": tr("Deflate + Predictor=2"),
        "deflate": tr("Deflate"),
    }
    return titles.get(mode, tr("Deflate + Predictor=2"))


def imaging_user_message(error: BaseException) -> Optional[str]:
    """Return the first nonempty ImagingUserError guidance unchanged.

    Search the error's cause/context chain; return None if no guidance exists.
    """

    imaging_error = _input_error_class("ImagingUserError")
    if imaging_error is None:
        return None
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, imaging_error) and current.guidance:
            return current.guidance
        current = current.__cause__ or current.__context__
    return None


def reference_image_out_of_range_message(error: BaseException) -> Optional[str]:
    """Return guidance for an out-of-range, zero-based reference-image index.

    The message addresses one input; image-processing batch results use
    separate wording for several series. Unrelated failures return None.
    """

    if _image_processing_error(error, "ReferenceImageOutOfRangeError") is None:
        return None
    return tr(
        "［表示輝度範囲の測定］の［基準画像番号］が、入力の画像の枚数以上です。\n"
        "基準画像番号を0にするか、画像の枚数より小さい番号にしてください。"
    )


def output_changed_message() -> str:
    """Return guidance for an output path that another process changed.

    Export and image-processing batch results share this message.
    """

    return tr(
        "書き出し中に、保存先の同じ名前の出力が別の処理で変更されたため、書き出しを完了できませんでした。\n"
        "保存先の内容を確認して、やり直してください。上書き前の出力は、名前の末尾に「.recovered」が付いて残ることがあります。"
    )


def user_error_message(
    error: BaseException,
    *,
    context: str = GENERAL,
) -> str:
    """Return recovery guidance for an exception and operation context.

    Callers log the exception and traceback separately. ImagingUserError
    guidance is returned unchanged; other branches use the messages below.
    """

    engine_module = sys.modules.get("src.core.dic_engine")
    retired_method = getattr(engine_module, "RetiredDICMethodError", None)
    if retired_method is not None and isinstance(error, retired_method):
        if getattr(error, "reason", "optical_flow") == "sequential_peak_fit":
            return tr(
                "逐次参照の放物線・ガウスは廃止されました。\n"
                "［逐次初期値更新］またはIC-GNを選び、設定を保存し直してください。"
            )
        return tr(
            "Lucas-Kanadeによる解析は廃止されました。\n"
            "ZNCCを選び、設定を保存し直してください。"
        )

    progressive_module = sys.modules.get("src.core.progressive_dic")
    radius_error = getattr(progressive_module, "ProgressiveRadiusError", None)
    current = error
    seen_radius = set()
    while (radius_error is not None and current is not None
           and id(current) not in seen_radius):
        seen_radius.add(id(current))
        if isinstance(current, radius_error):
            return tr(
                "段階的解析の［局所探索半径:］の最大値が、［探索範囲:］を超えています。\n"
                "最大の半径を［探索範囲:］以下にするか、［探索範囲:］を大きくしてください。"
            )
        current = current.__cause__ or current.__context__

    transaction_module = sys.modules.get("src.preprocess.output_transaction")
    recovery_error = getattr(transaction_module, "OutputTransactionRecoveryError", None)
    conflict_error = getattr(transaction_module, "OutputTransactionConflictError", None)
    current = error
    visited = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if recovery_error is not None and isinstance(current, recovery_error):
            return tr("保存先に未復旧の作業があります。\n別のフォルダへ保存し、保存先の作業フォルダを残して不具合報告してください。")
        if conflict_error is not None and isinstance(current, conflict_error):
            return output_changed_message()
        current = current.__cause__ or current.__context__
    stack_module = sys.modules.get("src.preprocess.stack_io")
    decoder_error = getattr(stack_module, "ImageDecoderUnavailableError", None)
    current = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if decoder_error is not None and isinstance(current, decoder_error):
            return tr("画像の展開に必要な部品がありません。\nアプリを閉じて setup.bat を実行し、起動し直してください。")
        current = current.__cause__ or current.__context__
    page_error = _input_error_class("ImagePageReadError")
    if page_error is not None and isinstance(error, page_error):
        return tr(
            "画像の{page}枚目を読み込めませんでした。\n"
            "ファイルの破損や保存形式を確認し、別のTIFF形式で保存し直してください。"
        ).format(page=error.page_number)
    for specific in (
        roi_outside_image_message(error),
        reference_image_out_of_range_message(error),
        background_image_message(error),
        frame_range_error_message(error),
        integer_output_error_message(error),
        fixed_uint16_error_message(error),
        imaging_user_message(error),
    ):
        if specific is not None:
            return specific
    if context == STARTUP and isinstance(error, ImportError):
        return tr(
            "実行に必要な部品を読み込めませんでした。\n"
            "アプリを閉じて setup.bat を実行し、環境を修復してください。"
        )
    if isinstance(error, FileNotFoundError):
        return tr(
            "指定したファイルまたはフォルダが見つかりません。\n"
            "場所と名前を確認し、外付けドライブの場合は接続も確認してください。"
        )
    if isinstance(error, PermissionError):
        return tr(
            "指定したファイルまたはフォルダにアクセスできません。\n"
            "他のアプリが使用していないか、対象の場所とアクセス権を確認してください。"
        )
    if isinstance(error, IsADirectoryError):
        return tr(
            "ファイルを指定する場所にフォルダが選ばれています。\n"
            "目的のファイルを選び直してください。"
        )
    if isinstance(error, NotADirectoryError):
        return tr(
            "指定したフォルダを開けません。\n"
            "フォルダの場所と名前を確認して選び直してください。"
        )
    if isinstance(error, MemoryError):
        if context == STARTUP:
            return tr(
                "起動に必要なメモリを確保できませんでした。\n"
                "他のアプリを終了してから、SHINARI-2Dを起動し直してください。"
            )
        return tr(
            "処理に必要なメモリを確保できませんでした。\n"
            "入力範囲を小さくするか、他のアプリを終了して再実行してください。"
        )
    if isinstance(error, OSError):
        if error.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", -1)}:
            return tr(
                "保存先の空き容量が不足しているか、使用できる容量の上限に達しています。\n"
                "不要なファイルを整理するか、容量に余裕のある保存先を選んでください。"
            )
        if error.errno == errno.EROFS:
            return tr(
                "保存先が読み取り専用です。\n"
                "書き込み可能な場所を選び直してください。"
            )
        return tr(
            "ファイルまたは機器への操作を完了できませんでした。\n"
            "対象が使用中でないか、ファイルの場所や機器の接続を確認してください。"
        )
    if isinstance(
        error,
        (json.JSONDecodeError, UnicodeDecodeError, zipfile.BadZipFile),
    ):
        return tr(
            "ファイルの形式が違うか、内容が破損しています。\n"
            "対応する形式のファイルを選ぶか、元データから作り直してください。"
        )
    if isinstance(error, (ValueError, TypeError)):
        if context in {OPEN_DATA, LOAD_SETTINGS}:
            return tr(
                "ファイルの形式または内容を解釈できませんでした。\n"
                "対応するファイルを選び、破損していないか確認してください。"
            )
        if context == ANALYSIS:
            return tr(
                "解析を完了できませんでした。\n"
                "対象データと解析設定を確認してから再実行してください。"
            )
        return tr(
            "現在の入力または設定では処理を続けられません。\n"
            "入力内容と設定値を確認してから再実行してください。"
        )

    if context == STARTUP:
        return tr(
            "起動の準備を完了できませんでした。\n"
            "setup.bat を再実行し、表示される原因と対処方法を確認してください。"
        )
    if context == OPEN_DATA:
        return tr(
            "入力データを読み取れませんでした。\n"
            "対応形式、保存場所、ファイル破損の有無を確認してください。"
        )
    if context == LOAD_SETTINGS:
        return tr(
            "設定ファイルを読み取れませんでした。\n"
            "対応する設定ファイルか、保存が完了しているかを確認してください。"
        )
    if context == SAVE_FILE:
        return tr(
            "ファイルを保存できませんでした。\n"
            "保存先の空き容量と書き込み権限を確認してください。"
        )
    if context == ANALYSIS:
        return tr(
            "解析を完了できませんでした。\n"
            "入力データと解析設定を確認し、解決しない場合は、メイン画面の［ヘルプ］メニューの［不具合報告・要望…］から操作手順と表示内容を送ってください。"
        )
    if context == EXPORT:
        return tr(
            "出力を完了できませんでした。\n"
            "出力設定と保存先を確認し、解決しない場合は、メイン画面の［ヘルプ］メニューの［不具合報告・要望…］から操作手順と表示内容を送ってください。"
        )
    if context == PREVIEW:
        return tr(
            "表示用データを作成できませんでした。\n"
            "入力データと画像処理設定を確認してから再実行してください。"
        )
    if context == OPEN_FOLDER:
        return tr(
            "保存先フォルダを開けませんでした。\n"
            "フォルダの場所と、エクスプローラーを使用できる状態か確認してください。"
        )
    return tr(
        "予期しない問題で処理を完了できませんでした。\n"
        "再実行しても解決しない場合は、メイン画面の［ヘルプ］メニューの［不具合報告・要望…］から操作手順と表示内容を送ってください。"
    )
