from __future__ import annotations

import ast
import errno
import json
import re
import sys
from pathlib import Path

import pytest

from src.gui.user_errors import (
    ANALYSIS,
    EXPORT,
    GENERAL,
    LOAD_SETTINGS,
    OPEN_DATA,
    SAVE_FILE,
    output_changed_message,
    user_error_message,
)


@pytest.mark.parametrize("context", [OPEN_DATA, ANALYSIS])
def test_failed_tiff_page_keeps_recovery_step_without_private_path(context):
    from src.core.input_errors import ImagePageReadError

    message = user_error_message(
        ImagePageReadError(3, r"C:\private\experiment.tif"), context=context,
    )
    assert "3枚目" in message
    assert "別のTIFF形式で保存し直し" in message
    assert "private" not in message
    assert message.count("\n") == 1


def test_failed_tiff_page_error_survives_pickling():
    import pickle

    from src.core.input_errors import ImagePageReadError

    error = ImagePageReadError(3, r"C:\private\experiment.tif")
    restored = pickle.loads(pickle.dumps(error))

    assert isinstance(restored, ImagePageReadError)
    assert restored.page_number == 3
    assert restored.source_path == r"C:\private\experiment.tif"
    assert str(restored) == str(error)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            FileNotFoundError(2, "No such file", r"C:\\private\\input.tif"),
            "ファイルまたはフォルダが見つかりません",
        ),
        (
            PermissionError(13, "Access denied", r"C:\\private\\result.csv"),
            "アクセスできません",
        ),
        (
            OSError(errno.ENOSPC, "No space", r"D:\\result.dicproj"),
            "空き容量が不足",
        ),
        (
            MemoryError("cannot allocate 987654321 bytes"),
            "メモリを確保できません",
        ),
    ],
)
def test_os_and_runtime_details_are_replaced(error, expected):
    message = user_error_message(error, context=SAVE_FILE)

    assert expected in message
    assert "C:\\" not in message
    assert "D:\\" not in message
    assert type(error).__name__ not in message
    assert str(error) not in message
    assert message.count("\n") == 1


def test_malformed_json_explains_format_and_next_step():
    try:
        json.loads("{")
    except json.JSONDecodeError as error:
        message = user_error_message(error, context=LOAD_SETTINGS)

    assert "形式が違うか、内容が破損" in message
    assert "対応する形式" in message
    assert "JSONDecodeError" not in message


@pytest.mark.parametrize(
    ("context", "expected"),
    [
        (OPEN_DATA, "入力データを読み取れませんでした"),
        (ANALYSIS, "解析を完了できませんでした"),
        (SAVE_FILE, "ファイルを保存できませんでした"),
    ],
)
def test_unexpected_error_uses_context_specific_guidance(context, expected):
    message = user_error_message(
        RuntimeError("internal_token at C:\\secret\\source.py:99"),
        context=context,
    )

    assert expected in message
    assert "internal_token" not in message
    assert "RuntimeError" not in message
    assert "C:\\secret" not in message
    assert message.count("\n") == 1


@pytest.mark.parametrize("context", [EXPORT, GENERAL])
def test_output_changed_by_another_process_has_its_own_guidance(context):
    from src.preprocess.output_transaction import OutputTransactionConflictError

    expected = output_changed_message()
    direct = OutputTransactionConflictError(
        r"Published output identity verification failed: C:\private\result.tif"
    )
    assert user_error_message(direct, context=context) == expected
    try:
        try:
            raise FileExistsError(17, "exists", r"C:\private\result.tif")
        except FileExistsError as inner:
            raise OutputTransactionConflictError(
                r"Output appeared during publication: C:\private\result.tif"
            ) from inner
    except OutputTransactionConflictError as wrapped:
        assert user_error_message(wrapped, context=context) == expected
        try:
            raise RuntimeError("output commit failed") from wrapped
        except RuntimeError as outer:
            assert user_error_message(outer, context=context) == expected

    assert expected.count("\n") == 1
    assert "private" not in expected
    assert ":\\" not in expected
    assert "OutputTransaction" not in expected


def test_value_error_during_analysis_points_to_inputs_and_settings():
    message = user_error_message(
        ValueError("operands could not be broadcast together"),
        context=ANALYSIS,
    )

    assert "解析を完了できませんでした" in message
    assert "解析設定を確認" in message
    assert "broadcast" not in message


def test_progressive_radius_beyond_search_range_names_both_fields():
    # Since 1.20.0 the generic "cannot interpret the file" text is not shown.
    import pickle

    from src.core.progressive_dic import (
        ProgressiveRadiusError,
        ProgressiveSubsetConfig,
    )

    with pytest.raises(ProgressiveRadiusError) as caught:
        ProgressiveSubsetConfig(enabled=True).validate_for(15, 10)
    error = caught.value
    assert isinstance(error, ValueError)
    assert isinstance(pickle.loads(pickle.dumps(error)), ProgressiveRadiusError)
    for context in (LOAD_SETTINGS, ANALYSIS):
        message = user_error_message(error, context=context)
        assert "［局所探索半径:］" in message
        assert "［探索範囲:］以下にするか" in message
        assert "ファイル" not in message
        assert message.count("\n") == 1
    # A batch job that re-raises the error keeps the guidance.
    try:
        try:
            raise error
        except ValueError as inner:
            raise RuntimeError("job failed") from inner
    except RuntimeError as wrapped:
        assert user_error_message(wrapped, context=ANALYSIS) == message
    # Other progressive problems keep their previous message.
    with pytest.raises(ValueError) as other:
        ProgressiveSubsetConfig(enabled=True).validate_for(41, 30)
    assert not isinstance(other.value, ProgressiveRadiusError)
    assert "［局所探索半径:］" not in user_error_message(
        other.value, context=LOAD_SETTINGS)


def test_project_workers_omit_details_of_supplied_exceptions(monkeypatch, tmp_path):
    from src.gui.app_window import _ProjectLoadWorker, _ProjectSaveWorker

    leaked = r"C:\private\subject-42.dicproj"

    def fail_load(_path, **_kwargs):
        raise PermissionError(13, "Access is denied", leaked)

    monkeypatch.setattr("src.gui.app_window.ProjectFile.load", fail_load)
    load_messages = []
    load_worker = _ProjectLoadWorker(leaked)
    load_worker.failed.connect(load_messages.append)
    load_worker.run()

    assert len(load_messages) == 1
    assert "アクセスできません" in load_messages[0]
    assert leaked not in load_messages[0]
    assert "PermissionError" not in load_messages[0]

    def fail_save(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", leaked)

    monkeypatch.setattr("src.gui.app_window.ProjectFile.save", fail_save)
    save_messages = []
    save_worker = _ProjectSaveWorker(
        path=str(tmp_path / "out.dicproj"),
        preset={},
        results=[],
        source_path="",
        source_mode="",
    )
    save_worker.failed.connect(save_messages.append)
    save_worker.run()

    assert len(save_messages) == 1
    assert "空き容量が不足" in save_messages[0]
    assert leaked not in save_messages[0]
    assert "OSError" not in save_messages[0]


def test_uncaught_exception_dialog_omits_supplied_error_details(app, monkeypatch):
    import src.main as main_module

    shown = []
    original_hook = sys.excepthook
    monkeypatch.setattr(sys, "excepthook", original_hook)
    monkeypatch.setattr(sys, "__excepthook__", lambda *_args: None)
    monkeypatch.setattr(
        main_module.QMessageBox,
        "critical",
        lambda _parent, title, message: shown.append((title, message)),
    )

    main_module._install_excepthook(app)
    error = RuntimeError(r"internal token at C:\private\worker.py:71")
    sys.excepthook(type(error), error, None)

    assert len(shown) == 1
    assert shown[0][0] == "予期しないエラー"
    assert "予期しない問題" in shown[0][1]
    assert "internal token" not in shown[0][1]
    assert "RuntimeError" not in shown[0][1]
    assert r"C:\private" not in shown[0][1]


def _controlled_preprocess_message_spans(text, relative_path):
    """Exempt only the dedicated, literal-only export validation boundary."""
    if relative_path != "src/gui/preprocess/main_window.py":
        return []
    tree = ast.parse(text)
    error_name = "_PreprocessExportValidationError"
    definitions = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == error_name
    ]
    # A custom __str__, subclass, alias or dynamically built payload must not
    # inherit this exemption merely because it uses the same type name.
    if len(definitions) != 1:
        return []
    definition = definitions[0]
    expected_definition = ast.parse(
        f'class {error_name}(RuntimeError):\n    """{ast.get_docstring(definition)}"""'
    ).body[0]
    if ast.dump(definition) != ast.dump(expected_definition):
        return []
    parents = {
        child: parent for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    construction_count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or node.id != error_name:
            continue
        parent = parents[node]
        if isinstance(parent, ast.ExceptHandler) and parent.type is node:
            continue
        if (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Name) and parent.func.id == "isinstance"
            and len(parent.args) == 2 and parent.args[1] is node
        ):
            continue
        if not (
            isinstance(parent, ast.Call) and parent.func is node
            and len(parent.args) == 1 and not parent.keywords
            and isinstance(parents[parent], ast.Raise)
            and parents[parent].exc is parent
        ):
            return []
        message = parent.args[0]
        if not (
            isinstance(message, ast.Call)
            and isinstance(message.func, ast.Name) and message.func.id == "tr"
            and len(message.args) == 1 and not message.keywords
            and isinstance(message.args[0], ast.Constant)
            and isinstance(message.args[0].value, str)
        ):
            return []
        construction_count += 1
    if not construction_count:
        return []

    expected_handler = ast.parse(
        "try:\n    pass\n"
        f"except {error_name} as exc:\n"
        '    QMessageBox.warning(self, tr("書き出し"), str(exc))\n'
        "    return\n"
    ).body[0].handlers[0]
    lines = text.splitlines(keepends=True)

    def offset(line, byte_column):
        # AST columns count UTF-8 bytes; regex positions count Unicode chars.
        prefix = lines[line - 1].encode("utf-8")[:byte_column].decode("utf-8")
        return sum(map(len, lines[:line - 1])) + len(prefix)

    return [
        (offset(node.body[0].lineno, node.body[0].col_offset),
         offset(node.body[0].end_lineno, node.body[0].end_col_offset))
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler)
        and ast.dump(node) == ast.dump(expected_handler)
    ]


def _gui_exception_boundary_findings(text, relative_path):
    boundary_patterns = (
        re.compile(r"(?:failed|error)\.emit\(str\(exc\)\)"),
        re.compile(r"setText\(str\(exc\)\)"),
        re.compile(
            r"QMessageBox\.(?:critical|warning|information)\([^\n]*str\(exc\)"
        ),
    )
    controlled_spans = _controlled_preprocess_message_spans(text, relative_path)
    return [
        f"{relative_path}: {pattern.pattern}"
        for pattern in boundary_patterns
        for match in pattern.finditer(text)
        if not any(start <= match.start() and match.end() <= end
                   for start, end in controlled_spans)
    ]


def test_gui_exception_boundaries_do_not_emit_or_show_str_exception_directly():
    root = Path(__file__).resolve().parents[1]
    sources = [root / "src" / "main.py"]
    sources.extend((root / "src" / "gui").rglob("*.py"))

    findings = []
    for source in sources:
        text = source.read_text(encoding="utf-8")
        findings.extend(_gui_exception_boundary_findings(
            text, source.relative_to(root).as_posix(),
        ))

    assert not findings, "Direct exception text reached a GUI boundary:\n" + "\n".join(findings)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ('tr("safe message")', "str(exc)"),
        ('tr("safe message")', 'tr("detail: {error}").format(error=exc)'),
        ('tr("safe message")', "tr(message)"),
        ("except _PreprocessExportValidationError", "except Exception"),
        ("except _PreprocessExportValidationError",
         "except (_PreprocessExportValidationError, Exception)"),
        ('    QMessageBox.warning', '    exc = RuntimeError("private")\n    QMessageBox.warning'),
        ('    """Controlled message."""',
         '    def __str__(self):\n        return "private"'),
        ("try:", "alias = _PreprocessExportValidationError\ntry:"),
    ],
)
def test_controlled_validation_exemption_rejects_unsafe_changes(before, after):
    source = '''class _PreprocessExportValidationError(RuntimeError):
    """Controlled message."""

try:
    raise _PreprocessExportValidationError(tr("safe message"))
except _PreprocessExportValidationError as exc:
    QMessageBox.warning(self, tr("書き出し"), str(exc))
    return
'''
    relative_path = "src/gui/preprocess/main_window.py"
    assert not _gui_exception_boundary_findings(source, relative_path)
    assert _gui_exception_boundary_findings(source, "src/gui/another_window.py")
    assert before in source
    unsafe_source = source.replace(before, after)
    with pytest.raises(AssertionError, match="Direct exception text"):
        assert not _gui_exception_boundary_findings(unsafe_source, relative_path), (
            "Direct exception text reached a GUI boundary"
        )
