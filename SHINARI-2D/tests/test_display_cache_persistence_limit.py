"""Disk limits preserve values and live owners, including memory overflow."""
import gc
import os

import numpy as np
import pytest

from src.gui.display_cache_store import DisplayCacheStore


def _root(tmp_path):
    return tmp_path / "output" / "view_0123456789abcdef" / "display_cache"


def _publish(store):
    values = np.array([0, -0., np.nan, 1.23456789012345], dtype=np.float64)
    allocations = store.allocate_frame("s", 0, 1,
        {"value": {"dtype": values.dtype.str, "shape": values.shape}},
        result_digest="result", settings_digest="settings")
    allocations["value"].array[:] = values
    store.commit_frame("s", 0, metadata={"answer": 42})
    for allocation in allocations.values():
        allocation.close()
    return values


@pytest.mark.parametrize("budget", [0, 1024 * 1024])
def test_zero_keeps_exact_values_but_no_reusable_copy(tmp_path, budget):
    root = _root(tmp_path)
    store = DisplayCacheStore(root, ram_budget_bytes=budget, persist=False)
    expected = _publish(store)
    arrays, metadata = store.lookup_frame(result_digest="result", settings_digest="settings")
    view = arrays["value"][1:]
    assert arrays["value"].tobytes() == expected.tobytes()
    assert metadata == {"answer": 42}
    assert not arrays["value"].flags.writeable
    assert store.wait_persisted(1)
    assert not list(root.glob("f*.json"))
    store.close()
    assert view.tobytes() == expected[1:].tobytes()
    if budget == 0:
        assert list(root.rglob("*.npy"))
    del arrays, view
    gc.collect()
    assert not list(root.rglob("*.npy"))
    with DisplayCacheStore(root, persist=False) as reopened:
        assert reopened.lookup_frame(result_digest="result", settings_digest="settings") is None


def test_zero_does_not_reuse_a_previous_sessions_copy(tmp_path):
    root = _root(tmp_path)
    with DisplayCacheStore(root) as old:
        _publish(old)
        assert old.wait_persisted(5)
    assert list(root.glob("f*.json"))
    with DisplayCacheStore(root, persist=False) as disabled:
        assert disabled.lookup_frame(result_digest="result", settings_digest="settings") is None


@pytest.mark.parametrize("budget", [0, 1024 * 1024])
def test_active_store_and_its_external_views_are_protected(tmp_path, budget):
    from src.gui.display_cache_policy import DisplayCachePolicy
    root = _root(tmp_path)
    policy = DisplayCachePolicy(root.parent.parent, 0)
    store = DisplayCacheStore(root, ram_budget_bytes=budget, cache_policy=policy)
    expected = _publish(store)
    assert store.wait_persisted(5)
    view = store.lookup_frame(result_digest="result", settings_digest="settings")[0]["value"]
    policy.cleanup()
    assert list(root.glob("f*.json"))
    store.close()
    policy.cleanup()
    assert root.exists()
    assert view.tobytes() == expected.tobytes()
    del view
    gc.collect()
    assert policy.wait_idle(5)
    policy.cleanup()
    assert not root.exists()


def test_reopened_mapping_protects_original_cache_until_last_view(tmp_path):
    from src.gui.display_cache_policy import DisplayCachePolicy
    root = _root(tmp_path)
    policy = DisplayCachePolicy(root.parent.parent, 0)
    first = DisplayCacheStore(root, cache_policy=policy)
    expected = _publish(first)
    assert first.wait_persisted(5)
    second = DisplayCacheStore(root, cache_policy=policy)
    view = second.lookup_frame(result_digest="result", settings_digest="settings")[0]["value"]
    first.close()
    second.close()
    policy.cleanup()
    assert root.exists()
    assert view.tobytes() == expected.tobytes()
    del view
    gc.collect()
    assert policy.wait_idle(5)
    policy.cleanup()
    assert not root.exists()


@pytest.mark.parametrize("failure", ["busy", "permission"])
def test_busy_group_uses_temporary_storage_without_waiting(tmp_path, monkeypatch, failure):
    from src.gui.display_cache_policy import DisplayCachePolicy, CachePolicyBusy
    root = _root(tmp_path)
    policy = DisplayCachePolicy(root.parent.parent, 0)
    def busy(_):
        error = CachePolicyBusy if failure == "busy" else PermissionError
        raise error("group is unavailable")
    monkeypatch.setattr(policy, "acquire", busy)
    store = DisplayCacheStore(root, ram_budget_bytes=0, cache_policy=policy)
    temporary_root = store.cache_root
    assert temporary_root != root
    assert temporary_root.parent.parent == root.parent.parent
    assert temporary_root.name == "display_cache"
    expected = _publish(store)
    view = store.get_frame("s", 0)["value"]
    assert store.wait_persisted(1)
    assert not list(temporary_root.glob("f*.json"))
    store.close()
    assert view.tobytes() == expected.tobytes()
    del view
    gc.collect()
    assert policy.wait_idle(5)
    policy.cleanup()
    assert not list(temporary_root.rglob("*.npy"))


def test_gui_factory_applies_zero_and_tab_pins_across_service_retirement(
        main_window, monkeypatch):
    from src.gui import display_cache_ui as ui
    from src.gui.display_cache_policy import get_cache_policy
    ui.save_disk_limit(0)
    window = main_window
    service = window._new_display_preparation_service("project")
    assert not service._store._persist_enabled
    root = service._store.cache_root
    (root / "unfinished.tmp").write_bytes(b"incomplete")
    service.close()
    policy = get_cache_policy(ui.CACHE_OUTPUT_ROOT, 0)
    policy.cleanup()
    assert root.exists()
    assert window.close()
    gc.collect()
    assert policy.wait_idle(5)
    policy.cleanup()
    assert not root.exists()


@pytest.mark.parametrize("budget", [0, 1024 * 1024])
@pytest.mark.parametrize("operation", ["identity", "correction", "strain"])
def test_zero_service_keeps_scientific_and_display_values(tmp_path, budget, operation):
    from dataclasses import asdict
    from src.core.correction import CorrectionParameters, apply_correction_to_result
    from src.core.dic_engine import recompute_result_strain_measure
    from src.gui.display_preparation import DisplayPreparationService
    from tests.test_display_preparation_process import _result, _same_prepared, POST

    raw = _result()
    if operation == "correction":
        params = CorrectionParameters(enabled=True, polyfit_window=2, polyfit_degree=1)
        settings = dict(correction_params=asdict(params), step_size=5,
                        measure="green_lagrange", **POST)
        expected = apply_correction_to_result(raw, params, 5, measure="green_lagrange", **POST)
    elif operation == "strain":
        settings = dict(measure="green_lagrange", step=5, source_measure="engineering",
                        force_recompute=True, **POST)
        expected = recompute_result_strain_measure(raw, **settings)
    else:
        settings, expected = {}, raw
    root = _root(tmp_path)
    service = DisplayPreparationService(root, memory_budget_bytes=budget, persist=False)
    try:
        prepared = service.prepare(raw, operation=operation, settings=settings)
        _same_prepared(prepared, expected, operation)
        assert service.wait_persisted(5)
        assert not list(root.glob("f*.json"))
    finally:
        service.close()
    _same_prepared(prepared, expected, operation)


def test_display_continues_when_neither_cache_group_can_be_claimed(tmp_path, monkeypatch, caplog):
    """E.g. a mount point above the output folder: no policy, no copies, values shown.

    Unclaimed, the project's group holds no working files (another process
    may be deleting it): they go to a private folder outside the output
    folder, removed together with its last mapped file.
    """
    import tempfile
    from src.gui.display_cache_policy import DisplayCachePolicy
    from src.gui.display_preparation import DisplayPreparationService
    from tests.test_display_preparation_process import _result, _same_prepared

    system_temp = tmp_path / "system-temp"
    system_temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(system_temp))
    root = _root(tmp_path)
    policy = DisplayCachePolicy(root.parent.parent, 1 << 30)

    def unavailable(*_args, **_kwargs):
        raise OSError("Display cache path contains a link or reparse point")

    monkeypatch.setattr(policy, "acquire", unavailable)
    monkeypatch.setattr(policy, "acquire_temporary", unavailable)
    store = DisplayCacheStore(root, ram_budget_bytes=0, cache_policy=policy)
    assert store._cache_policy is None and store.cache_usage is None
    assert not store._persist_enabled
    private = store.cache_root
    assert private.parent == system_temp.resolve() and not root.exists()
    expected = _publish(store)
    view = store.get_frame("s", 0)["value"]
    assert view.tobytes() == expected.tobytes()
    assert list(private.rglob("*.npy"))           # its slab, outside the output folder
    # Limit the generated suffix to 120 UTF-16 units, with a 100-unit root.
    for path in private.rglob("*"):
        suffix = "\\" + str(path.relative_to(system_temp.resolve())).replace("/", "\\")
        units = len(suffix.encode("utf-16-le")) // 2
        assert units <= 120 and 100 + units <= 220, (path, units)
    assert store.wait_persisted(5)
    assert not list(private.glob("f*.json"))
    store.close()
    assert private.exists()                       # the viewed slab is still mapped
    assert view.tobytes() == expected.tobytes()
    del view
    gc.collect()
    assert not private.exists()
    assert not root.exists()
    assert "Temporary display cache storage is unavailable too" in caplog.text

    raw = _result()
    service = DisplayPreparationService(root, cache_policy=policy)
    try:
        _same_prepared(service.prepare(raw), raw)
    finally:
        service.close()
    gc.collect()
    assert not root.exists() and not list(system_temp.iterdir())


def test_one_project_has_one_group_however_its_path_is_written(main_window, tmp_path):
    project = tmp_path / "Data" / "Sample.dicproj"
    spellings = {str(project), str(project).replace("\\", "/")}
    if os.name == "nt":
        spellings.add(str(project).upper())
    roots = set()
    for spelling in sorted(spellings):
        service = main_window._new_display_preparation_service(spelling)
        roots.add(os.path.normcase(str(service._store.cache_root)))
        service.close()
    assert len(roots) == 1
    unsaved = main_window._new_display_preparation_service()
    assert os.path.normcase(str(unsaved._store.cache_root)) not in roots
    unsaved.close()


def _cache_views_reachable(value, seen=None, depth=0):
    """Display-cache views reachable from ``value`` through containers and attributes."""
    import numpy as np
    from src.gui.display_cache_store import _ArrayBase

    seen = set() if seen is None else seen
    if depth > 8 or id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        base = value
        while base is not None:
            if isinstance(base, _ArrayBase):
                return 1
            base = getattr(base, "base", None)
        return 0
    if isinstance(value, dict):
        items = list(value.values())
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
    elif isinstance(value, (str, bytes, int, float, bool, type(None))):
        return 0
    else:
        attrs = getattr(value, "__dict__", None)
        items = list(attrs.values()) if isinstance(attrs, dict) else []
    return sum(_cache_views_reachable(item, seen, depth + 1) for item in items)


def test_closed_tab_gives_up_its_copies_even_if_its_object_lives_on(app):
    """Closing a project tab releases its group; over the limit it is evicted."""
    from PySide6.QtCore import QSignalBlocker
    from src.gui import display_cache_ui as ui
    from src.gui import display_cache_policy as policy_module
    from src.gui.shell_window import ShellWindow
    from tests.test_display_cache_gui import _prepare, _select_derived_field, _until

    ui.save_disk_limit(1)
    shell = ShellWindow()
    try:
        shell.add_project_tab()
        window = shell._tabs.widget(0)
        window._current_project_path = "closed-tab-project.dicproj"
        raw = _prepare(window)
        _select_derived_field(window)   # the raw copies are its derived components
        window._prewarm_display_components()
        _until(lambda: all(hasattr(result, "_prepared_display_components") for result in raw))
        window._chk_correction.setChecked(True)
        with QSignalBlocker(window._combo_display_mode):
            window._combo_display_mode.setCurrentIndex(
                window._combo_display_mode.findData("heatmap_corrected"))
        window._prewarm_corrected_results_cache()
        _until(lambda: window._subset_dialog_corrected_cache is not None
               and window._corrected_worker is None)
        # Since v1.13.4 the corrected series prepares its derived components
        # while the derived field stays shown; let that end before closing.
        from PySide6.QtTest import QTest
        _until(lambda: not any(worker.isRunning()
                               for worker in window._display_components_workers))
        QTest.qWait(20)
        assert _cache_views_reachable(window.__dict__) > 0
        store = window._display_preparation_service._store
        root, policy = store.cache_root, store._cache_policy
        key = policy_module._key(root)
        (root / "filler.npy").write_bytes(b"x" * (2 * 1024 ** 2))   # above the 1 MiB limit
        policy.cleanup()
        assert root.exists() and policy_module._LOCAL_ACTIVE.get(key)
        kept_alive = window              # a reference that outlives the tab
        window._shell_force_close = True
        assert shell.close_project_tab(window)
        _until(lambda: (gc.collect() or True) and not policy_module._LOCAL_ACTIVE.get(key))
        assert policy.wait_idle(10)
        policy.cleanup()
        assert not root.exists()
        # The closed tab also lets go of its results (v1.13: a project's
        # arrays may be mapped from its file); the ones still held elsewhere
        # keep no display values.
        assert kept_alive._results == [] and not hasattr(raw[0], "_prepared_display_components")
        assert _cache_views_reachable(kept_alive.__dict__) == 0
    finally:
        for index in range(shell._tabs.count()):
            shell._tabs.widget(index)._shell_force_close = True
        shell.close()


def _live_views_of(root):
    """Display-cache views of files below ``root`` alive anywhere in this process."""
    from src.gui.display_cache_store import _ArrayBase

    prefix = os.path.normcase(os.path.abspath(str(root))) + os.sep
    return sum(1 for obj in gc.get_objects()
               if isinstance(obj, _ArrayBase)
               and str(getattr(getattr(obj, "mapping", None), "file_key", None) or "").startswith(prefix))


@pytest.mark.parametrize("series", ["raw", "corrected"])
def test_closed_tab_drops_every_view_before_its_close_cleanup_runs(app, monkeypatch, series):
    """Finished workers hold their prepared values until Qt deletes them, after the close.

    Every slab is a mapped file here, as for a project beyond the memory
    budget: a view still alive when the close gives up the claim would make
    that cleanup stop part way at a mapped file. No event is processed
    between the close and the checks.
    """
    from PySide6.QtCore import QSignalBlocker
    from src.gui import display_cache_store as store_module
    from src.gui import display_cache_ui as ui
    from src.gui.shell_window import ShellWindow
    from tests.test_display_cache_gui import _prepare, _select_derived_field, _until

    monkeypatch.setattr(store_module._Budget, "try_allocate", lambda self, size: False)
    ui.save_disk_limit(1)
    shell = ShellWindow()
    try:
        shell.add_project_tab()
        window = shell._tabs.widget(0)
        window._current_project_path = f"closed-{series}-project.dicproj"
        raw = _prepare(window)
        _select_derived_field(window)   # the raw copies are its derived components
        window._prewarm_display_components()
        _until(lambda: all(hasattr(result, "_prepared_display_components") for result in raw))
        if series == "corrected":
            window._chk_correction.setChecked(True)
            with QSignalBlocker(window._combo_display_mode):
                window._combo_display_mode.setCurrentIndex(
                    window._combo_display_mode.findData("heatmap_corrected"))
            window._prewarm_corrected_results_cache()
            _until(lambda: window._subset_dialog_corrected_cache is not None)
            # Since v1.13.4 the corrected series prepares its derived
            # components while the derived field stays shown. Let that
            # preparation end and its last notices arrive too, so every
            # worker has finished before the close, as this test intends.
            from PySide6.QtTest import QTest
            _until(lambda: not any(worker.isRunning()
                                   for worker in window._display_components_workers))
            QTest.qWait(20)
        store = window._display_preparation_service._store
        assert store.wait_persisted(10)
        root, policy = store.cache_root, store._cache_policy
        assert {type(group["mapping"].array).__name__ for item in store._series.values()
                for group in item["groups"].values()} == {"memmap"}
        assert _live_views_of(root) > 0
        (root / "filler.npy").write_bytes(b"x" * (2 * 1024 ** 2))   # above the 1 MiB limit
        assert policy.wait_idle(10)
        runs, cleanup = [], policy.cleanup
        monkeypatch.setattr(policy, "cleanup", lambda: runs.append(cleanup()) or runs[-1])
        kept_alive = window              # a reference that outlives the tab
        window._shell_force_close = True
        assert shell.close_project_tab(window)
        assert _live_views_of(root) == 0
        assert policy.wait_idle(20)
        assert runs and runs[0]["failed_groups"] == 0 and runs[0]["removed_groups"] == 1
        assert not root.exists()
        assert kept_alive._results == []   # released with the tab (v1.13)
        # A conversion that completed just before the close and is delivered
        # afterwards is not kept by the closed tab.
        measure, sig = "green_lagrange", kept_alive._strain_measure_params()
        assert kept_alive._strain_recompute_required(measure, sig)
        kept_alive._on_raw_finite_strain_cache_ready(
            (kept_alive._results_generation, raw, measure, sig, list(raw)))
        assert not kept_alive._strain_measure_cache
    finally:
        for index in range(shell._tabs.count()):
            shell._tabs.widget(index)._shell_force_close = True
        shell.close()


def test_released_group_stays_until_this_process_drops_its_last_view(tmp_path):
    """A closed window's value still alive (say in a pending event) defers deletion.

    Deleting it then would stop part way at the mapped slab on Windows. The
    last view going away requests the cleanup that deletes the group.
    """
    from src.gui.display_cache_policy import DisplayCachePolicy
    root = _root(tmp_path)
    policy = DisplayCachePolicy(root.parent.parent, 0)
    store = DisplayCacheStore(root, ram_budget_bytes=0, cache_policy=policy)
    expected = _publish(store)
    view = store.get_frame("s", 0)["value"]
    assert store.wait_persisted(5)
    files = sorted(path for path in root.rglob("*") if path.is_file())
    assert any(path.suffix == ".npy" for path in files)       # a mapped slab file
    store.close()
    store.release_usage()                                      # the window's close
    assert policy.wait_idle(10)
    result = policy.last_result
    assert result["protected_groups"] == 1 and result["failed_groups"] == 0
    assert sorted(path for path in root.rglob("*") if path.is_file()) == files
    assert view.tobytes() == expected.tobytes()
    del view
    assert policy.wait_idle(10)
    assert not root.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to delete a file held open elsewhere")
def test_a_slab_another_program_holds_open_does_not_stop_the_store_closing(tmp_path, caplog):
    """E.g. backup or antivirus software reading a working file at that moment.

    Closing used to stop at that file: the other slabs and the store's claim
    stayed, so the group counted as in use until the window closed. The file
    is left in its folder for the limit's cleanup instead.
    """
    from src.gui import display_cache_policy as policy_module
    from src.gui.display_cache_policy import DisplayCachePolicy
    root = _root(tmp_path)
    policy = DisplayCachePolicy(root.parent.parent, 0)
    store = DisplayCacheStore(root, ram_budget_bytes=0, persist=False, cache_policy=policy)
    for series in ("s", "t"):
        allocations = store.allocate_frame(series, 0, 1,
            {"value": {"dtype": "<f8", "shape": (4,)}},
            result_digest="result-" + series, settings_digest="settings")
        allocations["value"].array[:] = 1.0
        store.commit_frame(series, 0, metadata={})
        for allocation in allocations.values():
            allocation.close()
    slabs = sorted(store.cache_root.rglob("*.npy"))
    assert len(slabs) == 2
    key = policy_module._key(store.cache_root)
    with open(slabs[0], "rb"):                         # held by another program
        store.close()
        assert store.cache_usage is None and not store._series and not store._loaded
        assert not slabs[1].exists()                   # the other slab was released
        assert "Could not delete a display cache file" in caplog.text
        caplog.clear()
        del allocations, allocation
        gc.collect()
        assert not policy_module._LOCAL_ACTIVE.get(key)  # and so was the claim
        assert slabs[0].exists()
    assert policy.wait_idle(10)
    assert policy.cleanup()["remaining_bytes"] == 0
    assert not slabs[0].exists()
