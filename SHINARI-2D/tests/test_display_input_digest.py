"""The display preparation reuses an input frame's digest only for the same result.

A settings change requests the same result objects again; their digests (the
persistent identity of every prepared frame) are remembered per object. These
tests fix what may and may not reuse a remembered digest, and that frames
prepared or served from the cache keep their exact bytes.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, fields
import gc
import weakref

import numpy as np
import pytest

from src.core.correction import CorrectionParameters, apply_correction_to_result
from src.core.dic_engine import DICResult
from src.gui import display_preparation as module
from src.gui.display_preparation import DisplayPreparationService
from tests.test_display_preparation_process import POST, _result, _same_prepared


CORRECTION = CorrectionParameters(enabled=True, polyfit_window=2, polyfit_degree=1)


def _settings(threshold=2.0):
    params = CorrectionParameters(enabled=True, polyfit_window=2, polyfit_degree=1,
                                  outlier_threshold=threshold)
    return params, dict(correction_params=asdict(params), step_size=5,
                        measure="engineering", **POST)


def _fields(result):
    return {f.name: getattr(result, f.name) for f in fields(result)}


@pytest.fixture
def digest_calls(monkeypatch):
    """Count the input-frame hashings (``_digest`` of a field dictionary)."""
    calls = []
    original = module._digest

    def counted(value):
        if isinstance(value, dict) and "displacements" in value:
            calls.append(id(value))
        return original(value)

    monkeypatch.setattr(module, "_digest", counted)
    return calls


def test_remembered_digest_equals_a_fresh_digest_for_every_frame(digest_calls):
    results = [_result(i, affine=bool(i % 2)) for i in range(12)]
    first = [module._result_digest(r, _fields(r)) for r in results]
    assert len(digest_calls) == 12
    again = [module._result_digest(r, _fields(r)) for r in results]
    assert len(digest_calls) == 12          # nothing hashed a second time
    assert again == first
    assert first == [module._digest(_fields(r)) for r in results]
    assert len(set(first)) == 12


def test_another_object_with_the_same_content_is_hashed(digest_calls):
    raw = _result(3)
    copy = deepcopy(raw)
    digest = module._result_digest(raw, _fields(raw))
    assert module._result_digest(copy, _fields(copy)) == digest
    assert len(digest_calls) == 2


def test_a_replaced_field_is_hashed_again(digest_calls):
    # The ghost-cell repair, the one in-place write in the product, writes the
    # displacements in place and replaces the strain and position fields.
    raw = _result(1)
    before = module._result_digest(raw, _fields(raw))
    raw.displacements[...] = raw.displacements + np.float32(0.5)
    raw.exx = raw.exx + 1e-3
    after = module._result_digest(raw, _fields(raw))
    assert len(digest_calls) == 2
    assert after != before
    assert after == module._digest(_fields(raw))
    # Each kind of field: a non-array value replaced by another object too.
    for name, value in (("backend", "OpenCV/TplMatch"), ("strain_from_affine", False),
                        ("progressive_diagnostics", {"enabled": False}),
                        ("correction_source", None)):
        count = len(digest_calls)
        setattr(raw, name, value)
        remembered = module._result_digest(raw, _fields(raw))
        assert len(digest_calls) == count + 1, name
        assert remembered == module._digest(_fields(raw)), name


def test_an_entry_goes_with_its_result_and_holds_arrays_weakly():
    raw = _result(2)
    module._result_digest(raw, _fields(raw))
    key = id(raw)
    assert key in module._RESULT_DIGESTS
    # grid_x is its own array (exx may share affine_dudx's object here).
    old_grid = weakref.ref(raw.grid_x)
    raw.grid_x = raw.grid_x.copy()
    gc.collect()
    assert old_grid() is None               # the replaced array is not kept
    del raw
    gc.collect()
    entry = module._RESULT_DIGESTS.get(key)
    assert entry is None or entry[0]() is None


def test_prepared_and_cached_frames_keep_their_bytes(tmp_path, digest_calls, monkeypatch):
    raw = [_result(i, affine=bool(i % 2)) for i in range(8)]
    originals = deepcopy(raw)
    first_params, first = _settings(2.0)
    second_params, second = _settings(2.5)
    expected = {name: [apply_correction_to_result(r, params, 5, measure="engineering", **POST)
                       for r in raw]
                for name, params in (("first", first_params), ("second", second_params))}
    owner = DisplayPreparationService(tmp_path / "remembered", memory_budget_bytes=0)
    try:
        def series(settings, key):
            return [owner.prepare(r, operation="correction", settings=settings,
                                  series_key=key, frame_index=i, frame_count=len(raw))
                    for i, r in enumerate(raw)]

        computed = series(first, "first")
        assert len(digest_calls) == len(raw)
        changed = series(second, "second")         # a settings change: same objects
        assert len(digest_calls) == len(raw)
        hits = owner.statistics["cache_hits"]
        served = series(first, "first-again")      # back to the earlier settings
        assert owner.statistics["cache_hits"] == hits + len(raw)
        assert len(digest_calls) == len(raw)
        for i in range(len(raw)):
            _same_prepared(computed[i], expected["first"][i], "correction")
            _same_prepared(changed[i], expected["second"][i], "correction")
            _same_prepared(served[i], expected["first"][i], "correction")
            assert served[i].cache_key == computed[i].cache_key
        for source, original in zip(raw, originals):
            for field in fields(DICResult):
                a, b = getattr(source, field.name), getattr(original, field.name)
                if isinstance(b, np.ndarray):
                    assert a.tobytes() == b.tobytes(), field.name
    finally:
        owner.close()
    # The same identities as before remembering: every frame hashed afresh.
    monkeypatch.setattr(module, "_result_digest", lambda result, values: module._digest(values))
    with DisplayPreparationService(tmp_path / "plain", memory_budget_bytes=0) as plain:
        for i, r in enumerate(raw):
            again = plain.prepare(r, operation="correction", settings=first,
                                  series_key="plain", frame_index=i, frame_count=len(raw))
            assert again.cache_key == computed[i].cache_key
            _same_prepared(again, expected["first"][i], "correction")
