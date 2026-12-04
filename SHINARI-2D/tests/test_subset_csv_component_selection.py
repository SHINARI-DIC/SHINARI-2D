"""Selected subset CSV fields: stored values, legacy bytes and actual GUI choices."""
from __future__ import annotations
import ast
import csv
import dataclasses
import hashlib
import inspect
import textwrap
from pathlib import Path
import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QFileDialog, QDialogButtonBox
from src import i18n
from src.core.dic_engine import DICResult, gamma_eq_incompressible
from src.core.io_handler import ResultExporter
from src.gui import app_window as aw

ORDER = ('u', 'v', 'exx', 'eyy', 'exy', 'e1', 'e2', 'gamma_max', 'theta_p', 'correlation')
STRAINS = ORDER[2:9]
NAMES = ('u(pixel)', 'v(pixel)', '縦ひずみ成分εx', '縦ひずみ成分εy', 'せん断ひずみ成分εxy',
         '主ひずみε1', '主ひずみε2', '最大せん断ひずみγ1', 'ひずみ方向φ', '相関係数')


def make_results():
    base = np.arange(1., 7.).reshape(2, 3)
    x, y = np.meshgrid(np.arange(3.) * 5, np.arange(2.) * 5)
    results = []
    for frame in range(2):
        u, v = base + frame * 10, -base - frame * 20
        exx, eyy, exy = base * .01 + frame * .003, -base * .02, base * .001
        corr = np.array([[-.25, .3, .6], [.8, .99, np.nan]]) + frame * .001
        exx[0, 1] = np.nan
        results.append(DICResult(np.stack([u, v], -1), corr, exx, eyy, exy,
                                 x + u, y + v, backend='OpenCV/TplMatch'))
    return results


def read_csv(path):
    payload = path.read_bytes()
    assert b'\n' not in payload.replace(b'\r\n', b'')
    assert b'\r' not in payload.replace(b'\r\n', b'')
    lines = payload.decode('cp932').splitlines()
    index = lines.index('')
    meta = dict(line.split(',', 1) for line in lines[1:index])
    return payload, meta, list(csv.reader(lines[index + 1:]))


def data_bytes(path):
    return path.read_bytes().split(b'\r\n\r\n', 1)[1]


def expected_fields(result):
    mean = (result.exx + result.eyy) / 2
    radius = np.sqrt(((result.exx - result.eyy) / 2) ** 2 + result.exy ** 2)
    return dict(u=result.u, v=result.v, exx=result.exx, eyy=result.eyy, exy=result.exy,
                e1=mean + radius, e2=mean - radius, gamma_max=2 * radius,
                theta_p=.5 * np.arctan2(2 * result.exy, result.exx - result.eyy),
                correlation=result.correlation)


@pytest.mark.parametrize('selected,columns', [
    (('correlation',), 9), (('u',), 9), (('exx',), 9),
    (('correlation', 'exx', 'u'), 21), (tuple(reversed(ORDER)), 63),
])
def test_selected_columns_preserve_values_metadata_and_nan(tmp_path, selected, columns):
    results = make_results()
    path = ResultExporter(str(tmp_path)).to_subset_components_csv(
        results, selected, export_state='corrected', strain_measure='engineering')
    raw, meta, rows = read_csv(path)
    ordered = tuple(key for key in ORDER if key in selected)
    assert raw.startswith(b'SHINARI-2D-SUBSET-CSV\r\nVersion,1.4.0.0\r\n')
    assert meta['Components'] == ';'.join(ordered)
    assert meta['Export State'] == 'corrected'
    assert meta['Subset Count'] == '6'
    assert meta['Unit'] == ('pixel' if set(ordered) <= {'u', 'v'} else 'strain' if set(ordered) <= set(STRAINS) else 'mixed')
    assert ('Strain Measure' in meta) == bool(set(ordered) & set(STRAINS))
    assert meta['Component Units'] == ';'.join(
        key + '=' + ('pixel' if key in ('u', 'v') else 'rad' if key == 'theta_p' else '1' if key == 'correlation' else 'strain')
        for key in ordered)
    assert all(len(row) == columns for row in rows)
    assert rows[0][:3] == ['Serial No', 'Strain Frame', 'Movie Frame']
    assert rows[0][3:] == [f'{NAMES[ORDER.index(key)]}[行={r};列={c}]'
                           for r in range(2) for c in range(3) for key in ordered]
    assert rows[1] == ['1', '1', '1'] + ['nan' if key == 'correlation' else '0.00000000'
                                      for _ in range(6) for key in ordered]
    for frame, result in enumerate(results):
        expected = expected_fields(result)
        assert rows[frame + 2] == [str(frame + 2)] * 3 + [
            f'{expected[key][r, c]:.8f}' for r in range(2) for c in range(3) for key in ordered]


@pytest.mark.parametrize('selected', [('u', 'v'), STRAINS])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mapping', [dict(), dict(first_rel_idx=0, movie_base_frame=7),
                                    dict(movie_frame_step=2, movie_base_frame=11)])
def test_old_column_header_and_all_data_rows_are_byte_identical(tmp_path, selected, mapping, dtype):
    exporter = ResultExporter(str(tmp_path))
    results = make_results()
    for result in results:
        for key in ('displacements', 'correlation', 'exx', 'eyy', 'exy', 'grid_x', 'grid_y'):
            setattr(result, key, getattr(result, key).astype(dtype))
    legacy = exporter.to_subset_displacement_csv if selected == ('u', 'v') else exporter.to_subset_strain_csv
    old = legacy(results, filename='old.csv', **mapping)
    new = exporter.to_subset_components_csv(results, selected, filename='new.csv', **mapping)
    assert data_bytes(new) == data_bytes(old)


def test_selected_csv_is_independent_of_display_language(tmp_path, monkeypatch):
    exporter = ResultExporter(str(tmp_path))
    values = []
    for lang in ('ja', 'en'):
        monkeypatch.setattr(i18n, '_LANG', lang)
        values.append(exporter.to_subset_components_csv(make_results(), ORDER, filename=lang + '.csv').read_bytes())
    assert values[0] == values[1]


def test_writer_failure_preserves_previous_file(tmp_path, monkeypatch):
    from src.core import io_handler
    path = tmp_path / 'selected.csv'
    path.write_bytes(b'previous')
    def fail(_stream):
        raise OSError('injected flush failure')
    monkeypatch.setattr(io_handler, '_flush_and_sync', fail)
    with pytest.raises(OSError, match='injected'):
        ResultExporter(str(tmp_path)).to_subset_components_csv(make_results(), ('u',), filename=path.name)
    assert path.read_bytes() == b'previous'


@pytest.mark.parametrize('filename', ['dic_results_subset_displacement.csv', 'dic_results_subset_strain.csv',
                                     'dic_results_subset_components.csv'])
def test_selected_csv_generated_names_include_transaction_paths_within_budget(tmp_path, monkeypatch, filename):
    from src.core import io_handler
    work, journal = io_handler._create_export_work_path, io_handler._write_export_journal
    observed = [filename, io_handler._EXPORT_LOCK_NAME]
    def capture_work(*args, **kwargs):
        path = work(*args, **kwargs)
        observed.append(path.name)
        return path
    def capture_journal(path, payload):
        observed.append(path.name)
        return journal(path, payload)
    monkeypatch.setattr(io_handler, '_create_export_work_path', capture_work)
    monkeypatch.setattr(io_handler, '_write_export_journal', capture_journal)
    (tmp_path / filename).write_bytes(b'previous')
    ResultExporter(str(tmp_path)).to_subset_components_csv(make_results(), ('u',), filename=filename)
    assert len(observed) >= 3
    for name in observed:
        relative_units = len(name.encode('utf-16-le')) // 2
        assert relative_units <= 120 and 100 + 1 + relative_units <= 220
    assert {p.name for p in tmp_path.iterdir()} == {filename, io_handler._EXPORT_LOCK_NAME}


@pytest.mark.parametrize('selected', [(), ('unknown',)])
def test_writer_does_not_create_a_file_for_empty_or_unknown_selection(tmp_path, selected):
    with pytest.raises(ValueError):
        ResultExporter(str(tmp_path)).to_subset_components_csv(make_results(), selected)
    assert list(tmp_path.iterdir()) == []


def test_out_of_plane_strain_follows_the_rules_of_the_other_strains(tmp_path):
    results = make_results()
    path = ResultExporter(str(tmp_path)).to_subset_components_csv(
        results, ('correlation', 'ezz', 'eyy', 'exx'), export_state='corrected',
        strain_measure='engineering')
    _, meta, rows = read_csv(path)
    # Beside the strains, before the correlation, in the same units.
    assert meta['Components'] == 'exx;eyy;ezz;correlation'
    assert meta['Component Units'] == 'exx=strain;eyy=strain;ezz=strain;correlation=1'
    assert meta['Strain Measure'] == 'engineering'
    assert meta['Unit'] == 'mixed'
    assert rows[0][3:7] == ['縦ひずみ成分εx[行=0;列=0]', '縦ひずみ成分εy[行=0;列=0]',
                            '奥行き方向ひずみ成分εzz[行=0;列=0]', '相関係数[行=0;列=0]']
    # The reference row is zero like every other strain.
    assert rows[1][3:7] == ['0.00000000', '0.00000000', '0.00000000', 'nan']
    for frame, result in enumerate(results):
        expected = -(result.exx + result.eyy)
        assert rows[frame + 2][5::4] == [f'{value:.8f}' for value in expected.ravel()]
    # A subset without a strain has no estimate either.
    assert rows[2][5 + 4] == 'nan'


def test_out_of_plane_strain_alone_counts_as_a_strain_export(tmp_path):
    path = ResultExporter(str(tmp_path)).to_subset_components_csv(
        make_results(), ('ezz',), type_label='工学ひずみ', strain_measure='engineering')
    _, meta, _ = read_csv(path)
    assert meta['Unit'] == 'strain'
    assert meta['Type'] == '工学ひずみ'
    assert meta['Strain Measure'] == 'engineering'


def test_finite_out_of_plane_strain_uses_its_own_key_and_name(tmp_path):
    results = make_results()
    path = ResultExporter(str(tmp_path)).to_subset_components_csv(results, ('ezz_finite',))
    _, meta, rows = read_csv(path)
    assert meta['Components'] == 'ezz_finite'
    assert meta['Component Units'] == 'ezz_finite=strain'
    assert rows[0][3] == '奥行き方向ひずみ成分εzz(有限)[行=0;列=0]'
    assert rows[2][3:] == [f'{value:.8f}' for value in results[0].ezz_finite.ravel()]


@pytest.mark.parametrize('state', ['corrected', 'filtered'])
def test_out_of_plane_strain_is_taken_after_correction_and_filter(tmp_path, monkeypatch, state):
    from src.core import correction, temporal_filter
    from src.core.correction import CorrectionParameters
    from src.core.temporal_filter import TemporalFilterParameters
    results = make_results()
    monkeypatch.setattr(correction, 'apply_correction_to_result',
                        lambda result, *_a, **_k: dataclasses.replace(result, exx=result.exx + .1))
    monkeypatch.setattr(temporal_filter, 'apply_temporal_filter',
                        lambda series, *_a, **_k: [dataclasses.replace(r, eyy=r.eyy + .2) for r in series])
    path = tmp_path / 'ezz.csv'
    # The correction toggle is on: a filtered export is corrected only then.
    worker = aw._SubsetCsvExportWorker(str(path), results, components=('ezz',), export_state=state,
        correction_params=CorrectionParameters(enabled=True),
        tfilter_params=TemporalFilterParameters(enabled=True, median_on=True))
    errors = []; worker.failed.connect(errors.append); worker.run()
    assert errors == []
    _, meta, rows = read_csv(path)
    assert meta['Export State'] == state
    shift = .1 + (.2 if state == 'filtered' else 0.)
    assert rows[2][3:] == [f'{value:.8f}' for value in (results[0].ezz - shift).ravel()]


def test_out_of_plane_strain_alone_uses_the_requested_strain_measure(tmp_path, monkeypatch):
    results = make_results()
    calls = []
    def measure(result, *_a, **_k):
        calls.append('measure')
        return dataclasses.replace(result, exx=result.exx + .5)
    monkeypatch.setattr(aw, 'recompute_result_strain_measure', measure)
    path = tmp_path / 'measure.csv'
    worker = aw._SubsetCsvExportWorker(str(path), results, components=('ezz',), export_state='raw',
        strain_measure='engineering', source_measure='green_lagrange')
    errors = []; worker.failed.connect(errors.append); worker.run()
    assert errors == []
    assert calls == ['measure', 'measure']
    _, _, rows = read_csv(path)
    assert rows[2][3:] == [f'{value:.8f}' for value in (results[0].ezz - .5).ravel()]


def test_equivalent_shear_strain_matches_the_engine_definition(tmp_path):
    results = make_results()
    path = ResultExporter(str(tmp_path)).to_subset_components_csv(
        results, ('correlation', 'gamma_eq', 'ezz', 'exx'), export_state='corrected',
        strain_measure='engineering')
    _, meta, rows = read_csv(path)
    # With the other assumption-based fields, before the correlation.
    assert meta['Components'] == 'exx;ezz;gamma_eq;correlation'
    assert meta['Component Units'] == 'exx=strain;ezz=strain;gamma_eq=strain;correlation=1'
    assert meta['Strain Measure'] == 'engineering'
    assert rows[0][5] == '等価せん断ひずみγeq[行=0;列=0]'
    assert rows[1][5] == '0.00000000'
    for frame, result in enumerate(results):
        expected = gamma_eq_incompressible(result.exx, result.eyy, result.exy)
        assert rows[frame + 2][5::4] == [f'{value:.8f}' for value in expected.ravel()]
    # A subset without a strain has no value either.
    assert rows[2][5 + 4] == 'nan'


def test_equivalent_shear_strain_alone_counts_as_a_strain_export(tmp_path):
    path = ResultExporter(str(tmp_path)).to_subset_components_csv(
        make_results(), ('gamma_eq',), type_label='工学ひずみ', strain_measure='engineering')
    raw, meta, _ = read_csv(path)
    assert '等価せん断ひずみγeq'.encode('cp932') in raw
    assert meta['Unit'] == 'strain'
    assert meta['Type'] == '工学ひずみ'
    assert meta['Strain Measure'] == 'engineering'


@pytest.mark.parametrize('state', ['corrected', 'filtered'])
def test_equivalent_shear_strain_is_taken_after_correction_and_filter(tmp_path, monkeypatch, state):
    from src.core import correction, temporal_filter
    from src.core.correction import CorrectionParameters
    from src.core.temporal_filter import TemporalFilterParameters
    results = make_results()
    monkeypatch.setattr(correction, 'apply_correction_to_result',
                        lambda result, *_a, **_k: dataclasses.replace(result, exx=result.exx + .1))
    monkeypatch.setattr(temporal_filter, 'apply_temporal_filter',
                        lambda series, *_a, **_k: [dataclasses.replace(r, exy=r.exy + .2) for r in series])
    path = tmp_path / 'gamma_eq.csv'
    # The correction toggle is on: a filtered export is corrected only then.
    worker = aw._SubsetCsvExportWorker(str(path), results, components=('gamma_eq',), export_state=state,
        correction_params=CorrectionParameters(enabled=True),
        tfilter_params=TemporalFilterParameters(enabled=True, median_on=True))
    errors = []; worker.failed.connect(errors.append); worker.run()
    assert errors == []
    _, meta, rows = read_csv(path)
    assert meta['Export State'] == state
    shear = results[0].exy + (.2 if state == 'filtered' else 0.)
    expected = gamma_eq_incompressible(results[0].exx + .1, results[0].eyy, shear)
    assert rows[2][3:] == [f'{value:.8f}' for value in expected.ravel()]


def test_equivalent_shear_strain_alone_uses_the_requested_strain_measure(tmp_path, monkeypatch):
    results = make_results()
    def measure(result, *_a, **_k):
        return dataclasses.replace(result, exx=result.exx + .5)
    monkeypatch.setattr(aw, 'recompute_result_strain_measure', measure)
    path = tmp_path / 'measure.csv'
    worker = aw._SubsetCsvExportWorker(str(path), results, components=('gamma_eq',), export_state='raw',
        strain_measure='engineering', source_measure='green_lagrange')
    errors = []; worker.failed.connect(errors.append); worker.run()
    assert errors == []
    _, _, rows = read_csv(path)
    expected = gamma_eq_incompressible(results[0].exx + .5, results[0].eyy, results[0].exy)
    assert rows[2][3:] == [f'{value:.8f}' for value in expected.ravel()]


def test_legacy_writers_ast_is_unchanged():
    # After v1.11.1 only the way the two writers emit data rows changed; their
    # bytes are compared with verbatim v1.11.1 copies in test_subset_csv_fast_format.
    expected = {'_subset_strain_block': '129e50b8b387853b4c13f4c21874a3f2d5c8e5d05b767a6829cb6b88513fe4c7', 'to_subset_strain_csv': '78a48ce33c92c12cd4f60a8821dd6645626df21f83d1ef699e49fb81d4c8df35', 'to_subset_displacement_csv': '5b54e7bd86dd50bde65efadd304a728613a30fbd68d7a97a76adcffae2b2c0ac'}
    # The baseline hashes were made from the complete module AST. Dedenting an
    # isolated function also removes indentation inside its docstring Constant.
    module = ast.parse(Path(inspect.getsourcefile(ResultExporter)).read_text(encoding="utf-8-sig"))
    exporter = next(node for node in module.body
                    if isinstance(node, ast.ClassDef) and node.name == "ResultExporter")
    methods = {node.name: node for node in exporter.body if isinstance(node, ast.FunctionDef)}
    for name, digest in expected.items():
        assert hashlib.sha256(ast.dump(methods[name], include_attributes=False).encode()).hexdigest() == digest


def test_selected_csv_manuals_describe_current_layout():
    root = Path(aw.__file__).resolve().parents[2]
    for relative in ('src/gui/help_text.py', 'src/gui/help_text_detailed_en.py'):
        text = (root / relative).read_text(encoding='utf-8-sig')
        text = text[text.index('<h3>11.4 '):text.index('<a name="sec-12">')]
        assert '<code>Version,1.4.0.0</code>' in text
        for key in ('Components', 'Export State', 'Component Units', 'Strain Measure', 'temporal_estimate'):
            assert key in text


@pytest.mark.parametrize('selected', [('u', 'correlation'), ('u', 'exx', 'correlation')])
def test_worker_processes_one_shared_series_in_order(tmp_path, monkeypatch, selected):
    from src.core import correction, temporal_filter
    from src.core.correction import CorrectionParameters
    from src.core.temporal_filter import TemporalFilterParameters
    results = make_results()
    calls = []
    def corrected(result, params, *_a, **_k):
        assert params.enabled
        calls.append('correct')
        return dataclasses.replace(result, displacements=result.displacements + 1)
    def filtered(series, *_a, **_k):
        calls.append('filter')
        assert all(np.array_equal(a.u, b.u + 1) for a, b in zip(series, results))
        return [dataclasses.replace(r, displacements=r.displacements + 2) for r in series]
    def measure(result, *_a, **_k):
        calls.append('measure')
        return dataclasses.replace(result, exx=result.exx + .5)
    monkeypatch.setattr(correction, 'apply_correction_to_result', corrected)
    monkeypatch.setattr(temporal_filter, 'apply_temporal_filter', filtered)
    monkeypatch.setattr(aw, 'recompute_result_strain_measure', measure)
    path = tmp_path / 'worker.csv'
    worker = aw._SubsetCsvExportWorker(str(path), results, components=selected, export_state='filtered',
        correction_params=CorrectionParameters(enabled=True),
        tfilter_params=TemporalFilterParameters(enabled=True, median_on=True),
        strain_measure='green_lagrange', source_measure='engineering')
    errors = []
    worker.failed.connect(errors.append)
    worker.run()
    assert errors == []
    assert calls == ['correct', 'correct', 'filter'] + (['measure', 'measure'] if 'exx' in selected else [])
    _, meta, rows = read_csv(path)
    assert meta['Export State'] == 'filtered'
    assert rows[2][3] == f'{results[0].u[0, 0] + 3:.8f}'
    assert rows[2][3 + len(selected) - 1] == '-0.25000000'
    assert results[0].u[0, 0] == 1.0


def test_filtered_export_skips_the_correction_while_the_checkbox_is_off(tmp_path, monkeypatch):
    # The filtered state follows the correction toggle, as the display's filtered
    # series does (_TemporalFilterWorker): with the toggle off only the filter runs.
    from src.core import correction, temporal_filter
    from src.core.correction import CorrectionParameters
    from src.core.temporal_filter import TemporalFilterParameters
    results = make_results()
    calls = []
    monkeypatch.setattr(correction, 'apply_correction_to_result',
                        lambda result, *_a, **_k: calls.append('correct') or result)
    def filtered(series, *_a, **_k):
        calls.append('filter')
        return [dataclasses.replace(r, displacements=r.displacements + 2) for r in series]
    monkeypatch.setattr(temporal_filter, 'apply_temporal_filter', filtered)
    path = tmp_path / 'off.csv'
    worker = aw._SubsetCsvExportWorker(str(path), results, components=('u',), export_state='filtered',
        correction_params=CorrectionParameters(enabled=False),
        tfilter_params=TemporalFilterParameters(enabled=True, median_on=True))
    errors = []
    worker.failed.connect(errors.append)
    worker.run()
    assert errors == []
    assert calls == ['filter']
    _, meta, rows = read_csv(path)
    assert meta['Export State'] == 'filtered'
    assert rows[2][3] == f'{results[0].u[0, 0] + 2:.8f}'


@pytest.mark.parametrize('state,enabled,expected_u', [
    ('corrected', False, '1.00000000'),
    ('filtered', True, '1.00000000'),
    # With the toggle off the filtered state keeps the outlier: the median of
    # four equal frames is the outlier itself.
    ('filtered', False, '100.00000000'),
])
def test_real_correction_keeps_input_correlation(tmp_path, state, enabled, expected_u):
    from src.core.correction import CorrectionParameters
    from src.core.temporal_filter import TemporalFilterParameters
    x, y = np.meshgrid(np.arange(5.) * 5 + 20, np.arange(5.) * 5 + 20)
    u = np.ones((5, 5)); u[2, 2] = 100
    corr = np.full((5, 5), .95); corr[2, 2] = .30
    result = DICResult(np.stack([u, np.zeros_like(u)], -1), corr,
                       np.zeros_like(u), np.zeros_like(u), np.zeros_like(u), x + u, y,
                       backend='OpenCV/TplMatch')
    path = tmp_path / (state + '.csv')
    worker = aw._SubsetCsvExportWorker(str(path), [result] * 4, components=('u', 'correlation'),
        export_state=state, correction_params=CorrectionParameters(enabled=enabled), step_size=5,
        tfilter_params=TemporalFilterParameters(enabled=True, median_on=True, median_window=3), fps=30.)
    errors = []; worker.failed.connect(errors.append); worker.run()
    assert errors == []
    _, _, rows = read_csv(path)
    point = 3 + (2 * 5 + 2) * 2
    assert rows[2][point:point + 2] == [expected_u, '0.30000000']
    assert result.u[2, 2] == 100 and result.correlation[2, 2] == .30


@pytest.mark.parametrize('accepted,correlation,source', [(True, .99, 1), (False, .6, 2)])
def test_rematch_correlation_follows_the_adopted_measurement(tmp_path, accepted, correlation, source):
    from src.core.correction import CorrectionParameters, apply_correction_to_result
    from tests.test_correction_rematch import make_result, attach_evidence
    result = make_result()
    attach_evidence(result, **({} if accepted else dict(uv=[[6., -4.]], corr=[.97])))
    corrected = apply_correction_to_result(result, CorrectionParameters(enabled=True), 5)
    assert corrected.correction_source[4, 4] == source
    path = ResultExporter(str(tmp_path)).to_subset_components_csv([corrected], ('correlation',), export_state='corrected')
    _, _, rows = read_csv(path)
    assert rows[2][3 + 4 * 9 + 4] == f'{float(corrected.correlation[4, 4]):.8f}'
    assert float(rows[2][3 + 4 * 9 + 4]) == pytest.approx(correlation, abs=1e-7)


def test_unresolved_points_keep_measured_correlation(tmp_path):
    from src.core.correction import CorrectionParameters, apply_correction_to_result
    from tests.test_correction_rematch import make_result
    result = make_result(points=())
    result.displacements[:] = np.nan
    result.correction_source = np.ones(result.u.shape, dtype=np.uint8)
    corrected = apply_correction_to_result(result, CorrectionParameters(enabled=True), 5)
    assert np.all(corrected.correction_source == 3)
    path = ResultExporter(str(tmp_path)).to_subset_components_csv([corrected], ('u', 'correlation'), export_state='corrected')
    _, _, rows = read_csv(path)
    assert rows[2][3::2] == ['nan'] * result.u.size
    assert rows[2][4::2] == [f'{float(v):.8f}' for v in result.correlation.ravel()]


def dialog_options(**changes):
    options = dict(state_items=[('raw', 'raw'), ('corrected', 'corrected'), ('filtered', 'filtered')],
                   default_idx=1, default_components=('u', 'v'), n_subsets=6, n_frames=2,
                   correlation_available=True, has_rematch=False, strain_measure='engineering')
    options.update(changes)
    return options


def test_dialog_group_controls_order_empty_save_and_estimate(main_window):
    dialog = aw._SubsetCsvOptionsDialog(main_window, **dialog_options())
    try:
        for check in dialog._checks.values():
            check.setChecked(False)
        assert not dialog._buttons.button(QDialogButtonBox.Save).isEnabled()
        for key in ('correlation', 'exx', 'u'):
            dialog._checks[key].setChecked(True)
        assert dialog.components() == ('u', 'exx', 'correlation')
        assert '21' in dialog._estimate.text()
        assert dialog._buttons.button(QDialogButtonBox.Save).isEnabled()
        heading, keys = dialog._groups[0]
        dialog._set_group(keys, True)
        assert all(dialog._checks[key].isChecked() for key in ('u', 'v'))
        dialog._set_group(keys, False)
        assert all(not dialog._checks[key].isChecked() for key in ('u', 'v'))
    finally:
        dialog.close()


@pytest.mark.parametrize('has_rematch', [False, True])
def test_correlation_only_hides_ineffective_state_choice(main_window, has_rematch):
    dialog = aw._SubsetCsvOptionsDialog(main_window, **dialog_options(default_components=('correlation',), has_rematch=has_rematch))
    try:
        assert dialog._state_combo.isHidden() is (not has_rematch)
        assert dialog.options() == (('corrected' if has_rematch else 'raw'), ('correlation',))
    finally:
        dialog.close()


def test_dialog_offers_out_of_plane_strain_only_when_given(main_window):
    plain = aw._SubsetCsvOptionsDialog(main_window, **dialog_options())
    finite = aw._SubsetCsvOptionsDialog(main_window, **dialog_options(incompressibility_keys=('ezz_finite',)))
    linear = aw._SubsetCsvOptionsDialog(main_window, **dialog_options(incompressibility_keys=('ezz', 'gamma_eq')))
    try:
        assert not set(plain._checks) & {'ezz', 'ezz_finite', 'gamma_eq'}
        assert 'ezz_finite' in finite._checks and not set(finite._checks) & {'ezz', 'gamma_eq'}
        assert {'ezz', 'gamma_eq'} <= set(linear._checks) and 'ezz_finite' not in linear._checks
        assert linear._checks['gamma_eq'].text() == i18n.tr('γ_eq')
        for check in linear._checks.values():
            check.setChecked(False)
        linear._checks['gamma_eq'].setChecked(True)
        assert linear.components() == ('gamma_eq',)
        assert not linear._measure.isHidden()
        assert finite._checks['ezz_finite'].text() == i18n.tr('ε_zz 有限')
        for check in finite._checks.values():
            check.setChecked(False)
        finite._checks['ezz_finite'].setChecked(True)
        # Its row is the derived strains; it is a strain for the rest of the dialog.
        assert finite.components() == ('ezz_finite',)
        assert not finite._measure.isHidden()
        assert finite._buttons.button(QDialogButtonBox.Save).isEnabled()
    finally:
        plain.close()
        finite.close()
        linear.close()


def install_capture(window, monkeypatch, tmp_path, results=None):
    # Fail with a clear message if the selector method is missing.
    assert hasattr(window, '_ask_subset_csv_options'), 'subset CSV component selection is unavailable'
    window._thread = None
    window._results = make_results() if results is None else results
    window._loader = None
    window._analysis_preset_snapshot = {'method': 'TplMatch', 'frame_start': 6, 'frame_step': 2}
    window._results_first_rel_idx = 0
    captures = []
    class Signal:
        def connect(self, *_a): pass
    class Worker:
        def __init__(self, **kwargs):
            captures.append(kwargs)
            self.exported = Signal(); self.failed = Signal(); self.finished = Signal()
        def start(self): pass
    monkeypatch.setattr(aw, '_SubsetCsvExportWorker', Worker)
    monkeypatch.setattr(window, '_begin_io_busy', lambda *_a: None)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_a, **_k: (str(tmp_path / 'result.csv'), 'CSV'))
    return captures


@pytest.mark.parametrize('language', ['ja', 'en'])
def test_real_dialog_fits_820_by_620_without_scrolling(main_window, monkeypatch, language):
    from PySide6.QtCore import QPoint, QRect, Qt
    from PySide6.QtWidgets import QApplication, QScrollBar
    monkeypatch.setattr(i18n, '_LANG', language)
    main_window.resize(820, 620)
    main_window.show()
    states = [(i18n.tr('生'), 'raw'), (i18n.tr('補正後'), 'corrected'),
              (i18n.tr('フィルタ後'), 'filtered'),
              (i18n.tr('相関重み付き時系列推定（計算済み）'), 'temporal_estimate')]
    dialog = aw._SubsetCsvOptionsDialog(main_window, **dialog_options(
        default_components=ORDER, state_items=states, default_idx=3))
    try:
        dialog.show()
        QApplication.processEvents()
        assert main_window.width() <= 820 and main_window.height() <= 620
        assert dialog.width() <= 820 and dialog.height() <= 620
        controls = [dialog._state_label, dialog._state_combo, *dialog._checks.values(),
                    *[heading for heading, _ in dialog._groups], dialog._measure, dialog._estimate,
                    dialog._buttons.button(QDialogButtonBox.Save), dialog._buttons.button(QDialogButtonBox.Cancel)]
        assert all(widget.isVisible() and dialog.rect().contains(
            QRect(widget.mapTo(dialog, QPoint(0, 0)), widget.size())) for widget in controls)
        assert not any(scroll.maximum() > scroll.minimum() for scroll in dialog.findChildren(QScrollBar)
                       if scroll.orientation() == Qt.Horizontal)
    finally:
        dialog.close()


@pytest.mark.parametrize('language', ['ja', 'en'])
@pytest.mark.parametrize('keys', [('ezz', 'gamma_eq'), ('ezz_finite',)])
def test_dialog_with_out_of_plane_strain_keeps_its_row_in_the_dialog(
        main_window, monkeypatch, language, keys):
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtWidgets import QApplication
    monkeypatch.setattr(i18n, '_LANG', language)
    main_window.resize(820, 620)
    main_window.show()
    dialog = aw._SubsetCsvOptionsDialog(main_window, **dialog_options(incompressibility_keys=keys))
    try:
        dialog.show()
        QApplication.processEvents()
        assert dialog.width() <= 820 and dialog.height() <= 620
        for key in keys:
            check = dialog._checks[key]
            assert dialog.rect().contains(QRect(check.mapTo(dialog, QPoint(0, 0)), check.size()))
    finally:
        dialog.close()


def _assume_incompressible(window, formula):
    from src.gui.ui_profile import UiProfile, UiProfilePolicy
    window._ui_profile_policy = UiProfilePolicy(UiProfile.RESEARCH)
    window._apply_ui_profile_visibility()
    window._chk_incompressibility.setChecked(formula is not None)
    if formula is not None:
        window._combo_incomp_formula.setCurrentIndex(window._combo_incomp_formula.findData(formula))


@pytest.mark.parametrize('formula,keys', [(None, ()), ('linear', ('ezz', 'gamma_eq')), ('finite', ('ezz_finite',))])
def test_out_of_plane_strain_is_offered_only_under_the_assumption(main_window, monkeypatch, tmp_path, formula, keys):
    install_capture(main_window, monkeypatch, tmp_path)
    _assume_incompressible(main_window, formula)
    seen = []
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **kw: seen.append(kw), raising=False)
    main_window._export_subset_csv()
    assert seen[0]['incompressibility_keys'] == keys
    # The same choices as the field selector, so a dead choice is never shown.
    combo = main_window._combo_overlay
    fields = {combo.itemData(index) for index in range(combo.count())}
    assert fields & set(ResultExporter.SUBSET_INCOMPRESSIBILITY_COMPONENTS) == set(keys)
    # The default stays the seven strains unless ε_zz is what is on screen.
    assert seen[0]['default_components'] == STRAINS


@pytest.mark.parametrize('formula,key', [('linear', 'ezz'), ('linear', 'gamma_eq'), ('finite', 'ezz_finite')])
def test_showing_out_of_plane_strain_selects_it_by_default(main_window, monkeypatch, tmp_path, formula, key):
    install_capture(main_window, monkeypatch, tmp_path)
    _assume_incompressible(main_window, formula)
    main_window._combo_overlay.setCurrentIndex(main_window._combo_overlay.findData(key))
    seen = []
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **kw: seen.append(kw), raising=False)
    main_window._export_subset_csv()
    assert seen[0]['default_components'] == (*STRAINS, key)


def test_finite_formula_never_offers_or_saves_equivalent_shear_strain(main_window, monkeypatch, tmp_path):
    captures = install_capture(main_window, monkeypatch, tmp_path)
    _assume_incompressible(main_window, 'linear')
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **_kw: ('raw', ('gamma_eq', 'u')), raising=False)
    main_window._export_subset_csv()
    assert captures[0]['components'] == ('u', 'gamma_eq')
    assert captures[0]['mode'] == 'strain'
    main_window._io_thread = None
    # A choice kept from the linear formula neither returns nor reaches the file.
    _assume_incompressible(main_window, 'finite')
    seen = []
    def stale(**kw):
        seen.append(kw)
        return 'raw', ('gamma_eq',)
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', stale)
    main_window._export_subset_csv()
    assert seen[0]['default_components'] == ('u',)
    assert len(captures) == 1


def test_out_of_plane_strain_export_request_and_later_mode_change(main_window, monkeypatch, tmp_path):
    captures = install_capture(main_window, monkeypatch, tmp_path)
    _assume_incompressible(main_window, 'linear')
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **_kw: ('raw', ('ezz', 'correlation')), raising=False)
    main_window._export_subset_csv()
    assert captures[0]['components'] == ('ezz', 'correlation')
    assert captures[0]['mode'] == 'strain'
    assert captures[0]['type_label'] == '工学ひずみ'
    main_window._io_thread = None
    # Once the assumption is off the earlier choice neither returns nor saves.
    _assume_incompressible(main_window, None)
    seen = []
    def stale(**kw):
        seen.append(kw)
        return 'raw', ('ezz',)
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', stale)
    main_window._export_subset_csv()
    assert seen[0]['default_components'] == ('correlation',)
    assert len(captures) == 1


@pytest.mark.parametrize('overlay,expected', [('u', ('u', 'v')), ('v', ('u', 'v')),
                                              ('exx', STRAINS), ('theta_p', STRAINS),
                                              ('correlation', ('correlation',))])
def test_defaults_keep_old_component_groups(main_window, monkeypatch, tmp_path, overlay, expected):
    captures = install_capture(main_window, monkeypatch, tmp_path)
    main_window._combo_overlay.setCurrentIndex(main_window._combo_overlay.findData(overlay))
    seen = []
    def choose(**options):
        seen.append(options)
        return None
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', choose, raising=False)
    main_window._export_subset_csv()
    assert seen[0]['default_components'] == expected
    assert captures == [] and not (tmp_path / 'result.csv').exists()


@pytest.mark.parametrize('backend,saved_method,expected', [('muDIC', 'TplMatch', False),
    ('OpenCV/TplMatch', 'muDIC', True), ('', 'muDIC', False), ('', '', True)])
def test_correlation_availability_uses_stored_results_not_next_method(main_window, monkeypatch, tmp_path, backend, saved_method, expected):
    from src.gui.ui_profile import UiProfile, UiProfilePolicy
    main_window._ui_profile_policy = UiProfilePolicy(UiProfile.RESEARCH)
    main_window._apply_ui_profile_visibility()
    results = [dataclasses.replace(r, backend=backend) for r in make_results()]
    for result in results:
        result.correlation[:] = np.nan
    install_capture(main_window, monkeypatch, tmp_path, results)
    main_window._analysis_preset_snapshot['method'] = saved_method
    seen = []
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **kw: seen.append(kw), raising=False)
    for method in ('muDIC', 'TplMatch'):
        index = main_window._combo_method.findData(method)
        assert index >= 0
        blocked = main_window._combo_method.blockSignals(True)
        main_window._combo_method.setCurrentIndex(index)
        main_window._combo_method.blockSignals(blocked)
        main_window._export_subset_csv()
    assert [v['correlation_available'] for v in seen] == [expected, expected]
    dialog = aw._SubsetCsvOptionsDialog(main_window, **seen[0])
    try:
        assert ('correlation' in dialog._checks) is expected
        if not expected:
            assert any(label.text() == i18n.tr('muDICの結果には相関係数がありません。')
                       for label in dialog.findChildren(aw.QLabel))
    finally:
        dialog.close()


def test_save_destination_cancel_creates_no_file(main_window, monkeypatch, tmp_path):
    captures = install_capture(main_window, monkeypatch, tmp_path)
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **_kw: ('raw', ('u',)), raising=False)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_a, **_k: ('', ''))
    main_window._export_subset_csv()
    assert captures == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('saved_method,available', [('muDIC', False), ('TplMatch', True)])
def test_loaded_result_method_controls_correlation_and_uv_still_exports(main_window, monkeypatch, tmp_path, saved_method, available):
    from src.core.io_handler import ProjectFile
    project = ProjectFile.save(str(tmp_path / 'stored.dicproj'), preset={'method': saved_method}, results=make_results())
    loaded = ProjectFile.load(str(project))
    assert all(result.backend == saved_method for result in loaded.results)
    real_worker = aw._SubsetCsvExportWorker
    captures = install_capture(main_window, monkeypatch, tmp_path, loaded.results)
    seen = []
    def select(**options):
        seen.append(options)
        return 'raw', ('u', 'v')
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', select, raising=False)
    try:
        main_window._export_subset_csv()
        assert seen[0]['correlation_available'] is available
        request = dict(captures[0]); request.pop('parent')
        worker = real_worker(**request)
        errors = []; worker.failed.connect(errors.append); worker.run()
        assert errors == []
        _, meta, _ = read_csv(tmp_path / 'result.csv')
        assert meta['Components'] == 'u;v'
    finally:
        main_window._io_thread = None


@pytest.mark.parametrize('active', [False, True])
def test_filtered_state_is_offered_only_when_effective(main_window, monkeypatch, tmp_path, active):
    from src.core.temporal_filter import TemporalFilterParameters
    install_capture(main_window, monkeypatch, tmp_path)
    params = TemporalFilterParameters(enabled=True, moving_avg_on=active)
    monkeypatch.setattr(main_window, '_temporal_filter_params', lambda: params)
    seen = []
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **kw: seen.append(kw), raising=False)
    main_window._export_subset_csv()
    assert ('filtered' in [key for _, key in seen[0]['state_items']]) is active


@pytest.mark.parametrize('correction', [False, True])
def test_corrected_state_is_offered_only_while_correction_is_on(main_window, monkeypatch, tmp_path, correction):
    install_capture(main_window, monkeypatch, tmp_path)
    with QSignalBlocker(main_window._chk_correction):
        main_window._chk_correction.setChecked(correction)
    # A choice from an earlier export does not bring the state back.
    main_window._subset_csv_last_options = ('corrected', ('u',))
    seen = []
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **kw: seen.append(kw), raising=False)
    main_window._export_subset_csv()
    states = [key for _, key in seen[0]['state_items']]
    assert ('corrected' in states) is correction
    assert states[seen[0]['default_idx']] == ('corrected' if correction else 'raw')


def test_session_selection_survives_overlay_change_without_changing_settings(main_window, monkeypatch, tmp_path):
    captures = install_capture(main_window, monkeypatch, tmp_path)
    controls = (main_window._chk_correction.isChecked(), main_window._chk_tf_apply_output.isChecked(), main_window._combo_strain_measure.currentData())
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **_kw: ('raw', ('correlation', 'u')), raising=False)
    main_window._export_subset_csv()
    main_window._io_thread = None
    main_window._combo_overlay.setCurrentIndex(main_window._combo_overlay.findData('exx'))
    seen = []
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **kw: seen.append(kw))
    main_window._export_subset_csv()
    assert seen[0]['default_components'] == ('u', 'correlation')
    assert seen[0]['state_items'][seen[0]['default_idx']][1] == 'raw'
    assert controls == (main_window._chk_correction.isChecked(), main_window._chk_tf_apply_output.isChecked(), main_window._combo_strain_measure.currentData())
    assert captures[0]['components'] == ('u', 'correlation')
    assert captures[0]['movie_base_frame'] == 7 and captures[0]['movie_frame_step'] == 2


@pytest.mark.parametrize('selected,name', [(('u', 'v'), 'displacement'), (STRAINS, 'strain'),
                                        (('u', 'exx', 'correlation'), 'components')])
def test_selection_controls_suggested_and_actual_filename(main_window, monkeypatch, tmp_path, selected, name):
    real_worker = aw._SubsetCsvExportWorker
    captures = install_capture(main_window, monkeypatch, tmp_path)
    suggested = []
    def save(_parent, _title, default, _filters):
        suggested.append(Path(default).name)
        return str(tmp_path / suggested[-1]), 'CSV'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', save)
    monkeypatch.setattr(main_window, '_ask_subset_csv_options', lambda **_kw: ('raw', selected), raising=False)
    try:
        main_window._export_subset_csv()
        assert suggested == [f'dic_results_subset_{name}.csv']
        request = dict(captures[0]); request.pop('parent')
        worker = real_worker(**request)
        errors = []; worker.failed.connect(errors.append); worker.run()
        assert errors == []
        path = tmp_path / suggested[0]
        assert path.is_file()
        _, meta, _ = read_csv(path)
        assert meta['Components'] == ';'.join(selected)
    finally:
        main_window._io_thread = None


@pytest.mark.parametrize('state', ['raw', 'corrected', 'filtered', 'temporal_estimate'])
def test_exported_correlation_never_changes_or_fills_missing_values(tmp_path, state):
    results = make_results()
    for result in results:
        result.correction_source = np.array([[1, 2, 3], [0, 0, 0]], dtype=np.uint8)
    path = ResultExporter(str(tmp_path)).to_subset_components_csv(results, ('correlation',), export_state=state)
    _, meta, rows = read_csv(path)
    assert meta['Export State'] == state
    assert rows[1][3:] == ['nan'] * 6
    assert rows[2][3:] == ['-0.25000000', '0.30000000', '0.60000000', '0.80000000', '0.99000000', 'nan']


def test_completed_temporal_result_is_exported_without_reprocessing(tmp_path, monkeypatch):
    from src.core import correction, temporal_filter
    def unexpected(*_a, **_kw):
        raise AssertionError('completed temporal result must not be processed again')
    monkeypatch.setattr(correction, 'apply_correction_to_result', unexpected)
    monkeypatch.setattr(temporal_filter, 'apply_temporal_filter', unexpected)
    monkeypatch.setattr(aw, 'recompute_result_strain_measure', unexpected)
    path = tmp_path / 'temporal.csv'
    worker = aw._SubsetCsvExportWorker(str(path), make_results(), components=ORDER,
        export_state='raw', csv_export_state='temporal_estimate')
    errors = []; worker.failed.connect(errors.append); worker.run()
    assert errors == []
    _, meta, rows = read_csv(path)
    assert meta['Export State'] == 'temporal_estimate'
    assert rows[2][3] == '1.00000000' and rows[2][12] == '-0.25000000'
