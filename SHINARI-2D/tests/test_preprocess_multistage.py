from __future__ import annotations

import numpy as np
import tifffile

from src.preprocess.batch import BatchTask, run_batch
from src.preprocess.pipeline import ProcessingPipeline
from src.preprocess.stack_io import ImageStack
from src.preprocess.steps.fixed_pattern import FixedPatternRemovalStep
from src.preprocess.steps.temporal_average import TemporalAverageStep


def test_two_temporal_steps_batch_tiff(tmp_path):
    data = np.broadcast_to(np.array([0, 0, 9, 0, 0], dtype=np.float32)[:, None, None], (5, 4, 4)).copy()
    source, output = tmp_path / 'input.tif', tmp_path / 'output.tif'
    tifffile.imwrite(source, data, photometric='minisblack')
    pipeline = ProcessingPipeline([TemporalAverageStep(n_frames=3), TemporalAverageStep(n_frames=3)])
    result = run_batch(pipeline, [BatchTask('series', source, output_tiff=output)])
    assert result[0].status == 'ok'
    with tifffile.TiffFile(output) as tif:
        actual = np.stack([page.asarray() for page in tif.pages])
    np.testing.assert_allclose(actual[:, 0, 0], [1.5, 2., 3., 2., 1.5])


def test_separate_fixed_pattern_steps_batch_tiff(tmp_path):
    data = np.zeros((3, 4, 4), dtype=np.float32)
    data[:, 1, 1], data[:, 2, 2] = 5., 7.
    source, output = tmp_path / 'input.tif', tmp_path / 'output.tif'
    tifffile.imwrite(source, data, photometric='minisblack')
    def step(x, y):
        return FixedPatternRemovalStep(roi_x=x, roi_y=y, roi_width=1, roi_height=1,
            mode='subtract', baseline_mode='global', threshold_sigma=0)
    pipeline = ProcessingPipeline([step(1, 1), step(2, 2)])
    result = run_batch(pipeline, [BatchTask('series', source, output_tiff=output)])
    assert result[0].status == 'ok'
    with tifffile.TiffFile(output) as tif:
        actual = np.stack([page.asarray() for page in tif.pages])
    np.testing.assert_allclose(actual[:, 1, 1], 0.)
    np.testing.assert_allclose(actual[:, 2, 2], 0.)


def test_temporal_stages_keep_intervening_nonlinear_step_and_preview(app):
    from types import SimpleNamespace
    from src.gui.preprocess.main_window import PreviewWorker
    from src.preprocess.steps.log_transform import LogTransformStep
    from src.preprocess.steps.bc_adjust import BCAdjustStep
    data = np.broadcast_to(np.array([1., 2., 8., 3., 5.], dtype=np.float32)[:, None, None], (5, 3, 3)).copy()
    data[:, 0, 1] *= 2
    first = TemporalAverageStep(n_frames=3, mode='centered')
    inactive = TemporalAverageStep(n_frames=5, enabled=False)
    second = TemporalAverageStep(n_frames=2, mode='trailing')
    pipeline = ProcessingPipeline([first, LogTransformStep(sign='positive'), inactive, second, BCAdjustStep(ref_slice=2)])
    stack = ImageStack(data)
    expected = pipeline.apply(data)
    seq = pipeline.composed_sequence(stack)
    for index in range(5):
        np.testing.assert_allclose(seq.frame(index), expected[index], rtol=1e-6)
    assert seq.ctx['bc_min'] == float(expected[2].min())
    assert seq.ctx['bc_max'] == float(expected[2].max())
    worker = PreviewWorker(SimpleNamespace(stack=stack), pipeline, 2, stack=stack)
    worker.run()
    assert worker.terminal_outcome[0] == 'ready'
    after, ctx = worker.terminal_outcome[1]
    np.testing.assert_allclose(after, expected[2], rtol=1e-6)
    assert ctx['bc_min'] == float(expected[2].min())
    assert ctx['bc_max'] == float(expected[2].max())


def test_temporal_before_fixed_pattern_measures_processed_prefix():
    data = np.zeros((5, 4, 4), dtype=np.float32)
    data[:, 1, 1] = [0., 0., 9., 0., 0.]
    fixed = FixedPatternRemovalStep(roi_x=1, roi_y=1, roi_width=1, roi_height=1,
        mode='subtract', baseline_mode='global', threshold_sigma=0)
    pipeline = ProcessingPipeline([TemporalAverageStep(n_frames=3), fixed])
    assert pipeline.requires_composed_sequence()
    actual = []
    pipeline.apply_streaming_with_temporal(ImageStack(data), on_frame=lambda i, f, ctx: actual.append(f.copy()))
    np.testing.assert_allclose(np.stack(actual), pipeline.apply(data), rtol=1e-6, atol=1e-6)


def test_composed_cancellation_discards_output(tmp_path):
    data = np.broadcast_to(np.array([0, 0, 9, 0, 0], dtype=np.float32)[:, None, None], (5, 4, 4)).copy()
    source, output = tmp_path / 'input.tif', tmp_path / 'output.tif'
    tifffile.imwrite(source, data, photometric='minisblack')
    output.write_bytes(b'original')
    pipeline = ProcessingPipeline([TemporalAverageStep(n_frames=3), TemporalAverageStep(n_frames=3)])
    progress = []
    result = run_batch(pipeline, [BatchTask('series', source, output_tiff=output)], overwrite=True,
        cancel=lambda: bool(progress), on_frame_progress=lambda task, cur, total: progress.append(cur))
    assert result[0].status == 'cancelled'
    assert output.read_bytes() == b'original'



def test_composed_settings_do_not_reuse_old_imaging_cache():
    import hashlib
    import json
    from src.core.imaging import pipeline_sha256
    pipeline = ProcessingPipeline([TemporalAverageStep(n_frames=3), TemporalAverageStep(n_frames=3)])
    text = pipeline.to_json()
    old = hashlib.sha256(json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    assert pipeline_sha256(text) != old
    one = ProcessingPipeline([TemporalAverageStep(n_frames=3)]).to_json()
    old_one = hashlib.sha256(json.dumps(json.loads(one), sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    assert pipeline_sha256(one) == old_one


def test_fixed_pattern_json_and_second_roi_changes_result():
    data = np.zeros((3, 5, 5), dtype=np.float32)
    data[:, 1, 1], data[:, 2, 2], data[:, 3, 3] = 5., 7., 9.
    def step(x, y):
        return FixedPatternRemovalStep(roi_x=x, roi_y=y, roi_width=1, roi_height=1,
            mode='subtract', baseline_mode='global', threshold_sigma=0)
    p = ProcessingPipeline([step(1, 1), step(2, 2)])
    p = ProcessingPipeline.from_json(p.to_json())
    first = p.composed_sequence(ImageStack(data)).frame(0)
    p.steps[1].roi_x = p.steps[1].roi_y = 3
    second = p.composed_sequence(ImageStack(data)).frame(0)
    assert (float(first[2, 2]), float(first[3, 3])) == (0., 9.)
    assert (float(second[2, 2]), float(second[3, 3])) == (7., 0.)


def test_gui_export_thread_composed_tiff_and_preview_agree(tmp_path, app):
    from types import SimpleNamespace
    from src.gui.preprocess.main_window import ExportThread, PreviewWorker
    data = np.broadcast_to(np.array([0, 0, 9, 0, 0], dtype=np.float32)[:, None, None], (5, 4, 4)).copy()
    source, output = tmp_path / 'input.tif', tmp_path / 'output.tif'
    tifffile.imwrite(source, data, photometric='minisblack')
    stack = ImageStack.from_path(source)
    pipeline = ProcessingPipeline([TemporalAverageStep(n_frames=3), TemporalAverageStep(n_frames=3)])
    done, failed = [], []
    worker = ExportThread(pipeline, stack, 0, 'tiff', out_tiff=output)
    worker.done.connect(lambda path, ctx: done.append(path))
    worker.failed.connect(failed.append)
    worker.run()
    assert done and not failed
    with tifffile.TiffFile(output) as tif:
        actual = np.stack([page.asarray() for page in tif.pages])
    np.testing.assert_allclose(actual[:, 0, 0], [1.5, 2., 3., 2., 1.5])
    preview = PreviewWorker(SimpleNamespace(stack=stack), pipeline, 0, stack=stack)
    preview.run()
    assert preview.terminal_outcome[0] == 'ready'
    np.testing.assert_allclose(preview.terminal_outcome[1][0], actual[0])
    stack.close()


def test_composed_legacy_cache_is_not_reused(tmp_path, monkeypatch):
    import hashlib
    import json
    from src.core import imaging
    data = np.broadcast_to(np.array([0, 0, 9, 0, 0], dtype=np.float32)[:, None, None], (5, 4, 4)).copy()
    source = tmp_path / 'input.tif'
    tifffile.imwrite(source, data, photometric='minisblack')
    pipeline = ProcessingPipeline([TemporalAverageStep(n_frames=3), TemporalAverageStep(n_frames=3)])
    text = pipeline.to_json()
    original = imaging.pipeline_sha256
    def legacy(value):
        normalized = json.dumps(json.loads(value), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(normalized.encode('utf-8')).hexdigest()
    with monkeypatch.context() as patch:
        patch.setattr(imaging, 'pipeline_sha256', legacy)
        old = imaging.run_imaging(source, text)
        assert old.ok
        old_dir = old.out_dir
    assert imaging.pipeline_sha256 is original
    assert not imaging.is_cache_valid(source, text, old_dir)
    new = imaging.run_imaging(source, text)
    assert new.ok and not new.from_cache and new.out_dir != old_dir
    assert tifffile.imread(new.out_dir / 'Img000000.tif')[0, 0] == 1.5


def test_mixed_fixed_pattern_modes_use_each_stage_roi():
    rng = np.random.default_rng(417)
    data = rng.uniform(0., 10., size=(4, 16, 16)).astype(np.float32)
    data[:, 4, 4] = 100.
    data[:, 10, 10] = 90.
    first = FixedPatternRemovalStep(roi_x=4, roi_y=4, roi_width=1, roi_height=1,
        mode='subtract', baseline_mode='global', threshold_sigma=0)
    second = FixedPatternRemovalStep(roi_x=10, roi_y=10, roi_width=1, roi_height=1,
        mode='auto_inpaint', threshold_sigma=0)
    pipeline = ProcessingPipeline([first, second])
    streamed = []
    pipeline.apply_streaming(ImageStack(data), on_frame=lambda i, f, ctx: streamed.append(f.copy()))
    np.testing.assert_allclose(np.stack(streamed), pipeline.apply(data), rtol=1e-5, atol=1e-5)


def test_gui_adds_two_temporal_steps_and_exports(tmp_path, app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton
    from src.gui.preprocess.pipeline_panel import PipelinePanel
    from src.gui.preprocess.main_window import ExportThread
    panel = PipelinePanel()
    panel._add_combo.setCurrentIndex(panel._add_combo.findData('時間方向平均'))
    add_button = next(button for button in panel.findChildren(QPushButton) if button.text() == '+')
    QTest.mouseClick(add_button, Qt.MouseButton.LeftButton)
    QTest.mouseClick(add_button, Qt.MouseButton.LeftButton)
    assert len(panel.pipeline.steps) == 2
    assert all(isinstance(step, TemporalAverageStep) for step in panel.pipeline.steps)
    data = np.broadcast_to(np.array([0, 0, 9, 0, 0], dtype=np.float32)[:, None, None], (5, 4, 4)).copy()
    stack = ImageStack(data)
    output = tmp_path / 'gui.tif'
    worker = ExportThread(panel.pipeline, stack, 0, 'tiff', out_tiff=output)
    done = []
    worker.done.connect(lambda path, ctx: done.append(path))
    worker.run()
    assert done
    with tifffile.TiffFile(output) as tif:
        actual = [float(page.asarray()[0, 0]) for page in tif.pages]
    np.testing.assert_allclose(actual, [1.5, 2., 3., 2., 1.5])
    panel.close()


def test_preview_updates_when_second_fixed_roi_changes(app):
    from types import SimpleNamespace
    from src.gui.preprocess.main_window import PreviewWorker
    data = np.zeros((3, 5, 5), dtype=np.float32)
    data[:, 1, 1], data[:, 2, 2], data[:, 3, 3] = 5., 7., 9.
    def step(x, y):
        return FixedPatternRemovalStep(roi_x=x, roi_y=y, roi_width=1, roi_height=1,
            mode='subtract', baseline_mode='global', threshold_sigma=0)
    pipeline = ProcessingPipeline([step(1, 1), step(2, 2)])
    stack = ImageStack(data)
    first = PreviewWorker(SimpleNamespace(stack=stack), pipeline, 0, stack=stack)
    first.run()
    assert first.terminal_outcome[0] == 'ready'
    pipeline.steps[1].roi_x = pipeline.steps[1].roi_y = 3
    second = PreviewWorker(SimpleNamespace(stack=stack), pipeline, 0, stack=stack)
    second.run()
    assert second.terminal_outcome[0] == 'ready'
    a, b = first.terminal_outcome[1][0], second.terminal_outcome[1][0]
    assert (float(a[2, 2]), float(a[3, 3])) == (0., 9.)
    assert (float(b[2, 2]), float(b[3, 3])) == (7., 0.)


def test_composed_temporal_boundaries_match_ordered_whole_array():
    rng = np.random.default_rng(1007)
    data = rng.uniform(0.1, 10., size=(7, 3, 4)).astype(np.float32)
    for first_mode in ('centered', 'trailing'):
        for second_mode in ('centered', 'trailing'):
            for first_count in (2, 3, 4):
                for second_count in (2, 3, 4):
                    pipeline = ProcessingPipeline([
                        TemporalAverageStep(n_frames=first_count, mode=first_mode),
                        TemporalAverageStep(n_frames=second_count, mode=second_mode)])
                    seq = pipeline.composed_sequence(ImageStack(data))
                    actual = np.stack([seq.frame(i) for i in range(len(data))])
                    np.testing.assert_allclose(actual, pipeline.apply(data), rtol=1e-6, atol=1e-6)


def test_nested_temporal_windows_reuse_source_frames():
    class CountingFrames:
        n_frames = 31
        reads = 0
        def get_frame(self, index):
            self.reads += 1
            return np.full((2, 2), index, dtype=np.float32)
    frames = CountingFrames()
    pipeline = ProcessingPipeline([TemporalAverageStep(n_frames=11), TemporalAverageStep(n_frames=11)])
    actual = []
    pipeline.apply_streaming_with_temporal(frames, on_frame=lambda i, frame, ctx: actual.append(frame.copy()))
    assert len(actual) == 31
    assert frames.reads <= 62
