"""Submitted-job status and reachable method citations in all three manual languages."""

from pathlib import Path
from types import SimpleNamespace
import re

import pytest

from src.gui.batch_panel import BatchAnalysisPanel
from src.gui.help_text import get_help
from src.i18n import tr


def _panel(parallel):
    changes = []
    panel = SimpleNamespace(
        _accept_current_worker_signal=lambda: True,
        _row_map=[0], _is_parallel=parallel, _completed_count=0,
        _jobs=[SimpleNamespace(path=Path("input.tif"))],
        _set_row_status=lambda row, text, color: changes.append(text),
        _lbl_status=SimpleNamespace(setText=lambda text: None),
        _job_pct={0: 0}, _job_terminal_states={},
        _update_overall_progress=lambda: None,
    )
    panel._batch_plan_device = ""
    panel._set_execution_status = lambda status: BatchAnalysisPanel._set_execution_status(panel, status)
    return panel, changes


def test_parallel_submission_does_not_claim_actual_start_and_progress_confirms_it():
    panel, changes = _panel(True)
    BatchAnalysisPanel._on_job_started(panel, 0)
    assert changes == [tr("待機・処理中")]
    BatchAnalysisPanel._on_job_progress(panel, 0, 10)
    assert changes[-1] == tr("実行中")


def test_serial_start_keeps_actual_running_status():
    panel, changes = _panel(False)
    BatchAnalysisPanel._on_job_started(panel, 0)
    assert changes == [tr("実行中")]


@pytest.mark.parametrize("terminal", ["finished", "error", "stopped"])
def test_delayed_parallel_progress_does_not_overwrite_terminal_status(terminal):
    panel, changes = _panel(True)
    panel._job_terminal_states[0] = terminal
    BatchAnalysisPanel._on_job_progress(panel, 0, 10)
    assert changes == []


def test_manuals_have_matching_reachable_reference_links_in_all_languages():
    # Japanese, English and French carry the same citations.
    manuals = [get_help("detailed", language) for language in ("ja", "en", "fr")]
    reference_links = []
    for manual in manuals:
        assert '<a href="#method-references">' in manual
        section = manual.split('<a name="method-references"></a>', 1)[1]
        section = section.split('<a name="sec-a"></a>', 1)[0]
        assert '<h3>31.1 ' in section
        reference_links.append(re.findall(r'href="(https://[^"]+)"', section))
    assert all(links == reference_links[0] for links in reference_links[1:])
    assert len(reference_links[0]) == 6
    assert 'https://doi.org/10.1016/j.softx.2019.100391' in reference_links[0]
    # The second-order shape function and its IC-GN (§7 Shape function).
    assert 'https://doi.org/10.1007/BF02326485' in reference_links[0]
    assert 'https://doi.org/10.1016/j.optlaseng.2014.05.013' in reference_links[0]
    for manual in manuals:
        assert len(re.findall(r'<a name="sec-\d+"', manual)) == 31
