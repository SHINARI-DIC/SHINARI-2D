"""The removed detailed optimizer stays out of the product and its startup."""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

from src.core.optimizer_stage12_settings import SubsetComparisonSettings


ROOT = Path(__file__).resolve().parents[1]
REMOVED_MODULES = (
    "src.core.practical_optimizer",
    "src.core.optimizer_robust_scoring",
    "src.gui.optimizer_choice_policy",
    "src.gui.optimizer_results_dialog",
)


def test_removed_optimizer_modules_are_absent():
    for name in REMOVED_MODULES:
        path = ROOT / (name.replace(".", "/") + ".py")
        assert not path.exists(), path


def test_main_window_import_loads_no_detailed_optimizer_module():
    code = (
        "import json, sys\n"
        "import src.gui.app_window\n"
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith('src.'))))\n"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONUTF8="1")
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=300, check=True,
    )
    loaded = set(json.loads(completed.stdout.strip().splitlines()[-1]))
    assert "src.gui.app_window" in loaded
    assert loaded.isdisjoint(REMOVED_MODULES)
    # The ordinary comparison needs only the panel values and the strain
    # footprint formula at startup; the known-truth generators load lazily.
    assert "src.core.optimizer_stage12_settings" in loaded
    assert "src.core.optimizer_validation" not in loaded


def test_subset_comparison_settings_carry_only_the_four_panel_values():
    names = [field.name for field in dataclasses.fields(SubsetComparisonSettings)]
    assert names == [
        "subset_min", "subset_max", "subset_step", "uniform_n_frames"]
    assert SubsetComparisonSettings() == SubsetComparisonSettings(
        subset_min=9, subset_max=49, subset_step=2, uniform_n_frames=64)
