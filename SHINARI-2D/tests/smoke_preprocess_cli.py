"""Smoke test for the image-preprocessing batch command.

Creates two synthetic TIFF series and a pipeline JSON, then calls the
command's main function for a dry run and processing. Checks return codes
and the presence of TIFF and AVI outputs.

Included in ``scripts/run_tests.ps1 -Smoke``.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

# Allow direct execution to import the command and product modules.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "scripts"))

import preprocess_batch as batch_cli  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="batchcli_smoke_") as temporary:
        return _run(Path(temporary))


def _run(tmp: Path) -> int:
    bg = tmp / "background.tif"
    tifffile.imwrite(str(bg), np.full((6, 6), 2.0, dtype=np.float32))

    for series_name in ("series_a", "series_b"):
        seq = tmp / "group_a" / series_name / "tif"
        seq.mkdir(parents=True)
        for i in range(3):
            tifffile.imwrite(
                str(seq / f"Img{i:06d}.tif"),
                np.full((6, 6), 4.0, dtype=np.float32),
            )

    preset = tmp / "preset.json"
    preset_data = {
        "schema_version": "1.0",
        "steps": [
            {
                "name": "i0_correction",
                "enabled": True,
                "params": {"bg_path": str(bg).replace("\\", "/")},
            },
            {
                "name": "outlier_removal",
                "enabled": True,
                "params": {"radius": 1, "threshold": 1.0, "which": "Bright"},
            },
            {
                "name": "bc_adjust",
                "enabled": True,
                "params": {
                    "roi_x": 0, "roi_y": 0,
                    "roi_width": 4, "roi_height": 4,
                    "ref_slice": 0,
                },
            },
        ],
    }
    preset.write_text(json.dumps(preset_data, indent=2), encoding="utf-8")

    print("=== dry-run ===")
    ret = batch_cli.main([
        "--preset", str(preset),
        "--three-level-root", str(tmp),
        "--group", "group_a",
        "--filter", "series_",
        "--fps", "30",
        "--dry-run",
    ])
    print(f"dry-run exit={ret}")
    if ret != 0:
        return ret

    print("=== execute ===")
    ret = batch_cli.main([
        "--preset", str(preset),
        "--three-level-root", str(tmp),
        "--group", "group_a",
        "--filter", "series_",
        "--fps", "30",
        "--overwrite",
        "--log", str(tmp / "batch.log"),
    ])
    print(f"run exit={ret}")
    if ret != 0:
        return ret

    # Check that each series produced both output files.
    for series_name in ("series_a", "series_b"):
        out_dir = tmp / "group_a" / series_name
        tif_out = out_dir / f"{series_name}_edited_tif.tif"
        avi_out = out_dir / f"{series_name}_edited.avi"
        assert tif_out.exists(), tif_out
        assert avi_out.exists(), avi_out
        print(f"  {series_name}: tif={tif_out.stat().st_size}B, avi={avi_out.stat().st_size}B")

    print("CLI smoke test OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
