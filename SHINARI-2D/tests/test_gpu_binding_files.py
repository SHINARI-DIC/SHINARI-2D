"""CPU-only contracts for the files bound to GPU qualification."""

from pathlib import Path

import pytest

from src.core import gpu_execution


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FILES = (
    "src/core/dic_engine.py",
    "src/core/carryover_review.py",
    "src/core/progressive_dic.py",
    "src/core/global_motion.py",
    "src/core/gpu_execution.py",
    "src/gpu/__init__.py",
    "src/gpu/device_lock.py",
    "src/gpu/provider.py",
    "src/gpu/worker_client.py",
    "src/gpu/sampling_probe.py",
    "src/gpu_worker/pyproject.toml",
    "src/gpu_worker/requirements-gpu.lock",
)
UNRELATED_FILES = (
    "src/version.py",
    "src/gui/app_window.py",
    "setup.ps1",
    "scripts/gpu_selfcheck.py",
)


def _copy_product_tree(tmp_path):
    for relative in EXPECTED_FILES + UNRELATED_FILES:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((REPO_ROOT / relative).read_bytes())
    return tmp_path


def test_binding_list_includes_progressive_product_semantics():
    assert gpu_execution._PRODUCT_QUALIFICATION_FILES == EXPECTED_FILES
    names = {source.name for source in (REPO_ROOT / "src" / "gpu").glob("*.py")}
    assert names == {
        "__init__.py", "device_lock.py", "provider.py",
        "worker_client.py", "sampling_probe.py",
    }
    assert all(f"src/gpu/{name}" in EXPECTED_FILES for name in names)


def test_bound_files_exist():
    assert all((REPO_ROOT / relative).is_file() for relative in EXPECTED_FILES)


def test_unrelated_files_do_not_change_the_hash(tmp_path):
    copied = _copy_product_tree(tmp_path)
    original = gpu_execution._product_integration_hash(copied)
    for relative in UNRELATED_FILES:
        source = copied / relative
        source.write_bytes(source.read_bytes() + b"\n")
        assert gpu_execution._product_integration_hash(copied) == original


@pytest.mark.parametrize("relative", EXPECTED_FILES)
def test_each_bound_file_changes_the_hash(tmp_path, relative):
    copied = _copy_product_tree(tmp_path)
    original = gpu_execution._product_integration_hash(copied)
    source = copied / relative
    source.write_bytes(source.read_bytes() + b"\n")
    assert gpu_execution._product_integration_hash(copied) != original


def test_hash_does_not_depend_on_the_version(tmp_path):
    copied = _copy_product_tree(tmp_path)
    original = gpu_execution._product_integration_hash(copied)
    (copied / "src" / "version.py").unlink()
    assert gpu_execution._product_integration_hash(copied) == original


def test_installation_binding_survives_public_metadata_and_newlines_but_binds_code_and_dependencies(tmp_path):
    product = _copy_product_tree(tmp_path)

    def signature():
        return gpu_execution._product_integration_hash(product, installation=True)

    original = signature()
    code = product / "src/core/dic_engine.py"
    original_code = code.read_bytes().replace(b"\r\n", b"\n")
    code.write_bytes(original_code.replace(b"\n", b"\r\n"))
    metadata = product / "src/gpu_worker/pyproject.toml"
    text = metadata.read_text(encoding="utf-8").replace(
        'description = "', 'description = "Package metadata test: ', 1,
    )
    if "[project.urls]" in text:
        text = text.replace("[project.urls]", '[project.urls]\nExample = "https://example.org"', 1)
    else:
        text += '\n[project.urls]\nExample = "https://example.org"\n'
    metadata.write_text(text, encoding="utf-8")
    assert signature() == original
    code.write_bytes(original_code + b"\nimport sys\n")
    assert signature() != original
    code.write_bytes(original_code)
    metadata.write_text(text.replace("dependencies = [", 'dependencies = [\n  "new-runtime-dependency",'), encoding="utf-8")
    assert signature() != original
