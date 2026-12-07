"""Tests for channel label normalization and the package's private imports."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from openmind_core.channels import normalize_label

SRC = Path(__file__).resolve().parents[1] / "src" / "openmind_core"


@pytest.mark.parametrize(
    "label", ["FC3", "fc3", "Fc3.", "EEG FC3", " FC3 ", "EEG Fc3.", "eeg FC3", "Eeg FC3"]
)
def test_spellings_of_a_label_share_a_key(label: str) -> None:
    assert normalize_label(label) == normalize_label("FC3") == "fc3"


def test_different_labels_keep_different_keys() -> None:
    assert normalize_label("C3") != normalize_label("CP3")
    assert normalize_label("Cz") == normalize_label("CZ")


def _module_name(path: Path) -> str:
    """``src/openmind_core/online/decoder.py`` -> ``openmind_core.online.decoder``."""
    parts = ("openmind_core", *path.relative_to(SRC).with_suffix("").parts)
    return ".".join(parts).removesuffix(".__init__")


def test_no_private_name_is_imported_across_modules() -> None:
    offenders = []
    for path in SRC.rglob("*.py"):
        here = _module_name(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            module = (node.module or "") if isinstance(node, ast.ImportFrom) else ""
            if module.startswith("openmind_core") and module != here:
                offenders += [
                    f"{path.relative_to(SRC)}: {module}.{alias.name}"
                    for alias in node.names
                    if alias.name.startswith("_") and not alias.name.startswith("__")
                ]
    assert offenders == []


def test_eeg_without_a_space_is_not_a_prefix() -> None:
    assert normalize_label("EEGFC3") == "eegfc3"
