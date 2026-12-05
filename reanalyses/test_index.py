"""Every reanalysis folder has a valid summary.yaml (schema in reanalyses/README.md)."""
import importlib.util
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("reanalyses_build_index", HERE / "build_index.py")
bi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bi)

FOLDERS = bi.folders()


@pytest.mark.parametrize("folder", FOLDERS, ids=[f.name for f in FOLDERS])
def test_summary_is_valid(folder):
    assert bi.validate(folder) == []


def test_dois_are_unique():
    dois = [bi.load(f)["doi"] for f in FOLDERS]
    dupes = {d for d in dois if dois.count(d) > 1}
    assert not dupes, f"same DOI in more than one folder: {dupes}"


def test_template_has_every_field():
    d = yaml.safe_load((HERE / "TEMPLATE" / "summary.yaml").read_text())
    assert set(bi.REQUIRED) <= set(d)


def test_index_builds(tmp_path, monkeypatch):
    monkeypatch.setattr(bi, "HERE", tmp_path)
    bi.write_index([bi.load(f) for f in FOLDERS])
    text = (tmp_path / "INDEX.md").read_text()
    for f in FOLDERS:
        assert f"[{f.name}]" in text
