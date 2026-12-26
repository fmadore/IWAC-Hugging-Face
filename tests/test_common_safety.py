"""ID alignment and local-mirror integrity regressions."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess

import pandas as pd
import pytest
from datasets import Dataset
from rich.console import Console

import _common


def test_add_columns_aligns_by_id_not_row_position():
    ds = Dataset.from_dict({"o:id": ["2", "1"], "title": ["b", "a"]})
    values = pd.DataFrame({"o:id": ["1", "2"], "score": [10, 20]})
    updated = _common.add_columns_by_id(ds, values)
    assert updated["score"] == [20, 10]


def test_add_columns_rejects_id_set_mismatch():
    ds = Dataset.from_dict({"o:id": ["1", "2"]})
    values = pd.DataFrame({"o:id": ["1", "3"], "score": [10, 30]})
    with pytest.raises(ValueError, match="ID mismatch"):
        _common.add_columns_by_id(ds, values)


def _write_manifest(root, csv_bytes: bytes, *, digest: str | None = None, rows: int = 1):
    data_dir = root / "data"
    data_dir.mkdir()
    path = data_dir / "iwac_articles.csv"
    path.write_bytes(csv_bytes)
    sha = digest or hashlib.sha256(csv_bytes).hexdigest()
    (data_dir / "mirror_manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "revision": "abc123",
        "repository": "owner/repo",
        "configs": {
            "articles": {
                "file": path.name,
                "rows": rows,
                "columns": 2,
                "sha256": sha,
            }
        },
    }), encoding="utf-8")


def test_default_csv_mirror_requires_matching_hash(monkeypatch, tmp_path):
    payload = b"o:id,title\n1,hello\n"
    _write_manifest(tmp_path, payload)
    monkeypatch.setattr(_common, "REPO_ROOT", tmp_path)
    frame = _common.load_subset_dataframe("owner/repo", "articles", source="csv")
    assert frame.attrs["iwac_source_revision"] == "abc123"


def test_default_csv_mirror_rejects_mixed_files(monkeypatch, tmp_path):
    _write_manifest(tmp_path, b"o:id,title\n1,hello\n", digest="0" * 64)
    monkeypatch.setattr(_common, "REPO_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="hash mismatch"):
        _common.load_subset_dataframe("owner/repo", "articles", source="csv")


def test_multi_subset_read_rejects_revision_change(monkeypatch, tmp_path):
    _write_manifest(tmp_path, b"o:id,title\n1,hello\n")
    monkeypatch.setattr(_common, "REPO_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="revision changed"):
        _common.load_subset_dataframe(
            "owner/repo", "articles", source="csv", revision="older"
        )


def test_parquet_mirror_round_trip_keeps_types(monkeypatch, tmp_path):
    """Writer → manifest → loader, offline. The CSV mirror turned nullable ints
    into floats and embeddings into JSON strings; the parquet one keeps both."""
    import importlib.util
    from pathlib import Path

    import pyarrow as pa

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("_mirror_ut", root / "data" / "fetch_datasets.py")
    mirror = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mirror)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    table = pa.table({
        "o:id": ["1", "2"],
        "lda_topic_id": pa.array([3, None], pa.int64()),
        "embedding_OCR": pa.array([[0.5, 0.25], None], pa.list_(pa.float32())),
    })
    monkeypatch.setattr(mirror, "DATA_DIR", data_dir)
    monkeypatch.setattr(mirror, "ALL_CONFIGS", ("articles",))
    monkeypatch.setattr(mirror, "get_repo_revision", lambda *a, **k: "rev1")
    monkeypatch.setattr(mirror, "load_dataset", lambda *a, **k: Dataset(table))
    assert mirror.main(dataset_id="owner/repo", label="public", fmt="parquet") == 0

    manifest = json.loads((data_dir / "mirror_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["configs"]["articles"]["file"] == "iwac_articles.parquet"

    monkeypatch.setattr(_common, "REPO_ROOT", tmp_path)
    frame = _common.load_subset_dataframe(
        "owner/repo", "articles", source="local",
        columns=["o:id", "lda_topic_id", "embedding_OCR", "absent"],
    )
    assert frame.attrs["iwac_source_revision"] == "rev1"
    assert str(frame["lda_topic_id"].dtype) == "Int64"
    assert list(frame["embedding_OCR"][0]) == [0.5, 0.25]
    assert "absent" not in frame.columns


def test_run_manifest_records_provenance(tmp_path):
    import argparse

    out = tmp_path / "result.csv"
    out.write_text("a,b\n1,2\n", encoding="utf-8")
    latest = _common.write_run_manifest(
        tmp_path, script="demo", repo_id="owner/repo", revision="rev9",
        args=argparse.Namespace(config="articles", seed=42),
        outputs=[out], inputs={"model_dir": "lda_model_articles"},
    )
    record = json.loads(latest.read_text(encoding="utf-8"))
    assert record["dataset"] == {"repository": "owner/repo", "revision": "rev9"}
    assert record["arguments"] == {"config": "articles", "seed": 42}
    assert record["outputs"]["result.csv"]["sha256"] == hashlib.sha256(
        out.read_bytes()
    ).hexdigest()
    assert "sha" in record["code"] and "dirty" in record["code"]
    assert len(list((tmp_path / "runs").glob("demo_*.json"))) == 1


# --- pushing ----------------------------------------------------------------

def test_push_without_a_known_baseline_is_refused(monkeypatch):
    """Most transformations drop the attached revision; the gateway would then
    skip its lost-update check without a word."""
    calls = []
    monkeypatch.setattr(_common, "push_dataset_verified",
                        lambda *a, **k: calls.append(k["expected_revision"]))
    ds = Dataset.from_dict({"o:id": ["1"]})
    common = dict(repo_id="owner/repo", config_name="articles", token="t", commit_message="m",
                  console=Console(file=io.StringIO()))
    assert _common.push_dataset(ds, **common) is False
    assert calls == []
    assert _common.push_dataset(ds, **common, allow_unpinned=True) is True
    assert _common.push_dataset(ds, **common, expected_revision="abc") is True
    ds._iwac_source_revision = "def"
    assert _common.push_dataset(ds, **common) is True
    assert calls == [None, "abc", "def"]


# --- choosing a subset ------------------------------------------------------

def test_available_configs_come_from_the_repository(monkeypatch):
    monkeypatch.setattr(_common, "get_repo_configs", lambda repo, token=None: {"articles", "index", "images"})
    assert _common.get_available_configs("o/r", token=None, fallback=["images", "articles", "documents"]) == [
        "images", "articles"]
    assert _common.get_available_configs("o/r", token=None, fallback=["documents"]) == ["documents"]

    def unreadable(repo, token=None):
        raise _common.HubBaselineUnavailableError("offline")

    monkeypatch.setattr(_common, "get_repo_configs", unreadable)
    assert _common.get_available_configs("o/r", token=None, fallback=["images"]) == ["images"]


def test_a_headless_run_without_config_exits_with_a_message(monkeypatch):
    buffer = io.StringIO()

    def no_terminal(*args, **kwargs):
        raise EOFError

    monkeypatch.setattr(_common.IntPrompt, "ask", no_terminal)
    with pytest.raises(SystemExit) as stopped:
        _common.choose_config(["articles", "documents"], console=Console(file=buffer))
    assert stopped.value.code == 2
    assert "--config" in buffer.getvalue()


# --- local CSV mirror -------------------------------------------------------

def test_csv_mirror_reads_dates_and_ids_as_text(monkeypatch, tmp_path):
    """Year-only dates with a blank beside them came back as 1995.0."""
    payload = b"o:id,pub_date,subject_ids,nb_pages\n1,1995,42,3\n2,,,\n"
    _write_manifest(tmp_path, payload, rows=2)
    monkeypatch.setattr(_common, "REPO_ROOT", tmp_path)
    frame = _common.load_subset_dataframe("owner/repo", "articles", source="csv")
    assert frame["pub_date"][0] == "1995" and frame["subject_ids"][0] == "42"
    assert frame["pub_date"].isna().tolist() == frame["subject_ids"].isna().tolist() == [False, True]
    assert frame["nb_pages"][0] == 3  # other columns are still inferred
    subset = _common.load_subset_dataframe("owner/repo", "articles", source="csv",
                                           columns=["o:id", "subject_ids", "absent"])
    assert list(subset.columns) == ["o:id", "subject_ids"]


def test_csv_mirror_deserializes_private_fields_lists(monkeypatch, tmp_path):
    payload = b'o:id,private_fields\n1,"[""identifier"", ""pub_date""]"\n2,"[]"\n3,\n'
    _write_manifest(tmp_path, payload, rows=3)
    monkeypatch.setattr(_common, "REPO_ROOT", tmp_path)
    frame = _common.load_subset_dataframe("owner/repo", "articles", source="csv")
    assert frame["private_fields"].tolist() == [["identifier", "pub_date"], [], []]


# --- code provenance --------------------------------------------------------

def _git(*argv, cwd):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *argv],
                   cwd=cwd, check=True, capture_output=True)


def test_code_state_ignores_a_repository_around_the_workspace(monkeypatch, tmp_path):
    """The SHA of whatever repository holds IWAC_WORK_DIR is not our code's."""
    _git("init", "-q", cwd=tmp_path)
    _git("commit", "-q", "--allow-empty", "-m", "unrelated", cwd=tmp_path)
    unrelated = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True,
                               capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(_common, "REPO_ROOT", tmp_path)
    assert _common._git_state()["sha"] != unrelated
    # Installed in a virtualenv inside that repository: no checkout of our code.
    installed = tmp_path / "venv" / "site-packages"
    installed.mkdir(parents=True)
    monkeypatch.setattr(_common, "_SOURCE_ROOT", installed)
    assert _common._git_state() == {"sha": None, "dirty": None, "checkout": False}
    # Itself the top level of a checkout: reported.
    monkeypatch.setattr(_common, "_SOURCE_ROOT", tmp_path.resolve())
    assert _common._git_state() == {"sha": unrelated, "dirty": False, "checkout": True}
