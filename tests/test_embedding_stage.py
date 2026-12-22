"""Embedding stages: float32 vectors in memory, no-op runs skip the push,
shared update-mode flags."""
from __future__ import annotations

import io

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from rich.console import Console

import semantic_embedding as text
import semantic_embedding_images as images
from _embedding_columns import build_embedding_array, column_vectors, same_vector


class FakeEncoder:
    providers = ["FakeExecutionProvider"]

    def __init__(self):
        self.calls = 0

    def token_lengths(self, texts):
        return [len(t) for t in texts]

    def encode(self, texts):
        self.calls += 1
        return np.full((len(texts), 768), 1 / np.sqrt(768), np.float32)

    def encode_image(self, image):
        self.calls += 1
        return np.full(768, 1 / np.sqrt(768), np.float32)


def run(monkeypatch, module, ds, tmp_path, argv, encoder=None):
    pushed, encoder = [], encoder or FakeEncoder()
    monkeypatch.setattr(module, "console", Console(file=io.StringIO()))
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(module, "ensure_hf_token", lambda **kwargs: "offline-placeholder")
    monkeypatch.setattr(module, "load_encoder", lambda args, token: encoder)
    monkeypatch.setattr(module, "load_hub_dataset", lambda *args, **kwargs: ds)
    monkeypatch.setattr(module, "push_dataset", lambda d, **kwargs: pushed.append(d) or True)
    monkeypatch.setattr("sys.argv", ["stage", *argv])
    if module is images:
        monkeypatch.setattr(module, "download_image", lambda url: url.encode())
        monkeypatch.setattr(module, "decode_image", lambda raw: raw)
    return module.main(), pushed, encoder


def test_build_embedding_array_matches_the_list_conversion():
    rows = [np.array([0.5, 0.25], np.float32), None, [], [0.0, 0.0], [1e-8, 3.0], np.zeros(0)]
    expected = pa.array([[0.5, 0.25], None, None, None, [1e-8, 3.0], None], type=pa.list_(pa.float32()))
    built = build_embedding_array(rows)
    assert built.type == pa.list_(pa.float32())
    assert built.equals(expected)
    assert build_embedding_array([None, []]).equals(pa.array([None, None], type=pa.list_(pa.float32())))


def test_column_vectors_reads_float32_views_and_nulls():
    ds = Dataset.from_dict({"o:id": ["1", "2", "3"],
                            "embedding_OCR": pa.array([[0.5, 0.25], None, [1.0, 2.0]],
                                                      type=pa.list_(pa.float32()))})
    ds = ds.select([2, 0, 1])  # an indices mapping must be honoured
    vectors = column_vectors(ds, "embedding_OCR")
    assert [None if v is None else v.tolist() for v in vectors] == [[1.0, 2.0], [0.5, 0.25], None]
    assert vectors[0].dtype == np.float32
    assert column_vectors(ds, "absent") == [None, None, None]


def test_unchanged_run_skips_the_push(monkeypatch, tmp_path):
    ds = Dataset.from_dict({"o:id": ["1"], "OCR": ["source text"]})
    code, pushed, _ = run(monkeypatch, text, ds, tmp_path, ["--config", "articles", "--update-mode", "all"])
    assert code == 0 and len(pushed) == 1
    code, again, encoder = run(monkeypatch, text, pushed[0], tmp_path,
                               ["--config", "articles", "--update-mode", "missing"])
    assert code == 0
    assert again == []  # nothing to commit
    assert encoder.calls == 0  # nothing to embed: the encoder is never loaded


def test_identical_full_rerun_keeps_neighbours_and_skips_the_push(monkeypatch, tmp_path):
    ds = Dataset.from_dict({"o:id": ["1", "2"], "OCR": ["source text", "other text"]})
    code, pushed, _ = run(monkeypatch, text, ds, tmp_path, ["--config", "articles", "--update-mode", "all"])
    assert code == 0 and len(pushed) == 1
    with_neighbours = pushed[0].add_column("related_articles", ["2:0.9000", "1:0.9000"])
    code, again, encoder = run(monkeypatch, text, with_neighbours, tmp_path,
                               ["--config", "articles", "--update-mode", "all"])
    assert code == 0
    assert encoder.calls > 1  # the vectors really were recomputed
    assert again == []  # ...and matched, so neither they nor the neighbours changed


def test_changed_vector_still_invalidates_neighbours(monkeypatch, tmp_path):
    ds = Dataset.from_dict({"o:id": ["1", "2"], "OCR": ["source text", "other text"]})
    _, pushed, _ = run(monkeypatch, text, ds, tmp_path, ["--config", "articles", "--update-mode", "all"])
    vectors = list(pushed[0]["embedding_OCR"])
    vectors[0] = [0.5] * 768
    stale = (pushed[0].remove_columns(["embedding_OCR"])
             .add_column("embedding_OCR", vectors)
             .add_column("related_articles", ["2:0.9000", "1:0.9000"]))
    code, again, _ = run(monkeypatch, text, stale, tmp_path, ["--config", "articles", "--update-mode", "all"])
    assert code == 0 and len(again) == 1
    assert list(again[0]["related_articles"]) == [None, None]


def test_identical_image_rerun_skips_the_push(monkeypatch, tmp_path):
    ds = Dataset.from_dict({"o:id": ["1", "2"], "image_url": ["one", "two"]})
    code, pushed, _ = run(monkeypatch, images, ds, tmp_path, ["--update-mode", "all"])
    assert code == 0 and len(pushed) == 1
    code, again, encoder = run(monkeypatch, images, pushed[0], tmp_path, ["--update-mode", "all"])
    assert code == 0
    assert encoder.calls > 1
    assert again == []
    assert list(tmp_path.glob("*.sqlite3")) == []  # the cache is cleared like after a push


class HashEncoder(FakeEncoder):
    """A distinct vector per input, optionally with noise in the last bits."""

    def __init__(self, noise=0.0, fail_on=()):
        super().__init__()
        self.noise, self.fail_on = noise, fail_on

    def _vector(self, value):
        import zlib

        rng = np.random.default_rng(zlib.crc32(str(value).encode()))
        vector = rng.normal(size=768)
        vector[0] += self.noise
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    def encode(self, texts):
        self.calls += 1
        if any(bad in t for t in texts for bad in self.fail_on):
            raise RuntimeError("inference failed")
        return np.stack([self._vector(t) for t in texts])

    def encode_image(self, image):
        self.calls += 1
        return self._vector(image)


TEXT_ALL = ["--config", "articles", "--update-mode", "all"]


def test_float_noise_rewrites_nothing_and_keeps_neighbours(monkeypatch, tmp_path):
    """A re-embed on another machine differs in the last bits only; that used to
    rewrite the column and wipe every neighbour list."""
    ds = Dataset.from_dict({"o:id": ["1", "2"], "OCR": ["un", "deux"], "image_url": ["a", "b"]})
    for module, argv, column in ((text, TEXT_ALL, "embedding_OCR"),
                                 (images, ["--update-mode", "all"], "embedding_image")):
        _, pushed, _ = run(monkeypatch, module, ds, tmp_path, argv, HashEncoder())
        stored = pushed[0].add_column("related_articles", ["2:0.9000", "1:0.9000"])
        noisy = HashEncoder(noise=1e-5)
        assert not np.array_equal(noisy._vector("x"), HashEncoder()._vector("x"))
        code, again, encoder = run(monkeypatch, module, stored, tmp_path, argv, noisy)
        assert code == 0 and encoder.calls > 1, column
        assert again == [], column


def test_same_vector_compares_direction_and_length():
    unit = np.full(768, 1 / np.sqrt(768), np.float32)
    assert same_vector(unit, unit + np.float32(1e-7))
    assert not same_vector(unit * 0.98, unit)  # a pooled mean that was never normalized
    nudged = unit.copy()
    nudged[0] += 0.01
    assert not same_vector(unit, nudged)
    assert not same_vector(unit, unit[:-1])
    assert same_vector(None, []) and not same_vector(None, unit)


def test_a_failed_download_keeps_the_proven_vector(monkeypatch, tmp_path):
    """--allow-partial used to null a good vector because the server was down."""
    ds = Dataset.from_dict({"o:id": ["1", "2", "3"], "image_url": ["one", "two", "three"]})
    _, pushed, _ = run(monkeypatch, images, ds, tmp_path, ["-y"], HashEncoder())
    stored = pushed[0]
    # Row 3's vector came from another configuration: it cannot be vouched for.
    stored = stored.remove_columns("embedding_image_config_hash").add_column(
        "embedding_image_config_hash", [*stored["embedding_image_config_hash"][:2], "older"])

    def main(served, argv):
        run(monkeypatch, images, stored, tmp_path, [])  # installs the stubs
        pushes = []
        monkeypatch.setattr(images, "push_dataset", lambda d, **k: pushes.append(d) or True)
        monkeypatch.setattr(images, "download_image", served.get)
        monkeypatch.setattr("sys.argv", ["stage", *argv])
        return images.main(), pushes

    served = {"one": None, "two": b"new picture", "three": None}
    code, pushes = main(served, ["-y"])
    assert (code, pushes) == (1, [])  # still fails closed by default
    code, pushes = main(served, ["-y", "--allow-partial"])
    assert code == 0
    out = pushes[0]
    assert out["embedding_image"][0] == stored["embedding_image"][0]
    for name in ("embedding_image_input_hash", "embedding_image_config_hash", "embedding_image_config_json"):
        assert out[name][0] == stored[name][0]
    assert out["embedding_image"][1] != stored["embedding_image"][1]
    assert out["embedding_image"][2] is None and out["embedding_image_input_hash"][2] is None
    assert list(tmp_path.glob("*.sqlite3"))  # partial push: finished work stays for the retry


def test_downloads_retry_transient_errors_only(monkeypatch):
    import io as _io
    import urllib.error

    outcomes, slept = [], []

    def urlopen(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _io.BytesIO(outcome)

    monkeypatch.setattr(images.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", slept.append)
    http = lambda code: urllib.error.HTTPError("u", code, "x", {}, None)  # noqa: E731
    outcomes[:] = [http(503), TimeoutError("slow"), b"picture"]
    assert images.download_image("https://example.org/a.jpg") == b"picture"
    assert slept == [1, 2]
    outcomes[:] = [http(404), b"never asked for"]
    assert images.download_image("https://example.org/a.jpg") is None
    assert slept == [1, 2] and len(outcomes) == 1
    outcomes[:] = [ConnectionResetError()] * 9
    assert images.download_image("https://example.org/a.jpg") is None
    assert len(outcomes) == 5  # four attempts, then the row is reported as failed


def test_a_partial_text_push_keeps_the_cache_for_the_failed_rows(monkeypatch, tmp_path):
    """A row with one failed chunk is pushed empty; deleting the cache threw
    away its finished chunks."""
    long_row = " ".join(["mot"] * 3000) + " panne"  # several chunks; the last one fails
    ds = Dataset.from_dict({"o:id": ["1", "2"], "OCR": [long_row, "court"]})
    argv = [*TEXT_ALL, "--batch-tokens", "1", "--allow-partial"]
    code, pushed, _ = run(monkeypatch, text, ds, tmp_path, argv, HashEncoder(fail_on=["panne"]))
    assert code == 0
    assert [v is None for v in pushed[0]["embedding_OCR"]] == [True, False]
    assert len(list(tmp_path.glob("*.sqlite3"))) == 1
    code, pushed, encoder = run(monkeypatch, text, pushed[0], tmp_path,
                                ["--config", "articles", "-y", "--batch-tokens", "1"], HashEncoder())
    assert code == 0 and pushed[0]["embedding_OCR"][0] is not None
    assert encoder.calls == 2  # probe + the one chunk that had failed
    assert not list(tmp_path.glob("*.sqlite3"))


@pytest.mark.parametrize("module, argv", [(text, TEXT_ALL), (images, ["--update-mode", "all"])])
def test_dry_run_plans_without_loading_the_encoder(monkeypatch, tmp_path, module, argv):
    ds = Dataset.from_dict({"o:id": ["1"], "OCR": ["texte"], "image_url": ["one"]})
    code, pushed, encoder = run(monkeypatch, module, ds, tmp_path, [*argv, "--dry-run"])
    output = module.console.file.getvalue()
    assert (code, pushed, encoder.calls) == (0, [], 0)
    assert "need embedding" in output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("module, argv, column", [
    (text, TEXT_ALL, "embedding_OCR"), (images, ["--update-mode", "all"], "embedding_image")])
def test_a_full_recompute_is_confirmed_on_a_terminal(monkeypatch, tmp_path, module, argv, column):
    import _common

    ds = Dataset.from_dict({"o:id": ["1"], "OCR": ["texte"], "image_url": ["one"], column: [[0.1] * 768]})
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr(_common.Confirm, "ask", lambda *a, **k: False)
    code, pushed, encoder = run(monkeypatch, module, ds, tmp_path, argv)
    assert (code, pushed, encoder.calls) == (0, [], 0)
    code, pushed, _ = run(monkeypatch, module, ds, tmp_path, [*argv, "-y"])
    assert code == 0 and len(pushed) == 1


def test_retired_column_alone_still_pushes(monkeypatch, tmp_path):
    ds = Dataset.from_dict({"o:id": ["1"], "abstract": ["résumé"]})
    code, pushed, _ = run(monkeypatch, text, ds, tmp_path, ["--config", "references", "--update-mode", "all"])
    stale = pushed[0].add_column("embedding_OCR", [[0.1] * 768])
    code, again, _ = run(monkeypatch, text, stale, tmp_path, ["--config", "references", "-y"])
    assert code == 0 and len(again) == 1
    assert "embedding_OCR" not in again[0].column_names


def test_changed_columns_detects_values_and_membership():
    before = Dataset.from_dict({"o:id": ["1"], "a": ["x"], "gone": [1]})
    after = Dataset.from_dict({"o:id": ["1"], "a": ["y"]})
    assert text.changed_columns(before, after, ["a"]) == ["a", "gone"]
    assert text.changed_columns(before, before, ["a"]) == []


def test_text_stage_accepts_shared_yes_flag(monkeypatch, tmp_path):
    ds = Dataset.from_dict({"o:id": ["1"], "OCR": ["texte"]})
    code, pushed, _ = run(monkeypatch, text, ds, tmp_path, ["--config", "articles", "-y"])
    assert code == 0 and pushed[0]["embedding_OCR"][0] is not None


@pytest.mark.parametrize("argv", [[], ["-y"]])
def test_image_stage_defaults_to_missing_when_headless(monkeypatch, tmp_path, argv):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    ds = Dataset.from_dict({"o:id": ["1"], "image_url": ["one"]})
    code, pushed, _ = run(monkeypatch, images, ds, tmp_path, argv)
    assert code == 0
    assert len(pushed[0]["embedding_image"][0]) == 768
    assert pushed[0].column_names.index("embedding_image") == pushed[0].column_names.index("image_url") + 1
