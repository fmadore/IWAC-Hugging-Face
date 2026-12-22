import math

import pytest

from _embedding_utils import (
    average_embeddings,
    cache_fingerprint,
    delete_cache,
    is_empty_embedding,
    iter_cache,
    load_cache,
    save_cache,
)


class TestAverageEmbeddings:
    def test_single_vector_passthrough(self):
        assert average_embeddings([[1.0, 2.0]]) == [1.0, 2.0]

    def test_unweighted_mean(self):
        out = average_embeddings([[1.0, 0.0], [0.0, 1.0]])
        assert out == [0.5, 0.5]

    def test_length_weighted_mean(self):
        # A "chunk" 3x longer dominates 3:1.
        out = average_embeddings([[1.0, 0.0], [0.0, 1.0]], weights=[3, 1])
        assert math.isclose(out[0], 0.75) and math.isclose(out[1], 0.25)

    def test_zero_weights_fall_back_to_mean(self):
        out = average_embeddings([[2.0], [4.0]], weights=[0, 0])
        assert out == [3.0]

    def test_weight_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            average_embeddings([[1.0], [2.0]], weights=[1.0])


class TestCacheFingerprint:
    def test_shape(self):
        assert (
            cache_fingerprint("gemini-embedding-2", 768, "RETRIEVAL_DOCUMENT")
            == "gemini-embedding-2_768d_retrieval_document"
        )

    def test_distinct_params_distinct_fingerprints(self):
        a = cache_fingerprint("m", 768, "SEMANTIC_SIMILARITY")
        b = cache_fingerprint("m", 1536, "SEMANTIC_SIMILARITY")
        c = cache_fingerprint("m", 768, "RETRIEVAL_DOCUMENT")
        assert len({a, b, c}) == 3

    def test_slash_in_model_is_path_safe(self):
        assert "/" not in cache_fingerprint("org/model", 8, "X")


class TestCacheRoundTrip:
    def test_save_load_delete(self, tmp_path):
        f = tmp_path / "cache.json.gz"
        save_cache({"1": [0.1, 0.2], "2": ["lemma", "clean"]}, f)
        assert load_cache(f) == {"1": [0.1, 0.2], "2": ["lemma", "clean"]}
        delete_cache(f)
        assert not f.exists()
        assert load_cache(f) == {}


class TestIterCache:
    def test_sqlite_entries_stream_one_at_a_time(self, tmp_path):
        f = tmp_path / "cache.sqlite3"
        save_cache({"1": {"h": "a", "v": [0.5]}}, f)
        save_cache({"2": {"h": "b", "v": [0.25]}}, f)  # checkpoints append
        assert dict(iter_cache(f)) == {"1": {"h": "a", "v": [0.5]}, "2": {"h": "b", "v": [0.25]}}
        assert load_cache(f) == dict(iter_cache(f))

    def test_missing_or_corrupt_file_yields_nothing(self, tmp_path):
        assert list(iter_cache(tmp_path / "absent.sqlite3")) == []
        bad = tmp_path / "bad.json.gz"
        bad.write_bytes(b"not gzip")
        assert list(iter_cache(bad)) == []
        assert load_cache(bad) == {}


    def test_a_damaged_sqlite_cache_is_set_aside_and_replaced(self, tmp_path):
        """Left in place, it made every later checkpoint raise, so each re-run
        failed until someone deleted the file by hand."""
        f = tmp_path / "cache.sqlite3"
        f.write_bytes(b"not a database" * 200)
        assert load_cache(f) == {}
        assert (tmp_path / "cache.sqlite3.corrupt").read_bytes().startswith(b"not a database")
        save_cache({"1": {"h": "a", "v": [0.5]}}, f)
        assert load_cache(f) == {"1": {"h": "a", "v": [0.5]}}

    def test_a_truncated_gzip_cache_is_set_aside(self, tmp_path):
        f = tmp_path / "cache.json.gz"
        save_cache({str(i): "x" * i for i in range(200)}, f)
        f.write_bytes(f.read_bytes()[:-40])
        assert load_cache(f) == {}
        assert not f.exists() and (tmp_path / "cache.json.gz.corrupt").exists()

    def test_an_undamaged_cache_is_never_set_aside(self, tmp_path):
        import sqlite3

        f = tmp_path / "cache.sqlite3"
        save_cache({"1": "a", "2": "b"}, f)
        with sqlite3.connect(f) as connection:
            connection.execute("UPDATE entries SET value = '{' WHERE key = '1'")
        connection.close()
        assert load_cache(f) == {"2": "b"}  # one bad entry costs one entry
        blocker = sqlite3.connect(f, isolation_level=None)
        blocker.execute("BEGIN EXCLUSIVE")
        real, sqlite3.connect = sqlite3.connect, lambda path: real(path, timeout=0)
        try:
            assert load_cache(f) == {}  # locked by a live run
        finally:
            sqlite3.connect = real
            blocker.close()
        assert f.exists() and not (tmp_path / "cache.sqlite3.corrupt").exists()


class TestIsEmptyEmbedding:
    def test_cases(self):
        assert is_empty_embedding(None)
        assert is_empty_embedding([])
        assert is_empty_embedding([0.0, 0.0])
        assert not is_empty_embedding([0.0, 0.1])

    def test_numpy_arrays(self):
        import numpy as np

        assert is_empty_embedding(np.zeros(0, dtype=np.float32))
        assert is_empty_embedding(np.zeros(4, dtype=np.float32))
        assert not is_empty_embedding(np.array([0.0, 0.1], dtype=np.float32))


def test_sqlite_checkpoint_leaves_no_open_connection(tmp_path, monkeypatch):
    """Windows cannot delete a cache whose connection is still open."""
    import sqlite3

    opened = []
    real_connect = sqlite3.connect

    class Tracking(sqlite3.Connection):
        closed = False

        def close(self):
            self.closed = True
            super().close()

    def connect(*args, **kwargs):
        connection = real_connect(*args, factory=Tracking, **kwargs)
        opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", connect)
    cache_file = tmp_path / "cache.sqlite3"
    import _embedding_utils

    _embedding_utils.save_cache({"a": {"v": 1}}, cache_file)
    assert _embedding_utils.load_cache(cache_file) == {"a": {"v": 1}}
    assert opened and all(connection.closed for connection in opened)
