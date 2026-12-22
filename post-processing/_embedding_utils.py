"""Pure helpers for embedding workflows: mean-pooling, and a
JSON/transactional SQLite cache keyed by ``o:id``, whose entries carry a
hash of the input they were computed from.

Extracted from ``semantic_embedding.py`` to keep that script focused on
orchestration. None of these helpers know about the encoder, datasets, or the
script's CLI surface; they're plain utilities. The cache helpers store any
JSON-serializable value — ``lemmatize_update_hf.py`` caches string pairs
through them, the embedding scripts cache float vectors (as lists on disk;
callers convert to ``float32`` arrays on restore).

Note on stored embeddings: every stored vector is unit-norm. The encoder
L2-normalizes each chunk and image vector (``_gemma_encoder``), and since
``FORMAT_VERSION`` 3 of ``semantic_embedding.py`` a multi-chunk document is
the length-weighted mean of its chunk vectors re-normalized to unit length
(issue #40). ``average_embeddings`` itself stays a plain weighted mean;
normalization happens where rows are pooled. Vectors written before format 3
had pooled norms below 1, so consumers should still normalize at read time
when they may meet older revisions (``related_articles.py`` does).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import sqlite3
import zlib
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple


logger = logging.getLogger(__name__)


def cache_fingerprint(model: str, dimensionality: int, task_type: str) -> str:
    """Filesystem-safe slug identifying the embedding configuration.

    Embedding resume caches MUST embed this in their filename: a cache
    written at one (model, dim, task) must never be restored into a run
    with different parameters — that silently mixes vector spaces.
    """
    safe_model = model.replace("/", "-")
    return f"{safe_model}_{dimensionality}d_{task_type.lower()}"


def repo_slug(repo_id: str) -> str:
    """Filesystem-safe form of a repository id, for resume-cache filenames.

    A scratch run (``IWAC_HF_PRIVATE_REPO``) and a production run must never
    share a cache: identical ``o:id`` values would restore one repo's results
    into the other.
    """
    return repo_id.replace("/", "__")


def input_fingerprint(*parts: Any) -> str:
    """Stable hash of everything a cached value was computed from.

    Also the persisted input hash of the lemma and embedding columns; the
    word-count and lexical stages persist ``iwac_common.enrichment.fingerprint``.
    The digests differ, so exchanging the two would recompute every row.

    A configuration fingerprint in the filename proves the cache came from the
    same model; it says nothing about whether the row's *text* is still the
    text that was embedded. Every cache entry therefore carries this hash of
    its input (text plus any per-row processing settings such as chunking), and
    a restore only reuses an entry whose hash matches the current input.
    """
    digest = hashlib.sha256()
    for part in parts:
        digest.update(str(part).encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:32]


def make_entry(value: Any, fingerprint: str) -> Dict[str, Any]:
    """A cache entry tied to its input: ``{"h": fingerprint, "v": value}``."""
    return {"h": fingerprint, "v": value}


def cached_value(cache: Dict[str, Any], key: Any, fingerprint: str) -> Any:
    """The cached value for ``key`` if it was computed from this exact input.

    Returns ``None`` for a missing entry, an entry computed from other input,
    and a legacy entry that carries no fingerprint (it cannot prove its input,
    so it is recomputed rather than trusted).
    """
    entry = cache.get(str(key))
    if isinstance(entry, dict) and entry.get("h") == fingerprint:
        return entry.get("v")
    return None


def _quarantine(cache_file: Path, reason: Exception) -> None:
    """Set an unreadable cache aside as ``<name>.corrupt`` so the run can write
    a new one. Left in place, a damaged SQLite file fails every later
    checkpoint too, and so blocks each re-run until someone deletes it."""
    aside = cache_file.with_name(f"{cache_file.name}.corrupt")
    try:
        cache_file.replace(aside)
    except OSError as exc:
        logger.warning(f"Unreadable cache {cache_file} ({reason}) could not be moved aside: {exc}")
        return
    logger.warning(f"Unreadable cache ({reason}); moved to {aside}, starting fresh.")


def iter_cache(cache_file: Path) -> Iterator[Tuple[str, Any]]:
    """Yield ``(key, entry)`` one at a time, decoding each entry lazily.

    For the SQLite cache only one decoded entry is alive at a time, so a
    caller can keep the entries it needs (as compact arrays) without holding
    every decoded vector at once. Yields nothing for a missing file. A damaged
    one is moved aside as ``*.corrupt`` with a warning (entries already yielded
    carry their own input hash and remain valid); any other read failure, such
    as a locked database, leaves the file in place.
    """
    if not cache_file.exists():
        return
    try:
        if cache_file.suffix == ".sqlite3":
            connection = sqlite3.connect(cache_file)
            try:
                for key, value in connection.execute("SELECT key, value FROM entries"):
                    try:
                        entry = json.loads(value)
                    except ValueError as e:
                        logger.warning(f"Ignoring unreadable cache entry {key!r}: {e}")
                        continue
                    yield key, entry
            finally:
                connection.close()
            return
        with gzip.open(cache_file, "rt", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} cached entries from {cache_file}")
        yield from data.items()
    except (gzip.BadGzipFile, EOFError, zlib.error, ValueError) as e:
        _quarantine(cache_file, e)
    except Exception as e:  # noqa: BLE001
        # OperationalError (locked, missing table) is not damage; a plain
        # DatabaseError ("file is not a database", "malformed") is.
        if isinstance(e, sqlite3.DatabaseError) and not isinstance(e, sqlite3.OperationalError):
            _quarantine(cache_file, e)
        else:
            logger.warning(f"Failed to load cache ({e}), starting fresh.")


def load_cache(cache_file: Path) -> Dict[str, Any]:
    """Load a legacy gzipped JSON cache or transactional SQLite cache.

    Returns an empty dict if the file is missing or unreadable.
    """
    return dict(iter_cache(cache_file))


def save_cache(cache: Dict[str, Any], cache_file: Path) -> None:
    """Atomically checkpoint entries (SQLite), or replace a legacy gzip file.

    Creates the parent directory if needed; writes to a ``.tmp.gz`` sibling
    and renames on success so a crash mid-write doesn't corrupt the cache.
    """
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    if cache_file.suffix == ".sqlite3":
        # The caller supplies only newly completed entries. Transactions make
        # each checkpoint atomic without reserializing every previous vector.
        # ``with connection`` only commits. Close explicitly: Windows cannot
        # delete a file that still has an open handle, so the cache would
        # survive a successful push.
        connection = sqlite3.connect(cache_file)
        try:
            with connection:
                connection.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                connection.executemany(
                    "INSERT OR REPLACE INTO entries(key, value) VALUES (?, ?)",
                    ((str(key), json.dumps(value, allow_nan=False)) for key, value in cache.items()),
                )
        finally:
            connection.close()
        return
    tmp = cache_file.with_suffix(".tmp.gz")
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(cache, f)
        tmp.replace(cache_file)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Failed to save cache: {e}")
        if tmp.exists():
            tmp.unlink()


def delete_cache(cache_file: Path) -> None:
    """Remove the cache file. Silent if it doesn't exist."""
    try:
        if cache_file.exists():
            cache_file.unlink()
            logger.info("Cache file deleted after successful push.")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Failed to delete cache: {e}")


def is_empty_embedding(emb: Any) -> bool:
    """Return ``True`` for missing, empty, or all-zero embedding values
    (lists or numpy arrays)."""
    if emb is None:
        return True
    if isinstance(emb, list):
        if len(emb) == 0:
            return True
        if all(x == 0.0 for x in emb):
            return True
    elif hasattr(emb, "shape") and hasattr(emb, "any"):
        return emb.size == 0 or not emb.any()
    return False


def average_embeddings(
    embeddings: List[List[float]],
    weights: Sequence[float] | None = None,
) -> List[float]:
    """Weighted mean-pool a list of equal-dimension embedding vectors.

    ``weights`` should be the chunk lengths (in characters) so a short tail
    chunk doesn't count as much as a full-size one; the overlap region is a
    second-order effect once chunks are length-weighted. Falls back to a
    plain mean when ``weights`` is omitted. The result is NOT L2-normalized.
    """
    if len(embeddings) == 1:
        return list(embeddings[0])

    import numpy as np

    mat = np.asarray(embeddings, dtype=np.float64)
    if weights is None:
        pooled = mat.mean(axis=0)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != len(embeddings):
            raise ValueError(
                f"weights length {len(w)} != embeddings length {len(embeddings)}"
            )
        total = w.sum()
        if total <= 0:
            pooled = mat.mean(axis=0)
        else:
            pooled = (mat * w[:, None]).sum(axis=0) / total
    return pooled.tolist()


__all__ = [
    "cache_fingerprint",
    "repo_slug",
    "input_fingerprint",
    "make_entry",
    "cached_value",
    "load_cache",
    "save_cache",
    "delete_cache",
    "iter_cache",
    "is_empty_embedding",
    "average_embeddings",
]
