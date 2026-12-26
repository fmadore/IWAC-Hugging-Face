"""Persisted provenance for computed columns.

A resume cache is temporary. These per-row fingerprints survive a successful
push and prevent a missing-only run from mixing inputs or processing versions.
Unknown provenance is deliberately recomputed, never inferred from vector size.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

PROVENANCE_OUTPUTS = (
    "embedding_OCR", "embedding_abstract", "embedding_tableOfContents", "embedding_image",
    "lemma_text", "Richesse_Lexicale_OCR", "Lisibilite_OCR", "nb_mots",
)
PRIVATE_PROVENANCE_COLUMNS = frozenset(
    f"{column}_{suffix}" for column in PROVENANCE_OUTPUTS
    for suffix in ("input_hash", "config_hash", "config_json")
)


def private_provenance_columns() -> frozenset[str]:
    return PRIVATE_PROVENANCE_COLUMNS


def fingerprint(*parts: Any) -> str:
    """Input hash of the word-count and lexical stages, and of every configuration.

    The lemma and embedding stages hash their inputs with
    ``_embedding_utils.input_fingerprint`` instead. The two are not
    interchangeable: their digests differ, both are persisted per row, and
    switching either one would recompute every row it covers.
    """
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def config_fingerprint(settings: Mapping[str, Any]) -> str:
    return fingerprint(dict(settings))


def config_json(settings: Mapping[str, Any]) -> str:
    return json.dumps(dict(settings), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def provenance_columns(column: str) -> tuple[str, str]:
    return f"{column}_input_hash", f"{column}_config_hash"


@dataclass
class Provenance:
    """The three provenance cells of one computed column, row by row.

    The single reader and writer of ``<column>_input_hash``,
    ``<column>_config_hash`` and ``<column>_config_json``: :meth:`read` takes a
    ``datasets.Dataset`` or a ``.map`` batch, a stage then keeps, records or
    clears individual rows, and :meth:`columns` gives the values to store.
    """

    column: str
    inputs: list
    configs: list
    descriptions: list

    @classmethod
    def names(cls, column: str) -> tuple[str, str, str]:
        return (*provenance_columns(column), f"{column}_config_json")

    @classmethod
    def read(cls, source, column: str, n_rows: int) -> "Provenance":
        """Stored cells of ``column`` in a dataset or batch; nulls where absent."""
        present = getattr(source, "column_names", source)
        return cls(column, *(
            list(source[name]) if name in present else [None] * n_rows
            for name in cls.names(column)
        ))

    def matches(self, row: int, input_hash: str, configuration: str) -> bool:
        """The stored value was computed from this input with this configuration."""
        return self.inputs[row] == input_hash and self.configs[row] == configuration

    def record(self, row: int, input_hash: str, configuration: str, description: str | None) -> None:
        self.inputs[row], self.configs[row] = input_hash, configuration
        self.descriptions[row] = description

    def clear(self, row: int) -> None:
        self.inputs[row] = self.configs[row] = self.descriptions[row] = None

    def columns(self) -> dict[str, list]:
        return dict(zip(self.names(self.column), (self.inputs, self.configs, self.descriptions)))


def compatible_rows(ds, column: str, inputs: Sequence[str], configuration: str) -> list[bool]:
    stored = Provenance.read(ds, column, len(inputs))
    if len(stored.inputs) != len(inputs):
        raise ValueError("Expected one input hash per dataset row")
    return [stored.matches(row, value, configuration) for row, value in enumerate(inputs)]


def replace_string_columns(ds, columns: Mapping[str, Sequence[Any]]):
    """Return ``ds`` with nullable string columns replaced in place or appended."""
    import pyarrow as pa

    ordered = list(ds.column_names)
    for name, values in columns.items():
        if name in ds.column_names:
            ds = ds.remove_columns(name)
        else:
            ordered.append(name)
        ds = ds.add_column(name, pa.array(values, type=pa.string()))
    return ds.select_columns(ordered) if ds.column_names != ordered else ds


def set_provenance(ds, column: str, inputs: Sequence[str], configuration: str,
                   completed: Sequence[bool], settings: Mapping[str, Any] | None = None):
    """Attach typed, nullable hashes; failures never acquire valid provenance."""
    if settings is not None and config_fingerprint(settings) != configuration:
        raise ValueError("Provenance configuration hash does not match its settings")
    description = None if settings is None else config_json(settings)
    n_rows = len(inputs)
    values = Provenance(column, [None] * n_rows, [None] * n_rows, [None] * n_rows)
    for row, (value, done) in enumerate(zip(inputs, completed, strict=True)):
        if done:
            values.record(row, value, configuration, description)
    columns = values.columns()
    if settings is None:
        del columns[f"{column}_config_json"]
    return replace_string_columns(ds, columns)


def changed_row_count(before, after, columns: Sequence[str]) -> int:
    """Rows of ``after`` whose value differs from ``before`` in any of ``columns``.

    A column absent from ``before`` counts every row as changed. Stages use
    this to skip a push that would rewrite the subset without changing a cell.
    """
    if len(before) != len(after):
        raise ValueError("Cannot compare datasets of different lengths")
    changed = [False] * len(after)
    for column in columns:
        if column not in after.column_names:
            continue
        if column not in before.column_names:
            return len(after)
        for i, (old, new) in enumerate(zip(before[column], after[column], strict=True)):
            both_nan = isinstance(old, float) and isinstance(new, float) and old != old and new != new
            if old != new and not both_nan:
                changed[i] = True
    return sum(changed)


def invalidate_columns(ds, columns: Sequence[str], changed: Sequence[bool]):
    """Clear dependent outputs in place while retaining their declared Arrow types."""
    import pyarrow as pa

    if not any(changed):
        return ds
    ordered = list(ds.column_names)
    for column in columns:
        if column not in ds.column_names:
            continue
        values = [None if stale else value for value, stale in zip(ds[column], changed, strict=True)]
        arrow_type = ds.data.column(column).type
        ds = ds.remove_columns(column).add_column(column, pa.array(values, type=arrow_type))
    return ds.select_columns(ordered) if ds.column_names != ordered else ds
