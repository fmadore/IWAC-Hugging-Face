#!/usr/bin/env python3
"""
calculate_word_count.py
=======================

Adds or refreshes the ``nb_mots`` column of an IWAC subset from its ``OCR``
column, and pushes the subset back to the private Hub repository.

``nb_mots`` has a single definition, :func:`iwac_common.text_utils.count_words`,
called with the row's ``language``: for a row whose languages include French an
elided clitic is a word of its own (``l'église`` = 2, like ``la mosquée``);
in other languages an apostrophe inside a word keeps it whole (``da'wa`` = 1).
``calculate_lexical_richness.py`` tokenizes MATTR through the same function
with the same argument, so ``nb_mots`` and the MATTR token count agree.

Each count carries private provenance (``nb_mots_input_hash`` over text and
language labels, ``nb_mots_config_hash`` over ``TOKENIZER_VERSION`` and the
language rule), so ``--update-mode missing`` recomputes a count whose text,
language or tokenizer changed, not only a null one. Counts written before
provenance existed are recomputed once.

``audiovisual`` counts the words spoken: timestamps, notes and speaker labels are
removed first (:mod:`iwac_common.transcripts`), as in its upload mapper.

``references`` is counted like every other subset. The private repository
holds its full text in ``OCR``, so the per-item Omeka fetch this script used to
make for references (to see private ``bibo:content``) is no longer needed.

Usage
-----
    python post-processing/calculate_word_count.py            # interactive
    python post-processing/calculate_word_count.py --config articles -y
    python post-processing/calculate_word_count.py --config references --update-mode all -y

Environment
-----------
HF_TOKEN    Hugging Face token (otherwise an interactive login is requested).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Dict, List

from rich import box
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

# Make ``post-processing/_common.py`` and ``iwac_common`` importable.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
sys.path.insert(0, os.path.dirname(_THIS_DIR))
from _common import (  # noqa: E402
    load_environment,
    PRIVATE_REPO_ID,
    add_update_mode_args,
    compared_outcome,
    map_with_progress,
    reorder_columns_after,
    run_column_stage,
)
from iwac_common.enrichment import (  # noqa: E402
    Provenance, config_fingerprint, config_json, fingerprint,
)
from iwac_common.text_utils import TOKENIZER_VERSION, count_words, language_labels  # noqa: E402
from iwac_common.transcripts import analysis_text, text_preparation  # noqa: E402

# The shared loader honours IWAC_ENV_FILE; loading the checkout's .env a
# second time would backfill keys a scratch env file leaves unset.
load_environment()

console = Console()

TEXT_COLUMN = "OCR"
COUNT_COLUMN = "nb_mots"
LANGUAGE_COLUMN = "language"
WORD_COUNT_SUBSETS = ["articles", "publications", "documents", "references", "audiovisual"]

#: What a count was computed with; its hash is ``nb_mots_config_hash``.
WORD_COUNT_SETTINGS = {
    "metric": "nb_mots", "tokenizer": TOKENIZER_VERSION,
    "french_elision": "row languages include Français",
}
WORD_COUNT_CONFIG = config_fingerprint(WORD_COUNT_SETTINGS)
WORD_COUNT_CONFIG_JSON = config_json(WORD_COUNT_SETTINGS)
OUTPUT_COLUMNS = [COUNT_COLUMN, *Provenance.names(COUNT_COLUMN)]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )


def add_word_count_batch(
    batch: Dict[str, List[Any]], text_col: str, count_col: str, update_mode: str = "all",
    language_col: str = LANGUAGE_COLUMN, config_name: str | None = None,
) -> Dict[str, List[Any]]:
    """Fill ``count_col`` and its provenance for one ``.map(batched=True)`` batch.

    ``update_mode="all"`` recounts every row; ``"missing"`` keeps a count only
    when its persisted provenance matches the current text, language labels
    and tokenizer configuration, and recounts every other row. ``config_name``
    selects the text preparation of a transcript subset.
    """
    if text_col not in batch:
        # An empty batch (or a subset without the text column): guard against
        # next(iter(batch)) raising StopIteration.
        if count_col not in batch:
            first_col = next(iter(batch), None)
            batch[count_col] = [0] * (len(batch[first_col]) if first_col is not None else 0)
        return batch

    texts = batch[text_col]
    n = len(texts)
    languages = batch.get(language_col, [None] * n)
    existing = batch.get(count_col, [None] * n)
    provenance = Provenance.read(batch, count_col, n)
    preparation = text_preparation(config_name)
    configuration, description = WORD_COUNT_CONFIG, WORD_COUNT_CONFIG_JSON
    if preparation:
        settings = {**WORD_COUNT_SETTINGS, **preparation}
        configuration, description = config_fingerprint(settings), config_json(settings)

    counts = []
    for i, text in enumerate(texts):
        text_str = "" if text is None else str(text)
        input_hash = fingerprint(text_str, language_labels(languages[i]))
        if (update_mode == "missing" and existing[i] is not None
                and provenance.matches(i, input_hash, configuration)):
            counts.append(existing[i])
        else:
            counts.append(count_words(analysis_text(text_str, config_name), language=languages[i]))
        provenance.record(i, input_hash, configuration, description)
    batch[count_col] = counts
    batch.update(provenance.columns())
    return batch


def print_summary(counts: List[Any], config_name: str) -> None:
    values = [v for v in counts if v is not None]
    table = Table(title=f"Word counts — {config_name}", box=box.ROUNDED)
    table.add_column("Statistic", style="cyan")
    table.add_column("Value", style="green", justify="right")
    table.add_row("Rows", f"{len(counts):,}")
    table.add_row("Rows with text", f"{sum(1 for v in values if v):,}")
    table.add_row("Total words", f"{sum(values):,}")
    if values:
        table.add_row("Mean words/row", f"{sum(values) / len(values):.1f}")
        table.add_row("Max words", f"{max(values):,}")
    console.print(table)


def word_count_output_types() -> Dict[str, Any]:
    """Declared features of the count and its provenance columns."""
    from datasets import Value

    types = {COUNT_COLUMN: Value("int64")}
    types.update({name: Value("string") for name in OUTPUT_COLUMNS[1:]})
    return types


def count_subset(ds, update_mode: str, batch_size: int, config_name: str | None = None):
    if LANGUAGE_COLUMN not in ds.column_names:
        console.print(f"[yellow]⚠[/yellow] No '{LANGUAGE_COLUMN}' column: no row gets the French elision split.")
    return map_with_progress(
        ds,
        lambda batch: add_word_count_batch(
            batch, text_col=TEXT_COLUMN, count_col=COUNT_COLUMN, update_mode=update_mode,
            config_name=config_name,
        ),
        batch_size=batch_size,
        description=f"[cyan]Counting words in '{TEXT_COLUMN}'",
        console=console,
        output_types=word_count_output_types(),
    )


def main() -> int:
    configure_logging()
    console.print(Panel.fit(
        "[bold cyan]Word Count Calculator[/bold cyan]\n"
        f"[dim]{COUNT_COLUMN} from {TEXT_COLUMN} (language-aware, tokenizer v{TOKENIZER_VERSION})[/dim]",
        border_style="cyan",
    ))

    parser = argparse.ArgumentParser(
        description=f"Add/refresh the '{COUNT_COLUMN}' column of an IWAC subset."
    )
    parser.add_argument("--repo", default=PRIVATE_REPO_ID)
    parser.add_argument("--config", choices=WORD_COUNT_SUBSETS, default=None,
                        help="Subset to process (skips the interactive menu)")
    add_update_mode_args(parser)
    parser.add_argument("--dry-run", action="store_true",
                        help="Compute and report, but push nothing")
    parser.add_argument("--max-shard-size", default="1GB")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    def compute(ds, config_name: str, update_mode: str):
        counted = count_subset(ds, update_mode, args.batch_size, config_name)
        counted = reorder_columns_after(counted, [COUNT_COLUMN], TEXT_COLUMN, console=console)
        print_summary(counted[COUNT_COLUMN][:], config_name)
        return compared_outcome(ds, counted, OUTPUT_COLUMNS, console=console)

    return run_column_stage(
        args, console=console, subsets=WORD_COUNT_SUBSETS, source_column=TEXT_COLUMN,
        outputs=[COUNT_COLUMN], compute=compute,
        commit_message=lambda config_name, update_mode: (
            f"Add/update '{COUNT_COLUMN}' from '{TEXT_COLUMN}' "
            f"(language-aware count, tokenizer v{TOKENIZER_VERSION}; "
            f"config: {config_name}, mode: {update_mode})"
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
