#!/usr/bin/env python3
"""
lemmatize_update_hf.py
======================

Add lemmatisation and stop‑word–filtered text to an existing Hugging Face
Hub dataset, one language per pass (French by default, English with
``--language Anglais``).  It downloads the dataset, processes the chosen text
column with spaCy, adds two columns (lemmatised text and lemmatised text with
stop‑words removed) and pushes the updated dataset back to the repository.

``--update-mode missing`` (the default with ``-y`` or headless) recomputes only
rows whose persisted provenance does not match the current text, language and
configuration; ``all`` recomputes every row after a confirmation that ``-y``
skips. A run that would change nothing pushes nothing.

In both modes, a row outside the pass keeps its lemmas only when their
provenance names a model for the row's own language; French lemmas left on, say,
an Ewé row are cleared.

Usage
-----
    # Articles
    python lemmatize_update_hf.py --config articles -y

    # Publications (periodical issues) — same OCR text column as articles
    python lemmatize_update_hf.py --config publications --update-mode missing

    # Full form
    python lemmatize_update_hf.py \
        --repo fmadore/islam-west-africa-collection-full \
        --config articles \
        --text-column OCR \
        --lemma-column lemma_text \
        --clean-column lemma_nostop \
        --spacy-model fr_core_news_lg \
        --max-shard-size 1GB

Note: The default model (fr_core_news_lg) is optimized for CPU. For GPU users,
consider using fr_dep_news_trf for better accuracy (but much slower on CPU).

Environment variables
---------------------
HF_TOKEN   Personal access token for the Hugging Face Hub (alternatively you
           will be prompted to log‑in interactively).

Dependencies
------------
    pip install datasets huggingface_hub spacy rich python-dotenv
    python -m spacy download fr_core_news_lg

"""

import os
import sys
import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, List
import re
import unicodedata

import spacy
from iwac_common.enrichment import (
    Provenance, config_fingerprint, config_json, invalidate_columns, replace_string_columns,
)
from iwac_common.transcripts import analysis_text, text_preparation
from iwac_common.text_utils import (
    FRENCH_ELIDED_CLITICS, LEXICALISED_APOSTROPHE_WORDS, NAME_PREFIX_CLITICS,
    TYPOGRAPHIC_APOSTROPHES, begins_with_consonant, language_labels,
)
from iwac_common.paths import workspace_root

# Make ``post-processing/_common.py`` and ``_embedding_utils.py`` importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "post-processing"))
try:
    from iwac_pipeline.processing import _common, _embedding_utils
except ModuleNotFoundError as exc:
    if exc.name not in {"iwac_pipeline", "iwac_pipeline.processing"}:
        raise
    import _common
    import _embedding_utils

# Rich console imports for beautiful output
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeElapsedColumn
from rich.logging import RichHandler
from rich import box

PRIVATE_REPO_ID = _common.PRIVATE_REPO_ID
cached_value = _embedding_utils.cached_value
input_fingerprint = _embedding_utils.input_fingerprint
load_cache = _embedding_utils.load_cache
make_entry = _embedding_utils.make_entry
repo_slug = _embedding_utils.repo_slug
save_cache = _embedding_utils.save_cache

# Load .env so a non-interactive run finds HF_TOKEN instead of falling through
# to an interactive login that cannot read stdin.
# The shared loader honours IWAC_ENV_FILE; loading the checkout's .env a
# second time would backfill keys a scratch env file leaves unset.
_common.load_environment()

# Initialize Rich console
console = Console()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)]
    )


# Preprocessing constants and function
RE_DASH  = re.compile(r"[–—−]")
RE_SPACE = re.compile(r"\s{2,}")  # Fixed: was incorrectly escaped
# Fancy quotes to normalize (using Unicode codepoints for reliability). The
# transliteration letters U+02BC, U+02BE and U+02BF are letters, not quotes,
# and are deliberately left alone: they already sit inside one alphabetic token.
QUOTE_REPLACEMENTS = [
    *((mark, "'") for mark in TYPOGRAPHIC_APOSTROPHES),
    ("\u201a", "'"),  # low single quote: mapped here only, see TYPOGRAPHIC_APOSTROPHES
    ("\u201c", '"'), ("\u201d", '"'), ("\u201e", '"'), ("\u201f", '"'),  # double quotes
    ("\u00ab", '"'), ("\u00bb", '"'),  # guillemets « »
]
MAP_LIG = str.maketrans({"œ": "oe", "Œ": "OE", "æ": "ae", "Æ": "AE"})
_APOSTROPHE_TRANSLATION = str.maketrans({old: new for old, new in QUOTE_REPLACEMENTS if new == "'"})

# Lemma vocabulary policy.
#
# A token is kept when every hyphen/apostrophe-separated part of it is made of
# letters (combining marks allowed): ``sous-préfet``, ``Côte-d'Ivoire``,
# ``aujourd'hui`` and ``peut-être`` survive whole, with their internal ``-`` and
# ASCII ``'`` kept in the lemma. Tokens containing a digit or any other symbol
# (``1995``, ``3e``, ``M.``, ``U.S.A.``) are dropped, as before. A lemma never
# contains whitespace, because the LDA stage splits ``lemma_nostop`` on it.
#
# Bare elided clitics are dropped rather than emitted. The French tokenizer
# also splits a transliterated Arabic word at its apostrophe (``Jama'`` +
# ``at``, ``da'`` + ``wa``, ``Qur'`` + ``an``); when the head is not one of
# these clitics, the two tokens are rejoined into one lemma (``jama'at``).
# ``quelqu'un`` is one (stop) word, not the clitic ``quelqu'`` + ``un``. The
# clitic and exception lists are the word counter's (``iwac_common.text_utils``).
ENGLISH_CLITICS = frozenset({"'s", "'re", "'ve", "'ll", "'d", "'m", "n't"})
_WORD_SEPARATORS = re.compile(r"[-']")


def _is_word_part(part: str) -> bool:
    categories = [unicodedata.category(char)[0] for char in part]
    return bool(part) and all(c in "LM" for c in categories) and "L" in categories


def is_lemma_word(text: str) -> bool:
    """True when ``text`` is letters joined by single internal ``-``/``'``."""
    return bool(text) and all(_is_word_part(part) for part in _WORD_SEPARATORS.split(text))


def is_bare_clitic(text: str) -> bool:
    lowered = text.lower()
    return lowered in ENGLISH_CLITICS or (
        lowered.endswith("'") and lowered[:-1] in FRENCH_ELIDED_CLITICS
    )


def _surface(token) -> str:
    return (getattr(token, "text", None) or token.lemma_).translate(_APOSTROPHE_TRANSLATION)


def _vocab_is_stop(doc, word: str) -> bool:
    vocab = getattr(doc, "vocab", None)
    return bool(vocab is not None and vocab[word].is_stop)


def token_lemmas(doc) -> List[tuple]:
    """``(lemma, is_stop)`` pairs for the kept tokens of one spaCy ``Doc``.

    Stop-word status is spaCy's ``token.is_stop`` on the SURFACE token, not a
    test of the lemma against the surface-form stop-word list. A blank
    pipeline has no lemmatizer, so an empty lemma falls back to the surface.
    Two exceptions: a word rejoined at its apostrophe takes the joined word's
    stop status (``quelqu'un``), and a token negated by an attached ``n't``
    takes its lemma's (``wo`` + ``n't`` → ``will``, a stop word).
    """
    tokens = list(doc)
    pairs: List[tuple] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        text = _surface(token)
        following = tokens[i + 1] if i + 1 < len(tokens) else None
        head = text[:-1]
        attached = following is not None and not getattr(token, "whitespace_", " ")
        if attached and text.lower() in FRENCH_ELIDED_CLITICS and _surface(following) == "'":
            i += 2  # ``l'`` followed by a space is tokenized ``l`` + ``'``
            continue
        # ``N'Guessan``, ``N'diaye``, ``M'BOW``: ne/me elide only before a
        # vowel or mute h, so n'/m' before a consonant is a name, whatever
        # its case; ``N'EST`` (all caps) is the clitic.
        is_name = (head.lower() in NAME_PREFIX_CLITICS and attached
                   and begins_with_consonant(_surface(following)))
        joined = f"{text}{_surface(following)}".lower() if following is not None else ""
        if (text.endswith("'") and following is not None
                and not getattr(token, "whitespace_", " ")
                and is_lemma_word(head)
                and (is_name or joined in LEXICALISED_APOSTROPHE_WORDS
                     or head.lower() not in FRENCH_ELIDED_CLITICS)
                and is_lemma_word(_surface(following))):
            pairs.append((joined, _vocab_is_stop(doc, joined)))
            i += 2
            continue
        i += 1
        if is_bare_clitic(text) or not is_lemma_word(text):
            continue
        lemma = (token.lemma_ or text).translate(_APOSTROPHE_TRANSLATION).lower()
        if not is_lemma_word(lemma):
            lemma = text.lower()
        is_stop = bool(token.is_stop)
        if (following is not None and attached and _surface(following).lower() == "n't"
                and not is_stop):
            is_stop = _vocab_is_stop(doc, lemma)  # "wo" (won't) → "will"
        pairs.append((lemma, is_stop))
    return pairs

# Cap the characters handed to spaCy in a single call. A full periodical issue
# (publications) can top 1M chars; tagging it whole-hog blows up tok2vec memory
# on CPU, so long OCR is split into chunks of this size first.
SPACY_MAX_CHUNK_CHARS = 100_000
# The same tok2vec memory grows with the characters of a whole nlp.pipe batch:
# measured on CPU, 16 full-size chunks in one batch took 4.8 GB. A batch
# therefore also closes at this many characters, whatever ``--batch-size`` says.
SPACY_MAX_BATCH_CHARS = 400_000

# Crash-resumable cache: freshly computed lemmas are checkpointed here (keyed
# by o:id) every CHECKPOINT_EVERY rows, reloaded on restart, and deleted after
# a successful push. Gitignored, like the other .cache_* dirs. A ``.sqlite3``
# cache takes incremental upserts, so each checkpoint writes only the rows
# completed since the previous one.
CACHE_DIR = workspace_root() / ".cache_lemmas"
CHECKPOINT_EVERY = 100

# Bump whenever the lemmatisation OUTPUT changes for the same input text —
# normalize(), the token filter, the stop-word rule, or the chunking. It is
# part of the resume-cache name and of the persisted provenance hash, so
# incremental mode recomputes every row. History: 2 = stop-word check on the
# surface token (token.is_stop); 3 = hyphenated/apostrophe words kept whole,
# bare clitics dropped, transliterations split at the apostrophe rejoined;
# 4 = n'/m' before a consonant is a name whatever the case (all-caps
# "N'EST" is the clitic), quelqu'un kept whole, a word broken by a line-end
# hyphen rejoined when the model's lexicon knows the joined form, and a
# token negated by an attached "n't" takes its lemma's stop status.
# For the next bump: soft hyphens (U+00AD) are not removed, so a word holding
# one fails the token filter; see the same note at TOKENIZER_VERSION.
LEMMA_LOGIC_VERSION = 4


def cache_fingerprint(spacy_model: str, model_version: str) -> str:
    """Filesystem-safe slug identifying the lemmatisation configuration.

    Lemma resume caches MUST embed this in their filename. The cache is
    normally deleted after a successful push, so it only survives an
    interrupted run — but that is exactly the case that bites: if the
    spaCy model or the lemmatisation logic changes before the re-run, the
    leftover rows would be restored as if freshly computed, silently mixing
    two versions of the column. Mirrors ``_embedding_utils.cache_fingerprint``.
    """
    safe_model = spacy_model.replace("/", "-")
    return f"{safe_model}-{model_version}_spacy{spacy.__version__}_v{LEMMA_LOGIC_VERSION}"


# A word broken across a line by a hyphen: "organi-\nsation". The right part
# must start with a lowercase letter (a capital starts a new name or sentence).
RE_LINE_BREAK_HYPHEN = re.compile(r"([^\W\d_]+)-[ \t]*\r?\n[ \t]*([^\W\d_]+)")


def dehyphenate_line_breaks(text: str, is_known) -> str:
    """Rejoin ``organi-\nsation`` → ``organisation`` when ``is_known`` (the
    lemmatiser's lexicon) knows the joined, lowercased word; otherwise the
    hyphen is a real compound broken at the line end and stays:
    ``sous-\npréfet`` → ``sous-préfet``. Only the line break is removed."""
    def join(match):
        left, right = match.groups()
        if right[0].islower() and is_known((left + right).lower()):
            return left + right
        return f"{left}-{right}"

    return RE_LINE_BREAK_HYPHEN.sub(join, text)


def known_word_predicate(nlp):
    """``word -> bool`` from the pipeline's vectors; a pipeline without
    vectors knows no word, so no line-end hyphen is ever rejoined."""
    vocab = getattr(nlp, "vocab", None)
    if vocab is None:
        return lambda word: False
    return lambda word: not vocab[word].is_oov


def normalize(text: str, is_known=None) -> str:
    """NFC, ASCII quotes (curly apostrophes included), ligatures, dashes, then
    line-end hyphenation (with ``is_known``) and runs of spaces."""
    if not text:  # None or empty string (e.g. blank OCR rows) → nothing to lemmatise
        return ""
    text = unicodedata.normalize("NFC", text)
    for old, new in QUOTE_REPLACEMENTS:
        text = text.replace(old, new)
    text = text.translate(MAP_LIG)
    text = RE_DASH.sub("-", text).replace("\u00a0", " ")
    if is_known is not None:
        text = dehyphenate_line_breaks(text, is_known)
    return RE_SPACE.sub(" ", text).strip()


def load_spacy_model(name: str):
    """Load a spaCy model, downloading it the first time it is required."""
    try:
        return spacy.load(name, disable=["parser", "ner", "textcat"])
    except OSError:
        console.print(f"[yellow]⚠[/yellow] SpaCy model '{name}' not found – downloading…")
        from spacy.cli import download as spacy_download

        spacy_download(name)
        return spacy.load(name, disable=["parser", "ner", "textcat"])


def chunk_on_whitespace(text: str, max_chars: int) -> List[str]:
    """Split ``text`` into <= ``max_chars`` pieces, breaking at whitespace."""
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            ws = text.rfind(" ", start, end)
            if ws > start:
                end = ws
        chunks.append(text[start:end])
        start = end
    return chunks


def lemmatise_one(nlp, text: str) -> List[tuple]:
    """Lemmatise one already-normalized text, chunking long text to bound memory.

    Returns the :func:`token_lemmas` pairs of every chunk. This unbatched path
    is the reference the batched :func:`lemmatise_many` is tested against.

    A full periodical issue can top 1M chars; feeding that to spaCy in one go
    builds a huge tok2vec tensor and OOMs on CPU. Splitting into
    SPACY_MAX_CHUNK_CHARS pieces keeps each call small. Parser/NER are
    disabled, but the retained tagger/lemmatizer is contextual: boundaries
    can affect nearby lemmas. The chunk policy is persisted in provenance.
    """
    if not text:
        return []
    tokens: List[tuple] = []
    for chunk in chunk_on_whitespace(text, SPACY_MAX_CHUNK_CHARS):
        tokens.extend(token_lemmas(nlp(chunk)))
    return tokens


def pipe_batches(chunks: Iterable[tuple], batch_size: int) -> Iterator[List[tuple]]:
    """Group ``(chunk, index)`` pairs into batches of at most ``batch_size``
    chunks and :data:`SPACY_MAX_BATCH_CHARS` characters (at least one chunk)."""
    batch: List[tuple] = []
    chars = 0
    for chunk, idx in chunks:
        if batch and (len(batch) >= batch_size or chars + len(chunk) > SPACY_MAX_BATCH_CHARS):
            yield batch
            batch, chars = [], 0
        batch.append((chunk, idx))
        chars += len(chunk)
    if batch:
        yield batch


def lemmatise_many(
    nlp, texts: Iterable[str], *, batch_size: int = 32, n_process: int = 1,
    longest_text: int | None = None,
) -> Iterator[List[tuple]]:
    """Lemmatise many already-normalized texts; yield one token list per text,
    in input order (an empty text yields ``[]``).

    Same output as calling :func:`lemmatise_one` on each text, but through
    ``nlp.pipe``: spaCy batches the chunks through tok2vec/tagger instead of
    one call per chunk, which is the standard large CPU speed-up, and
    ``n_process`` > 1 spreads batches over worker processes. Chunking is
    unchanged, so the lemmas are identical.

    A batch holds at most ``batch_size`` chunks and
    :data:`SPACY_MAX_BATCH_CHARS` characters. Worker processes start once per
    ``nlp.pipe`` call and take a fixed batch size, so there the limit is applied
    through ``longest_text`` (characters; unknown = a full-size chunk).
    """
    total = [0]

    def stream():
        for idx, text in enumerate(texts):
            total[0] = idx + 1
            if not text:
                continue
            for chunk in chunk_on_whitespace(text, SPACY_MAX_CHUNK_CHARS):
                yield chunk, idx

    next_idx = 0
    current: int | None = None
    tokens: List[tuple] = []
    def docs():
        if n_process == 1:
            for batch in pipe_batches(stream(), batch_size):
                yield from nlp.pipe(batch, as_tuples=True, batch_size=len(batch), n_process=1)
            return
        longest = min(longest_text or SPACY_MAX_CHUNK_CHARS, SPACY_MAX_CHUNK_CHARS)
        size = max(1, min(batch_size, SPACY_MAX_BATCH_CHARS // longest))
        yield from nlp.pipe(stream(), as_tuples=True, batch_size=size, n_process=n_process)

    for doc, idx in docs():
        if current is not None and idx != current:
            while next_idx < current:
                yield []
                next_idx += 1
            yield tokens
            next_idx = current + 1
            tokens = []
        current = idx
        tokens.extend(token_lemmas(doc))
    if current is not None:
        while next_idx < current:
            yield []
            next_idx += 1
        yield tokens
        next_idx = current + 1
    while next_idx < total[0]:
        yield []
        next_idx += 1


def checkpoint_cache(cache: dict, pending: dict, cache_file: Path) -> None:
    """Persist the entries completed since the last checkpoint.

    A ``.sqlite3`` cache upserts only ``pending``; re-serialising the whole
    dict on every checkpoint is quadratic once rows reach 1M characters. A
    legacy gzip path cannot append, so it still receives the full cache.
    """
    save_cache(pending if cache_file.suffix == ".sqlite3" else cache, cache_file)
    pending.clear()


def print_lemma_plan(total: int, to_process: int, plan: dict) -> None:
    table = Table(title="Lemmatisation plan (dry run)", box=box.ROUNDED)
    table.add_column("Rows", style="cyan")
    table.add_column("Count", style="green", justify="right")
    for label, value in (
        ("Total", total),
        ("Would be lemmatised", to_process),
        ("Restored from the resume cache", plan["restored"]),
        ("Kept (current provenance)", plan["kept"]),
        ("Blank text (empty lemmas)", plan["blank"]),
        ("Other language (kept as-is)", plan["out_of_scope"]),
        ("Other language, not from its own model (cleared)", plan["foreign_cleared"]),
        ("Unknown/multilingual (cleared)", plan["cleared"]),
    ):
        table.add_row(label, f"{value:,}")
    console.print(table)


def proven_language(description: str | None) -> str | None:
    """Language label of the model that produced a row's lemmas, as recorded in
    its ``*_config_json``; ``None`` when nothing readable is recorded."""
    try:
        settings = json.loads(description or "{}")
    except ValueError:
        return None
    return settings.get("language") or MODEL_LANGUAGE_LABELS.get(settings.get("model_language"))


def rows_in_scope(row_languages: List[List[str]], language_filter: str | None,
                  multilingual: str) -> List[bool]:
    """Rows whose FIRST listed (primary) language is ``language_filter``.

    Bilingual rows ("Français|Anglais") take part only with ``multilingual ==
    "primary"``, and then in exactly one pass, so output does not depend on the
    update mode or on pass order.
    """
    if not language_filter:
        return [True] * len(row_languages)
    return [
        bool(labels) and labels[0] == language_filter
        and (multilingual == "primary" or len(labels) == 1)
        for labels in row_languages
    ]


@dataclass
class LemmaPlan:
    """What one pass does with each row, before spaCy runs."""

    configuration: str
    description: str
    input_hashes: List[str]
    cache_inputs: List[str]
    provenance: Provenance
    lemmas: List[str]
    clean: List[str]
    cache: dict
    to_process: List[int] = field(default_factory=list)
    counts: dict = field(default_factory=lambda: dict.fromkeys(
        ("cleared", "out_of_scope", "foreign_cleared", "blank", "restored", "kept"), 0))

    def accept(self, row: int, lemma_text: str, clean_text: str) -> None:
        self.lemmas[row], self.clean[row] = lemma_text, clean_text
        self.provenance.record(row, self.input_hashes[row], self.configuration, self.description)


def plan_lemmas(
    texts, row_ids, row_languages, existing_lemmas, existing_clean, provenance: Provenance,
    *, settings: dict, cache: dict, keep_compatible: bool,
) -> LemmaPlan:
    """Sort every row into cleared, kept, blank, restored or to-process."""
    n = len(texts)
    language_filter, multilingual = settings["language"], settings["multilingual"]
    configuration = config_fingerprint(settings)
    input_hashes = [input_fingerprint(text or "") for text in texts]
    plan = LemmaPlan(
        configuration=configuration, description=config_json(settings), input_hashes=input_hashes,
        cache_inputs=[input_fingerprint(source, configuration) for source in input_hashes],
        provenance=provenance, lemmas=[""] * n, clean=[""] * n, cache=cache,
    )
    in_scope = rows_in_scope(row_languages, language_filter, multilingual)
    if language_filter:
        console.print(
            f"[blue]→[/blue] Language filter '{language_filter}': [bold]{sum(in_scope):,}[/bold] of {n:,} rows eligible"
        )
    for i in range(n):
        if not in_scope[i]:
            labels = row_languages[i]
            if not labels or (multilingual == "skip" and len(labels) > 1):
                # Unknown/mixed-language rows have no defensible monolingual
                # output, including one left by an older pipeline version.
                provenance.clear(i)
                plan.counts["cleared"] += 1
            elif proven_language(provenance.descriptions[i]) == labels[0]:
                # Another language's pass owns this row: keep what it wrote.
                plan.lemmas[i] = existing_lemmas[i] or ""
                plan.clean[i] = existing_clean[i] or ""
                plan.counts["out_of_scope"] += 1
            else:
                # Lemmas no model of the row's own language is known to have
                # made, such as French lemmas on an Ewé article.
                stale = (existing_lemmas[i] or existing_clean[i]
                         or provenance.inputs[i] or provenance.configs[i])
                provenance.clear(i)
                plan.counts["foreign_cleared" if stale else "out_of_scope"] += 1
            continue
        compatible = provenance.matches(i, input_hashes[i], configuration)
        provenance.clear(i)
        if not texts[i] or not str(texts[i]).strip():
            plan.counts["blank"] += 1  # blank text -> empty lemmas (already "")
            continue
        # Reused only when computed from this exact text: an entry for text
        # that changed since (or a legacy entry without a hash) is redone.
        cached = cached_value(cache, row_ids[i], plan.cache_inputs[i])
        if cached is not None:
            plan.accept(i, cached[0], cached[1])
            plan.counts["restored"] += 1
        elif (keep_compatible and compatible and existing_lemmas[i] is not None
                and existing_clean[i] is not None):
            plan.accept(i, existing_lemmas[i], existing_clean[i] or "")
            plan.counts["kept"] += 1
        else:
            plan.to_process.append(i)
    return plan


def run_lemma_plan(nlp, plan: LemmaPlan, texts, row_ids, *, cache_file: Path,
                   batch_size: int, n_process: int) -> None:
    """Lemmatise the planned rows, checkpointing every CHECKPOINT_EVERY rows."""
    if not plan.to_process:
        return
    pending: dict = {}
    is_known = known_word_predicate(nlp)
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]lemmatising", total=len(plan.to_process))
        token_lists = lemmatise_many(
            nlp,
            (normalize(texts[i], is_known) for i in plan.to_process),
            batch_size=batch_size,
            n_process=n_process,
            longest_text=max(len(texts[i]) for i in plan.to_process),
        )
        for i, tokens in zip(plan.to_process, token_lists, strict=True):
            # Stop-word filtering uses token.is_stop on the surface token
            # (not the lemma vs. the surface-form stop-word list).
            value = [" ".join(lemma for lemma, _ in tokens),
                     " ".join(lemma for lemma, is_stop in tokens if not is_stop)]
            plan.accept(i, *value)
            entry = make_entry(value, plan.cache_inputs[i])
            plan.cache[row_ids[i]] = pending[row_ids[i]] = entry
            progress.update(task, advance=1)
            if len(pending) >= CHECKPOINT_EVERY:
                checkpoint_cache(plan.cache, pending, cache_file)
    if pending:
        checkpoint_cache(plan.cache, pending, cache_file)


def lemmatise_dataset(
    ds,
    nlp,
    *,
    text_col: str,
    lemma_col: str,
    clean_col: str,
    process_choice: str,
    cache_file: Path,
    language_filter: str | None = None,
    batch_size: int = 32,
    n_process: int = 1,
    multilingual: str = "skip",
    dry_run: bool = False,
    config_name: str | None = None,
):
    """Add lemma columns to ``ds``, checkpointing to ``cache_file`` for resume.

    Returns the updated dataset, or ``None`` when no lemma, provenance or
    dependent LDA cell would change (nothing to push). With ``dry_run`` the
    plan is reported and ``None`` returned before spaCy runs or the cache is
    touched.

    ``process_choice`` is ``"all"`` or ``"missing"`` (``"empty"`` is the
    deprecated spelling of ``"missing"``). In ``missing`` mode a row is kept
    only when its persisted provenance matches the current text and
    configuration; blank-text rows get empty lemmas.

    Resilience: each freshly lemmatised row is written to an on-disk cache
    (keyed by ``o:id``) and flushed every CHECKPOINT_EVERY rows, so a crash
    loses at most that many rows. On restart, cached rows are reused and only
    the remainder is recomputed.

    ``language_filter`` skips rows whose PRIMARY language (see
    :func:`rows_in_scope`) is not the given label (e.g. "Français" or
    "Anglais"): a wrong-language pipeline would emit garbage lemmas. In every
    mode a skipped row keeps its lemmas only when its provenance shows they came
    from a model for the row's own language, so per-language passes compose
    (French pass, then English pass) while French lemmas left on an Ewé or
    Arabic row are cleared.

    ``config_name`` selects the text preparation: a transcript subset is
    lemmatised on its spoken words only (:mod:`iwac_common.transcripts`).
    """
    if process_choice not in {"all", "missing", "empty"}:
        raise ValueError(f"Unknown process_choice {process_choice!r}")
    if language_filter and "language" not in ds.column_names:
        raise ValueError(f"Cannot route --language {language_filter!r}: dataset has no language column")
    n = len(ds)

    def column(name: str) -> list:
        return list(ds[name]) if name in ds.column_names else [None] * n

    row_ids = [str(x) for x in ds["o:id"]]
    texts = [analysis_text(text, config_name) for text in column(text_col)]
    existing_lemmas, existing_clean = column(lemma_col), column(clean_col)
    meta = getattr(nlp, "meta", {})
    settings = {
        "model_name": meta.get("name", "unknown"), "model_version": meta.get("version", "unknown"),
        "model_language": meta.get("lang", "unknown"), "spacy": spacy.__version__,
        "logic": LEMMA_LOGIC_VERSION, "language": language_filter,
        "multilingual": multilingual, "chunk_chars": SPACY_MAX_CHUNK_CHARS,
        **text_preparation(config_name),
    }
    plan = plan_lemmas(
        texts, row_ids, [language_labels(value) for value in column("language")],
        existing_lemmas, existing_clean, Provenance.read(ds, lemma_col, n),
        settings=settings, cache=load_cache(cache_file),
        keep_compatible=process_choice in {"missing", "empty"},
    )
    console.print(
        f"[blue]→[/blue] [bold]{len(plan.to_process):,}[/bold] of {n:,} rows to lemmatise"
        + (f" ([green]{plan.counts['restored']:,}[/green] restored from cache)" if plan.counts["restored"] else "")
    )
    if plan.counts["foreign_cleared"]:
        console.print(f"[yellow]⚠[/yellow] {plan.counts['foreign_cleared']:,} row(s) in other languages hold "
                      "lemmas no model of their own language produced; these are cleared.")
    if dry_run:
        print_lemma_plan(n, len(plan.to_process), plan.counts)
        return None

    run_lemma_plan(nlp, plan, texts, row_ids, cache_file=cache_file,
                   batch_size=batch_size, n_process=n_process)

    values = {lemma_col: plan.lemmas, clean_col: plan.clean, **plan.provenance.columns()}
    if all(name in ds.column_names and column(name) == new for name, new in values.items()):
        return None
    ds = replace_string_columns(ds, values)
    changed = [(before or "") != after for before, after in zip(existing_clean, plan.clean, strict=True)]
    return invalidate_columns(ds, ["lda_topic_id", "lda_topic_prob", "lda_topic_label",
                                   "lda_topic_topk", "lda_model_name"], changed)


# Subsets that carry an OCR text column: the --config choices and the menu.
# 'audiovisual' joined on 2026-12-30, when 1,241 French transcripts were added;
# its Hausa and multilingual rows are left out by the language filter.
LEMMATIZABLE_SUBSETS = ["articles", "publications", "references", "documents", "audiovisual"]

# Default spaCy model per --language label (CPU-friendly large models).
LANGUAGE_MODEL_DEFAULTS = {
    "Français": "fr_core_news_lg",
    "Anglais": "en_core_web_lg",
}


#: Language label of each spaCy model language code (its ``meta["lang"]``).
MODEL_LANGUAGE_LABELS = {"fr": "Français", "en": "Anglais"}


def resume_cache_file(repo_id: str, config_name: str, language_filter: str, multilingual: str,
                      spacy_model: str, model_version: str) -> Path:
    """The pass's resume cache, named after everything that must not be mixed.

    Per language, because a crashed English pass must not feed its rows into a
    resumed French one; per repository, because a scratch run must not feed a
    production one; per model and logic version (:func:`cache_fingerprint`).
    Each entry also carries a hash of its input text.
    """
    prefix = f"{config_name}_{language_filter}_{multilingual}"
    # Gzip caches predate the SQLite format (and older ones the fingerprint);
    # they are never read. Say so rather than leaving them to rot silently.
    for legacy in sorted(CACHE_DIR.glob(f"{prefix}*.json.gz")):
        console.print(
            f"[yellow]⚠[/yellow] Ignoring legacy resume cache [dim]{legacy.name}[/dim] "
            "(written by an earlier lemmatisation logic or cache format). "
            "Delete it once you no longer need it."
        )
    return CACHE_DIR / f"{prefix}_{repo_slug(repo_id)}_{cache_fingerprint(spacy_model, model_version)}.sqlite3"


def main() -> int:
    configure_logging()

    parser = argparse.ArgumentParser(description="Add lemmatised columns to a Hugging Face dataset")
    parser.add_argument("--repo", default=PRIVATE_REPO_ID, help="Dataset repo on the Hugging Face Hub (default: private full mirror)")
    parser.add_argument("--config", choices=LEMMATIZABLE_SUBSETS, default=None, help="Dataset subset/config to lemmatise. If omitted, you are prompted to choose.")
    parser.add_argument("--text-column", default="OCR", help="Name of the column containing the raw text to process")
    parser.add_argument("--lemma-column", default="lemma_text", help="Column name for the lemmatised text")
    parser.add_argument("--clean-column", default="lemma_nostop", help="Column name for the lemmatised text with stop-words removed")
    parser.add_argument("--spacy-model", default=None, help="spaCy model to use (default: chosen from --language via LANGUAGE_MODEL_DEFAULTS, else fr_core_news_lg)")
    parser.add_argument("--max-shard-size", default="1GB", help="Maximum Parquet shard size when pushing to the Hub")
    _common.add_update_mode_args(parser)
    parser.add_argument("--mode", choices=["all", "empty"], default=None,
                        help="Deprecated alias for --update-mode ('empty' == 'missing').")
    parser.add_argument("--language", default=None, metavar="LABEL", help="Only lemmatise rows whose PRIMARY (first-listed) 'language' is LABEL (e.g. 'Français', 'Anglais'); picks the matching spaCy model unless --spacy-model is given; multilingual rows are skipped unless --multilingual primary is explicit. Other language rows keep only the lemmas a model of their own language produced; the rest are cleared — run one pass per language on mixed subsets like 'references'.")
    parser.add_argument("--french-only", action="store_true", help="Deprecated alias for --language Français")
    parser.add_argument("--multilingual", choices=["skip", "primary"], default="skip",
                        help="Skip multilingual records (default), or explicitly use the first metadata language")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report how many rows would be lemmatised, restored, kept or cleared, "
                             "without running spaCy, writing the cache or pushing")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Texts per spaCy nlp.pipe batch (default: 32); long texts close "
                             f"a batch earlier, at {SPACY_MAX_BATCH_CHARS:,} characters")
    parser.add_argument("--n-process", type=int, default=1,
                        help="spaCy worker processes (default: 1). More processes "
                             "use more RAM: each loads its own copy of the model.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.n_process < 1:
        parser.error("--batch-size and --n-process must be at least 1")

    # --update-mode wins; --mode is the deprecated alias (all|empty).
    if args.update_mode is None and args.mode is not None:
        console.print("[yellow]⚠[/yellow] --mode is deprecated; use --update-mode {all,missing} ('empty'→'missing').")
        args.update_mode = "missing" if args.mode == "empty" else args.mode

    inferred_language = MODEL_LANGUAGE_LABELS.get((args.spacy_model or "fr_").split("_")[0])
    language_filter = args.language or ("Français" if args.french_only else inferred_language)
    if language_filter is None:
        parser.error("A custom model needs an explicit --language label")
    spacy_model = args.spacy_model or LANGUAGE_MODEL_DEFAULTS.get(language_filter)
    if spacy_model is None:
        parser.error("This language requires an explicit compatible --spacy-model")

    def describe(config_name: str, update_mode: str) -> None:
        console.print(Panel(
            f"[bold]Repository:[/bold] {args.repo}\n"
            f"[bold]Subset:[/bold] {config_name}\n"
            f"[bold]Text column:[/bold] {args.text_column}\n"
            f"[bold]Language filter:[/bold] {language_filter}\n"
            f"[bold]spaCy model:[/bold] {spacy_model}",
            title="[bold blue]Lemmatization Configuration[/bold blue]",
            border_style="blue"
        ))

    model_version = "unknown"  # read from the model once compute() has loaded it

    def compute(ds, config_name: str, update_mode: str):
        nonlocal model_version
        with console.status(f"[bold green]Loading spaCy model '{spacy_model}'...", spinner="dots"):
            nlp = load_spacy_model(spacy_model)
        # Long OCR is chunked to SPACY_MAX_CHUNK_CHARS before tagging (see
        # lemmatise_one), keeping each spaCy call well under the default 1M-char
        # limit, so nlp.max_length does not need raising.
        console.print(f"[green]✓[/green] Loaded spaCy model '{spacy_model}'")
        expected_lang = {label: code for code, label in MODEL_LANGUAGE_LABELS.items()}.get(language_filter)
        if expected_lang and nlp.lang != expected_lang:
            parser.error(f"Model language {nlp.lang!r} conflicts with --language {language_filter!r}")
        model_version = nlp.meta.get("version", "unknown")
        cache_file = resume_cache_file(
            args.repo, config_name, language_filter, args.multilingual, spacy_model, model_version)
        result = lemmatise_dataset(
            ds,
            nlp,
            text_col=args.text_column,
            lemma_col=args.lemma_column,
            clean_col=args.clean_column,
            process_choice=update_mode,
            cache_file=cache_file,
            language_filter=language_filter,
            batch_size=args.batch_size,
            n_process=args.n_process,
            multilingual=args.multilingual,
            dry_run=args.dry_run,
            config_name=config_name,
        )
        return _common.StageOutcome(
            result, cache_file=cache_file,
            note="spaCy not run; no lemma computed or cached." if args.dry_run else "",
        )

    return _common.run_column_stage(
        args, console=console, subsets=LEMMATIZABLE_SUBSETS, source_column=args.text_column,
        outputs=[args.lemma_column, args.clean_column], compute=compute, describe=describe,
        commit_message=lambda config_name, update_mode: (
            f"Add/update columns '{args.lemma_column}' and '{args.clean_column}' "
            f"for {config_name} (lemmatisation of {language_filter} rows, multilingual: "
            f"{args.multilingual}; spaCy model {spacy_model} {model_version}, spaCy "
            f"{spacy.__version__}, logic v{LEMMA_LOGIC_VERSION}; mode: {update_mode})"
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
