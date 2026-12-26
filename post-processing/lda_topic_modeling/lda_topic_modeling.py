#!/usr/bin/env python3
"""
lda_topic_modeling.py
=====================

Adds LDA-based topic modeling columns to a Hugging Face dataset.

Uses gensim LDA on the ``lemma_nostop`` column (already lemmatized,
stopwords removed) — no embeddings, no GPU required.

New columns added:
  - lda_topic_id    : dominant topic id
  - lda_topic_prob  : probability of the dominant topic
  - lda_topic_label : top words for the dominant topic
  - lda_topic_topk  : top-k topic distribution "id:prob|id:prob|..."
                      (descending probability; enables probability-weighted
                      analyses like topic prevalence over time)
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rich import box
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

try:
    import iwac_pipeline.processing  # noqa: F401
except ModuleNotFoundError:  # direct run in a venv without the install
    # ``iwac_pipeline.processing`` is a setuptools mapping onto
    # ``post-processing/``; recreate it so the imports below (and this
    # package's relative imports) resolve from the source tree.
    import types

    _POST_PROCESSING = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(_POST_PROCESSING.parent))
    import iwac_pipeline

    _processing = types.ModuleType("iwac_pipeline.processing")
    _processing.__path__ = [str(_POST_PROCESSING)]
    sys.modules["iwac_pipeline.processing"] = _processing
    iwac_pipeline.processing = _processing

from iwac_pipeline.processing._common import (  # type: ignore  # noqa: E402
    PRIVATE_REPO_ID,
    choose_config,
    ensure_hf_token,
    get_available_configs,
    load_environment,
    load_hub_dataset,
    push_dataset,
    write_run_manifest,
)

from iwac_pipeline.processing.lda_topic_modeling.constants import (  # type: ignore
    resolve_preset,
    preset_model_path,
    modeling_stopwords,
    MIN_GATE_REFERENCE_DOCUMENTS,
    MIN_GATE_REFERENCE_TYPES,
    DEFAULT_MIN_TRAIN_TOKENS,
    DEFAULT_PHRASE_MIN_DOCS,
    DEFAULT_NUM_TOPICS,
    DEFAULT_PASSES,
    DEFAULT_ITERATIONS,
    DEFAULT_CHUNKSIZE,
    DEFAULT_NO_BELOW,
    DEFAULT_NO_ABOVE,
    DEFAULT_TOPIC_RANGE_START,
    DEFAULT_TOPIC_RANGE_END,
    DEFAULT_TOPIC_RANGE_STEP,
    DEFAULT_SWEEP_PASSES,
    DEFAULT_SWEEP_ITERATIONS,
    DEFAULT_TOPIC_TOPK,
    DEFAULT_LAMBDA_RELEVANCE,
    DEFAULT_STABILITY_SEEDS,
    DEFAULT_HOLDOUT_FRACTION,
    DEFAULT_TOPIC_LABEL_WORDS,
)
from iwac_pipeline.processing.lda_topic_modeling.modeling import (  # type: ignore
    tokenize_documents,
    build_dictionary,
    build_corpus,
    cap_chunks,
    chunk_tokens,
    create_lda_model,
    save_lda_model,
    export_topic_table,
    compute_coherence,
    compute_corpus_word_probs,
    save_model_parameters,
    get_topic_label,
    find_optimal_topics,
    sweep_ranking,
    tokenize_for_prediction,
    HOLDOUT_METRIC_NOTE,
)
from iwac_pipeline.processing.lda_topic_modeling.gates import (  # noqa: E402
    RowExclusions, detect_boilerplate, edition_duplicates, reference_vocabulary, row_exclusions,
    text_gate_settings,
)
from iwac_pipeline.processing.lda_topic_modeling.artifacts import (  # noqa: E402
    frozen_preprocessing, prediction_tokenizer_kwargs, text_gate, publish_bundle,
    split_document_indices, text_fingerprint, preprocessing_fingerprint,
    current_training, trained_on, training_match,
)
from iwac_pipeline.processing.lda_topic_modeling.frozen import (  # noqa: E402
    EVIDENCE_COL, MODEL_NAME_COL, NEW_COLUMNS, TEXT_COLUMN, THETA_COL, TOPIC_ID_COL, TOPIC_LABEL_COL,
    TOPIC_PROB_COL, TOPIC_TOPK_COL, FrozenModel,
)
from iwac_common.enrichment import changed_row_count  # noqa: E402
from iwac_common.hub import load_hub_columns  # noqa: E402
from iwac_common.paths import sha256_file, workspace_root  # noqa: E402

# Same .env resolution as every other stage (honours IWAC_ENV_FILE).
load_environment()

console = Console(force_terminal=True)


# ── Helpers ─────────────────────────────────────────────────────────


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )


def choose_mode() -> str:
    console.print()
    panel = (
        "[cyan]1.[/cyan] Train a new LDA model\n"
        "[cyan]2.[/cyan] Load an existing LDA model"
    )
    console.print(Panel(panel, title="LDA Mode", border_style="blue"))
    while True:
        try:
            choice = Prompt.ask("[yellow]\u2192[/yellow] Choose", choices=["1", "2"], show_choices=False)
            return "fit" if choice == "1" else "predict"
        except KeyboardInterrupt:
            raise SystemExit(0) from None


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Add LDA topic columns to a Hugging Face dataset.")
    p.add_argument("--repo", default=PRIVATE_REPO_ID)
    p.add_argument("--config", type=str, default=None, help="Dataset config name (skip interactive prompt)")
    p.add_argument("--mode", type=str, choices=["fit", "predict"], default=None, help="Run mode (skip interactive prompt)")
    p.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language of documents to train/predict on (exact 'language' value, e.g. 'Français' or "
             "'Anglais'). Rows in other languages keep their existing topic values. "
             "Default: per-config preset, else 'Français'.",
    )
    p.add_argument("--num-topics", type=int, default=None,
                   help=f"Number of LDA topics; pins k (default: preset, else {DEFAULT_NUM_TOPICS})")
    p.add_argument("--passes", type=int, default=DEFAULT_PASSES, help="Training passes over the corpus")
    p.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS, help="Max iterations per pass")
    p.add_argument("--chunksize", type=int, default=None,
                   help=f"Training chunks per model update (default: per-config preset, else {DEFAULT_CHUNKSIZE})")
    p.add_argument("--no-below", type=int, default=DEFAULT_NO_BELOW,
                   help="Min number of source documents (group column) a dictionary term must occur in")
    p.add_argument("--no-above", type=float, default=DEFAULT_NO_ABOVE,
                   help="Max share of source documents (group column) a dictionary term may occur in")
    p.add_argument(
        "--phrase-min-docs",
        type=int,
        default=None,
        help="Fit only: apply a learned compound only if it occurs in at least N distinct source "
             f"documents (group column). Default: per-config preset, else {DEFAULT_PHRASE_MIN_DOCS}.",
    )
    p.add_argument("--workers", type=int, default=1, help="Parallel workers (1 = reproducible single-core)")
    p.add_argument("--model-path", default=None, help="Directory to save/load the LDA model (default: the preset's for this subset and "
                        "language; required when there is none)")
    p.add_argument("--max-shard-size", default="1GB")
    p.add_argument("--batch-size", type=int, default=500, help="Batch size for HF dataset map")
    p.add_argument("--max-documents", type=int, default=None, help="Fit only: train on the first N documents. Such a fit is a trial (implies --no-push)")
    p.add_argument("--no-push", action="store_true",
                   help="Push nothing. A fit is then recorded as a trial under <model root>/trials/, and "
                        "the published model pointer (current.json) stays where it is")
    p.add_argument("--min-train-tokens", type=int, default=DEFAULT_MIN_TRAIN_TOKENS,
                   help="Min tokens to include a doc in training")
    p.add_argument(
        "--min-predict-tokens",
        type=int,
        default=None,
        help="Minimum-evidence floor: documents with fewer in-vocabulary tokens get null topic "
             "columns (still flagged in doc_topics.parquet). Default: the model's training floor "
             "(--min-train-tokens).",
    )
    p.add_argument(
        "--chunk-words",
        type=int,
        default=None,
        help="Train/predict on N-token chunks instead of whole documents "
             "(recommended for long-document subsets: references, publications). "
             "Prediction averages chunk distributions back to one mixture per document. "
             "In predict mode the value is read from the model's training_parameters.json "
             "when not given.",
    )
    p.add_argument(
        "--max-chunks-per-doc",
        type=int,
        default=None,
        help="Fit only: train on at most N chunks per document, evenly spaced, so a "
             "few long books cannot dominate the topics. Prediction still uses "
             "every chunk. Default: per-config preset, else no cap.",
    )
    p.add_argument("--skip-coherence", action="store_true", help="Skip coherence metric computation")
    p.add_argument(
        "--domain-stopwords-file",
        type=str,
        default=None,
        help="Extra stopwords file (one word per line, UTF-8)",
    )
    p.add_argument("--topic-label-words", type=int, default=None,
                   help=f"Fit only: number of words in topic labels (default {DEFAULT_TOPIC_LABEL_WORDS})")
    p.add_argument(
        "--topic-topk",
        type=int,
        default=DEFAULT_TOPIC_TOPK,
        help="Number of topics kept in the lda_topic_topk distribution column",
    )
    # Topic-number sweep: a diagnostic. k stays a pinned, explicit choice.
    p.add_argument(
        "--optimize-topics",
        action="store_true",
        help="Run the k sweep (C_v with seed sd, stability, held-out bound), write its report "
             "and exit: no model bundle, no push. Same as --sweep-only unless "
             "--select-k-from-sweep is given.",
    )
    p.add_argument(
        "--sweep-only",
        action="store_true",
        help="Run the k sweep, report it and exit without fitting, publishing or pushing.",
    )
    p.add_argument(
        "--select-k-from-sweep",
        action="store_true",
        help="Explicit opt-in: fit the production model at the sweep's highest mean C_v. "
             "Refused when k is pinned by the preset or --num-topics; warns when the best and "
             "runner-up are within one seed sd.",
    )
    p.add_argument("--topic-range-start", type=int, default=None, help=f"Optimisation: first k to try (default: preset, else {DEFAULT_TOPIC_RANGE_START})")
    p.add_argument("--topic-range-end", type=int, default=None, help=f"Optimisation: last k to try (default: preset, else {DEFAULT_TOPIC_RANGE_END})")
    p.add_argument("--topic-range-step", type=int, default=None, help=f"Optimisation: step between k values (default: preset, else {DEFAULT_TOPIC_RANGE_STEP})")
    p.add_argument(
        "--sweep-passes",
        type=int,
        default=DEFAULT_SWEEP_PASSES,
        help="Optimisation: passes per sweep model (reduced; final model retrains at --passes)",
    )
    p.add_argument(
        "--sweep-iterations",
        type=int,
        default=DEFAULT_SWEEP_ITERATIONS,
        help="Optimisation: iterations per sweep model (reduced; final model retrains at --iterations)",
    )
    p.add_argument(
        "--stability-seeds",
        type=int,
        default=DEFAULT_STABILITY_SEEDS,
        help="Sweep: models per k (seeds 42..42+N-1); reports mean C_v, its sd and "
             "top-word Jaccard stability. 1 = single seed (no sd)",
    )
    p.add_argument(
        "--holdout",
        type=float,
        default=DEFAULT_HOLDOUT_FRACTION,
        help="Sweep: fraction of independent document groups held out to report per-k held-out "
             "log-perplexity bound (not document-completion; report-only). 0 = off",
    )
    p.add_argument("--lambda-relevance", type=float, default=None,
                   help="Label relevance weight λ (fit only; default: the preset's, else "
                        f"{DEFAULT_LAMBDA_RELEVANCE}). 1.0 = pure top probability.")
    p.add_argument("--holdout-group-column", default="o:id",
                   help="Source-document unit: kept together during evaluation (exact duplicates also "
                        "stay together) and counted once for dictionary and compound document frequency")
    p.add_argument("--allow-legacy-preprocessing", action="store_true",
                   help="Explicitly allow old models without fully frozen preprocessing")
    p.add_argument("--include-unknown-language", action="store_true",
                   help="Explicitly include rows whose language is missing (excluded by default)")
    p.add_argument(
        "--no-relevance-labels",
        action="store_true",
        help="Use pure top-probability topic labels instead of LDAvis-style "
             "relevance-weighted labels (λ=%.2f)" % DEFAULT_LAMBDA_RELEVANCE,
    )
    p.add_argument(
        "--no-theta-export",
        action="store_true",
        help="Skip writing the full document-topic matrix to "
             "<model root>/predictions/<timestamp>/doc_topics.parquet",
    )
    p.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompts")
    return p


def _export_theta(ds, theta_col, model_dir, model_name, num_topics, language, logger,
                  source_revision=None, repo_id=None, config_name=None, preprocessing=None,
                  evidence_col=None, min_vocab_tokens=None, exclusions=RowExclusions()):
    """Write the full document-topic matrix (theta) for rows this pass
    computed to ``doc_topics.parquet`` in *model_dir* (the prediction run
    directory, ``<model root>/predictions/<timestamp>/``) so downstream
    analyses read exact distributions without re-running inference. One
    float column per topic (topic_0..topic_{k-1}), plus o:id,
    lda_model_name, the in-vocabulary token count and ``below_min_evidence``
    — True for rows whose published topic columns were left null by the
    minimum-evidence floor."""
    import pandas as pd

    ids = ds["o:id"] if "o:id" in ds.column_names else list(range(len(ds)))
    thetas = ds[theta_col]
    counts = ds[evidence_col] if evidence_col else [None] * len(ds)
    rows = []
    for oid, theta, source_text, n_vocab in zip(ids, thetas, ds["lemma_nostop"], counts):
        if theta is None:
            continue
        row = {"o:id": str(oid), "lda_model_name": model_name,
               "text_sha256": text_fingerprint(source_text),
               "n_vocab_tokens": n_vocab,
               "below_min_evidence": bool(min_vocab_tokens and n_vocab is not None
                                          and n_vocab < min_vocab_tokens)}
        for k in range(num_topics):
            row[f"topic_{k}"] = float(theta[k]) if k < len(theta) else 0.0
        rows.append(row)
    if not rows:
        logger.warning("No document-topic distributions to export (no rows computed this pass).")
        return
    out_path = model_dir / "doc_topics.parquet"
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    (model_dir / "doc_topics.metadata.json").write_text(json.dumps({
        "model_id": model_name, "source_revision": source_revision,
        "repo_id": repo_id, "config_name": config_name,
        "language": language, "num_topics": num_topics,
        "sha256": sha256_file(out_path),
        "preprocessing_sha256": preprocessing_fingerprint(preprocessing) if preprocessing is not None else None,
        "min_vocab_tokens": min_vocab_tokens,
        "n_below_min_evidence": int(sum(r["below_min_evidence"] for r in rows)),
        # Neither kind of row carries a theta; listed so a reader can tell them apart.
        "excluded_document_ids": sorted(exclusions.registry),
        "language_guard_document_ids": sorted(exclusions.guard),
    }, indent=2) + "\n", encoding="utf-8")
    logger.info(f"Exported document-topic matrix: {out_path} ({len(rows)} docs this pass)")


def _document_chunks(doc, preprocessing):
    size = preprocessing["chunk_words"]
    cap = preprocessing.get("max_chunks_per_doc")
    return [part for part in cap_chunks(chunk_tokens(doc, size) if size else [doc], cap) if part]


def training_chunks(tokenized_docs, preprocessing):
    """Chunk each document, then apply the frozen per-document cap (if any)."""
    return [part for doc in tokenized_docs for part in _document_chunks(doc, preprocessing)]


def prepare_training_corpus(texts, preprocessing, no_below, no_above, groups=None):
    """Fit phrase/vocabulary transforms solely on the supplied training texts.

    *groups* names each text's source document (default: each text is its
    own). Settings with ``document_frequency_unit == "source_document"``
    count the dictionary's no_below/no_above in distinct source documents
    rather than chunks, and ``phrase_min_docs`` drops compounds found in
    fewer source documents; older settings keep the chunk-level counting
    they were fitted with.
    """
    if groups is None:
        groups = list(range(len(texts)))
    tokenizer = prediction_tokenizer_kwargs(preprocessing)
    tokenized, phraser = tokenize_documents(
        texts, **tokenizer,
        detect_phrases=preprocessing["detect_phrases"],
        phrase_min_count=preprocessing["phrase_min_count"],
        phrase_threshold=preprocessing["phrase_threshold"],
        phrase_min_docs=preprocessing.get("phrase_min_docs", 1),
        groups=groups,
    )
    chunks, chunk_groups = [], []
    for doc, group in zip(tokenized, groups):
        for part in _document_chunks(doc, preprocessing):
            chunks.append(part)
            chunk_groups.append(group)
    if not chunks:
        raise ValueError("No valid training tokens")
    by_source = preprocessing.get("document_frequency_unit") == "source_document"
    dictionary = build_dictionary(chunks, no_below=no_below, no_above=no_above,
                                  groups=chunk_groups if by_source else None)
    if not len(dictionary):
        raise ValueError("Dictionary is empty after frequency filtering")
    # A chunk left with no dictionary token is dropped, as in evaluation: an
    # empty bag would still count in num_docs and the alpha="auto" update.
    kept = [(chunk, bow) for chunk, bow in zip(chunks, build_corpus(dictionary, chunks)) if bow]
    if not kept:
        raise ValueError("No training chunk keeps a dictionary token")
    chunks, corpus = (list(part) for part in zip(*kept))
    return chunks, phraser, dictionary, corpus


def prepare_evaluation(texts, groups, preprocessing, no_below, no_above, split):
    """Training corpus and held-out bags for one ``(train, held-out)`` index split.

    Phrases and vocabulary are fitted on the training side; the held-out side
    is only transformed. The caller splits first, because the boilerplate list
    in *preprocessing* is fitted too (:func:`run_topic_sweep`).
    """
    train_idx, held_idx = split
    tokenized, phraser, dictionary, corpus = prepare_training_corpus(
        [texts[i] for i in train_idx], preprocessing, no_below, no_above,
        groups=[groups[i] for i in train_idx],
    )
    tokenizer = prediction_tokenizer_kwargs(preprocessing)
    held_tokens = training_chunks(
        [tokenize_for_prediction(texts[i], phraser=phraser, **tokenizer) for i in held_idx], preprocessing)
    held_corpus = [bow for bow in build_corpus(dictionary, held_tokens) if bow]
    if held_idx and not held_corpus:
        raise ValueError("Held-out documents contain no training-vocabulary tokens")
    return corpus, dictionary, tokenized, held_corpus


# ── Run settings ────────────────────────────────────────────────────

@dataclass
class RunSettings:
    """Resolved settings: explicit CLI > frozen bundle (predict) > preset > defaults."""

    repo_id: str
    config_name: str
    mode: str
    preset: dict
    language: str
    model_root: Path
    model_dir: Path
    chunk_words: int | None
    max_chunks_per_doc: int | None
    phrase_min_docs: int
    chunksize: int
    num_topics: int
    k_source: str  # "--num-topics", "preset", "default" or "sweep"
    sweep: bool
    sweep_only: bool
    range_start: int
    range_end: int
    range_step: int
    lambda_relevance: float | None
    min_predict_tokens: int
    topic_label_words: int = DEFAULT_TOPIC_LABEL_WORDS
    push: bool = True
    # Why the model is a trial (kept out of current.json and off the Hub), else None.
    trial: dict | None = None
    # Reviewed registry and language-guard rows, from current code and this run.
    exclusions: RowExclusions = field(default_factory=RowExclusions)
    model: FrozenModel | None = None  # predict mode: the loaded bundle

    @property
    def k_pinned(self) -> bool:
        return self.k_source in ("--num-topics", "preset")


@dataclass
class TrainingDocuments:
    texts: list[str]
    ids: list[str]
    groups: list[Any]
    titles: list[Any] = field(default_factory=list)
    # {dropped o:id: [o:ids covering it]} left out as editions (issue #63).
    edition_duplicates: dict = field(default_factory=dict)


@dataclass
class SweepOutcome:
    results: list[dict]
    ranking: dict
    evaluation_split: dict
    preprocessing: dict  # fitted on the training side of the split


def validate_args(args) -> None:
    if not 0 <= args.holdout < 1:
        raise SystemExit("--holdout must be in [0, 1)")
    if args.chunk_words is not None and args.chunk_words <= 0:
        raise SystemExit("--chunk-words must be positive")
    if args.max_chunks_per_doc is not None and args.max_chunks_per_doc <= 0:
        raise SystemExit("--max-chunks-per-doc must be positive")
    if args.chunksize is not None and args.chunksize < 1:
        raise SystemExit("--chunksize must be at least 1")
    if args.phrase_min_docs is not None and args.phrase_min_docs < 1:
        raise SystemExit("--phrase-min-docs must be at least 1")
    if args.min_predict_tokens is not None and args.min_predict_tokens < 0:
        raise SystemExit("--min-predict-tokens must be non-negative")
    if args.sweep_only and args.select_k_from_sweep:
        raise SystemExit("--sweep-only and --select-k-from-sweep are mutually exclusive")
    if args.max_documents is not None and args.max_documents < 1:
        raise SystemExit("--max-documents must be positive")


def resolve_settings(args, config_name: str, mode: str, logger) -> RunSettings:
    # One config can serve several languages from separate models, so fold
    # this language's overrides in before anything else reads the preset —
    # notably model_path: each subset and language has its own model root.
    language, preset = resolve_preset(config_name, args.language)
    model_root = (Path(args.model_path) if args.model_path
                  else workspace_root() / preset_model_path(config_name, args.language))
    if mode == "fit" and (model_root / "bundle.json").exists():
        raise ValueError("Fit requires a model root, not an immutable bundle directory")
    chunk_words = args.chunk_words if args.chunk_words is not None else preset.get("chunk_words")
    max_chunks_per_doc = (
        args.max_chunks_per_doc if args.max_chunks_per_doc is not None
        else preset.get("max_chunks_per_doc")
    )
    if max_chunks_per_doc and not chunk_words:
        raise SystemExit("--max-chunks-per-doc requires --chunk-words")

    sweep = bool(args.optimize_topics or args.sweep_only or args.select_k_from_sweep)
    if mode == "predict" and sweep:
        raise SystemExit("The k sweep is fit-only (--optimize-topics / --sweep-only / --select-k-from-sweep)")
    if mode == "predict" and args.phrase_min_docs is not None:
        raise ValueError("--phrase-min-docs is a training setting; predict uses the model's own phrasers")
    if mode == "predict" and args.max_documents is not None:
        raise ValueError("--max-documents is a training setting; predict covers every document")
    if args.num_topics is not None:
        num_topics, k_source = args.num_topics, "--num-topics"
    elif "num_topics" in preset:
        num_topics, k_source = preset["num_topics"], "preset"
    else:
        num_topics, k_source = DEFAULT_NUM_TOPICS, "default"
    # An explicit or preset k always wins: the sweep can choose k only for
    # an unpinned config, and only on request.
    if args.select_k_from_sweep and k_source != "default":
        pin = "--num-topics" if k_source == "--num-topics" else f"the '{config_name}' preset"
        raise SystemExit(
            f"k is pinned at {num_topics} by {pin}; an explicit or preset k always wins. "
            "Review the sweep with --sweep-only and change the pin deliberately."
        )

    p_range = preset.get("topic_range")
    settings = RunSettings(
        repo_id=args.repo, config_name=config_name, mode=mode, preset=preset,
        language=language, model_root=model_root, model_dir=model_root,
        chunk_words=chunk_words, max_chunks_per_doc=max_chunks_per_doc,
        phrase_min_docs=(args.phrase_min_docs if args.phrase_min_docs is not None
                         else preset.get("phrase_min_docs", DEFAULT_PHRASE_MIN_DOCS)),
        chunksize=args.chunksize if args.chunksize is not None else preset.get("chunksize", DEFAULT_CHUNKSIZE),
        num_topics=num_topics, k_source=k_source,
        sweep=sweep, sweep_only=sweep and not args.select_k_from_sweep,
        range_start=args.topic_range_start if args.topic_range_start is not None else (p_range[0] if p_range else DEFAULT_TOPIC_RANGE_START),
        range_end=args.topic_range_end if args.topic_range_end is not None else (p_range[1] if p_range else DEFAULT_TOPIC_RANGE_END),
        range_step=args.topic_range_step if args.topic_range_step is not None else (p_range[2] if p_range else DEFAULT_TOPIC_RANGE_STEP),
        # LDAvis-style relevance weight for labels (None = pure probability).
        lambda_relevance=None if args.no_relevance_labels else (
            args.lambda_relevance if args.lambda_relevance is not None
            else preset.get("lambda_relevance", DEFAULT_LAMBDA_RELEVANCE)),
        min_predict_tokens=args.min_predict_tokens if args.min_predict_tokens is not None else args.min_train_tokens,
        topic_label_words=(args.topic_label_words if args.topic_label_words is not None
                           else DEFAULT_TOPIC_LABEL_WORDS),
        push=not (args.no_push or args.max_documents is not None),
    )
    if mode == "predict":
        _apply_frozen_settings(settings, args, logger)
    else:
        _place_fit(settings, args, logger)
    _log_settings(settings, logger)
    return settings


def _place_fit(settings: RunSettings, args, logger) -> None:
    """Send a trial to its own root; protect another model's published pointer."""
    if args.max_documents is not None or not (settings.push or settings.sweep_only):
        settings.trial = {"reason": "--max-documents" if args.max_documents is not None else "--no-push",
                          "max_documents": args.max_documents}
        settings.model_root = settings.model_dir = settings.model_root / "trials"
        logger.info(f"Trial fit: written under {settings.model_root}, nothing is pushed.")
    if settings.trial or settings.sweep_only:
        return
    trained = current_training(settings.model_root)
    if trained is None:
        return
    requested = {"config_name": settings.config_name, "language": settings.language}
    if any(value is not None and value != requested[key] for key, value in trained.items()):
        raise SystemExit(
            f"{settings.model_root} holds the model of config={trained['config_name']!r}, "
            f"language={trained['language']!r}; a fit on config={settings.config_name!r}, "
            f"language={settings.language!r} would replace it. Pass --model-path with a directory of its own."
        )
    if None in trained.values():
        logger.warning(f"The model in {settings.model_root} does not record its training subset or language; "
                       "this fit becomes the current one. The old files stay in place.")


def _check_prediction_bundle(settings: RunSettings, args, params: dict, preprocessing: dict, logger) -> None:
    """A bundle's topics describe only the subset and language it was trained on.

    Models that predate the record of their subset need the same explicit
    opt-in as their missing preprocessing (``--allow-legacy-preprocessing``).
    """
    match = training_match(trained_on(params, preprocessing), settings.config_name, settings.language)
    trained = match["trained"]
    wrong = [k for k in match["mismatched_fields"] if trained[k] is not None]
    if wrong:
        raise SystemExit(
            f"This model was trained on config={trained['config_name']!r}, language={trained['language']!r}; "
            f"the run requests config={settings.config_name!r}, language={settings.language!r}. "
            "Use that subset's own model, or --language for a per-language model."
        )
    if match["mismatched_fields"]:
        if not args.allow_legacy_preprocessing:
            raise SystemExit(f"This model does not record its training {' or '.join(match['mismatched_fields'])}; "
                             "--allow-legacy-preprocessing accepts it for this subset.")
        logger.warning(f"Model does not record its training {' or '.join(match['mismatched_fields'])}; "
                       f"accepted for config '{settings.config_name}' on explicit request.")
    settings.trial = params.get("extra", {}).get("trial")
    if settings.trial and settings.push:
        raise SystemExit(f"This model is a trial fit ({settings.trial['reason']}) and cannot be pushed. Re-run the fit "
                         "without --no-push / --max-documents, or predict with --no-push.")


def _apply_frozen_settings(settings: RunSettings, args, logger) -> None:
    """Predict mode: the bundle's frozen preprocessing overrides presets."""
    model = FrozenModel.load(settings.model_root, allow_legacy=args.allow_legacy_preprocessing, logger=logger)
    preprocessing, params = model.preprocessing, model.params
    if args.domain_stopwords_file:
        raise ValueError("Predict mode uses frozen stopwords; refit to change preprocessing")
    if args.language is not None and args.language != preprocessing["language"]:
        raise ValueError("--language does not match the trained model")
    if args.chunk_words is not None and args.chunk_words != preprocessing["chunk_words"]:
        raise ValueError("--chunk-words does not match the trained model")
    if args.max_chunks_per_doc is not None:
        raise ValueError("--max-chunks-per-doc is a training setting; predict uses the model's own")
    if args.lambda_relevance is not None:
        raise ValueError("--lambda-relevance is a fit setting; predict uses the bundle's frozen labels")
    if args.topic_label_words is not None:
        raise ValueError("--topic-label-words is a fit setting; predict uses the bundle's frozen labels")
    if args.no_relevance_labels and params.get("lda", {}).get("label_lambda_relevance") is not None:
        raise ValueError("Predict mode uses frozen labels; refit to change label settings")
    _check_prediction_bundle(settings, args, params, preprocessing, logger)
    if model.topic_labels is None:
        model.topic_labels = _legacy_labels(model, logger)
    settings.model, settings.model_dir = model, model.model_dir
    settings.language = preprocessing["language"]
    settings.chunk_words = preprocessing["chunk_words"]
    # Models fitted before the floor was recorded all used the default 5.
    training_floor = params.get("extra", {}).get("min_train_tokens", DEFAULT_MIN_TRAIN_TOKENS)
    settings.min_predict_tokens = (
        args.min_predict_tokens if args.min_predict_tokens is not None else int(training_floor)
    )


def _legacy_labels(model: FrozenModel, logger) -> dict[int, str]:
    """Labels for a model that saved none, with its recorded relevance weight.

    p(w) comes from the dictionary's persisted collection frequencies.
    """
    lambda_relevance = model.params.get("lda", {}).get("label_lambda_relevance")
    word_probs = compute_corpus_word_probs(model.dictionary)
    if word_probs is None and lambda_relevance is not None:
        logger.warning("Dictionary has no collection frequencies; falling back to pure top-probability labels.")
        lambda_relevance = None
    language = model.preprocessing.get("language")
    return {
        tid: get_topic_label(
            model.lda_model, tid, lambda_relevance=lambda_relevance,
            word_probs=word_probs, language=language,
        )
        for tid in range(model.num_topics)
    }


def _log_settings(settings: RunSettings, logger) -> None:
    if not settings.preset:
        return
    if settings.sweep:
        k_text = (f", k-sweep {settings.range_start}-{settings.range_end} step {settings.range_step}"
                  + (" (report only)" if settings.sweep_only else " (selects k)"))
    else:
        k_text = f", k={settings.num_topics} ({'pinned' if settings.k_pinned else 'default'})"
    logger.info(
        f"Preset '{settings.config_name}': language={settings.language}, model_path={settings.model_dir}, "
        f"chunk_words={settings.chunk_words}"
        + (f", max_chunks_per_doc={settings.max_chunks_per_doc}"
           if settings.mode == "fit" and settings.max_chunks_per_doc else "")
        + (f", phrase_min_docs={settings.phrase_min_docs}, chunksize={settings.chunksize}"
           if settings.mode == "fit" else "")
        + k_text
        + " (explicit CLI flags override)"
    )


# ── Dataset ─────────────────────────────────────────────────────────


def load_source_dataset(args, settings: RunSettings, token, logger):
    """Load the subset and check it can serve this run; None means exit 1."""
    logger.info(f"Loading dataset '{settings.repo_id}' config '{settings.config_name}'...")
    ds = load_hub_dataset(settings.repo_id, settings.config_name, token=token, console=console)
    logger.info(f"Loaded {len(ds)} rows.")
    language = settings.language

    if "language" in ds.column_names:
        langs = ds["language"]
        lang_count = sum(1 for lang in langs if lang == language)
        other_count = sum(1 for lang in langs if lang and lang != language)
        logger.info(f"{language}: {lang_count} | Other: {other_count} | Total: {len(ds)}")
        unknown_count = sum(1 for lang in langs if lang is None or not str(lang).strip())
        if lang_count == 0 and not (args.include_unknown_language and unknown_count):
            logger.error(f"No '{language}' documents found.")
            return None
    else:
        if not args.include_unknown_language:
            logger.error("No language column; use --include-unknown-language to include unclassified texts explicitly.")
            return None
        logger.warning("No 'language' column — explicitly including unclassified texts.")

    if TEXT_COLUMN not in ds.column_names:
        logger.error(f"Column '{TEXT_COLUMN}' not found. Available: {ds.column_names}")
        return None
    return ds


def confirm_overwrite(ds, args, logger) -> bool:
    existing = [c for c in NEW_COLUMNS if c in ds.column_names]
    if not existing:
        return True
    logger.warning(f"Columns already exist and will be overwritten: {existing}")
    if args.yes:
        return True
    try:
        confirm = input("Continue and overwrite? (y/N): ").strip().lower()
    except KeyboardInterrupt:
        logger.info("\nCancelled.")
        return False
    if confirm not in ("y", "yes", "o", "oui"):
        logger.info("Cancelled.")
        return False
    return True


def build_stopwords(args, language: str, logger) -> set[str]:
    """Pre-phrase stopwords for this model's language, plus an optional file."""
    stopwords = modeling_stopwords(language)
    if args.domain_stopwords_file:
        try:
            sw_path = Path(args.domain_stopwords_file)
            if sw_path.exists():
                with sw_path.open("r", encoding="utf-8", errors="replace") as f:
                    extra = [line.strip().lower() for line in f if line.strip()]
                stopwords.update(extra)
                logger.info(f"Loaded {len(extra)} extra stopwords")
            else:
                logger.warning(f"Stopwords file not found: {sw_path}")
        except Exception as e:
            logger.warning(f"Could not load extra stopwords: {e}")
    return stopwords


def select_training_documents(ds, args, settings: RunSettings, logger) -> TrainingDocuments:
    """Eligible training texts with their ids and source-document groups.

    Reads only the four columns it needs: iterating whole rows would decode
    OCR text and embedding vectors for every row.
    """
    language = settings.language
    group_col = args.holdout_group_column
    logger.info(f"Extracting '{language}' texts from {TEXT_COLUMN}...")
    if group_col not in ds.column_names:
        raise ValueError(f"Missing holdout group column: {group_col}")
    if "o:id" not in ds.column_names:
        raise ValueError("Training requires an 'o:id' column")
    title_col = (settings.preset.get("boilerplate") or {}).get("title_column")
    if title_col and title_col not in ds.column_names:
        raise ValueError(f"Boilerplate detection needs the '{title_col}' column")
    columns = list(dict.fromkeys(
        c for c in ("o:id", group_col, "language", TEXT_COLUMN, title_col) if c and c in ds.column_names))
    view = ds.select_columns(columns)
    languages = view["language"] if "language" in columns else [None] * len(view)
    row_titles = view[title_col] if title_col else [None] * len(view)
    texts, ids, groups, titles = [], [], [], []
    excluded, excluded_ids = 0, settings.exclusions.ids
    for text, lang, oid, group, title in zip(view[TEXT_COLUMN], languages, view["o:id"], view[group_col],
                                              row_titles):
        unknown = not str(lang or "").strip()
        if not (lang == language or (args.include_unknown_language and unknown)):
            continue
        # Reviewed exclusions leave before phrase detection and the dictionary.
        if str(oid) in excluded_ids:
            excluded += 1
            continue
        if not text or not str(text).strip() or len(str(text).split()) < args.min_train_tokens:
            continue
        texts.append(str(text))
        ids.append(str(oid))
        groups.append(group)
        titles.append(title)
    logger.info(f"{language} docs for training: {len(texts)}")
    if excluded:
        logger.info(f"Left out by the topic-model exclusion registry and language guard: {excluded}")
    if args.max_documents and len(texts) > args.max_documents:
        logger.info(f"Limiting to {args.max_documents} docs")
        texts, ids, groups, titles = (texts[: args.max_documents], ids[: args.max_documents],
                                      groups[: args.max_documents], titles[: args.max_documents])
    duplicates: dict = {}
    dedup = settings.preset.get("edition_dedup")
    if dedup:
        duplicates = edition_duplicates(ids, texts, n=dedup.get("n", 5),
                                        min_containment=dedup.get("min_containment", 0.5))
        if duplicates:
            keep = [i for i, oid in enumerate(ids) if oid not in duplicates]
            texts, ids, groups, titles = ([seq[i] for i in keep] for seq in (texts, ids, groups, titles))
            logger.info(f"Editions left out of training (text already present verbatim): {len(duplicates)}")
            for oid, cover in duplicates.items():
                logger.info(f"  {oid} covered by {', '.join(cover)}")
    if not texts:
        raise ValueError("No eligible training documents")
    if any(g is None or not str(g).strip() for g in groups):
        raise ValueError("Holdout group values must be nonblank")
    return TrainingDocuments(texts, ids, groups, titles, duplicates)


def select_row_exclusions(ds, settings: RunSettings, logger) -> RowExclusions:
    """Registry rows plus, for guarded subsets, rows that read as another language."""
    inputs = {}
    if settings.preset.get("language_guard"):
        if "lemma_text" in ds.column_names and "language" in ds.column_names:
            view = ds.select_columns(["o:id", "language", "lemma_text"])
            inputs = {"ids": view["o:id"], "languages": view["language"], "lemma_texts": view["lemma_text"]}
        else:
            logger.warning("Language guard needs 'lemma_text' and 'language'; skipped.")
    exclusions = row_exclusions(settings.config_name, settings.language, **inputs)
    if exclusions.guard:
        logger.warning(f"Language guard: {len(exclusions.guard)} row(s) catalogued {settings.language} read as "
                       f"another language; no topic, fix the language in Omeka: {sorted(exclusions.guard)}")
    return exclusions


def passage_gate_settings(settings: RunSettings, source_revision, token, logger) -> dict:
    """The passage gate's reference vocabulary and threshold (issue #62).

    Read from another subset, so it is not fitted on the training texts.
    """
    pg = settings.preset.get("passage_gate")
    if not pg:
        return {}
    wanted = pg.get("vocabulary_language", "Français")
    if settings.language != wanted:
        logger.warning(f"Passage gate skipped: it is keyed to {wanted} vocabulary, this model is {settings.language}.")
        return {}
    subset = pg.get("vocabulary_subset", "articles")
    frame = load_hub_columns(settings.repo_id, subset, revision=source_revision,
                             columns=["language", TEXT_COLUMN], token=token)
    texts = [t for t, lang in zip(frame[TEXT_COLUMN], frame["language"])
             if wanted in str(lang or "").split("|") and isinstance(t, str) and t.strip()]
    min_docs = pg.get("vocabulary_min_docs", 5)
    vocabulary = reference_vocabulary(texts, min_docs=min_docs)
    if len(texts) < MIN_GATE_REFERENCE_DOCUMENTS or len(vocabulary) < MIN_GATE_REFERENCE_TYPES:
        # An empty vocabulary would switch the gate off, a small one would drop
        # good passages; both happen while lemma_nostop is being recomputed.
        raise ValueError(
            f"Passage gate: '{subset}' gives {len(texts)} {wanted} texts and {len(vocabulary)} types; at least "
            f"{MIN_GATE_REFERENCE_DOCUMENTS} and {MIN_GATE_REFERENCE_TYPES} are needed. "
            f"Finish its lemmas first (iwac-process lemmas --config {subset})."
        )
    logger.info(f"Passage gate: {len(vocabulary)} reference types from {len(texts)} {subset} "
                f"texts; passages above {pg['max_oov_share']:.0%} out-of-vocabulary are dropped")
    return {"vocabulary": vocabulary, "passage_words": pg.get("passage_words", 500),
            "max_oov_share": pg["max_oov_share"],
            "vocabulary_source": {"repo_id": settings.repo_id, "subset": subset, "revision": source_revision,
                                  "column": TEXT_COLUMN, "language": wanted, "min_docs": min_docs,
                                  "documents": len(texts)}}


def fit_preprocessing(settings: RunSettings, stopwords, gate_settings: dict, texts, titles, logger) -> dict:
    """Frozen preprocessing for a model trained on *texts* (issue #62).

    Boilerplate n-grams are learned from these texts only: a sweep with a
    holdout must pass its training side.
    """
    gates = dict(gate_settings)
    bp = settings.preset.get("boilerplate")
    if bp:
        thresholds = {"n": bp.get("n", 6), "min_share": bp.get("min_share", 0.5),
                      "min_issues": bp.get("min_issues", 10)}
        found = detect_boilerplate(texts, titles, **thresholds)
        gates.update(boilerplate=found, **{f"boilerplate_{k}": v for k, v in thresholds.items()})
        logger.info(f"Boilerplate n-grams frozen: {sum(len(v) for v in found.values())} "
                    f"from {len(found)} titles")
        for title, grams in found.items():
            logger.info(f"  {title}: {len(grams)} e.g. {' '.join(grams[0])!r}")
    return frozen_preprocessing(
        stopwords, settings.language, settings.chunk_words, settings.max_chunks_per_doc,
        phrase_min_docs=settings.phrase_min_docs,
        # New fits weight chunks by in-vocabulary tokens (issue #43).
        chunk_weighting="in_vocabulary_tokens",
        text_gates=text_gate_settings(**gates) if gates else {},
    )


# ── Sweep (diagnostic) ──────────────────────────────────────────────


def run_topic_sweep(args, settings: RunSettings, docs: TrainingDocuments, stopwords, gate_settings,
                    logger) -> SweepOutcome:
    """Evaluation models on the training split only; production fit is separate."""
    train_idx, held_idx = split = split_document_indices(docs.texts, docs.groups, args.holdout)
    preprocessing = fit_preprocessing(settings, stopwords, gate_settings, [docs.texts[i] for i in train_idx],
                                      [docs.titles[i] for i in train_idx], logger)
    sweep_corpus, sweep_dictionary, sweep_tokens, held_corpus = prepare_evaluation(
        docs.texts, docs.groups, preprocessing, args.no_below, args.no_above, split,
    )
    evaluation_split = {
        "group_column": args.holdout_group_column,
        "train_document_ids": [docs.ids[i] for i in train_idx],
        "holdout_document_ids": [docs.ids[i] for i in held_idx],
        "heldout_nonempty_chunks": len(held_corpus),
        "actual_document_fraction": len(held_idx) / len(docs.texts),
        "holdout_metric": HOLDOUT_METRIC_NOTE if held_idx else None,
    }
    _, results = find_optimal_topics(
        sweep_corpus, sweep_dictionary, sweep_tokens,
        topic_range_start=settings.range_start, topic_range_end=settings.range_end,
        topic_range_step=settings.range_step, sweep_passes=args.sweep_passes,
        sweep_iterations=args.sweep_iterations, chunksize=settings.chunksize,
        n_seeds=args.stability_seeds, holdout_corpus=held_corpus or None,
        logger=logger,
    )
    ranking = sweep_ranking(results)
    _display_optimization_results(results, ranking, settings)
    return SweepOutcome(results, ranking, evaluation_split, preprocessing)


def _sweep_record(args, settings: RunSettings, sweep: SweepOutcome) -> dict:
    return {
        "method": "C_v coherence grid search (diagnostic)",
        "range_tested": f"{settings.range_start}-{settings.range_end} step {settings.range_step}",
        "sweep_passes": args.sweep_passes,
        "sweep_iterations": args.sweep_iterations,
        "n_seeds": args.stability_seeds,
        "holdout_fraction": args.holdout,
        "holdout_metric": HOLDOUT_METRIC_NOTE,
        "ranking": sweep.ranking,
        "results": sweep.results,
    }


def write_sweep_report(args, settings: RunSettings, sweep: SweepOutcome, docs: TrainingDocuments,
                       source_revision, logger) -> Path:
    """Sweep-only output: a report and run manifest; no bundle, no push."""
    run_dir = settings.model_root / "sweeps" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir.mkdir(parents=True)
    report = {
        "config_name": settings.config_name,
        "language": settings.language,
        "repo_id": settings.repo_id,
        "source_revision": source_revision,
        "k_pinned": settings.k_pinned,
        "pinned_k": settings.num_topics if settings.k_pinned else None,
        "k_source": settings.k_source,
        "num_training_docs": len(docs.texts),
        "no_below": args.no_below,
        "no_above": args.no_above,
        "preprocessing_sha256": preprocessing_fingerprint(sweep.preprocessing),
        "preprocessing": sweep.preprocessing,
        "evaluation_split": sweep.evaluation_split,
        **_sweep_record(args, settings, sweep),
        **({"trial": settings.trial} if settings.trial else {}),
    }
    path = run_dir / "sweep_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    write_run_manifest(
        run_dir, script="lda_topic_sweep", repo_id=settings.repo_id, revision=source_revision,
        args=args, inputs={"preprocessing": sweep.preprocessing}, outputs=[path],
    )
    console.print(f"[green]✓[/green] Sweep report: [cyan]{path}[/cyan]")
    console.print("[blue]ℹ[/blue] Sweep only: no model bundle written, nothing pushed.")
    logger.info("Sweep complete.")
    return path


# ── Fit / load ──────────────────────────────────────────────────────


def tokenizer_gate_stats(preprocessing, texts) -> dict:
    """What the frozen text gate removes from *texts* (counts only)."""
    gate = text_gate(preprocessing)
    if gate is None:
        return {}
    emptied = sum(1 for t in texts if t and not gate(t).strip())
    return {**dict(gate.stats), "documents": len(texts), "documents_emptied": emptied}


def training_record(args, settings: RunSettings, docs: TrainingDocuments, sweep: SweepOutcome | None,
                    preprocessing, chunks, dictionary, source_revision) -> dict:
    """The ``extra`` section of ``training_parameters.json``: what this fit saw."""
    record: dict = {
        "config_name": settings.config_name,
        "num_training_docs": len(docs.texts),
        "num_training_chunks": len(chunks),
        "dictionary_size": len(dictionary),
        "chunk_words": settings.chunk_words,
        "max_chunks_per_doc": settings.max_chunks_per_doc,
        "phrase_min_docs": settings.phrase_min_docs,
        "document_frequency_unit": f"source document ({args.holdout_group_column})",
        "min_train_tokens": args.min_train_tokens,
        "k_source": settings.k_source,
        "language": settings.language,
        "repo_id": settings.repo_id,
        "source_revision": source_revision,
        "training_document_ids": docs.ids,
        "include_unknown_language": args.include_unknown_language,
        "topic_model_exclusions": dict(sorted(settings.exclusions.registry.items())),
        "language_guard_exclusions": dict(sorted(settings.exclusions.guard.items())),
        "edition_duplicates": docs.edition_duplicates,
    }
    gate = tokenizer_gate_stats(preprocessing, docs.texts)
    if gate:
        record["text_gate_training_stats"] = gate
    if sweep is not None:
        record["topic_optimization"] = {
            **_sweep_record(args, settings, sweep),
            "method": "C_v coherence grid search (explicit --select-k-from-sweep)",
            "best_k": settings.num_topics,
        }
    if settings.trial:
        record["trial"] = settings.trial
    return record


def fit_model(args, settings: RunSettings, docs: TrainingDocuments, preprocessing, logger):
    """Train on all eligible documents: ``(model, dictionary, phraser, chunks, corpus, labels)``."""
    chunks, phraser, dictionary, corpus = prepare_training_corpus(
        docs.texts, preprocessing, args.no_below, args.no_above, groups=docs.groups,
    )
    logger.info(f"Dictionary: {len(dictionary)} terms")
    lda_model = create_lda_model(
        corpus, dictionary, num_topics=settings.num_topics, passes=args.passes,
        iterations=args.iterations, chunksize=settings.chunksize, workers=args.workers,
        logger=logger,
    )
    word_probs = compute_corpus_word_probs(dictionary, corpus)  # p(w) for relevance-weighted labels
    labels = {
        tid: get_topic_label(
            lda_model, tid, top_n=settings.topic_label_words,
            lambda_relevance=settings.lambda_relevance, word_probs=word_probs,
            language=preprocessing["language"],
        ) for tid in range(lda_model.num_topics)
    }
    logger.info("Top topics:")
    for tid in range(min(10, lda_model.num_topics)):
        logger.info(f"  Topic {tid}: {labels[tid]}")
    return lda_model, dictionary, phraser, chunks, corpus, labels


def fit_and_publish(args, settings: RunSettings, docs: TrainingDocuments, preprocessing,
                    sweep: SweepOutcome | None, source_revision, logger) -> FrozenModel:
    """Production fit on all eligible documents, sealed as an immutable bundle."""
    lda_model, dictionary, phraser, chunks, corpus, labels = fit_model(args, settings, docs, preprocessing, logger)
    settings.model_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".fit-", dir=settings.model_root))
    # A failed fit must not leave its staging directory beside the bundles.
    try:
        save_lda_model(lda_model, dictionary, staging, logger, phraser=phraser)
        coherence_metrics = None
        if not args.skip_coherence:
            logger.info("Computing coherence metrics...")
            coherence_metrics = compute_coherence(lda_model, chunks, dictionary, corpus, logger)
            _display_coherence(coherence_metrics)
        save_model_parameters(
            staging,
            num_topics=settings.num_topics,
            passes=args.passes,
            iterations=args.iterations,
            chunksize=settings.chunksize,
            no_below=args.no_below,
            no_above=args.no_above,
            stopwords_used=preprocessing["stopwords"],
            coherence_metrics=coherence_metrics,
            extra_info=training_record(args, settings, docs, sweep, preprocessing, chunks, dictionary,
                                       source_revision),
            logger=logger,
            alpha="asymmetric" if args.workers and args.workers > 1 else "auto",
            lambda_relevance=settings.lambda_relevance,
            evaluation={
                "sweep_n_seeds": args.stability_seeds,
                "holdout_fraction": args.holdout,
                "performed": sweep is not None,
                "split": sweep.evaluation_split if sweep is not None else None,
            },
            preprocessing=preprocessing,
            topic_labels=labels,
        )
        model_dir, model_id = publish_bundle(staging, settings.model_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    logger.info(f"Immutable model bundle: {model_id} ({model_dir})")
    return FrozenModel(lda_model, dictionary, phraser, preprocessing, model_id, model_dir, labels)


# ── Predict / export / push ─────────────────────────────────────────


def predict_dataset(ds, args, settings: RunSettings, model: FrozenModel, logger):
    logger.info("Predicting topics for all documents...")
    logger.info(f"Minimum evidence: {settings.min_predict_tokens} in-vocabulary tokens per document")
    with_theta = not args.no_theta_export
    # Declared output types: a first batch in which every row belongs to the
    # other language, has no text or falls below the evidence floor is all
    # None and would otherwise fix a new column's type as null, failing the
    # next batch.
    from datasets import Sequence as HFSequence, Value

    predict_features = ds.features.copy()
    predict_features.update({
        TOPIC_ID_COL: Value("int64"),
        TOPIC_PROB_COL: Value("float64"),
        TOPIC_LABEL_COL: Value("string"),
        TOPIC_TOPK_COL: Value("string"),
        MODEL_NAME_COL: Value("string"),
        EVIDENCE_COL: Value("int64"),
    })
    if with_theta:
        predict_features[THETA_COL] = HFSequence(Value("float64"))
    excluded_ids = settings.exclusions.ids
    return ds.map(
        lambda batch: model.predict_batch(
            batch, topk=args.topic_topk, min_vocab_tokens=settings.min_predict_tokens,
            excluded_ids=excluded_ids, include_unknown_language=args.include_unknown_language,
            with_theta=with_theta,
        ),
        batched=True,
        batch_size=args.batch_size,
        desc="LDA prediction",
        features=predict_features,
        # The map cache does not see code changes, so it could replay the
        # predictions of an earlier version of this package.
        load_from_cache_file=False,
    )


def export_prediction_run(ds_processed, args, settings: RunSettings, model: FrozenModel,
                          source_revision, logger):
    """Write the run directory (theta, topic table, manifest); strip internal columns."""
    # Reports are mutable run products; model artifacts remain sealed.
    model_root = settings.model_root
    output_root = model_root.parent.parent if (model_root / "bundle.json").exists() else model_root
    run_dir = output_root / "predictions" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir.mkdir(parents=True)

    if THETA_COL in ds_processed.column_names:
        _export_theta(
            ds_processed, THETA_COL, run_dir, model.model_id,
            model.num_topics, settings.language, logger, source_revision, settings.repo_id,
            settings.config_name, model.preprocessing,
            evidence_col=EVIDENCE_COL, min_vocab_tokens=settings.min_predict_tokens,
            exclusions=settings.exclusions,
        )

    topic_ids = ds_processed[TOPIC_ID_COL]
    topic_probs = ds_processed[TOPIC_PROB_COL]
    evidence = ds_processed[EVIDENCE_COL]
    processed = sum(1 for t in topic_ids if t is not None)
    skipped = len(topic_ids) - processed
    logger.info(f"With topics ({settings.language} + preserved): {processed} | Without: {skipped} | Total: {len(topic_ids)}")

    # Topic-level stats must cover only the rows THIS run predicted. Rows in
    # another language keep the ids written by that language's model, and
    # those do not index into this one (references: 16 French topics, 8
    # English): a foreign id reaching the label lookup below raised
    # IndexError and killed the run just short of the push.
    own_rows = [i for i, name in enumerate(ds_processed[MODEL_NAME_COL]) if name == model.model_id]
    floor = settings.min_predict_tokens
    suppressed = sum(
        1 for i in own_rows
        if topic_ids[i] is None and evidence[i] is not None and floor and evidence[i] < floor
    )
    if suppressed:
        logger.info(f"Below the evidence floor ({floor} in-vocabulary tokens), left without a topic: {suppressed}")
    excluded = guarded = 0
    if settings.exclusions.ids and "o:id" in ds_processed.column_names:
        ids = list(ds_processed["o:id"])
        excluded = sum(1 for i in own_rows if str(ids[i]) in settings.exclusions.registry)
        guarded = sum(1 for i in own_rows if str(ids[i]) in settings.exclusions.guard)
    if excluded:
        logger.info(f"Topic-model exclusion registry, left without a topic: {excluded}")
    if guarded:
        logger.info(f"Language guard, left without a topic: {guarded}")

    valid_ids = [topic_ids[i] for i in own_rows if topic_ids[i] is not None]
    if valid_ids:
        logger.info(f"Unique topics assigned: {len(set(valid_ids))}")
        valid_probs_list = [
            topic_probs[i] for i in own_rows
            if topic_probs[i] is not None and topic_probs[i] > 0
        ]
        if valid_probs_list:
            logger.info(f"Mean probability: {np.mean(valid_probs_list):.3f}")
        counts = Counter(valid_ids)
        topics_path = export_topic_table(model.lda_model, run_dir, model_name=model.model_id,
                                         labels=model.topic_labels, counts=counts)
        logger.info(f"Topic lookup table written to {topics_path}")
        logger.info("Top 10 most frequent topics:")
        for tid, count in counts.most_common(10):
            logger.info(f"  Topic {tid}: {model.topic_labels[tid]} ({count} docs)")

    ds_processed = ds_processed.remove_columns(
        [c for c in (THETA_COL, EVIDENCE_COL) if c in ds_processed.column_names]
    )
    ds_processed = _reorder_columns(ds_processed, logger)
    stats = {"processed": processed, "skipped": skipped, "suppressed": suppressed, "excluded": excluded,
             "guarded": guarded}
    return ds_processed, stats, run_dir


def _write_prediction_manifest(run_dir: Path, args, settings: RunSettings, model: FrozenModel,
                               source_revision, *, pushed: bool, changed_rows: int) -> None:
    write_run_manifest(
        run_dir, script="lda_topic_modeling", repo_id=settings.repo_id,
        revision=source_revision, args=args,
        inputs={"model_id": model.model_id, "model_dir": str(model.model_dir),
                "preprocessing": model.preprocessing,
                "min_vocab_tokens": settings.min_predict_tokens,
                "topic_model_exclusions": dict(sorted(settings.exclusions.registry.items())),
                "language_guard_exclusions": dict(sorted(settings.exclusions.guard.items())),
                "pushed": pushed, "changed_rows": changed_rows,
                **({"trial": settings.trial} if settings.trial else {})},
        outputs=list(run_dir.glob("*.parquet")) + list(run_dir.glob("*.csv")) + list(run_dir.glob("*.metadata.json")),
    )


def _reorder_columns(ds_processed, logger):
    cols = list(ds_processed.column_names)
    if TEXT_COLUMN not in cols:
        return ds_processed
    idx = cols.index(TEXT_COLUMN) + 1
    ordered = cols[:idx]
    for c in NEW_COLUMNS:
        if c in cols and c not in ordered:
            ordered.append(c)
    for c in cols[idx:]:
        if c not in ordered:
            ordered.append(c)
    logger.info("Columns reordered.")
    return ds_processed.select_columns(ordered)


def push_predictions(ds_before, ds_processed, args, settings: RunSettings, model: FrozenModel,
                     token, source_revision, logger) -> tuple[bool, bool, int]:
    """Push changed LDA columns to the Hub; return ``(ok, pushed, changed_rows)``."""
    changed = changed_row_count(ds_before, ds_processed, NEW_COLUMNS)
    if not settings.push:
        console.print("[blue]ℹ[/blue] Nothing pushed (--no-push, or --max-documents which implies it).")
        return True, False, changed
    if changed == 0:
        console.print("[blue]ℹ[/blue] No LDA topic values changed; nothing pushed.")
        return True, False, 0
    logger.info("Pushing dataset to Hub...")
    registry, guard = settings.exclusions.registry, settings.exclusions.guard
    ok = push_dataset(
        ds_processed,
        repo_id=settings.repo_id,
        config_name=settings.config_name,
        commit_message=(
            f"Add LDA topic modeling columns ({', '.join(NEW_COLUMNS)}); "
            f"model {model.model_id}, min in-vocabulary tokens {settings.min_predict_tokens}"
            + (f", {len(registry)} reviewed exclusion(s)" if registry else "")
            + (f", {len(guard)} language-guard row(s)" if guard else "")
        ),
        token=token,
        max_shard_size=args.max_shard_size,
        console=console,
        expected_revision=source_revision,
    )
    if ok:
        logger.info("Dataset saved successfully.")
        return True, True, changed
    if settings.mode == "fit":
        lang_flag = f" --language {settings.language}" if settings.language != "Français" else ""
        logger.error(
            "Hub push failed after publishing the local model bundle; retry pushing with: "
            f"iwac-process lda --mode predict --config {settings.config_name}{lang_flag}"
        )
    return False, False, changed


def print_summary(ds, args, settings: RunSettings, model: FrozenModel, stats: dict,
                  *, pushed: bool | None = None) -> None:
    was_pushed = settings.push if pushed is None else pushed
    table = Table(title="LDA Topic Modeling Summary", box=box.ROUNDED)
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Columns added" if was_pushed else "Columns computed (not pushed)", ", ".join(NEW_COLUMNS))
    table.add_row("Method", "LDA (gensim)")
    table.add_row("Language", settings.language)
    table.add_row("Chunk words", str(settings.chunk_words) if settings.chunk_words else "— (whole documents)")
    table.add_row("Num topics", f"{model.num_topics} ({settings.k_source})"
                  if settings.mode == "fit" else str(model.num_topics))
    table.add_row("Min in-vocabulary tokens", str(settings.min_predict_tokens))
    table.add_row("Docs with topics", str(stats["processed"]))
    table.add_row("Docs without topics", str(stats["skipped"]))
    table.add_row("  of which below evidence floor", str(stats["suppressed"]))
    table.add_row("  of which excluded (registry)", str(stats["excluded"]))
    table.add_row("  of which language guard", str(stats["guarded"]))
    table.add_row("Total docs", str(len(ds)))
    table.add_row("Model saved", str(model.model_dir))
    if settings.mode == "fit":
        table.add_row("Passes", str(args.passes))
        table.add_row("Iterations", str(args.iterations))
        table.add_row("Phrase min source docs", str(settings.phrase_min_docs))

    console.print()
    console.print(table)
    console.print()
    console.print("[green]✓[/green] Done!")
    if settings.mode == "fit":
        console.print(f"[blue]→[/blue] Parameters: [cyan]{model.model_dir / 'training_parameters.json'}[/cyan]")


# ── Main ────────────────────────────────────────────────────────────


def main() -> int:
    """Run the pipeline. Returns a process exit code (0 = success)."""
    configure_logging()
    logger = logging.getLogger(__name__)
    args = build_arg_parser().parse_args()
    validate_args(args)

    token = ensure_hf_token(console=console)
    if args.config:
        config_name = args.config
    else:
        available_configs = get_available_configs(
            args.repo, token=token, fallback=["articles", "publications"]
        )
        config_name = choose_config(available_configs, console=console)
    logger.info(f"Config: '{config_name}'")
    mode = args.mode or choose_mode()
    logger.info(f"Mode: '{mode}'")

    settings = resolve_settings(args, config_name, mode, logger)
    ds = load_source_dataset(args, settings, token, logger)
    if ds is None:
        return 1
    source_revision = getattr(ds, "_iwac_source_revision", None)
    if settings.push and not settings.sweep_only and not confirm_overwrite(ds, args, logger):
        return 0

    settings.exclusions = select_row_exclusions(ds, settings, logger)

    if mode == "fit":
        stopwords = build_stopwords(args, settings.language, logger)
        docs = select_training_documents(ds, args, settings, logger)
        gate_settings = passage_gate_settings(settings, source_revision, token, logger)
        sweep = None
        if settings.sweep:
            sweep = run_topic_sweep(args, settings, docs, stopwords, gate_settings, logger)
            if settings.sweep_only:
                write_sweep_report(args, settings, sweep, docs, source_revision, logger)
                return 0
            settings.num_topics, settings.k_source = sweep.ranking["best_k"], "sweep"
        elif args.holdout:
            logger.info("Held-out evaluation runs only with the k sweep; this pinned-k fit is descriptive.")
        preprocessing = fit_preprocessing(settings, stopwords, gate_settings, docs.texts, docs.titles, logger)
        model = fit_and_publish(args, settings, docs, preprocessing, sweep, source_revision, logger)
    else:
        model = settings.model

    ds_processed = predict_dataset(ds, args, settings, model, logger)
    logger.info("Prediction complete.")
    ds_processed, stats, run_dir = export_prediction_run(ds_processed, args, settings, model, source_revision, logger)
    ok, pushed, changed_rows = push_predictions(
        ds, ds_processed, args, settings, model, token, source_revision, logger
    )
    _write_prediction_manifest(
        run_dir, args, settings, model, source_revision, pushed=pushed, changed_rows=changed_rows
    )
    if not ok:
        return 1
    print_summary(ds, args, settings, model, stats, pushed=pushed)
    return 0


def _fmt(value, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "—"


def _display_optimization_results(results: list[dict], ranking: dict, settings: RunSettings) -> None:
    """Display the k sweep as a Rich table, with what the ranking can and cannot say."""
    table = Table(title="Topic Number Sweep (diagnostic)", box=box.ROUNDED)
    table.add_column("k", style="cyan", justify="right")
    table.add_column("C_v (mean)", style="green", justify="right")
    table.add_column("C_v sd", justify="right")
    table.add_column("Stability", justify="right")
    table.add_column("Held-out bound*", justify="right")
    table.add_column("NPMI", style="dim", justify="right")
    table.add_column("U_Mass", style="dim", justify="right")
    table.add_column("", justify="center")

    for r in results:
        notes = []
        if r["k"] == ranking["best_k"]:
            notes.append("highest C_v" + ("" if settings.sweep_only else " → selected"))
        if settings.k_pinned and r["k"] == settings.num_topics:
            notes.append("pinned")
        table.add_row(
            str(r["k"]), _fmt(r.get("c_v")), _fmt(r.get("c_v_sd")),
            _fmt(r.get("stability_jaccard"), 3), _fmt(r.get("holdout_log_perplexity")),
            _fmt(r.get("c_npmi")), _fmt(r.get("u_mass")), ", ".join(notes),
        )

    console.print()
    console.print(table)
    if any(r.get("holdout_log_perplexity") is not None for r in results):
        console.print(f"[blue]ℹ[/blue] *Held-out bound: {HOLDOUT_METRIC_NOTE}.")
    if ranking["runner_up_k"] is not None:
        if ranking["distinguishable"] is False:
            console.print(
                f"[yellow]⚠[/yellow] k={ranking['best_k']} and runner-up k={ranking['runner_up_k']} "
                f"differ by {ranking['gap']:.4f} mean C_v, within one seed sd ({ranking['seed_sd']:.4f}): "
                "the C_v ranking does not distinguish them."
            )
        elif ranking["distinguishable"] is None:
            console.print(
                "[yellow]⚠[/yellow] Single seed: no seed sd, so the C_v ranking cannot be judged. "
                "Use --stability-seeds 3 and compare stability."
            )
        else:
            console.print(
                f"[blue]ℹ[/blue] k={ranking['best_k']} leads k={ranking['runner_up_k']} by "
                f"{ranking['gap']:.4f} mean C_v (> seed sd {ranking['seed_sd']:.4f}); C_v remains a diagnostic."
            )
    if settings.k_pinned:
        console.print(
            f"[blue]ℹ[/blue] k is pinned at {settings.num_topics} ({settings.k_source}); "
            "the sweep does not change it."
        )
    console.print()


def _display_coherence(metrics: dict) -> None:
    """Display coherence metrics in a Rich table."""
    if "error" in metrics:
        console.print(f"[yellow]\u26a0[/yellow] Coherence error: {metrics['error']}")
        return

    table = Table(title="LDA Coherence Metrics", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Score", style="green", justify="right")

    for name in ("c_v", "c_npmi", "u_mass", "topic_diversity"):
        if name in metrics and "score" in metrics[name]:
            table.add_row(name.upper(), f"{metrics[name]['score']:.4f}")

    console.print(table)

    if "c_v" in metrics and "score" in metrics["c_v"]:
        cv = metrics["c_v"]["score"]
        console.print(
            f"[yellow]ℹ[/yellow] C_v={cv:.3f} is a corpus-dependent diagnostic; "
            "review representative documents and seed/preprocessing sensitivity before interpreting topics."
        )


if __name__ == "__main__":
    sys.exit(main())
