"""
modeling.py
-----------
LDA model creation, training, loading, and inference utilities using gensim.
"""
from __future__ import annotations

import json
import hashlib
import logging
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from gensim.corpora import Dictionary
from gensim.models import LdaModel, LdaMulticore, CoherenceModel
from gensim.models.phrases import Phrases, Phraser
from rich.progress import track
from scipy.optimize import linear_sum_assignment

import unicodedata

try:
    from iwac_common.text_utils import simple_tokenize
except ImportError:  # venv without the editable install
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from iwac_common.text_utils import simple_tokenize

from .constants import (
    ARTIFACT_LABEL_STOPWORDS,
    DOMAIN_STOPWORDS,
    POST_PHRASE_STOPWORDS,
    LABEL_ONLY_STOPWORDS,
    LDA_GEO_STOPWORDS,
    LDA_GENERIC_STOPWORDS,
    modeling_stopwords,
    CUSTOM_COLLOCATIONS,
    DEFAULT_NUM_TOPICS,
    DEFAULT_PASSES,
    DEFAULT_ITERATIONS,
    DEFAULT_CHUNKSIZE,
    DEFAULT_RANDOM_STATE,
    DEFAULT_MINIMUM_PROBABILITY,
    DEFAULT_NO_BELOW,
    DEFAULT_NO_ABOVE,
    DEFAULT_TOPIC_RANGE_START,
    DEFAULT_TOPIC_RANGE_END,
    DEFAULT_TOPIC_RANGE_STEP,
    DEFAULT_SWEEP_PASSES,
    DEFAULT_SWEEP_ITERATIONS,
    DEFAULT_TOPIC_TOPK,
    STABILITY_TOPN_WORDS,
)

# Combined stopword set for label filtering (module-level to avoid
# rebuilding on every call).  Includes both accented and unaccented
# forms so the accent-stripped w_norm always finds a match.
_ALL_LABEL_STOPWORDS = (
    LABEL_ONLY_STOPWORDS | DOMAIN_STOPWORDS | POST_PHRASE_STOPWORDS
    | LDA_GEO_STOPWORDS | LDA_GENERIC_STOPWORDS
)


class _NumpyJSONEncoder(json.JSONEncoder):
    """JSON encoder tolerant of NumPy scalars/arrays in metrics dicts.

    Replaces the former global ``json`` monkey-patch from
    ``topic_modeling/patches.py`` — encoding is now opt-in at the one
    call site that needs it (``save_model_parameters``).
    """

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def tokenize_documents(
    docs: List[str],
    stopwords: set[str] | None = None,
    min_token_length: int = 2,
    detect_phrases: bool = True,
    phrase_min_count: int = 20,
    phrase_threshold: float = 10.0,
    custom_collocations: List[Tuple[str, ...]] | None = None,
    fragment_stopwords: set[str] | None = None,
    phrase_min_docs: int = 1,
    groups: List[Any] | None = None,
    text_gate: Callable[[str], str] | None = None,
) -> Tuple[List[List[str]], Tuple[Phraser, Phraser] | None]:
    """Tokenize documents for LDA.

    Since ``lemma_nostop`` is already lemmatized and partially cleaned,
    we only need to split on whitespace and apply minimal filtering
    (via the shared :func:`simple_tokenize`).

    When *detect_phrases* is True, gensim ``Phrases`` is used to join
    frequent collocations (e.g. "el" + "hadj" → "el_hadj", "nuit" +
    "destin" → "nuit_destin").

    *fragment_stopwords* (default :data:`POST_PHRASE_STOPWORDS`) are dropped
    only once phrase detection and custom collocations have run, so a
    fragment survives inside its compounds and disappears everywhere else.
    Pass an empty set to disable.

    Returns ``(tokenized_docs, phraser)`` where *phraser* is the
    ``(bigram_phraser, trigram_phraser)`` pair when phrase detection ran,
    else None.

    *phrase_min_docs* > 1 keeps a learned compound only when it occurs in at
    least that many distinct source documents (*groups*, one value per doc;
    default: each doc its own source). gensim's ``min_count`` counts
    occurrences, so without this a single long document repeating a running
    header mints a compound on its own. See :func:`prune_rare_phrases`.

    *text_gate* (a frozen :class:`gates.TextGate`) filters each raw text first:
    boilerplate removal and the passage damage gate (issue #62).
    """
    if stopwords is None:
        stopwords = set()
    if groups is None:
        groups = list(range(len(docs)))
    elif len(groups) != len(docs):
        raise ValueError("Every document needs a source group")
    tokenized: List[List[str]] = []
    for doc in docs:
        if not doc or not str(doc).strip():
            tokenized.append([])
            continue
        if text_gate is not None:
            doc = text_gate(str(doc))
        tokenized.append(simple_tokenize(doc, stopwords, min_token_length))

    phraser = None
    if detect_phrases and tokenized:
        stages = []
        for _ in ("bigram", "trigram"):  # trigrams chain onto bigrams
            stage = Phraser(Phrases(tokenized, min_count=phrase_min_count, threshold=phrase_threshold))
            prune_rare_phrases(stage, tokenized, groups, phrase_min_docs)
            tokenized = [stage[doc] for doc in tokenized]
            stages.append(stage)
        phraser = (stages[0], stages[1])

    # Apply custom collocations as a safety net after phrase detection
    collocations = custom_collocations if custom_collocations is not None else CUSTOM_COLLOCATIONS
    if collocations:
        tokenized = [apply_custom_collocations(doc, collocations) for doc in tokenized]

    fragments = POST_PHRASE_STOPWORDS if fragment_stopwords is None else fragment_stopwords
    if fragments:
        tokenized = [drop_fragments(doc, fragments) for doc in tokenized]

    return tokenized, phraser


def prune_rare_phrases(
    phraser: Phraser,
    tokenized: List[List[str]],
    groups: List[Any],
    min_docs: int,
) -> List[str]:
    """Drop learned compounds found in fewer than *min_docs* source documents.

    The phraser is fitted as usual; each learned compound is then counted
    by the number of distinct *groups* in which its two parts occur side by
    side in *tokenized* (the phraser's own input), and the rare ones are
    deleted from the frozen phrase table, so they are never applied —
    neither now nor at prediction time, because the pruned phraser is what
    the bundle saves. Their words stay separate tokens instead of vanishing
    into a compound that no dictionary would keep. Pruning after fitting
    (rather than refitting on per-document-deduplicated text) leaves
    gensim's scores and thresholds exactly as they were for every compound
    that is kept; counting adjacency rather than the phraser's greedy output
    keeps a compound's support independent of its overlapping neighbours.

    Returns the removed compounds (sorted).
    """
    table = getattr(phraser, "phrasegrams", None)
    if min_docs <= 1 or not table:
        return []
    keys = set(table)
    delimiter = getattr(phraser, "delimiter", "_")
    holders: set[Tuple[str, Any]] = set()
    for doc, group in zip(tokenized, groups):
        pairs = {f"{a}{delimiter}{b}" for a, b in zip(doc, doc[1:])}
        holders.update((key, group) for key in keys.intersection(pairs))
    support = Counter(key for key, _ in holders)
    rare = sorted(k for k in keys if support[k] < min_docs)
    for key in rare:
        del table[key]
    if rare:
        logging.getLogger(__name__).info(
            f"Phrase detection: dropped {len(rare)} of {len(keys)} learned compounds "
            f"found in fewer than {min_docs} source documents"
        )
    return rare


def drop_fragments(tokens: List[str], fragments: set[str] | None = None) -> List[str]:
    """Drop bare fragments and junk compounds, keeping everything else.

    Runs after phrase detection, so ``["al", "al_azhar"]`` → ``["al_azhar"]``
    while ``"university_press"`` goes and ``"university_medina"`` stays.
    Matching is on the whole token — ``al_azhar`` is never split — so only an
    exact listed token is removed.
    """
    frags = POST_PHRASE_STOPWORDS if fragments is None else fragments
    if not frags or not tokens:
        return tokens
    return [t for t in tokens if t not in frags]


def apply_custom_collocations(
    tokens: List[str],
    collocations: List[Tuple[str, ...]] | None = None,
) -> List[str]:
    """Join custom collocations in a token list.

    Scans for consecutive tokens matching predefined multi-word
    expressions and joins them with underscores.  Supports bigrams,
    trigrams, and longer patterns.

    This is applied *after* gensim phrase detection as a safety net
    for domain-specific collocations the statistics miss.
    """
    if not collocations or not tokens:
        return tokens

    # Build lookup keyed on first token for O(n) scanning
    by_first: Dict[str, List[Tuple[str, ...]]] = {}
    for colloc in collocations:
        by_first.setdefault(colloc[0], []).append(colloc)

    # Sort each group longest-first so longer patterns match before shorter
    for first in by_first:
        by_first[first].sort(key=len, reverse=True)

    result: List[str] = []
    i = 0
    while i < len(tokens):
        matched = False
        candidates = by_first.get(tokens[i])
        if candidates:
            for colloc in candidates:
                n = len(colloc)
                if i + n <= len(tokens) and tuple(tokens[i : i + n]) == colloc:
                    result.append("_".join(colloc))
                    i += n
                    matched = True
                    break
        if not matched:
            result.append(tokens[i])
            i += 1

    return result


def chunk_tokens(tokens: List[str], chunk_size: int) -> List[List[str]]:
    """Split a token list into consecutive ``chunk_size``-token chunks.

    Long documents (periodical issues, books, theses) swamp LDA when
    modeled whole: one doc contributes one topic mixture regardless of
    length, and its vocabulary dominates the dictionary. Training on
    fixed-size chunks instead is the standard DH remedy; a short tail
    (< 25% of chunk_size) is merged into the previous chunk rather than
    kept as a noisy fragment.
    """
    if not tokens:
        return []
    if chunk_size <= 0 or len(tokens) <= chunk_size:
        return [tokens]
    chunks = [tokens[i : i + chunk_size] for i in range(0, len(tokens), chunk_size)]
    if len(chunks) > 1 and len(chunks[-1]) < chunk_size // 4:
        chunks[-2].extend(chunks[-1])
        chunks.pop()
    return chunks


def cap_chunks(chunks: List[List[str]], max_chunks: int | None) -> List[List[str]]:
    """Keep at most ``max_chunks`` chunks, evenly spaced across the document.

    Chunking alone lets length buy influence back: in the references corpus
    ten books and theses supplied 30% of the French training chunks, each
    claimed a topic of its own, and the remaining documents crowded into a
    generic one. Capping per document restores roughly one-document-one-vote
    at training time. The spacing is deterministic (no RNG) and spans the
    whole work, so a book is still represented from introduction to
    conclusion rather than by its opening pages. Training only — prediction
    still infers every chunk.
    """
    if not max_chunks or len(chunks) <= max_chunks:
        return chunks
    if max_chunks == 1:
        return [chunks[len(chunks) // 2]]
    last = len(chunks) - 1
    picks = sorted({round(i * last / (max_chunks - 1)) for i in range(max_chunks)})
    return [chunks[i] for i in picks]


def build_dictionary(
    tokenized_docs: List[List[str]],
    no_below: int = DEFAULT_NO_BELOW,
    no_above: float = DEFAULT_NO_ABOVE,
    groups: List[Any] | None = None,
    keep_n: int = 100000,
) -> Dictionary:
    """Build a gensim Dictionary with document-frequency filtering.

    With *groups* (one source-document id per tokenized unit, e.g. per
    training chunk), *no_below* / *no_above* count distinct SOURCE
    documents, mirroring gensim's ``filter_extremes`` otherwise (inclusive
    bounds, ``int(no_above * n)``, the *keep_n* most frequent kept). Without
    it, gensim counts units — so one book chunked into sixteen training
    chunks passes ``no_below=10`` alone.
    """
    dictionary = Dictionary(tokenized_docs)
    if groups is None:
        dictionary.filter_extremes(no_below=no_below, no_above=no_above, keep_n=keep_n)
        return dictionary
    if len(groups) != len(tokenized_docs):
        raise ValueError("Every tokenized unit needs a source group")
    pairs: set[Tuple[int, Any]] = set()
    for doc, group in zip(tokenized_docs, groups):
        pairs.update((dictionary.token2id[t], group) for t in set(doc))
    source_df = Counter(tid for tid, _ in pairs)
    no_above_abs = int(no_above * len(set(groups)))
    good = [tid for tid, n in source_df.items() if no_below <= n <= no_above_abs]
    good.sort(key=lambda tid: (-source_df[tid], tid))
    dictionary.filter_tokens(good_ids=good[:keep_n] if keep_n is not None else good)
    return dictionary


def build_corpus(
    dictionary: Dictionary,
    tokenized_docs: List[List[str]],
) -> List[List[Tuple[int, int]]]:
    """Convert tokenized documents to bag-of-words corpus."""
    return [dictionary.doc2bow(doc) for doc in tokenized_docs]


#: gensim's default (10) scores the last chunk of every pass only to log a
#: perplexity nobody reads: on 700 long texts it took a fit from 7 s to 23 s.
#: Training-only; a saved model infers the same whatever it was fitted with.
EVAL_EVERY = None


def create_lda_model(
    corpus: List[List[Tuple[int, int]]],
    dictionary: Dictionary,
    num_topics: int = DEFAULT_NUM_TOPICS,
    passes: int = DEFAULT_PASSES,
    iterations: int = DEFAULT_ITERATIONS,
    chunksize: int = DEFAULT_CHUNKSIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    minimum_probability: float = DEFAULT_MINIMUM_PROBABILITY,
    workers: int | None = None,
    logger: logging.Logger | None = None,
) -> LdaModel:
    """Train an LDA model.

    Uses LdaMulticore when *workers* > 1, otherwise single-core LdaModel
    for strict reproducibility.
    """
    log = logger or logging.getLogger(__name__)

    log.info(f"Training LDA: {num_topics} topics, {passes} passes, "
             f"{iterations} iterations, chunksize={chunksize}")

    common_kwargs: Dict[str, Any] = dict(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=passes,
        iterations=iterations,
        chunksize=chunksize,
        random_state=random_state,
        minimum_probability=minimum_probability,
        alpha="auto",
        eta="auto",
        per_word_topics=True,
        eval_every=EVAL_EVERY,
    )

    if workers and workers > 1:
        # LdaMulticore raises NotImplementedError for alpha="auto"; the
        # closest supported prior is a fixed asymmetric one.
        common_kwargs["alpha"] = "asymmetric"
        log.info(
            f"Using LdaMulticore with {workers} workers "
            "(alpha='asymmetric'; learned 'auto' alpha needs the single-core path)"
        )
        model = LdaMulticore(workers=workers, **common_kwargs)
    else:
        log.info("Using single-core LdaModel (reproducible)")
        model = LdaModel(**common_kwargs)

    log.info("LDA training complete.")
    return model


def save_lda_model(
    model: LdaModel,
    dictionary: Dictionary,
    model_dir: Path,
    logger: logging.Logger | None = None,
    phraser: Tuple[Phraser, Phraser] | None = None,
) -> None:
    """Persist model, dictionary and optional phrasers to disk."""
    log = logger or logging.getLogger(__name__)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "lda_model"
    dict_path = model_dir / "dictionary"

    model.save(str(model_path))
    dictionary.save(str(dict_path))

    if phraser is not None:
        bigram_phraser, trigram_phraser = phraser
        bigram_phraser.save(str(model_dir / "bigram_phraser"))
        trigram_phraser.save(str(model_dir / "trigram_phraser"))
        log.info("Bigram and trigram phrasers saved")

    log.info(f"LDA model saved to {model_dir}")


def load_lda_model(
    model_dir: Path,
    logger: logging.Logger | None = None,
) -> Tuple[LdaModel, Dictionary, Tuple[Phraser, Phraser] | None]:
    """Load a previously saved LDA model, dictionary and optional phrasers."""
    from .artifacts import resolve_bundle

    model_dir, _ = resolve_bundle(model_dir)
    log = logger or logging.getLogger(__name__)
    model_path = model_dir / "lda_model"
    dict_path = model_dir / "dictionary"
    bigram_path = model_dir / "bigram_phraser"
    trigram_path = model_dir / "trigram_phraser"

    if not model_path.exists():
        raise FileNotFoundError(f"LDA model not found: {model_path}")
    if not dict_path.exists():
        raise FileNotFoundError(f"Dictionary not found: {dict_path}")

    model = LdaModel.load(str(model_path))
    dictionary = Dictionary.load(str(dict_path))

    phraser = None
    if bigram_path.exists() and trigram_path.exists():
        bigram_phraser = Phraser.load(str(bigram_path))
        trigram_phraser = Phraser.load(str(trigram_path))
        phraser = (bigram_phraser, trigram_phraser)
        log.info("Bigram and trigram phrasers loaded")

    log.info(f"LDA model loaded from {model_dir} ({model.num_topics} topics)")
    return model, dictionary, phraser


def _normalize_token(token: str) -> str:
    """Lowercase, strip accents, and treat ``_`` as a word separator.

    Phrase tokens arrive underscore-joined (``fête_tabaski``). Normalising
    the underscore to a space is what lets the subsumption logic in
    :func:`get_topic_label` recognise them as multi-word — while it kept
    the underscore, every phrase counted as a unigram and labels wasted
    slots on redundant pairs like "fête - tabaski - … - fête_tabaski".

    Hyphens and apostrophes inside a lemma (``sous-préfet``, ``jama'at``,
    ``côte-d'ivoire``) do not split it: the hyphen is kept and apostrophes
    of either kind are dropped, so ``jama'at`` and ``jama’at`` normalise
    alike and a hyphenated lemma stays one word.
    """
    if not token:
        return ""
    t = token.lower().replace("_", " ")
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = "".join(ch for ch in t if ch.isalnum() or ch in {" ", "-"})
    return " ".join(t.split())


# Stopwords normalised the same way, so underscore-joined entries
# ("op_cit", "côte_ivoire") and accented ones still match.
_ALL_LABEL_STOPWORDS_NORM = {
    n for n in (_normalize_token(w) for w in _ALL_LABEL_STOPWORDS) if n
}
_LABEL_STOPWORDS_BY_LANGUAGE: Dict[str, set[str]] = {}


def _label_stopwords_norm(language: str | None) -> set[str]:
    """Label stopwords for one model language (normalised, cached).

    The pre-phrase part honours ``LANGUAGE_PRE_PHRASE_EXEMPTIONS``: a word
    exempted for a language ("die" in English) must not be vetoed in that
    model's labels. Without a language, every set applies, as before.
    """
    if not language:
        return _ALL_LABEL_STOPWORDS_NORM
    if language not in _LABEL_STOPWORDS_BY_LANGUAGE:
        words = LABEL_ONLY_STOPWORDS | POST_PHRASE_STOPWORDS | modeling_stopwords(language)
        _LABEL_STOPWORDS_BY_LANGUAGE[language] = {
            n for n in (_normalize_token(w) for w in words) if n
        }
    return _LABEL_STOPWORDS_BY_LANGUAGE[language]

_ARTIFACT_LABEL_STOPWORDS_NORM = {
    n for n in (_normalize_token(w) for w in ARTIFACT_LABEL_STOPWORDS) if n
}


def _contains_artifact(token_norm: str) -> bool:
    """True when any word of a (possibly compound) label candidate is junk.

    Whole-token matching is deliberate everywhere else — this is the one
    place a component-wise test is right, because a compound built around
    a digitisation artefact is junk however many real words it swallowed.
    """
    return any(part in _ARTIFACT_LABEL_STOPWORDS_NORM for part in token_norm.split())


def _is_subsumed_by_ngram(token_norm: str, selected_norms: List[str]) -> bool:
    """Check if a unigram is already contained within a selected multi-word ngram.

    For example, "cote" is subsumed by "cote ivoire", and "ivoire" is subsumed
    by "cote ivoire".  This prevents labels like "Ivoire - Cote Ivoire - Cote".
    """
    if " " in token_norm:
        return False
    for selected in selected_norms:
        if " " not in selected:
            continue
        if token_norm in selected.split():
            return True
    return False


def compute_corpus_word_probs(
    dictionary: Dictionary,
    corpus: List[List[Tuple[int, int]]] | None = None,
) -> np.ndarray | None:
    """Corpus-wide word probability p(w) over the dictionary vocabulary.

    Counted once from the bag-of-words *corpus* when given; otherwise from
    ``dictionary.cfs`` (collection frequencies persisted with the trained
    dictionary — available at predict time without the training corpus).
    Returns None when no counts are available (relevance re-ranking then
    falls back to pure top-probability labels).
    """
    probs = np.zeros(len(dictionary), dtype=np.float64)
    if corpus is not None:
        for doc in corpus:
            for tid, cnt in doc:
                probs[int(tid)] += cnt
    else:
        for tid, cnt in dictionary.cfs.items():
            if 0 <= int(tid) < len(probs):
                probs[int(tid)] = cnt
    total = probs.sum()
    if total <= 0:
        return None
    return probs / total


def get_topic_label(
    model: LdaModel,
    topic_id: int,
    top_n: int = 6,
    lambda_relevance: float | None = None,
    word_probs: np.ndarray | None = None,
    language: str | None = None,
) -> str:
    """Return a human-readable label for a topic.

    Applies stopword removal and substring-aware deduplication so that
    e.g. "Cote", "Ivoire", "Cote Ivoire" collapse to just "Cote Ivoire".

    When *lambda_relevance* and *word_probs* (from
    :func:`compute_corpus_word_probs`) are given, candidate words are
    re-ranked by LDAvis-style relevance (Sievert & Shirley 2014)::

        relevance(w, k) = λ·log p(w|k) + (1−λ)·log(p(w|k) / p(w))

    so corpus-common words no longer dominate several labels. Re-ranking
    is restricted to the topic's top words by probability (a standard
    practical guard against surfacing ultra-rare noise words), then the
    stopword filter and compound deduplication apply in that order (see
    :func:`_select_label_words`; ranking order is preserved).
    ``lambda_relevance=None`` (the default) is the escape hatch: pure
    top-probability candidates, exactly the old behavior.

    *language* (the model's) applies that language's stopword exemptions to
    the label filter (:func:`_label_stopwords_norm`).
    """
    n_candidates = top_n * 3
    if (
        lambda_relevance is not None
        and word_probs is not None
        and len(word_probs) == model.num_terms
    ):
        eps = 1e-12
        topic_dist = model.get_topics()[int(topic_id)].astype(np.float64)
        # Candidate pool: the topic's own top words by p(w|k), so relevance
        # re-ranks plausible words instead of dredging the whole vocabulary.
        pool = np.argsort(topic_dist)[::-1][: max(50, top_n * 8)]
        p_wk = topic_dist[pool] + eps
        p_w = word_probs[pool] + eps
        relevance = lambda_relevance * np.log(p_wk) + (1.0 - lambda_relevance) * np.log(p_wk / p_w)
        order = pool[np.argsort(relevance)[::-1]][:n_candidates]
        raw_words = [(model.id2word[int(i)], float(topic_dist[int(i)])) for i in order]
    else:
        # Fetch more candidates than needed so we can filter and still fill top_n slots
        raw_words = model.show_topic(int(topic_id), topn=n_candidates)

    stopwords_norm = _label_stopwords_norm(language)
    seen_norms: set[str] = set()
    candidates: List[Tuple[str, str]] = []  # (original, normalized)
    for word, _ in raw_words:
        w_norm = _normalize_token(word)
        if not w_norm:
            continue
        if w_norm in stopwords_norm or _contains_artifact(w_norm):
            continue
        if w_norm in seen_norms:
            continue
        seen_norms.add(w_norm)
        candidates.append((word, w_norm))

    return " - ".join(_select_label_words(candidates, top_n)) or f"Topic_{topic_id}"


def _select_label_words(candidates: List[Tuple[str, str]], top_n: int) -> List[str]:
    """Pick label words in relevance order, deduplicating against compounds.

    Candidates arrive in relevance (or probability) order and keep it:
    compound length confers no priority, so a rare four-word string cannot
    push out the words carrying the topic's mass. Subsumption only removes
    redundancy: a unigram already contained in a selected compound is
    skipped, and a compound arriving after one or more of its unigrams were
    selected takes the first such unigram's slot (the others are dropped) —
    it says the same thing more specifically, at the rank its word earned.
    Once *top_n* words are selected, lower-ranked candidates are ignored.
    """
    selected: List[Tuple[str, str]] = []
    for word, w_norm in candidates:
        if len(selected) >= top_n:
            break
        if _is_subsumed_by_ngram(w_norm, [n for _, n in selected]):
            continue
        parts = set(w_norm.split()) if " " in w_norm else set()
        covered = [i for i, (_, n) in enumerate(selected) if " " not in n and n in parts]
        if covered:
            selected[covered[0]] = (word, w_norm)
            for i in reversed(covered[1:]):
                del selected[i]
        else:
            selected.append((word, w_norm))
    return [word for word, _ in selected]


def count_vocab_tokens(dictionary: Dictionary, tokens: List[str]) -> int:
    """Number of token occurrences the model can see (in its dictionary)."""
    vocab = dictionary.token2id
    return sum(1 for t in tokens if t in vocab)


#: How a chunked document's per-chunk distributions are averaged. Legacy
#: bundles weight by every post-stopword token; fits recording
#: ``chunk_weighting = "in_vocabulary_tokens"`` weight by the tokens the
#: dictionary knows, so a chunk of OCR noise or another language (mostly
#: out-of-vocabulary, its distribution near the prior) no longer counts like
#: a content chunk.
CHUNK_WEIGHTINGS = ("all_tokens", "in_vocabulary_tokens")


def _infer_distribution(model, dictionary, tokens, chunk_words, chunk_weighting="all_tokens"):
    """Initialize each document independently of processing order/cache hits.

Gensim draws the variational initialization from a mutable model RNG. A
document-derived seed and restoration of that RNG make partial theta reuse
produce exactly the same distributions as fresh inference for every row.
"""
    if chunk_weighting not in CHUNK_WEIGHTINGS:
        raise ValueError(f"Unknown chunk weighting {chunk_weighting!r}")
    seed = int.from_bytes(hashlib.sha256("\0".join(tokens).encode()).digest()[:4], "little")
    original_rng = model.random_state
    model.random_state = np.random.RandomState(seed)
    try:
        dist = np.zeros(model.num_topics)
        total_weight = 0
        chunks = chunk_tokens(tokens, chunk_words) if chunk_words else [tokens]
        for chunk in chunks:
            bow = dictionary.doc2bow(chunk)
            if not bow:
                continue
            weight = (sum(count for _, count in bow) if chunk_weighting == "in_vocabulary_tokens"
                      else len(chunk))
            for tid, prob in model.get_document_topics(bow, minimum_probability=0.0):
                dist[int(tid)] += float(prob) * weight
            total_weight += weight
        return dist / total_weight if total_weight else None
    finally:
        model.random_state = original_rng


def predict_document(
    model: LdaModel,
    dictionary: Dictionary,
    tokens: List[str],
    minimum_probability: float = DEFAULT_MINIMUM_PROBABILITY,
    topk: int = DEFAULT_TOPIC_TOPK,
    chunk_words: int | None = None,
    lambda_relevance: float | None = None,
    word_probs: np.ndarray | None = None,
    return_distribution: bool = False,
    topic_labels: Dict[int, str] | None = None,
    min_vocab_tokens: int | None = None,
    chunk_weighting: str = "all_tokens",
) -> Tuple[Any, ...]:
    """Predict topics for a single tokenized document.

    With *min_vocab_tokens*, a document with fewer in-vocabulary tokens
    than that gets no assignment (topic, probability, label and top-k are
    None) — a one-word document would otherwise score a confident topic.
    Its distribution is still returned when *return_distribution* is set,
    so exports can carry and flag it.

    Returns (topic_id, probability, label, topk_str) — the dominant topic
    plus a compact top-k distribution string ``"id:prob|id:prob|..."``
    (descending probability, entries below *minimum_probability* dropped).
    Returns (None, None, None, None) for empty docs.

    With *return_distribution* set, a fifth element is appended: the full
    document-topic distribution as a list of ``num_topics`` floats (theta),
    or None for empty docs.

    *lambda_relevance* / *word_probs* are forwarded to
    :func:`get_topic_label` for relevance-weighted labels.

    With *chunk_words* set (models trained on chunks), the document is
    split into chunks, each chunk is inferred separately, and the
    distributions are averaged weighted by chunk length — so a book and
    an article both yield one comparable document-level mixture.
    """
    empty = (None, None, None, None, None) if return_distribution else (None, None, None, None)
    if not tokens:
        return empty

    dist = _infer_distribution(model, dictionary, tokens, chunk_words, chunk_weighting)
    if dist is None:
        return empty
    if min_vocab_tokens and count_vocab_tokens(dictionary, tokens) < min_vocab_tokens:
        return empty[:4] + ([float(p) for p in dist],) if return_distribution else empty
    ranked = [(int(tid), float(dist[tid])) for tid in np.argsort(dist)[::-1]]

    best_topic_id, best_prob = ranked[0]
    label = topic_labels[int(best_topic_id)] if topic_labels is not None else get_topic_label(
        model, best_topic_id,
        lambda_relevance=lambda_relevance, word_probs=word_probs,
    )
    topk_str = "|".join(
        f"{int(tid)}:{prob:.4f}"
        for tid, prob in ranked[:topk]
        if prob >= minimum_probability
    )
    result = (int(best_topic_id), float(best_prob), label, topk_str or None)
    if return_distribution:
        return result + ([float(p) for p in dist],)
    return result


def apply_phraser(tokens: List[str], phraser: Tuple[Phraser, Phraser] | None) -> List[str]:
    """Apply bigram+trigram phrasers to a token list."""
    if phraser is None:
        return tokens
    bigram_phraser, trigram_phraser = phraser
    tokens = bigram_phraser[tokens]
    tokens = trigram_phraser[tokens]
    return list(tokens)


def tokenize_for_prediction(
    text: str,
    stopwords: set[str] | None,
    phraser: Tuple[Phraser, Phraser] | None,
    min_token_length: int = 2,
    custom_collocations: List[Tuple[str, ...]] | None = None,
    fragment_stopwords: set[str] | None = None,
    text_gate: Callable[[str], str] | None = None,
) -> List[str]:
    """Reproduce training-time tokenization for a single document.

    The inference-side mirror of :func:`tokenize_documents`: same stopword
    pass, same phrasers, same collocations, same post-phrase fragment
    filter. Every caller that scores documents against a trained model must
    go through here — training and prediction drifting apart silently
    mis-assigns topics.
    """
    if text_gate is not None and text:
        text = text_gate(str(text))
    tokens = simple_tokenize(text, stopwords or set(), min_token_length)
    tokens = apply_phraser(tokens, phraser)
    collocations = custom_collocations if custom_collocations is not None else CUSTOM_COLLOCATIONS
    tokens = apply_custom_collocations(tokens, collocations)
    return drop_fragments(tokens, fragment_stopwords)


def predict_batch(
    model: LdaModel,
    dictionary: Dictionary,
    batch: Dict[str, List[Any]],
    text_col: str,
    topic_id_col: str,
    topic_prob_col: str,
    topic_label_col: str,
    stopwords: set[str] | None = None,
    min_token_length: int = 2,
    phraser: Tuple[Phraser, Phraser] | None = None,
    topic_topk_col: str | None = None,
    topk: int = DEFAULT_TOPIC_TOPK,
    chunk_words: int | None = None,
    language: str = "Français",
    model_name_col: str | None = None,
    model_name: str | None = None,
    theta_col: str | None = None,
    lambda_relevance: float | None = None,
    word_probs: np.ndarray | None = None,
    custom_collocations: List[Tuple[str, ...]] | None = None,
    fragment_stopwords: set[str] | None = None,
    topic_labels: Dict[int, str] | None = None,
    include_unknown_language: bool = False,
    min_vocab_tokens: int | None = None,
    evidence_col: str | None = None,
    chunk_weighting: str = "all_tokens",
    excluded_ids: set[str] | frozenset[str] | None = None,
    text_gate: Callable[[str], str] | None = None,
) -> Dict[str, List[Any]]:
    """Predict topics for a HuggingFace dataset batch (batched map function).

    Only rows whose ``language`` equals *language* are processed. Skipped
    rows KEEP whatever topic values the batch already carries (None on a
    first run) — so per-language models compose: the French model fills
    French rows, then an English model fills English rows without erasing
    the French ones. When *topic_topk_col* is set, a compact top-k
    distribution string (``"id:prob|id:prob|..."``) is stored alongside
    the dominant topic.

    When *model_name_col* is set, *model_name* (the model identity,
    ``lda-sha256:<digest>``) is written for every row this pass computes,
    so FR/EN models sharing the lda_* columns stay disambiguated; skipped
    rows keep their existing value (same preserve pattern as the topic
    columns).

    *min_vocab_tokens* is the minimum-evidence floor: a computed row with
    fewer in-vocabulary tokens gets null topic columns (it still carries
    *model_name*, recording that this model declined it). *evidence_col*,
    when set, receives each computed row's in-vocabulary token count.

    *excluded_ids* (``o:id`` strings from the reviewed topic-model exclusion
    registry) get the same shape without inference: null topic columns, the
    *model_name*, and no theta or evidence count.

    When *theta_col* is set, the full document-topic distribution (list of
    ``num_topics`` floats) is stored for computed rows (None elsewhere),
    including rows below the evidence floor — the caller extracts it into
    ``predictions/<run>/doc_topics.parquet`` and drops the column before
    pushing.

    *lambda_relevance* / *word_probs* enable relevance-weighted labels
    (see :func:`get_topic_label`); both default to the legacy behavior.
    """
    texts = batch[text_col]
    languages = batch.get("language", [None] * len(texts))
    if excluded_ids and "o:id" not in batch:
        raise ValueError("Topic-model exclusions need an 'o:id' column")
    ids = batch.get("o:id", [None] * len(texts))

    def _existing(col: str | None) -> List[Any]:
        vals = batch.get(col) if col else None
        return list(vals) if vals is not None else [None] * len(texts)

    topics: List[int | None] = _existing(topic_id_col)
    probabilities: List[float | None] = _existing(topic_prob_col)
    labels: List[str | None] = _existing(topic_label_col)
    topks: List[str | None] = _existing(topic_topk_col)
    model_names: List[str | None] = _existing(model_name_col)
    # Theta and evidence are per-pass outputs, never merged from existing data.
    thetas: List[List[float] | None] = [None] * len(texts)
    evidence: List[int | None] = [None] * len(texts)

    sw = stopwords or set()

    for i, text in enumerate(texts):
        lang = languages[i] if i < len(languages) else None
        unknown = lang is None or not str(lang).strip()
        if (unknown and not include_unknown_language) or (not unknown and lang != language):
            continue
        if not text or not str(text).strip():
            # A removed source text must not retain an old topic assignment.
            topics[i] = probabilities[i] = labels[i] = topks[i] = model_names[i] = None
            continue
        if excluded_ids and str(ids[i]) in excluded_ids:
            # Reviewed exclusion: assessed by this model, deliberately left
            # without a topic (as below the evidence floor).
            topics[i] = probabilities[i] = labels[i] = topks[i] = None
            model_names[i] = model_name
            continue

        tokens = tokenize_for_prediction(
            text, sw, phraser, min_token_length,
            custom_collocations=custom_collocations, fragment_stopwords=fragment_stopwords,
            text_gate=text_gate,
        )
        tid, prob, label, topk_str, theta = predict_document(
            model, dictionary, tokens, topk=topk, chunk_words=chunk_words,
            lambda_relevance=lambda_relevance, word_probs=word_probs,
            return_distribution=True,
            topic_labels=topic_labels,
            min_vocab_tokens=min_vocab_tokens,
            chunk_weighting=chunk_weighting,
        )
        topics[i] = tid
        probabilities[i] = prob
        labels[i] = topic_labels.get(tid, label) if topic_labels is not None and tid is not None else label
        topks[i] = topk_str
        model_names[i] = model_name
        thetas[i] = theta
        evidence[i] = count_vocab_tokens(dictionary, tokens)

    batch[topic_id_col] = topics
    batch[topic_prob_col] = probabilities
    batch[topic_label_col] = labels
    if topic_topk_col is not None:
        batch[topic_topk_col] = topks
    if model_name_col is not None:
        batch[model_name_col] = model_names
    if theta_col is not None:
        batch[theta_col] = thetas
    if evidence_col is not None:
        batch[evidence_col] = evidence
    return batch


def compute_coherence(
    model: LdaModel,
    tokenized_docs: List[List[str]],
    dictionary: Dictionary,
    corpus: List[List[Tuple[int, int]]],
    logger: logging.Logger,
) -> Dict[str, Any]:
    """Compute coherence metrics (C_v, NPMI, U_Mass) and topic diversity."""
    metrics: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "num_topics": model.num_topics,
        "num_documents": len(tokenized_docs),
    }

    for coherence_type, needs_corpus in [("c_v", False), ("c_npmi", False), ("u_mass", True)]:
        try:
            kwargs: Dict[str, Any] = dict(
                model=model,
                texts=tokenized_docs,
                dictionary=dictionary,
                coherence=coherence_type,
            )
            if needs_corpus:
                kwargs["corpus"] = corpus
            cm = CoherenceModel(**kwargs)
            score = cm.get_coherence()
            per_topic = cm.get_coherence_per_topic()
            metrics[coherence_type] = {
                "score": float(score),
                "per_topic": [float(s) for s in per_topic],
            }
            logger.info(f"Coherence {coherence_type}: {score:.4f}")
        except Exception as e:
            logger.warning(f"Could not compute {coherence_type}: {e}")
            metrics[coherence_type] = {"error": str(e)}

    # Topic diversity
    all_words: List[str] = []
    for tid in range(model.num_topics):
        all_words.extend(w for w, _ in model.show_topic(tid, topn=10))
    unique = set(all_words)
    diversity = len(unique) / len(all_words) if all_words else 0
    metrics["topic_diversity"] = {"score": float(diversity)}
    logger.info(f"Topic diversity: {diversity:.4f}")

    return metrics


def pipeline_version() -> str:
    """The installed package version (``pyproject.toml``), recorded with every
    model. It used to be a hardcoded ``"1.1.0"`` that matched no release."""
    from importlib import metadata

    try:
        return metadata.version("iwac-hugging-face")
    except metadata.PackageNotFoundError:
        return "unknown"


def export_topic_table(
    model: LdaModel,
    model_dir: Path,
    *,
    model_name: str,
    counts: Dict[int, int] | None = None,
    top_n: int = 6,
    top_words: int = 15,
    lambda_relevance: float | None = None,
    word_probs: np.ndarray | None = None,
    labels: Dict[int, str] | None = None,
) -> Path:
    """Write ``topics.csv`` into *model_dir*: one row per topic of this model.

    The caller passes the prediction run directory
    (``<model root>/predictions/<timestamp>/``), never the sealed bundle.

    ``lda_topic_id`` is only meaningful next to the model that produced it; this
    table is the lookup a reader needs — the label the dataset carries, the
    top words with their probabilities, and how many documents this run
    assigned to the topic as dominant. Topic ids are per model, so the table
    carries ``lda_model_name`` like the dataset column does.
    """
    import csv

    counts = counts or {}
    total = sum(counts.values())
    path = model_dir / "topics.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "lda_model_name", "lda_topic_id", "lda_topic_label", "top_words",
            "n_documents", "share",
        ])
        for tid in range(model.num_topics):
            label = labels[tid] if labels is not None else get_topic_label(
                model, tid, top_n=top_n, lambda_relevance=lambda_relevance,
                word_probs=word_probs,
            )
            words = "|".join(
                f"{word}:{prob:.4f}" for word, prob in model.show_topic(tid, topn=top_words)
            )
            n = int(counts.get(tid, 0))
            writer.writerow([
                model_name, tid, label, words, n,
                f"{n / total:.4f}" if total else "",
            ])
    return path


def save_model_parameters(
    model_dir: Path,
    num_topics: int,
    passes: int,
    iterations: int,
    chunksize: int,
    no_below: int,
    no_above: float,
    stopwords_used: List[str],
    fragment_stopwords: List[str] | None = None,
    coherence_metrics: Dict[str, Any] | None = None,
    extra_info: Dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
    alpha: str = "auto",
    lambda_relevance: float | None = None,
    evaluation: Dict[str, Any] | None = None,
    preprocessing: Dict[str, Any] | None = None,
    topic_labels: Dict[int, str] | None = None,
) -> Path:
    """Save training parameters to JSON for reproducibility.

    *lambda_relevance* records the LDAvis-style label re-ranking weight
    (None = pure top-probability labels). *evaluation* records sweep
    robustness settings (``sweep_n_seeds``, ``holdout_fraction``) under a
    top-level ``evaluation`` key; the per-k sweep values live in
    ``extra.topic_optimization.results``.
    """
    params: Dict[str, Any] = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "method": "LDA (gensim)",
            "pipeline_version": pipeline_version(),
        },
        "lda": {
            "num_topics": num_topics,
            "passes": passes,
            "iterations": iterations,
            "chunksize": chunksize,
            "alpha": alpha,
            "eta": "auto",
            "random_state": DEFAULT_RANDOM_STATE,
            "label_lambda_relevance": lambda_relevance,
        },
        "dictionary_filter": {
            "no_below": no_below,
            "no_above": no_above,
        },
        "stopwords": {
            "count": len(stopwords_used),
            "words": sorted(stopwords_used),
            # Removed after phrase detection: bare fragments whose compounds
            # must survive, plus whole compounds that are apparatus.
            "fragments": sorted(
                POST_PHRASE_STOPWORDS if fragment_stopwords is None else fragment_stopwords
            ),
        },
    }

    if evaluation:
        params["evaluation"] = evaluation
    if preprocessing is not None:
        params["preprocessing"] = preprocessing
    if topic_labels is not None:
        params["topic_labels"] = topic_labels
    if coherence_metrics:
        params["coherence_metrics"] = coherence_metrics
    if extra_info:
        params["extra"] = extra_info

    model_dir.mkdir(parents=True, exist_ok=True)
    params_path = model_dir / "training_parameters.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2, cls=_NumpyJSONEncoder)

    if logger:
        logger.info(f"Parameters saved: {params_path}")
    return params_path


HOLDOUT_METRIC_NOTE = (
    "gensim LdaModel.log_perplexity per-word bound on held-out source documents; "
    "theta is inferred from the same held-out words it scores, so this is not a "
    "document-completion estimate (optimistic, report-only)"
)


def sweep_ranking(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Best and runner-up k by mean C_v, and whether they are distinguishable.

    The gap counts as distinguishable only when it exceeds the larger of
    the two seed standard deviations. With a single seed there is no sd and
    ``distinguishable`` is None (unknown, not "yes").
    """
    scored = sorted(
        (r for r in results if r.get("c_v") is not None),
        key=lambda r: (-r["c_v"], r["k"]),
    )
    if not scored:
        raise RuntimeError("Every C_v coherence computation failed; no model was selected")
    best = scored[0]
    ranking: Dict[str, Any] = {
        "best_k": best["k"], "best_c_v": best["c_v"],
        "runner_up_k": None, "runner_up_c_v": None, "gap": None,
        "seed_sd": None, "distinguishable": None,
    }
    if len(scored) > 1:
        second = scored[1]
        ranking.update(runner_up_k=second["k"], runner_up_c_v=second["c_v"],
                       gap=best["c_v"] - second["c_v"])
        sds = [r.get("c_v_sd") for r in (best, second) if r.get("c_v_sd") is not None]
        if sds:
            ranking["seed_sd"] = max(sds)
            ranking["distinguishable"] = ranking["gap"] > ranking["seed_sd"]
    return ranking


def topic_stability_jaccard(
    models: List[LdaModel],
    topn: int = STABILITY_TOPN_WORDS,
) -> float | None:
    """Topic-stability score across seed models: mean best-match Jaccard.

    For each pair of models, every topic is represented by the set of its
    top-*topn* words and topics are aligned one-to-one by the optimal
    (Hungarian) assignment, which maximises the total Jaccard; unequal
    topic counts match min(k_a, k_b) pairs. Greedy best-first matching,
    used before, scored about 0.013-0.015 lower at k = 16-64.
    The pair's score is the mean Jaccard of the matched topics; the
    returned score is the mean over all model pairs. 1.0 = seeds recover
    identical topics; ~0 = seeds disagree completely. Returns None with
    fewer than two models.
    """
    if len(models) < 2:
        return None

    top_words = [
        [set(w for w, _ in m.show_topic(t, topn=topn)) for t in range(m.num_topics)]
        for m in models
    ]

    pair_scores: List[float] = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a_tops, b_tops = top_words[i], top_words[j]
            if not a_tops or not b_tops:
                pair_scores.append(0.0)
                continue
            jaccard = np.array([[len(a & b) / len(a | b) if a | b else 0.0 for b in b_tops]
                                for a in a_tops])
            # Optimal one-to-one alignment (Hungarian algorithm): greedy
            # best-first matching can strand a topic on a poor partner.
            rows, cols = linear_sum_assignment(jaccard, maximize=True)
            pair_scores.append(float(jaccard[rows, cols].mean()))

    return float(np.mean(pair_scores))


def find_optimal_topics(
    corpus: List[List[Tuple[int, int]]],
    dictionary: Dictionary,
    tokenized_docs: List[List[str]],
    topic_range_start: int = DEFAULT_TOPIC_RANGE_START,
    topic_range_end: int = DEFAULT_TOPIC_RANGE_END,
    topic_range_step: int = DEFAULT_TOPIC_RANGE_STEP,
    sweep_passes: int = DEFAULT_SWEEP_PASSES,
    sweep_iterations: int = DEFAULT_SWEEP_ITERATIONS,
    chunksize: int = DEFAULT_CHUNKSIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_seeds: int = 1,
    holdout_corpus: List[List[Tuple[int, int]]] | None = None,
    logger: logging.Logger | None = None,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Sweep a range of topic counts; return the k with highest mean C_v.

    The sweep is a diagnostic. The returned k is only used when the caller
    explicitly opts in (``--select-k-from-sweep``), and
    :func:`sweep_ranking` says whether it is distinguishable from the
    runner-up at all. Coherence is not evidence of historical validity.
    Compare the full curve, seed stability and reviewed documents.

    Sweep models train at reduced settings (*sweep_passes* /
    *sweep_iterations*) — enough for a stable *relative* C_v ranking; the
    caller retrains the winning k at full production settings afterwards.

    With *n_seeds* > 1, each candidate k trains n_seeds reduced models
    (random_state, random_state+1, ...), the winning k is picked by MEAN
    C_v instead of a single noisy draw, and each k additionally reports
    the C_v standard deviation (sample sd) plus a topic-stability score
    (see :func:`topic_stability_jaccard`). n_seeds=1 is the exact legacy
    behavior. Secondary metrics (NPMI, U_Mass) are computed on the
    first-seed model only, to keep the sweep cost linear in n_seeds.

    With *holdout_corpus* set (bow docs unseen during training), each k
    also reports held-out ``log_perplexity`` (gensim's per-word likelihood
    bound; higher, i.e. less negative, is better), averaged over seeds.
    gensim infers each held-out document's topic mixture from the very
    words it then scores, so this is NOT a document-completion estimate
    and is optimistic; it is report-only (see :data:`HOLDOUT_METRIC_NOTE`).

    Returns:
        best_k: the number of topics with the highest (mean) C_v score
                (ties keep the smallest k).
        results: list of dicts with keys ``k``, ``c_v`` (mean over seeds),
                 ``c_v_sd``, ``c_v_per_seed``, ``stability_jaccard``,
                 ``holdout_log_perplexity``, ``c_npmi``, ``u_mass`` for
                 every tested value, so users can inspect the full curve.
    """
    log = logger or logging.getLogger(__name__)
    n_seeds = max(1, int(n_seeds))

    candidates = list(range(topic_range_start, topic_range_end + 1, topic_range_step))
    seeds = [random_state + s for s in range(n_seeds)]
    log.info(
        f"Optimising num_topics: testing {candidates} "
        f"({len(candidates)} k values x {n_seeds} seed(s) {seeds} at sweep settings: "
        f"passes={sweep_passes}, iterations={sweep_iterations})"
        + (f"; held-out eval on {len(holdout_corpus)} docs" if holdout_corpus else "")
    )

    results: List[Dict[str, Any]] = []
    if not candidates:
        raise ValueError("Topic sweep must contain at least one candidate")
    best_k = candidates[0]
    best_cv = -1.0

    for k in track(candidates, description="Topic optimisation"):
        seed_models: List[LdaModel] = []
        cv_per_seed: List[float | None] = []
        perplexities: List[float] = []

        for seed in seeds:
            log.info(f"Training LDA with k={k} (seed={seed})...")
            model = LdaModel(
                corpus=corpus,
                id2word=dictionary,
                num_topics=k,
                passes=sweep_passes,
                iterations=sweep_iterations,
                chunksize=chunksize,
                random_state=seed,
                alpha="auto",
                eta="auto",
                per_word_topics=True,
                eval_every=EVAL_EVERY,
            )
            seed_models.append(model)

            # C_v (primary criterion), per seed
            try:
                cm_cv = CoherenceModel(
                    model=model, texts=tokenized_docs,
                    dictionary=dictionary, coherence="c_v",
                )
                cv = float(cm_cv.get_coherence())
                if not np.isfinite(cv):
                    raise ValueError("Coherence is nonfinite")
                cv_per_seed.append(cv)
                log.info(f"  k={k} seed={seed}  C_v={cv:.4f}")
            except Exception as e:
                log.warning(f"  k={k} seed={seed}  C_v failed: {e}")
                cv_per_seed.append(None)

            # Held-out log-perplexity (per-word bound; higher = better)
            if holdout_corpus:
                try:
                    value = float(model.log_perplexity(holdout_corpus))
                    if not np.isfinite(value):
                        raise ValueError("Held-out log-perplexity is nonfinite")
                    perplexities.append(value)
                except Exception as e:
                    log.warning(f"  k={k} seed={seed}  log_perplexity failed: {e}")

        entry: Dict[str, Any] = {"k": k}

        cv_valid = [c for c in cv_per_seed if c is not None]
        if cv_valid:
            mean_cv = float(np.mean(cv_valid))
            entry["c_v"] = mean_cv
            entry["c_v_sd"] = float(np.std(cv_valid, ddof=1)) if len(cv_valid) > 1 else None
            if mean_cv > best_cv:
                best_cv = mean_cv
                best_k = k
        else:
            entry["c_v"] = None
            entry["c_v_sd"] = None
        entry["c_v_per_seed"] = cv_per_seed if n_seeds > 1 else None

        # Topic stability across seeds (None when n_seeds == 1)
        entry["stability_jaccard"] = topic_stability_jaccard(seed_models)

        entry["holdout_log_perplexity"] = (
            float(np.mean(perplexities)) if perplexities else None
        )

        if n_seeds > 1 and entry["c_v"] is not None:
            log.info(
                f"  k={k}  mean C_v={entry['c_v']:.4f}"
                + (f" (sd={entry['c_v_sd']:.4f})" if entry["c_v_sd"] is not None else "")
                + (f"  stability={entry['stability_jaccard']:.3f}"
                   if entry["stability_jaccard"] is not None else "")
            )

        # Secondary metrics on the first-seed model only (cost control)
        first_model = seed_models[0]
        try:
            cm_npmi = CoherenceModel(
                model=first_model, texts=tokenized_docs,
                dictionary=dictionary, coherence="c_npmi",
            )
            value = float(cm_npmi.get_coherence())
            entry["c_npmi"] = value if np.isfinite(value) else None
        except Exception:
            entry["c_npmi"] = None

        try:
            cm_umass = CoherenceModel(
                model=first_model, corpus=corpus,
                dictionary=dictionary, coherence="u_mass",
            )
            value = float(cm_umass.get_coherence())
            entry["u_mass"] = value if np.isfinite(value) else None
        except Exception:
            entry["u_mass"] = None

        results.append(entry)

    if all(r.get("c_v") is None for r in results):
        raise RuntimeError("Every C_v coherence computation failed; no model was selected")
    else:
        label = "mean C_v" if n_seeds > 1 else "C_v"
        log.info(f"Highest {label}: k={best_k} ({label}={best_cv:.4f}); diagnostic, not a selection rule")
    return best_k, results
