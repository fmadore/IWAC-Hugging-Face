"""Input gates applied to ``lemma_nostop`` before LDA tokenization.

Issue #62 (periodicals) and #63 (references). Every gate here either changes
what a model is trained on or which rows it assigns, so each one is frozen
into the bundle's preprocessing (text gates) or recorded in its training
parameters (row gates), and the same code runs at fit and at prediction.

Text gates, applied to the raw whitespace tokens of ``lemma_nostop``:

* :func:`strip_boilerplate` removes recurring per-title boilerplate
  (mastheads, impressums, rubric headers, fixed epigraphs): token n-grams
  found in at least ``min_share`` of the issues of one title, detected on the
  training texts by :func:`detect_boilerplate` and frozen as a list.
* :func:`passage_gate` drops 500-token passages whose share of tokens absent
  from a reference vocabulary (lemma types of at least five French press
  articles) exceeds a threshold. It catches damaged OCR and tabular name
  lists. The score is keyed to French press vocabulary, so it is configured
  only for French periodical models; it is a collection-internal diagnostic,
  not a validated quality score.

Row gates:

* :func:`language_mismatch` flags a row whose text disagrees with its
  catalogued language (function-word counts on ``lemma_text``), so it is
  neither trained on nor routed to the wrong language's model.
* :func:`edition_duplicates` finds texts already present verbatim in other
  documents (two editions of one study, an edited volume beside its
  chapters), so a duplicated text cannot make a topic of its own; each
  verbatim text is trained on once.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .constants import CONFIG_PRESETS, topic_model_exclusions

GATES_VERSION = 1

# ── Boilerplate (mastheads, impressums, epigraphs) ──────────────────


def _ngrams(tokens: Sequence[str], n: int) -> Iterable[Tuple[str, ...]]:
    return (tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def detect_boilerplate(texts: Sequence[str], titles: Sequence[Any], *, n: int = 6,
                       min_share: float = 0.5, min_issues: int = 10) -> Dict[str, List[List[str]]]:
    """Token n-grams present in at least *min_share* of one title's issues.

    Returns ``{title: [ngram tokens, ...]}`` sorted for a stable fingerprint.
    Titles with fewer than *min_issues* texts are skipped: with a handful of
    issues, recurring content cannot be told from boilerplate.
    """
    by_title: Dict[str, List[str]] = defaultdict(list)
    for text, title in zip(texts, titles, strict=True):
        key = str(title or "").strip()
        if key and text:
            by_title[key].append(text)
    found: Dict[str, List[List[str]]] = {}
    for title, docs in sorted(by_title.items()):
        if len(docs) < min_issues:
            continue
        counts: Counter = Counter()
        for doc in docs:
            counts.update(set(_ngrams(doc.split(), n)))
        keep = sorted(list(g) for g, c in counts.items() if c / len(docs) >= min_share)
        if keep:
            found[title] = keep
    return found


def boilerplate_set(boilerplate: Mapping[str, Sequence[Sequence[str]]] | None) -> frozenset:
    """All frozen n-grams as one set (applied subset-wide, title-agnostic)."""
    return frozenset(tuple(g) for grams in (boilerplate or {}).values() for g in grams)


def strip_boilerplate(tokens: List[str], grams: frozenset, n: int) -> List[str]:
    """Remove every token covered by a frozen n-gram (overlaps merge)."""
    if not grams or len(tokens) < n:
        return tokens
    drop = [False] * len(tokens)
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i:i + n]) in grams:
            for k in range(i, i + n):
                drop[k] = True
    return [t for t, d in zip(tokens, drop) if not d]


# ── Passage damage gate ─────────────────────────────────────────────


def passage_gate(tokens: List[str], vocabulary: frozenset, passage_words: int,
                 max_oov_share: float) -> Tuple[List[str], int, int]:
    """Drop passages whose out-of-vocabulary share exceeds *max_oov_share*.

    A short tail (under half a passage) is judged together with the passage
    before it, so a few odd closing tokens cannot condemn or excuse it alone.
    Returns ``(kept_tokens, n_passages, n_dropped)``.
    """
    if not tokens:
        return tokens, 0, 0
    bounds = list(range(0, len(tokens), passage_words))
    if len(bounds) > 1 and len(tokens) - bounds[-1] < passage_words // 2:
        bounds.pop()
    kept: List[str] = []
    dropped = 0
    for j, start in enumerate(bounds):
        end = bounds[j + 1] if j + 1 < len(bounds) else len(tokens)
        part = tokens[start:end]
        oov = sum(t not in vocabulary for t in part) / len(part)
        if oov > max_oov_share:
            dropped += 1
        else:
            kept.extend(part)
    return kept, len(bounds), dropped


# ── Combined text gate ──────────────────────────────────────────────


class TextGate:
    """Frozen text gates of one bundle, built from its preprocessing dict."""

    def __init__(self, preprocessing: Mapping[str, Any]):
        bp = preprocessing.get("boilerplate") or {}
        self.boilerplate_n = int(bp.get("n", 6))
        self.boilerplate = boilerplate_set(bp.get("ngrams"))
        pg = preprocessing.get("passage_gate") or {}
        self.vocabulary = frozenset(pg.get("vocabulary") or ())
        self.passage_words = int(pg.get("passage_words", 500))
        self.max_oov_share = pg.get("max_oov_share")
        self.active = bool(self.boilerplate or (self.vocabulary and self.max_oov_share is not None))
        self.stats = Counter()

    def __call__(self, text: str) -> str:
        if not self.active or not text:
            return text
        tokens = text.split()
        if self.boilerplate:
            before = len(tokens)
            tokens = strip_boilerplate(tokens, self.boilerplate, self.boilerplate_n)
            self.stats["boilerplate_tokens"] += before - len(tokens)
        if self.vocabulary and self.max_oov_share is not None:
            tokens, n, dropped = passage_gate(tokens, self.vocabulary, self.passage_words,
                                              float(self.max_oov_share))
            self.stats["passages"] += n
            self.stats["passages_dropped"] += dropped
        return " ".join(tokens)


def text_gate_settings(*, boilerplate: Mapping[str, Sequence[Sequence[str]]] | None = None,
                       boilerplate_n: int = 6, boilerplate_min_share: float = 0.5,
                       boilerplate_min_issues: int = 10, vocabulary: Iterable[str] | None = None,
                       vocabulary_source: Mapping[str, Any] | None = None,
                       passage_words: int = 500, max_oov_share: float | None = None) -> dict:
    """Preprocessing entries for the text gates (only the configured ones)."""
    out: dict = {}
    if boilerplate:
        out["boilerplate"] = {
            "n": boilerplate_n, "min_share": boilerplate_min_share,
            "min_issues": boilerplate_min_issues,
            "ngrams": {k: [list(g) for g in v] for k, v in sorted(boilerplate.items())},
        }
    if vocabulary is not None and max_oov_share is not None:
        out["passage_gate"] = {
            "passage_words": passage_words, "max_oov_share": max_oov_share,
            "vocabulary_source": dict(vocabulary_source or {}),
            "vocabulary": sorted(set(vocabulary)),
        }
    if out:
        out["gates_version"] = GATES_VERSION
    return out


def reference_vocabulary(texts: Iterable[str], min_docs: int = 5) -> List[str]:
    """Lemma types present in at least *min_docs* of *texts*."""
    df: Counter = Counter()
    for text in texts:
        if text:
            df.update(set(str(text).split()))
    return sorted(w for w, c in df.items() if c >= min_docs)


# ── Language guard ──────────────────────────────────────────────────

FUNCTION_WORDS = {
    "Français": frozenset({"le", "la", "de", "et", "un", "une", "à", "que", "qui", "dans", "pour",
                           "ne", "pas", "être", "avoir", "du", "des", "au", "ce", "il"}),
    "Anglais": frozenset({"the", "of", "and", "be", "to", "in", "that", "for", "it", "with", "as",
                          "on", "by", "this", "have", "not", "which", "from", "at", "a"}),
}


def language_mismatch(lemma_text: str | None, language: str, min_hits: int = 20) -> bool:
    """True when another language's function words outnumber this one's.

    Needs at least *min_hits* function-word tokens in total; shorter or
    unscorable texts (languages without a list) are never flagged.
    """
    own = FUNCTION_WORDS.get(language)
    if own is None or not lemma_text:
        return False
    counts = Counter(str(lemma_text).lower().split())
    own_hits = sum(counts[w] for w in own)
    others = [sum(counts[w] for w in words) for lang, words in FUNCTION_WORDS.items() if lang != language]
    best_other = max(others, default=0)
    return own_hits + best_other >= min_hits and best_other > own_hits


# ── Rows a subset's models never assign ─────────────────────────────


@dataclass(frozen=True)
class RowExclusions:
    """``{o:id: reason}``, one dict per rule so reports never mix the two."""

    registry: Dict[str, str] = field(default_factory=dict)  # reviewed, TOPIC_MODEL_EXCLUSIONS
    guard: Dict[str, str] = field(default_factory=dict)     # language guard, per run

    @property
    def ids(self) -> frozenset:
        return frozenset(self.registry) | frozenset(self.guard)


def row_exclusions(config_name: str, language: str, ids: Sequence[Any] = (), languages: Sequence[Any] = (),
                   lemma_texts: Sequence[Any] = ()) -> RowExclusions:
    """The one row rule shared by fit, prediction and the prevalence analysis.

    The registry applies as reviewed. The guard (subsets whose preset sets
    ``language_guard``) flags the remaining rows catalogued in the model's
    language whose text reads as another one; without *lemma_texts* it flags
    nothing.
    """
    registry = topic_model_exclusions(config_name)
    guard = {}
    if CONFIG_PRESETS.get(config_name, {}).get("language_guard"):
        reason = f"language guard: text does not read as {language}, its catalogued language"
        guard = {str(oid): reason for oid, lang, text in zip(ids, languages, lemma_texts)
                 if lang == language and str(oid) not in registry
                 and isinstance(text, str) and language_mismatch(text, language)}
    return RowExclusions(registry, guard)


# ── Editions of one work ────────────────────────────────────────────


def edition_duplicates(ids: Sequence[str], texts: Sequence[str], *, n: int = 5,
                       min_containment: float = 0.5, max_df: int = 10) -> Dict[str, List[str]]:
    """Documents whose text is already present in other documents, verbatim.

    Returns ``{dropped id: [ids covering it]}``. Two documents are linked when
    ``|A ∩ B| / min(|A|, |B|)`` over distinct token *n*-grams reaches
    *min_containment*: two editions of one study, or an edited volume and its
    chapters, share most passages verbatim, while two studies on one subject
    share few long sequences. Shingles found in more than *max_df* documents
    are ignored as formulaic. Within each linked component, documents are
    taken shortest first and one is dropped when the documents already kept
    cover at least *min_containment* of its own n-grams. So a volume whose
    chapters are present is dropped and its chapters kept, and of two
    editions the shorter is kept; partly overlapping works all stay.
    """
    shingles = [set(_ngrams(str(t).split(), n)) for t in texts]
    index: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for i, s in enumerate(shingles):
        for g in s:
            index[g].append(i)
    shared: Counter = Counter()
    for docs in index.values():
        if 2 <= len(docs) <= max_df:
            for a in range(len(docs)):
                for b in range(a + 1, len(docs)):
                    shared[(docs[a], docs[b])] += 1
    parent = list(range(len(texts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), c in shared.items():
        smaller = min(len(shingles[a]), len(shingles[b]))
        if smaller and c / smaller >= min_containment:
            parent[find(a)] = find(b)
    components: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(texts)):
        components[find(i)].append(i)
    dropped: Dict[str, List[str]] = {}
    for members in components.values():
        if len(members) < 2:
            continue
        kept: List[int] = []
        covered: set = set()
        for i in sorted(members, key=lambda m: (len(shingles[m]), str(ids[m]))):
            own = shingles[i]
            if kept and own and len(own & covered) / len(own) >= min_containment:
                dropped[str(ids[i])] = sorted(str(ids[k]) for k in kept if own & shingles[k])
            else:
                kept.append(i)
                covered |= own
    return dict(sorted(dropped.items()))
