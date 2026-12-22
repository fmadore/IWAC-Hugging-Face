"""Keyness: Dunning G² with BH control, dispersion gates and a conservative ranking.

Pure functions behind the keyness half of ``iwac-analyze keyness``; the
command, its options and its report are in ``keyness_bursts.py``, whose
docstring states the method.
"""
from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:
    from iwac_pipeline.analyses._research import in_window, outlet_keys, point_years, series, string
    from iwac_pipeline.analyses._stats import bh_adjust, excluded_language_counts, french_language_mask
except ModuleNotFoundError as exc:
    if not (exc.name or "").startswith("iwac_pipeline"):
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _research import in_window, outlet_keys, point_years, series, string  # noqa: E402
    from _stats import bh_adjust, excluded_language_counts, french_language_mask  # noqa: E402
from iwac_common.text_utils import simple_tokenize  # noqa: E402

# FDR threshold for the keyness report (Benjamini–Hochberg q-values).
ALPHA = 0.05
# Two-sided confidence of the log-ratio interval whose lower bound ranks tokens.
LOG_RATIO_CONFIDENCE = 0.95


def dunning_g2(a: int, b: int, total_a: int, total_b: int) -> float:
    """Signed G² for token overrepresentation in corpus A vs corpus B.

    The full 2×2 log-likelihood ratio test of independence — every cell of

        |          | token | other tokens |
        | corpus A | a     | total_a - a  |
        | corpus B | b     | total_b - b  |

    contributes ``2·O·log(O/E)``, not just the token-present pair. The
    two-cell form (Rayson & Garside 2000) is the common corpus-linguistics
    shorthand and agrees to within ~0.1 % at realistic lemma rates, but it
    understates G² for frequent terms and is not the statistic that
    ``chi2.sf(G², df=1)`` in :func:`keyness_for_slices` actually tests.

    Signed by the two relative rates: positive when overrepresented in A.
    Antisymmetric under swapping the corpora,
    ``dunning_g2(a, b, ta, tb) == -dunning_g2(b, a, tb, ta)``, so a token
    absent from A but present in B scores a finite *negative* value.

    Raises:
        ValueError: if either corpus total is non-positive, or a count falls
            outside its corpus (``0 <= a <= total_a``, ``0 <= b <= total_b``).
    """
    if total_a <= 0 or total_b <= 0:
        raise ValueError(
            f"corpus totals must be positive (total_a={total_a}, total_b={total_b})"
        )
    if not 0 <= a <= total_a:
        raise ValueError(f"count a={a} outside its corpus [0, {total_a}]")
    if not 0 <= b <= total_b:
        raise ValueError(f"count b={b} outside its corpus [0, {total_b}]")

    n = total_a + total_b
    with_token = a + b
    without_token = n - with_token
    cells = (
        (a, total_a * with_token / n),
        (total_a - a, total_a * without_token / n),
        (b, total_b * with_token / n),
        (total_b - b, total_b * without_token / n),
    )
    # O == 0 contributes nothing (lim O·log O = 0 as O → 0). E == 0 only ever
    # coincides with O == 0 here, so skipping those cells also guards O/E.
    g2 = 2.0 * sum(o * math.log(o / e) for o, e in cells if o > 0)
    # Sign: positive when overrepresented in A
    return g2 if (a / total_a) > (b / total_b) else -g2


def log_ratio(a: int, b: int, total_a: int, total_b: int) -> float:
    """Log2 ratio of relative rates with Haldane–Anscombe +0.5 smoothing.

    Effect size for keyness (Hardie's Log Ratio): +1 means the token is twice
    as frequent (per token) in corpus A as in corpus B. Antisymmetric:
    ``log_ratio(a, b, ta, tb) == -log_ratio(b, a, tb, ta)``. The +0.5 on both
    counts keeps zero counts finite.
    """
    if total_a <= 0 or total_b <= 0:
        return float("nan")
    return math.log2(((a + 0.5) / total_a) / ((b + 0.5) / total_b))


def log_ratio_interval(a: int, b: int, total_a: int, total_b: int,
                       confidence: float = LOG_RATIO_CONFIDENCE) -> tuple[float, float]:
    """Wald interval of :func:`log_ratio` on the log2 scale.

    Treating both counts as Poisson, the smoothed log rate ratio has standard
    error ``sqrt(1/(a+0.5) + 1/(b+0.5)) / ln 2``. A token seen 10 times in one
    slice and never elsewhere has a large ratio but a wide interval; its lower
    bound is what the ranking uses.
    """
    centre = log_ratio(a, b, total_a, total_b)
    if not math.isfinite(centre):
        return float("nan"), float("nan")
    z = float(stats.norm.ppf(0.5 + confidence / 2))
    se = math.sqrt(1.0 / (a + 0.5) + 1.0 / (b + 0.5)) / math.log(2)
    return centre - z * se, centre + z * se


KEYNESS_COLUMNS = ["slice", "rank", "token", "log_ratio", "log_ratio_ci_low", "log_ratio_ci_high",
                   "g2", "p_value", "q_value", "count", "other_count", "n_docs", "n_outlets",
                   "rate_ratio"]


def keyness_for_slices(
    slice_tokens: dict[str, Counter],
    top_n: int,
    min_count: int,
    alpha: float = ALPHA,
    *,
    doc_freq: dict[str, Counter] | None = None,
    outlet_range: dict[str, Counter] | None = None,
    min_docs: int = 1,
    min_outlets: int = 1,
    confidence: float = LOG_RATIO_CONFIDENCE,
) -> pd.DataFrame:
    """Significant, dispersed overrepresented tokens per slice vs. all other slices pooled.

    G² grows with sample size as well as with effect strength, so it is used
    only as the *test statistic*: p = chi2.sf(G², df=1), BH-corrected within
    each slice's tested token family. The family is every token meeting
    ``min_count`` occurrences and, when supplied, ``min_docs`` documents
    (``doc_freq[slice][token]``) and ``min_outlets`` outlets
    (``outlet_range[slice][token]``) in the slice. Tokens with q < alpha are
    *ranked by the lower confidence bound of log_ratio* (then G², then token)
    and capped at top_n. ``frame.attrs["tested_tokens"]`` holds each slice's
    family size, zero included, so an empty slice is never silent.
    """
    totals = {s: sum(c.values()) for s, c in slice_tokens.items()}
    grand: Counter = Counter()
    for c in slice_tokens.values():
        grand.update(c)
    grand_total = sum(totals.values())

    rows = []
    n_tested = dict.fromkeys(slice_tokens, 0)
    for s, counter in slice_tokens.items():
        total_a = totals[s]
        total_b = grand_total - total_a
        if total_a == 0 or total_b == 0:
            continue
        docs = doc_freq.get(s, Counter()) if doc_freq is not None else None
        outlets = outlet_range.get(s, Counter()) if outlet_range is not None else None
        # Tested family: every dispersed token (over- AND under-represented)
        # — the BH denominator must cover all tests performed.
        tested = []
        for tok, a in counter.items():
            if a < min_count:
                continue
            if docs is not None and docs[tok] < min_docs:
                continue
            if outlets is not None and outlets[tok] < min_outlets:
                continue
            b = grand[tok] - a
            tested.append((tok, a, b, dunning_g2(a, b, total_a, total_b)))
        n_tested[s] = len(tested)
        if not tested:
            continue
        # dunning_g2 is signed (negative = underrepresented); the chi2 test
        # statistic is the unsigned value.
        pvals = stats.chi2.sf(np.abs([g for _, _, _, g in tested]), df=1)
        qvals = bh_adjust(pvals)
        scored = []
        for (tok, a, b, g2), p, q in zip(tested, pvals, qvals):
            if g2 <= 0 or q >= alpha:
                continue  # report only significant overrepresentation
            rate_b = b / total_b
            ratio = (a / total_a) / rate_b if rate_b else float("inf")
            low, high = log_ratio_interval(a, b, total_a, total_b, confidence)
            scored.append({
                "slice": s, "token": tok,
                "log_ratio": round(log_ratio(a, b, total_a, total_b), 3),
                "log_ratio_ci_low": round(low, 3), "log_ratio_ci_high": round(high, 3),
                "g2": round(g2, 2),
                "p_value": float(p), "q_value": float(q),
                "count": a, "other_count": b,
                "n_docs": int(docs[tok]) if docs is not None else None,
                "n_outlets": int(outlets[tok]) if outlets is not None else None,
                "rate_ratio": round(ratio, 2) if math.isfinite(ratio) else None,
            })
        scored.sort(key=lambda x: (-x["log_ratio_ci_low"], -x["g2"], x["token"]))
        for rank, item in enumerate(scored[:top_n], 1):
            rows.append({"rank": rank, **item})
    frame = pd.DataFrame(rows, columns=KEYNESS_COLUMNS)
    frame.attrs["tested_tokens"] = n_tested
    return frame


def keyness_rows(df: pd.DataFrame, year_min: int, year_max: int, *, include_unknown=False):
    """One eligibility rule for country and decade keyness: French, text, point year in window.

    ``rows.attrs["eligibility"]`` reports what each rule excluded, including
    the excluded language labels (never scored with a French lexicon).
    """
    if "year" in df:
        years = df["year"].astype("Int64")
    else:
        years = point_years(df["pub_date"])[0]
    language = df["language"] if "language" in df else pd.Series(pd.NA, index=df.index, dtype=object)
    text = df["lemma_nostop"].astype("string").fillna("").str.strip().ne("")
    french = french_language_mask(language, include_unknown=include_unknown)
    dated = in_window(years, year_min, year_max)
    keep = dated & text & french
    counts = {"rows_considered": int(len(df)), "eligible": int(keep.sum()),
              "excluded_no_point_year_in_window": int((~dated).sum()),
              "excluded_no_text": int((dated & ~text).sum()),
              "excluded_language": int((dated & text & ~french).sum()),
              "excluded_language_labels": excluded_language_counts(language[dated & text], french[dated & text])}
    rows = df.loc[keep].assign(year=years.loc[keep].astype(int))
    rows.attrs = {"eligibility": counts}
    return rows


def slice_counts(rows: pd.DataFrame, stopwords):
    """Token counts, document frequency and outlet range per country and per decade."""
    outlets = outlet_keys(rows)
    has_outlets = bool(outlets.notna().any())
    tokens = {"country": defaultdict(Counter), "decade": defaultdict(Counter)}
    docs = {"country": defaultdict(Counter), "decade": defaultdict(Counter)}
    outlet_sets = {"country": defaultdict(lambda: defaultdict(set)),
                   "decade": defaultdict(lambda: defaultdict(set))}
    outlet_values = outlets.tolist() if has_outlets else [None] * len(rows)
    countries = rows["country"].tolist() if "country" in rows else [None] * len(rows)
    for text, country, year, outlet in zip(rows["lemma_nostop"], countries, rows["year"], outlet_values):
        # simple_tokenize lowercases, so tokenization matches the LDA preprocessing.
        toks = simple_tokenize(text, stopwords)
        if not toks:
            continue
        distinct = set(toks)
        slices = [("decade", f"{int(year) // 10 * 10}s")]
        if pd.notna(country) and str(country).strip():
            slices.append(("country", str(country).strip()))
        for kind, key in slices:
            tokens[kind][key].update(toks)
            docs[kind][key].update(distinct)
            if has_outlets and pd.notna(outlet):
                for tok in distinct:
                    outlet_sets[kind][key][tok].add(outlet)
    outlet_range = ({kind: {key: Counter({tok: len(v) for tok, v in per.items()})
                            for key, per in by_slice.items()}
                     for kind, by_slice in outlet_sets.items()} if has_outlets else None)
    return tokens, docs, outlet_range


def _slice_labels(rows: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "decade":
        return rows["year"].map(lambda year: f"{int(year) // 10 * 10}s").astype(object)
    return series(rows, kind).map(string)


def slice_report(dated: pd.DataFrame, rows: pd.DataFrame, kind: str, keyness: pd.DataFrame,
                 *, min_outlets: int) -> dict[str, dict]:
    """What stands behind each ``kind`` slice (``country`` or ``decade``).

    ``dated`` holds every article in the year window and ``rows`` the eligible
    ones among them, so a slice without any usable text is listed too. Per
    slice: dated and eligible articles, known outlets among the eligible (null
    without an outlet column), tested and reported tokens and, when nothing
    could be tested, a ``warning`` saying why. The dispersion filter is never
    relaxed here.
    """
    labels, outlets = _slice_labels(rows, kind), outlet_keys(rows)
    in_window_counts = _slice_labels(dated, kind).value_counts()
    known = bool(outlets.notna().any())
    reported = keyness["slice"].value_counts()
    tested = keyness.attrs["tested_tokens"]
    report = {}
    for name in sorted(set(in_window_counts.index) - {""}):
        in_slice = labels.eq(name)
        eligible, n_tested = int(in_slice.sum()), tested.get(name, 0)
        n_outlets = int(outlets[in_slice].nunique()) if known else None
        entry = {"dated_articles": int(in_window_counts[name]), "eligible_articles": eligible,
                 "outlets": n_outlets, "tested_tokens": n_tested, "reported_tokens": int(reported.get(name, 0))}
        if not n_tested:
            if not eligible:
                entry["warning"] = ("none of its dated articles has French lemma text in this input "
                                    "(the public dataset masks private text)")
            elif len(tested) < 2:
                entry["warning"] = "no other slice to compare with"
            elif known and n_outlets < min_outlets:
                entry["warning"] = (
                    f"{n_outlets} known outlet(s), but --min-outlets is {min_outlets}, so no token can qualify. "
                    f"--min-outlets 1 includes the slice, but one outlet's vocabulary is not the {kind}'s")
            else:
                entry["warning"] = "no token reached --min-count, --min-docs and --min-outlets"
        report[name] = entry
    return report
