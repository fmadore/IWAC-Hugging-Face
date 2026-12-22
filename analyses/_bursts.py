"""Subject bursts: Kleinberg's 2-state automaton (batch, document-stream variant).

Pure functions behind the burst half of ``iwac-analyze keyness``; the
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

try:
    from iwac_pipeline.analyses.entity_networks import ambiguous_titles, authority_lookups, resolve_entities
except ModuleNotFoundError as exc:
    if not (exc.name or "").startswith("iwac_pipeline"):
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from entity_networks import ambiguous_titles, authority_lookups, resolve_entities  # noqa: E402


def kleinberg_bursts(
    r: np.ndarray, d: np.ndarray, years: np.ndarray, s: float = 2.0, gamma: float = 1.0
) -> list[dict]:
    """Detect burst intervals for one term.

    r[t] = docs mentioning the term in year t; d[t] = all docs in year t.
    Two states: base rate p0 = R/D and burst rate p1 = s*p0. Entering the
    burst state costs gamma*ln(T); staying or leaving is free. Returns the
    maximal state-1 intervals with their total weight (cost saved vs. state 0).

    ``years`` must be a *contiguous calendar range* (the caller zero-fills
    missing years) so that T = ln-cost horizon equals the true calendar span
    and intervals never treat non-consecutive years as adjacent. Years with
    d[t] = 0 are handled: sigma() emits zero cost for either state, so burst
    intervals can legitimately span truly empty years, but never start or end
    in one: those years hold no evidence of a burst.
    """
    r, d, years = np.asarray(r), np.asarray(d), np.asarray(years)
    if r.ndim != 1 or d.shape != r.shape or years.shape != r.shape:
        raise ValueError("Counts, exposure and years must be aligned vectors")
    if not np.isfinite(r).all() or not np.isfinite(d).all() or (r < 0).any() or (d < r).any():
        raise ValueError("Require finite counts with 0 <= mentions <= exposure")
    if s <= 1 or gamma < 0:
        raise ValueError("Require s > 1 and gamma >= 0")
    if len(years) > 1 and not (np.diff(years) == 1).all():
        raise ValueError("years must be a contiguous calendar range")
    T = len(r)
    R, D = float(r.sum()), float(d.sum())
    if T < 2 or R == 0 or D == 0:
        return []
    p0 = R / D
    p1 = min(s * p0, 0.9999)
    if p1 <= p0:
        return []

    def sigma(p: float, rt: float, dt: float) -> float:
        if dt == 0:
            return 0.0
        return -(rt * math.log(p) + (dt - rt) * math.log(1.0 - p))

    trans = gamma * math.log(T)
    INF = float("inf")
    cost = np.full((T, 2), INF)
    back = np.zeros((T, 2), dtype=int)
    cost[0, 0] = sigma(p0, r[0], d[0])
    cost[0, 1] = trans + sigma(p1, r[0], d[0])
    for t in range(1, T):
        for q in (0, 1):
            emit = sigma(p1 if q else p0, r[t], d[t])
            stay = cost[t - 1, q]
            move = cost[t - 1, 1 - q] + (trans if q == 1 else 0.0)
            # An empty year costs the same in both states, so entering before or
            # after a gap ties; take the later entry, or a burst would be dated
            # to years without a single article.
            if stay < move or (stay == move and q == 0):
                cost[t, q] = stay + emit
                back[t, q] = q
            else:
                cost[t, q] = move + emit
                back[t, q] = 1 - q

    # Backtrack optimal path
    q = int(np.argmin(cost[T - 1]))
    path = [q]
    for t in range(T - 1, 0, -1):
        q = int(back[t, q])
        path.append(q)
    path.reverse()

    bursts = []
    t = 0
    while t < T:
        if path[t] == 1:
            start = t
            weight = 0.0
            mentions = 0
            while t < T and path[t] == 1:
                weight += sigma(p0, r[t], d[t]) - sigma(p1, r[t], d[t])
                mentions += int(r[t])
                t += 1
            bursts.append({
                "start": int(years[start]), "end": int(years[t - 1]),
                "weight": round(weight, 2), "mentions_in_burst": mentions,
            })
        else:
            t += 1
    return bursts


def contiguous_year_index(observed_years) -> np.ndarray:
    """Contiguous calendar range min..max over the observed years.

    Calendar gaps (years with zero documents) become explicit d[t] = 0
    entries instead of silently collapsing, so Kleinberg's log(T) and the
    interval bookkeeping see the real calendar span.
    """
    ys = np.asarray(list(observed_years), dtype=int)
    return np.arange(int(ys.min()), int(ys.max()) + 1) if len(ys) else np.array([], dtype=int)


def subject_exposure(df: pd.DataFrame, index: pd.DataFrame, *, denominator="all"):
    """Authority-ID document counts and an explicit exposure universe.

    Tagged means at least one resolved authority ID. All includes untagged
    articles, while the coverage output makes changing cataloguing visible.
    """
    if denominator not in {"all", "tagged"}:
        raise ValueError("denominator must be all or tagged")
    titles, _, fallback = authority_lookups(index)
    ambiguous = ambiguous_titles(titles)
    subjects = [resolve_entities(row, titles, fallback, ambiguous)[0] for row in df.to_dict("records")]
    years = df["year"].astype(int).to_numpy()
    all_counts = Counter(int(y) for y in years)
    tagged_counts = Counter(int(y) for y, entities in zip(years, subjects) if entities)
    mentions = defaultdict(Counter)
    for year, entities in zip(years, subjects):
        for entity in entities:
            mentions[entity][int(year)] += 1
    year_index = contiguous_year_index(years)
    exposure = all_counts if denominator == "all" else tagged_counts
    d_arr = np.array([exposure[int(y)] for y in year_index], dtype=float)
    coverage = pd.DataFrame([{"year": int(y), "n_articles": all_counts[int(y)],
                              "n_tagged": tagged_counts[int(y)], "exposure": exposure[int(y)],
                              "tagged_share": tagged_counts[int(y)] / all_counts[int(y)] if all_counts[int(y)] else None}
                             for y in year_index],
                            columns=["year", "n_articles", "n_tagged", "exposure", "tagged_share"])
    return mentions, titles, year_index, d_arr, coverage


BURST_COLUMNS = ["stratum", "subject_id", "subject", "start", "end", "weight", "mentions_in_burst",
                 "total_mentions", "exposure_in_burst"]


def burst_strata(df: pd.DataFrame, stratify: str):
    """``[(label, rows)]``: one pooled stream, or one stream per country."""
    if stratify == "none":
        return [("all", df)]
    if stratify != "country":
        raise ValueError("stratify must be none or country")
    country = df["country"].astype("string").str.strip().fillna("") if "country" in df else pd.Series("", index=df.index)
    return [(str(name), df[country.eq(name)]) for name in sorted(country.unique()) if name]


def detect_bursts(df: pd.DataFrame, index: pd.DataFrame, *, denominator="all", stratify="none",
                  min_subject_total=30, s=2.0, gamma=1.0):
    """Kleinberg bursts per stratum, each against its own yearly exposure."""
    rows, coverages, tested, gaps = [], [], 0, 0
    for label, part in burst_strata(df, stratify):
        mentions, titles, year_index, d_arr, coverage = subject_exposure(part, index, denominator=denominator)
        coverages.append(coverage.assign(stratum=label))
        gaps += int((d_arr == 0).sum())
        for subject, counts in mentions.items():
            total = sum(counts.values())
            if total < min_subject_total:
                continue
            tested += 1
            r_arr = np.array([counts.get(int(y), 0) for y in year_index], dtype=float)
            for b in kleinberg_bursts(r_arr, d_arr, year_index, s=s, gamma=gamma):
                window = (year_index >= b["start"]) & (year_index <= b["end"])
                rows.append({"stratum": label, "subject_id": subject, "subject": titles[subject], **b,
                             "total_mentions": total, "exposure_in_burst": int(d_arr[window].sum())})
    bursts = pd.DataFrame(rows, columns=BURST_COLUMNS)
    if not bursts.empty:
        bursts = bursts.sort_values(["weight", "stratum", "subject_id"], ascending=[False, True, True])
    coverage_columns = ["stratum", "year", "n_articles", "n_tagged", "exposure", "tagged_share"]
    coverage = (pd.concat(coverages, ignore_index=True)[coverage_columns] if coverages
                else pd.DataFrame(columns=coverage_columns))
    return bursts, coverage, {"subject_streams_tested": tested, "zero_exposure_stratum_years": gaps,
                              "strata": [label for label, _ in burst_strata(df, stratify)]}
