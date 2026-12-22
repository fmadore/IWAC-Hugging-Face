#!/usr/bin/env python3
"""
keyness_bursts.py
=================

Two classic corpus-DH analyses over the `articles` subset:

1. **Keyness (Dunning log-likelihood, G²)** — the most distinctive vocabulary
   of each country subcorpus and each decade, computed on ``lemma_nostop``
   with the same stopword sets as the LDA pipeline (geographic + generic
   noise removed, Islamic/domain terms kept, per the DH guidelines).

   G² is the *complete* 2×2 log-likelihood ratio (all four cells of
   token/other × corpus contribute), not the token-present two-cell
   shorthand — the latter is not the statistic a df=1 chi-square tests.

   Statistical control: G² conflates effect size and sample size (a tiny
   rate difference on a huge corpus yields a huge G²), so G² is used only
   for the *significance test* — per-token p = chi2.sf(G², df=1), then
   Benjamini–Hochberg correction within each slice's tested token family
   (q_value). The tested family is restricted to *dispersed* tokens: at
   least ``--min-count`` occurrences, ``--min-docs`` documents and (where an
   outlet column exists) ``--min-outlets`` outlets in the slice, so local
   proper names and OCR variants from a single article cannot enter. Tokens
   with q < 0.05 are *ranked by a conservative effect size*: the lower bound
   of the log-ratio's confidence interval (log2 of relative rates,
   Haldane–Anscombe +0.5 smoothing, Poisson standard error), capped at
   ``--top-n``. Keyness runs on French-labelled rows only.

2. **Burst detection (Kleinberg 2-state automaton)** — periods when a
   authority ID (``subject_ids``, joined to the index subset)
   appears far above its corpus base rate: coverage spikes around events.
   Subjects are deduplicated per document (a document listing the same
   subject twice counts once), and the year axis is a contiguous calendar
   range (missing years zero-filled), so burst intervals can span truly
   empty years and log(T) reflects the real calendar span.

   ``--burst-stratify country`` runs the automaton separately per country,
   each against that country's own yearly exposure, instead of pooling
   every country into one denominator.

Outputs (analyses/output/):
- keyness_country.csv    slice, rank, token, log_ratio, log_ratio_ci_low/high, g2,
                         p_value, q_value, count, n_docs, n_outlets, rate_ratio
- keyness_decade.csv     same columns, per decade
- subject_bursts.csv     stratum, authority ID/label, start/end, weight, mentions, exposure
- subject_burst_exposure.csv stratum x year corpus/tagged counts and denominator
- keyness_bursts_summary.json, keyness_bursts.manifest.json

Usage
-----
    python analyses/keyness_bursts.py [--source hub|local] [--revision SHA]
        [--ids-file cohort.csv] [--min-subject-total 30] [--burst-stratify country]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from iwac_pipeline.analyses._bursts import (
        BURST_COLUMNS, burst_strata, contiguous_year_index, detect_bursts, kleinberg_bursts, subject_exposure,
    )
    from iwac_pipeline.analyses._keyness import (
        ALPHA, KEYNESS_COLUMNS, LOG_RATIO_CONFIDENCE, dunning_g2, keyness_for_slices, keyness_rows,
        log_ratio, log_ratio_interval, slice_counts, slice_report,
    )
    from iwac_pipeline.analyses._research import (
        OUTPUT_DIR, add_input_args, apply_ids_filter, date_exclusions, in_window, load_companion,
        load_input, load_subset_dataframe, outlet_keys, point_years, save_reports, write_run_manifest,
    )
    from iwac_pipeline.analyses.entity_networks import authority_lookups, unresolved_subject_ids
    from iwac_pipeline.processing.lda_topic_modeling.constants import (
        DOMAIN_STOPWORDS, FRAGMENT_STOPWORDS, LDA_GEO_STOPWORDS, LDA_GENERIC_STOPWORDS,
    )
except ModuleNotFoundError as exc:
    if not (exc.name or "").startswith("iwac_pipeline"):
        raise
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _bursts import (  # noqa: E402
        BURST_COLUMNS, burst_strata, contiguous_year_index, detect_bursts, kleinberg_bursts, subject_exposure,
    )
    from _keyness import (  # noqa: E402
        ALPHA, KEYNESS_COLUMNS, LOG_RATIO_CONFIDENCE, dunning_g2, keyness_for_slices, keyness_rows,
        log_ratio, log_ratio_interval, slice_counts, slice_report,
    )
    from _research import (  # noqa: E402
        OUTPUT_DIR, add_input_args, apply_ids_filter, date_exclusions, in_window, load_companion,
        load_input, load_subset_dataframe, outlet_keys, point_years, save_reports, write_run_manifest,
    )
    from entity_networks import authority_lookups, unresolved_subject_ids  # noqa: E402
    # _research put post-processing/ on sys.path.
    from lda_topic_modeling.constants import (  # noqa: E402
        DOMAIN_STOPWORDS, FRAGMENT_STOPWORDS, LDA_GEO_STOPWORDS, LDA_GENERIC_STOPWORDS,
    )

from rich import box  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402

# The keyness and burst functions live in _keyness.py and _bursts.py; they stay
# importable from here, the module of the command and of the script path.
__all__ = [
    "ALPHA", "BURST_COLUMNS", "KEYNESS_COLUMNS", "LOG_RATIO_CONFIDENCE", "burst_strata",
    "contiguous_year_index", "detect_bursts", "dunning_g2", "keyness_for_slices", "keyness_rows",
    "kleinberg_bursts", "log_ratio", "log_ratio_interval", "main", "outlet_keys", "slice_counts",
    "slice_report", "subject_exposure",
]

console = Console()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Keyness (Dunning G²) + subject burst detection.")
    add_input_args(parser, source_default="hub", output_dir=OUTPUT_DIR, cohort=True, companion_index=True)
    parser.add_argument("--top-n", type=int, default=25, help="Keywords kept per slice")
    parser.add_argument("--min-count", type=int, default=10, help="Min token count in a slice")
    parser.add_argument("--min-docs", type=int, default=5,
                        help="Min documents containing the token in a slice")
    parser.add_argument("--min-outlets", type=int, default=2,
                        help="Min outlets using the token in a slice (ignored without an outlet column)")
    parser.add_argument("--burst-stratify", choices=["none", "country"], default="none",
                        help="Run burst detection per country against that country's exposure")
    parser.add_argument("--min-subject-total", type=int, default=30,
                        help="Min total mentions for a subject to enter burst detection")
    parser.add_argument("--burst-s", type=float, default=2.0, help="Kleinberg burst rate multiplier")
    parser.add_argument("--burst-gamma", type=float, default=1.0, help="Kleinberg entry cost factor")
    parser.add_argument("--year-min", type=int, default=1900)
    parser.add_argument("--year-max", type=int, default=2030)
    parser.add_argument("--include-unknown-language", action="store_true",
                        help="Explicitly include missing/blank language as presumed French")
    parser.add_argument("--burst-denominator", choices=["all", "tagged"], default="all",
                        help="Exposure universe: all dated articles or only authority-tagged articles")
    return parser


def print_report(keyness_country, keyness_decade, bursts) -> None:
    for title, frame, heading in (("country", keyness_country, "Country"), ("decade", keyness_decade, "Decade")):
        table = Table(title=f"Distinctive vocabulary per {title} (top 8 by log-ratio lower bound, q<{ALPHA})",
                      box=box.ROUNDED)
        table.add_column(heading, style="cyan")
        table.add_column("Keywords", style="green")
        for key in sorted(frame["slice"].unique()) if not frame.empty else []:
            top = frame[frame["slice"] == key].head(8)["token"]
            table.add_row(key, ", ".join(top))
        console.print(table)
    if not bursts.empty:
        bt = Table(title="Strongest subject bursts (Kleinberg)", box=box.ROUNDED)
        bt.add_column("Stratum", style="cyan")
        bt.add_column("Subject", style="green", max_width=46)
        bt.add_column("Period", style="cyan", justify="center")
        bt.add_column("Weight", justify="right")
        bt.add_column("Mentions", justify="right")
        for r in bursts.head(20).to_dict("records"):
            period = f"{r['start']}" if r["start"] == r["end"] else f"{r['start']}–{r['end']}"
            bt.add_row(r["stratum"], r["subject"], period, f"{r['weight']:,.0f}", f"{r['mentions_in_burst']:,}")
        console.print(bt)


def print_slices(slices: dict[str, dict]) -> list[str]:
    """Table of what each slice rests on; returns (and prints) the empty-slice warnings."""
    warnings = []
    for kind, report in slices.items():
        table = Table(title=f"Keyness evidence per {kind}", box=box.ROUNDED)
        table.add_column(kind.capitalize(), style="cyan")
        for heading in ("Dated", "Eligible", "Outlets", "Tested tokens", "Reported"):
            table.add_column(heading, justify="right")
        for name, entry in report.items():
            outlets = "—" if entry["outlets"] is None else f"{entry['outlets']:,}"
            table.add_row(name, f"{entry['dated_articles']:,}", f"{entry['eligible_articles']:,}", outlets,
                          f"{entry['tested_tokens']:,}", f"{entry['reported_tokens']:,}")
            if "warning" in entry:
                warnings.append(f"{name}: no token tested, so the {kind} is absent from the keyness "
                                f"table: {entry['warning']}.")
        console.print(table)
    if warnings:
        console.print(Panel("\n".join(f"[yellow]⚠[/yellow] {w}" for w in warnings),
                            title="Slices without keyness", border_style="yellow"))
    return warnings


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.year_min > args.year_max:
        parser.error("--year-min cannot exceed --year-max")
    if min(args.min_count, args.min_docs, args.min_outlets) < 1:
        parser.error("--min-count, --min-docs and --min-outlets must be positive")

    console.print(Panel.fit(
        "[bold cyan]Keyness & Burst Detection[/bold cyan]\n"
        "[dim]Dunning G² per country/decade · Kleinberg bursts on subjects[/dim]",
        border_style="cyan",
    ))
    loaded = load_input(args, loader=load_subset_dataframe, columns=[
        "o:id", "lemma_nostop", "pub_date", "country", "newspaper", "newspaper_ids",
        "subject", "subject_ids", "language"])
    loaded = apply_ids_filter(loaded, args)
    years, precision = point_years(loaded["pub_date"])
    df = loaded.assign(year=years)
    valid_year = in_window(years, args.year_min, args.year_max)

    # Keyness runs no phrase detection, so the fragments that the LDA
    # pipeline filters post-phrase can go straight into the stopword set.
    stopwords = (
        set(DOMAIN_STOPWORDS) | FRAGMENT_STOPWORDS
        | LDA_GEO_STOPWORDS | LDA_GENERIC_STOPWORDS
    )

    # ---------------- Keyness (French rows only) ----------------
    text_rows = keyness_rows(df, args.year_min, args.year_max,
                             include_unknown=args.include_unknown_language)
    eligibility = text_rows.attrs["eligibility"]
    console.print(f"[blue]→[/blue] Keyness corpus: {len(text_rows):,} French articles; "
                  f"{eligibility['excluded_language']:,} excluded by language")
    tokens, docs, outlet_range = slice_counts(text_rows, stopwords)
    keyness = {kind: keyness_for_slices(
        tokens[kind], args.top_n, args.min_count, doc_freq=docs[kind],
        outlet_range=outlet_range[kind] if outlet_range else None,
        min_docs=args.min_docs, min_outlets=args.min_outlets) for kind in ("country", "decade")}
    slices = {kind: slice_report(df.loc[valid_year], text_rows, kind, keyness[kind], min_outlets=args.min_outlets)
              for kind in keyness}
    slice_warnings = print_slices(slices)

    # ---------------- Bursts ----------------
    index = load_companion(args, loaded, "index", columns=["o:id", "Titre", "Type"],
                           loader=load_subset_dataframe, path=args.index_input)
    bursts, coverage, burst_counts = detect_bursts(
        df.loc[valid_year], index, denominator=args.burst_denominator, stratify=args.burst_stratify,
        min_subject_total=args.min_subject_total, s=args.burst_s, gamma=args.burst_gamma)
    unresolved = unresolved_subject_ids(df.loc[valid_year], authority_lookups(index)[0])
    console.print(f"[blue]→[/blue] Burst detection: {burst_counts['subject_streams_tested']:,} subject streams; "
                  f"exposure={args.burst_denominator}; stratify={args.burst_stratify}; "
                  f"{burst_counts['zero_exposure_stratum_years']} zero-exposure years; "
                  f"{unresolved['ids']:,} linked subject IDs absent from the index are not tested")

    summary = {
        "config": args.config,
        "dates": {**date_exclusions(precision),
                  "outside_year_window": int((precision.isin(("day", "month", "year")) & ~valid_year).sum())},
        "keyness": {
            "countries": sorted(tokens["country"]),
            "decades": sorted(tokens["decade"]),
            "year_range": [args.year_min, args.year_max],
            "include_unknown_language": args.include_unknown_language,
            "eligibility": eligibility,
            "n_eligible_articles": len(text_rows),
            "slices": slices,
            "warnings": slice_warnings,
            "stopword_count": len(stopwords),
            "top_n": args.top_n,
            "alpha": ALPHA,
            "dispersion": {"min_count": args.min_count, "min_docs": args.min_docs,
                           "min_outlets": args.min_outlets if outlet_range else None,
                           "outlet_identity": "newspaper_ids, else country|newspaper" if outlet_range else "no outlet column"},
            "ranking": f"lower bound of the {LOG_RATIO_CONFIDENCE:.0%} log-ratio interval, then G²",
            "note": ("p = chi2.sf(G², df=1), Benjamini–Hochberg within each "
                     "slice's tested family of dispersed tokens; only q < alpha reported, "
                     "ranked by the log-ratio lower confidence bound (G² conflates effect "
                     "and sample size). Token independence is an approximation: these are exploratory corpus-conditional diagnostics, not population inference; repeated articles and outlet clustering can inflate significance."),
        },
        "bursts": {
            **burst_counts,
            "bursts_found": int(len(bursts)),
            "unresolved_subject_ids": unresolved,
            "s": args.burst_s, "gamma": args.burst_gamma,
            "denominator": args.burst_denominator,
            "stratify": args.burst_stratify,
            "identity": "authority o:id; ambiguous title fallbacks excluded",
            "note": ("Subjects deduplicated per document; calendar gaps "
                     "zero-filled, so burst intervals can span truly empty "
                     "years; zero-exposure gaps provide no evidence of a continuing event. Interpret spikes against the exported tagging coverage and corpus exposure. "
                     "Pooled exposure ('all' stratum) mixes countries whose coverage changes at different times; "
                     "--burst-stratify country separates them."),
        },
    }
    print_report(keyness["country"], keyness["decade"], bursts)
    save_reports(args, loaded, "keyness_bursts", {
        "keyness_country.csv": keyness["country"], "keyness_decade.csv": keyness["decade"],
        "subject_bursts.csv": bursts, "subject_burst_exposure.csv": coverage,
    }, summary, inputs={"keyness_slices": slices, "keyness_warnings": slice_warnings,
                        "unresolved_subject_ids": unresolved}, writer=write_run_manifest)
    console.print(f"\n[green]✓[/green] Outputs in [cyan]{args.output_dir}[/cyan]")


if __name__ == "__main__":
    main()
