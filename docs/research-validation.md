# Research validation and corpus diagnostics

The analysis tools describe the digitised IWAC corpus. They cannot establish
representativeness of the historical press, public opinion, or Muslim life.
Outlet availability, acquisition, preservation, OCR, date uncertainty and model
coverage are part of the research design and should accompany substantive claims.
These commands create local reports only: they do not upload, deduplicate, label,
retrain or alter the source dataset.

Install the project and analysis dependencies as described in the root README.
All nine `iwac-analyze` commands share `--input`, `--source local|hub|csv`,
`--repo`, `--config`, `--revision` and `--output-dir`, and each also runs from
its script path (`python analyses/<script>.py`). The validation commands on
this page (`coverage`, `annotation-review`, `topic-review`, `reprints`,
`similarity-calibration`) read the verified local mirror by default; `topics`,
`topic-sentiment`, `keyness` and `entities` read the Hub by default. `csv` is
the historical spelling of `local`. An explicit
`--input snapshot.parquet` or `--input snapshot.csv` works without network access.
It records the file's SHA-256; an absent revision is recorded as `unknown`, never
invented. `--revision` supplied with `--input` is a user declaration, not a verified
Hub association. Without `--input`, `--revision` pins the Hub or verified mirror
revision. `--source hub` opts into a read-only remote load using existing credentials.

Every analysis applies one dating rule (`analyses/_research.py:point_years`):
only day, month and year dates carry a year. Date ranges, unparsed and missing
dates are excluded and counted by precision in each report, never assigned a
range's start year.

Every output CSV carries the source repository and revision. A run manifest records
arguments, input and output hashes, code state and package versions; complete output
files are archived by the shared run-manifest helper. Keep the matching input snapshot
or immutable source revision as well. Publication-quality runs should use a clean
checkout and a locked environment. Files derived from private sources require the
same access controls as the original working data.

## 1. Audit what the analysis includes

```bash
iwac-analyze coverage --input snapshot.parquet \
  --year-min 1990 --year-max 2025 --languages Français \
  --require lemma_nostop lda_topic_id --min-outlet-year 5
```

`corpus_coverage_cells.csv` reports document and enrichment/annotation counts by
country, outlet, year, language, text-access status, date precision, and
country–outlet–year. Fractions always state a document denominator; annotation
columns remain generation-specific. Multi-valued metadata strings are counted as
joint categories, not exploded into duplicate documents. Missing language is its
own category and is never silently assumed to be French.

`corpus_coverage_inclusion.csv` links each source ID to its inclusion decision and
all applicable exclusion reasons. Ambiguous dates and date ranges remain visible
in the audit but are excluded from the point-year cohort; this choice differs from
assigning a range's start year. Text availability and public text access are separate
variables. Empty or absent enrichment values are unavailable, including embeddings;
a numeric topic ID of zero is a valid populated value.

The stable-outlet flag identifies outlets with at least `--min-outlet-year`
eligible documents **in every year of the requested window**, including years with
zero records. Outlet IDs are preferred to names and scoped by country; a row that
names a newspaper without its ID takes the ID the same title carries elsewhere in
that country, when there is only one. Select a
meaningful year window: the broad default 1900–2100 intentionally yields no stable
outlets in most research corpora. Use the exported source IDs to re-run an analysis on
that cohort, compare results with the complete cohort, and discuss the difference:

```bash
iwac-analyze topics --input snapshot.parquet \
  --ids-file analyses/output/corpus_coverage_inclusion.csv --ids-where stable_outlet_cohort
```

`--ids-file` accepts a CSV with an `o:id` column or a text file with one ID per
line; `--ids-where COLUMN` keeps only the CSV rows whose column is true. The
cohort filter is available on `topics`, `topic-sentiment`, `keyness` and
`entities`. The flag supports a sensitivity analysis; it does not reweight or
repair the collection.

## 2. Build an independent annotation exercise

```bash
iwac-analyze annotation-review --input snapshot.parquet \
  --per-stratum 3 --challenge-size 30 --seed 42
```

The default strata are country, decade, newspaper and language. A stable hash of
seed and source ID selects up to three records per stratum without replacement.
Shuffling input rows does not alter selection. The sheet records each stratum's
population, sample size, inclusion probability and design weight. Very many small
strata can produce a large sample; adjust `--strata country decade language` or
`--per-stratum` to fit a predeclared sampling plan. This tool's sampling population
is the entire supplied snapshot, including unannotated rows; filter the input in a
reproducible way if the intended target population is narrower.

A disjoint challenge set oversamples within-generation model disagreements. Supply
`--difficult-ids expert_flags.txt` to prioritise sources identified as difficult by a
historian; unknown IDs fail rather than silently disappearing. Selected challenge
cases have **no probability weight**. A difficult source already selected in the
probability sample stays there and is not duplicated. Flagged sources beyond
`--challenge-size` are on no sheet: the command warns and lists their IDs under
`expert_flagged.omitted_ids` in the summary. `--generation` selects one
canonical annotation generation; generations and prompts are never pooled.

The command writes one blank sheet per annotator
(`annotation_review_annotator_a.csv`, `annotation_review_annotator_b.csv`) and an
adjudication sheet (`annotation_review_adjudication.csv`), each with the same rows
in the same hash-ranked order and fields for the labels, evaluation target,
quoted stance, negative event, uncertainty and notes. Machine predictions,
sample group, stratum, weights and selection reasons are omitted from all three.
The design fields live in `annotation_review_selection_audit.csv`, joined on
`o:id` after annotation; it is for study management, not initial annotation.
Source links allow close reading in the collection. Excerpts are omitted by default.
`--excerpt-chars 1500` explicitly includes text from `--text-column OCR`; it may
export restricted text and should only be used for an authorised review workspace.
Short excerpts can omit attribution or a reversal of stance, so read the whole source.

Before annotation, freeze the codebook, target definitions and adjudication procedure.
Distinguish a negative event from negative evaluation of Muslims, and quoted voices
from an article's own stance. Pilot on a separate set, revise the codebook, then
freeze it before evaluating the held-out sample. Preserve each independent label,
adjudication, reviewer identity and uncertainty. Compute per-class errors and
agreement with uncertainty appropriate to the design; for corpus-wide estimates,
apply the recorded probability weights. Report the challenge set separately.

**Generating a sheet supplies no gold labels and demonstrates no model accuracy.**
Expert reading and adjudication remain empirical research work. Model agreement can
identify review priorities but cannot substitute for this validation.

## 3. Review topics against their sources

```bash
iwac-analyze topic-review --input snapshot.parquet \
  --representatives 5 --borderline 5
```

For each `(model_id, topic_id)`, the sheet includes documents with the largest
stored dominant-topic probabilities, then disjoint borderline documents with the
smallest dominant-minus-runner-up margin. Borderline selection requires at least
two valid, consistent saved top-k probabilities. It never renormalises a truncated
distribution or substitutes low dominant probability for a missing runner-up.
This is purposive evidence for interpretation, not a random validation sample.

New immutable `lda-sha256:` identities and explicitly fingerprinted historical
`lda-legacy-sha256:` bundles are accepted. Mutable old directory names are excluded
and listed in an exclusion ledger. `--allow-legacy-model-names` opts into reviewing
those historical estimates, clearly marked identity unverified. This flag does not
make two similarly named models equivalent or reconstruct the original bundle.

Record an approved label, description, fit judgement, supporting source IDs, reviewer
and notes. Review both typical and borderline texts and compare alternative models
through their words and linked texts. Keep topic identity scoped to its exact bundle:
the same topic count and random seed do not preserve the meaning of topic 17 after
retraining. Do not treat coherence alone as a historically validated quality score.

## 4. Screen and validate reprints

```bash
iwac-analyze reprints --input snapshot.parquet \
  --min-cosine 0.91 --min-jaccard 0.45 --shingle-size 3 --top-k 20
```

A pair must pass both normalised embedding cosine similarity and lexical Jaccard
similarity of case-folded word trigrams. The supplied thresholds are starting points
for calibration, not validated IWAC operating points.

Cosine scales differ between embedding models, so every new vector space needs its
cutoffs re-derived before old numbers are reused:

```bash
iwac-analyze similarity-calibration --source hub
```

It scores the stored `related_articles` neighbour pairs by trigram Jaccard, chooses
the cosine prefilter for recall and the cosine-only near-duplicate cutoff for
precision on one half of the pairs, and reports both on the other half.

The halves are built from reprint *families* (`SPLIT_VERSION` 3). A family is a
connected component of the label edges alone, the pairs whose Jaccard reaches
`--label-jaccard`; that link does not depend on the cosine being calibrated.
The whole top-k neighbour graph cannot serve: thematic neighbours chain it into
a single component (measured 2026-11-24 on `articles`: 130,193 pairs, one
component), which left one half empty. Linked on the label instead, the same
pairs form 626 families of at most 7 items (median 2); 627 on the 2026-11-25
run below. Families are dealt to
the halves in hashed order, each to the half with fewer positive pairs so far,
so the positives stay balanced; an item in no family takes a side from the hash
of its own ID. A pair whose two items fall on different sides is excluded from
both halves and counted (`pairs_excluded_straddling`), so no item appears in
both halves. Held-out figures carry bootstrap intervals resampling whole units,
a pair's family, or for a pair outside every family all such pairs with the same
smaller item ID (none below `MIN_BOOTSTRAP_CLUSTERS` units); two non-family pairs
that share an item in another position are resampled independently, a dependence
the interval does not model. Because `related_articles` lists public
neighbours only, the calibration describes the public pool.

Excluding the straddling pairs is not neutral for precision. A family never
straddles, so every excluded pair is a negative: the held-out half keeps all of
its positives and loses a large share of its negatives, and its precision is
higher than what the cutoff delivers on the candidate pairs production scores.
Each chosen cutoff therefore carries three figures in the summary:

- `held_out_half`: item-disjoint and out of sample, but optimistic for
  precision. Use it for recall.
- `production_mix`: every pair the fit never saw (held-out half plus straddling
  pairs), each weighted by the inverse of its class's measured retention
  (`split.unseen_pair_retention`), so the positive/negative mix matches all
  scored pairs. **Quote this for operating precision.** It assumes only that,
  within a class, retention does not depend on the cosine.
- `all_candidate_pairs_in_sample`: every scored pair, calibration half
  included; a reference, not a held-out figure.

The calibration half has the same bias, so the cutoffs are chosen on it
weighted the same way, by its own retention rates (`split.choice`). Choosing on
its raw precision picked a cutoff too low for production (see the 2026-11-25
run below).

**Current calibration (2026-12-22, embedding format 3).** Run on `articles` at
private revision `33d5164e829e5266d44f9df3b582e32036d151eb` (code `5a29945`,
embedding configuration `1b9ab950…`): 130,083 scored pairs, 1,096 lexical
duplicates, 298 and 329 families per half, 64,740 straddling pairs excluded.
With 95% bootstrap intervals over 7,022 units:

| Threshold | Recall (held-out half) | Precision, production mix | Precision, held-out half |
|---|---|---|---|
| 0.915 (prefilter, chosen) | 0.971 (0.952–0.987) | 0.085 (0.074–0.097) | 0.156 (0.138–0.175) |
| 0.97 (near-duplicate, chosen) | 0.675 (0.614–0.731) | **0.936** (0.912–0.957) | 0.959 (0.935–0.977) |

**0.97 is confirmed.** The prefilter came out one grid step higher than the
default, and **0.91 is kept**: over all scored pairs (in sample) it recalls
0.984 of the lexical duplicates against 0.978 at 0.915, for 15,492 pairs to
check instead of 12,579, and a pair the prefilter misses is never checked. Quote
these figures for current vectors.

**Earlier runs.** Everything from here to the end of the 2026-12-09 table
describes vectors older than embedding format 3 (2026-12-10: chunks cut at the
real UTF-8 byte limit and at word boundaries, #40). Keep it as history; do not
quote it for current vectors.

The current defaults, 0.91 for the prefilter and 0.97 for the near-duplicate
cutoff, were chosen in 2026-10 on the EmbeddingGemma 2 article vectors by an
earlier version of this command that split individual pairs. That split let a
family sit on both halves, so the recall and precision it reported for those
thresholds were optimistic and are not quoted here. The component split that
replaced it (version 2) never produced held-out figures on the real corpus.

The first family-split run (2026-11-25, `articles`, private revision
`94d357461d2da01d9cfc24667206b3cc7d7ceda3`, code `92a553a`, 130,193 scored
pairs, 1,096 lexical duplicates at Jaccard ≥ 0.45) dealt 298 families to the
calibration half and 329 to the held-out half, 548 positive pairs each, and
excluded 64,969 straddling pairs. It chose 0.91 for the prefilter and 0.965
for the near-duplicate cutoff, and reported 0.904 held-out precision at 0.965.
Both the choice and that figure came from halves stripped of the straddling
negatives. On the production mix, 0.965 delivers 0.849 (0.815–0.879), below
the 0.90 target; over all pairs it is 0.855, the 85.5 % reported in #65.

Re-run on 2026-12-09 on the same revision and split (code `587a65b`), choosing
on the calibration half weighted to the production mix, the command chose
**0.91** for the prefilter and **0.97** for the near-duplicate cutoff, the two
defaults in use. With 95% bootstrap intervals over 7,010 units:

| Threshold | Recall (held-out half) | Precision, production mix | Precision, held-out half |
|---|---|---|---|
| 0.91 (prefilter) | 0.974 (0.956–0.991) | 0.069 (0.060–0.079) | 0.127 (0.113–0.144) |
| 0.97 (near-duplicate) | 0.664 (0.606–0.718) | **0.934** (0.910–0.953) | 0.955 (0.931–0.976) |

Quote the production-mix column for precision; the held-out-half column is
shown only to make the bias visible. In that run, over all scored pairs (both halves, in
sample) 0.97 selected 778 pairs at 0.936 precision. The prefilter's low
precision is by design: it only decides which pairs get the lexical check.
Both defaults were confirmed, and 0.97 is the lowest grid cutoff meeting the
precision target on the production mix (0.965 gives 0.849, 0.975 gives 0.972
at 0.582 recall). These figures measure agreement with the lexical proxy over
top-k neighbours, not adjudicated reprints; adjudicate pairs before citing
reprint counts. Semantic similarity without
lexical overlap suggests shared subject matter, not necessarily copying. OCR errors,
abridgements, translations and boilerplate can respectively hide or create matches.
The default text field is OCR; `--text-column` is explicit because lemmatised text
changes the meaning of lexical evidence.

The command requires a single stored embedding configuration fingerprint. Mixed
known configurations or dimensions fail. Legacy rows lacking fingerprints require
`--allow-unverified-embeddings` and are counted as unverified in the summary. Equal
vector dimensions alone do not prove model compatibility. The command does not
claim that the legacy model identity or input provenance has been recovered.

Only the highest `--top-k` semantic neighbours per item receive lexical checks.
The union of directed neighbour lists forms unique candidate pairs. Results are
deterministic across input order, including ties. Blockwise matrix multiplication
limits memory to approximately `block-size × eligible-documents` similarities,
but exact search remains quadratic in corpus size. The summary counts truncated
neighbour lists and lexical comparisons; increasing top-k can improve recall while
increasing lexical work. `--max-days 30` optionally requires exact day dates and
restricts pairs to a 30-day gap; partial dates are explicitly excluded instead of
being interpreted as 1 January. No date-window restriction applies by default.

All output pairs are marked `candidate_unverified`, with blank `human_reprint`,
reviewer and notes fields. No item is removed or automatically assigned to a reprint
cluster. Review the original sources, including attribution and editorial changes,
before deciding whether they are reprints, adaptations, common dispatches or merely
related texts. A connected component of candidate pairs is not a verified reprint
family because similarity is not transitive.

For calibration, create an independently adjudicated CSV:

```csv
id_a,id_b,human_reprint,reviewer,notes
101,102,true,reviewer-id,Same dispatch with a changed headline
101,103,false,reviewer-id,Shared subject but independently written
```

```bash
iwac-analyze reprints --input snapshot.parquet --evaluated-pairs adjudicated.csv
```

Labels may be `true/false`, `yes/no`, or `1/0`; blank labels remain unknown. Duplicate
pairs, invalid labels and IDs outside the snapshot are rejected. The summary reports
confusion counts and precision/recall **only on the supplied adjudicated pairs**.
Include independently sampled non-candidate pairs to examine missed reprints; a
review of candidates alone cannot establish corpus recall. Use separate calibration
and evaluation sets so thresholds are not assessed on the same cases used to choose
them. Report any sensitivity of historical trends to retaining one version versus
all members of expert-validated reprint families.
