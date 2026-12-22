# v1.1.0 — Hardened pipeline, local embeddings and the December 2026 refresh

> **Release notes for the `v1.1.0` tag (2026-12-11).** They describe that
> release only. For the current state see the [README](../README.md) and the
> [hardening migration guide](hardening-migration.md).

This minor release gathers three months of work since v1.0.1: the
repository-wide hardening of ingestion, enrichment, publication and analyses;
the move of every embedding to a locally run model; and the fixes that went
with the December 2026 regeneration of both datasets. The published column
contract is unchanged apart from the new columns listed below.

## Embeddings

- Every vector column now comes from `google/embeddinggemma-2` (768
  dimensions), run locally from a pinned fp32 ONNX export: no API, and the
  vectors can be recomputed offline. Text and images share one space.
  `references` embeds its abstract instead of its book-length full text.
- Chunks are cut at the real UTF-8 byte limit and at word boundaries, and
  pooled vectors are L2-normalised, so every stored vector has unit norm
  (embedding format 3; #40).
- Similarity calibration splits reprint families into item-disjoint halves and
  chooses cutoffs on the production class mix (#65); the defaults 0.91
  (reprint prefilter) and 0.97 (near duplicate) are confirmed.

  > *Note, 2026-12-22:* that confirmation dates from 2026-12-09, one day before
  > embedding format 3, and was measured on the earlier vectors. The run of
  > 2026-12-22 on format 3 confirmed 0.97 and chose 0.915 for the prefilter; both
  > defaults are unchanged. See
  > [the research validation protocol](research-validation.md).

## Topic models

- Models are immutable, content-addressed bundles with frozen preprocessing;
  `k` is pinned per subset and language, and the sweep is a diagnostic only.
- Input gates (preprocessing version 3; #62, #63): per-title masthead and
  boilerplate removal, a damaged-OCR passage gate for periodicals, a language
  guard and edition deduplication for references, and French function words
  as stopwords for the English references model. Label relevance stays at
  λ = 0.6 and is now settable per preset or with `--lambda-relevance`.
- A reviewed exclusion registry keeps eight name-list periodical issues out of
  fitting; chunk distributions are weighted by in-vocabulary tokens; seed
  stability uses optimal topic matching.

## Ingestion and publication

- Uploads fail closed on missing visibility metadata, mapper or media errors
  and count mismatches; changed inputs invalidate derived columns, and every
  Hub write goes through one verified gateway under a parent-commit
  precondition.
- New columns: authority `*_ids` beside every linked label, `pub_year` and
  `pub_date_precision`, `latitude`/`longitude`, `references.abstract_en`, and
  `wikidata`, `orcid`, `openalex` identifiers (#68).
- `references.abstract` holds the abstract in the item's own language when
  several language-tagged abstracts exist.
- Readability is scored for French rows only; word counts and MATTR share one
  versioned tokenizer; lemmas and embeddings carry input and configuration
  provenance, so `missing` mode recomputes stale rows.

## Data

Both datasets were regenerated on 2026-12-09/11 with this code and published
at public revision `57da8526` (card refreshed at `ed258bc2`). The published
projection was verified on that revision: no text-private row carries
`OCR`/`lemma_text`/`lemma_nostop`, and no `related_articles` entry names an
unpublished item. No dataset DOI was minted for this release; the dataset DOI
remains `10.57967/hf/9857`.

Dependencies: the lock was regenerated (Dependabot #69, among others) and CI
pins ruff to the lock's version.
