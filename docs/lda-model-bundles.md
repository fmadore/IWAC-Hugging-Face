# LDA model identity and evaluation

New fits write immutable model bundles under `--model-path/bundles/<sha256>/`.
`current.json` selects the latest bundle; previous fits remain available. Each
bundle's manifest covers the model, dictionary, phrase models, frozen
preprocessing, labels and training parameters. Readers verify all artefact
hashes before loading. `lda_model_name` now carries `lda-sha256:<digest>`.
Always join on **both `lda_model_name` and `lda_topic_id`**: fixing the number
of topics does not preserve topic meanings after a refit.

Prediction restores the saved stopwords, post-phrase exclusions, custom
collocations, language, chunking and labels. Incompatible explicit language,
chunking, stopword or label overrides (`--topic-label-words` included) are
rejected, as is `--max-documents`. Changing these settings requires a new fit. Missing language is excluded unless
`--include-unknown-language` is supplied deliberately.

Existing model directories remain usable through an explicit
`--allow-legacy-preprocessing` option. Their saved stopwords and available
settings are restored, but missing collocation settings must be reconstructed
from current code. Such artefacts receive `lda-legacy-sha256:<digest>`; this
identifies the available bytes plus effective reconstructed preprocessing,
not a fully recovered historical instrument. Changed reconstructed settings
produce a new legacy identity.
Refitting is the route to a complete frozen bundle.

## Where the models are stored

The current bundles are kept in the **private** Hugging Face model repository
[`fmadore/iwac-lda-models`](https://huggingface.co/fmadore/iwac-lda-models), one
folder per model root. `lda_model*/` is gitignored, so a fresh clone has no
models: **download them before `--mode predict` or `iwac-analyze topics`**. A
download is not automatic. From the root of the checkout:

```bash
.venv/bin/python -m dotenv run -- .venv/bin/hf download fmadore/iwac-lda-models --include "lda_model*" --local-dir .
```

`dotenv run` passes `HF_TOKEN` from `.env`, which `hf` does not read by itself;
without a token that can read the repository, it answers "not found". Keep
`--local-dir`: the default cache stores symlinks, which the bundle check refuses.
The command replaces each root's `current.json`, so upload a newer local fit
first.

After every fit that is pushed to the dataset, upload that model root, or the
topics on the Hub will name a model no other machine has:

```bash
.venv/bin/python -m dotenv run -- .venv/bin/hf upload fmadore/iwac-lda-models lda_model lda_model --exclude "trials/*" --exclude "predictions/*" --exclude "sweeps/*"
```

Repeat with `lda_model_publications`, `lda_model_references` or
`lda_model_references_en` in both places. The repository must stay private, and
the bundles must never be committed to this public Git repository: their
vocabularies, phrase models and boilerplate lists derive partly from private OCR.

## One model root per subset and language

Without `--model-path`, a run uses the model root its preset names in
`CONFIG_PRESETS`. A subset without a preset, or a language the preset does not
cover (`publications` in English, say), has no default root: `--model-path` is
required.

A bundle records the subset and language it was trained on (`extra.config_name`,
`extra.language`), and these must match the run:

- **prediction** refuses a bundle trained on another subset or language. There is
  no override: a per-language model is selected with `--language`. (Prevalence
  can apply a foreign model with `--allow-cross-corpus-model`, because it writes
  no dataset column.)
- **a fit** refuses a model root whose current bundle belongs to another subset or
  language, since moving `current.json` would replace that model.

Models that predate this record: prediction accepts one only with
`--allow-legacy-preprocessing`, and a mismatch in whatever it does record is
still refused. A fit into such a root is allowed with a warning, because
refitting is the way to upgrade it. The fit does not verify the hashes of the
bundle it replaces, so a damaged bundle cannot block its own replacement.

## Trial fits

`--no-push` fits, predicts and exports without writing to the Hub;
`--max-documents N` (fit only) trains on the first N documents and implies
`--no-push`. Either makes the fit a **trial**: its bundle, `current.json`,
predictions and sweeps go under `<model root>/trials/`, so the published model
stays the current one, and `training_parameters.json` and the run manifest record
`trial` with its reason. Predicting with a trial bundle needs `--no-push` too. To
publish a `--no-push` fit, run it again without the flag: the same data and seed
give the same topics.

`--mode predict --no-push` with a published bundle exports its distributions and
`topics.csv` as usual and pushes nothing.

## Source-document units

Long subsets train on chunks (`--chunk-words`), but evidence is counted per
**source document**, the `--holdout-group-column` unit (default `o:id`):

- the dictionary's `--no-below` and `--no-above` count source documents, not
  chunks, so one long book cannot push a term over the floor by repetition;
- a compound learned by phrase detection is applied only if it occurs in at
  least `--phrase-min-docs` source documents (`DEFAULT_PHRASE_MIN_DOCS` in
  `constants.py`, overridable per preset).

Fits that record `phrase_min_docs` carry frozen preprocessing version 2 with
`document_frequency_unit: source_document`. Bundles fitted earlier keep their
recorded behaviour at prediction; the rule applies from the next `--mode fit`.

## Choosing k: the sweep is a diagnostic

k is pinned per subset in `CONFIG_PRESETS` (`num_topics`, with
`language_overrides` for the English references model). The sweep reports and
exits; it does not fit, write a bundle or push:

```bash
iwac-process lda --config references --mode fit --sweep-only --stability-seeds 3 --holdout 0.1
```

`--optimize-topics` behaves the same as `--sweep-only` unless
`--select-k-from-sweep` is also given. That flag is the explicit opt-in to fit
the production model at the sweep's highest mean C_v, and it is refused when k
is pinned by a preset or `--num-topics`. The report, written under
`<model root>/sweeps/<timestamp>/sweep_report.json`, gives per k the mean C_v
with its seed standard deviation, the multi-seed stability (mean best-match
Jaccard of top words) and, with `--holdout`, the held-out bound.

## Held-out evaluation

`--holdout 0.1` on a sweep splits source documents **before** fitting
phrases, vocabulary or model parameters. Holdout texts are transformed by the
training-only phrase models and dictionary. Chunking follows this split, so
one source cannot leak through different chunks. Exact duplicate texts remain
together. The boilerplate list is also learned from the training side only; the
sweep report records the preprocessing it evaluated, and the production fit
learns its own from all eligible documents. The passage-gate vocabulary comes
from another subset and is the same for both.
`--holdout-group-column <column>` additionally keeps known reprint or
source groups together. Its default is `o:id`. The fraction applies to grouped
units; actual held-out document counts and IDs are recorded in the sweep
report (and in the bundle when `--select-k-from-sweep` fits a model).

The held-out figure is gensim's `LdaModel.log_perplexity` per-word bound on the
held-out documents. Theta is inferred from the same held-out words it scores,
so it is an optimistic, report-only number, not a document-completion
estimate. A production fit trained on the full eligible corpus is not a
held-out test. A pinned-topic fit with no sweep does not perform held-out
evaluation, and records that fact.

Fits and sweeps train with `eval_every=None`: gensim's periodic perplexity
estimate was only logged, and took most of the training time (23 s against 7 s
on 700 long texts). It drew from the training random state, so a refit of the
same data does not reproduce the topics of a bundle fitted before the change.
Saved bundles predict as before.

## Labels

Topic labels keep relevance order (LDAvis-style, λ = 0.6, unless
`--no-relevance-labels`); compound length confers no priority. Subsumption only
removes redundancy: a unigram contained in an already selected compound is
skipped, and a compound arriving after one of its unigrams takes that
unigram's slot, at the rank the unigram earned.

## Minimum evidence at prediction

A document with fewer in-vocabulary tokens than `--min-predict-tokens` (default:
the model's training floor, `--min-train-tokens`) receives null topic columns
but keeps `lda_model_name`, so a reader can tell "assessed, too little
evidence" from "not processed". The theta export records `n_vocab_tokens` and
`below_min_evidence` for every document.

## Reviewed exclusions

`TOPIC_MODEL_EXCLUSIONS` in `constants.py` lists, per subset and `o:id`, rows
that stay in the dataset (public where they are public) but never enter topic
modelling, each with its reviewed reason. A fit drops them before phrase
detection and dictionary building and records the applied list as
`topic_model_exclusions` in `training_parameters.json`. Prediction applies the
registry from current code whatever bundle it loads: an excluded row gets null
topic columns but keeps `lda_model_name`, like a row below the evidence floor,
and carries no theta (the export metadata lists `excluded_document_ids`).
`iwac-analyze topics` leaves the same rows out and counts them
(`docs_excluded_by_registry`).

Fit, prediction and prevalence take their excluded rows from one function,
`gates.row_exclusions`, which also applies the language guard (below). The two
rules are never merged in a record: bundles and run manifests carry
`topic_model_exclusions` and `language_guard_exclusions`, export metadata carries
`excluded_document_ids` and `language_guard_document_ids`, the commit message
counts "reviewed exclusion(s)" and "language-guard row(s)" separately, and
prevalence reports `docs_excluded_by_language_guard`. A row both rules would
exclude counts as a reviewed exclusion.

The list is deliberately not part of the frozen preprocessing: it selects rows
rather than transforming text, so existing bundles keep their identity and
their theta exports stay reusable, and a bundle fitted before an entry was added
still nulls that row at its next prediction.

Twelve `publications` rows are excluded: the Islam Info issues 23757, 24190,
24233, 24234, 24635, 25286, 25287 and 25289, and since #74 23717, 25285, 25288
and 25290. Their text is mostly tabular lists of pilgrims' names, which formed a
spurious name-list topic (topic 18 of the periodical bundle fitted before the
exclusion). The second four became legible with the 2026-12 re-OCR and formed
such a topic again at a 0.30 passage gate. Hors-série #07 (25284) also carries
lists but is mostly prose, so the passage gate handles it. They must stay
excluded unless the lists are removed from their text.

Five `articles` rows are excluded since the label review of 2026-12-22: 116399,
116424, 116425, 116426 and 116427, Hajj flight lists of one travel agency. They
are tables, not prose, and fed two mixed press topics. The bundle published at
that date was fitted with them, so its next prediction nulls their topics.

Coherence is a diagnostic, not a universal quality grade. Inspect seed
stability, alternative preprocessing, representative documents and borderline
assignments before interpreting a topic historically. These checks do not
replace expert validation or an account of collection selection.

## Input gates (preprocessing version 3)

Four gates keep artefacts out of the topics. Two transform text and are part of
the frozen preprocessing, so prediction and `iwac-analyze topics` apply exactly
what the fit applied; two select rows and are recorded in
`training_parameters.json`. Each is switched on per subset in `CONFIG_PRESETS`.
Code: `post-processing/lda_topic_modeling/gates.py`.

| Gate | Subset | Kind | What it does |
|---|---|---|---|
| `boilerplate` | publications | text, frozen | Token 6-grams of `lemma_nostop` present in at least 30 % of the issues of one title (titles with 10+ issues) are detected on the training texts and removed subset-wide before tokenisation: mastheads, impressums, rubric headers, fixed epigraphs (#62). The frozen list is in the bundle's preprocessing, by title. |
| `passage_gate` | publications | text, frozen | 500-token passages whose share of tokens outside a reference vocabulary exceeds `max_oov_share` (0.20) are dropped: damaged OCR and tabular name lists (#62). The vocabulary (lemma types of 5+ French press articles), its source revision and the threshold are frozen. A short tail is judged with the passage before it. French press vocabulary only: a model of another language skips the gate with a warning. The fit stops when the vocabulary rests on fewer than 5,000 documents or 10,000 lemma types (the public press alone gives 7,494 and 14,845), which means `articles` lemmas are missing or being recomputed. |
| `language_guard` | references | rows, per run | A row whose `lemma_text` function words read as another language than its catalogued `language` is neither trained on nor assigned a topic; it keeps `lda_model_name` like an excluded row, is left out of prevalence, and is logged so the language can be corrected in Omeka (#63). Recorded as `language_guard_exclusions`. |
| `edition_dedup` | references | rows, training only | A document whose distinct 5-grams are at least half covered verbatim by documents already kept (shortest first) is left out of training: the second edition of a study, an edited volume whose chapters are present. Prediction still assigns it. Recorded as `edition_duplicates` (`{dropped: [covering ids]}`) (#63). |

The training parameters also record `text_gate_training_stats` (boilerplate
tokens removed, passages seen and dropped, documents emptied). A gate changes
training input, so it takes effect only on `--mode fit`.

The passage score is a collection-internal diagnostic, not a validated OCR
quality score: it also flags tables of personal names, and it is keyed to French
press vocabulary. Calibration (2026-12-10, private revision `9ca97b26`): press
passages have a median out-of-vocabulary share of 0.015 and a 99th percentile
of 0.108 (in-sample). A first fit at 0.30 still produced a damaged-OCR topic
(68 *Islam Info* issues, median passage share 0.252, while thematic topics sat
at 0.04–0.09); 0.20 drops 8.6 % of French periodical passages after boilerplate
removal and 0.19 % of press passages.

Re-calibration (2026-12-14, private revision `119b2955`, #74), after the 84
damaged issues (79 *Islam Info*, 2 *Islam Hebdo*, 2 *An-Nasr Vendredi*,
1 *L'Appel*) were re-OCR'd. Scored with the frozen vocabulary and boilerplate
list of the previous bundle, the 79 that enter French training fell from a
median passage share of 0.260 (70.7 % of passages above 0.20, 33.7 % above
0.30) to 0.056 (6.4 % and 2.8 %), in line with the rest of the subset (0.062).
The gate now drops 2.1 % of periodical passages at 0.20 (284 of 13,791) and
0.5 % at 0.30 (67). Fits at both thresholds left no OCR-noise topic, but at
0.30 the passages still above 0.20 formed a name-list topic (`kone - coulibaly
- ouattara - traore - pelerin - toure`) anchored by Hajj pilgrim lists in issues
the exclusion registry does not cover (*Islam Info* hors-série 25285, 25290 and
25288, issue #107 23717), whose list passages score 0.20–0.35. The threshold
therefore stays at 0.20; it now works mainly as a name-list filter rather than
an OCR-damage filter. The periodical bundle re-fitted at 0.20 on that revision
(`lda-sha256:e360a804…`) still had an *Islam Info* apparatus topic (`haroun -
sanogo_abou_amirat - mahoulid - oette - page_islam_info - al_bayane`). The
running page header, the sura column's byline and the radio programme grid's
run of hours are now junk compounds, and the OCR misreading `oette` is a
stopword; the four list issues joined the exclusion registry. The current
bundle (`lda-sha256:f3e68b15…`, 1,439 training documents) drops 232 of 13,702
passages (1.7 %), has no apparatus, name-list or OCR-noise topic, and its
largest topic is the dominant one for 305 issues (587 in `e360a804…`).

## Calibration record

The measurements behind the values in `CONFIG_PRESETS`. The passage gate's are in
the section above.

**k for `publications` (20).** Pinned after the first fit (2026-08-11), because k
is part of what `lda_topic_id` means. Unlike on `references`, the metrics
discriminate here (5,722 chunks from 1,451 of 1,501 issues, seed 42):

| k | C_v | NPMI | U_Mass |
|---|---|---|---|
| 15 | 0.5549 | 0.0512 | -1.4291 |
| **20** | 0.5596 | 0.0513 | -1.5886 |
| 25 | 0.5344 | 0.0208 | -2.0130 |
| 30 | 0.5416 | 0.0175 | -2.4424 |
| 35 | 0.5488 | 0.0202 | -2.6847 |
| 40 | 0.5554 | 0.0291 | -2.3616 |

C_v alone looks flat and recovers at 40, but NPMI halves from k=25 on and U_Mass
worsens over the same range: three metrics agree on "at most 20, not 25". Between 15
and 20 the scores tie, and 20 wins on granularity (about 73 labelled issues per
topic against 97).

**k for `references` (16 French, 8 English).** C_v cannot choose it. A 3-seed sweep
put every k from 12 to 32 within 0.014 mean C_v while one k varied by up to 0.035
across seeds, and four successive refits picked 24, 16, 24 and 32. Stability (mean
best-match Jaccard between seeds) does vary, falling as k rises: 0.395 at k=8
against 0.274 at k=16 in the English model. The pinned values trade it against
granularity, at about 16 labelled documents per topic (280/16 and 123/8).

Re-check either with `--sweep-only --stability-seeds 3` if the corpus grows
substantially, and judge by stability. Changing k renumbers everything downstream.

**Chunk cap for French `references` (16).** Ten long books and theses supplied 30 %
of the training chunks; uncapped, each claimed a topic and 46 % of documents fell
into one generic topic. At 16 chunks per document (2026-11, seeds 42-44) the largest
topic holds 17 %, no topic belongs to one book, shared C_v rises from
0.478 to 0.520 and stability falls from 0.359 to 0.320 (the uncapped figure is
inflated by book topics, which every seed recovers). The English model was already
balanced uncapped (2-36 documents per topic); a cap lowered both scores.

**Batch size for French `references` (1,024).** gensim updates the topics after
every batch of `--chunksize` training chunks, the shorter last one included. On
2026-12-22 the subset had 2,033 chunks (379 documents), so the default of 2,000
ended each pass on a batch of 33: one topic took 192 of 385 documents and two took
none. At k=16, three seeds:

| Batch size | C_v | NPMI | Stability |
|---|---|---|---|
| 512 | 0.549 | -0.045 | 0.288 |
| **1,024** | **0.556** | **-0.012** | 0.282 |
| 2,000 | 0.439 | -0.120 | 0.412 |
| 4,096 (one batch) | 0.525 | -0.039 | 0.273 |

The higher stability at 2,000 comes with the worst coherence and is no argument
for it. At 1,024 the largest topic holds 59 of 385 documents. The other three
models leave a last batch of several hundred chunks and keep 2,000. The choice
depends on corpus size: above 2,048 chunks, 1,024 leaves a tiny third batch. A fit
or sweep therefore warns when the last batch is below 10 % of the batch size
(`MIN_LAST_BATCH_SHARE`); choose another size when it does.

**Boilerplate threshold (30 % of a title's issues).** Reviewed on 2026-12-10 at 50 %
(347 n-grams) and 30 %. Every candidate was a masthead, staff or subscription box,
address, price or legal-deposit line, recurring advertisement, rubric header, fixed
epigraph or citation; none was issue content. 50 % left the *Islam Info* rubric
header in a topic. Before the gate, topic 15 of bundle `lda-sha256:bd68e625…` was
the *Islam Hebdo* masthead.

**Edition containment (0.5).** Measured 2026-12-10: linked editions sit at 0.54-1.00,
distinct works by one author at 0.47 and below. With about 140 English documents,
one duplicated text can make a topic. The language guard answers a case found in the
same review: one French text catalogued English put "d'un" in an English label.

**Stopwords that head domain compounds (2026-12).** A word stripped before phrase
detection can never appear in a compound. Counts are source documents holding the
compound in the public French rows (1,296 periodical issues, 7,494 press articles):

| Word | Compounds lost before phrasing (issues / articles) | Tier now |
|---|---|---|
| `contre` | `lutte_contre` 408 / 302, `lutter_contre` 386 / 176, `lutte_contre_terrorisme` 41 / 74 | fragment (French) |
| `porter` | `porter_voile` 106, `porter_vêtement` 82, `porter_hijab` 25, `porter_foulard` 22 (issues) | fragment |
| `at` | `at_tirmidhi` 146, `at_tabarani` 29, `at_tawbah` 19 (issues) | fragment (French) |
| `aller` | `aller_mecque` 90 / 69, `aller_pèlerinage` 87, but `aller_chercher` 138 / 46, `aller_loin` 130 / 37 | pre-phrase, unchanged |
| `voir` | `voir_lune` 19 (articles), but `bouton_voir_détail_panier` 68, `rare_voir` 56 (issues) | pre-phrase, unchanged |

For `aller` and `voir` what would be gained is mostly narrative or web-shop filler,
and `mecque`, `pèlerinage` and `lune` survive alone. The move also lets through some
idioms (`porter_atteinte`, `porter_connaissance`): check labels after the refit
before adding any to `JUNK_COMPOUND_STOPWORDS`. English models keep `at` and
`contre` pre-phrase. Like every tier change, this applies from the next fit;
existing bundles predict with the stopwords they froze.

## Label relevance

`--lambda-relevance` (fit only) or a preset's `lambda_relevance` sets λ for the
labels; the default is 0.6. The value is frozen in the bundle with its labels.

0.8 was checked on press bundle `lda-sha256:1e8303ac…` (2026-12-10, #63). It moves
the Conseil des ministres appointment vocabulary (`adopter_décret`, `mle_*`) out of
topics 13, 19 and 20, but drops domain terms from labels: `cosim` (14), `zakat` and
`rupture_jeûne` (12), `cohésion_social` (27), `groupe_terroriste` (26). Domain
vocabulary must survive, so 0.6 stays.

## Prediction exports and prevalence

Each prediction pass writes a separate directory under
`<model root>/predictions/<timestamp>/`, with `topics.csv` (the label, top words
and document counts per `lda_topic_id`), full distributions in
`doc_topics.parquet`, input/model metadata
and an archived run manifest. Exported distributions carry per-document text
hashes. They are never merged with a prior model's distributions.

To reuse a particular export in prevalence analysis, pass:

```bash
iwac-analyze topics --model-path lda_model \
  --theta-path lda_model/predictions/<run>/doc_topics.parquet
```

Without `--model-path`, prevalence loads the `--config` subset's preset model
(`--language Anglais` for the English references model), as the LDA stage
resolves it. A bundle whose recorded training subset or language differs from
the request is refused; `--allow-cross-corpus-model` applies it deliberately
and the comparison is recorded in the summary and run manifest.

Reuse checks the model identity, dataset repository/configuration, file hash,
document IDs, text hashes and distribution values. A changed dataset revision
is acceptable only insofar as those item inputs still match; newly eligible
items are inferred with the frozen model. A stale existing item is an error.
The metadata also verifies the effective preprocessing fingerprint. Inference
uses a document-specific initialisation derived from its token sequence, so
skipping cached rows does not change estimates for uncached rows.

Prevalence defaults to descriptive slopes. `--trend-test mann-kendall` enables
an explicitly conditional test requiring independent annual observations;
neither its p-values nor BH adjustment correct temporal dependence or changing
collection coverage. Within-year bands resample documents by default. Use
`--bootstrap-unit newspaper` to resample whole outlet clusters where outlet
metadata is complete; years with fewer than 10 outlets
(`MIN_BOOTSTRAP_CLUSTERS`) get undefined bands. Both
choices condition on the fitted model and exclude collection-selection, OCR and
model-estimation uncertainty. Frequency tables describe eligible documents in
the collection, not all press coverage or public opinion.

Only valid single-year, month or day dates enter annual prevalence, under the
rule every analysis shares (`analyses/_research.py:point_years`). Date ranges,
invalid dates and missing dates are counted as exclusions instead of being
assigned to a guessed start year. Cluster bootstrap prefers authority outlet
IDs; when only labels exist, it scopes them by country to separate homonyms.
