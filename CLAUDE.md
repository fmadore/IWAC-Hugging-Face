# CLAUDE.md

Python pipeline that mirrors the **Islam West Africa Collection (IWAC)** from its
Omeka S site (https://islam.zmo.de/api) into Hugging Face datasets.

## Canonical ingestion contract

Before changing ingestion or publication, read `docs/ingest-contract.md`,
`iwac_common/schema.py`, and `iwac_common/public_columns.json`. These checked-in
files are the canonical mapping/privacy contract. If the external `iwac-data`
skill is available, keep its mapping reference synchronized as supplementary
documentation; the repository does not require access to that external skill.

## The two-repo split (read this before any push)

`OCR` is private on the Omeka side, so the Hub side is split:

- **`fmadore/islam-west-africa-collection-full`** (private) — the canonical
  target of *every* upload and post-processing script. Complete superset,
  including full text for all rows. `PRIVATE_REPO_ID` in `iwac_common/repos.py`.
- **`fmadore/islam-west-africa-collection`** (public) — the citable projection,
  written **only** by `post-processing/publish_public.py`. Never write to it by
  any other route.

Publication removes private parent items, masks private source properties and
OCR/reconstructive lemma text, and retains explicitly reviewed derivatives.
Missing `item_is_public`, `private_fields`, or required `OCR_is_public` fails
closed. A new public column needs an intentional rights review; do not silence
an unknown-column guard. Private annotation dependencies also restrict their
consensus. See `iwac_common/write_policy.py`.

Two published columns aggregate across rows, so they draw on public items
only (`item_is_public` exactly true; a public item with private OCR still
counts): the `index` aggregates (`frequency`, `first/last_occurrence`,
`countries`), where a column in the row's `private_fields` contributes
nothing and a content subset without visibility columns fails the upload; and
`related_articles`, whose neighbour pool is public items and whose private rows
are null. The projection strips neighbour entries naming unpublished ids and
validation refuses any left (`NEIGHBOUR_ID_COLUMNS`); a change of
`item_is_public` invalidates `related_articles` on upload.

Every Hub write uses `iwac_common.hub.push_dataset_verified` or the batch
`push_datasets_verified`. Full-data mode verifies that the destination is
private. Public mode independently validates projection policy. Parquet files
and exact card metadata commit together under a server-side parent-SHA
precondition, followed by revision-pinned schema/ID verification; locking and
verification are not optional, and `card_sync` only verifies. Allowlist
approvals (`--approve-columns`) are recorded only after a verified push. Never
call `Dataset.push_to_hub` from a script or bypass this gateway.

Uploads require authenticated source access and exact count reconciliation;
the HF token is resolved before the Omeka fetch.
Mapper/media failures abort by default; explicit overrides preserve affected
baseline data privately until a successful refresh. Changed inputs invalidate
`schema.DERIVED_FROM` dependencies by default. `--preserve-derived` stages a
durable queue before writing, and the next invalidating upload replays it.
Only a verified successful invalidating write clears that queue. Resolve it
before enrichment. References default to dropping absent source rows;
`--stale-rows keep` retains their complete baseline record privately.

## DOIs: mint at release points, never on every update

The dataset DOI is minted on the Hub, from the **public** repo's settings, and
**never** on `-full`. Hugging Face states the action plainly: it *cannot be
undone*, and the repo can no longer be deleted, renamed, transferred, or made
private.

That last clause is the reason this has its own section. Flipping the public
dataset private is the emergency lever if a leak is ever found; minting removes
it permanently. So the order is fixed:

1. Check the published projection first: load each content subset from the
   public repo and confirm no row flagged `OCR_is_public = false` still carries
   `OCR` / `lemma_text` / `lemma_nostop`, and that no `related_articles` entry
   names an unpublished id. The `publish_public.py` guards cover what gets
   *written* and say nothing about what is already *there*. Last verified clean
   on 2026-12-14 at public revision `59241d0d` (after the re-OCR'd
   `publications` were published, #74): none of the 9,169 / 203 / 1,234 /
   1,716 / 3 text-private rows of articles, publications, references,
   audiovisual and documents carries text, and none of the 166,680
   `related_articles` entries names an unpublished id. Re-verify after any later
   publication before minting.
2. Only then mint, and only on `fmadore/islam-west-africa-collection`.

`publish_public.py --squash` refuses any repo carrying a `doi:` tag (or whose
tags cannot be read): squashing would make the cited revision unreachable.

**Mint at deliberate release points, not on every pipeline push.** The Hub has
no concept DOI: each "Generate new DOI" supersedes the last and marks it
outdated, so a DOI per update produces a trail of stale identifiers and citations
that resolve to a superseded revision. Pick a state worth citing — a completed
enrichment pass, not an incremental column refresh — and mint that.

The **code** DOI is a separate object: Zenodo, on the GitHub repo, whose concept
DOI always resolves to the newest version. It is live under `identifiers` in
`CITATION.cff` (`10.5281/zenodo.21805704`). The dataset DOI belongs on the
dataset card.

## Non-obvious gotchas

**Code changes never move data.** Editing a computation does nothing to the Hub
until its stage runs again. Embedding, lemma, word-count and lexical stages
use persisted provenance to detect incompatible method/input changes in
`missing` mode; other stages (Hijri, for one) may require `--update-mode all`.
Follow `docs/hardening-migration.md`, whose dated re-run section gives the
current order.

**The Hijri converter is a compatibility contract, not an implementation
detail.** `calculate_hijri_dates.py` uses `hijridate` (Umm al-Qura) because
IwacVisualizations' `generate_on_this_day.py` does, and measured on the live
`articles` subset the ICU tables behind a browser's or Node's `Intl` disagree
with it on **75 % of pre-2000 dates** (2,365 of 3,152) and on none from 2000 on.
That is the reason the lunar date is a stored column rather than something each
consumer derives: the website's day buckets, the MCP server's lunar tools and
any notebook now agree by construction. Swapping the converter would silently
re-file thousands of 1960s–90s items. Only 0.86 % of articles change lunar
*month*, so month-level aggregates are robust either way — day-level ones are
not. Not computed for `references`: an academic imprint date has no meaningful
lunar reading.

**Pushes to one repo should be sequential.** A machine-local lock prevents
local overlap and the server-side parent commit precondition rejects remote
conflicts. Restart from a fresh pinned baseline after a conflict. Never remove
a live writer's lock to proceed.

**LDA stopwords come in tiers, and the tier decides the outcome.** Which set a
word goes in matters more than whether it is in one at all:

- `DOMAIN_STOPWORDS` (with the geo/generic sets, via `modeling_stopwords`) —
  stripped *before* gensim's phrase detection, so nothing here can ever appear
  inside a compound. Right only when a word's whole compound family is noise:
  digitisation damage (`camscanner`), function words, citation apparatus
  (`paris` alone anchored 32 compounds: `paris_cnrs`, `afrique_noir_paris`).
  Wrong for a fragment like `al`, which is junk alone but carries 82 compounds
  (`al_qadr`, `al_qaïda`, `al_azhar`, `dar_al_hadith`) — the religious events,
  organisations and titles the collection exists to study.
  `LANGUAGE_PRE_PHRASE_EXEMPTIONS` lifts an entry for one model language
  (French `an` is a year, English `an` an article).
- `FRAGMENT_STOPWORDS` — filtered one pass *after* phrasing, so `al`/`el`/`page`
  vanish alone and survive in `al_azhar`, `el_hadj`, `page_facebook`. Generic
  words that head domain compounds belong here too (`grand`, `mondial`,
  `national`, `monde`, `mois`, `jour`, `lieu`, …: `grand_imam`,
  `ligue_islamique_mondial`, `mois_ramadan`), as do `contre`, `porter` and, in
  French, `at` (`lutte_contre_terrorisme`, `porter_voile`, `at_tirmidhi`).
  `aller` and `voir` were measured and stay pre-phrase.
- `JUNK_COMPOUND_STOPWORDS` — the mirror case: whole phrases that are apparatus
  though each part is legitimate (`university_press` goes, `university_medina`
  stays). Never put a bare word here; it would veto nothing but itself. An
  underscore entry belongs here, never in a pre-phrase set, where nothing is
  joined yet.
- `ARTIFACT_LABEL_STOPWORDS` — vetoes a label word-by-word, so compounds from
  models trained before a fix stop surfacing pending a re-fit.

`CUSTOM_COLLOCATIONS` must be written in lemma form (`lemma_nostop` is the
input). A learned compound needs `phrase_min_docs` source documents, and the
dictionary's `no_below`/`no_above` count source documents, not chunks.
Adding a modeling stopword only takes effect on `--mode fit`; prediction uses
the bundle's frozen preprocessing. Before adding one, check what it costs: a token absent
from the `articles` (press) dictionary but present in `references` is citation
apparatus, which is how `oxford`/`indiana`/`press` were cleared and why
`berlin` and `licence` were not.

**Some rows are excluded from topic modelling on purpose.**
`TOPIC_MODEL_EXCLUSIONS` (`lda_topic_modeling/constants.py`) holds twelve
`publications` rows, Islam Info issues whose text is mostly tabular lists of
pilgrims' names; they formed a spurious name-list topic. It also holds five
`articles` rows, Hajj flight lists. All stay in the dataset, but fits skip them and prediction gives them null
topic columns (keeping `lda_model_name`). Keep them excluded unless the lists
are removed from their text. See `docs/lda-model-bundles.md`.

**LDA models live in the private Hub repo `fmadore/iwac-lda-models`**, not in
Git (`lda_model*/` is ignored). On a machine without them, download them before
predicting; do not refit to fill in missing rows, since a refit renumbers every
topic. Upload the model root after every pushed fit. Never commit bundles or make
that repo public: they derive partly from private OCR. Commands:
`docs/lda-model-bundles.md`, "Where the models are stored".

**A model root belongs to one subset and language.** A subset without a preset
needs `--model-path`; a fit refuses a root holding another model and prediction
refuses a bundle trained on another subset. `--no-push` (implied by
`--max-documents`) writes a trial under `<root>/trials/` and leaves
`current.json` alone. Rows without a topic come from `gates.row_exclusions`
(reviewed registry plus language guard, recorded separately), shared by fit,
predict and prevalence.

**A lemma pass clears other-language rows** unless their provenance names a
model for that row's own language, so French lemmas cannot survive on an Ewé
article. On `references`, follow the French pass with the English one.

**Uploads merge rather than overwrite.** Each upload fetches from Omeka, loads
the existing Hub rows, identifies columns present only on the Hub (the computed
ones), and merges them back on `o:id`. That is what keeps embeddings and topics
alive across an upload. Rows absent from the Omeka fetch are dropped with their
computed values: below the 5 % shrink guard the merge names every one, so read
that list. For references, explicit retention keeps the full historical row
privately. An authority without a resource class on Omeka is never fetched, so
links to it count towards no `frequency`; the `index` upload lists them (2,738
in December 2026). Fix those on Omeka, never by joining titles.

**Import-smoke tests cannot catch undefined names** used inside `main()` or in a
rarely-taken branch. CI runs `ruff check` for exactly that reason — F821 for the
undefined name a dropped import leaves behind, F401 so the dead imports don't
accumulate (rules pinned in `pyproject.toml`; a deliberate availability check
carries `# noqa: F401`), plus F811 for a redefinition. Without it a refactor
passes the tests and crashes at runtime. CI pins ruff to the lock's version.

**Caches:** Omeka responses in `.cache_omk*` (gzipped JSON, 24h TTL); a class
listing is one entry, written only after its count check, because cached pages
of different ages can hide a deletion. Lemma
(SQLite, `.cache_lemmas/*.sqlite3`, checkpointed incrementally) and embedding
resume caches are deleted on a successful push, so a leftover file means an
interrupted run. Both are fingerprinted by the config that produced
them (spaCy model + `LEMMA_LOGIC_VERSION`; embedding model revision + export +
prompt/chunking settings) and by the repository, and every entry carries a hash
of its input text (`_embedding_utils.make_entry`), so a cache from a different
configuration, repo or text version is ignored rather than silently mixed in —
no manual date-checking needed. Bump `LEMMA_LOGIC_VERSION` (currently 4) whenever
the lemmatisation output changes for identical input, and `TOKENIZER_VERSION`
(`iwac_common/text_utils.py`, currently 4) whenever `nb_mots`/MATTR tokenization does;
both feed persisted provenance, so `missing` mode then recomputes. The next bump
should also drop soft hyphens (U+00AD), which still split words. The text embedding cache
holds one entry per *chunk*, written after every batch: an interrupted run
resumes by re-running the same command, in either update mode
(`--fresh-cache` discards it).

**Embeddings are EmbeddingGemma 2, run locally — and every vector column must
share one model revision.** `_gemma_encoder.py` pins `google/embeddinggemma-2`
and the `onnx-community` fp32 export it runs with onnxruntime + `tokenizers`
(no torch, no API key). Text and images share one space, which is what makes
text→photo search work, so `embedding_image` must be re-embedded in the same
release as the text columns. The 2026-10 pilot
(`analyses/output/embeddinggemma2_pilot.md`, local) found it on par with
`gemini-embedding-2` on IWAC subject-tag retrieval and showed the vectors
published before then were raw-text Gemini vectors that current code cannot
reproduce. Cosine scales differ between models: on any new vector space, run
`iwac-analyze similarity-calibration` and update `reprint_candidates.py
--min-cosine` (default 0.91), `related_articles.NEAR_DUP_THRESHOLD` (0.97, keyed
to its config hash) and downstream reprint/related tools. Both defaults came
from a per-pair split that leaked reprint families across halves; the
calibration now splits by lexical reprint family into item-disjoint halves
(the whole neighbour graph is one component, so splitting on it held nothing
out); do not quote the old recall/precision. Its first run (2026-11-25)
chose 0.965 for the near-duplicate cutoff, but from halves stripped of the
cross-half pairs, all negatives; choosing and reporting on the production class
mix (2026-12-09, same data) confirms both 0.91 and 0.97 (0.934 operating
precision, 0.664 recall; see `docs/research-validation.md`). Re-run on embedding
format 3 (2026-12-22): 0.97 confirmed (0.936 precision, 0.675 recall); the
prefilter chose 0.915, and 0.91 is kept because it misses fewer reprints. The image resize must stay the Pillow path in
`image_patches`: transformers.js resizes differently (cosine down to 0.92
against the reference). Consumers embed queries as
`task: search result | query: {q}` (`_gemma_encoder.QUERY_PREFIX`). On a CPU a
re-embed of every text column is ~30 h (~290 tokens/s), of which `articles`
alone is ~16 h; `--device cuda` with onnxruntime-gpu is the fast path.

**Never round-trip a whole subset through pandas to fix one column's type.**
`to_pandas()` turns every nullable int column into `float64`; that is how
`lda_topic_id`/`nb_pages`/`hijri_*` reached the public card as floats. Declare
the output types instead (`map_with_progress(..., output_types=...)`), which
also avoids the `datasets` failure when a first batch is all `None` ("Couldn't
cast array of type int64 to null"). The gateway's conform step is the backstop,
not the method.

## Running things

```
.venv/bin/python script_name.py        # Linux/macOS
.venv\Scripts\python script_name.py    # Windows
```

Editable and wheel installs expose five console entry points, which are the
preferred way to drive the pipeline:

```
iwac-upload <subset>        # articles|publications|index|references|audiovisual|documents|images
iwac-mirror --dataset private
iwac-publish-public
iwac-process <stage>
iwac-analyze <analysis>
```

`iwac-upload` forwards its remaining flags to the subset's own parser, so
`iwac-upload articles --dry-run --no-cache` works. They are thin wrappers
(`iwac_pipeline/cli.py`) that import the same implementations as modules. Setuptools maps the
historical directories to package names; keep both source and wheel routes tested.
Subcommand names:

- `iwac-process`: `embeddings`, `image-embeddings`, `lemmas`, `lexical`,
  `word-count`, `hijri`, `lda`, `sentiment-agreement`, `related`
- `iwac-analyze`: `topics`, `topic-sentiment`, `keyness`, `entities`,
  `coverage`, `annotation-review`, `reprints`, `similarity-calibration`,
  `topic-review`

`word-count`, `lexical`, `lemmas`, `hijri`, `embeddings` and `image-embeddings`
share `--update-mode {missing,all}` and `-y` (`post-processing/_common.py`):
explicit flag, else `missing` with `-y` or headless, else a prompt. `-y` never
means a full recompute — script one with `--update-mode all -y`. Stages push
nothing when nothing changed. `--dry-run` only plans for `lemmas` and the
embedding stages: no model output. `lda` takes `--mode fit|predict`;
`sentiment-agreement` and `related` write only with `--push`.

`iwac_common` and `country_mapper` are editable-installed (`pip install -e .
--no-deps`), so they import from any working directory; scripts (analyses
included) keep sys.path fallbacks for uninstalled venvs. Each clone or worktree
needs its own editable install: `tests/conftest.py` refuses one that points at
another checkout.

**The local mirror is revision-pinned.** `iwac-mirror` writes typed Parquet
(`--format csv` for the legacy export) and `data/mirror_manifest.json`,
recording the Hub SHA, row counts, and SHA-256 per file;
`load_subset_dataframe(source="local")` (alias `"csv"`) verifies it and refuses
an interrupted or mixed-revision mirror. Deleting the manifest does not make the
files usable again — re-run `iwac-mirror`.

**Hub reads take only the columns they need.** `hub.load_hub_columns` reads the
requested parquet columns at a pinned revision (full-load fallback);
`load_subset_dataframe` uses it whenever `columns=` is given. Report-only
analyses write `<script>.manifest.json` (code SHA, dataset revision, arguments,
output hashes) beside their outputs.

Uploads require `OMEKA_KEY_IDENTITY` and `OMEKA_KEY_CREDENTIAL` (dry runs too);
`OMEKA_BASE_URL` defaults to `https://islam.zmo.de/api`. Hub access uses
`HF_TOKEN`, else the cached `hf auth login` token. `.env` is loaded through
`iwac_common.settings`, honouring `IWAC_ENV_FILE`. `IWAC_HF_PRIVATE_REPO` /
`IWAC_HF_PUBLIC_REPO` optionally redirect the repo IDs at `iwac_common/repos.py`
— useful for testing against a scratch repo. `IWAC_WORK_DIR`,
`IWAC_PUBLIC_BASE_URL`, `IWAC_LOCK_DIR` and `IWAC_STATE_DIR` are documented in
`.env.example`.

Development is **CPU only**. Prefer CPU-viable models (spaCy `*_lg`, not
transformers) and keep batch sizes realistic for it.

## Conventions

Console output uses `rich` — `RichHandler` for logging, `Progress` for long
loops, `Panel`/`Table` for structured output, and the `✓ ⚠ ✗ → ℹ` status icons.
Match the surrounding scripts rather than inventing a new presentation.

Upload scripts are `async`/`aiohttp` over a shared `ConnectionManager` singleton,
with exponential backoff via `async_retry`.

Comments may be English or French (the codebase uses both); new console messages
and documentation are English.

## Digital humanities guidelines

This is a research dataset on Islam in West Africa, and the analytical choices
carry scholarly weight.

**Never treat domain vocabulary as noise.** Islamic organizations (COSIM, FAIB,
UIB), religious events (Ramadan, Tabaski, Maouloud), religious figures and titles
must survive into topic labels, analyses, and visualizations — they *are* the
object of study. Only strip genuine noise: OCR artifacts, generic boilerplate,
English stopwords in French documents.

**Watch for metrics that penalise the collection's own material.** Anything
keyed to a French or English lexicon will mis-score the Ewé, Kabiyè, and Dendi
items. Score them as null rather than as low quality; a metric that ranks
correctly-transcribed African-language sources as garbage is worse than no metric.
`Lisibilite_OCR` (French Flesch) is therefore computed for monolingual French rows
only and nulled everywhere else, in every update mode — and also nulled below
the evidence thresholds (`MIN_READABILITY_WORDS`, `MIN_READABILITY_SENTENCES`,
`MAX_WORDS_PER_SENTENCE`).

**Join authorities on ids, not titles.** Content subsets carry `*_ids` beside
each linked-authority label column; the index frequency and `entity_networks`
join them to `index.o:id` and fall back to the exact title only for rows
without ids. Outlets go through `_research.outlet_keys`. Linked authorities absent
from `index` are counted (`unresolved_subject_ids`), not used.

**Topic modeling:** preserve domain collocations in `constants.py`. Coherence
is a diagnostic, not a validated quality threshold. Compare seed stability,
source-linked expert interpretation, and sensitivity to corpus composition.

**C_v cannot choose k on the small subsets — do not let it.** On `references`
a 3-seed sweep put every k from 12 to 32 within 0.014 mean C_v while a single
k varied by up to 0.035 across seeds, so the ranking is pure noise: four
successive re-fits picked 24, 16, 24 and 32, each time with a confident-looking
"best k". k is therefore pinned in `CONFIG_PRESETS` (`num_topics`, per language
via `language_overrides`) rather than swept, because k defines what
`lda_topic_id` means and an auto-sweep renumbers every topic on each re-fit.
Judge k by the multi-seed *stability* score (mean best-match Jaccard between
seeds, `--stability-seeds`) and by documents-per-topic; it falls systematically
as k rises where C_v does not. The sweep is therefore a diagnostic:
`--optimize-topics` and `--sweep-only` report (C_v with seed sd, stability,
held-out per-word bound) and exit with no bundle and no push;
`--select-k-from-sweep` is the explicit opt-in and is refused when k is pinned.
Re-check only if a corpus grows substantially.

**Reproducibility:** fixed seed 42, parameters saved to `training_parameters.json`,
coherence metrics recorded. Report-only analyses write to `analyses/output/`
(gitignored) and never add Hub columns.

## Hardening and research validation

Read `docs/hardening-migration.md` before refreshing legacy outputs. LDA bundle
identity, frozen preprocessing and theta input hashes define topic provenance.
Holdout groups and exact duplicates must be separated before vocabulary or
phrase fitting. Prediction leaves rows below `--min-predict-tokens` with null
topics but keeps `lda_model_name`. Consensus is generation-specific and null
below two valid ratings; constant-label reliability is undefined. Trends are
descriptive unless explicit assumptions are selected. Every analysis dates
items with `analyses/_research.py:point_years` (day/month/year only; ranges
excluded and counted).

Use `docs/research-validation.md` for coverage/cohort audits, blinded probability
sampling, source-linked topic review and reprint calibration. Automated tests
and model agreement do not supply human gold labels or establish historical
representativeness. Report generation archives full outputs and environments;
keep a clean code commit and the exact input revision for publication.
