# Omeka ingestion, privacy and recovery contract

The seven upload adapters write the **private complete mirror**. The public
dataset is produced by the public projection workflow. Review mapping changes
against `iwac_common/schema.py` (`SUBSETS`, `SOURCE_FIELD_COLUMNS`,
`DERIVED_FROM`) and the independently reviewed
`iwac_common/public_columns.json`. These in-repository files are the canonical
mapping contract; maintaining this project does not require an external skill.

## Startup settings

Settings load before repository defaults are constructed. Precedence is:

1. Explicit process environment (never overwritten by dotenv).
2. `IWAC_ENV_FILE`, when specified; otherwise `.env` discovered from the current
   working directory; otherwise `.env` in the workspace selected by
   `IWAC_WORK_DIR`, the source checkout, or the current directory for an
   installed wheel.
3. Documented production defaults.

`IWAC_HF_PRIVATE_REPO` and `IWAC_HF_PUBLIC_REPO` select repository destinations.
The upload parser reads the private destination lazily, so a programmatic
caller changing its environment before parsing gets the new destination.
`--repo` overrides that default. The write gateway independently enforces the
publication boundary; pointing a raw uploader at a public repository is not
an alternative publication mechanism.

Relative per-subset Omeka cache directories also resolve below that workspace.
An explicitly absolute cache path is preserved. This keeps runs launched from
different directories on the same configured workspace and keeps installed
package directories free of generated data.

A complete Omeka refresh requires both `OMEKA_KEY_IDENTITY` and
`OMEKA_KEY_CREDENTIAL`, including `--dry-run`. Missing either aborts before
fetching. An anonymous listing can omit private items and properties without
changing the visible count enough to trigger the shrink guard. The credentials
must belong to an account with the intended complete-source access; possession
of credentials by itself is not proof of that account's permissions.
`--help` and importing the package do not contact Omeka.

`OMEKA_BASE_URL` defaults to the production API (`https://islam.zmo.de/api`).
`IWAC_PUBLIC_BASE_URL` sets the public site used for `iwac_url` and
`iiif_manifest`; without it, `OMEKA_BASE_URL` minus its `/api` suffix is used.
`iwac_url` is `<site>/afrique_ouest/item/<iwac identifier>` (the form the site
serves since IWAC-SEO 1.9.0, with no `/s/`), built by
`omeka_client.item_page_url_for`. The identifier is the record's
`dcterms:identifier` literal matching
`^iwac-(article|issue|video|document|image|reference|index)-[0-9]{7}$`, chosen
by pattern because authority and reference records carry Wikidata, ORCID and
OpenAlex URIs on the same property. A record without one, or whose identifier
value is not explicitly public, gets `<site>/afrique_ouest/item/<o:id>`, which
the site redirects to the identifier form: `iwac_url` is never in
`private_fields`, so it must not carry a restricted value. The old
`/s/afrique_ouest/item/<o:id>` links in published revisions still answer a 301.
`iwac_url` is not a `DERIVED_FROM` source, so a changed URL clears no computed
column on upload.
Omeka responses are cached for 24 hours below the workspace. A class listing is
cached whole, and only after its length matched the total Omeka reports; its
pages are never cached separately, because pages of different ages do not add up
to one listing: a deletion between two runs could keep the deleted item and
skip a live one while the count still matched. A cached listing whose length no
longer matches is fetched again. `--no-cache` bypasses the cache; use it after
editing items on Omeka within the last day.

A fetch that returns no items at all exits non-zero and leaves the Hub
untouched, and an empty class in a multi-class subset is reported.

The Hugging Face token (`HF_TOKEN`, else the cached login, else an interactive
login) is resolved before the Omeka fetch, dry runs included, because even a dry
run reads the authenticated Hub baseline; a missing token fails in seconds
rather than after the fetch. Hub write locks live in `.iwac_locks` below the
workspace, or in `IWAC_LOCK_DIR`.

## Source visibility

Each adapter emits:

| Column | Meaning |
| --- | --- |
| `item_is_public` | True only when the parent has explicit `o:is_public: true`. Missing visibility is false. |
| `private_fields` | Sorted flat-column names containing values that are private or lack explicit visibility evidence. |
| `OCR_is_public` | True only when the parent is public and every non-empty content value is explicitly public. |

The complete mirror retains private values. The public projection removes
private parent rows and masks directly restricted source columns. A
multivalued or bilingual source property is treated conservatively: one
private value restricts all columns formed from that property. This includes
linked-resource IDs, dates and their numeric representations, coordinate axes,
descriptions, URLs, and live sentiment properties and justifications. A
private primary media resource also restricts its file/thumbnail/manifest
pointers. Retired annotation columns preserved from the baseline retain any
previously known field restrictions.

The external-ID columns are the one exception to the property-level rule.
`wikidata`, `openalex` (`references`, `index`) and `orcid` (`index`) hold the
bare IDs of the `dcterms:identifier` URIs on those hosts
(`EXTERNAL_ID_COLUMNS` in `iwac_common/schema.py`), and each value is routed
to its column by host: a private ORCID restricts `orcid` only, while a public
Wikidata ID beside it stays published. `identifier` keeps the conservative
property-level rule, so any private identifier value still restricts it.

Existing explicitly approved computed derivatives follow the public policy in
`iwac_common/write_policy.py`; a source-private OCR does not automatically
withdraw every approved aggregate, embedding or topic output. OCR and
reconstructive lemma text remain restricted. A new column requires an explicit
rights review, not merely adding its name to the allowlist to silence an error.

Two published aggregates follow the same visibility rule:

- **`index` aggregates.** `frequency`, `first_occurrence`, `last_occurrence`
  and `countries` count only public parent items (`item_is_public` exactly
  true) in articles, publications, references and audiovisual. Within a public
  row, a column listed in its `private_fields` (or whose `_ids` companion is)
  contributes nothing, including a private date or country. A public item whose
  OCR alone is private still counts. The `index` upload fails closed if a
  content subset on the Hub lacks `item_is_public` or `private_fields`.
- **`related_articles`.** The neighbour pool is the public items only; a
  private row gets null, and a public item whose OCR is private remains a
  neighbour. The public projection strips any neighbour entry naming an
  unpublished ID, and validation refuses one that remains
  (`NEIGHBOUR_ID_COLUMNS` in `iwac_common/write_policy.py`).

Omeka marks a *value* public or private, not the record it links to, so a public
`subject` can carry the title and ID of an authority that is itself private.
`publish_public.py` reports such links (`*_ids` naming a private `index` row)
before publishing. It does not mask them: whether to hide the link or open the
record is a rights decision to make on Omeka.

Old datasets do not have sufficient parent/property visibility metadata. Run
authenticated ingestion for all subsets before the first publication with the
new policy. Do not fill unknown flags with `True` to bypass migration.

## Media and mapper failures

A failed mapper or media lookup aborts by default. Explicit
`--allow-map-failures` retains each failed item's entire baseline row and marks
it private until mapping succeeds; `--allow-media-failures` retains affected
media pointers in the private mirror and marks them restricted until a
successful refetch. A failure may reflect newly private upstream data, so old
visibility is not proof of current visibility. A primary PDF or image failure affects the file URL, thumbnail,
and IIIF manifest together. IIIF manifest lookups retry up to `IIIF_MAX_TRIES`
times with the same backoff as other Omeka requests before counting as a
failure; `index` records without primary media have no manifest thumbnail and
are not looked up. Neither option treats a transient network error as
evidence that previously accessible media disappeared. A failed new item with
no baseline cannot be reconstructed and still aborts.

## Derived values and durable recovery

Uploads invalidate stale derived cells **by default**. The source dependency
registry covers text, title (it is embedded with the text, so it also moves
`related_articles`), table of contents, the `references` abstract, language,
image URL/thumbnail, publication date, and each panel model's raw sentiment
columns (`<model>_polarite`, `_centralite_islam_musulmans`,
`_subjectivite_score`), whose change invalidates that generation's consensus
columns and the legacy generic ones. Language changes invalidate language-dependent lemmas,
lexical/readability measures and topic assignments. Associated input/config
hashes are invalidated with their output. Mapper-produced values are already
fresh and are not overwritten by invalidation. Related-article rankings are
invalidated for the whole subset when candidate embeddings, corpus membership
or any item's `item_is_public` change (a missing visibility column counts as a
change); a changed candidate can alter other articles' neighbours.

`--preserve-derived` explicitly retains stale cells. Before any remote write,
the uploader atomically stages affected IDs by derived column in
`.iwac_state/stale_derived/<owner>__<repo>__<subset>.json` (or
`IWAC_STATE_DIR`). Staging before the write preserves recovery information if
the process stops after a remote commit. A subsequent default upload or
`--invalidate-derived` replays the queue even when Omeka text already equals
the updated Hub text. Only a verified successful invalidating write clears
the queue. Failed writes retain it; dry runs neither stage nor delete it;
malformed or mismatched worklists fail closed.

A dedicated subset-state lock spans comparison, replay, staging, publication
and acknowledgement. It lives below the same state root, so two uploads sharing
a recovery queue cannot delete each other's newly staged work. This is
separate from the short repository commit lock and the remote expected-revision
check. A dry run may create the temporary lock but cannot alter its worklist.

After an invalidating upload, re-run the affected enrichment stages. Text/image
embedding, lemma, word-count and lexical-metric provenance distinguishes input
changes from configuration changes and permits selective recomputation in the
default `missing` mode. A stale-worklist replay is
conservative: if an enrichment was recomputed independently while its queue
was retained, replay may clear it again. Resolve pending ingest queues before
running expensive enrichment, and retain the state directory across hosts or
use the default automatic invalidation so recovery does not depend on copying
local state.

## Authorities the index does not hold

The `index` upload fetches authorities by resource class. A record without one
is never fetched, although content rows can link to it. Its `*_ids` then resolve
to no index row, and its occurrences count towards no `frequency`; when it
duplicates an indexed authority, that one's frequency is too low. The upload
lists these IDs with their item counts (2,738 in December 2026). They are not
joined by title, which would merge homonyms such as initials: give the record a
class on Omeka, or merge the duplicate.

## Deleted rows

An upload removes Hub rows that a complete Omeka fetch no longer contains. A
loss above 5 % trips the shrink guard; any smaller one is listed by ID, because
the rows go with their embeddings, lemmas and other computed values. They
remain in the Hub history at the baseline revision named in the message.

## Deleted references

References now default to `--stale-rows drop`, matching source absence after a
complete authenticated fetch. The existing shrink guard still requires
`--force-shrink` for a substantial intentional deletion. For historical work,
`--stale-rows keep` retains the complete baseline record in the private mirror
and marks it `item_is_public=False`; it does not fabricate a row with empty
bibliographic fields or republish a deleted source record.

The current default cannot reconstruct source changes that were already
uploaded by an older version without a retained stale worklist or provenance.
For such historical runs, recompute the affected enrichments from a known
source revision and retain the new provenance.
