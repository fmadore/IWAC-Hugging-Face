#!/usr/bin/env python3
"""
upload_index_hf.py
==================

Extrait les données d'index depuis l'API Omeka S d'IWAC, calcule les statistiques
de fréquence depuis les datasets articles, publications, references et
audiovisual (voir ``FREQUENCY_SOURCE_FIELDS``), et pousse le tout sur le
Hugging Face Hub.

Usage
-----
    python upload_index_hf.py \
        --repo fmadore/islam-west-africa-collection-full \
        --max-shard-size 1GB

Variables d'environnement
------------------------
  OMEKA_BASE_URL        Base URL de l'API, ex. https://islam.zmo.de/api
  OMEKA_KEY_IDENTITY    Identité de la clé Omeka
  OMEKA_KEY_CREDENTIAL  Credential de la clé Omeka
  HF_TOKEN              Jeton d'accès personnel Hugging Face (facultatif si
                        vous appelez login() de manière interactive)
"""

import asyncio
import os
import sys
import logging
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from collections import defaultdict

# Add parent directory to path for iwac_common import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table
from iwac_common.omeka_client import (
    OmekaApiClient,
    fetch_iiif_thumbnail_url,
    fetch_primary_media_url,
    iiif_thumbnail_visible,
    item_page_url,
    item_page_url_for,
    media_stats,
)
from iwac_common.field_mappers import (
    visibility_metadata,
    extract_added_date,
    get_display_titles,
    get_external_ids,
    get_literal_values,
    get_value,
    get_value_by_language,
    parse_coordinates,
    parse_pub_date,
)
from iwac_common.upload_runner import HUB_INPUT_REVISION_ATTR, UploadSpec, run_upload
from iwac_common.hub import (
    ConcurrentHubWriteError,
    HubBaselineUnavailableError,
    get_repo_revision,
    load_hub_columns,
)
from iwac_common.schema import EXTERNAL_ID_COLUMNS
from iwac_common.write_policy import PublicationPolicyError, strict_public_flag

logger = logging.getLogger("upload")


# Orchestration + CLI (see --help; parser:
# iwac_common.upload_runner.build_parser) + Rich console/logging live in
# iwac_common.upload_runner. Index keeps a `post_map` hook for its
# cross-subset frequency statistics (computed from the articles /
# publications / references subsets before merging).


# ---------------------------------------------------------------------------
# Fonctions d'aide pour mapper les champs Omeka → plat
# ---------------------------------------------------------------------------

def _get_resource_class_type(item: Dict[str, Any]) -> str:
    """Mappe le resource_class_id vers le type correspondant"""
    resource_class_mapping = {
        9: "Lieux",
        94: "Personnes", 
        96: "Organisations",
        54: "Événements",
        244: "Sujets"  # Par défaut, sera affiné selon l'item_set
    }
    
    resource_class = item.get("o:resource_class")
    if not resource_class or not isinstance(resource_class, dict):
        return ""
    
    class_id = resource_class.get("o:id")
    if not class_id:
        return ""
    
    # Cas spécial pour la classe 244 (Sujets/Notices d'autorité)
    if class_id == 244:
        # Vérifier l'item_set pour distinguer Sujets vs Notices d'autorité
        item_sets = item.get("o:item_set", [])
        if isinstance(item_sets, list):
            for item_set in item_sets:
                if isinstance(item_set, dict):
                    item_set_id = item_set.get("o:id")
                    if item_set_id == 1:
                        return "Sujets"
                    elif item_set_id == 267:
                        return "Notices d'autorité"
        # Si pas d'item_set spécifique trouvé, retourner "Sujets" par défaut
        return "Sujets"
    
    return resource_class_mapping.get(class_id, "")


async def map_index_item(item: Dict[str, Any], api: OmekaApiClient) -> Dict[str, Any]:
    """Transforme un item d'index Omeka en dict plat pour HF datasets."""
    
    # An item without media has no canvas, hence no manifest thumbnail.
    # Check primary media visibility first so a private media resource sets
    # _iwac_private_media before iiif_thumbnail_visible and visibility_metadata.
    thumbnail_url = ""
    if item.get("o:primary_media"):
        await fetch_primary_media_url(item, api, affected_fields=("thumbnail",))
        media_failed = "thumbnail" in media_stats.failed_fields_by_item.get(str(item["o:id"]), ())
        if not media_failed and iiif_thumbnail_visible(item):
            # index has no iiif_manifest column: a failure restricts the thumbnail only.
            thumbnail_url = await fetch_iiif_thumbnail_url(
                item["o:id"], affected_fields=("thumbnail",), cache=getattr(api, "cache", None)
            )
    # get_value (linked/URI values too) where images reads literals only;
    # unifying either way would change values for some value type.
    coordinates = get_value(item, "curation:coordinates")
    latitude, longitude = parse_coordinates(coordinates)

    return {
        "o:id": item["o:id"],
        **visibility_metadata(item, "index"),
        # Literals only, where the content subsets use get_value (which also
        # admits linked and URI values); unifying would change values.
        "identifier": get_literal_values(item, "dcterms:identifier"),
        # The URIs it drops: bare Wikidata, ORCID and OpenAlex ids.
        **get_external_ids(item, EXTERNAL_ID_COLUMNS["index"]),
        "added_date": extract_added_date(item),  # Date when item was added to Omeka
        "iwac_url": item_page_url_for(item),
        "thumbnail": thumbnail_url,
        # ``or ""``: the key can be present with JSON null.
        "Titre": item.get("o:title") or "",
        "Titre alternatif": get_value(item, "dcterms:alternative"),
        "Type": _get_resource_class_type(item),
        # fallback=True: an authority record's description is of unpredictable
        # language, so any value beats none. untagged_matches stays off to
        # preserve the exact precedence the local helper had before it moved
        # into iwac_common (tagged 'fr' wins, then first value of any kind).
        "Description": get_value_by_language(
            item, "dcterms:description", "fr", fallback=True
        ),
        "Date création": get_value(item, "dcterms:created"),
        "date": get_value(item, "dcterms:date"),
        "Relation": get_display_titles(item, "dcterms:relation"),
        "Remplacé par": get_value(item, "dcterms:isReplacedBy"),
        "Partie de": get_display_titles(item, "dcterms:isPartOf"),
        "spatial": get_value(item, "dcterms:spatial"),
        "A une partie": get_display_titles(item, "dcterms:hasPart"),
        "Prénom": get_value(item, "foaf:firstName"),
        "Nom": get_value(item, "foaf:lastName"),
        "Genre": get_display_titles(item, "foaf:gender"),
        "Naissance": get_value(item, "foaf:birthday"),
        "Coordonnées": coordinates,
        # Analysable companions of the "lat, lng" string; null when it is
        # absent, multiple or malformed.
        "latitude": latitude,
        "longitude": longitude,
    }


# ---------------------------------------------------------------------------
# Calcul des statistiques de fréquence
# ---------------------------------------------------------------------------

def extract_terms_from_field(field_value: Any) -> List[str]:
    """Extrait les termes d'un champ qui peut contenir des valeurs multiples séparées par |"""
    if field_value is None or (isinstance(field_value, float) and pd.isna(field_value)):
        return []
    if not field_value:
        return []
    return [term.strip() for term in str(field_value).split("|") if term.strip()]


#: ``row, field → set of authority keys``. The default keys by title.
TermResolver = Callable[[Mapping[str, Any], str], Set[str]]


def title_terms(row: Mapping[str, Any], field: str) -> Set[str]:
    """Authority keys of one field, by exact title (the historical join)."""
    return set(extract_terms_from_field(row.get(field)))


def make_authority_resolver(title_to_ids: Mapping[str, Sequence[str]]) -> TermResolver:
    """Resolve a field to index ``o:id`` values.

    The ``<field>_ids`` column (the linked authorities' Omeka ids, written by
    the upload mappers since the ids columns were added) is authoritative when
    the row has one: two authorities sharing a title no longer pool their
    counts, and a renamed authority keeps counting before every content subset
    has been re-uploaded. Rows without ids — content subsets not re-uploaded
    since, or fields holding only free-text literals — fall back to the exact
    title match, mapped to every index row carrying that title (the previous
    behaviour, homonyms included).
    """

    def resolve(row: Mapping[str, Any], field: str) -> Set[str]:
        ids = extract_terms_from_field(row.get(f"{field}_ids"))
        if ids:
            return set(ids)
        return {
            index_id
            for title in extract_terms_from_field(row.get(field))
            for index_id in title_to_ids.get(title, ())
        }

    return resolve


def _occurrence_bounds(date_value: Any) -> Tuple[str, str]:
    """``(first, last)`` comparable date strings, or ``("", "")``.

    Only dates ``parse_pub_date`` recognises take part: a free-text value such
    as ``s.d.`` used to win ``last_occurrence`` by sorting after every digit. A
    ``YYYY-MM/YYYY-MM`` range contributes its start to the first occurrence and
    its end to the last.
    """
    text = str(date_value or "").strip()
    year, _precision = parse_pub_date(text)
    if year is None:
        return "", ""
    parts = [p.strip() for p in text.split("/")]
    return parts[0], parts[-1]


#: Source-visibility columns every frequency input must carry.
VISIBILITY_COLUMNS = ("item_is_public", "private_fields")


def _public_row_restrictions(row: Mapping[str, Any]) -> Optional[frozenset]:
    """Private column names of a public row, or ``None`` for a non-public row.

    The aggregates are published, so only explicitly public parent items may
    contribute: a null or missing flag is private, as in the public
    projection. A public item whose OCR alone is private still counts.
    """
    if not strict_public_flag(row.get("item_is_public"), field="item_is_public"):
        return None
    fields = row.get("private_fields")
    if isinstance(fields, np.ndarray):
        fields = fields.tolist()
    if not isinstance(fields, (list, tuple)) or not all(isinstance(f, str) for f in fields):
        raise PublicationPolicyError(
            f"private_fields of item {row.get('o:id')} must be a list of column "
            f"names, got {fields!r}; refresh that subset from Omeka"
        )
    return frozenset(fields)


def _accumulate_term_stats(
    term_stats: Dict[str, Dict[str, Any]],
    row: Mapping[str, Any],
    fields: List[str],
    resolve: TermResolver = title_terms,
    private: frozenset = frozenset(),
) -> None:
    """Met à jour fréquence / première-dernière occurrence / pays pour toutes
    les autorités des colonnes ``fields`` d'une ligne.

    ``frequency`` compte des **items**, pas des mentions : les termes sont
    dédupliqués sur la ligne avant comptage, si bien qu'une autorité citée à la
    fois en ``subject`` et en ``spatial`` (ou deux fois dans le même champ)
    n'est comptée qu'une fois. Sans cela « fréquence » mélangeait deux
    grandeurs — le nombre de documents et le nombre de champs où le terme
    apparaît — et seules les autorités présentes dans plusieurs champs étaient
    gonflées, ce qui rendait la comparaison entre entités fausse.

    ``country`` peut être multiple (``Benin|Nigeria`` sur une référence) : chaque
    pays est compté séparément, au lieu d'entrer comme une seule valeur composée.

    ``private`` names the row's private columns (its ``private_fields``): a
    private field, its ``_ids`` companion, date or country contributes nothing.
    """
    # frequency_input_columns loads ``pub_date`` only, the one date column.
    date_value = None if 'pub_date' in private else (row.get('pub_date') or None)
    first, last = _occurrence_bounds(date_value)
    countries = [] if 'country' in private else extract_terms_from_field(row.get('country'))
    fields = [f for f in fields if f not in private and f"{f}_ids" not in private]
    terms = set().union(*(resolve(row, field) for field in fields)) if fields else set()
    for term in terms:
        stats = term_stats[term]
        stats['frequency'] += 1
        stats['countries'].update(countries)
        if first and (not stats['first_occurrence'] or first < stats['first_occurrence']):
            stats['first_occurrence'] = first
        if last and (not stats['last_occurrence'] or last > stats['last_occurrence']):
            stats['last_occurrence'] = last


#: Colonnes scannées par subset. Chaque colonne est une liste d'autorités
#: séparées par ``|``; la colonne ``<champ>_ids`` correspondante porte leurs
#: ``o:id`` et sert de clé de jointure quand elle est présente (voir
#: :func:`make_authority_resolver`). À défaut, la comparaison se fait par
#: appartenance exacte au ``Titre`` après découpage, jamais par sous-chaîne.
FREQUENCY_SOURCE_FIELDS: Dict[str, List[str]] = {
    'articles': ['subject', 'spatial', 'author'],
    'publications': ['subject', 'spatial', 'author'],
    # ``subject``/``spatial`` ont longtemps manqué ici, alors que les colonnes
    # existent et sont peuplées (spatial sur 854 des 867 lignes, subject sur
    # 313) : les lieux et thèmes d'une référence ne comptaient nulle part.
    # 228 entrées d'index y gagnent 1 708 occurrences, et 227 d'entre elles
    # n'en tiraient aucune — « Extrémisme violent » et « Contre-terrorisme »
    # affichaient une fréquence de 0 alors que des références les portent en
    # sujet. Même classe de bug que les signatures côté IwacSearch.
    'references': ['subject', 'spatial', 'author', 'editor', 'publisher'],
    # ``creator``/``publisher`` plutôt que ``author``/``newspaper`` : c'est le
    # nom des colonnes du subset audiovisuel. ``publisher`` fait entrer les
    # chaînes YouTube (des foaf:Organization, donc des lignes d'index) dans
    # les agrégats, ce qui leur donne enfin une fréquence réelle.
    'audiovisual': ['subject', 'spatial', 'creator', 'publisher'],
}


def frequency_input_columns(config_name: str) -> List[str]:
    """Columns the frequency pass reads from one content subset."""
    fields = FREQUENCY_SOURCE_FIELDS[config_name]
    return ["o:id", *VISIBILITY_COLUMNS, "pub_date", "country",
            *fields, *(f"{f}_ids" for f in fields)]


def calculate_frequency_stats(
    articles_df: pd.DataFrame,
    publications_df: pd.DataFrame,
    references_df: pd.DataFrame,
    audiovisual_df: Optional[pd.DataFrame] = None,
    *,
    resolve: TermResolver = title_terms,
) -> Dict[str, Dict[str, Any]]:
    """Calcule fréquence / première-dernière occurrence / pays pour chaque
    autorité, en balayant les colonnes de ``FREQUENCY_SOURCE_FIELDS``.

    Les clés sont ce que renvoie ``resolve`` : des titres par défaut, des
    ``o:id`` d'index avec :func:`make_authority_resolver`.

    ``frequency`` est un nombre d'items : voir :func:`_accumulate_term_stats`
    pour la déduplication par ligne.

    Only public parent items contribute, and only through their public
    columns (see :func:`_public_row_restrictions`): every output is on the
    public allowlist, so a private item's date must not surface as an
    authority's ``first_occurrence``. A frame without the visibility columns
    fails closed."""
    term_stats = defaultdict(lambda: {
        'frequency': 0,
        'first_occurrence': None,
        'last_occurrence': None,
        'countries': set()
    })

    frames = {
        'articles': articles_df,
        'publications': publications_df,
        'references': references_df,
        'audiovisual': audiovisual_df,
    }
    sources = [
        (frames[name], fields, name)
        for name, fields in FREQUENCY_SOURCE_FIELDS.items()
        if frames[name] is not None
    ]
    for df, fields, name in sources:
        logger.info(f"Calculating frequency stats from {name} dataset...")
        if df.empty:
            continue
        missing = [c for c in VISIBILITY_COLUMNS if c not in df.columns]
        if missing:
            raise PublicationPolicyError(
                f"'{name}' lacks visibility metadata {missing}; refresh it from "
                "Omeka before computing public index aggregates"
            )
        excluded = 0
        for row in df.to_dict("records"):
            private = _public_row_restrictions(row)
            if private is None:
                excluded += 1
                continue
            _accumulate_term_stats(term_stats, row, fields, resolve, private)
        logger.info(
            "Excluded %d non-public of %d %s rows from the index aggregates",
            excluded, len(df), name,
        )

    # Convertir les sets en chaînes séparées par |
    result = {}
    for term, stats in term_stats.items():
        result[term] = {
            'frequency': stats['frequency'],
            'first_occurrence': stats['first_occurrence'] or '',
            'last_occurrence': stats['last_occurrence'] or '',
            'countries': "|".join(sorted(stats['countries'])) if stats['countries'] else ''
        }

    logger.info(f"Calculated frequency stats for {len(result)} unique terms")
    return result


async def load_reference_datasets(
    token: Optional[str], repo: str, *, console: Optional[Console] = None,
    revision_out: Optional[Dict[str, str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Load every mandatory input from one stable Hub revision.

    Frequency statistics are a corpus-wide derived layer.  A missing input is
    not equivalent to an empty corpus, so any load error aborts rather than
    overwriting good statistics with zeros.

    Only the columns the pass reads are fetched (column-pruned parquet reads):
    a few MB instead of every subset's full text and embeddings, which the old
    force-redownload of four complete configs cost on every index upload.

    Returns one frame per key of :data:`FREQUENCY_SOURCE_FIELDS`;
    ``revision_out["revision"]`` receives the revision they were read at.
    """
    before = get_repo_revision(repo, token=token)

    def load_one(config_name: str) -> pd.DataFrame:
        logger.info("Loading %s dataset from %s at %s...", config_name, repo, before)
        try:
            frame = load_hub_columns(
                repo,
                config_name,
                revision=before,
                columns=frequency_input_columns(config_name),
                token=token,
                console=console,
            )
        except Exception as exc:  # noqa: BLE001
            raise HubBaselineUnavailableError(
                f"Index enrichment requires '{config_name}', but it could not be "
                f"loaded from {repo} at {before}: {exc}"
            ) from exc
        missing = [c for c in ("o:id", *VISIBILITY_COLUMNS, *FREQUENCY_SOURCE_FIELDS[config_name])
                   if c not in frame.columns]
        if missing:
            raise HubBaselineUnavailableError(
                f"'{config_name}' at {before} lacks {missing}; refusing partial "
                "frequency statistics."
            )
        logger.info("Loaded %d %s rows", len(frame), config_name)
        return frame

    names = list(FREQUENCY_SOURCE_FIELDS)
    frames = await asyncio.gather(
        *(asyncio.to_thread(load_one, name) for name in names)
    )
    after = get_repo_revision(repo, token=token)
    if after != before:
        raise ConcurrentHubWriteError(
            f"{repo} changed from {before} to {after} while index inputs were loading; "
            "refusing mixed-revision frequency statistics."
        )
    if revision_out is not None:
        revision_out["revision"] = before
    return dict(zip(names, frames))


def report_unresolved_authorities(
    stats: Mapping[str, Mapping[str, Any]], index_ids: Set[str], console: Console,
    *, limit: int = 10,
) -> Dict[str, int]:
    """List linked authorities that no index row holds: ``{o:id: item count}``.

    Their occurrences are counted for nobody. The usual cause is an Omeka
    authority without a resource class, which no upload fetches (2,738 of them
    in December 2026); when it duplicates an indexed authority, that one's
    ``frequency`` is too low. Joining by title instead would merge homonyms
    ("A. B."), so the fix is on Omeka: give the record a class or merge it.
    """
    missing = {i: int(s["frequency"]) for i, s in stats.items() if i not in index_ids}
    if not missing:
        return missing
    ranked = sorted(missing.items(), key=lambda pair: (-pair[1], pair[0]))
    table = Table(
        title=f"{len(missing):,} linked authorities absent from the index "
              f"({sum(missing.values()):,} item links not counted)",
        box=box.SIMPLE,
    )
    table.add_column("Authority", style="yellow")
    table.add_column("Items", justify="right")
    for authority_id, count in ranked[:limit]:
        table.add_row(item_page_url(authority_id), f"{count:,}")
    if len(ranked) > limit:
        table.add_row(f"… {len(ranked) - limit:,} more", "")
    console.print(table)
    console.print(
        "[yellow]⚠[/yellow] Check their resource class on Omeka: a record without one "
        "is never fetched, and a duplicate lowers the frequency of the indexed record."
    )
    return missing


def attach_frequency_stats(
    new_df: pd.DataFrame, frames: Mapping[str, pd.DataFrame], console: Optional[Console] = None,
) -> pd.DataFrame:
    """Add ``frequency``/``first_occurrence``/``last_occurrence``/``countries``
    to the index rows, keyed by each row's ``o:id``."""
    title_to_ids: Dict[str, List[str]] = defaultdict(list)
    for index_id, titre in zip(new_df["o:id"].astype(str), new_df["Titre"].fillna("")):
        if titre:
            title_to_ids[titre].append(index_id)
    stats = calculate_frequency_stats(
        frames["articles"],
        frames["publications"],
        frames["references"],
        frames.get("audiovisual"),
        resolve=make_authority_resolver(title_to_ids),
    )
    ids = new_df["o:id"].astype(str)
    report_unresolved_authorities(stats, set(ids), console or Console())
    empty = {'frequency': 0, 'first_occurrence': '', 'last_occurrence': '', 'countries': ''}
    for column in ("frequency", "first_occurrence", "last_occurrence", "countries"):
        new_df[column] = [stats.get(i, empty)[column] for i in ids]
    return new_df


# ---------------------------------------------------------------------------
# Spec + entry point (shared pipeline in iwac_common.upload_runner)
# ---------------------------------------------------------------------------

async def _attach_frequency_stats(
    new_df: pd.DataFrame, api: OmekaApiClient, repo: str, token: Optional[str]
) -> pd.DataFrame:
    """post_map hook: enrich index rows with corpus-wide term frequency
    statistics (occurrences + first/last date + countries) computed from every
    content subset in FREQUENCY_SOURCE_FIELDS, joined on authority ``o:id``
    (title fallback, see :func:`make_authority_resolver`). Runs after mapping,
    before the Hub merge."""
    revision: Dict[str, str] = {}
    frames = await load_reference_datasets(token, repo, console=api.console, revision_out=revision)
    api.console.print("[blue]→[/blue] Attaching frequency statistics to index records...")
    new_df = attach_frequency_stats(new_df, frames, api.console)
    # The push must be parented on the revision the aggregates describe (#64):
    # a content write landing before the merge then conflicts, not ships stale.
    new_df.attrs[HUB_INPUT_REVISION_ATTR] = revision["revision"]
    return new_df


SPEC = UploadSpec(
    config_name="index",
    map_item=map_index_item,
    title="🗂️ IWAC Index Upload",
    cache_dir=".cache_omk_index",
    description="Publie l'index IWAC sur le Hub HF",
    post_map=_attach_frequency_stats,
)


if __name__ == "__main__":
    sys.exit(run_upload(SPEC))
