"""Shared Omeka → flat-record field helpers.

Shared by the seven upload scripts. Helpers used by a single subset
(``_get_resource_class``, ``split_doi_and_urls``, …) stay in its script.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Dict, List, Mapping, Optional, Tuple


logger = logging.getLogger(__name__)


def get_value(item: Dict[str, Any], field: str) -> str:
    """Extract a flat string value from an Omeka property.

    Falls back through ``display_title`` → ``@value`` → ``@id`` and
    pipe-joins lists. Returns ``""`` when the field is absent or null.
    """
    if field not in item or item[field] is None:
        return ""
    val = item[field]
    if isinstance(val, list):
        parts = [
            # ``or ""``: a key present with JSON null would otherwise become
            # the literal string "None".
            str(v.get("display_title") or v.get("@value") or v.get("@id") or "")
            for v in val
        ]
        return "|".join(filter(None, parts))
    if isinstance(val, dict):
        return str(
            val.get("display_title")
            or val.get("@value")
            or val.get("@id")
            or ""
        )
    return str(val)


def get_value_by_language(
    item: Dict[str, Any],
    field: str,
    language: str,
    *,
    untagged_matches: bool = False,
    fallback: bool = False,
) -> str:
    """Extract ONE ``@language``-tagged literal from an Omeka property.

    The language-aware counterpart to :func:`get_value`, which pipe-joins every
    value it finds. That join is wrong for a property carrying one literal per
    language — ``bibo:shortDescription`` since the summariser went bilingual —
    because it produces ``"résumé|summary"``, a single string whose two halves
    can only be recovered by splitting on a delimiter the prose is allowed to
    contain, in an order Omeka never promised to keep stable.

    Only the *first* match is returned; a second literal in the same language
    is a data error upstream, so it is logged rather than silently joined back
    into the shape this function exists to avoid.

    Args:
        language: the ``@language`` tag to select, e.g. ``"fr"``.
        untagged_matches: also accept values carrying **no** ``@language``.
            Set on the French slot: every summary written before the pipeline
            went bilingual is an untagged French literal, and without this they
            would all read as missing.
        fallback: if nothing matched, return the first value that has any
            ``@value`` at all. Right for a descriptive field of unpredictable
            language (``index``'s ``Description``); wrong for a per-language
            column, where it would file French prose under English.
    """
    if field not in item or item[field] is None:
        return ""
    val = item[field]
    if isinstance(val, dict):
        val = [val]
    if not isinstance(val, list):
        return str(val)

    matches = [
        v for v in val
        if isinstance(v, dict) and v.get("@value")
        and (v.get("@language") == language
             or (untagged_matches and not v.get("@language")))
    ]
    if matches:
        if len(matches) > 1:
            logger.warning(
                "Item %s has %d '%s' values for %s; keeping the first",
                item.get("o:id"), len(matches), language, field,
            )
        return str(matches[0].get("@value", ""))

    if fallback:
        for v in val:
            if isinstance(v, dict) and v.get("@value"):
                return str(v.get("@value", ""))
    return ""


def get_uri_value(item: Dict[str, Any], field: str) -> str:
    """Extract a URI property's ``@id``, pipe-joined for lists.

    The counterpart to :func:`get_value` for ``uri``-typed properties such as
    ``fabio:hasURL``. ``get_value`` would work by accident today — a URI value
    carries neither ``display_title`` nor ``@value``, so the fallback chain
    reaches ``@id`` last — but it would silently prefer a stray ``@value`` if
    one were ever entered, which for a link column means publishing a label
    where consumers expect a resolvable address.
    """
    if field not in item or item[field] is None:
        return ""
    val = item[field]
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        val = [val]
    if not isinstance(val, list):
        return ""
    uris = [
        str(v["@id"]) for v in val
        if isinstance(v, dict) and isinstance(v.get("@id"), str) and v["@id"]
    ]
    return "|".join(uris)


#: External authority schemes carried as URIs in ``dcterms:identifier``,
#: keyed by the flat column that holds their bare ids. A value is recognised by
#: its URI host, never by position or label; the last path segment must then
#: match the scheme's id syntax (``https://www.wikidata.org/wiki/Q123`` →
#: ``Q123``, ``https://orcid.org/0000-0002-1825-0097`` → the ORCID iD,
#: ``https://openalex.org/W123`` → ``W123``).
EXTERNAL_ID_SCHEMES: Dict[str, Tuple[frozenset, "re.Pattern[str]"]] = {
    "wikidata": (
        frozenset({"www.wikidata.org", "wikidata.org", "m.wikidata.org"}),
        re.compile(r"^Q[1-9]\d*$"),
    ),
    "orcid": (
        frozenset({"orcid.org", "www.orcid.org"}),
        re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$"),
    ),
    "openalex": (
        frozenset({"openalex.org", "www.openalex.org", "api.openalex.org"}),
        # W works, A authors, I institutions, S sources, …
        re.compile(r"^[A-Z]\d+$"),
    ),
}


def _identifier_text(value: Dict[str, Any]) -> str:
    """The URI of one identifier value: ``@id`` for a URI value, else an
    ``@value`` literal that happens to be written as a URL."""
    uri = value.get("@id")
    if isinstance(uri, str) and uri.strip():
        return uri.strip()
    literal = value.get("@value")
    if isinstance(literal, str) and literal.strip().lower().startswith(("http://", "https://")):
        return literal.strip()
    return ""


def classify_external_id(uri: str) -> Optional[Tuple[str, Optional[str]]]:
    """``(scheme, bare id)`` for a URI on a known authority host, else ``None``.

    The id is ``None`` when the host is known but the path does not hold a
    valid id (a Wikidata ``Special:`` page, a truncated ORCID): the value is
    the scheme's but cannot be exported.
    """
    from urllib.parse import urlparse

    try:
        parsed = urlparse(uri)
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    for scheme, (hosts, pattern) in EXTERNAL_ID_SCHEMES.items():
        if host in hosts:
            segments = [s for s in parsed.path.split("/") if s]
            candidate = segments[-1].upper() if segments else ""
            return scheme, (candidate if pattern.match(candidate) else None)
    return None


def get_external_ids(
    item: Dict[str, Any],
    schemes: Tuple[str, ...] = tuple(EXTERNAL_ID_SCHEMES),
    field: str = "dcterms:identifier",
) -> Dict[str, str]:
    """``{column: "id1|id2"}`` of the external authority ids in ``field``.

    One key per requested scheme, ``""`` when the item has none. Several ids of
    one scheme are kept in source order without duplicates (OpenAlex splits
    some persons across several author ids). A URI on a known host whose path
    holds no valid id is logged and skipped rather than exported verbatim.
    """
    found: Dict[str, List[str]] = {scheme: [] for scheme in schemes}
    for value in _values(item, field):
        uri = _identifier_text(value)
        if not uri:
            continue
        classified = classify_external_id(uri)
        if classified is None or classified[0] not in found:
            continue
        scheme, bare = classified
        if bare is None:
            logger.warning(
                "Item %s: %s URI %r in %s holds no valid id; skipped",
                item.get("o:id"), scheme, uri, field,
            )
            continue
        if bare not in found[scheme]:
            found[scheme].append(bare)
    return {scheme: "|".join(ids) for scheme, ids in found.items()}


#: The collection's own record identifier, one per record of the seven
#: exported classes, kept in ``dcterms:identifier`` beside any Wikidata /
#: ORCID / OpenAlex URIs. Since IWAC-SEO 1.9.0 it is also the last segment of
#: the record's public page (``/afrique_ouest/item/iwac-article-0000123``).
IWAC_IDENTIFIER_RE = re.compile(
    r"^iwac-(article|issue|video|document|image|reference|index)-[0-9]{7}$"
)


def get_iwac_identifier(
    item: Dict[str, Any],
    field: str = "dcterms:identifier",
    *,
    public_only: bool = False,
) -> str:
    """The item's ``iwac-<kind>-NNNNNNN`` literal, or ``""``.

    Selected by pattern, never by position: authority and reference records
    carry external URIs on the same property, in no guaranteed order. With
    ``public_only`` a value without explicit ``is_public: true`` is skipped,
    so a caller that publishes the result (the ``iwac_url`` column, which is
    not masked by the projection) never exposes a restricted identifier.
    A second matching literal is a data error upstream: the first is kept and
    the duplicate logged.
    """
    found = ""
    for value in _values(item, field):
        literal = value.get("@value")
        if not isinstance(literal, str):
            continue
        literal = literal.strip()
        if not IWAC_IDENTIFIER_RE.match(literal):
            continue
        if public_only and value.get("is_public") is not True:
            continue
        if found and literal != found:
            logger.warning(
                "Item %s: several IWAC identifiers in %s (%r, %r); keeping the first",
                item.get("o:id"), field, found, literal,
            )
            continue
        found = found or literal
    return found


def get_rights_label(item: Dict[str, Any], field: str = "dcterms:rights") -> str:
    """Rights statements are plain ``uri`` values with a human ``o:label``
    beside the ``@id``; prefer the label, fall back to the URI, then to
    ``@value``. Omeka does not fill the label in, so a record saved without
    one exports its URI."""
    if field not in item or item[field] is None:
        return ""
    val = item[field]
    if isinstance(val, dict):
        val = [val]
    if not isinstance(val, list):
        return ""
    parts = [
        str(v.get("o:label") or v.get("@id") or v.get("@value") or "")
        for v in val if isinstance(v, dict)
    ]
    return "|".join(filter(None, parts))


def get_rights_columns(item: Dict[str, Any]) -> Dict[str, str]:
    """The rights columns every content subset carries, in card order.

    ``rights_uri`` is the value to filter on, ``rights`` its label, and
    ``license_uri`` the Creative Commons licence a few records declare. Only
    http(s) targets count: a free-text statement stays in ``rights`` alone.
    """
    def uris(field: str) -> str:
        raw = item.get(field) or []
        targets = (str(v.get("@id") or "") for v in
                   (raw if isinstance(raw, list) else [raw]) if isinstance(v, dict))
        return "|".join(t for t in targets if t.startswith(("https://", "http://")))

    return {
        "rights": get_rights_label(item),
        "rights_uri": uris("dcterms:rights"),
        "license_uri": uris("dcterms:license"),
    }


def is_content_public(item: Dict[str, Any], field: str = "bibo:content") -> bool:
    """True iff ``field``'s full text is publicly visible on Omeka.

    Omeka value dicts carry a per-value ``is_public`` flag; the
    authenticated API returns private values too (with the flag False). We
    treat the text as public only when there is non-empty text **and every**
    non-empty value is public — a mixed item (some values private) is
    treated as private, the safe direction, so the private text never leaks
    into the public HF projection. Cross-checked against the anonymous API:
    public-flagged items return their text anonymously, private-flagged
    ones return nothing.

    Consumed by ``post-processing/publish_public.py`` (via the
    ``OCR_is_public`` column) to keep public full text public while
    stripping private full text.
    """
    if item.get("o:is_public") is not True:
        return False
    val = item.get(field)
    if not val:
        return False
    if isinstance(val, dict):
        val = [val]
    if not isinstance(val, list):
        return False
    text_vals = [
        v for v in val
        if isinstance(v, dict) and str(v.get("@value") or v.get("display_title") or "").strip()
    ]
    return bool(text_vals) and all(v.get("is_public") is True for v in text_vals)


def get_annotation_titles(item: Dict[str, Any], field: str, annotation: str) -> str:
    """Display titles of the ``annotation`` links on the values of ``field``.

    Pipe-joined, without repeats. Only links Omeka marks public are read:
    ``private_fields`` is decided by the annotated value's own flag, so a
    private annotation on a public value would otherwise pass unnoticed.
    """
    titles = [
        link["display_title"]
        for value in _values(item, field)
        for link in _values(value.get("@annotation") or {}, annotation)
        if link.get("is_public") is True and link.get("display_title")
    ]
    return "|".join(dict.fromkeys(titles))


def visibility_metadata(item: Dict[str, Any], config_name: str) -> Dict[str, Any]:
    """Carry source rights into the flat record without dropping private data.

    Omeka's authenticated response includes values hidden from anonymous
    readers. A joined column is restricted if any populated source value is
    not explicitly public. This applies to prose, labels, IDs, coordinates,
    dates and live annotation properties, not just OCR.
    """
    from .schema import SOURCE_FIELD_COLUMNS, SOURCE_PRIVACY_COLUMNS
    from .sentiment_panel import DIMENSION_FIELDS, active_models

    mapping = dict(SOURCE_FIELD_COLUMNS)
    if config_name in ("articles", "publications", "audiovisual"):
        mapping["dcterms:publisher"] += ("country",)
    if config_name == "audiovisual":
        mapping["dcterms:spatial"] += ("country",)
        mapping["fabio:hasURL"] += ("source_type",)
    if config_name == "articles":
        for model in active_models():
            for suffix, omeka_suffix in DIMENSION_FIELDS:
                mapping[model.omeka_property(omeka_suffix)] = (model.column(suffix),)

    # The subset's own source columns (schema), never the publication
    # allowlist: a privacy flag must not depend on what gets published.
    present = set(SOURCE_PRIVACY_COLUMNS[config_name])
    if config_name == "articles":
        present.update(model.column(suffix) for model in active_models()
                       for suffix, _ in DIMENSION_FIELDS)
    private = set()
    for source, columns in mapping.items():
        raw = item.get(source)
        if not raw:
            continue
        values = raw if isinstance(raw, list) else [raw]
        populated = [v for v in values if not isinstance(v, dict) or any(
            v.get(key) not in (None, "")
            for key in ("@value", "display_title", "@id", "value_resource_id")
        )]
        if any(not isinstance(v, dict) or v.get("is_public") is not True
               for v in populated):
            private.update(set(columns) & present)
    # External ids are routed value by value: a private ORCID restricts the
    # ``orcid`` column only, not a public Wikidata id beside it. (``identifier``
    # itself keeps the property-level rule above.)
    for value in _values(item, "dcterms:identifier"):
        classified = classify_external_id(_identifier_text(value))
        if (classified and classified[0] in present
                and value.get("is_public") is not True):
            private.add(classified[0])
    if item.get("_iwac_private_media"):
        private.update({"PDF", "image_url", "thumbnail", "iiif_manifest"} & present)
    return {
        "item_is_public": item.get("o:is_public") is True,
        "private_fields": sorted(private),
    }


def _values(item: Dict[str, Any], field: str) -> List[Dict[str, Any]]:
    """The property's value dicts, whatever shape Omeka returned."""
    val = item.get(field)
    if isinstance(val, dict):
        return [val]
    if isinstance(val, list):
        return [v for v in val if isinstance(v, dict)]
    return []


def get_display_titles(item: Dict[str, Any], field: str) -> str:
    """Pipe-joined ``display_title`` of a property's linked resources.

    Unlike :func:`get_value`, literal values are ignored. This replaces three
    diverging local copies (index, audiovisual, images); one of them wrote the
    string ``"None"`` for a null title, another crashed on a non-dict value.
    """
    return "|".join(
        str(v["display_title"]) for v in _values(item, field) if v.get("display_title")
    )


def get_literal_values(item: Dict[str, Any], field: str) -> str:
    """Pipe-joined ``@value`` literals of a property (linked values ignored)."""
    return "|".join(
        str(v["@value"]) for v in _values(item, field)
        if v.get("@value") not in (None, "")
    )


def get_resource_ids(item: Dict[str, Any], field: str) -> str:
    """Pipe-joined Omeka ids (``value_resource_id``) of a property's linked items.

    The companion to the label columns (``subject``, ``spatial``, ``author``…),
    which carry only display titles. Joining a label column to ``index.Titre``
    merges homonyms, misses a renamed authority until every content subset is
    re-uploaded, and cannot tell a linked authority from a free-text literal;
    joining these ids to ``index.o:id`` does none of that. Literals have no id
    and are skipped, so the list is not positionally aligned with the labels.
    """
    ids = []
    for v in _values(item, field):
        rid = v.get("value_resource_id")
        if rid is None or rid == "":
            continue
        ids.append(str(rid))
    return "|".join(dict.fromkeys(ids))


# ISO 639-1 codes of the ``dcterms:language`` authority labels, as Omeka's
# ``@language`` tags write them. A label missing here simply finds no
# matching tag, and the abstract falls back to the untagged rule below.
LANGUAGE_CODES: Dict[str, str] = {
    "Français": "fr", "Anglais": "en", "Allemand": "de", "Italien": "it",
    "Espagnol": "es", "Portugais": "pt", "Slovène": "sl", "Arabe": "ar",
    "Néerlandais": "nl",
}


def item_language_code(item: Dict[str, Any]) -> str:
    """ISO 639-1 code of an item's first ``dcterms:language`` with a known code."""
    for label in get_value(item, "dcterms:language").split("|"):
        code = LANGUAGE_CODES.get(label.strip())
        if code:
            return code
    return ""


def split_by_language(
    item: Dict[str, Any], field: str, language: str = "en", *, primary: str = ""
) -> Tuple[str, str]:
    """``(primary, <language>)`` literals of a property that may be bilingual.

    For free-text fields whose values arrive as one literal per language
    (``dcterms:abstract`` on references: a French abstract and its English
    translation, which :func:`get_value` pipe-joined into one string):

    - the second element is the first value tagged ``language``;
    - the first element is the first value tagged ``primary`` (the item's own
      language) when one exists; otherwise every value not tagged
      ``language``, pipe-joined exactly as before (untagged values stay there:
      their language is unknown, and splitting them would be a guess), or —
      when ``language`` is the only language present — that same value, so
      the primary column never loses an abstract that happens to be English-only.
    """
    literals = [
        (str(v["@value"]), str(v.get("@language") or "").lower())
        for v in _values(item, field) if v.get("@value") not in (None, "")
    ]
    wanted = language.lower()
    tagged = [text for text, lang in literals if lang == wanted]
    others = [text for text, lang in literals if lang != wanted]
    secondary = tagged[0] if tagged else ""
    if len(tagged) > 1:
        logger.warning(
            "Item %s has %d '%s' values for %s; keeping the first",
            item.get("o:id"), len(tagged), language, field,
        )
    own = [text for text, lang in literals if primary and lang == primary.lower()]
    if own:
        return own[0], secondary
    primary_text = "|".join(others) if others else secondary
    return primary_text, secondary


def countries_from_item_sets(
    item: Dict[str, Any], mapping: Mapping[int, str], *, first_only: bool = True
) -> str:
    """Country label(s) from an item's membership in country-specific item sets.

    ``first_only`` returns the first match (subsets where an item belongs to one
    country collection); otherwise every match, pipe-joined in item-set order.
    """
    countries: List[str] = []
    for item_set in item.get("o:item_set") or []:
        if not isinstance(item_set, dict):
            continue
        country = mapping.get(item_set.get("o:id"))
        if country and country not in countries:
            countries.append(country)
            if first_only:
                break
    return "|".join(countries)


_ISO_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")


def _iso_date(text: str) -> Optional[Tuple[int, Optional[int], Optional[int]]]:
    match = _ISO_DATE_RE.match(text.strip())
    if not match:
        return None
    year = int(match.group(1))
    month = int(match.group(2)) if match.group(2) else None
    day = int(match.group(3)) if match.group(3) else None
    try:
        # Validate the actual Gregorian calendar, including leap years and
        # year zero. Missing components use the first valid day solely for
        # validation; returned precision remains unchanged.
        date(year, month if month is not None else 1, day if day is not None else 1)
    except ValueError:
        return None
    return year, month, day


def parse_pub_date(value: Any) -> Tuple[Optional[int], str]:
    """``(pub_year, pub_date_precision)`` for a raw ``dcterms:date`` string.

    ``pub_date`` stays verbatim; these are its analysable companions, because
    the collection mixes ``YYYY-MM-DD``, ``YYYY-MM``, bare years and
    ``YYYY-MM/YYYY-MM`` ranges, which neither sort nor bin reliably as text.

    Precision is one of ``day``, ``month``, ``year``, ``range`` (the year is
    the range's start), ``other`` (a value this parser does not recognise —
    no year is guessed) or ``""`` (no date).
    """
    text = str(value or "").strip()
    if not text:
        return None, ""
    parts = text.split("/")
    if len(parts) == 2:
        start, end = _iso_date(parts[0]), _iso_date(parts[1])
        if start and end:
            return start[0], "range"
        return None, "other"
    parsed = _iso_date(text)
    if parsed is None:
        return None, "other"
    year, month, day = parsed
    return year, ("day" if day else "month" if month else "year")


def parse_coordinates(value: Any) -> Tuple[Optional[float], Optional[float]]:
    """``(latitude, longitude)`` from a ``"lat, lng"`` string, else ``(None, None)``.

    ``curation:coordinates`` is stored as one string; several values, a
    malformed pair or an out-of-range coordinate yield nulls rather than a
    guess.
    """
    text = str(value or "").strip()
    if not text or "|" in text:
        return None, None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        return None, None
    try:
        lat, lng = float(parts[0]), float(parts[1])
    except ValueError:
        return None, None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None, None
    return lat, lng


def to_int_or_none(value: Any) -> Optional[int]:
    """Best-effort int conversion. Returns ``None`` for empty / unparseable input."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return int(stripped)
        except (ValueError, TypeError):
            return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def extract_added_date(item: Dict[str, Any]) -> str:
    """Extract the ISO date (``YYYY-MM-DD``) from an item's ``o:created``.

    Returns ``""`` when the field is missing or unparseable. A warning is
    logged for malformed values.
    """
    if "o:created" not in item or not isinstance(item["o:created"], dict):
        return ""
    created_value = item["o:created"].get("@value", "")
    if not created_value:
        return ""
    try:
        return created_value.split("T")[0]
    except Exception:
        logger.warning(
            "Could not parse added date '%s' for item %s",
            created_value,
            item.get("o:id"),
        )
        return ""


__all__ = [
    "get_value",
    "get_display_titles",
    "get_literal_values",
    "get_resource_ids",
    "item_language_code",
    "LANGUAGE_CODES",
    "split_by_language",
    "countries_from_item_sets",
    "parse_pub_date",
    "parse_coordinates",
    "get_value_by_language",
    "get_uri_value",
    "EXTERNAL_ID_SCHEMES",
    "classify_external_id",
    "get_external_ids",
    "get_rights_label",
    "get_rights_columns",
    "is_content_public",
    "visibility_metadata",
    "to_int_or_none",
    "extract_added_date",
]
