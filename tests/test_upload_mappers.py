"""All seven upload mappers on one synthetic item: shared helpers, new
analysable columns, and the public allowlist contract. No network."""

from __future__ import annotations

import asyncio
import importlib

import pytest

from iwac_common import omeka_client
from iwac_common.field_mappers import (
    countries_from_item_sets,
    get_display_titles,
    get_literal_values,
    get_resource_ids,
    parse_coordinates,
    parse_pub_date,
    item_language_code,
    split_by_language,
)
from iwac_common.repos import load_public_columns
from iwac_pipeline.cli import UPLOAD_MODULES

ITEM = {
    "o:is_public": True,
    "o:id": 501,
    "o:title": "Un titre",
    "o:created": {"@value": "2024-03-14T10:00:00+00:00"},
    "o:resource_class": {"o:id": 36},
    "o:item_set": [{"o:id": 2192}, {"o:id": 23452}, {"o:id": 2193}, {"o:id": 2225}],
    "dcterms:identifier": [
        {"@value": "iwac-x-0000001"},
        {"type": "uri", "@id": "https://www.wikidata.org/wiki/Q58165678",
         "o:label": "Q58165678", "is_public": True},
        {"type": "uri", "@id": "https://orcid.org/0000-0003-0959-2092",
         "o:label": "0000-0003-0959-2092", "is_public": True},
        {"type": "uri", "@id": "https://openalex.org/A5000010243", "is_public": True},
        {"type": "uri", "@id": "https://openalex.org/A5038145957", "is_public": True},
    ],
    "dcterms:title": [{"@value": "Un titre"}],
    "dcterms:creator": [
        {"display_title": "Auteur A", "value_resource_id": 11},
        {"@value": "Auteur libre"},
    ],
    "dcterms:publisher": [{"display_title": "Sidwaya", "value_resource_id": 12}],
    "dcterms:date": [{"@value": "1998-06-14"}],
    "dcterms:subject": [
        {"display_title": "Ramadan", "value_resource_id": 21},
        {"display_title": "Tabaski", "value_resource_id": 22},
    ],
    "dcterms:spatial": [{"display_title": "Ouagadougou", "value_resource_id": 31}],
    "dcterms:language": [{"display_title": "Français"}],
    "dcterms:abstract": [
        {"@value": "Résumé.", "@language": "fr"},
        {"@value": "Summary.", "@language": "en"},
    ],
    "bibo:authorList": [{"display_title": "Auteur A", "value_resource_id": 11}],
    "bibo:editorList": [{"display_title": "Éditeur", "value_resource_id": 13}],
    "bibo:numPages": [{"@value": "iv, 250"}],
    "curation:coordinates": [{"@value": "12.37, -1.52"}],
    "bibo:content": [{"@value": "Le texte intégral de l'article.", "is_public": True}],
    "fabio:hasURL": [{"@id": "https://example.org/a"}],
}

SCRIPT_TO_SUBSET = dict(UPLOAD_MODULES)


class _Api:
    def _secrets(self):
        return ()


@pytest.fixture
def mapped(monkeypatch):
    monkeypatch.setenv("OMEKA_BASE_URL", "https://staging.example/api")
    monkeypatch.delenv("IWAC_PUBLIC_BASE_URL", raising=False)

    async def no_session():
        return None

    monkeypatch.setattr(omeka_client.conn_manager, "get", no_session)

    def run(subset):
        module = importlib.import_module(SCRIPT_TO_SUBSET[subset])

        async def no_thumbnail(*args, **kwargs):
            return ""

        monkeypatch.setattr(omeka_client, "fetch_iiif_thumbnail_url", no_thumbnail)
        monkeypatch.setattr(module, "fetch_iiif_thumbnail_url", no_thumbnail, raising=False)
        return asyncio.run(module.SPEC.map_item(dict(ITEM), _Api()))

    return run


@pytest.mark.parametrize("subset", list(UPLOAD_MODULES))
def test_every_source_mapped_column_is_in_the_privacy_registry(mapped, subset):
    """A mapped column a private Omeka value can restrict must be in the
    subset's SOURCE_PRIVACY_COLUMNS, or its flag would be dropped (issue #36)."""
    from iwac_common.schema import (
        EXTERNAL_ID_COLUMNS, SOURCE_FIELD_COLUMNS, SOURCE_PRIVACY_COLUMNS,
    )

    source_columns = set().union(*SOURCE_FIELD_COLUMNS.values()) | {
        "PDF", "image_url", "thumbnail", "iiif_manifest"} | set().union(
        *EXTERNAL_ID_COLUMNS.values())
    # country comes from a source property only here (elsewhere: item sets).
    if subset in ("articles", "publications", "audiovisual"):
        source_columns.add("country")
    if subset == "audiovisual":
        source_columns.add("source_type")
    row = mapped(subset)
    assert (set(row) & source_columns) <= SOURCE_PRIVACY_COLUMNS[subset]


@pytest.mark.parametrize("subset", list(UPLOAD_MODULES))
def test_every_mapped_column_is_publicly_allowlisted(mapped, subset):
    row = mapped(subset)
    assert set(row) <= load_public_columns()[subset]


@pytest.mark.parametrize("subset", ["articles", "publications", "documents", "images", "audiovisual"])
def test_primary_media_failure_preserves_all_dependent_pointers(mapped, monkeypatch, subset):
    monkeypatch.setitem(ITEM, "o:primary_media", {"@id": "https://example.test/api/media/1"})
    omeka_client.media_stats.reset()
    mapped(subset)  # _Api intentionally cannot retrieve primary media.
    pointer = "image_url" if subset == "images" else "PDF"
    assert omeka_client.media_stats.failed_fields_by_item["501"] == {
        pointer, "thumbnail", "iiif_manifest",
    }


def test_index_private_primary_media_hides_thumbnail_even_with_warm_cache(monkeypatch):
    module = importlib.import_module(SCRIPT_TO_SUBSET["index"])
    item = {**ITEM, "o:primary_media": {"@id": "https://example.test/api/media/77"}}

    class _Cache:
        async def get(self, key):
            return {"thumbnail": "https://islam.zmo.de/files/cached.jpg"}

        async def set(self, key, value):
            pass

    class _PrivateMediaApi(_Api):
        cache = _Cache()

        async def fetch_media_data(self, media_id):
            return {"o:id": 77, "o:is_public": False, "o:original_url": "https://example.test/m.jpg"}

    omeka_client.media_stats.reset()
    row = asyncio.run(module.map_index_item(item, _PrivateMediaApi()))
    assert row["thumbnail"] == ""
    assert "thumbnail" in row["private_fields"]


def test_index_primary_media_failure_records_thumbnail_guard(monkeypatch):
    module = importlib.import_module(SCRIPT_TO_SUBSET["index"])
    item = {**ITEM, "o:primary_media": {"@id": "https://example.test/api/media/77"}}
    iiif_called = []

    async def _unexpected_iiif(*args, **kwargs):
        iiif_called.append(True)
        return "https://islam.zmo.de/files/cached.jpg"

    monkeypatch.setattr(module, "fetch_iiif_thumbnail_url", _unexpected_iiif)
    omeka_client.media_stats.reset()
    row = asyncio.run(module.map_index_item(item, _Api()))
    assert row["thumbnail"] == ""
    assert omeka_client.media_stats.failed_fields_by_item["501"] == {"thumbnail"}
    assert iiif_called == []


@pytest.mark.parametrize("subset", list(UPLOAD_MODULES))
def test_item_urls_follow_the_configured_host(mapped, subset):
    # The fixture's "iwac-x-0000001" is not a real IWAC identifier, so the
    # page falls back to the numeric id, still without the retired ``/s/``.
    assert mapped(subset)["iwac_url"] == (
        "https://staging.example/afrique_ouest/item/501"
    )


@pytest.mark.parametrize("subset", list(UPLOAD_MODULES))
def test_item_urls_use_the_public_iwac_identifier(mapped, monkeypatch, subset):
    """IWAC-SEO 1.9.0 (IWAC-SEO#8): ``/afrique_ouest/item/<iwac identifier>``,
    the identifier picked by pattern from among the external URIs."""
    identifiers = [
        {"type": "uri", "@id": "https://www.wikidata.org/wiki/Q58165678", "is_public": True},
        {"type": "literal", "@value": "iwac-index-0000607", "is_public": True},
    ]
    monkeypatch.setitem(ITEM, "dcterms:identifier", identifiers)
    assert mapped(subset)["iwac_url"] == (
        "https://staging.example/afrique_ouest/item/iwac-index-0000607"
    )


@pytest.mark.parametrize("subset", list(UPLOAD_MODULES))
def test_a_restricted_identifier_never_reaches_the_item_url(mapped, monkeypatch, subset):
    # iwac_url is never in private_fields, so it must not carry a private value.
    monkeypatch.setitem(ITEM, "dcterms:identifier", [
        {"type": "literal", "@value": "iwac-article-0000123", "is_public": False},
    ])
    assert mapped(subset)["iwac_url"] == "https://staging.example/afrique_ouest/item/501"


@pytest.mark.parametrize(
    "subset, expected",
    [
        ("articles", {"author_ids": "11", "newspaper_ids": "12",
                      "subject_ids": "21|22", "spatial_ids": "31"}),
        ("publications", {"author_ids": "11", "newspaper_ids": "12"}),
        ("documents", {"author_ids": "11", "subject_ids": "21|22"}),
        ("references", {"author_ids": "11", "editor_ids": "13",
                        "publisher_ids": "12", "spatial_ids": "31"}),
        ("audiovisual", {"creator_ids": "11", "publisher_ids": "12"}),
        ("images", {"creator_ids": "11", "subject_ids": "21|22"}),
    ],
)
def test_authority_ids_sit_beside_the_labels(mapped, subset, expected):
    row = mapped(subset)
    for column, value in expected.items():
        assert row[column] == value


@pytest.mark.parametrize("subset", [s for s in UPLOAD_MODULES if s != "index"])
def test_publication_year_and_precision(mapped, subset):
    row = mapped(subset)
    assert (row["pub_year"], row["pub_date_precision"]) == (1998, "day")


def test_references_abstract_is_split_by_language(mapped):
    row = mapped("references")
    assert (row["abstract"], row["abstract_en"]) == ("Résumé.", "Summary.")
    # Bibliographic numbers keep their verbatim form ("iv, 250" was blanked).
    assert row["nb_pages"] == "iv, 250"
    assert row["country"] == "Benin|Nigeria"
    assert row["URL"] == "https://example.org/a"


@pytest.mark.parametrize(
    "subset, expected",
    [
        # References take no ORCID column: works have none.
        ("references", {"wikidata": "Q58165678",
                        "openalex": "A5000010243|A5038145957"}),
        ("index", {"wikidata": "Q58165678", "orcid": "0000-0003-0959-2092",
                   "openalex": "A5000010243|A5038145957"}),
    ],
)
def test_external_ids_are_exported_beside_the_identifier(mapped, subset, expected):
    row = mapped(subset)
    assert {k: row[k] for k in expected} == expected
    if subset == "references":
        assert "orcid" not in row
    # The existing column is unchanged: no URI reaches it (references keep
    # only an ``iwac-reference`` literal, which the fixture lacks).
    assert row["identifier"] == ("" if subset == "references" else "iwac-x-0000001")


@pytest.mark.parametrize("subset", ["articles", "publications", "documents",
                                    "audiovisual", "images"])
def test_content_subsets_take_no_external_id_columns(mapped, subset):
    assert not {"wikidata", "orcid", "openalex"} & set(mapped(subset))


def test_country_item_sets_come_from_the_registry(mapped):
    assert mapped("documents")["country"] == "Benin"
    assert mapped("images")["country"] == "Benin"


@pytest.mark.parametrize("subset", ["images", "index"])
def test_coordinates_are_parsed(mapped, subset):
    row = mapped(subset)
    assert (row["latitude"], row["longitude"]) == (12.37, -1.52)


class TestHelpers:
    def test_resource_ids_skip_literals_and_duplicates(self):
        item = {"f": [{"value_resource_id": 5}, {"@value": "x"}, {"value_resource_id": 5}]}
        assert get_resource_ids(item, "f") == "5"

    def test_display_titles_ignore_literals_and_null_titles(self):
        item = {"f": [{"display_title": "A"}, {"display_title": None}, {"@value": "x"}, "junk"]}
        assert get_display_titles(item, "f") == "A"

    def test_literal_values(self):
        item = {"f": {"@value": "PT45M"}}
        assert get_literal_values(item, "f") == "PT45M"

    @pytest.mark.parametrize(
        "values, expected",
        [
            ([("Résumé", "fr"), ("Summary", "en")], ("Résumé", "Summary")),
            ([("Summary", "en")], ("Summary", "Summary")),
            ([("Un", None), ("Deux", None)], ("Un|Deux", "")),
            ([], ("", "")),
        ],
    )
    def test_split_by_language(self, values, expected):
        item = {"f": [
            {"@value": text, **({"@language": lang} if lang else {})}
            for text, lang in values
        ]}
        assert split_by_language(item, "f", "en") == expected

    @pytest.mark.parametrize(
        "values, primary, expected",
        [
            # An English item takes its English abstract, not the French one.
            ([("Résumé", "fr"), ("Summary", "en")], "en", ("Summary", "Summary")),
            ([("Résumé", "fr"), ("Summary", "en")], "fr", ("Résumé", "Summary")),
            ([("Povzetek", "sl"), ("Summary", "en")], "sl", ("Povzetek", "Summary")),
            ([("Zusammenfassung", "de"), ("Summary", "en"), ("Résumé", "fr")], "de",
             ("Zusammenfassung", "Summary")),
            # No abstract in the item's language: the untagged rule applies.
            ([("Un", None), ("Summary", "en")], "fr", ("Un", "Summary")),
            ([("Résumé", "fr"), ("Summary", "en")], "", ("Résumé", "Summary")),
        ],
    )
    def test_split_by_language_prefers_the_item_language(self, values, primary, expected):
        item = {"f": [
            {"@value": text, **({"@language": lang} if lang else {})}
            for text, lang in values
        ]}
        assert split_by_language(item, "f", "en", primary=primary) == expected

    @pytest.mark.parametrize(
        "labels, expected",
        [(["Anglais"], "en"), (["Anglais", "Français"], "en"),
         (["Inconnue", "Allemand"], "de"), ([], "")],
    )
    def test_item_language_code(self, labels, expected):
        item = {"dcterms:language": [{"display_title": label} for label in labels]}
        assert item_language_code(item) == expected

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("1998-06-14", (1998, "day")),
            ("1998-06", (1998, "month")),
            ("1998", (1998, "year")),
            ("1981-04/1981-06", (1981, "range")),
            ("1998-13", (None, "other")),
            ("s.d.", (None, "other")),
            ("", (None, "")),
            (None, (None, "")),
        ],
    )
    def test_parse_pub_date(self, raw, expected):
        assert parse_pub_date(raw) == expected

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("12.37, -1.52", (12.37, -1.52)),
            ("12.37,-1.52", (12.37, -1.52)),
            ("95, 10", (None, None)),
            ("1, 2|3, 4", (None, None)),
            ("abc", (None, None)),
            ("", (None, None)),
        ],
    )
    def test_parse_coordinates(self, raw, expected):
        assert parse_coordinates(raw) == expected

    def test_country_item_sets(self):
        item = {"o:item_set": [{"o:id": 1}, {"o:id": 2}, {"o:id": 1}]}
        mapping = {1: "Benin", 2: "Togo"}
        assert countries_from_item_sets(item, mapping) == "Benin"
        assert countries_from_item_sets(item, mapping, first_only=False) == "Benin|Togo"

    def test_public_base_url_precedence(self, monkeypatch):
        monkeypatch.setenv("OMEKA_BASE_URL", "https://a.example/api/")
        monkeypatch.delenv("IWAC_PUBLIC_BASE_URL", raising=False)
        assert omeka_client.public_base_url() == "https://a.example"
        monkeypatch.setenv("IWAC_PUBLIC_BASE_URL", "https://b.example/")
        assert omeka_client.iiif_manifest_url(7) == "https://b.example/iiif/3/7/manifest"
        monkeypatch.delenv("IWAC_PUBLIC_BASE_URL")
        monkeypatch.delenv("OMEKA_BASE_URL")
        assert omeka_client.item_page_url(7) == (
            "https://islam.zmo.de/afrique_ouest/item/7"
        )

    @pytest.mark.parametrize(
        "identifier, slug",
        [
            ("iwac-article-0000123", "iwac-article-0000123"),
            (" iwac-collection-0000001 ", "7"),  # item sets are not items
            ("iwac-article-123", "7"),
            ("iwac-x-0000001", "7"),
            ("https://www.wikidata.org/wiki/Q1", "7"),
            ("", "7"),
            (None, "7"),
        ],
    )
    def test_item_page_url_takes_only_a_valid_iwac_identifier(
        self, monkeypatch, identifier, slug,
    ):
        monkeypatch.delenv("IWAC_PUBLIC_BASE_URL", raising=False)
        monkeypatch.delenv("OMEKA_BASE_URL", raising=False)
        assert omeka_client.item_page_url(7, identifier) == (
            f"https://islam.zmo.de/afrique_ouest/item/{slug}"
        )

    def test_get_iwac_identifier_selects_by_pattern_not_position(self):
        from iwac_common.field_mappers import get_iwac_identifier

        item = {"o:id": 9, "dcterms:identifier": [
            {"type": "uri", "@id": "https://orcid.org/0000-0003-0959-2092", "is_public": True},
            {"@value": "Q58165678", "is_public": True},
            {"@value": " iwac-reference-0000042 ", "is_public": False},
        ]}
        assert get_iwac_identifier(item) == "iwac-reference-0000042"
        assert get_iwac_identifier(item, public_only=True) == ""
        assert get_iwac_identifier({"o:id": 1}) == ""


def test_unmapped_outlets_are_reported(capsys):
    import pandas as pd

    from iwac_common.upload_runner import report_unmapped_values

    df = pd.DataFrame({"newspaper": ["Sidwaya", "Nouveau Journal", ""],
                       "country": ["Burkina Faso", "", ""]})
    out = asyncio.run(report_unmapped_values("newspaper", "country")(df, None, "r", None))
    assert out is df
    assert "Nouveau Journal" in capsys.readouterr().out
