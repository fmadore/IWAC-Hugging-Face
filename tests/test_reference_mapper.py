"""Reference mapping: DOI/URL splitting, identifiers and verbatim numbers."""

import asyncio
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load_module():
    path = ROOT / "reference" / "upload_reference_hf.py"
    spec = importlib.util.spec_from_file_location("reference_upload_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_upload_under_test"] = module
    spec.loader.exec_module(module)
    return module


ref = _load_module()


def _uri(value):
    return {"@id": value, "is_public": True}


def _literal(value, **extra):
    return {"@value": value, "is_public": True, **extra}


def _item(**properties):
    return {"o:id": 5, "o:is_public": True, **properties}


def _map(**properties):
    return asyncio.run(ref.map_reference(_item(**properties), api=None))


@pytest.mark.parametrize("raw", [
    "https://doi.org/10.1163/15700666-12340001",
    "http://dx.doi.org/10.1163/15700666-12340001",
    "https://www.doi.org/10.1163/15700666-12340001",
    "HTTPS://DOI.ORG/10.1163/15700666-12340001",
    "doi:10.1163/15700666-12340001",
    "10.1163/15700666-12340001",
])
def test_every_doi_spelling_gives_the_bare_doi(raw):
    assert ref.split_doi_and_urls({"bibo:doi": [_uri(raw)]}) == ("10.1163/15700666-12340001", [])


@pytest.mark.parametrize("raw", [
    "https://www.ethnographiques.org/2010/Article",
    "https://hdl.handle.net/1887/9999",
    "https://doi.org/",
])
def test_anything_else_is_a_url(raw):
    assert ref.split_doi_and_urls({"bibo:doi": _uri(raw)}) == ("", [raw])


def test_several_dois_and_a_plain_string_value():
    item = {"bibo:doi": [_uri("https://doi.org/10.1000/a"), _literal("10.1000/b"), {}]}
    assert ref.split_doi_and_urls(item) == ("10.1000/a|10.1000/b", [])
    assert ref.split_doi_and_urls({"bibo:doi": " 10.1000/c "}) == ("10.1000/c", [])
    assert ref.split_doi_and_urls({}) == ("", [])


def test_a_non_doi_joins_the_url_column_once():
    row = _map(**{
        "bibo:doi": [_uri("https://hdl.handle.net/1/2"), _uri("https://doi.org/10.1000/a")],
        "fabio:hasURL": [_uri("https://hdl.handle.net/1/2"), _uri("https://journal.test/x")],
    })
    assert row["doi"] == "10.1000/a"
    assert row["URL"] == "https://hdl.handle.net/1/2|https://journal.test/x"


def test_identifier_and_external_ids_are_told_apart():
    row = _map(**{"dcterms:identifier": [
        _uri("https://www.wikidata.org/wiki/Q42"), _literal("iwac-reference-0000123"),
    ]})
    assert row["identifier"] == "iwac-reference-0000123"
    assert row["wikidata"] == "Q42" and row["openalex"] == ""
    assert row["iwac_url"].endswith("/item/iwac-reference-0000123")


@pytest.mark.parametrize("resource_class, expected", [
    ({"o:id": 88}, "Thèse"), ({"o:id": 999}, "999"), (None, ""),
])
def test_resource_class_label(resource_class, expected):
    assert _map(**{"o:resource_class": resource_class})["o:resource_class"] == expected


def test_bibliographic_numbers_stay_verbatim_and_never_null():
    row = _map(**{"bibo:numPages": [_literal("iv, 250")], "bibo:pageStart": [_literal("12-15")]})
    assert (row["nb_pages"], row["page_start"], row["page_end"]) == ("iv, 250", "12-15", "")
    frame = ref._blank_missing_bibliographic_numbers(
        pd.DataFrame({"nb_pages": ["iv", None], "chapter": [None, "3"]}))
    assert frame["nb_pages"].tolist() == ["iv", ""] and frame["chapter"].tolist() == ["", "3"]


def test_abstract_follows_the_items_own_language():
    abstracts = [_literal("Résumé", **{"@language": "fr"}), _literal("Summary", **{"@language": "en"})]
    english = {"display_title": "Anglais", "is_public": True}
    row = _map(**{"dcterms:abstract": abstracts, "dcterms:language": [english]})
    assert (row["abstract"], row["abstract_en"]) == ("Summary", "Summary")
    assert _map(**{"dcterms:abstract": abstracts})["abstract"] == "Résumé"
