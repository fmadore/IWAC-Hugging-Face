"""Language-aware value extraction — the guard against `"résumé|summary"`.

`bibo:shortDescription` carries one `fr` and one `en` literal per item since the
summariser went bilingual. `get_value()` would pipe-join them into a single
string, which fails quietly: no error, no row-count change, so none of the
upload rails fire. These tests pin the three value shapes the property actually
takes, plus the ordering assumption that made the pipe-join look safe.
"""

import pytest

from iwac_common.field_mappers import get_rights_columns, get_rights_label, get_value, get_value_by_language, parse_pub_date

FIELD = "bibo:shortDescription"


@pytest.mark.parametrize("value", [
    "2000-02-30", "2001-02-29", "1900-02-29", "2024-04-31",
    "2000-00", "2000-13", "2000-01-00", "0000", "0000-01", "0000-01-01",
    "1999/2000-02-30", "0000/2001", "2000-02-30/2001-01-01",
])
def test_publication_date_rejects_impossible_calendar_values(value):
    assert parse_pub_date(value) == (None, "other")


@pytest.mark.parametrize("value,expected", [
    ("2000-02-29", (2000, "day")), ("2024-02-29", (2024, "day")),
    ("0001-01-01", (1, "day")), ("2000-02", (2000, "month")),
    ("2000", (2000, "year")), ("2000-02-29/2001-03", (2000, "range")),
])
def test_publication_date_preserves_valid_precision(value, expected):
    assert parse_pub_date(value) == expected


def test_parent_item_visibility_is_required_for_public_content():
    from iwac_common.field_mappers import is_content_public

    item = {"bibo:content": [{"@value": "text", "is_public": True}]}
    assert is_content_public(item) is False
    item["o:is_public"] = False
    assert is_content_public(item) is False
    item["o:is_public"] = True
    assert is_content_public(item) is True


def test_private_properties_restrict_ids_dates_and_bilingual_columns():
    from iwac_common.field_mappers import visibility_metadata

    item = {
        "o:is_public": True,
        "dcterms:creator": [{"display_title": "A", "value_resource_id": 2, "is_public": False}],
        "dcterms:date": [{"@value": "2001", "is_public": False}],
        FIELD: [{"@value": "public", "@language": "fr", "is_public": True},
                {"@value": "private", "@language": "en", "is_public": False}],
        "dcterms:title": [{"@value": "public title", "is_public": True}],
    }
    metadata = visibility_metadata(item, "articles")
    assert metadata["item_is_public"] is True
    assert set(metadata["private_fields"]) == {
        "author", "author_ids", "pub_date", "pub_year", "pub_date_precision",
        "hijri_year", "hijri_month", "hijri_day",
        "descriptionAI", "descriptionAI_en",
    }


def test_unknown_value_visibility_and_live_annotation_are_restricted():
    from iwac_common.field_mappers import visibility_metadata
    from iwac_common.sentiment_panel import active_models, DIMENSION_FIELDS

    model = active_models()[0]
    suffix, omeka_suffix = DIMENSION_FIELDS[1]
    metadata = visibility_metadata({
        "o:is_public": True,
        "dcterms:title": [{"@value": "unknown rights"}],
        model.omeka_property(omeka_suffix): [{"@value": "private quotation", "is_public": False}],
    }, "articles")
    assert "title" in metadata["private_fields"]
    assert model.column(suffix) in metadata["private_fields"]


def test_private_coordinates_restrict_numeric_axes():
    from iwac_common.field_mappers import visibility_metadata

    metadata = visibility_metadata({
        "o:is_public": True,
        "curation:coordinates": [{"@value": "1, 2", "is_public": False}],
    }, "images")
    assert set(metadata["private_fields"]) == {"coordinates", "latitude", "longitude"}


def _item(*values, oid=1):
    return {"o:id": oid, FIELD: list(values)}


def _lit(text, lang=None):
    v = {"@value": text}
    if lang:
        v["@language"] = lang
    return v


class TestBilingualPair:
    """The shape written by the current summariser: fr + en on one property."""

    ITEM = _item(_lit("Le résumé.", "fr"), _lit("The summary.", "en"))

    def test_french_column(self):
        assert get_value_by_language(self.ITEM, FIELD, "fr",
                                     untagged_matches=True) == "Le résumé."

    def test_english_column(self):
        assert get_value_by_language(self.ITEM, FIELD, "en") == "The summary."

    def test_get_value_would_have_pipe_joined_them(self):
        # Documents precisely what this function exists to avoid.
        assert get_value(self.ITEM, FIELD) == "Le résumé.|The summary."

    def test_order_in_the_payload_does_not_matter(self):
        # Omeka returns ('fr', 'en') today, but never promised to. The
        # pipe-join silently swapped languages if it ever flipped; keying off
        # @language means the reversed payload maps identically.
        reversed_item = _item(_lit("The summary.", "en"), _lit("Le résumé.", "fr"))
        assert get_value_by_language(reversed_item, FIELD, "fr",
                                     untagged_matches=True) == "Le résumé."
        assert get_value_by_language(reversed_item, FIELD, "en") == "The summary."


class TestUntaggedLegacy:
    """Summaries written before the pipeline went bilingual carry no tag."""

    ITEM = _item(_lit("Ancien résumé sans tag."))

    def test_counts_as_french(self):
        assert get_value_by_language(self.ITEM, FIELD, "fr",
                                     untagged_matches=True) == "Ancien résumé sans tag."

    def test_does_not_leak_into_english(self):
        # The 51 non-French/English articles keep their untagged French
        # summary; filing it under `descriptionAI_en` would be a lie.
        assert get_value_by_language(self.ITEM, FIELD, "en") == ""

    def test_untagged_ignored_when_flag_is_off(self):
        assert get_value_by_language(self.ITEM, FIELD, "fr") == ""


class TestPartialAndMissing:
    def test_french_only_leaves_english_empty(self):
        # The summariser reports a missing English counterpart rather than
        # failing, so this shape exists in the wild.
        item = _item(_lit("Résumé seul.", "fr"))
        assert get_value_by_language(item, FIELD, "fr", untagged_matches=True) == "Résumé seul."
        assert get_value_by_language(item, FIELD, "en") == ""

    def test_english_only_leaves_french_empty(self):
        item = _item(_lit("Summary only.", "en"))
        assert get_value_by_language(item, FIELD, "fr", untagged_matches=True) == ""
        assert get_value_by_language(item, FIELD, "en") == "Summary only."

    def test_absent_field(self):
        assert get_value_by_language({"o:id": 1}, FIELD, "fr") == ""

    def test_null_field(self):
        assert get_value_by_language({"o:id": 1, FIELD: None}, FIELD, "fr") == ""

    def test_empty_list(self):
        assert get_value_by_language(_item(), FIELD, "fr") == ""

    def test_bare_dict_is_accepted(self):
        item = {"o:id": 1, FIELD: _lit("Un seul.", "fr")}
        assert get_value_by_language(item, FIELD, "fr") == "Un seul."

    def test_blank_value_does_not_match(self):
        item = _item(_lit("", "fr"), _lit("The summary.", "en"))
        assert get_value_by_language(item, FIELD, "fr", untagged_matches=True) == ""
        assert get_value_by_language(item, FIELD, "en") == "The summary."


class TestDuplicateSameLanguage:
    def test_keeps_first_and_warns(self, caplog):
        item = _item(_lit("Premier.", "fr"), _lit("Second.", "fr"))
        with caplog.at_level("WARNING"):
            assert get_value_by_language(item, FIELD, "fr") == "Premier."
        # Must not silently re-create the pipe-joined shape.
        assert "keeping the first" in caplog.text


class TestFallback:
    """`index`'s Description: any value beats none, but only when asked."""

    def test_falls_back_to_other_language(self):
        item = _item(_lit("Eine Beschreibung.", "de"))
        assert get_value_by_language(item, "bibo:shortDescription", "fr",
                                     fallback=True) == "Eine Beschreibung."

    def test_no_fallback_by_default(self):
        item = _item(_lit("Eine Beschreibung.", "de"))
        assert get_value_by_language(item, FIELD, "fr") == ""

    def test_preferred_language_still_wins_over_fallback(self):
        item = _item(_lit("Eine Beschreibung.", "de"), _lit("Une description.", "fr"))
        assert get_value_by_language(item, FIELD, "fr", fallback=True) == "Une description."

    def test_fallback_reaches_untagged_value(self):
        # Reproduces the precedence the index-local helper had before the move:
        # tagged 'fr' first, then the first value of any kind.
        item = _item(_lit("Sans tag."))
        assert get_value_by_language(item, FIELD, "fr", fallback=True) == "Sans tag."


def test_private_fields_do_not_depend_on_the_publication_allowlist(monkeypatch):
    """Issue #36: an empty or stale public_columns.json must not drop a flag."""
    import iwac_common.repos as repos
    from iwac_common.field_mappers import visibility_metadata

    monkeypatch.setattr(repos, "load_public_columns", lambda: {})
    metadata = visibility_metadata({
        "o:is_public": True,
        "dcterms:date": [{"@value": "2001", "is_public": False}],
        "bibo:content": [{"@value": "texte", "is_public": False}],
    }, "articles")
    assert {"OCR", "pub_date", "hijri_year"} <= set(metadata["private_fields"])


def test_private_fields_name_only_the_subsets_own_columns():
    from iwac_common.field_mappers import visibility_metadata

    metadata = visibility_metadata({
        "o:is_public": True,
        "dcterms:title": [{"@value": "x", "is_public": False}],
        "dcterms:creator": [{"display_title": "A", "value_resource_id": 2, "is_public": False}],
    }, "articles")
    # "Titre" is index's title column, "creator" audiovisual's author column.
    assert set(metadata["private_fields"]) == {"title", "author", "author_ids"}


class TestExternalIds:
    """Issue #68: Wikidata / ORCID / OpenAlex ids from dcterms:identifier."""

    @staticmethod
    def _uri(uri, public=True):
        return {"type": "uri", "@id": uri, "is_public": public}

    @pytest.mark.parametrize(
        "uri, expected",
        [
            ("https://www.wikidata.org/wiki/Q113626119", ("wikidata", "Q113626119")),
            ("http://www.wikidata.org/entity/q42", ("wikidata", "Q42")),
            ("https://orcid.org/0000-0002-1825-009X", ("orcid", "0000-0002-1825-009X")),
            ("https://openalex.org/W2567101835", ("openalex", "W2567101835")),
            ("https://api.openalex.org/authors/a5000010243/", ("openalex", "A5000010243")),
            # Known host, no id: the scheme's, but nothing to export.
            ("https://www.wikidata.org/wiki/Special:Search", ("wikidata", None)),
            ("https://orcid.org/0000-0002", ("orcid", None)),
            # Parsed by host, not by the id's shape.
            ("https://example.org/Q42", None),
            ("https://notwikidata.org/wiki/Q42", None),
            ("iwac-reference-0001", None),
            ("", None),
        ],
    )
    def test_classify(self, uri, expected):
        from iwac_common.field_mappers import classify_external_id

        assert classify_external_id(uri) == expected

    def test_get_external_ids(self, caplog):
        from iwac_common.field_mappers import get_external_ids

        item = {"o:id": 9, "dcterms:identifier": [
            {"@value": "iwac-index-0001"},
            self._uri("https://www.wikidata.org/wiki/Q1"),
            self._uri("https://openalex.org/A2"),
            self._uri("https://openalex.org/A3"),
            self._uri("https://openalex.org/A2"),  # duplicate
            {"@value": "https://orcid.org/0000-0003-0959-2092"},  # URL as literal
            self._uri("https://www.wikidata.org/wiki/Special:Search"),
        ]}
        with caplog.at_level("WARNING"):
            ids = get_external_ids(item)
        assert ids == {"wikidata": "Q1", "orcid": "0000-0003-0959-2092",
                       "openalex": "A2|A3"}
        assert "Special:Search" in caplog.text
        assert get_external_ids({}, ("wikidata",)) == {"wikidata": ""}

    def test_privacy_is_decided_per_value(self):
        from iwac_common.field_mappers import visibility_metadata

        item = {"o:is_public": True, "dcterms:identifier": [
            {"@value": "iwac-index-0001", "is_public": True},
            self._uri("https://www.wikidata.org/wiki/Q1"),
            self._uri("https://orcid.org/0000-0003-0959-2092", public=False),
            {"type": "uri", "@id": "https://openalex.org/A2"},  # no flag: private
        ]}
        private = set(visibility_metadata(item, "index")["private_fields"])
        # identifier keeps the property-level rule; wikidata stays public.
        assert private == {"identifier", "orcid", "openalex"}

    def test_public_ids_leave_every_column_public(self):
        from iwac_common.field_mappers import visibility_metadata

        item = {"o:is_public": True, "dcterms:identifier": [
            {"@value": "iwac-reference-0001", "is_public": True},
            self._uri("https://www.wikidata.org/wiki/Q1"),
            self._uri("https://openalex.org/W2"),
        ]}
        assert visibility_metadata(item, "references")["private_fields"] == []

    def test_columns_outside_the_subset_are_not_flagged(self):
        from iwac_common.field_mappers import visibility_metadata

        item = {"o:is_public": True, "dcterms:identifier": [
            self._uri("https://orcid.org/0000-0003-0959-2092", public=False),
        ]}
        # references carries no orcid column; only identifier is restricted.
        assert visibility_metadata(item, "references")["private_fields"] == ["identifier"]


class TestRightsLabel:
    URI = "https://rightsstatements.org/vocab/InC/1.0/"

    def test_label_wins_over_uri(self):
        item = {"dcterms:rights": [{"type": "uri", "@id": self.URI, "o:label": "In Copyright"}]}
        assert get_rights_label(item) == "In Copyright"

    def test_uri_when_the_record_has_no_label(self):
        item = {"dcterms:rights": [{"type": "uri", "@id": self.URI, "o:label": None}]}
        assert get_rights_label(item) == self.URI


class TestRightsColumns:
    """Rights statement and licence, for every content subset."""

    RIGHTS = "https://rightsstatements.org/vocab/InC-EDU/1.0/"
    LICENCE = "https://creativecommons.org/licenses/by-nc/4.0/"
    SUBSETS = ("articles", "publications", "references", "audiovisual", "documents", "images")

    def _item(self, public=True):
        return {
            "o:is_public": True,
            "dcterms:rights": [{"type": "uri", "@id": self.RIGHTS, "is_public": public,
                                "o:label": "In Copyright - Educational Use Permitted"}],
            "dcterms:license": [{"type": "uri", "@id": self.LICENCE, "is_public": True,
                                 "o:label": "CC BY-NC 4.0"}],
        }

    def test_statement_and_licence(self):
        assert get_rights_columns(self._item()) == {
            "rights": "In Copyright - Educational Use Permitted",
            "rights_uri": self.RIGHTS, "license_uri": self.LICENCE,
        }

    def test_missing_values_are_empty(self):
        assert set(get_rights_columns({}).values()) == {""}

    def test_free_text_never_reaches_the_uri_column(self):
        row = get_rights_columns({"dcterms:rights": [{"@value": "Tous droits réservés"}]})
        assert (row["rights"], row["rights_uri"]) == ("Tous droits réservés", "")

    def test_a_private_statement_restricts_both_its_columns(self):
        from iwac_common.field_mappers import visibility_metadata

        for subset in self.SUBSETS:
            private = visibility_metadata(self._item(public=False), subset)["private_fields"]
            assert set(private) == {"rights", "rights_uri"}, subset

    def test_every_content_subset_publishes_the_columns(self):
        from iwac_common.repos import load_public_columns

        for subset in self.SUBSETS:
            assert {"rights", "rights_uri", "license_uri"} <= set(load_public_columns()[subset])
