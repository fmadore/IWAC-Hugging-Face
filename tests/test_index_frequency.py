"""Index authority aggregates — what `frequency` actually counts.

`frequency`/`first_occurrence`/`last_occurrence`/`countries` are the only
numbers in the dataset computed by scanning other subsets, and they are joined
on an exact `Titre` match against a controlled vocabulary. Both halves of that
are easy to get subtly wrong — a substring match inflates every short name, and
scanning several fields per row counts one document more than once — so the
semantics are pinned here rather than left to the shape of the loop.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iwac_common.write_policy import PublicationPolicyError

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module():
    path = REPO_ROOT / "index" / "upload_index_hf.py"
    spec = importlib.util.spec_from_file_location("index_upload_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["index_upload_under_test"] = module
    spec.loader.exec_module(module)
    return module


idx = _load_module()


def _frame(rows):
    """Rows default to public items with no private fields."""
    return pd.DataFrame([
        {"item_is_public": True, "private_fields": [], **row} for row in rows
    ])


EMPTY = _frame([])


def _stats(**frames):
    """Run the aggregate over one named subset, the others empty."""
    return idx.calculate_frequency_stats(
        frames.get("articles", EMPTY),
        frames.get("publications", EMPTY),
        frames.get("references", EMPTY),
        frames.get("audiovisual", EMPTY),
    )


class TestFrequencyCountsItems:
    """One item contributes at most 1 to a term, however often it names it."""

    def test_a_term_in_two_scanned_fields_counts_once(self):
        # 'Burkina Faso' as both subject and spatial is one document, not two.
        # Before this rule, entities that happened to appear in several fields
        # outranked equally-cited ones purely on field count.
        stats = _stats(articles=_frame([
            {"subject": "Burkina Faso", "spatial": "Burkina Faso",
             "author": "", "pub_date": "2020-01-01", "country": "Burkina Faso"},
        ]))
        assert stats["Burkina Faso"]["frequency"] == 1

    def test_a_term_repeated_inside_one_field_counts_once(self):
        stats = _stats(articles=_frame([
            {"subject": "Tabaski|Tabaski", "spatial": "", "author": "",
             "pub_date": "2020-01-01", "country": "Togo"},
        ]))
        assert stats["Tabaski"]["frequency"] == 1

    def test_distinct_items_each_count(self):
        stats = _stats(articles=_frame([
            {"subject": "Tabaski", "spatial": "", "author": "",
             "pub_date": "2020-01-01", "country": "Togo"},
            {"subject": "Tabaski", "spatial": "", "author": "",
             "pub_date": "2021-01-01", "country": "Benin"},
        ]))
        assert stats["Tabaski"]["frequency"] == 2

    def test_terms_are_matched_whole_not_by_substring(self):
        # 'Niger' must not pick up 'Nigeria'; the values are authority titles.
        stats = _stats(articles=_frame([
            {"subject": "", "spatial": "Nigeria", "author": "",
             "pub_date": "2020-01-01", "country": "Nigeria"},
        ]))
        assert "Niger" not in stats
        assert stats["Nigeria"]["frequency"] == 1

    def test_whitespace_around_a_pipe_is_stripped(self):
        stats = _stats(articles=_frame([
            {"subject": "Tabaski | Ramadan", "spatial": "", "author": "",
             "pub_date": "2020-01-01", "country": "Togo"},
        ]))
        assert stats["Tabaski"]["frequency"] == 1
        assert stats["Ramadan"]["frequency"] == 1


class TestOccurrenceWindowAndCountries:

    def test_first_and_last_span_every_subset(self):
        stats = _stats(
            articles=_frame([{"subject": "COSIM", "spatial": "", "author": "",
                              "pub_date": "2005-06-01", "country": "Côte d'Ivoire"}]),
            audiovisual=_frame([{"subject": "COSIM", "spatial": "", "creator": "",
                                 "publisher": "", "pub_date": "2021-03-04",
                                 "country": "Côte d'Ivoire"}]),
        )
        assert stats["COSIM"]["frequency"] == 2
        assert stats["COSIM"]["first_occurrence"] == "2005-06-01"
        assert stats["COSIM"]["last_occurrence"] == "2021-03-04"

    def test_countries_are_sorted_and_deduplicated(self):
        stats = _stats(articles=_frame([
            {"subject": "Ramadan", "spatial": "", "author": "",
             "pub_date": "2020-01-01", "country": "Togo"},
            {"subject": "Ramadan", "spatial": "", "author": "",
             "pub_date": "2020-01-02", "country": "Benin"},
            {"subject": "Ramadan", "spatial": "", "author": "",
             "pub_date": "2020-01-03", "country": "Togo"},
        ]))
        assert stats["Ramadan"]["countries"] == "Benin|Togo"

    def test_an_undated_item_still_counts(self):
        # references carry bibliographic years, and some carry nothing at all;
        # a missing date must not drop the item from the frequency.
        stats = _stats(references=_frame([
            {"author": "Madore, Frédérick", "editor": "", "publisher": "",
             "pub_date": "", "country": ""},
        ]))
        assert stats["Madore, Frédérick"]["frequency"] == 1
        assert stats["Madore, Frédérick"]["first_occurrence"] == ""


class TestReferencesScanSubjectAndSpatial:
    """Les lieux et thèmes d'une référence ne comptaient nulle part.

    ``references`` déclarait ``author``/``editor``/``publisher`` seulement,
    alors que les colonnes ``subject`` et ``spatial`` existent et sont
    peuplées (spatial sur 854 des 867 lignes). 228 entrées d'index y gagnent
    1 708 occurrences ; 227 n'en tiraient aucune, si bien que « Extrémisme
    violent » affichait une fréquence de 0 pendant que 25 références le
    portaient en sujet.
    """

    def test_subject_and_spatial_are_declared_for_references(self):
        for field in ("subject", "spatial"):
            assert field in idx.FREQUENCY_SOURCE_FIELDS["references"]

    def test_a_place_only_cited_in_a_reference_still_gets_a_frequency(self):
        stats = _stats(references=_frame([
            {"author": "Madore, Frédérick", "editor": "", "publisher": "Brill",
             "subject": "Extrémisme violent", "spatial": "Burkina Faso",
             "pub_date": "2021-01-01", "country": "Burkina Faso"},
        ]))
        assert stats["Extrémisme violent"]["frequency"] == 1
        assert stats["Burkina Faso"]["frequency"] == 1

    def test_one_reference_counts_once_for_a_term_in_two_of_its_fields(self):
        # The dedupe must still hold across the widened field list, or the
        # entities that appear in several roles are the only inflated ones.
        stats = _stats(references=_frame([
            {"author": "Kane, Ousmane", "editor": "Kane, Ousmane",
             "publisher": "", "subject": "Kane, Ousmane", "spatial": "",
             "pub_date": "2021-01-01", "country": "Niger"},
        ]))
        assert stats["Kane, Ousmane"]["frequency"] == 1


class TestAudiovisualIsScanned:
    """Issue #13: the YouTube channel authorities were invisible in the index."""

    def test_audiovisual_is_a_declared_source(self):
        assert "audiovisual" in idx.FREQUENCY_SOURCE_FIELDS

    def test_it_scans_publisher_so_a_channel_gets_a_frequency(self):
        # The channel is a foaf:Organization — an index row in its own right —
        # linked as dcterms:publisher. Without publisher in the field list it
        # would sit at frequency 0 no matter how many videos it published.
        assert "publisher" in idx.FREQUENCY_SOURCE_FIELDS["audiovisual"]
        stats = _stats(audiovisual=_frame([
            {"subject": "", "spatial": "Burkina Faso", "creator": "",
             "publisher": "L'Autregard", "pub_date": "2026-01-09",
             "country": "Burkina Faso"},
            {"subject": "", "spatial": "Burkina Faso", "creator": "",
             "publisher": "L'Autregard", "pub_date": "2026-02-11",
             "country": "Burkina Faso"},
        ]))
        assert stats["L'Autregard"]["frequency"] == 2
        assert stats["L'Autregard"]["first_occurrence"] == "2026-01-09"
        assert stats["L'Autregard"]["countries"] == "Burkina Faso"

    def test_it_uses_the_audiovisual_column_names(self):
        # The subset has creator/publisher where articles have author/newspaper;
        # naming the wrong columns fails silently as an all-zero scan.
        assert idx.FREQUENCY_SOURCE_FIELDS["audiovisual"] == [
            "subject", "spatial", "creator", "publisher"
        ]

    def test_a_missing_frame_is_skipped_rather_than_treated_as_empty(self):
        # calculate_frequency_stats tolerates None for the optional subset, but
        # the loader is what guarantees it is never None in production: a load
        # failure raises there instead of silently zeroing the statistics.
        stats = idx.calculate_frequency_stats(EMPTY, EMPTY, EMPTY, None)
        assert stats == {}


class TestAuthorityIdJoin:
    """Joining on the linked authority's o:id instead of its display title."""

    def _index(self):
        return pd.DataFrame({
            "o:id": ["10", "11", "12"],
            "Titre": ["Moussa Traoré", "Moussa Traoré", "Ramadan"],
        })

    def test_homonyms_no_longer_pool_their_counts(self):
        frames = {
            "articles": _frame([
                {"subject": "Moussa Traoré", "subject_ids": "11", "spatial": "",
                 "author": "", "pub_date": "1991-03-26", "country": "Burkina Faso"},
            ]),
            "publications": EMPTY, "references": EMPTY, "audiovisual": EMPTY,
        }
        out = idx.attach_frequency_stats(self._index(), frames)
        assert out.set_index("o:id")["frequency"].to_dict() == {"10": 0, "11": 1, "12": 0}

    def test_rows_without_ids_fall_back_to_the_title(self):
        # A subset not re-uploaded since the ids columns were added.
        frames = {
            "articles": _frame([
                {"subject": "Ramadan", "spatial": "", "author": "",
                 "pub_date": "2020-04-24", "country": "Togo"},
            ]),
            "publications": EMPTY, "references": EMPTY, "audiovisual": EMPTY,
        }
        out = idx.attach_frequency_stats(self._index(), frames).set_index("o:id")
        assert out.loc["12", "frequency"] == 1
        assert out.loc["12", "countries"] == "Togo"

    def test_a_renamed_authority_keeps_counting(self):
        frames = {
            "articles": _frame([
                {"subject": "Ramadhan (old label)", "subject_ids": "12", "spatial": "",
                 "author": "", "pub_date": "2020-04-24", "country": "Togo"},
            ]),
            "publications": EMPTY, "references": EMPTY, "audiovisual": EMPTY,
        }
        out = idx.attach_frequency_stats(self._index(), frames).set_index("o:id")
        assert out.loc["12", "frequency"] == 1

    def test_multi_country_rows_count_each_country(self):
        stats = _stats(references=_frame([
            {"subject": "", "spatial": "Niger", "author": "", "editor": "",
             "publisher": "", "pub_date": "1981", "country": "Burkina Faso|Niger"},
            {"subject": "", "spatial": "Niger", "author": "", "editor": "",
             "publisher": "", "pub_date": "1985", "country": "Niger"},
        ]))
        assert stats["Niger"]["countries"] == "Burkina Faso|Niger"

    def test_unparseable_dates_do_not_win_the_occurrence_window(self):
        stats = _stats(articles=_frame([
            {"subject": "COSIM", "spatial": "", "author": "",
             "pub_date": "s.d.", "country": ""},
            {"subject": "COSIM", "spatial": "", "author": "",
             "pub_date": "1981-04/1981-06", "country": ""},
            {"subject": "COSIM", "spatial": "", "author": "",
             "pub_date": "1979", "country": ""},
        ]))
        assert stats["COSIM"]["frequency"] == 3
        assert stats["COSIM"]["first_occurrence"] == "1979"
        assert stats["COSIM"]["last_occurrence"] == "1981-06"

    def test_only_the_needed_columns_are_requested(self):
        cols = idx.frequency_input_columns("references")
        assert {"o:id", "pub_date", "country", "editor", "editor_ids",
                "item_is_public", "private_fields"} <= set(cols)
        assert "OCR" not in cols and "embedding_OCR" not in cols


class TestPublicItemsOnly:
    """Every aggregate is on the public allowlist, so only public parent items
    may contribute, and only through their public columns."""

    ROW = {"subject": "COSIM", "spatial": "", "author": "",
           "pub_date": "1990-05-01", "country": "Côte d'Ivoire"}

    def test_a_private_item_contributes_nothing(self):
        stats = _stats(articles=_frame([
            {**self.ROW, "item_is_public": False, "pub_date": "1970-01-01",
             "country": "Togo"},
            self.ROW,
        ]))
        assert stats["COSIM"] == {
            "frequency": 1, "first_occurrence": "1990-05-01",
            "last_occurrence": "1990-05-01", "countries": "Côte d'Ivoire",
        }

    def test_a_null_flag_is_private(self):
        stats = _stats(articles=_frame([{**self.ROW, "item_is_public": None}]))
        assert stats == {}

    def test_a_public_item_with_private_ocr_still_counts(self):
        stats = _stats(articles=_frame([
            {**self.ROW, "OCR_is_public": False, "private_fields": ["OCR"]},
        ]))
        assert stats["COSIM"]["frequency"] == 1
        assert stats["COSIM"]["first_occurrence"] == "1990-05-01"

    def test_a_private_date_counts_without_bounding_the_window(self):
        stats = _stats(articles=_frame([
            {**self.ROW, "pub_date": "1960-01-01",
             "private_fields": ["pub_date", "pub_year"]},
            {**self.ROW, "pub_date": "1995-01-01"},
        ]))
        assert stats["COSIM"]["frequency"] == 2
        assert stats["COSIM"]["first_occurrence"] == "1995-01-01"
        assert stats["COSIM"]["last_occurrence"] == "1995-01-01"

    def test_private_subject_and_country_contribute_nothing(self):
        stats = _stats(articles=_frame([
            {**self.ROW, "spatial": "Bouaké", "subject_ids": "7",
             "private_fields": np.array(["country", "subject", "subject_ids"])},
        ]))
        assert "COSIM" not in stats and "7" not in stats
        assert stats["Bouaké"]["frequency"] == 1
        assert stats["Bouaké"]["countries"] == ""
        assert stats["Bouaké"]["first_occurrence"] == "1990-05-01"

    def test_a_missing_flag_column_fails_closed(self):
        frame = pd.DataFrame([{**self.ROW, "private_fields": []}])
        with pytest.raises(PublicationPolicyError, match="item_is_public"):
            _stats(articles=frame)

    def test_malformed_private_fields_fail_closed(self):
        frame = _frame([{**self.ROW, "private_fields": None}])
        with pytest.raises(PublicationPolicyError, match="private_fields"):
            _stats(articles=frame)


class TestIndexThumbnailGate:
    """Only an item with media has a IIIF canvas thumbnail to look up."""

    def _map(self, monkeypatch, item):
        import asyncio

        from iwac_common import omeka_client

        calls = []

        async def fake_thumbnail(omeka_id, session=None, **kwargs):
            calls.append(omeka_id)
            # index has no iiif_manifest column; a failure must not name one.
            assert tuple(kwargs.get("affected_fields", ())) == ("thumbnail",)
            return "https://example.test/thumb.jpg"

        class _PublicMediaApi:
            async def fetch_media_data(self, media_id):
                return {"o:id": media_id, "o:is_public": True}

        omeka_client.media_stats.reset()
        monkeypatch.setattr(idx, "fetch_iiif_thumbnail_url", fake_thumbnail)
        monkeypatch.setattr(omeka_client, "fetch_iiif_thumbnail_url", fake_thumbnail)
        row = asyncio.run(idx.map_index_item(item, _PublicMediaApi()))
        return row, calls

    def test_without_media_no_manifest_is_requested(self, monkeypatch):
        row, calls = self._map(monkeypatch, {"o:id": 5, "o:title": None})
        assert calls == [] and row["thumbnail"] == ""
        assert row["Titre"] == ""  # JSON null title, not None

    def test_with_media_the_thumbnail_is_fetched(self, monkeypatch):
        row, calls = self._map(monkeypatch, {
            "o:id": 6, "o:title": "Ramadan",
            "o:primary_media": {"@id": "https://example.test/api/media/9"},
        })
        assert calls == [6]
        assert row["thumbnail"] == "https://example.test/thumb.jpg"
        assert row["Titre"] == "Ramadan"


class TestColumnPrunedHubRead:
    def _fs_with(self, tables):
        import io

        import fsspec
        import pyarrow.parquet as pq

        fs = fsspec.filesystem("memory")
        for name, table in tables.items():
            buf = io.BytesIO()
            pq.write_table(table, buf)
            fs.pipe(f"/datasets/owner/repo@abc/articles/{name}", buf.getvalue())
        return fs

    def test_reads_only_requested_columns_across_shards(self):
        import pyarrow as pa

        from iwac_common.hub import read_hub_columns

        fs = self._fs_with({
            "train-00000.parquet": pa.table({
                "o:id": ["1"], "subject": ["A"], "OCR": ["long text"],
                "lda_topic_id": pa.array([None], pa.int64()),
            }),
            "train-00001.parquet": pa.table({
                "o:id": ["2"], "subject": ["B"], "OCR": ["more"],
                "lda_topic_id": pa.array([4], pa.int64()),
            }),
        })
        df = read_hub_columns(
            "owner/repo", "articles", revision="abc",
            columns=["o:id", "subject", "lda_topic_id", "not_there"], fs=fs,
        )
        assert list(df.columns) == ["o:id", "subject", "lda_topic_id"]
        assert df["o:id"].tolist() == ["1", "2"]
        assert str(df["lda_topic_id"].dtype) == "Int64"

    def test_no_parquet_fails_closed(self):
        import fsspec

        from iwac_common.hub import HubBaselineUnavailableError, read_hub_columns

        with pytest.raises(HubBaselineUnavailableError):
            read_hub_columns("owner/none", "articles", revision="abc", columns=["o:id"],
                             fs=fsspec.filesystem("memory"))

    def test_fallback_is_a_full_load_of_the_same_revision(self, monkeypatch):
        import datasets
        import pyarrow as pa

        from iwac_common import hub

        def unavailable(*args, **kwargs):
            raise RuntimeError("no range reads")

        calls = []

        def fake_load(*args, **kwargs):
            calls.append(kwargs)
            return datasets.Dataset(pa.table({"o:id": ["1"], "subject": ["A"], "OCR": ["x"]}))

        monkeypatch.setattr(hub, "read_hub_columns", unavailable)
        monkeypatch.setattr(datasets, "load_dataset", fake_load)
        df = hub.load_hub_columns("owner/repo", "articles", revision="abc",
                                  columns=["o:id", "subject"])
        assert list(df.columns) == ["o:id", "subject"]
        assert calls[0]["revision"] == "abc"


class TestUnresolvedAuthorities:
    """A link to a record no upload fetches is counted for nobody: say so."""

    def _attach(self, rows):
        from io import StringIO
        from rich.console import Console

        buffer = StringIO()
        index = pd.DataFrame({"o:id": ["10"], "Titre": ["Dakar"]})
        frames = {"articles": _frame(rows), "publications": EMPTY, "references": EMPTY}
        out = idx.attach_frequency_stats(index, frames, Console(file=buffer, width=300))
        return out, " ".join(buffer.getvalue().split())

    def test_linked_ids_missing_from_the_index_are_listed(self):
        out, printed = self._attach([
            {"o:id": "1", "spatial": "Dakar|Porga", "spatial_ids": "10|99"},
            {"o:id": "2", "spatial": "Porga", "spatial_ids": "99"},
        ])
        assert out["frequency"].tolist() == [1]
        assert "1 linked authorities absent from the index (2 item links not counted)" in printed
        assert "/item/99" in printed

    def test_nothing_is_printed_when_every_link_resolves(self):
        _, printed = self._attach([{"o:id": "1", "spatial": "Dakar", "spatial_ids": "10"}])
        assert printed == ""
