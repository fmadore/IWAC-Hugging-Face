import pandas as pd
import pytest

import iwac_common.hub_merge as hub_merge
from iwac_common.hub_merge import (
    DuplicateIdError,
    HubBaselineUnavailableError,
    ShrinkGuardError,
    merge_with_hub_dataset,
)


class FakeDataset:
    def __init__(self, df):
        self._df = df

    def to_pandas(self):
        return self._df


@pytest.fixture
def hub(monkeypatch):
    """Patch load_dataset inside hub_merge to serve a canned existing frame."""

    def _install(existing_df):
        monkeypatch.setattr(
            hub_merge, "load_dataset", lambda *a, **k: FakeDataset(existing_df)
        )

    return _install


def _existing(n=4, computed=True):
    df = pd.DataFrame(
        {
            "o:id": [str(i) for i in range(1, n + 1)],
            "title": [f"t{i}" for i in range(1, n + 1)],
        }
    )
    if computed:
        df["embedding_OCR"] = [[0.1] * 3] * n
    return df


def _new(n=4):
    return pd.DataFrame(
        {
            "o:id": [str(i) for i in range(1, n + 1)],
            "title": [f"T{i}" for i in range(1, n + 1)],
        }
    )


class TestComputedColumnPreservation:
    def test_left_merge_preserves_hub_only_columns(self, hub):
        hub(_existing())
        out = merge_with_hub_dataset(_new(), "repo", "articles")
        assert "embedding_OCR" in out.columns
        assert len(out) == 4
        assert list(out["title"]) == ["T1", "T2", "T3", "T4"]  # fresh Omeka wins

    def test_new_item_gets_null_computed_column(self, hub):
        hub(_existing(3))
        out = merge_with_hub_dataset(_new(4), "repo", "articles")
        assert out.loc[out["o:id"] == "4", "embedding_OCR"].isna().all()

    def test_failed_media_field_keeps_existing_value(self, hub):
        existing = _existing()
        existing["thumbnail"] = [f"old-{i}" for i in range(4)]
        fresh = _new()
        fresh["thumbnail"] = ["", "new-2", "new-3", "new-4"]
        hub(existing)
        out = merge_with_hub_dataset(
            fresh,
            "repo",
            "articles",
            preserve_fields_by_id={"1": {"thumbnail"}},
        )
        assert out.loc[out["o:id"] == "1", "thumbnail"].item() == "old-0"
        assert out.loc[out["o:id"] == "2", "thumbnail"].item() == "new-2"

    def test_failed_mapper_row_does_not_blank_other_computed_values(self, hub):
        existing = _existing(2)
        fresh = _new(1)
        hub(existing)
        out = merge_with_hub_dataset(
            fresh,
            "repo",
            "articles",
            preserve_existing_ids=["2"],
        ).sort_values("o:id")
        assert out["title"].tolist() == ["T1", "t2"]
        assert out["embedding_OCR"].notna().all()


class TestFailClosedBaseline:
    def test_load_error_is_not_treated_as_first_run(self, monkeypatch):
        def fail(*args, **kwargs):
            raise OSError("offline")

        monkeypatch.setattr(hub_merge, "load_dataset", fail)
        with pytest.raises(HubBaselineUnavailableError, match="Refusing to assume"):
            merge_with_hub_dataset(_new(), "repo", "articles")

    def test_explicit_initialize_requires_absent_config(self, monkeypatch):
        monkeypatch.setattr(
            hub_merge, "load_dataset", lambda *a, **k: (_ for _ in ()).throw(OSError("404"))
        )
        monkeypatch.setattr(hub_merge, "get_repo_configs", lambda *a, **k: set())
        out = merge_with_hub_dataset(
            _new(), "repo", "articles", allow_initialize=True
        )
        assert list(out["o:id"]) == ["1", "2", "3", "4"]


class TestSentimentColumnRename:
    """The 2026-07 vendor→model rename of the sentiment columns.

    The rename only works because the mapper emits the NEW names while the OLD
    ones are passed as ``columns_to_exclude``. Without the exclusion the merge
    would preserve the old names as Hub-only columns and the dataset would carry
    both sets; with it, the rename happens in place.
    """

    # Names come from the live panel, so a future rotation cannot leave this
    # test asserting against a column prefix that no longer exists.
    LEGACY_COL = "gemini_polarite"

    @staticmethod
    def _current_col():
        # An *active* member: a frozen one's columns are deliberately absent from
        # the mapper's output, so it could not stand in for a renamed column.
        from iwac_common.sentiment_panel import active_models

        return active_models()[0].column("polarite")

    def _hub_with_legacy(self):
        df = _existing()
        df[self.LEGACY_COL] = ["Neutre"] * 4
        df["embedding_OCR"] = [[0.1] * 3] * 4
        return df

    def _new_with_renamed(self):
        df = _new()
        df[self._current_col()] = ["Neutre"] * 4
        return df

    def test_legacy_column_dropped_when_excluded(self, hub):
        hub(self._hub_with_legacy())
        out = merge_with_hub_dataset(
            self._new_with_renamed(), "repo", "articles",
            columns_to_exclude=[self.LEGACY_COL],
        )
        assert self.LEGACY_COL not in out.columns
        assert self._current_col() in out.columns
        # Genuinely computed columns are still preserved.
        assert "embedding_OCR" in out.columns

    def test_without_exclusion_both_names_survive(self, hub):
        """Guards the failure mode: forgetting columns_to_exclude duplicates."""
        hub(self._hub_with_legacy())
        out = merge_with_hub_dataset(self._new_with_renamed(), "repo", "articles")
        assert self.LEGACY_COL in out.columns
        assert self._current_col() in out.columns

    def test_panel_columns_match_uploader_spec(self):
        """The uploader's exclusion list must be exactly the pre-rename names."""
        from iwac_common.sentiment_panel import LEGACY_VENDOR_COLUMNS, all_columns

        assert len(LEGACY_VENDOR_COLUMNS) == 18
        # No overlap: an old name that is also a new name would be dropped and
        # re-added in the same merge, which is not a rename.
        assert not set(LEGACY_VENDOR_COLUMNS) & set(all_columns())


class TestShrinkGuard:
    def test_truncated_fetch_raises(self, hub):
        hub(_existing(100))
        with pytest.raises(ShrinkGuardError):
            merge_with_hub_dataset(_new(50), "repo", "articles")

    def test_small_shrink_within_threshold_passes(self, hub):
        hub(_existing(100))
        out = merge_with_hub_dataset(_new(97), "repo", "articles")
        assert len(out) == 97

    def test_allow_shrink_overrides(self, hub):
        hub(_existing(100))
        out = merge_with_hub_dataset(_new(50), "repo", "articles", allow_shrink=True)
        assert len(out) == 50

    def _printed(self, existing_n, new_n, how="left", **kwargs):
        from io import StringIO
        from rich.console import Console

        buffer = StringIO()
        merge_with_hub_dataset(_new(new_n), "repo", "articles", how=how,
                               console=Console(file=buffer, width=400), **kwargs)
        return buffer.getvalue()

    def test_rows_dropped_below_the_threshold_are_named(self, hub):
        """A left merge used to lose up to 5 % of a subset without a word."""
        hub(_existing(100))
        printed = self._printed(100, 97)
        assert "3 Hub row(s) are absent from this Omeka fetch" in printed
        assert "98, 99, 100" in printed

    def test_a_long_list_is_cut_on_screen_and_complete_in_the_log(self, hub, caplog):
        hub(_existing(100))
        printed = self._printed(100, 40, allow_shrink=True)
        assert "60 Hub row(s)" in printed and "and 10 more" in printed
        assert caplog.text.count(", ") == 59

    def test_nothing_is_reported_when_every_row_is_accounted_for(self, hub):
        hub(_existing(100))
        assert "absent from this" not in self._printed(100, 100)
        # A failed mapper's row is retained, not dropped.
        assert "absent from this" not in self._printed(100, 99, preserve_existing_ids=["100"])

    def test_no_existing_data_never_trips(self, hub):
        hub(pd.DataFrame())
        out = merge_with_hub_dataset(_new(2), "repo", "articles")
        assert len(out) == 2


class TestDuplicateIds:
    @pytest.mark.parametrize("bad", [
        pd.DataFrame({"title": ["title"]}),
        pd.DataFrame({"o:id": [None]}),
        pd.DataFrame({"o:id": ["  "]}),
    ])
    def test_invalid_fresh_ids_fail_before_hub_read(self, monkeypatch, bad):
        def unexpected(*args, **kwargs):
            pytest.fail("Invalid input must fail before reading the Hub")
        monkeypatch.setattr(hub_merge, "load_dataset", unexpected)
        with pytest.raises(ValueError, match="o:id"):
            merge_with_hub_dataset(bad, "repo", "articles")

    def test_duplicate_new_ids_raise(self, hub):
        hub(_existing())
        bad = _new()
        bad.loc[1, "o:id"] = "1"
        with pytest.raises(DuplicateIdError):
            merge_with_hub_dataset(bad, "repo", "articles")

    def test_duplicate_hub_ids_raise(self, hub):
        dupes = _existing()
        dupes.loc[1, "o:id"] = "1"
        hub(dupes)
        with pytest.raises(DuplicateIdError):
            merge_with_hub_dataset(_new(), "repo", "articles")


class TestOuterMergeStaleRows:
    def test_stale_rows_kept_only_on_explicit_request(self, hub):
        hub(_existing(20))
        out = merge_with_hub_dataset(_new(20).iloc[:19], "repo", "references", how="outer", stale_rows="keep")
        assert len(out) == 20  # deleted Omeka item survives
        assert "20" in set(out["o:id"])
        deleted = out.set_index("o:id").loc["20"]
        assert deleted["title"] == "t20"
        assert not deleted["item_is_public"]

    def test_stale_rows_dropped_on_request(self, hub):
        hub(_existing(20))
        out = merge_with_hub_dataset(
            _new(20).iloc[:19], "repo", "references", how="outer", stale_rows="drop"
        )
        assert len(out) == 19
        assert "20" not in set(out["o:id"])

    def test_invalid_stale_rows_value(self, hub):
        hub(_existing())
        with pytest.raises(ValueError):
            merge_with_hub_dataset(_new(), "repo", "references", stale_rows="maybe")

    def test_kept_row_with_one_element_list_round_trips_through_arrow(self, monkeypatch):
        """A kept row's ``private_fields == ['OCR']`` used to be copied cell by
        cell through ``.at`` into a NaN cell, became a 0-d array, and Arrow
        refused the whole frame ("Only 1D arrays accepted")."""
        import pyarrow as pa
        from datasets import Dataset

        table = pa.table({
            "o:id": ["1", "2"], "title": ["a", "b"], "item_is_public": [True, True],
            "private_fields": pa.array([[], ["OCR"]], pa.list_(pa.string())),
            "OCR": ["one", "two"],
            "embedding_abstract": pa.array([[0.1], [0.2]], pa.list_(pa.float32())),
        })
        monkeypatch.setattr(hub_merge, "load_dataset", lambda *a, **k: Dataset(table))
        fresh = pd.DataFrame({
            "o:id": ["1"], "title": ["A"], "item_is_public": [True],
            "private_fields": [[]], "OCR": ["one"],
        })
        out = merge_with_hub_dataset(
            fresh, "repo", "references", how="outer", stale_rows="keep", allow_shrink=True,
        )
        kept = out.set_index("o:id").loc["2"]
        assert list(kept["private_fields"]) == ["OCR"]
        assert kept["title"] == "b" and kept["OCR"] == "two"
        assert not kept["item_is_public"]
        assert list(kept["embedding_abstract"]) == pytest.approx([0.2])
        assert out.set_index("o:id").loc["1", "item_is_public"]
        pa.Table.from_pandas(out, preserve_index=False)
        ds = Dataset.from_pandas(out, preserve_index=False)
        assert ds["private_fields"] == [[], ["OCR"]]

    def test_kept_rows_keep_their_merge_position(self, hub):
        hub(_existing(20))
        fresh = _new(20)
        fresh = fresh[fresh["o:id"] != "10"]
        out = merge_with_hub_dataset(fresh, "repo", "references", how="outer",
                                     stale_rows="keep")
        assert sorted(out["o:id"]) == sorted(_existing(20)["o:id"])
        assert out["o:id"].is_unique


class TestMergeSteps:
    def test_preserved_mapper_failure_is_private(self, hub):
        existing = _existing(2)
        existing["item_is_public"] = [True, True]
        hub(existing)
        fresh = _new(1)
        fresh["item_is_public"] = [True]
        out = merge_with_hub_dataset(
            fresh, "repo", "articles", preserve_existing_ids=["2"],
        ).set_index("o:id")
        assert not out.loc["2", "item_is_public"]
        assert out.loc["1", "item_is_public"]

    def test_preserving_a_row_absent_from_the_baseline_fails_closed(self, hub):
        hub(_existing(2))
        with pytest.raises(HubBaselineUnavailableError, match="absent from the Hub"):
            merge_with_hub_dataset(_new(2), "repo", "articles",
                                   preserve_existing_ids=["99"])

    def test_failed_media_on_a_new_item_aborts(self, hub):
        """docs/ingest-contract.md: a failed new item with no baseline still aborts."""
        hub(_existing(2))
        fresh = _new(3)
        fresh["thumbnail"] = ["a", "b", "fallback.jpg"]  # item 3 is new; its lookup failed
        with pytest.raises(HubBaselineUnavailableError, match="cannot be reconstructed"):
            merge_with_hub_dataset(fresh, "repo", "articles",
                                   preserve_fields_by_id={"3": {"thumbnail"}})

    def test_failed_media_with_an_empty_baseline_aborts(self, hub):
        hub(pd.DataFrame({"o:id": pd.Series([], dtype=str), "title": pd.Series([], dtype=str)}))
        with pytest.raises(HubBaselineUnavailableError, match="cannot be reconstructed"):
            merge_with_hub_dataset(_new(2), "repo", "articles",
                                   preserve_fields_by_id={"1": {"thumbnail"}})

    def test_failed_mapper_with_an_empty_baseline_aborts(self, hub):
        """#64: a first upload must not silently omit rows whose mapper failed."""
        hub(pd.DataFrame({"o:id": pd.Series([], dtype=str), "title": pd.Series([], dtype=str)}))
        with pytest.raises(HubBaselineUnavailableError, match="absent from the Hub"):
            merge_with_hub_dataset(_new(2), "repo", "articles",
                                   preserve_existing_ids=["3"])

    def test_empty_baseline_without_failures_still_initializes(self, hub):
        hub(pd.DataFrame({"o:id": pd.Series([], dtype=str), "title": pd.Series([], dtype=str)}))
        out = merge_with_hub_dataset(_new(2), "repo", "articles", preserve_fields_by_id={})
        assert len(out) == 2

    def test_preserved_rows_count_towards_the_shrink_guard(self, hub):
        hub(_existing(20))
        out = merge_with_hub_dataset(
            _new(10), "repo", "articles",
            preserve_existing_ids=[str(i) for i in range(11, 21)],
        )
        assert len(out) == 20

    def test_corrupt_baseline_ids_are_not_treated_as_empty(self, hub):
        hub(pd.DataFrame({"o:id": ["1", None], "title": ["a", "b"]}))
        with pytest.raises(HubBaselineUnavailableError, match="corrupt baseline"):
            merge_with_hub_dataset(_new(2), "repo", "articles")

    def test_declared_config_that_fails_to_load_is_never_initialized(self, monkeypatch):
        monkeypatch.setattr(
            hub_merge, "load_dataset", lambda *a, **k: (_ for _ in ()).throw(OSError("503"))
        )
        monkeypatch.setattr(hub_merge, "get_repo_configs", lambda *a, **k: {"articles"})
        with pytest.raises(HubBaselineUnavailableError, match="config exists"):
            merge_with_hub_dataset(_new(), "repo", "articles", allow_initialize=True)

    def test_duplicate_id_error_is_a_data_contract_error(self):
        from iwac_common.schema import DataContractError

        assert issubclass(DuplicateIdError, DataContractError)

    def test_revision_out_receives_the_baseline_sha(self, monkeypatch, hub):
        hub(_existing())
        monkeypatch.setattr(hub_merge, "get_repo_revision", lambda *a, **k: "sha-1")
        revision = {}
        merge_with_hub_dataset(_new(), "repo", "articles", revision_out=revision)
        assert revision == {"revision": "sha-1"}

    def test_preserve_derived_keeps_stale_values_but_reports_them(self, hub):
        hub(pd.DataFrame({"o:id": ["1"], "OCR": ["old"], "lemma_text": ["old"]}))
        stale = {}
        out = merge_with_hub_dataset(
            pd.DataFrame({"o:id": ["1"], "OCR": ["new"]}), "repo", "articles",
            derived_from={"OCR": ("lemma_text",)}, invalidate_derived=False, stale_out=stale,
        )
        assert out.iloc[0]["lemma_text"] == "old"
        assert stale == {"OCR": {"ids": ["1"], "derived": ["lemma_text"]}}


class TestSchemaStability:
    def test_hub_column_order_survives_an_upload(self, hub):
        existing = pd.DataFrame({
            "o:id": ["1", "2"],
            "pub_date": ["2001-01-01", "2002"],
            "hijri_year": pd.array([1421, None], dtype="Int64"),
            "title": ["a", "b"],
        })
        hub(existing)
        fresh = pd.DataFrame({
            "o:id": ["1", "2"], "title": ["A", "B"],
            "pub_date": ["2001-01-01", "2002"], "descriptionAI": ["x", "y"],
        })
        out = merge_with_hub_dataset(fresh, "repo", "articles")
        # hijri stays beside pub_date; the brand-new column follows its
        # mapper predecessor instead of the Hub-only block moving to the end.
        assert list(out.columns) == [
            "o:id", "pub_date", "descriptionAI", "hijri_year", "title"
        ]

    def test_stable_order_puts_a_leading_new_column_first(self):
        from iwac_common.hub_merge import stable_column_order

        assert stable_column_order(
            ["new", "o:id", "x"], ["o:id", "x"], ["new", "o:id"]
        ) == ["new", "o:id", "x"]

    def test_nullable_int_hub_column_is_not_turned_into_float(self, monkeypatch):
        import pyarrow as pa
        from datasets import Dataset

        table = pa.table({
            "o:id": ["1", "2"],
            "title": ["a", "b"],
            "lda_topic_id": pa.array([3, None], pa.int64()),
        })
        monkeypatch.setattr(hub_merge, "load_dataset", lambda *a, **k: Dataset(table))
        out = merge_with_hub_dataset(
            pd.DataFrame({"o:id": ["1", "2", "3"], "title": ["A", "B", "C"]}),
            "repo", "articles",
        )
        assert str(out["lda_topic_id"].dtype) == "Int64"
        assert out["lda_topic_id"].tolist()[0] == 3
        assert Dataset.from_pandas(out, preserve_index=False).features[
            "lda_topic_id"
        ].dtype == "int64"

    def test_pinned_revision_reuses_the_cache(self, monkeypatch):
        calls = []

        def fake_load(*args, **kwargs):
            calls.append(kwargs)
            return FakeDataset(_existing())

        monkeypatch.setattr(hub_merge, "load_dataset", fake_load)
        monkeypatch.setattr(hub_merge, "get_repo_revision", lambda *a, **k: "abc123")
        merge_with_hub_dataset(_new(), "repo", "articles", revision_out={})
        assert calls[0]["revision"] == "abc123"
        assert calls[0]["download_mode"] == "reuse_dataset_if_exists"


class TestStaleDerivedValues:
    DERIVED = {"OCR": ("embedding_OCR", "lemma_text", "nb_mots")}

    def _existing(self):
        return pd.DataFrame({
            "o:id": ["1", "2", "3"],
            "OCR": ["texte un", "texte deux", "texte  trois"],
            "embedding_OCR": [[0.1], [0.2], [0.3]],
            "lemma_text": ["un", "deux", "trois"],
        })

    def _fresh(self):
        return pd.DataFrame({
            "o:id": ["1", "2", "3", "4"],
            # 2 corrected; 3 only re-wrapped; 4 is new.
            "OCR": ["texte un", "texte deux corrigé", "texte trois", "nouveau"],
            "nb_mots": [2, 3, 2, 1],  # mapper-produced: fresh, never "stale"
        })

    def test_changed_text_is_reported_not_whitespace(self, hub):
        hub(self._existing())
        stale = {}
        out = merge_with_hub_dataset(
            self._fresh(), "repo", "articles", derived_from=self.DERIVED, stale_out=stale,
        )
        assert stale == {"OCR": {"ids": ["2"], "derived": ["embedding_OCR", "lemma_text"]}}
        # Default invalidates stale output.
        assert pd.isna(out.set_index("o:id").loc["2", "lemma_text"])

    def test_unwrapped_line_end_hyphen_is_a_change(self, hub):
        """#64: "organi-\\nsation" lemmatises as one word, "organi- sation" not."""
        hub(pd.DataFrame({
            "o:id": ["1", "2"],
            "OCR": ["une organi-\nsation", "une organi-\n  sation"],
            "lemma_text": ["organisation", "organisation"],
        }))
        stale = {}
        merge_with_hub_dataset(
            pd.DataFrame({"o:id": ["1", "2"],
                          "OCR": ["une organi- sation", "une organi-\r\nsation"]}),
            "repo", "articles", derived_from=self.DERIVED, stale_out=stale,
        )
        # 1 lost its line break; 2 only changed the whitespace around it.
        assert stale == {"OCR": {"ids": ["1"], "derived": ["lemma_text"]}}

    def test_invalidation_clears_only_the_changed_rows(self, hub):
        hub(self._existing())
        out = merge_with_hub_dataset(
            self._fresh(), "repo", "articles", derived_from=self.DERIVED,
            invalidate_derived=True,
        ).set_index("o:id")
        assert pd.isna(out.loc["2", "lemma_text"])
        assert out.loc["2", "embedding_OCR"] is None
        assert out.loc["1", "lemma_text"] == "un"
        assert list(out.loc["3", "embedding_OCR"]) == [0.3]
        assert out.loc["2", "nb_mots"] == 3

    def test_worklist_accumulates_across_runs(self, tmp_path, monkeypatch):
        import json

        from iwac_common.upload_runner import record_stale_derived

        monkeypatch.setenv("IWAC_STATE_DIR", str(tmp_path))
        record_stale_derived("o/r", "articles",
                             {"OCR": {"ids": ["2"], "derived": ["lemma_text"]}}, "sha1")
        path = record_stale_derived("o/r", "articles",
                                    {"OCR": {"ids": ["10"], "derived": ["lemma_text"]}}, "sha2")
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["columns"]["lemma_text"] == ["2", "10"]
        assert record["last_revision_before_push"] == "sha2"

    def test_every_derived_column_is_hub_only_somewhere(self):
        """A dependency on a mapper column would be meaningless (it is always
        fresh); the declared sources must be real mapper/Hub columns."""
        from iwac_common.schema import DERIVED_FROM, SUBSETS

        assert set(DERIVED_FROM) == set(SUBSETS)
        for config, mapping in DERIVED_FROM.items():
            for source, derived in mapping.items():
                assert source not in derived, (config, source)

    def test_language_change_invalidates_lemmas_and_provenance(self, hub):
        from iwac_common.schema import DERIVED_FROM

        hub(pd.DataFrame({
            "o:id": ["1"], "OCR": ["same text"], "language": ["English"],
            "lemma_text": ["text"], "lemma_text_input_hash": ["oldhash"],
            "lemma_text_config_hash": ["config"], "embedding_OCR": [[0.1]],
        }))
        out = merge_with_hub_dataset(pd.DataFrame({
            "o:id": ["1"], "OCR": ["same text"], "language": ["Français"],
        }), "repo", "articles", derived_from=DERIVED_FROM["articles"]).iloc[0]
        assert pd.isna(out["lemma_text"])
        assert pd.isna(out["lemma_text_input_hash"])
        assert pd.isna(out["lemma_text_config_hash"])
        assert list(out["embedding_OCR"]) == [0.1]

    def test_media_recovery_keeps_dependent_urls_and_restrictions(self, hub):
        hub(pd.DataFrame({
            "o:id": ["1"], "PDF": ["old.pdf"], "thumbnail": ["old.jpg"],
            "iiif_manifest": ["old.json"], "private_fields": [["PDF", "thumbnail"]],
        }))
        out = merge_with_hub_dataset(pd.DataFrame({
            "o:id": ["1"], "PDF": [""], "thumbnail": [""], "iiif_manifest": [""],
            "private_fields": [[]],
        }), "repo", "articles", preserve_fields_by_id={
            "1": ["PDF", "thumbnail", "iiif_manifest"],
        }).iloc[0]
        assert out["PDF"] == "old.pdf"
        assert out["thumbnail"] == "old.jpg"
        assert out["iiif_manifest"] == "old.json"
        assert out["private_fields"] == ["PDF", "iiif_manifest", "thumbnail"]

    def test_frozen_annotations_keep_known_private_field_policy(self, hub):
        hub(pd.DataFrame({
            "o:id": ["1"], "title": ["old"], "frozen_justification": ["private"],
            "private_fields": [["title", "frozen_justification"]],
        }))
        out = merge_with_hub_dataset(pd.DataFrame({
            "o:id": ["1"], "title": ["now public"], "private_fields": [[]],
        }), "repo", "articles").iloc[0]
        assert out["private_fields"] == ["frozen_justification"]

    def test_changed_model_label_invalidates_only_its_generation(self, hub):
        from iwac_common.schema import DERIVED_FROM
        from iwac_common.sentiment_panel import active_models, consensus_columns

        model = active_models()[0]
        own = consensus_columns(model.generation)
        source = model.column("polarite")
        baseline = {
            "o:id": ["1"], source: ["Positif"],
            own["consensus_polarite"]: ["Positif"],
            own["consensus_centralite"]: ["Central"],
            own["sentiment_disagreement"]: [0.5],
            own["instrument_id"]: ["instrument"],
            "consensus_polarite": ["Positif"], "consensus_g1_polarite": ["Négatif"],
        }
        hub(pd.DataFrame(baseline))
        out = merge_with_hub_dataset(pd.DataFrame({"o:id": ["1"], source: ["Négatif"]}),
                                     "repo", "articles", derived_from=DERIVED_FROM["articles"]).iloc[0]
        assert pd.isna(out[own["consensus_polarite"]])
        assert pd.isna(out[own["sentiment_disagreement"]])
        assert pd.isna(out[own["instrument_id"]])
        assert pd.isna(out["consensus_polarite"])
        assert out[own["consensus_centralite"]] == "Central"
        assert out["consensus_g1_polarite"] == "Négatif"

    def test_new_panel_member_invalidates_the_consensus_it_did_not_vote_in(self, hub):
        """A member's first upload brings columns the Hub never had; the stored
        consensus was computed without it, so rows it answered go stale."""
        from iwac_common.schema import DERIVED_FROM
        from iwac_common.sentiment_panel import active_models, consensus_columns

        newcomer = active_models()[-1]
        own = consensus_columns(newcomer.generation)
        source = newcomer.column("polarite")
        hub(pd.DataFrame({
            "o:id": ["1", "2"],
            own["consensus_polarite"]: ["Positif", "Neutre"],
            own["instrument_id"]: ["previous panel", "previous panel"],
        }))
        out = merge_with_hub_dataset(
            pd.DataFrame({"o:id": ["1", "2"], source: ["Négatif", ""]}),
            "repo", "articles", derived_from=DERIVED_FROM["articles"],
        ).set_index("o:id")
        assert pd.isna(out.at["1", own["consensus_polarite"]])
        assert pd.isna(out.at["1", own["instrument_id"]])
        # Where the newcomer did not answer, the old consensus still holds.
        assert out.at["2", own["consensus_polarite"]] == "Neutre"

    @pytest.mark.parametrize("change", ["text", "membership"])
    def test_neighbor_candidates_change_invalidates_every_query(self, hub, change):
        from iwac_common.schema import DERIVED_FROM

        hub(pd.DataFrame({
            "o:id": ["1", "2"], "OCR": ["one", "two"],
            "embedding_OCR": [[0.1], [0.2]], "related_articles": ["2:0.9", "1:0.9"],
        }))
        fresh = pd.DataFrame({"o:id": ["1", "2"], "OCR": ["changed", "two"]})
        if change == "membership":
            fresh = pd.DataFrame({"o:id": ["1"], "OCR": ["one"]})
        out = merge_with_hub_dataset(fresh, "repo", "articles", allow_shrink=True,
                                     derived_from=DERIVED_FROM["articles"])
        assert out["related_articles"].isna().all()


def test_visibility_flip_invalidates_neighbour_lists():
    import pandas as pd

    from iwac_common.hub_merge import _visibility_changed

    base = pd.DataFrame({"o:id": ["1", "2"], "item_is_public": [True, True]})
    assert not _visibility_changed(base, base.copy())
    assert _visibility_changed(base.assign(item_is_public=[True, False]), base)
    assert _visibility_changed(base.drop(columns="item_is_public"), base)
