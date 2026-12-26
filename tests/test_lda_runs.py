"""Whole LDA runs through the CLI: which model, which rows, what is pushed.

The Hub is a dict of small synthetic subsets; everything else is the real
fit, sweep and prediction path.
"""
from __future__ import annotations

import json
import random
import shutil
import sys

import pytest
from datasets import Dataset

from iwac_common.paths import sha256_file
from iwac_pipeline.analyses import topic_prevalence as prevalence
from iwac_pipeline.processing.lda_topic_modeling import lda_topic_modeling as cli
from iwac_pipeline.processing.lda_topic_modeling.artifacts import (
    frozen_preprocessing, load_preprocessing, resolve_bundle,
)

THEMES = ("imam mosquée prière sermon fidèle minaret".split(), "école élève maître classe leçon cahier".split())
FR, EN = "le de et la dans pour " * 8, "the of and to in that " * 8
FAST = ("--num-topics", "2", "--passes", "1", "--iterations", "20", "--no-below", "1", "--no-above", "1.0",
        "--skip-coherence")
TOPIC_COLUMNS = ("lda_topic_id", "lda_topic_prob", "lda_topic_label", "lda_topic_topk")


def _rows(n, language="Français", prefix="", words=30, **extra):
    rng = random.Random(7)
    return [{"o:id": f"{prefix}{i}", "title": f"Titre {i}", "language": language, "pub_date": "2000",
             "country": "Bénin", "newspaper": "Islam Hebdo", "newspaper_ids": "1",
             "lemma_nostop": " ".join(rng.choices(THEMES[i % 2], k=words)),
             "lemma_text": FR if language == "Français" else EN, **extra} for i in range(n)]


class Hub:
    def __init__(self, monkeypatch, tmp_path):
        self.monkeypatch, self.workspace, self.pushes = monkeypatch, tmp_path, []
        self.data = {name: Dataset.from_list(_rows(12)) for name in ("articles", "publications", "documents")}
        self.data["references"] = Dataset.from_list(_rows(12) + _rows(12, "Anglais", "en"))
        monkeypatch.setenv("IWAC_WORK_DIR", str(tmp_path))
        monkeypatch.setattr(cli, "ensure_hf_token", lambda **kwargs: "test-token")
        monkeypatch.setattr(cli, "load_hub_dataset", lambda repo, config, **kwargs: self.data[config])
        monkeypatch.setattr(cli, "load_hub_columns",
                            lambda repo, config, *, columns, **kwargs: self.data[config].to_pandas()[columns])
        monkeypatch.setattr(cli, "push_dataset", self._push)

    def _push(self, dataset, *, config_name, commit_message, **kwargs):
        self.data[config_name] = dataset
        self.pushes.append(commit_message)
        return True

    def small_vocabulary(self):
        """Lower the production floors that a toy press vocabulary cannot reach."""
        self.monkeypatch.setattr(cli, "MIN_GATE_REFERENCE_DOCUMENTS", 1, raising=False)
        self.monkeypatch.setattr(cli, "MIN_GATE_REFERENCE_TYPES", 1, raising=False)

    def run(self, config, mode, *argv):
        self.monkeypatch.setattr(sys, "argv", ["lda", "--repo", "test/repo", "--yes", "--config", config,
                                               "--mode", mode, *argv])
        assert cli.main() == 0
        return self.data[config]

    def params(self, root):
        return load_preprocessing(resolve_bundle(self.workspace / root)[0])[1]


@pytest.fixture
def hub(monkeypatch, tmp_path):
    return Hub(monkeypatch, tmp_path)


# ── Which model a run reads and replaces ───────────────────────────


@pytest.mark.parametrize("mode", ["fit", "predict"])
@pytest.mark.parametrize("config, language", [("documents", "Français"), ("publications", "Anglais")])
def test_a_subset_or_language_without_preset_needs_a_model_path(hub, mode, config, language):
    with pytest.raises(SystemExit, match="--model-path"):
        hub.run(config, mode, "--language", language, *(FAST if mode == "fit" else ()))
    assert not list(hub.workspace.iterdir())


def test_the_batch_size_follows_the_preset_of_each_model(hub):
    def recorded(root):
        return hub.params(root)["lda"]["chunksize"]

    hub.run("references", "fit", *FAST)
    hub.run("references", "fit", "--language", "Anglais", *FAST)
    assert recorded("lda_model_references") == 1024
    assert recorded("lda_model_references_en") == 2000  # not inherited from the French preset
    hub.run("references", "fit", *FAST, "--chunksize", "7")
    assert recorded("lda_model_references") == 7


def test_a_fit_never_replaces_another_models_pointer(hub):
    hub.run("articles", "fit", *FAST)
    pointer = (hub.workspace / "lda_model" / "current.json").read_bytes()
    root = ("--model-path", str(hub.workspace / "lda_model"))
    for argv in (("documents", "fit"), ("references", "fit", "--language", "Anglais")):
        with pytest.raises(SystemExit, match="config='articles'"):
            hub.run(*argv, *root, *FAST)
    assert (hub.workspace / "lda_model" / "current.json").read_bytes() == pointer
    hub.run("articles", "fit", *FAST, "--passes", "2")  # its own refit still moves it
    assert (hub.workspace / "lda_model" / "current.json").read_bytes() != pointer


def test_prediction_refuses_a_model_of_another_subset_or_language(hub):
    hub.run("articles", "fit", *FAST)
    hub.run("references", "fit", "--language", "Anglais", *FAST)
    pushes = len(hub.pushes)
    with pytest.raises(SystemExit, match="config='articles'"):
        hub.run("documents", "predict", "--model-path", str(hub.workspace / "lda_model"))
    with pytest.raises(SystemExit, match="language='Anglais'"):
        hub.run("references", "predict", "--model-path", str(hub.workspace / "lda_model_references_en"))
    assert len(hub.pushes) == pushes and "lda_topic_id" not in hub.data["documents"].column_names


def _as_legacy(hub, *drop):
    """Turn the press bundle into a pre-bundle model directory lacking the record *drop* names."""
    bundle, _ = resolve_bundle(hub.workspace / "lda_model")
    root = hub.workspace / "legacy"
    shutil.copytree(bundle, root)
    (root / "bundle.json").unlink()
    params = json.loads((root / "training_parameters.json").read_text(encoding="utf-8"))
    for section, key in drop:
        del (params[section] if section else params)[key]
    (root / "training_parameters.json").write_text(json.dumps(params), encoding="utf-8")
    return ("--model-path", str(root))


def test_a_model_without_a_recorded_subset_needs_the_legacy_opt_in(hub):
    before = hub.run("articles", "fit", *FAST)["lda_topic_id"]
    root = _as_legacy(hub, ("extra", "config_name"))
    with pytest.raises(SystemExit, match="does not record"):
        hub.run("articles", "predict", *root)
    assert hub.run("articles", "predict", *root, "--allow-legacy-preprocessing")["lda_topic_id"] == before
    # A refit is the upgrade path, so it may replace such a model.
    hub.run("articles", "fit", *root, *FAST)
    assert hub.params("legacy")["extra"]["config_name"] == "articles"


def test_legacy_labels_match_the_saved_ones(hub):
    before = hub.run("articles", "fit", *FAST)["lda_topic_label"]
    root = _as_legacy(hub, (None, "topic_labels"))
    assert hub.run("articles", "predict", *root)["lda_topic_label"] == before


def test_legacy_labels_pass_model_language_to_get_topic_label(monkeypatch):
    from types import SimpleNamespace

    seen = []
    monkeypatch.setattr(cli, "compute_corpus_word_probs", lambda dictionary: None)
    monkeypatch.setattr(
        cli, "get_topic_label",
        lambda lda_model, tid, **kwargs: seen.append(kwargs.get("language")) or f"T{tid}",
    )
    fake_model = SimpleNamespace(
        lda_model=object(),
        dictionary=object(),
        num_topics=2,
        params={},
        preprocessing={"language": "Anglais"},
    )
    assert cli._legacy_labels(fake_model, cli.logging.getLogger(__name__)) == {0: "T0", 1: "T1"}
    assert seen == ["Anglais", "Anglais"]


# ── Trials ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("flags, reason, documents", [
    (("--max-documents", "6"), "--max-documents", 6), (("--no-push",), "--no-push", 12)])
def test_a_trial_fit_pushes_nothing_and_leaves_the_published_model(hub, flags, reason, documents):
    hub.run("articles", "fit", *FAST)
    root = hub.workspace / "lda_model"
    pointer, published = (root / "current.json").read_bytes(), hub.data["articles"]
    predictions = len(list((root / "predictions").iterdir()))
    hub.run("articles", "fit", *FAST, *flags)
    assert len(hub.pushes) == 1 and hub.data["articles"] is published
    assert (root / "current.json").read_bytes() == pointer
    assert len(list((root / "predictions").iterdir())) == predictions

    extra = hub.params("lda_model/trials")["extra"]
    assert extra["trial"]["reason"] == reason and len(extra["training_document_ids"]) == documents
    assert "trial" not in hub.params("lda_model")["extra"]
    manifest = json.loads(next((root / "trials" / "predictions").glob("*/lda_topic_modeling.manifest.json"))
                          .read_text(encoding="utf-8"))
    assert manifest["inputs"]["pushed"] is False and manifest["inputs"]["trial"]["reason"] == reason

    trial = ("--model-path", str(root / "trials"))
    with pytest.raises(SystemExit, match="trial fit"):
        hub.run("articles", "predict", *trial)
    hub.run("articles", "predict", *trial, "--no-push")
    assert len(hub.pushes) == 1


def test_prediction_without_push_still_exports(hub):
    hub.run("articles", "fit", *FAST)
    hub.run("articles", "predict", "--no-push")
    assert len(hub.pushes) == 1
    assert len(list((hub.workspace / "lda_model" / "predictions").glob("*/doc_topics.parquet"))) == 2


def test_noop_predict_skips_hub_push_and_records_unpushed(hub):
    hub.run("articles", "fit", *FAST)
    assert len(hub.pushes) == 1
    hub.run("articles", "predict")
    assert len(hub.pushes) == 1
    runs = sorted((hub.workspace / "lda_model" / "predictions").iterdir())
    assert len(runs) == 2
    manifest = json.loads((runs[-1] / "lda_topic_modeling.manifest.json").read_text(encoding="utf-8"))
    assert manifest["inputs"]["pushed"] is False
    assert manifest["inputs"]["changed_rows"] == 0


def test_failed_push_records_pushed_false_in_manifest(hub, monkeypatch):
    monkeypatch.setattr(cli, "push_dataset", lambda *a, **k: False)
    monkeypatch.setattr(sys, "argv", ["lda", "--repo", "test/repo", "--yes", "--config", "articles",
                                      "--mode", "fit", *FAST])
    assert cli.main() == 1
    run = next((hub.workspace / "lda_model" / "predictions").iterdir())
    manifest = json.loads((run / "lda_topic_modeling.manifest.json").read_text(encoding="utf-8"))
    assert manifest["inputs"]["pushed"] is False


@pytest.mark.parametrize("flag", ["--topic-label-words", "--max-documents"])
def test_prediction_rejects_fit_settings(hub, flag):
    hub.run("articles", "fit", *FAST)
    with pytest.raises(ValueError, match=flag):
        hub.run("articles", "predict", flag, "3")


# ── Row selection ──────────────────────────────────────────────────


def test_language_guard_rows_get_no_topic_in_fit_prediction_and_prevalence(hub):
    rows = _rows(12)
    rows[3]["lemma_text"] = EN  # catalogued French, reads as English
    hub.data["references"] = Dataset.from_list(rows)
    result = hub.run("references", "fit", *FAST)
    extra = hub.params("lda_model_references")["extra"]
    assert "3" not in extra["training_document_ids"]
    assert list(extra["language_guard_exclusions"]) == ["3"]
    # The guard is not the reviewed registry: every record keeps them apart.
    assert extra["topic_model_exclusions"] == {}
    assert "1 language-guard row(s)" in hub.pushes[-1] and "reviewed exclusion" not in hub.pushes[-1]
    run = next((hub.workspace / "lda_model_references" / "predictions").iterdir())
    metadata = json.loads((run / "doc_topics.metadata.json").read_text(encoding="utf-8"))
    assert metadata["excluded_document_ids"] == [] and metadata["language_guard_document_ids"] == ["3"]
    inputs = json.loads((run / "lda_topic_modeling.manifest.json").read_text(encoding="utf-8"))["inputs"]
    assert inputs["topic_model_exclusions"] == {} and list(inputs["language_guard_exclusions"]) == ["3"]

    assert [result[c][3] for c in TOPIC_COLUMNS] == [None] * 4
    assert result["lda_model_name"][3] == resolve_bundle(hub.workspace / "lda_model_references")[1]
    assigned = [t is not None for t in result["lda_topic_id"]]
    assert assigned.count(False) == 1

    frame = result.to_pandas()
    frame.attrs["iwac_source_revision"] = "r"
    hub.monkeypatch.setattr(prevalence, "load_subset_dataframe",
                            lambda *a, columns, **kw: frame[[c for c in columns if c in frame]])
    hub.monkeypatch.setattr(sys, "argv", ["prevalence", "--repo", "test/repo", "--source", "csv", "--config",
                                          "references", "--bootstrap", "0", "--min-docs-year", "1",
                                          "--output-dir", str(hub.workspace / "out")])
    prevalence.main()
    summary = json.loads((hub.workspace / "out" / "topic_prevalence_summary.json").read_text(encoding="utf-8"))
    assert summary["docs_used"] == sum(assigned)
    assert summary["docs_excluded_by_language_guard"] == 1 and summary["docs_excluded_by_registry"] == 0


def test_a_second_edition_is_left_out_of_training_but_assigned(hub):
    rows = _rows(12, words=60)
    rows[5]["lemma_nostop"] = rows[4]["lemma_nostop"] + " préface nouvelle édition augmentée"
    hub.data["references"] = Dataset.from_list(rows)
    result = hub.run("references", "fit", *FAST)
    extra = hub.params("lda_model_references")["extra"]
    assert extra["edition_duplicates"] == {"5": ["4"]}
    assert "5" not in extra["training_document_ids"] and "4" in extra["training_document_ids"]
    assert result["lda_topic_id"][5] is not None


# ── Text gates ─────────────────────────────────────────────────────


def test_sweep_learns_boilerplate_from_the_training_side_only(hub):
    hub.small_vocabulary()
    rows = _rows(20, words=60)
    for row in rows:
        row["lemma_nostop"] += f" marque{row['o:id']}"
    hub.data["publications"] = Dataset.from_list(rows)
    learned = []
    detect = cli.detect_boilerplate
    hub.monkeypatch.setattr(cli, "detect_boilerplate",
                            lambda texts, titles, **kw: learned.append(list(texts)) or detect(texts, titles, **kw))
    hub.monkeypatch.setattr(cli, "find_optimal_topics", lambda *a, **kw: (2, [{"k": 2, "c_v": 0.2}]))
    hub.run("publications", "fit", *FAST, "--sweep-only", "--holdout", "0.3")
    report = json.loads(next((hub.workspace / "lda_model_publications" / "sweeps").glob("*/sweep_report.json"))
                        .read_text(encoding="utf-8"))
    held = report["evaluation_split"]["holdout_document_ids"]
    assert held and len(learned) == 1
    seen = " ".join(learned[0]).split()
    assert not [oid for oid in held if f"marque{oid}" in seen]
    assert len(learned[0]) == len(report["evaluation_split"]["train_document_ids"])


@pytest.mark.parametrize("lemmas", ["empty", "few"])
def test_an_implausible_press_vocabulary_stops_the_periodical_fit(hub, lemmas):
    if lemmas == "empty":
        hub.data["articles"] = Dataset.from_list([{**row, "lemma_nostop": None} for row in _rows(12)])
    with pytest.raises(ValueError, match="Passage gate: 'articles' gives"):
        hub.run("publications", "fit", *FAST)
    assert not hub.pushes


def test_the_french_passage_gate_is_not_applied_to_another_language(hub):
    hub.small_vocabulary()
    hub.data["publications"] = Dataset.from_list(_rows(12, "Anglais"))
    root = ("--model-path", str(hub.workspace / "english"))
    hub.run("publications", "fit", "--language", "Anglais", *root, *FAST)
    gates = hub.params("english")["preprocessing"]
    assert "passage_gate" not in gates
    hub.data["publications"] = Dataset.from_list(_rows(12))
    hub.run("publications", "fit", *FAST)
    assert hub.params("lda_model_publications")["preprocessing"]["passage_gate"]["vocabulary"]


def test_moved_stopwords_leave_a_fitted_bundle_alone(hub):
    """A bundle keeps the tiers it was fitted with, whatever the code says now."""
    hub.monkeypatch.setattr(cli, "modeling_stopwords", lambda language: {"contre", "porter"})
    hub.run("articles", "fit", *FAST)
    hub.monkeypatch.undo()
    bundle, _ = resolve_bundle(hub.workspace / "lda_model")
    files = {p.name: sha256_file(p) for p in bundle.iterdir() if p.is_file()}
    saved, _ = load_preprocessing(bundle)
    assert {"contre", "porter"} <= set(saved["stopwords"])
    assert "contre" not in frozen_preprocessing(cli.modeling_stopwords("Français"), "Français", None)["stopwords"]
    model = cli.FrozenModel.load(hub.workspace / "lda_model")
    assert model.tokenize("lutte contre terrorisme") == ["lutte", "terrorisme"]
    assert files == {p.name: sha256_file(p) for p in bundle.iterdir() if p.is_file()}
