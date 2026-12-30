"""Computed columns of ``audiovisual`` describe the speech, not the apparatus."""

from __future__ import annotations

import pytest

import calculate_lexical_richness as lex
import calculate_word_count as wc
import semantic_embedding as emb
from iwac_common.enrichment import config_fingerprint
from iwac_common.schema import DERIVED_FROM, SUBSETS
from iwac_common.transcripts import analysis_text, spoken_text, text_preparation

NOTE = "[passage non transcrit : autre langue ou inaudible]"


@pytest.mark.parametrize(("raw", "spoken"), [
    (f"[00:00:00] Bonjour à tous.\n\n[00:00:05] {NOTE}\n\n[00:01:00] Merci.", "Bonjour à tous.\nMerci."),
    ("[00:00:02] [passage en arabe non transcrit]", ""),
    ("=====\n[Part 1]\n=====\n\n[Segment 1/3 | 00:00:00–00:20:00]\n[Speaker seg1-spk:0]\nYa yan uwa",
     "Ya yan uwa"),
    ("[00:01:12] Arounan Guigma : [en mooré] Incha Allah", "Incha Allah"),
    ("[00:00:00] Speaker 1: [music] L'information", "L'information"),
    ("[00:00:09] Mme SINKA Kady DRAME : Nous rendons grâce", "Nous rendons grâce"),
    ("[00:15:50] [inaudible 00:15:50] vous parler des époux", "vous parler des époux"),
    # Speech that opens with a colon stays.
    ("[00:00:10] Objectif : renforcer la paix.", "Objectif : renforcer la paix."),
    ("[00:00:10] Allah dit : Craignez-moi.", "Allah dit : Craignez-moi."),
    ("[00:00:10] Il est 10 h 30 : on commence.", "Il est 10 h 30 : on commence."),
    ("", ""), (None, ""),
])
def test_spoken_text(raw, spoken):
    assert spoken_text(raw) == spoken
    assert spoken_text(spoken) == spoken


def test_other_subsets_are_untouched():
    text = "[00:00:00] Jean Dupont : =====\n====="
    assert analysis_text(text, "articles") == text
    assert analysis_text(None, "documents") is None
    assert text_preparation("articles") == {} == text_preparation(None)
    # Their stored values stay valid: same settings, same hash.
    assert lex.metric_settings(50, "articles") == lex.metric_settings(50)
    assert emb.embedding_settings("articles") == emb.embedding_settings()


def _count(config_name, **stored):
    batch = {"OCR": [f"[00:00:00] Bonjour à tous. {NOTE}"], "language": ["Français"], **stored}
    return wc.add_word_count_batch(batch, text_col="OCR", count_col="nb_mots",
                                   update_mode="missing", config_name=config_name)


def test_word_count_recomputes_a_transcript_counted_before():
    old = _count(None)
    assert old["nb_mots"] == [13]
    stored = {k: v for k, v in old.items() if k.startswith("nb_mots")}
    new = _count("audiovisual", **stored)
    assert new["nb_mots"] == [3]
    assert new["nb_mots_config_hash"] != [wc.WORD_COUNT_CONFIG]
    # Current now: a second pass keeps the stored count.
    kept = {k: v for k, v in new.items() if k.startswith("nb_mots")} | {"nb_mots": [99]}
    assert _count("audiovisual", **kept)["nb_mots"] == [99]


def test_transcripts_get_mattr_of_the_speech_and_no_readability():
    lines = [f"Le reportage numéro {i} parle de la paix et du vivre ensemble au pays." for i in range(30)]
    timed = "\n\n".join(f"[00:00:{i:02d}] {line}" for i, line in enumerate(lines))

    def run(text, config_name):
        counters = {}
        out = lex.compute_metrics_batch(
            {"OCR": [text], "language": ["Français"]}, text_col="OCR",
            richness_col="Richesse_Lexicale_OCR", readability_col="Lisibilite_OCR",
            update_mode="all", window_size=50, error_counter=counters, config_name=config_name)
        return out["Richesse_Lexicale_OCR"][0], out["Lisibilite_OCR"][0], counters

    richness, readability, counters = run(timed, "audiovisual")
    plain_richness, plain_readability, _ = run("\n".join(lines), "articles")
    assert richness == pytest.approx(plain_richness)
    assert readability is None and plain_readability is not None
    assert counters["readability_transcript"] == 1


def test_lemmas_and_vectors_read_the_spoken_text(tmp_path):
    import spacy
    from datasets import Dataset

    import lemmatize_update_hf as lemma

    ds = Dataset.from_dict({
        "o:id": ["1", "2"], "title": ["a", "b"], "language": ["Français", "Français"],
        "OCR": [f"[00:00:00] Bonjour Ouagadougou. {NOTE}", f"[00:00:00] {NOTE}"]})
    out = lemma.lemmatise_dataset(
        ds, spacy.blank("fr"), text_col="OCR", lemma_col="lemma_text", clean_col="lemma_nostop",
        process_choice="missing", cache_file=tmp_path / "c.sqlite3", language_filter="Français",
        config_name="audiovisual")
    assert out["lemma_text"][:] == ["bonjour ouagadougou", ""]
    assert out["OCR"][:] == ds["OCR"][:]

    plan = emb.plan_rows(ds, "OCR", "embedding_OCR", "missing", "configuration", "audiovisual")
    assert plan.texts == ["Bonjour Ouagadougou.", ""]
    assert plan.indices == [0]  # a transcript of notes alone has nothing to embed


def test_audiovisual_vectors_are_declared_and_invalidated():
    assert SUBSETS["audiovisual"].embedding_columns == {"embedding_OCR": emb.DIMENSION}
    assert emb.CONFIG_SETTINGS["audiovisual"][:2] == ("OCR", "embedding_OCR")
    for source in ("OCR", "title"):
        assert {"embedding_OCR", "embedding_OCR_input_hash"} <= set(DERIVED_FROM["audiovisual"][source])
    assert config_fingerprint(emb.embedding_settings("audiovisual")) != config_fingerprint(
        emb.embedding_settings("documents"))
