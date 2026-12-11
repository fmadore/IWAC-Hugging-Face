"""LDA input gates (issues #62 and #63)."""
from __future__ import annotations

from iwac_pipeline.processing.lda_topic_modeling.artifacts import (
    frozen_preprocessing, prediction_tokenizer_kwargs, text_gate,
)
from iwac_pipeline.processing.lda_topic_modeling.gates import (
    TextGate, detect_boilerplate, edition_duplicates, language_mismatch, passage_gate,
    reference_vocabulary, strip_boilerplate, text_gate_settings,
)
from iwac_pipeline.processing.lda_topic_modeling.modeling import tokenize_for_prediction

MAST = "hebdomadaire béninois information analyse publicités dédié actualite islamique"


def _issues(title, n, body):
    return [f"{MAST} {body} numéro{i}" for i in range(n)], [title] * n


def test_boilerplate_needs_half_the_issues_of_a_title_with_enough_issues():
    texts, titles = _issues("Islam Hebdo", 12, "imam mosquée prière")
    small, small_titles = _issues("Petit", 3, "imam")
    found = detect_boilerplate(texts + small, titles + small_titles, n=6, min_share=0.5, min_issues=10)
    assert list(found) == ["Islam Hebdo"]
    assert ["hebdomadaire", "béninois", "information", "analyse", "publicités", "dédié"] in found["Islam Hebdo"]
    # A sequence in under half the issues is not boilerplate.
    rare = detect_boilerplate([f"x{i} grand imam conférence ramadan tabaski maouloud" if i < 5 else f"y{i}"
                               for i in range(12)], ["T"] * 12)
    assert rare == {}


def test_strip_boilerplate_removes_covered_tokens_and_keeps_content():
    tokens = (MAST + " imam mosquée").split()
    grams = frozenset({tuple(MAST.split()[i:i + 6]) for i in range(len(MAST.split()) - 5)})
    assert strip_boilerplate(tokens, grams, 6) == ["imam", "mosquée"]
    assert strip_boilerplate(["imam"], grams, 6) == ["imam"]


def test_passage_gate_drops_damaged_passages_and_judges_short_tails_with_their_neighbour():
    vocab = frozenset({"imam", "mosquée"})
    clean = ["imam", "mosquée"] * 5          # 10 tokens, 0% OOV
    damaged = ["xq", "zz"] * 5                # 10 tokens, 100% OOV
    kept, n, dropped = passage_gate(clean + damaged + clean, vocab, 10, 0.3)
    assert (n, dropped) == (3, 1) and kept == clean + clean
    # A 3-token damaged tail merges into the clean passage before it (3/13 < 0.3).
    kept, n, dropped = passage_gate(clean + ["xq"] * 3, vocab, 10, 0.3)
    assert (n, dropped) == (1, 0) and len(kept) == 13


def test_text_gate_is_frozen_in_preprocessing_and_applied_at_prediction():
    gates = text_gate_settings(
        boilerplate={"Islam Hebdo": [MAST.split()[:6]]}, vocabulary=["imam", "mosquée", "prière"],
        vocabulary_source={"subset": "articles"}, passage_words=4, max_oov_share=0.5)
    pre = frozen_preprocessing(set(), "Français", 1000, phrase_min_docs=2, text_gates=gates)
    assert pre["version"] == 3 and pre["passage_gate"]["vocabulary"] == ["imam", "mosquée", "prière"]
    assert frozen_preprocessing(set(), "Français", 1000, phrase_min_docs=2)["version"] == 2
    kwargs = prediction_tokenizer_kwargs(pre)
    assert isinstance(kwargs["text_gate"], TextGate)
    text = " ".join(MAST.split()[:6]) + " imam mosquée prière imam xq zz yy ww"
    assert tokenize_for_prediction(text, phraser=None, **kwargs) == ["imam", "mosquée", "prière", "imam"]
    assert text_gate(frozen_preprocessing(set(), "Français", None)) is None


def test_reference_vocabulary_counts_documents_not_occurrences():
    assert reference_vocabulary(["imam imam imam", "imam mosquée", "mosquée"], min_docs=2) == ["imam", "mosquée"]


def test_language_guard_flags_only_clear_disagreement():
    french = " ".join(["le", "de", "et", "la", "un", "être", "avoir", "dans"] * 4 + ["menace", "terroriste"])
    english = " ".join(["the", "of", "and", "be", "to", "in", "that", "for"] * 4 + ["threat"])
    assert language_mismatch(french, "Anglais") and not language_mismatch(french, "Français")
    assert language_mismatch(english, "Français") and not language_mismatch(english, "Anglais")
    assert not language_mismatch("le de the", "Anglais")          # too few function words
    assert not language_mismatch(french, "Ewe")                   # no list: never flagged
    assert not language_mismatch(None, "Anglais")


def test_edition_duplicates_drop_a_volume_beside_its_chapters_and_a_second_edition():
    ch1 = " ".join(f"alpha{i}" for i in range(60))
    ch2 = " ".join(f"beta{i}" for i in range(60))
    volume = ch1 + " " + ch2 + " " + " ".join(f"intro{i}" for i in range(10))
    edition_a = " ".join(f"gamma{i}" for i in range(80))
    edition_b = edition_a + " " + " ".join(f"preface{i}" for i in range(8))
    other = " ".join(f"delta{i}" for i in range(50)) + " " + " ".join(f"gamma{i}" for i in range(12))
    dropped = edition_duplicates(["vol", "c1", "c2", "ea", "eb", "ot"],
                                 [volume, ch1, ch2, edition_a, edition_b, other], n=5, min_containment=0.5)
    # "ot" shares a passage with both editions but under half its text: kept.
    assert dropped == {"eb": ["ea"], "vol": ["c1", "c2"]}


def test_lambda_relevance_comes_from_cli_then_preset_then_default(monkeypatch):
    import logging

    from iwac_pipeline.processing.lda_topic_modeling import lda_topic_modeling as cli
    from iwac_pipeline.processing.lda_topic_modeling.constants import CONFIG_PRESETS, DEFAULT_LAMBDA_RELEVANCE

    def settings(*argv):
        monkeypatch.setattr("sys.argv", ["lda", "--config", "articles", "--mode", "fit", *argv])
        args = cli.build_arg_parser().parse_args()
        return cli.resolve_settings(args, "articles", "fit", logging.getLogger("t")).lambda_relevance

    assert settings() == DEFAULT_LAMBDA_RELEVANCE
    assert settings("--lambda-relevance", "0.8") == 0.8
    monkeypatch.setitem(CONFIG_PRESETS, "articles", {**CONFIG_PRESETS["articles"], "lambda_relevance": 0.7})
    assert settings() == 0.7


def test_french_function_words_are_stopwords_for_the_english_model_only():
    from iwac_pipeline.processing.lda_topic_modeling.constants import (
        LANGUAGE_PRE_PHRASE_ADDITIONS, modeling_stopwords,
    )

    english, french = modeling_stopwords("Anglais"), modeling_stopwords("Français")
    assert {"de", "d'un", "d'une", "la"} <= english
    assert not {"d'un", "d'une"} & french
    # The added list holds no word that is also English.
    assert not {"son", "possible", "certain", "different", "comment"} & LANGUAGE_PRE_PHRASE_ADDITIONS["Anglais"]
