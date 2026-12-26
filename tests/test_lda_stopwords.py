"""Stopword handling in the LDA pipeline.

The point of these tests is the *ordering* of the two filters. Modeling
stopwords run before gensim's phrase detection so an artefact cannot glue
itself to a real word; fragment stopwords run after it so a compound built
on a fragment survives. Get the order backwards and you either keep
"scanned_camscanner_organisation_pionnier" or lose "al_azhar".
"""

import pytest

from lda_topic_modeling.constants import (
    ARTIFACT_LABEL_STOPWORDS,
    CONFIG_PRESETS,
    preset_model_path,
    resolve_preset,
    DOMAIN_STOPWORDS,
    FRAGMENT_STOPWORDS,
    JUNK_COMPOUND_STOPWORDS,
    POST_PHRASE_STOPWORDS,
    modeling_stopwords,
)
from lda_topic_modeling.modeling import (
    _contains_artifact,
    _normalize_token,
    drop_fragments,
    tokenize_documents,
    tokenize_for_prediction,
)


class TestDigitisationArtifacts:
    def test_camscanner_watermark_is_a_modeling_stopword(self):
        # Pre-phrase, so "Scanned by CamScanner" cannot form a compound with
        # the words its page footer happens to sit next to.
        assert "camscanner" in DOMAIN_STOPWORDS
        assert "scanned" in DOMAIN_STOPWORDS

    def test_watermark_dropped_before_phrase_detection(self):
        docs = ["mémoire maîtrise scanned camscanner islam"] * 30
        tokenized, _ = tokenize_documents(docs, stopwords=set(DOMAIN_STOPWORDS))
        flat = {t for doc in tokenized for t in doc}
        assert not any("camscanner" in t or "scanned" in t for t in flat)
        assert "islam" in flat

    def test_scanner_verb_is_not_a_stopword(self):
        # French "scanner" (medical) and "scandale" must not be collateral.
        assert "scanner" not in DOMAIN_STOPWORDS
        assert "scan" not in DOMAIN_STOPWORDS


class TestFragmentStopwords:
    def test_bare_fragment_dropped_compound_kept(self):
        tokens = ["al", "al_azhar", "el", "el_hadj", "page", "page_facebook"]
        assert drop_fragments(tokens) == ["al_azhar", "el_hadj", "page_facebook"]

    def test_fragments_are_not_modeling_stopwords(self):
        # In the pre-phrase set they would be stripped before phrasing and
        # the compounds could never form in the first place. English "an" is
        # an article in the English model, where pre-phrase removal is right.
        french = modeling_stopwords("Français")
        for frag in FRAGMENT_STOPWORDS:
            assert frag not in french
        assert FRAGMENT_STOPWORDS & modeling_stopwords("Anglais") == {"an", "at", "contre"}

    # Joining is driven by an explicit collocation rather than gensim's
    # statistics: the invariant under test is the ORDER of the passes, and a
    # toy corpus is too small to make Phrases fire predictably.
    COLLOC = [("al", "azhar")]

    def test_compound_survives_the_full_training_tokenizer(self):
        docs = ["al azhar université al islam"]
        tokenized, _ = tokenize_documents(
            docs,
            stopwords=set(DOMAIN_STOPWORDS),
            detect_phrases=False,
            custom_collocations=self.COLLOC,
        )
        assert tokenized[0] == ["al_azhar", "université", "islam"]

    def test_prediction_mirrors_training(self):
        docs = ["al azhar université al islam"]
        tokenized, _ = tokenize_documents(
            docs,
            stopwords=set(DOMAIN_STOPWORDS),
            detect_phrases=False,
            custom_collocations=self.COLLOC,
        )
        predicted = tokenize_for_prediction(
            docs[0], set(DOMAIN_STOPWORDS), None, custom_collocations=self.COLLOC
        )
        assert predicted == tokenized[0]


class TestJunkCompounds:
    def test_apparatus_compound_dropped_real_one_kept(self):
        tokens = [
            "university_press", "indiana_university_press",
            "university_medina", "university_abomey_calavi", "university",
        ]
        assert drop_fragments(tokens) == [
            "university_medina", "university_abomey_calavi", "university",
        ]

    def test_licence_residue_dropped(self):
        # "frédérick"/"madore" go pre-phrase; this catches the phraser
        # re-joining what is left of "licence accordée … …".
        assert drop_fragments(["licence_accorder", "licence", "obtenir_licence"]) == [
            "licence", "obtenir_licence",
        ]

    def test_head_words_kept_out_of_the_pre_phrase_set(self):
        # Stripping these would cost a real French noun and the religious
        # formulae allah_accorder / dieu_accorder.
        for word in ("licence", "accorder", "university"):
            assert word not in DOMAIN_STOPWORDS

    def test_post_phrase_set_is_the_union(self):
        assert POST_PHRASE_STOPWORDS == FRAGMENT_STOPWORDS | JUNK_COMPOUND_STOPWORDS

    def test_journal_title_dropped_but_its_words_survive(self):
        # "religion", "journal" and "africa" are core vocabulary, so the
        # title can only be caught whole.
        assert drop_fragments(
            ["journal_religion_africa", "religion", "journal_officiel", "africa"]
        ) == ["religion", "journal_officiel", "africa"]
        for word in ("religion", "journal", "africa"):
            assert word not in DOMAIN_STOPWORDS

    def test_cited_scholars_dissolve_their_coauthor_strings(self):
        # Removing gomez/perez is what kills savadogo_gomez_perez, so those
        # everyday West African surnames stay out of the set. "leblanc" is
        # in it: absent from the press and publications dictionaries, it
        # otherwise re-forms marie_nathalie_leblanc as a topic label.
        assert {"muriel", "gomez", "perez", "hanretta", "weiss", "leblanc"} <= DOMAIN_STOPWORDS
        for surname in ("savadogo", "souza"):
            assert surname not in DOMAIN_STOPWORDS

    def test_junk_compounds_are_compounds(self):
        # A bare word here would silently veto every compound built on it;
        # that job belongs to DOMAIN_STOPWORDS.
        assert all("_" in t for t in JUNK_COMPOUND_STOPWORDS)


class TestLabelNormalisation:
    def test_underscore_is_a_word_separator(self):
        # Without this, every phrase counted as a unigram and the ngram
        # subsumption in get_topic_label never fired.
        assert _normalize_token("fête_tabaski") == "fete tabaski"

    def test_accents_stripped(self):
        assert _normalize_token("Côte_Ivoire") == "cote ivoire"

    def test_artifact_detected_inside_a_compound(self):
        assert _contains_artifact(_normalize_token("scanned_camscanner_organisation"))
        assert _contains_artifact(_normalize_token("فايروسات_كورونا_تصيب_الفايروسات"))

    def test_domain_compound_is_not_an_artifact(self):
        for word in ("al_azhar", "el_hadj", "nuit_destin", "école_coranique"):
            assert not _contains_artifact(_normalize_token(word))

    def test_artifact_set_stays_narrow(self):
        # A component-wise veto is blunt: anything in here kills every
        # compound containing it, so it must hold only digitisation damage.
        assert ARTIFACT_LABEL_STOPWORDS.isdisjoint(FRAGMENT_STOPWORDS)


class TestConfigPresets:
    """Preset resolution for the per-language references models.

    k is part of what lda_topic_id means, and model_path decides which model
    a fit overwrites, so both must resolve correctly per language.
    """

    def _resolve(self, config: str, language: str | None = None) -> dict:
        return resolve_preset(config, language)[1]

    def test_french_and_english_resolve_to_different_models(self):
        fr = self._resolve("references")
        en = self._resolve("references", "Anglais")
        assert fr["model_path"] == "lda_model_references"
        assert en["model_path"] == "lda_model_references_en"

    def test_k_is_pinned_per_language(self):
        assert self._resolve("references")["num_topics"] == 16
        assert self._resolve("references", "Anglais")["num_topics"] == 8

    def test_references_no_longer_sweeps_k_by_default(self):
        # C_v cannot separate k on this corpus, and an auto-sweep renumbers
        # every topic on each re-fit.
        for lang in (None, "Anglais"):
            assert not self._resolve("references", lang).get("optimize_topics", False)

    def test_articles_k_does_not_ride_on_the_global_default(self):
        assert CONFIG_PRESETS["articles"]["num_topics"] == 30

    def test_only_a_preset_supplies_a_model_path(self):
        assert preset_model_path("references", "Anglais") == "lda_model_references_en"
        assert preset_model_path("publications", "Français") == "lda_model_publications"
        for config, language in (("documents", None), ("publications", "Anglais"), ("references", "Arabe")):
            with pytest.raises(SystemExit, match="--model-path"):
                preset_model_path(config, language)

    def test_overrides_do_not_mutate_the_base_preset(self):
        self._resolve("references", "Anglais")
        assert CONFIG_PRESETS["references"]["model_path"] == "lda_model_references"
        assert CONFIG_PRESETS["references"]["num_topics"] == 16


class TestTopicTableAndVersion:
    def test_topic_table_is_written_beside_the_model(self, tmp_path):
        import csv

        from gensim.corpora import Dictionary
        from gensim.models import LdaModel

        from lda_topic_modeling.modeling import export_topic_table

        docs = [["ramadan", "mosquee", "imam"], ["tabaski", "mouton", "fete"],
                ["ramadan", "jeune", "imam"], ["tabaski", "fete", "priere"]]
        dictionary = Dictionary(docs)
        corpus = [dictionary.doc2bow(d) for d in docs]
        model = LdaModel(corpus, id2word=dictionary, num_topics=2, random_state=42, passes=2)
        path = export_topic_table(model, tmp_path, model_name="lda_model_toy", labels={0: "a", 1: "b"},
                                  counts={0: 3, 1: 1}, top_words=3)
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        assert [r["lda_topic_id"] for r in rows] == ["0", "1"]
        assert rows[0]["lda_model_name"] == "lda_model_toy"
        assert rows[0]["n_documents"] == "3" and rows[0]["share"] == "0.7500"
        assert rows[0]["top_words"].count("|") == 2

    def test_pipeline_version_is_the_package_version(self):
        from importlib import metadata

        from lda_topic_modeling.modeling import pipeline_version

        assert pipeline_version() == metadata.version("iwac-hugging-face")


class TestIssue42Tiers:
    """English geography, the "new" tier and language-aware labels (issue #42)."""

    def test_english_demonyms_are_geo_stopwords(self):
        for language in ("Français", "Anglais"):
            stop = modeling_stopwords(language)
            for word in ("ivorian", "beninese", "togolese", "malian", "ghanaian",
                         "nigerian", "nigérian", "ivory", "senegalese"):
                assert word in stop, (language, word)

    def test_new_heads_english_compounds_but_not_new_york(self):
        assert "new" not in modeling_stopwords("Anglais")
        assert "new" in FRAGMENT_STOPWORDS
        assert "new_york" in JUNK_COMPOUND_STOPWORDS
        assert drop_fragments(["new", "new_testament", "new_york", "coast", "gold_coast"]) == [
            "new_testament", "gold_coast"]

    def test_words_that_head_practice_and_campaign_compounds_act_after_phrasing(self):
        """`at_tirmidhi`, `lutte_contre_terrorisme` and `porter_voile` need their first word."""
        compounds = ["at_tirmidhi", "lutte_contre_terrorisme", "porter_voile"]
        assert {"at", "contre", "porter"}.isdisjoint(modeling_stopwords("Français"))
        assert drop_fragments(["at", "contre", "porter", *compounds]) == compounds
        # English: a preposition, and French quotations with no compounds to keep.
        assert {"at", "contre"} <= modeling_stopwords("Anglais")
        # Mostly narrative (`aller_chercher`) and shop furniture (`voir_détail_panier`).
        assert {"aller", "voir"} <= modeling_stopwords("Français")

    def test_label_filter_honours_language_exemptions(self):
        from types import SimpleNamespace

        from lda_topic_modeling.modeling import get_topic_label

        model = SimpleNamespace(show_topic=lambda t, topn: [("die", 0.5), ("islam", 0.3), ("ivorian", 0.2)])
        assert "die" in get_topic_label(model, 0, top_n=3, language="Anglais")
        assert "die" not in get_topic_label(model, 0, top_n=3, language="Français")
        assert "die" not in get_topic_label(model, 0, top_n=3)  # no language: every set applies
        assert "ivorian" not in get_topic_label(model, 0, top_n=3, language="Anglais")

    def test_french_contractions_in_english_stopwords_do_not_veto_english_words(self):
        from types import SimpleNamespace

        from lda_topic_modeling.modeling import get_topic_label

        model = SimpleNamespace(
            show_topic=lambda t, topn: [
                ("d'une", 0.5), ("n’est", 0.4), ("dune", 0.3), ("nest", 0.2), ("sahara", 0.1),
            ]
        )
        label = get_topic_label(model, 0, top_n=3, language="Anglais")
        assert "d'une" not in label and "n’est" not in label
        assert "dune" in label and "nest" in label and "sahara" in label

    def test_older_porto_novo_compounds_are_vetoed_in_labels(self):
        assert _contains_artifact(_normalize_token("porto_novo_république"))
        assert _contains_artifact(_normalize_token("marie_nathalie_leblanc"))

    def test_collocations_are_reachable_after_ligature_folding(self):
        from lda_topic_modeling.constants import CUSTOM_COLLOCATIONS

        assert not any("œ" in word for pair in CUSTOM_COLLOCATIONS for word in pair)

    def test_label_only_set_has_no_duplicates(self):
        from lda_topic_modeling.constants import (
            LABEL_ONLY_STOPWORDS, LDA_GENERIC_STOPWORDS, LDA_GEO_STOPWORDS,
        )

        others = DOMAIN_STOPWORDS | POST_PHRASE_STOPWORDS | LDA_GEO_STOPWORDS | LDA_GENERIC_STOPWORDS
        assert LABEL_ONLY_STOPWORDS.isdisjoint(others)


class TestLabelReview20261222:
    """Noise found in the labels of the 2026-12 models, each in its tier."""

    def test_stamps_go_before_phrasing_and_split_words_after(self):
        for language in ("Français", "Anglais"):
            stopwords = modeling_stopwords(language)
            assert {"proquest", "ebook", "mle"} <= stopwords
            # Stripped earlier, they would cost mad_lobbo, ch_chaytâni, bi_iznihi.
            assert not {"mad", "ch", "bi", "di"} & stopwords
        assert {"mad", "ch", "bi", "di"} <= FRAGMENT_STOPWORDS

    def test_english_only_entries_leave_french_alone(self):
        assert {"ere", "edit"} <= modeling_stopwords("Anglais")
        assert not {"ere", "edit"} & modeling_stopwords("Français")

    def test_apparatus_compounds_go_whole(self):
        assert {"islam_info_mercredi_mardi", "suite_page", "page_page"} <= JUNK_COMPOUND_STOPWORDS

    def test_sahel_alliance_is_kept(self):
        # "ae" is the lemma of AES, the Alliance des États du Sahel.
        for language in ("Français", "Anglais"):
            assert "ae" not in modeling_stopwords(language) | FRAGMENT_STOPWORDS
