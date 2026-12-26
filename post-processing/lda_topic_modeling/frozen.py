"""One frozen LDA bundle, ready to tokenize and score documents.

Everything that scores a document against a trained model goes through
:class:`FrozenModel`: the LDA stage's prediction pass and
``analyses/topic_prevalence.py``. It reads every transform (text gates,
stopwords, phrasers, collocations, fragments, chunking, chunk weighting) from
the bundle's own preprocessing, so a caller cannot forget one.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection

import numpy as np

from .artifacts import (
    chunk_weighting, effective_model_identity, load_preprocessing, prediction_tokenizer_kwargs, resolve_bundle,
)
from .constants import DEFAULT_MINIMUM_PROBABILITY, DEFAULT_TOPIC_TOPK
from .modeling import count_vocab_tokens, infer_distribution, load_lda_model, tokenize_for_prediction

TEXT_COLUMN = "lemma_nostop"
TOPIC_ID_COL = "lda_topic_id"
TOPIC_PROB_COL = "lda_topic_prob"
TOPIC_LABEL_COL = "lda_topic_label"
TOPIC_TOPK_COL = "lda_topic_topk"
MODEL_NAME_COL = "lda_model_name"  # disambiguates FR vs EN per-language models
NEW_COLUMNS = [TOPIC_ID_COL, TOPIC_PROB_COL, TOPIC_LABEL_COL, TOPIC_TOPK_COL, MODEL_NAME_COL]
# Per-pass internal columns, extracted into the run directory and dropped
# before the push.
THETA_COL = "_lda_theta"
EVIDENCE_COL = "_lda_vocab_tokens"


@dataclass
class FrozenModel:
    lda_model: Any
    dictionary: Any
    phraser: Any
    preprocessing: dict
    model_id: str
    model_dir: Path
    # None until a caller fills it, for legacy models that saved no labels.
    topic_labels: dict[int, str] | None = None
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        self._tokenizer = prediction_tokenizer_kwargs(self.preprocessing)

    @classmethod
    def load(cls, path: Path, *, allow_legacy: bool = False, logger: logging.Logger | None = None) -> "FrozenModel":
        """Resolve, verify and load a model root or bundle directory."""
        model_dir, artifact_id = resolve_bundle(Path(path))
        preprocessing, params = load_preprocessing(model_dir, allow_legacy=allow_legacy)
        lda_model, dictionary, phraser = load_lda_model(model_dir, logger, verify=False)
        labels = {int(k): v for k, v in params.get("topic_labels", {}).items()} or None
        return cls(lda_model, dictionary, phraser, preprocessing,
                   effective_model_identity(artifact_id, preprocessing), model_dir, labels, params)

    @property
    def num_topics(self) -> int:
        return self.lda_model.num_topics

    def tokenize(self, text: str) -> list[str]:
        """The training-time tokenization of one ``lemma_nostop`` text."""
        return tokenize_for_prediction(text, phraser=self.phraser, **self._tokenizer)

    def evidence(self, tokens: list[str]) -> int:
        """In-vocabulary token count, the unit of the minimum-evidence floor."""
        return count_vocab_tokens(self.dictionary, tokens)

    def infer(self, tokens: list[str]) -> np.ndarray | None:
        """Full topic distribution (theta), or None without a known token."""
        return infer_distribution(self.lda_model, self.dictionary, tokens,
                                  self.preprocessing["chunk_words"], chunk_weighting(self.preprocessing))

    def assignment(self, theta: np.ndarray, topk: int = DEFAULT_TOPIC_TOPK) -> tuple[int, float, str, str | None]:
        """``(topic_id, probability, label, "id:prob|id:prob|...")`` of one theta.

        Entries below ``DEFAULT_MINIMUM_PROBABILITY`` leave the top-k string.
        """
        ranked = [(int(tid), float(theta[tid])) for tid in np.argsort(theta)[::-1]]
        best, probability = ranked[0]
        top = "|".join(f"{tid}:{prob:.4f}" for tid, prob in ranked[:topk] if prob >= DEFAULT_MINIMUM_PROBABILITY)
        return best, probability, self.topic_labels[best], top or None

    def predict_batch(self, batch, *, topk: int = DEFAULT_TOPIC_TOPK, min_vocab_tokens: int | None = None,
                      excluded_ids: Collection[str] = (), include_unknown_language: bool = False,
                      with_theta: bool = True):
        """Fill the topic columns of a ``datasets`` batch (batched map function).

        Only rows in the model's language are computed. Skipped rows KEEP the
        values the batch carries (None on a first run), so per-language models
        compose: the French model fills French rows, then an English model
        fills English rows without erasing the French ones.

        A computed row carries ``model_id`` even without a topic, which records
        that this model declined it: *excluded_ids* (``o:id`` strings of the
        reviewed exclusions and of the language guard) are never inferred, and
        a row with fewer than *min_vocab_tokens* in-vocabulary tokens gets null
        topic columns but keeps its theta (*with_theta*) for the export. A row
        whose text is gone loses every value, model identity included.
        """
        texts = batch[TEXT_COLUMN]
        nothing = [None] * len(texts)
        if excluded_ids and "o:id" not in batch:
            raise ValueError("Topic-model exclusions need an 'o:id' column")
        ids = batch.get("o:id", nothing)
        languages = batch.get("language", nothing)
        out = {column: list(batch.get(column) or nothing) for column in NEW_COLUMNS}
        # Theta and evidence are per-pass outputs, never merged from existing data.
        thetas: list[list[float] | None] = list(nothing)
        evidence: list[int | None] = list(nothing)

        def assign(i, values, model_id):
            for column, value in zip(NEW_COLUMNS, (*values, model_id), strict=True):
                out[column][i] = value

        no_topic = (None, None, None, None)
        for i, text in enumerate(texts):
            unknown = languages[i] is None or not str(languages[i]).strip()
            if not (include_unknown_language if unknown else languages[i] == self.preprocessing["language"]):
                continue
            if not text or not str(text).strip():
                assign(i, no_topic, None)
                continue
            if str(ids[i]) in excluded_ids:
                assign(i, no_topic, self.model_id)
                continue
            tokens = self.tokenize(text)
            theta = self.infer(tokens)
            evidence[i] = self.evidence(tokens)
            thetas[i] = theta.tolist() if theta is not None else None
            declined = theta is None or (min_vocab_tokens and evidence[i] < min_vocab_tokens)
            assign(i, no_topic if declined else self.assignment(theta, topk), self.model_id)

        for column, values in out.items():
            batch[column] = values
        if with_theta:
            batch[THETA_COL] = thetas
        batch[EVIDENCE_COL] = evidence
        return batch
