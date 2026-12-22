"""Frozen LDA preprocessing, grouped evaluation, and content-addressed bundles.

Model identities describe an exact set of artifacts, not a mutable directory
name or a topic count. Prediction outputs live outside the immutable bundle.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from iwac_common.paths import sha256_file

from .constants import CUSTOM_COLLOCATIONS, POST_PHRASE_STOPWORDS
from .gates import TextGate


def text_fingerprint(text) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def preprocessing_fingerprint(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest()


def effective_model_identity(artifact_id: str, preprocessing: dict) -> str:
    """Legacy artifacts do not contain every transform; include reconstructed settings."""
    if artifact_id.startswith("lda-legacy-sha256:"):
        digest = hashlib.sha256((artifact_id + preprocessing_fingerprint(preprocessing)).encode()).hexdigest()
        return f"lda-legacy-sha256:{digest}"
    return artifact_id


def frozen_preprocessing(stopwords, language, chunk_words, max_chunks_per_doc=None,
                         phrase_min_docs=None, chunk_weighting=None, text_gates=None) -> dict:
    """Settings that define a model's input transform.

    ``phrase_min_docs`` (source-document floor for learned compounds) is
    training-only — the pruned phrase models are saved — but it shapes the
    model, so it is recorded and bumps the settings to version 2. Like the
    chunk cap, it is recorded only when given, so reconstructed legacy
    settings keep their earlier fingerprint. ``chunk_weighting`` (how chunk
    distributions are averaged at inference) likewise: absent means the
    legacy ``all_tokens`` weighting, so existing bundles infer as before.
    ``text_gates`` (from :func:`gates.text_gate_settings`: boilerplate n-grams,
    passage damage gate) are applied to the raw text at fit and at prediction;
    present, they bump the settings to version 3.
    """
    settings = {
        "version": 1, "stopwords": sorted(stopwords),
        "fragment_stopwords": sorted(POST_PHRASE_STOPWORDS),
        "custom_collocations": [list(c) for c in CUSTOM_COLLOCATIONS],
        "min_token_length": 2, "detect_phrases": True,
        "phrase_min_count": 20, "phrase_threshold": 10.0,
        "language": language, "chunk_words": chunk_words,
        "inference_initialization": "per-document-token-sha256-v1",
    }
    # Training-only, but it shapes the model, so it belongs to its identity.
    # Recorded only when set: uncapped fits keep their earlier fingerprint.
    if max_chunks_per_doc:
        settings["max_chunks_per_doc"] = max_chunks_per_doc
    if phrase_min_docs is not None:
        settings["version"] = 2
        settings["phrase_min_docs"] = int(phrase_min_docs)
        # v2 fits count dictionary document frequency per source document.
        settings["document_frequency_unit"] = "source_document"
    if chunk_weighting is not None:
        settings["chunk_weighting"] = chunk_weighting
    if text_gates:
        settings["version"] = 3
        settings.update(text_gates)
    return settings


def chunk_weighting(preprocessing: dict) -> str:
    """The bundle's inference weighting; legacy bundles weight by all tokens."""
    return preprocessing.get("chunk_weighting", "all_tokens")


def text_gate(preprocessing: dict):
    """The bundle's frozen text gate, or None when it has none (issue #62)."""
    gate = TextGate(preprocessing)
    return gate if gate.active else None


def prediction_tokenizer_kwargs(preprocessing: dict) -> dict:
    kwargs = {
        "stopwords": set(preprocessing["stopwords"]),
        "min_token_length": preprocessing["min_token_length"],
        "custom_collocations": [tuple(c) for c in preprocessing["custom_collocations"]],
        "fragment_stopwords": set(preprocessing["fragment_stopwords"]),
    }
    gate = text_gate(preprocessing)
    if gate is not None:
        kwargs["text_gate"] = gate
    return kwargs


def split_document_indices(texts, groups, fraction: float, seed: int = 42):
    """Split original documents; groups and exact duplicate texts stay together.

Splitting before phrase learning/chunking prevents both vocabulary leakage and
chunks of one source appearing on opposite sides of evaluation.
"""
    if not 0 <= fraction < 1:
        raise ValueError("holdout must be in [0, 1)")
    if len(texts) != len(groups):
        raise ValueError("Every document needs a holdout group")
    if not fraction:
        return list(range(len(texts))), []
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen_group, seen_text = {}, {}
    for i, (text, group) in enumerate(zip(texts, groups)):
        for table, key in ((seen_group, str(group)), (seen_text, " ".join(text.split()))):
            if key in table:
                parent[root(i)] = root(table[key])
            else:
                table[key] = i
    unique = sorted({root(i) for i in range(len(texts))})
    if len(unique) < 2:
        raise ValueError("Held-out evaluation requires at least two independent document groups")
    n_hold = min(len(unique) - 1, max(1, round(len(unique) * fraction)))
    selected = set(np.random.default_rng(seed).choice(unique, n_hold, replace=False).tolist())
    train = [i for i in range(len(texts)) if root(i) not in selected]
    holdout = [i for i in range(len(texts)) if root(i) in selected]
    return train, holdout


def _artifact_hashes(directory: Path) -> dict:
    return {
        p.relative_to(directory).as_posix(): sha256_file(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != "bundle.json"
    }


def _identity(files: dict) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def publish_bundle(staging: Path, root: Path) -> tuple[Path, str]:
    """Seal new model artifacts, then atomically switch the current pointer."""
    files = _artifact_hashes(staging)
    digest = _identity(files)
    model_id = f"lda-sha256:{digest}"
    (staging / "bundle.json").write_text(
        json.dumps({"model_id": model_id, "files": files}, indent=2) + "\n",
        encoding="utf-8",
    )
    destination = root / "bundles" / digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        resolve_bundle(destination)  # Do not silently reuse damaged artifacts.
        shutil.rmtree(staging)
    else:
        staging.rename(destination)
    pointer = root / ".current.json.tmp"
    pointer.write_text(json.dumps({"bundle": f"bundles/{digest}"}) + "\n", encoding="utf-8")
    os.replace(pointer, root / "current.json")
    return destination, model_id


def resolve_bundle(path: Path) -> tuple[Path, str]:
    """Resolve and verify new bundles; legacy directories remain readable."""
    path = Path(path)
    if (path / "current.json").exists():
        relative = json.loads((path / "current.json").read_text(encoding="utf-8"))["bundle"]
        resolved = (path / relative).resolve()
        if not resolved.is_relative_to(path.resolve()):
            raise ValueError("Model pointer must remain inside its model directory")
        path = resolved
    manifest_path = path / "bundle.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest["files"]
        if manifest["model_id"] != f"lda-sha256:{_identity(files)}":
            raise ValueError("Invalid model bundle identity")
        actual_files = {p.relative_to(path).as_posix() for p in path.rglob("*")
                        if p.is_file() and p.name != "bundle.json"}
        if actual_files != set(files):
            raise ValueError("Model bundle files changed")
        for name, expected in files.items():
            candidate = (path / name).resolve()
            if not candidate.is_relative_to(path.resolve()) or not candidate.is_file():
                raise ValueError(f"Missing or invalid model artifact: {name}")
            if sha256_file(candidate) != expected:
                raise ValueError(f"Model artifact changed: {name}")
        return path, manifest["model_id"]
    # Hash only legacy model/preprocessing artifacts, never mutable reports.
    files = {
        p.name: sha256_file(p) for p in sorted(path.glob("*"))
        if p.is_file() and (
            p.name.startswith(("lda_model", "dictionary", "bigram_phraser", "trigram_phraser"))
            or p.name == "training_parameters.json"
        )
    }
    if not files:
        raise FileNotFoundError(
            f"No LDA artifacts in {path}. The fitted models are stored in the private Hub "
            "repository fmadore/iwac-lda-models; download them as described in "
            'docs/lda-model-bundles.md, "Where the models are stored"'
        )
    return path, f"lda-legacy-sha256:{_identity(files)}"


def load_preprocessing(directory: Path, *, allow_legacy: bool = False) -> tuple[dict, dict]:
    """Require frozen settings; explicit legacy opt-in reconstructs known fields."""
    params = json.loads((directory / "training_parameters.json").read_text(encoding="utf-8"))
    if "preprocessing" in params:
        return params["preprocessing"], params
    if not allow_legacy:
        raise ValueError(
            "Legacy model lacks frozen preprocessing. Refit it or explicitly use "
            "--allow-legacy-preprocessing (collocations then come from current code)."
        )
    extra = params.get("extra", {})
    settings = frozen_preprocessing(
        params["stopwords"]["words"], extra.get("language", "Français"), extra.get("chunk_words")
    )
    settings["fragment_stopwords"] = params["stopwords"].get("fragments", settings["fragment_stopwords"])
    return settings, params


def trained_on(params: dict, preprocessing: dict | None = None) -> dict:
    """The subset and language a bundle records (None = not recorded)."""
    extra = params.get("extra", {})
    return {"config_name": extra.get("config_name"),
            "language": extra.get("language", (preprocessing or {}).get("language"))}


def training_match(trained: dict, config_name: str, language: str) -> dict:
    """Compare a bundle's training subset/language with the request.

    An unrecorded field counts as a mismatch: fail closed rather than trust an
    unlabelled model.
    """
    requested = {"config_name": config_name, "language": language}
    mismatched = sorted(k for k in requested if trained[k] != requested[k])
    return {"trained": trained, "requested": requested, "mismatched_fields": mismatched}


def current_training(root: Path) -> dict | None:
    """What the model a root currently points at was trained on; None if it has none.

    Hashes are not verified: a damaged bundle must not block the fit that
    replaces it. Unreadable records read as unrecorded.
    """
    directory = Path(root)
    try:
        if (directory / "current.json").exists():
            directory /= json.loads((directory / "current.json").read_text(encoding="utf-8"))["bundle"]
        elif not (directory / "training_parameters.json").exists() and not (directory / "lda_model").exists():
            return None
        params = json.loads((directory / "training_parameters.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        params = {}
    return trained_on(params, params.get("preprocessing"))
