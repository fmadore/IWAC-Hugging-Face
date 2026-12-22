#!/usr/bin/env python3
"""
semantic_embedding_images.py
============================

Adds a multimodal semantic embedding column (``embedding_image``) to the
``images`` subset by embedding each **photograph itself** with
``google/embeddinggemma-2``, run locally (ONNX, fp32) at pinned revisions.

EmbeddingGemma 2 maps images and text into the *same* vector space, so
``embedding_image`` is directly comparable to the text embeddings on the
other subsets (``embedding_OCR``, ``embedding_tableOfContents``) — enabling
cross-modal search (a text query can retrieve photographs, and vice versa).
Both columns must therefore always come from the same model revision.

This is a sibling of ``semantic_embedding.py`` (which embeds *text* columns).
The image path is different enough — download the picture, resize it to the
model's patch budget, run the vision encoder; no text chunking/averaging — that
keeping it separate avoids complicating the text path.

Pipeline: load ``images`` from the private mirror → download each photo (from
``image_url``, fallback ``thumbnail``) → Gemma 4 aspect-preserving resize
(``_gemma_encoder.image_patches``, checked against the transformers reference:
cosine ≥ 0.99997) → embed → write ``embedding_image`` → push back to the
private mirror.

Each vector is written to a resume cache in ``.cache_embeddings/`` as soon as
it is computed; re-running the same command resumes. The cache filename embeds
a fingerprint of the configuration, and each entry a hash of the downloaded
bytes and URL.

Usage
-----
    python post-processing/semantic_embedding_images.py
    python post-processing/semantic_embedding_images.py --update-mode all
    python post-processing/semantic_embedding_images.py --dry-run

Images are downloaded and compared before the encoder is loaded, so a run with
nothing to embed never loads it, and ``--dry-run`` stops there.

``--update-mode`` defaults to ``missing`` with ``-y`` or when not run from a
terminal; otherwise the mode is asked for.

Environment Variables
---------------------
HF_TOKEN         Personal access token for the Hugging Face Hub.

Dependencies
------------
    pip install onnxruntime tokenizers datasets huggingface_hub rich pillow
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from importlib.metadata import version
import hashlib
import http.client
import io
import logging
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

import numpy as np

# Make ``post-processing/_common.py`` and ``_embedding_utils.py`` importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import (  # noqa: E402
    PRIVATE_REPO_ID,
    add_update_mode_args,
    confirm_full_recompute,
    ensure_hf_token,
    load_environment,
    load_hub_dataset,
    print_dry_run_panel,
    push_dataset,
    reorder_columns_after,
    resolve_update_mode,
)
from iwac_common.schema import SUBSETS  # noqa: E402
from iwac_common.paths import workspace_root  # noqa: E402
from iwac_common.enrichment import (  # noqa: E402
    Provenance, config_fingerprint, config_json, replace_string_columns,
)
from _embedding_utils import (  # noqa: E402
    cache_fingerprint,
    cached_value,
    delete_cache,
    input_fingerprint,
    is_empty_embedding,
    load_cache,
    make_entry,
    repo_slug,
    save_cache,
)
from _embedding_columns import (  # noqa: E402
    changed_columns, column_vectors, same_vector, set_embedding_column, start_encoder,
)
from _gemma_encoder import (  # noqa: E402
    DIMENSION,
    IMAGE_PROCESSING,
    MAX_SOFT_TOKENS,
    MODEL_ID,
    MODEL_REVISION,
    GemmaEncoder,
    model_settings,
)
from PIL import Image, ImageOps  # noqa: E402

load_environment()
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.table import Table  # noqa: E402
from rich.progress import (  # noqa: E402
    Progress, SpinnerColumn, TextColumn, BarColumn,
    TaskProgressColumn, TimeElapsedColumn,
)
from rich.logging import RichHandler  # noqa: E402
from rich import box  # noqa: E402

console = Console()

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
)
logger = logging.getLogger(__name__)

# --- Constants ---
CONFIG_NAME = "images"
SOURCE_COLUMN = "image_url"          # falls back to ``thumbnail`` per row
FALLBACK_COLUMN = "thumbnail"
EMBEDDING_COLUMN = "embedding_image"
CACHE_DIR = workspace_root() / ".cache_embeddings"
# Resume cache stem; the full filename embeds cache_fingerprint(model, dim,
# "image") and the configuration hash, so a cache written at one embedding
# configuration is never restored into a run with different parameters.
CACHE_STEM = "image_embeddings"
DOWNLOAD_TIMEOUT = 30
DOWNLOAD_ATTEMPTS = 4
MAX_DOWNLOAD_BYTES = 32 * 1024 * 1024
IMAGE_PROCESSING_VERSION = 3


def _is_transient(exc: Exception) -> bool:
    """Worth another attempt: a rate limit, a server error or a lost connection."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429) or exc.code >= 500
    return isinstance(exc, (OSError, http.client.HTTPException))


def download_image(url: str) -> Optional[bytes]:
    """The image's bytes as served, or ``None`` (logged) so one bad URL never
    aborts the run. Transient failures are retried after 1, 2 and 4 seconds."""
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "iwac-embed/1.0"})
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as resp:
                raw = resp.read(MAX_DOWNLOAD_BYTES + 1)
            if len(raw) > MAX_DOWNLOAD_BYTES:
                raise ValueError("Image download exceeds 32 MiB")
            return raw
        except Exception as e:  # noqa: BLE001
            if attempt < DOWNLOAD_ATTEMPTS and _is_transient(e):
                time.sleep(2 ** (attempt - 1))
                continue
            logger.warning(f"Failed to download image {url} (attempt {attempt}): {e}")
            return None


def decode_image(raw: bytes) -> Image.Image:
    """EXIF-upright RGB image; resizing is the encoder's job."""
    return ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")


def load_encoder(args, token: str) -> GemmaEncoder:
    """Separate so tests can substitute an offline encoder."""
    return GemmaEncoder(images=True, threads=args.threads, token=token)


def display_config_panel(repo_id: str, update_mode: str, dry_run: bool) -> None:
    table = Table(show_header=False, box=box.SIMPLE)
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Repository", repo_id)
    table.add_row("Configuration", CONFIG_NAME)
    table.add_row("Source Column", f"{SOURCE_COLUMN} (fallback: {FALLBACK_COLUMN})")
    table.add_row("Embedding Column", EMBEDDING_COLUMN)
    table.add_row("Model", f"{MODEL_ID}@{MODEL_REVISION[:12]}")
    table.add_row("Output Dimensionality", str(DIMENSION))
    table.add_row("Image Processing", f"{IMAGE_PROCESSING}, ≤{MAX_SOFT_TOKENS} soft tokens")
    table.add_row("Update Mode", update_mode)
    table.add_row("Checkpoint", "every image (resume by re-running)")
    if dry_run:
        table.add_row("Dry Run", "[yellow]YES — nothing will be embedded or pushed[/yellow]")
    console.print(Panel(table, title="[bold blue]Multimodal Image Embedding Configuration", border_style="blue"))


def embedding_settings() -> dict:
    """Everything that identifies the vectors; hashed into the provenance."""
    return {
        **model_settings(), "image_processing": IMAGE_PROCESSING, "max_soft_tokens": MAX_SOFT_TOKENS,
        "processing_version": IMAGE_PROCESSING_VERSION,
        # Resampling can differ across Pillow releases; 30 images are cheap to redo.
        "pillow": version("Pillow"),
    }


def cache_path(repo_id: str, configuration: str):
    """The repository is part of the name, and each entry carries a hash of the
    image bytes and URL it was computed from."""
    return CACHE_DIR / (
        f"{CACHE_STEM}_{repo_slug(repo_id)}_"
        f"{cache_fingerprint(MODEL_ID, DIMENSION, 'image')}_{configuration[:16]}.sqlite3"
    )


def row_urls(ds) -> List[str]:
    """Per-row image URL: ``image_url``, else ``thumbnail``, else ''."""
    fallbacks = list(ds[FALLBACK_COLUMN]) if FALLBACK_COLUMN in ds.column_names else [None] * len(ds)
    out = []
    for url, fallback in zip(ds[SOURCE_COLUMN], fallbacks):
        if url is not None and str(url).strip():
            out.append(str(url))
        elif fallback is not None and str(fallback).strip():
            out.append(str(fallback))
        else:
            out.append("")
    return out


@dataclass
class ImagePlan:
    """Per-row state of one run. ``to_embed`` holds the encoded bytes of the
    images still to embed; at a few MB each the small subset fits in memory."""

    row_ids: List[str]
    vectors: List[Optional[np.ndarray]]
    provenance: Provenance
    reusable: Dict[int, np.ndarray] = field(default_factory=dict)
    to_embed: Dict[int, bytes] = field(default_factory=dict)
    failed_downloads: int = 0
    failed_embeddings: int = 0


def plan_images(ds, update_mode: str, settings: dict, cache_file) -> ImagePlan:
    """Download every image, reuse proven vectors and list the rest.

    The actual image bytes are checked on every run: a URL can retain its name
    while its image changes. Only inference is skipped on a proven match. When
    the download fails, a stored vector of the current configuration is kept
    with its old provenance: nothing shows that the image changed, and the next
    successful download checks it again.
    """
    urls = row_urls(ds)
    configuration, description = config_fingerprint(settings), config_json(settings)
    existing = column_vectors(ds, EMBEDDING_COLUMN)
    plan = ImagePlan([str(x) for x in ds["o:id"]], [None] * len(ds),
                     Provenance.read(ds, EMBEDDING_COLUMN, len(ds)))
    cache = load_cache(cache_file)
    with Progress(SpinnerColumn(), TextColumn("[bold blue]{task.description}"), BarColumn(),
                  TaskProgressColumn(), TimeElapsedColumn(), console=console) as progress:
        task = progress.add_task("[cyan]Checking images", total=len(ds))
        for idx, url in enumerate(urls):
            raw = download_image(url) if url else None
            has_vector = not is_empty_embedding(existing[idx])
            if raw is None:
                plan.failed_downloads += bool(url)
                if url and has_vector and plan.provenance.configs[idx] == configuration:
                    plan.vectors[idx] = existing[idx]
                else:
                    plan.provenance.clear(idx)
            else:
                input_hash = input_fingerprint(hashlib.sha256(raw).hexdigest(), url)
                proven = has_vector and plan.provenance.matches(idx, input_hash, configuration)
                plan.provenance.record(idx, input_hash, configuration, description)
                if proven:
                    plan.reusable[idx] = existing[idx]
                cached = cached_value(cache, plan.row_ids[idx], input_hash)
                if cached is not None:
                    keep_vector(plan, idx, np.asarray(cached, dtype=np.float32))
                elif proven and update_mode == "missing":
                    plan.vectors[idx] = existing[idx]
                else:
                    plan.to_embed[idx] = raw
            progress.update(task, advance=1)
    return plan


def keep_vector(plan: ImagePlan, idx: int, vector: np.ndarray) -> None:
    """Store ``vector``, or the stored one it reproduces up to float noise."""
    old = plan.reusable.get(idx)
    plan.vectors[idx] = old if old is not None and same_vector(old, vector) else vector


def embed_images(plan: ImagePlan, encoder, cache_file) -> None:
    """Embed the planned images, caching each vector as soon as it is computed.

    KeyboardInterrupt propagates after the finished images were cached.
    """
    with Progress(SpinnerColumn(), TextColumn("[bold blue]{task.description}"), BarColumn(),
                  TaskProgressColumn(), TimeElapsedColumn(), console=console) as progress:
        task = progress.add_task("[cyan]Embedding images", total=len(plan.to_embed))
        for idx, raw in plan.to_embed.items():
            try:
                vector = np.asarray(encoder.encode_image(decode_image(raw)), dtype=np.float32)
            except Exception as exc:  # noqa: BLE001
                logger.error("Image %s failed: %s", plan.row_ids[idx], exc)
                plan.failed_embeddings += 1
                plan.provenance.clear(idx)
            else:
                save_cache({plan.row_ids[idx]: make_entry(vector.tolist(), plan.provenance.inputs[idx])},
                           cache_file)
                keep_vector(plan, idx, vector)
            progress.update(task, advance=1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Add a multimodal image embedding column to the 'images' subset "
                    f"using {MODEL_ID}, run locally."
    )
    parser.add_argument("--repo", default=PRIVATE_REPO_ID,
                        help="Repository ID on Hugging Face Hub (default: private full mirror).")
    parser.add_argument("--config", default=CONFIG_NAME, choices=[CONFIG_NAME],
                        help="Dataset configuration to process (only 'images').")
    parser.add_argument("--threads", type=int, default=None,
                        help="onnxruntime intra-op threads (default: onnxruntime's choice).")
    parser.add_argument("--max-shard-size", default="1GB",
                        help="Maximum Parquet shard size when pushing to Hub.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Download and compare the images and report how many would be "
                             "embedded; loads no encoder, embeds nothing and pushes nothing.")
    add_update_mode_args(parser)
    parser.add_argument("--fresh-cache", action="store_true",
                        help="Discard this configuration's resume cache before starting.")
    parser.add_argument("--resume", action="store_true",
                        help=argparse.SUPPRESS)  # resuming is now the default
    parser.add_argument("--allow-partial", action="store_true",
                        help="Push despite failures. An image that could not be downloaded keeps "
                             "its stored vector; one that could not be embedded is left empty. By "
                             "default the cache is kept and the Hub is left untouched.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be positive")

    repo_id = args.repo
    dry_run = args.dry_run
    configuration_settings = embedding_settings()
    configuration = config_fingerprint(configuration_settings)
    expected_dimension = (SUBSETS[CONFIG_NAME].embedding_columns or {})[EMBEDDING_COLUMN]
    if DIMENSION != expected_dimension:
        parser.error(f"{MODEL_ID} produces {DIMENSION} dims; schema expects {expected_dimension}")
    update_mode = resolve_update_mode(args, console=console)
    cache_file = cache_path(repo_id, configuration)
    if args.fresh_cache and cache_file.exists():
        if dry_run:
            console.print("[yellow]ℹ[/yellow] --fresh-cache is ignored in a dry run: the resume cache is kept.")
        else:
            cache_file.unlink()
            console.print("[yellow]ℹ[/yellow] --fresh-cache: deleted the existing resume cache.")

    # --- Step 1: Authentication ---
    console.print("\n[bold cyan]Step 1:[/bold cyan] Authenticating...")
    try:
        hf_token = ensure_hf_token(console=console)
    except SystemExit:
        return 1
    console.print("[green]✓[/green] Hugging Face authenticated.")
    console.print()
    display_config_panel(repo_id, update_mode, dry_run)

    # --- Step 2: Load dataset ---
    console.print(f"\n[bold cyan]Step 2:[/bold cyan] Loading '{repo_id}' (config: {CONFIG_NAME})...")
    ds = load_hub_dataset(repo_id, CONFIG_NAME, token=hf_token, console=console)
    source_revision = getattr(ds, "_iwac_source_revision", None)

    if SOURCE_COLUMN not in ds.column_names:
        console.print(f"[red]✗[/red] Source column '{SOURCE_COLUMN}' not found.")
        console.print(f"[yellow]ℹ[/yellow] Available columns: {', '.join(ds.column_names)}")
        return 1
    if (EMBEDDING_COLUMN in ds.column_names
            and not confirm_full_recompute(args, update_mode, f"'{EMBEDDING_COLUMN}'")):
        console.print("[yellow]ℹ[/yellow] Cancelled; existing embeddings kept.")
        return 0

    try:
        # --- Step 3: Download the images and plan ---
        console.print("\n[bold cyan]Step 3:[/bold cyan] Checking images...")
        plan = plan_images(ds, update_mode, configuration_settings, cache_file)
        console.print(f"[blue]→[/blue] [cyan]{len(plan.to_embed)}[/cyan] image(s) to embed; "
                      f"{plan.failed_downloads} download(s) failed")
        if plan.to_embed and dry_run:
            print_dry_run_panel(
                repo_id=repo_id, config_name=CONFIG_NAME, n_rows=len(ds), console=console,
                extra=f"{len(plan.to_embed)} image(s) need embedding; {plan.failed_downloads} "
                      "download(s) failed.\nRe-run without --dry-run to embed and push.",
            )
            return 0
        if plan.to_embed:
            # --- Step 4: Load the encoder and embed ---
            console.print(f"\n[bold cyan]Step 4:[/bold cyan] Loading {MODEL_ID} with its vision encoder...")
            encoder = start_encoder(lambda: load_encoder(args, hf_token), console)
            if encoder is None:
                return 1
            embed_images(plan, encoder, cache_file)
    except KeyboardInterrupt:
        console.print(Panel(
            f"[yellow]Interrupted; Hub left untouched.[/yellow]\n\nFinished images are saved in "
            f"{cache_file}.\nRe-run the same command to resume.",
            title="Embedding paused", border_style="yellow"))
        return 130

    failed = plan.failed_downloads + plan.failed_embeddings
    if failed and not args.allow_partial and not dry_run:
        console.print(Panel(
            "[bold red]Image embedding run incomplete; Hub left untouched.[/bold red]\n\n"
            f"Downloads failed: {plan.failed_downloads}; embeddings failed: {plan.failed_embeddings}. "
            f"Successful work remains in {cache_file}; re-run to retry.",
            title="Fail-closed derived-data write",
            border_style="red",
        ))
        return 1

    # --- Step 5: Update dataset ---
    console.print("\n[bold cyan]Step 5:[/bold cyan] Updating dataset...")
    ds_out = set_embedding_column(ds, EMBEDDING_COLUMN, plan.vectors)
    ds_out = replace_string_columns(ds_out, plan.provenance.columns())

    changed = changed_columns(ds, ds_out, [
        EMBEDDING_COLUMN, *Provenance.names(EMBEDDING_COLUMN),
    ])

    ds_out = reorder_columns_after(ds_out, [EMBEDDING_COLUMN], SOURCE_COLUMN, console=console)

    valid = sum(1 for e in plan.vectors if not is_empty_embedding(e))
    console.print(f"[green]✓[/green] {valid}/{len(ds_out)} rows have an image embedding.")
    for i, e in enumerate(plan.vectors):
        if not is_empty_embedding(e):
            console.print(f"  [cyan]sample[/cyan] row {i}: dim={len(e)}, values=[{e[0]:.4f}, {e[1]:.4f}, ...]")
            break

    # --- Step 6: Push ---
    if dry_run:
        print_dry_run_panel(
            repo_id=repo_id, config_name=CONFIG_NAME, n_rows=len(ds_out), console=console,
            extra=f"Nothing to embed. Changed columns: {', '.join(changed) or 'none (nothing would be pushed)'}",
        )
        return 0
    if not changed:
        console.print(Panel(
            "[green]Nothing changed: every vector and provenance cell already matches the Hub.[/green]\n\n"
            "No commit was made.",
            title="Push skipped",
            border_style="green",
        ))
        if not failed:
            delete_cache(cache_file)
        return 0

    console.print("\n[bold cyan]Step 6:[/bold cyan] Pushing to Hugging Face Hub...")
    if push_dataset(
        ds_out,
        repo_id=repo_id,
        config_name=CONFIG_NAME,
        commit_message=(
            f"Add/update '{EMBEDDING_COLUMN}' multimodal embeddings using "
            f"{MODEL_ID}@{MODEL_REVISION[:12]} (dim={DIMENSION})"
        ),
        token=hf_token,
        max_shard_size=args.max_shard_size,
        console=console,
        expected_revision=source_revision,
    ):
        console.print(Panel(
            f"[bold green]Dataset successfully published![/bold green]\n\n"
            f"Repository: [cyan]{repo_id}[/cyan]\n"
            f"Configuration: [cyan]{CONFIG_NAME}[/cyan]\n"
            f"Column: [cyan]{EMBEDDING_COLUMN}[/cyan]\n"
            f"Model: [cyan]{MODEL_ID}@{MODEL_REVISION[:12]}[/cyan] (dim={DIMENSION})\n"
            f"Valid embeddings: [cyan]{valid}[/cyan] / {len(ds_out)}",
            title="Upload Complete", border_style="green"))
        if not failed:  # a partial push keeps the finished vectors for the retry
            delete_cache(cache_file)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
