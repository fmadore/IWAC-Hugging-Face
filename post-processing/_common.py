"""Shared helpers for post-processing scripts (lemmatization, lexical
richness, word counts, embeddings, LDA topic modeling).

These scripts all (a) authenticate against the HF Hub, (b) optionally pick a
dataset config interactively, then (c) load → compute → push. This module
holds the canonical versions of that plumbing:

- environment: :func:`load_environment` (``.env``, honouring ``IWAC_ENV_FILE``)
- auth: :func:`ensure_hf_token`
- config picking: :func:`get_available_configs` (dynamic, from the Hub),
  :func:`choose_config`, :func:`resolve_config` (CLI flag > interactive)
- update-mode picking: :func:`add_update_mode_args` + :func:`resolve_update_mode`
  (flags, headless default), :func:`choose_update_mode` (missing | all)
- loading: :func:`load_hub_dataset` (Dataset), :func:`load_subset_dataframe`
  (pandas, hub or the revision-pinned local mirror, see
  :func:`verify_mirror_manifest`)
- reporting: :func:`display_text_stats`
- computing: :func:`map_with_progress` (``ds.map`` + Rich bar + cache-busting)
- column placement: :func:`reorder_columns_after`
- pushing: :func:`push_dataset`, :func:`print_dry_run_panel`
- the whole flow of a stage that fills columns from one source column
  (word count, lexical metrics, Hijri dates, lemmas): :func:`run_column_stage`

The per-script metric functions, argparse surfaces and reports stay in each
script — only the genuinely shared flow lives here (no framework).
"""

from __future__ import annotations

import logging
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from huggingface_hub import get_token, login
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table
from rich import box

_DEFAULT_CONFIGS: List[str] = ["articles", "publications", "documents"]

# Source fallback is only for running the historical scripts without installing.
_SOURCE_ROOT = Path(__file__).resolve().parent.parent
try:
    from iwac_common.paths import sha256_file, workspace_root
except ImportError:
    sys.path.insert(0, str(_SOURCE_ROOT))
    from iwac_common.paths import sha256_file, workspace_root

REPO_ROOT = workspace_root()

# Canonical repo IDs (re-exported so post-processing scripts can use
# ``from _common import PRIVATE_REPO_ID`` without touching sys.path).
try:
    from iwac_common.repos import PRIVATE_REPO_ID, PUBLIC_REPO_ID  # noqa: F401
except ImportError:  # venv without the editable install
    sys.path.insert(0, str(REPO_ROOT))
    from iwac_common.repos import PRIVATE_REPO_ID, PUBLIC_REPO_ID  # noqa: F401

from iwac_common.hub import (  # noqa: E402
    HubBaselineUnavailableError,
    get_repo_configs,
    get_repo_revision,
    load_hub_columns,
    push_dataset_verified,
)


def load_environment() -> None:
    """Load ``.env`` the same way every installed entry point does.

    Delegates to :func:`iwac_common.settings.initialize_environment`, which
    honours ``IWAC_ENV_FILE``, then a ``.env`` found from the working
    directory, then the workspace root. A path derived from ``__file__`` would
    point into site-packages in a wheel install. Explicit process environment
    variables always win.
    """
    from iwac_common.settings import initialize_environment

    initialize_environment()


#: ``--source`` values accepted by the report stages; ``csv`` is the
#: historical alias of ``local``.
SOURCE_CHOICES = ("hub", "local", "csv")


def normalize_source(source: str) -> str:
    """Canonical source name: ``csv`` (historical) → ``local``."""
    if source not in SOURCE_CHOICES:
        raise ValueError(f"Unknown source '{source}' (expected one of {SOURCE_CHOICES}).")
    return "local" if source == "csv" else source


def verify_mirror_manifest(
    repo_id: str, config_name: str, *, revision: Optional[str] = None,
    data_dir: Optional[Path] = None,
) -> tuple[Path, Dict[str, Any], Dict[str, Any]]:
    """Resolve and verify one subset of the revision-pinned local mirror.

    Returns ``(path, manifest, entry)`` after checking the manifest schema,
    repository, requested revision, file name and SHA-256 of the file. The
    row count is checked by the caller once the file has been read.
    """
    import json

    data_dir = data_dir or (REPO_ROOT / "data")
    manifest_path = data_dir / "mirror_manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(
            f"Local mirror manifest not found: {manifest_path}. Re-run "
            "data/fetch_datasets.py; unversioned mirror files are not a safe baseline."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest["configs"][config_name]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Invalid mirror manifest for '{config_name}': {exc}") from exc
    if manifest.get("schema_version") not in (1, 2):
        raise RuntimeError(
            f"Unsupported local mirror manifest schema: {manifest.get('schema_version')!r}."
        )
    if manifest.get("repository") != repo_id:
        raise RuntimeError(
            f"Local mirror belongs to {manifest.get('repository')!r}, not "
            f"the requested repository {repo_id!r}. Refresh the intended mirror."
        )
    if revision is not None and manifest.get("revision") != revision:
        raise RuntimeError(
            f"Local mirror revision changed from requested {revision} to "
            f"{manifest.get('revision')}; restart the multi-subset analysis."
        )
    expected = {f"iwac_{config_name}.parquet", f"iwac_{config_name}.csv"}
    if entry.get("file") not in expected:
        raise RuntimeError(
            f"Mirror manifest maps '{config_name}' to "
            f"{entry.get('file')!r}, expected one of {sorted(expected)}."
        )
    path = data_dir / entry["file"]
    if not path.exists():
        raise FileNotFoundError(
            f"Local mirror not found: {path}. Run data/fetch_datasets.py or use --source hub."
        )
    if sha256_file(path) != entry.get("sha256"):
        raise RuntimeError(
            f"Local mirror hash mismatch for {path.name}; the refresh may "
            "have been interrupted. Re-run data/fetch_datasets.py."
        )
    return path, manifest, entry


def _read_local_mirror(path: Path, columns: Optional[List[str]]):
    """Read a typed Parquet mirror or a legacy CSV one, keeping requested columns."""
    import pandas as pd

    if path.suffix == ".parquet":
        # Typed mirror: nullable ints, bools and embedding lists survive.
        import pyarrow.parquet as pq

        from iwac_common.schema import arrow_to_pandas

        names = pq.read_schema(path).names
        wanted = [c for c in columns if c in names] if columns else None
        return arrow_to_pandas(pq.read_table(path, columns=wanted))
    # A requested column the mirror lacks (e.g. one added after the mirror was
    # taken) is skipped, as the Hub path skips it.
    header = pd.read_csv(path, nrows=0).columns
    # Ids and dates are text: inferred as numbers, a column of year-only dates
    # or single ids holding one blank would read back as "1995.0".
    text = [c for c in header if c in ("o:id", "pub_date") or c.endswith("_ids")]
    frame = pd.read_csv(
        path,
        usecols=[c for c in header if c in set(columns)] if columns else None,
        dtype=dict.fromkeys(text, str),
        low_memory=False,
    )
    if "private_fields" in frame.columns:
        import json

        def _parse_private_fields(value):
            if value is None or (isinstance(value, float) and pd.isna(value)):
                return []
            if isinstance(value, str):
                stripped = value.strip()
                if not stripped:
                    return []
                if stripped.startswith("["):
                    try:
                        parsed = json.loads(stripped)
                    except ValueError:
                        return value
                    if isinstance(parsed, list):
                        return parsed
            return value

        # Explicit object dtype: pandas 3 string columns cannot hold Python lists.
        frame["private_fields"] = pd.Series(
            [_parse_private_fields(v) for v in frame["private_fields"].tolist()],
            index=frame.index,
            dtype=object,
        )
    return frame


def load_subset_dataframe(
    repo_id: str,
    config_name: str,
    *,
    token: Optional[str] = None,
    source: str = "hub",
    csv_path: Optional[Path] = None,
    columns: Optional[List[str]] = None,
    console: Optional[Console] = None,
    revision: Optional[str] = None,
):
    """Load one IWAC subset as a pandas DataFrame.

    source="hub" downloads the live dataset (authoritative, needs network);
    source="local" (alias "csv", the historical name) reads the local mirror
    written by ``data/fetch_datasets.py`` — ``data/iwac_<config>.parquet`` (or a
    legacy ``.csv``), verified against ``mirror_manifest.json`` (fast, offline,
    revision-pinned — but may lag the Hub).

    ``columns`` restricts the frame (and what is read at all). ``o:id`` is
    always cast to str.
    """
    import pandas as pd  # local import: keep module import light

    console = console or Console()
    if source in ("csv", "local"):
        manifest_entry = None
        manifest = None
        if csv_path is not None:
            path = csv_path
            if not path.exists():
                raise FileNotFoundError(
                    f"Local mirror not found: {path}. Run data/fetch_datasets.py or use --source hub."
                )
        else:
            path, manifest, manifest_entry = verify_mirror_manifest(
                repo_id, config_name, revision=revision,
            )
        console.print(f"[blue]→[/blue] Loading local mirror [cyan]{path.name}[/cyan]")
        df = _read_local_mirror(path, columns)
        if manifest_entry is not None and len(df) != manifest_entry.get("rows"):
            raise RuntimeError(
                f"Local mirror row count mismatch for {path.name}: read {len(df)}, "
                f"manifest declares {manifest_entry.get('rows')}."
            )
        if manifest is not None:
            df.attrs["iwac_source_revision"] = manifest.get("revision")
            df.attrs["iwac_source_repository"] = manifest.get("repository")
        console.print(
            f"[yellow]ℹ[/yellow] Local mirror may lag the live Hub dataset "
            f"(file date: {pd.Timestamp(path.stat().st_mtime, unit='s').date()})."
        )
    elif source == "hub":
        revision = revision or get_repo_revision(repo_id, token=token)
        with console.status(f"[bold green]Loading '{repo_id}' ({config_name}) from Hub...", spinner="dots"):
            if columns:
                # Column-pruned parquet read: only the requested columns travel
                # (an analysis of lemma_nostop no longer downloads embeddings).
                # Falls back to a full load of the same revision on failure.
                df = load_hub_columns(
                    repo_id, config_name, revision=revision, columns=columns,
                    token=token, console=console,
                )
            else:
                from datasets import load_dataset

                ds = load_dataset(
                    repo_id, name=config_name, split="train", token=token,
                    revision=revision,
                )
                from iwac_common.schema import dataset_to_pandas

                # Same dtypes as the columns= path: nullable ints stay Int64.
                df = dataset_to_pandas(ds)
        df.attrs["iwac_source_revision"] = revision
    else:
        raise ValueError(f"Unknown source '{source}' (expected 'hub', 'local' or 'csv').")

    if "o:id" in df.columns:
        df["o:id"] = df["o:id"].astype(str)
    console.print(f"[green]✓[/green] Loaded {len(df):,} rows ({config_name}, source={source})")
    return df


def _git_state() -> Dict[str, Any]:
    """Code SHA and dirty flag of the checkout this code runs from.

    The checkout is where this file lives (``_SOURCE_ROOT``), never the
    workspace: ``IWAC_WORK_DIR`` may lie inside an unrelated repository whose SHA
    would then be archived as the code that produced a result. A wheel install,
    or a virtualenv inside some other repository, is not a checkout of this
    code either; ``checkout`` is then False and the SHA is null.
    """
    import subprocess

    def run(*argv: str) -> Optional[str]:
        try:
            out = subprocess.run(
                ["git", *argv], cwd=_SOURCE_ROOT, capture_output=True, text=True,
                timeout=10, check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    top_level = run("rev-parse", "--show-toplevel")
    if not top_level or Path(top_level).resolve() != _SOURCE_ROOT:
        return {"sha": None, "dirty": None, "checkout": False}
    status = run("status", "--porcelain")
    return {"sha": run("rev-parse", "HEAD"),
            "dirty": None if status is None else bool(status), "checkout": True}


def _package_versions(names: List[str]) -> Dict[str, Optional[str]]:
    from importlib import metadata

    versions: Dict[str, Optional[str]] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def write_run_manifest(
    output_dir: Path,
    *,
    script: str,
    repo_id: Optional[str],
    revision: Optional[str],
    args: Any = None,
    outputs: List[Path] = (),
    inputs: Optional[Dict[str, Any]] = None,
) -> Path:
    """Archive each complete report run, including the output bytes.

    The familiar top-level files remain the latest view. Immutable copies,
    dependency versions, a manifest and (when needed) the tracked code diff live
    under ``runs/<script>_<unique id>/``. Missing/ambiguous outputs are errors,
    rather than silently producing incomplete provenance. The returned path is
    still the latest manifest for backward compatibility.
    """
    import json
    import platform
    import re
    import shutil
    import subprocess
    import tempfile
    from importlib import metadata
    from datetime import datetime, timezone

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", script):
        raise ValueError("Manifest script name must be a simple filename component")
    paths = [Path(p) for p in outputs]
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Run outputs must have distinct filenames")
    if {p.name for p in paths} & {"manifest.json", "environment.json", "tracked-code.patch"}:
        raise ValueError("Run output filename conflicts with archive metadata")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Cannot archive missing run output: {path}")

    now = datetime.now(timezone.utc)
    run_id = f"{script}_{now.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid.uuid4().hex[:8]}"
    output_dir = Path(output_dir)
    runs = output_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    archive = runs / run_id
    code_state = _git_state()
    environment = {
        dist.metadata["Name"]: dist.version
        for dist in metadata.distributions() if dist.metadata.get("Name")
    }
    manifest = {
        "script": script,
        "generated_at": now.isoformat(),
        "schema_version": 2,
        "run_id": run_id,
        "archive": str(Path("runs") / run_id),
        "code": code_state,
        "dataset": {"repository": repo_id, "revision": revision},
        "arguments": vars(args) if hasattr(args, "__dict__") else args,
        "python": platform.python_version(),
        "packages": _package_versions([
            "iwac-hugging-face", "pandas", "numpy", "pyarrow", "datasets",
            "gensim", "scipy", "spacy",
        ]),
        "inputs": inputs or {},
        "outputs": {},
    }
    # Publish the directory only after every byte and manifest is ready.
    with tempfile.TemporaryDirectory(prefix=".run-", dir=runs) as temporary:
        staging = Path(temporary)
        for path in paths:
            destination = staging / path.name
            shutil.copy2(path, destination)
            manifest["outputs"][path.name] = {
                "sha256": sha256_file(destination), "bytes": destination.stat().st_size,
            }
        (staging / "environment.json").write_text(
            json.dumps(environment, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        if code_state["dirty"]:
            diff = subprocess.run(
                ["git", "diff", "HEAD", "--binary"], cwd=_SOURCE_ROOT,
                capture_output=True, timeout=30, check=True,
            )
            (staging / "tracked-code.patch").write_bytes(diff.stdout)
            # Names only: do not archive untracked credentials or private data.
            untracked = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=_SOURCE_ROOT, capture_output=True, text=True, timeout=10, check=True,
            ).stdout.splitlines()
            manifest["code"]["untracked_files_not_archived"] = untracked
        text = json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n"
        (staging / "manifest.json").write_text(text, encoding="utf-8")
        staging.rename(archive)
    latest = output_dir / f"{script}.manifest.json"
    temporary_latest = output_dir / f".{run_id}.json"
    temporary_latest.write_text(text, encoding="utf-8")
    os.replace(temporary_latest, latest)
    # Keep the original manifest-only index usable by existing consumers.
    (runs / f"{run_id}.json").write_text(text, encoding="utf-8")
    return latest


def ensure_hf_token(console: Optional[Console] = None) -> str:
    """Return a usable HF Hub token.

    Resolution order: ``HF_TOKEN`` env var → locally stored token → interactive
    ``login()``. Exits the process if no token can be obtained.
    """
    console = console or Console()
    token = os.getenv("HF_TOKEN") or get_token()
    if token:
        return token

    console.print("[yellow]⚠[/yellow] No HF token found. Triggering interactive login.")
    try:
        login()
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]✗[/red] Interactive login failed: {exc}")
        sys.exit(1)
    token = get_token()
    if not token:
        console.print("[red]✗[/red] No token after login. Set HF_TOKEN and retry.")
        sys.exit(1)
    return token


def get_available_configs(
    repo_id: str,
    token: Optional[str] = None,
    fallback: Optional[List[str]] = None,
) -> List[str]:
    """The subsets a stage can process that ``repo_id`` actually holds.

    ``fallback`` lists the subsets the caller supports (default: the main text
    subsets), in menu order. It is returned whole when the Hub cannot be read or
    holds none of them.
    """
    supported = list(fallback) if fallback is not None else list(_DEFAULT_CONFIGS)
    try:
        held = get_repo_configs(repo_id, token=token)
    except HubBaselineUnavailableError:
        return supported
    return [name for name in supported if name in held] or supported


def choose_config(available: List[str], console: Optional[Console] = None) -> str:
    """Interactive picker for a dataset config name.

    Returns the single config silently when there's only one. Exits the
    process on Ctrl-C, and with status 2 when no answer can be read (a headless
    run without ``--config``).
    """
    console = console or Console()
    if len(available) == 1:
        console.print(f"[yellow]ℹ[/yellow] Single configuration available: [cyan]{available[0]}[/cyan]")
        return available[0]

    table = Table(title="Available Configurations", box=box.ROUNDED)
    table.add_column("#", style="cyan", justify="center")
    table.add_column("Configuration", style="green")
    for i, cfg in enumerate(available, 1):
        table.add_row(str(i), cfg)
    console.print(table)

    while True:
        try:
            choice = IntPrompt.ask(
                "Choose a configuration",
                choices=[str(i) for i in range(1, len(available) + 1)],
                show_choices=False,
            )
            return available[choice - 1]
        except EOFError:
            console.print("\n[red]✗[/red] No subset chosen and no terminal to ask on. "
                          "Pass [bold]--config[/bold].")
            sys.exit(2)
        except KeyboardInterrupt:
            console.print("\n[yellow]Operation cancelled.[/yellow]")
            sys.exit(0)


def resolve_config(
    repo_id: str,
    *,
    token: Optional[str] = None,
    cli_config: Optional[str] = None,
    restrict_to: Optional[List[str]] = None,
    console: Optional[Console] = None,
) -> str:
    """Resolve which dataset config to process.

    ``cli_config`` (a ``--config`` flag) wins as-is when given — scripts that
    want strict CLI validation enforce it via argparse ``choices``. Otherwise
    the menu holds the ``restrict_to`` subsets (those that make sense for the
    calling metric) the Hub repository carries, and the user picks via
    :func:`choose_config`.
    """
    console = console or Console()
    if cli_config:
        return cli_config
    with console.status("[bold green]Fetching available configurations...", spinner="dots"):
        available = get_available_configs(repo_id, token=token, fallback=restrict_to)
    return choose_config(available, console=console)


def choose_update_mode(console: Optional[Console] = None, default: str = "missing") -> str:
    """Interactive picker for the update mode ('missing' or 'all')."""
    console = console or Console()
    console.print("\n[bold]Update Mode:[/bold]")
    table = Table(box=box.SIMPLE)
    table.add_column("#", style="cyan", justify="center")
    table.add_column("Mode", style="green")
    table.add_column("Description", style="white")

    table.add_row("1", "missing", "Compute only rows without values (recommended)")
    table.add_row("2", "all", "Recalculate all values (may take longer)")

    console.print(table)

    default_choice = "1" if default == "missing" else "2"
    while True:
        try:
            choice = Prompt.ask("Choose update mode", choices=["1", "2"], default=default_choice)
            return "missing" if choice == "1" else "all"
        except KeyboardInterrupt:
            console.print("\n[yellow]Operation cancelled.[/yellow]")
            sys.exit(0)


UPDATE_MODES = ("missing", "all")


def add_update_mode_args(parser) -> None:
    """Register the two flags every enrichment stage shares.

    One definition keeps their meaning identical across stages: ``-y`` never
    selects a mode on its own account, it only accepts the documented default
    (``missing``) and skips confirmation prompts.
    """
    parser.add_argument(
        "--update-mode", choices=list(UPDATE_MODES), default=None,
        help="'missing' computes only rows without a current value (default); "
             "'all' recomputes every row",
    )
    parser.add_argument(
        "-y", "--yes", action="store_true",
        help="Accept defaults (update mode 'missing') and skip confirmation prompts",
    )


def resolve_update_mode(args, console: Optional[Console] = None) -> str:
    """Explicit flag, else 'missing' when headless or ``--yes``, else a prompt."""
    explicit = getattr(args, "update_mode", None)
    if explicit:
        return explicit
    if getattr(args, "yes", False) or not sys.stdin.isatty():
        return "missing"
    return choose_update_mode(console=console)


def confirm_full_recompute(args, mode: str, what: str) -> bool:
    """Ask before ``all`` recomputes every row; ``-y``, a dry run or a headless
    run (whose explicit ``--update-mode all`` is the decision) skip it."""
    if mode != "all" or args.yes or args.dry_run or not sys.stdin.isatty():
        return True
    try:
        return Confirm.ask(f"Recompute {what} for every row?", default=False)
    except KeyboardInterrupt:
        return False


def load_hub_dataset(
    repo_id: str,
    config_name: str,
    *,
    token: Optional[str] = None,
    console: Optional[Console] = None,
    revision: Optional[str] = None,
):
    """Load one config of a Hub dataset (train split) with a status spinner.

    Returns the ``datasets.Dataset`` pinned to the repository revision observed
    before loading. The revision is attached as ``_iwac_source_revision`` for
    the verified writer's lost-update check. Pass ``revision`` to reload the
    exact baseline used by an earlier analytical step.
    """
    from datasets import load_dataset

    console = console or Console()
    revision = revision or get_repo_revision(repo_id, token=token)
    try:
        with console.status(f"[bold green]Loading '{repo_id}' (config: {config_name})...", spinner="dots"):
            ds = load_dataset(
                repo_id, name=config_name, split="train", token=token,
                revision=revision,
            )
    except Exception as e:  # noqa: BLE001
        raise HubBaselineUnavailableError(
            f"Failed to load '{repo_id}'/{config_name} at {revision}: {e}"
        ) from e
    setattr(ds, "_iwac_source_revision", revision)
    console.print(f"[green]✓[/green] Dataset loaded: [cyan]{len(ds):,}[/cyan] rows")
    return ds


def add_columns_by_id(ds, values_frame, *, id_column: str = "o:id", types: Optional[Dict[str, Any]] = None):
    """Return ``ds`` with frame columns aligned to its item-ID order.

    Hub parquet row order is not a contract. Require unique IDs and exact set
    equality before assigning computed values, preventing silent row shifts.

    ``types`` maps a column to its ``pyarrow`` type. Declare it for any column
    that can be entirely null: otherwise Arrow infers the ``null`` type and the
    column loses its declared type on the Hub.
    """
    import pandas as pd
    import pyarrow as pa

    types = types or {}

    if id_column not in ds.column_names:
        raise ValueError(f"Dataset is missing required ID column '{id_column}'.")
    if id_column not in values_frame.columns:
        raise ValueError(f"Values frame is missing required ID column '{id_column}'.")

    dataset_ids = pd.Series(ds[id_column], dtype="string")
    frame = values_frame.copy()
    frame[id_column] = frame[id_column].astype("string")
    if dataset_ids.duplicated().any():
        raise ValueError(f"Dataset contains duplicate '{id_column}' values.")
    if frame[id_column].duplicated().any():
        raise ValueError(f"Values frame contains duplicate '{id_column}' values.")

    dataset_id_set = set(dataset_ids)
    frame_id_set = set(frame[id_column])
    if dataset_id_set != frame_id_set:
        missing = sorted(dataset_id_set - frame_id_set)[:10]
        extra = sorted(frame_id_set - dataset_id_set)[:10]
        raise ValueError(
            "ID mismatch while aligning computed columns: "
            f"missing={missing}, extra={extra}."
        )

    indexed = frame.set_index(id_column)
    updated = ds
    revision = getattr(ds, "_iwac_source_revision", None)
    for column in frame.columns:
        if column == id_column:
            continue
        if column in updated.column_names:
            updated = updated.remove_columns([column])
        values = indexed.loc[dataset_ids, column].tolist()
        values = [None if pd.isna(value) else value for value in values]
        if column in types:
            values = pa.array(values, type=types[column])
        updated = updated.add_column(column, values)
    if revision is not None:
        setattr(updated, "_iwac_source_revision", revision)
    return updated


def map_with_progress(
    ds,
    batch_fn: Callable[[Dict[str, List[Any]]], Dict[str, List[Any]]],
    *,
    batch_size: int = 1000,
    description: str = "[cyan]Processing",
    console: Optional[Console] = None,
    output_types: Optional[Dict[str, Any]] = None,
):
    """``ds.map(batched=True)`` with a Rich progress bar and cache-busting.

    Always disables the datasets ``.map()`` cache (``load_from_cache_file=False``
    plus a fresh ``new_fingerprint``) so re-runs never resurface stale computed
    columns. ``batch_fn`` takes and returns a batch dict, exactly like a plain
    ``.map`` callable.

    ``output_types`` declares the ``datasets`` feature of each column the batch
    function writes (e.g. ``{"nb_mots": Value("int64")}``). Declare them: without
    it the writer infers the type from the first batch, so a first batch that is
    all ``None`` fixes the column as ``null`` and the next batch fails with
    "Couldn't cast array of type int64 to null".
    """
    console = console or Console()
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(description, total=len(ds))

        def _with_progress(batch):
            result = batch_fn(batch)
            first = next(iter(result.values()), None)
            progress.update(task, advance=len(first) if first is not None else 0)
            return result

        features = None
        if output_types:
            features = ds.features.copy()
            features.update(output_types)
        mapped = ds.map(
            _with_progress,
            batched=True,
            batch_size=batch_size,
            desc=None,
            load_from_cache_file=False,
            new_fingerprint=str(uuid.uuid4()),
            features=features,
        )
        if hasattr(ds, "_iwac_source_revision"):
            setattr(mapped, "_iwac_source_revision", ds._iwac_source_revision)
        return mapped


def reorder_columns_after(ds, new_cols: List[str], after_col: str, console: Optional[Console] = None):
    """Move ``new_cols`` so they sit immediately after ``after_col``.

    No-ops (with an informational message) when ``after_col`` is absent — the
    new columns then stay where ``.map()``/``add_column`` left them (at the end).
    """
    console = console or Console()
    columns = list(ds.column_names)
    if after_col not in columns:
        console.print(f"[yellow]ℹ[/yellow] Column '{after_col}' not found; new columns appended at end.")
        return ds
    present_new = [c for c in new_cols if c in columns]
    remaining = [c for c in columns if c not in present_new]
    idx = remaining.index(after_col)
    ordered = remaining[: idx + 1] + present_new + remaining[idx + 1:]
    revision = getattr(ds, "_iwac_source_revision", None)
    ds = ds.select_columns(ordered)
    if revision is not None:
        setattr(ds, "_iwac_source_revision", revision)
    console.print(f"[blue]→[/blue] Columns reordered ({', '.join(present_new)} after '{after_col}')")
    return ds


def display_text_stats(
    texts: List[Any],
    column_name: str,
    *,
    chunk_bytes: Optional[int] = None,
    console: Optional[Console] = None,
) -> int:
    """Print a statistics table for a source text column; return the non-empty count.

    With ``chunk_bytes`` it also reports how many texts exceed that UTF-8 byte
    budget, i.e. will be split by a byte-bounded chunker.
    """
    console = console or Console()
    non_empty = [str(t) for t in texts if t is not None and str(t).strip()]

    table = Table(title=f"Source Column Statistics: '{column_name}'", box=box.ROUNDED)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total entries", str(len(texts)))
    table.add_row("Non-empty entries", str(len(non_empty)))
    table.add_row("Empty/None entries", str(len(texts) - len(non_empty)))
    if non_empty:
        lengths = [len(t) for t in non_empty]
        table.add_row("Avg. text length", f"{sum(lengths) / len(lengths):,.1f} characters")
        table.add_row("Max text length", f"{max(lengths):,} characters")
        if chunk_bytes is not None:
            will_chunk = sum(1 for t in non_empty if len(t.encode("utf-8")) > chunk_bytes)
            if will_chunk:
                table.add_row("Will be chunked",
                              f"[yellow]{will_chunk}[/yellow] texts > {chunk_bytes:,} UTF-8 bytes")
    console.print(table)
    return len(non_empty)


def push_dataset(
    ds,
    *,
    repo_id: str,
    config_name: str,
    token: Optional[str],
    commit_message: str,
    max_shard_size: str = "1GB",
    console: Optional[Console] = None,
    expected_revision: Optional[str] = None,
    allow_unpinned: bool = False,
) -> bool:
    """Push ``ds`` to the Hub with a status spinner. Returns True on success.

    On failure, prints a Rich error panel (full traceback goes to the log)
    and returns False — callers decide what to do with caches, summaries, etc.

    The write is checked against the revision the data was loaded from
    (``expected_revision``, else the one :func:`load_hub_dataset` attached).
    Without either the gateway cannot detect a lost update, so the push is
    refused unless the caller passes ``allow_unpinned=True``.
    """
    console = console or Console()
    try:
        source_revision = expected_revision or getattr(
            ds, "_iwac_source_revision", None
        )
        if source_revision is None and not allow_unpinned:
            raise HubBaselineUnavailableError(
                "The baseline revision of this dataset is unknown (it is lost by most "
                "dataset transformations). Pass expected_revision, or allow_unpinned=True "
                "to write without the lost-update check."
            )
        with console.status("[bold green]Pushing dataset to Hub...", spinner="dots"):
            push_dataset_verified(
                ds,
                repo_id=repo_id,
                config_name=config_name,
                token=token,
                max_shard_size=max_shard_size,
                commit_message=commit_message,
                expected_revision=source_revision,
                expected_columns=list(ds.column_names),
                expected_ids=ds["o:id"],
                console=console,
            )
        return True
    except Exception as e:  # noqa: BLE001
        console.print(Panel(
            f"[bold red]Failed to push dataset[/bold red]\n\n{e}",
            title="Error",
            border_style="red",
        ))
        logging.getLogger(__name__).error("Push error details:", exc_info=True)
        return False


def print_dry_run_panel(
    *,
    repo_id: str,
    config_name: str,
    n_rows: int,
    extra: Optional[str] = None,
    console: Optional[Console] = None,
) -> None:
    """Standard 'dry run complete, nothing pushed' panel."""
    console = console or Console()
    body = (
        "[yellow]Dry run mode — no changes pushed to Hub.[/yellow]\n\n"
        f"Would have pushed [cyan]{n_rows}[/cyan] rows to "
        f"[cyan]{repo_id}[/cyan] (config: {config_name})."
    )
    if extra:
        body += f"\n{extra}"
    console.print(Panel(body, title="Dry Run Complete", border_style="yellow"))


@dataclass
class StageOutcome:
    """What a stage's ``compute`` returns to :func:`run_column_stage`.

    ``dataset`` is what to push, or ``None`` when no cell would change.
    ``note`` is added to the dry-run and success panels. ``cache_file`` is the
    stage's resume cache: deleted once there is nothing left to resume, and
    named in the error when a push fails.
    """

    dataset: Any
    note: str = ""
    cache_file: Optional[Path] = None


def compared_outcome(before, after, columns: List[str], *, console: Console) -> StageOutcome:
    """Outcome of a stage that rewrote ``columns``: push only if a cell changed."""
    from iwac_common.enrichment import changed_row_count

    changed = changed_row_count(before, after, columns)
    console.print(f"[blue]→[/blue] Rows whose values or provenance change: [bold]{changed:,}[/bold]")
    return StageOutcome(after if changed else None, note=f"Rows changed: {changed:,} of {len(after):,}")


def run_column_stage(
    args,
    *,
    console: Console,
    subsets: List[str],
    source_column: str,
    outputs: List[str],
    compute: Callable[[Any, str, str], StageOutcome],
    commit_message: Callable[[str, str], str],
    describe: Optional[Callable[[str, str], None]] = None,
) -> int:
    """The flow shared by the stages that fill columns from one source column.

    Resolves token, subset and update mode; loads the pinned subset; asks
    before ``all`` overwrites existing ``outputs``; calls
    ``compute(ds, config_name, update_mode)``; then reports (``--dry-run``),
    skips the push (nothing changed) or pushes against the loaded revision.
    ``describe`` and ``commit_message`` receive ``(config_name, update_mode)``.
    Returns the process exit code.
    """
    token = ensure_hf_token(console=console)
    config_name = resolve_config(
        args.repo, token=token, cli_config=args.config, restrict_to=subsets, console=console,
    )
    console.print(f"[green]→[/green] Subset: [bold]{config_name}[/bold]")
    update_mode = resolve_update_mode(args, console=console)
    console.print(f"[green]✓[/green] Update mode: [cyan]{update_mode}[/cyan]")
    if describe is not None:
        describe(config_name, update_mode)

    ds = load_hub_dataset(args.repo, config_name, token=token, console=console)
    source_revision = getattr(ds, "_iwac_source_revision", None)
    if source_column not in ds.column_names:
        console.print(f"[red]✗[/red] Source column '{source_column}' not found in this subset.")
        console.print(f"[yellow]ℹ[/yellow] Available columns: {', '.join(ds.column_names)}")
        return 1
    labels = ", ".join(outputs)
    existing = [column for column in outputs if column in ds.column_names]
    if existing and not confirm_full_recompute(args, update_mode, ", ".join(existing)):
        console.print("[yellow]ℹ[/yellow] Cancelled; existing values kept.")
        return 0

    outcome = compute(ds, config_name, update_mode)
    if args.dry_run:
        print_dry_run_panel(
            repo_id=args.repo, config_name=config_name, n_rows=len(ds), console=console,
            extra=f"[dim]{outcome.note}[/dim]" if outcome.note else None,
        )
        return 0
    if outcome.dataset is None:
        _discard_resume_cache(outcome.cache_file)
        console.print("[green]✓[/green] Every value and its provenance are already current. "
                      "Nothing to push.")
        return 0
    if not push_dataset(
        outcome.dataset,
        repo_id=args.repo,
        config_name=config_name,
        token=token,
        max_shard_size=getattr(args, "max_shard_size", "1GB"),
        commit_message=commit_message(config_name, update_mode),
        console=console,
        expected_revision=source_revision,
    ):
        if outcome.cache_file is not None:
            console.print(f"[yellow]Computed values remain cached in {outcome.cache_file}; "
                          "re-run to resume.[/yellow]")
        return 1
    _discard_resume_cache(outcome.cache_file)
    console.print(Panel(
        f"[green]✓[/green] {labels} written for [bold]{config_name}[/bold]\n"
        f"[dim]{outcome.note + ' · ' if outcome.note else ''}Repository: {args.repo}\n"
        "Remember: the public dataset only changes when "
        "post-processing/publish_public.py is re-run.[/dim]",
        title="[bold green]Done[/bold green]",
        border_style="green",
    ))
    return 0


def push_computed_columns(args, values_frame, types: Dict[str, Any], *, token: str,
                          source_revision: Optional[str], commit_message: str,
                          console: Console) -> int:
    """Write the columns a report stage computed (its ``--push`` mode).

    Reloads the subset at the revision the report was computed from, joins
    ``values_frame`` on ``o:id`` and pushes, unless every cell is already on the
    Hub. Returns the process exit code.
    """
    from iwac_common.enrichment import changed_row_count

    ds = load_hub_dataset(
        args.repo, args.config, token=token, console=console, revision=source_revision,
    )
    updated = add_columns_by_id(ds, values_frame, types=types)
    changed = changed_row_count(ds, updated, list(types))
    if not changed:
        console.print("[green]✓[/green] The Hub already holds these values. Nothing to push.")
        return 0
    console.print(f"[blue]→[/blue] Rows that change: [bold]{changed:,}[/bold]")
    if not push_dataset(
        updated,
        repo_id=args.repo,
        config_name=args.config,
        token=token,
        max_shard_size=args.max_shard_size,
        commit_message=commit_message,
        console=console,
        expected_revision=source_revision,
    ):
        return 1
    console.print("[green]✓[/green] Pushed.")
    return 0


def _discard_resume_cache(cache_file: Optional[Path]) -> None:
    if cache_file is not None:
        try:
            from ._embedding_utils import delete_cache
        except ImportError:  # run as a top-level module from the checkout
            from _embedding_utils import delete_cache

        delete_cache(cache_file)


__all__ = [
    "load_environment",
    "SOURCE_CHOICES",
    "normalize_source",
    "verify_mirror_manifest",
    "display_text_stats",
    "add_update_mode_args",
    "resolve_update_mode",
    "write_run_manifest",
    "ensure_hf_token",
    "get_available_configs",
    "choose_config",
    "resolve_config",
    "choose_update_mode",
    "load_hub_dataset",
    "add_columns_by_id",
    "load_subset_dataframe",
    "map_with_progress",
    "reorder_columns_after",
    "push_dataset",
    "print_dry_run_panel",
    "confirm_full_recompute",
    "StageOutcome",
    "compared_outcome",
    "run_column_stage",
    "push_computed_columns",
    "REPO_ROOT",
    "PRIVATE_REPO_ID",
    "PUBLIC_REPO_ID",
]
