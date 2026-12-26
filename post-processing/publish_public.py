#!/usr/bin/env python3
"""
publish_public.py
=================

Project the PRIVATE full mirror (fmadore/islam-west-africa-collection-full)
onto the PUBLIC dataset (fmadore/islam-west-africa-collection), masking full
text PER ROW according to whether it is public on the Omeka S source.

This script is the ONLY writer to the public repo. Upload and post-processing
scripts all target the private repo; run this afterwards to refresh the
public projection.

Full text is NOT stripped wholesale. The content columns (see
iwac_common/repos.py CONTENT_COLUMNS: OCR + lemma_text + lemma_nostop) are
blanked ONLY for rows whose ``OCR_is_public`` flag is False — i.e. items
whose ``bibo:content`` is private on Omeka. Items whose full text is already
public on the source (verified: ~61% of articles, ~89% of publications,
25/26 documents, 7/867 references) keep their OCR and lemmas. Lemmas derive
from OCR, so they follow the same per-row mask.

A subset that has content columns but no ``OCR_is_public`` flag aborts the
push (run the upload scripts / backfill first) — never silently leaks.

Private parent items are excluded entirely. Direct source fields marked private
are masked, including private AI summaries or sentiment justifications. The
existing reviewed policy retains computed embeddings, topics and metrics for
public items whose OCR is private; this is a disclosure decision, not a claim
that embeddings cannot reveal text. Private input/configuration hashes are
removed. Missing item/property visibility metadata requires an Omeka refresh.
``related_articles`` lists keep only neighbours published in the same subset;
an entry naming any other id is stripped here and refused by the gateway.

Two guards protect against NEW full-text columns slipping through:

1. An explicit per-subset column allowlist (iwac_common/public_columns.json):
   ANY column not listed there aborts the push. Approve reviewed columns with
   --approve-columns (persisted to the JSON; commit the change).
2. A prose-length heuristic as a second layer: an unexpected string/list
   column with prose-length values aborts the push unless it is a known
   content column or allow-listed here.

All selected subsets and their exact card metadata commit atomically with a
server-enforced parent revision. Both guards run before the commit. Verification
then checks every Parquet shard's complete schema and the published row IDs at
that immutable revision; no separately published schema-repair step is needed.

Usage
-----
    # Preview what would change, push nothing
    python post-processing/publish_public.py --dry-run

    # Publish all subsets (asks for confirmation)
    python post-processing/publish_public.py

    # Publish selected subsets non-interactively
    python post-processing/publish_public.py --config articles,references -y

    # Squash the public repo's git history so previously public OCR/lemma
    # parquet files disappear from old revisions. DESTRUCTIVE to history
    # (downloads pinned to old revisions break). This was a one-time operation
    # after the first stripped publish, and it is now REFUSED on any repo that
    # carries a DOI: a DOI cites one revision, and squashing would make that
    # revision unreachable. The production public repo has one
    # (10.57967/hf/9857), so this only still works on a scratch repo.
    python post-processing/publish_public.py --squash -y
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any

# Make ``post-processing/_common.py`` importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import ensure_hf_token, load_environment, PRIVATE_REPO_ID, PUBLIC_REPO_ID  # noqa: E402
from iwac_common.hub import (  # noqa: E402
    ConcurrentHubWriteError,
    HubBaselineUnavailableError,
    HubWriteError,
    HubWriteLockedError,
    get_repo_revision,
    load_hub_columns,
    push_datasets_verified,
)
from iwac_common.repos import (  # noqa: E402
    CONTENT_COLUMNS,
    PUBLIC_COLUMNS_FILE,
    load_public_columns,
)
from iwac_common.sentiment_panel import all_justification_columns  # noqa: E402
from iwac_common.schema import ALL_CONFIGS, dataset_to_pandas  # noqa: E402
from iwac_common.write_policy import (  # noqa: E402
    PublicationPolicyError,
    prepare_public_projection,
    strict_public_flag,
)

load_environment()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pandas as pd  # noqa: E402
from datasets import load_dataset  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from rich import box  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.prompt import Confirm  # noqa: E402
from rich.table import Table  # noqa: E402

console = Console()

# Long-text columns that are legitimately public (shown on the public Omeka
# pages or derived commentary, not the protected full text).
PUBLIC_TEXT_ALLOWLIST = {
    "tableOfContents",
    "descriptionAI",
    "descriptionAI_en",
    "abstract",
    "abstract_en",
    "Description",
    "lda_topic_label",
    # Sentiment justifications, for every panel member including frozen ones.
    # Derived rather than listed so rotating the panel cannot leave a new
    # model's justifications tripping the prose guard.
    *all_justification_columns(),
}

# Heuristic thresholds for "this looks like full text": mean length of
# non-empty values, and a hard per-value ceiling.
SUSPECT_MEAN_CHARS = 3_000
SUSPECT_MAX_CHARS = 30_000


def _value_text_len(v) -> int:
    """Character length of a value for the prose heuristic: strings count
    directly; sequences of strings count their joined length, nested ones
    included (a full text stored as list[str] chunks must not evade the guard).

    ``Dataset.to_pandas()`` delivers an Arrow ``list<string>`` cell as a
    ``numpy.ndarray``, not a list, so arrays are unwrapped too."""
    import numpy as np

    if isinstance(v, str):
        return len(v)
    if isinstance(v, (list, tuple, np.ndarray)):
        return sum(_value_text_len(x) for x in v)
    return 0


def find_suspect_columns(df, handled: set[str]) -> list[tuple[str, int, int]]:
    """Return (column, mean_len, max_len) for prose-length columns that are
    not already handled (content columns, masked per-row) nor allow-listed —
    i.e. NEW full-text columns that need classifying.

    Second defense layer behind the explicit column allowlist: scans object
    AND pandas-StringDtype columns, and unwraps list values, so chunked or
    typed text columns can't slip past on a technicality."""
    from pandas.api.types import is_numeric_dtype, is_bool_dtype, is_datetime64_any_dtype

    suspects = []
    for col in df.columns:
        if col in PUBLIC_TEXT_ALLOWLIST or col in handled:
            continue
        dtype = df[col].dtype
        if is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_datetime64_any_dtype(dtype):
            continue
        lengths = df[col].dropna().map(_value_text_len)
        lengths = lengths[lengths > 0]
        if lengths.empty:
            continue
        mean_len, max_len = int(lengths.mean()), int(lengths.max())
        if mean_len > SUSPECT_MEAN_CHARS or max_len > SUSPECT_MAX_CHARS:
            suspects.append((col, mean_len, max_len))
    return suspects


class SquashRefusedError(RuntimeError):
    """History squashing would break a citation, or its safety is unknown."""


def assert_squash_allowed(repo_id: str, *, token, api=None) -> None:
    """Refuse ``super_squash_history`` on a repo with a DOI — or whose tags
    cannot be read, which is the same risk unverified.

    Hugging Face mints a dataset DOI against one revision. Squashing rewrites
    history into a single new commit, so the cited revision stops resolving:
    every existing citation of the dataset would point at nothing.
    """
    api = api or HfApi(token=token)
    try:
        info = api.dataset_info(repo_id=repo_id)
    except Exception as exc:  # noqa: BLE001 - fail closed on an unknown state
        raise SquashRefusedError(
            f"Cannot read the tags of {repo_id!r} ({exc}); refusing to squash "
            "a history that may carry a DOI."
        ) from exc
    dois = [str(tag) for tag in (getattr(info, "tags", None) or [])
            if str(tag).lower().startswith("doi:")]
    if dois:
        raise SquashRefusedError(
            f"{repo_id!r} carries {', '.join(dois)}. A DOI cites a specific "
            "revision; squashing the history would make it unreachable. Refusing."
        )


class MissingFlagError(RuntimeError):
    """A subset has content columns but no ``OCR_is_public`` flag — masking
    is impossible, so publishing must abort rather than leak."""


class InvalidFlagError(RuntimeError):
    """``OCR_is_public`` contains a non-boolean value and is untrustworthy."""


def mask_content_columns(public_df, cfg: str) -> tuple[list[str], int, int]:
    """Blank the content columns of ``public_df`` IN PLACE for every row
    whose ``OCR_is_public`` flag is false (null → private, conservative).
    Non-boolean values are rejected rather than interpreted by truthiness.

    Returns ``(content_cols, kept, blanked)``. Raises
    :class:`MissingFlagError` if content columns exist without the flag.
    This is the privacy boundary — covered by tests/test_publish_public.py.
    """
    content_cols = [c for c in CONTENT_COLUMNS.get(cfg, []) if c in public_df.columns]
    if not content_cols:
        return [], 0, 0
    if "OCR_is_public" not in public_df.columns:
        raise MissingFlagError(
            f"'{cfg}' has content columns {content_cols} but no 'OCR_is_public' "
            f"flag; full text cannot be masked per row."
        )
    import numpy as np

    def strict_flag(value) -> bool:
        if pd.isna(value):
            return False
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        raise InvalidFlagError(
            f"'{cfg}' has non-boolean OCR_is_public value {value!r} "
            f"({type(value).__name__}); refusing a truthiness-based rights decision."
        )

    is_public = public_df["OCR_is_public"].map(strict_flag)
    private_mask = ~is_public
    for col in content_cols:
        # Blank the full text (and its lemmas) only for private-content rows.
        public_df.loc[private_mask, col] = ""
    return content_cols, int(is_public.sum()), int(private_mask.sum())


def check_column_allowlist(cfg: str, df, approve: set[str]) -> list[str]:
    """Primary guard: every column must be explicitly allow-listed in
    ``iwac_common/public_columns.json`` before it reaches the public repo.

    Returns the list of columns newly approved for this run. Persistence is
    deferred until the verified push has returned, so previews, cancelled runs
    and refused or failed publications never edit the allowlist.
    Aborts on any unknown column that was not passed via --approve-columns.
    """
    allowlist = load_public_columns()
    if cfg not in allowlist:
        console.print(
            f"[red]✗[/red] Subset [bold]{cfg}[/bold] has no entry in "
            f"{PUBLIC_COLUMNS_FILE}. Add one (see the file's _readme). Aborting."
        )
        sys.exit(1)

    unknown = [c for c in df.columns if c not in allowlist[cfg]]
    if not unknown:
        return []

    to_approve = [c for c in unknown if c in approve]
    still_unknown = [c for c in unknown if c not in approve]

    if still_unknown:
        console.print(
            f"[red]✗[/red] [bold]{cfg}[/bold]: column(s) not in the public "
            f"allowlist: [red]{', '.join(still_unknown)}[/red]"
        )
        for col, mean_len, max_len in find_suspect_columns(df[still_unknown], handled=set()):
            console.print(
                f"    [red]{col}[/red] looks like prose (mean {mean_len:,} chars, "
                f"max {max_len:,}) — if it can hold private full text, add it to "
                f"CONTENT_COLUMNS instead of the allowlist!"
            )
        console.print(
            "    Review each column, then either re-run with "
            "[cyan]--approve-columns col1,col2[/cyan] or edit "
            f"{PUBLIC_COLUMNS_FILE} directly. Aborting — nothing pushed."
        )
        sys.exit(1)

    console.print(
        f"[yellow]⚠[/yellow] [bold]{cfg}[/bold]: reviewed new public column(s) "
        f"{', '.join(to_approve)}; they will be recorded only if publishing proceeds."
    )
    return to_approve


def persist_public_column_approvals(approved_by_config: dict[str, list[str]]) -> None:
    """Persist reviewed allowlist additions once the verified push succeeded."""
    import json

    if not any(approved_by_config.values()):
        return
    with open(PUBLIC_COLUMNS_FILE, encoding="utf-8") as f:
        raw = json.load(f)
    for cfg, columns in approved_by_config.items():
        if columns:
            # Append in review order: the file's grouping is curated, so a
            # re-sort would scatter related columns.
            existing = raw.setdefault(cfg, [])
            existing.extend(c for c in dict.fromkeys(columns) if c not in existing)
    # Atomic replace: an interrupted write must not truncate the allowlist.
    temporary = f"{PUBLIC_COLUMNS_FILE}.{os.getpid()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, PUBLIC_COLUMNS_FILE)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    console.print(
        f"[yellow]⚠[/yellow] Recorded reviewed public columns in "
        f"{os.path.basename(PUBLIC_COLUMNS_FILE)} — commit this change."
    )


def build_public_dataset(public_df, features):
    """Arrow dataset of one projected subset, with the private schema restored.

    Embedding cells stay numpy arrays: with the explicit ``features`` Arrow
    converts them to the same ``list<float32>`` column a list of Python floats
    would give (tests/test_publish_public.py), without the ~8x larger
    intermediate copy for every subset at once.
    """
    from datasets import Dataset

    return Dataset.from_pandas(public_df, preserve_index=False, features=features)


@dataclass
class SubsetPlan:
    """One projected subset, ready for the gateway."""

    config: str
    frame: pd.DataFrame
    features: Any
    content_columns: list[str]
    kept: int
    blanked: int
    approved: list[str]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publish the public projection (private full mirror minus private columns)."
    )
    parser.add_argument("--repo-private", default=PRIVATE_REPO_ID)
    parser.add_argument("--repo-public", default=PUBLIC_REPO_ID)
    parser.add_argument(
        "--config",
        dest="config",
        default=",".join(ALL_CONFIGS),
        help=f"Comma-separated subsets to publish (default: {','.join(ALL_CONFIGS)})",
    )
    # Deprecated alias (pre-2026-07 invocations used --configs); hidden from --help.
    parser.add_argument("--configs", dest="config", help=argparse.SUPPRESS)
    parser.add_argument("--max-shard-size", default="1GB")
    parser.add_argument("--dry-run", action="store_true", help="Report only; push nothing")
    parser.add_argument(
        "--approve-columns",
        default="",
        help="Comma-separated column names to add to the public allowlist "
             "(iwac_common/public_columns.json) after review. Without this, any "
             "column not already allow-listed aborts the push.",
    )
    parser.add_argument(
        "--squash",
        action="store_true",
        help="After publishing, super-squash the PUBLIC repo history into one commit "
             "(purges previously public OCR/lemma files from old revisions; irreversible). "
             "Refused on any repo that carries a DOI.",
    )
    parser.add_argument("-y", "--yes", action="store_true", help="Skip confirmation prompts")
    return parser


def parse_configs(parser: argparse.ArgumentParser, value: str) -> list[str]:
    configs = list(dict.fromkeys(c.strip() for c in value.split(",") if c.strip()))
    if not configs:
        parser.error("Choose at least one subset")
    unknown = [c for c in configs if c not in ALL_CONFIGS]
    if unknown:
        console.print(f"[red]✗[/red] Unknown config(s): {unknown}. Valid: {ALL_CONFIGS}")
        sys.exit(1)
    return configs


def prepare_subset(
    cfg: str, *, repo: str, revision: str, token: str, approve: set[str]
) -> SubsetPlan:
    """Load, project and guard one subset. Exits on any policy violation."""
    with console.status(f"[bold green]Loading '{cfg}' from {repo}...", spinner="dots"):
        ds = load_dataset(repo, name=cfg, split="train", token=token, revision=revision)
    try:
        public_df, excluded_items = prepare_public_projection(dataset_to_pandas(ds), cfg)
    except PublicationPolicyError as exc:
        console.print(f"[red]✗[/red] {exc}")
        sys.exit(1)
    if excluded_items:
        console.print(f"[yellow]ℹ[/yellow] {cfg}: excluded {excluded_items:,} non-public items")
    stripped = public_df.attrs.get("neighbour_entries_removed", 0)
    if stripped:
        console.print(
            f"[yellow]⚠[/yellow] {cfg}: removed {stripped:,} related-item entries naming "
            "unpublished items; re-run related_articles.py --push to refill the lists"
        )
    # The pandas hop below is only for masking and the prose heuristics;
    # the private schema is restored exactly when the frame goes back to
    # Arrow (a bare from_pandas turns nullable ints into float64).
    from datasets import Features
    features = Features({column: ds.features[column] for column in public_df.columns})

    # Primary guard: every column must be explicitly allow-listed.
    approved = check_column_allowlist(cfg, public_df, approve)

    # The projection above has already masked private full text; this second,
    # independent pass also counts the rows for the plan table.
    try:
        content_cols, kept, blanked = mask_content_columns(public_df, cfg)
    except (MissingFlagError, InvalidFlagError) as exc:
        console.print(
            f"[red]✗[/red] {exc} Re-run the upload script (or the backfill) "
            f"so full text can be masked per row. Aborting."
        )
        sys.exit(1)

    # Guard: the content columns are handled (masked); flag any OTHER
    # prose-length column that we have not classified.
    suspects = find_suspect_columns(public_df, handled=set(content_cols))
    if suspects:
        console.print(f"[red]✗[/red] [bold]{cfg}[/bold]: unclassified prose-length column(s):")
        for col, mean_len, max_len in suspects:
            console.print(f"    [red]{col}[/red] (mean {mean_len:,} chars, max {max_len:,})")
        console.print("    Add them to CONTENT_COLUMNS (iwac_common/repos.py) or "
                      "PUBLIC_TEXT_ALLOWLIST (this script), then re-run.")
        sys.exit(1)
    return SubsetPlan(cfg, public_df, features, content_cols, kept, blanked, approved)


def private_authority_links(
    df: pd.DataFrame, private_ids: set[str]
) -> dict[str, dict[str, list[str]]]:
    """``{column: {authority id: [o:id, …]}}`` for links to private authorities."""
    found: dict[str, dict[str, list[str]]] = {}
    for column in (c for c in df.columns if c.endswith("_ids")):
        for row_id, value in zip(df["o:id"], df[column]):
            if not isinstance(value, str) or not value:
                continue
            for authority in value.split("|"):
                if authority.strip() in private_ids:
                    found.setdefault(column, {}).setdefault(authority.strip(), []).append(str(row_id))
    return found


def report_private_authority_links(
    plans: list[SubsetPlan], *, repo: str, revision: str, token: str
) -> int:
    """Warn when public rows name an ``index`` record that is itself private.

    Omeka marks each *value* public or private, not the record it links to, so
    a public ``subject`` can carry the title and id of a private authority. This
    is a report, not a mask: whether to withhold the label is a rights decision
    for Omeka (make the link or the record's visibility consistent).
    """
    try:
        index = load_hub_columns(
            repo, "index", revision=revision, columns=["o:id", "item_is_public"], token=token,
        )
        private_ids = {
            str(i) for i, public in zip(index["o:id"], index["item_is_public"])
            if not strict_public_flag(public, field="item_is_public")
        }
    except Exception as exc:  # noqa: BLE001 - an extra report must not block publication
        console.print(f"[yellow]⚠[/yellow] Links to private authorities were not checked: {exc}")
        return 0
    total = 0
    for plan in plans:
        for column, links in private_authority_links(plan.frame, private_ids).items():
            rows = {row for ids in links.values() for row in ids}
            total += len(rows)
            console.print(
                f"[yellow]⚠[/yellow] {plan.config}.{column}: {len(rows):,} public row(s) name "
                f"{len(links):,} private index record(s), e.g. {', '.join(sorted(links)[:5])}. "
                "Their titles and ids will be published; review them on Omeka."
            )
    return total


def show_plan(plans: list[SubsetPlan]) -> None:
    table = Table(title="Projection Plan (full text masked per row by OCR_is_public)", box=box.ROUNDED)
    table.add_column("Subset", style="cyan")
    table.add_column("Rows", justify="right", style="green")
    table.add_column("Content cols", style="yellow")
    table.add_column("OCR kept", justify="right", style="green")
    table.add_column("OCR blanked", justify="right", style="red")
    table.add_column("Public cols", justify="right", style="blue")
    for plan in plans:
        table.add_row(
            plan.config, f"{len(plan.frame):,}", ", ".join(plan.content_columns) or "—",
            f"{plan.kept:,}" if plan.content_columns else "—",
            f"{plan.blanked:,}" if plan.content_columns else "—",
            str(len(plan.frame.columns)),
        )
    console.print(table)


def publish_plans(
    plans: list[SubsetPlan], args: argparse.Namespace, *,
    token: str, source_revision: str, target_revision: str | None,
) -> None:
    """Commit every plan atomically, then record the reviewed columns."""
    approved = {plan.config: plan.approved for plan in plans}
    prepared = {
        plan.config: build_public_dataset(plan.frame, plan.features) for plan in plans
    }
    with console.status("[bold green]Publishing all selected subsets atomically...", spinner="dots"):
        result = push_datasets_verified(
            prepared,
            repo_id=args.repo_public,
            token=token,
            max_shard_size=args.max_shard_size,
            commit_message=f"Public projection of {','.join(prepared)} from private mirror @ {source_revision}",
            expected_revision=target_revision,
            mode="public_projection",
            console=console,
            # Reviewed this run; persisted only after the verified push.
            approved_columns=approved,
        )
    console.print(
        f"[green]✓[/green] Published {len(prepared)} subset(s) together at {result.after_revision}"
    )
    # Only a verified publication makes the reviewed columns part of the
    # allowlist; a refused or failed push leaves the file untouched.
    persist_public_column_approvals(approved)


def squash_history(args: argparse.Namespace, token: str) -> None:
    console.print(Panel(
        "[bold yellow]About to super-squash the PUBLIC repo history.[/bold yellow]\n"
        "All previous revisions (including ones still containing OCR/lemma parquet "
        "files) become unreachable. Pinned downloads to old commits will break.\n"
        "This cannot be undone.",
        title="[red]History purge[/red]", border_style="red",
    ))
    if not args.yes and not Confirm.ask("Proceed with super_squash_history?", default=False):
        console.print("[yellow]Squash skipped.[/yellow]")
        return
    api = HfApi(token=token)
    try:
        # Re-checked: a DOI can be minted while the projection runs.
        assert_squash_allowed(args.repo_public, token=token, api=api)
    except SquashRefusedError as exc:
        console.print(f"[red]✗[/red] --squash refused: {exc}")
        sys.exit(1)
    api.super_squash_history(repo_id=args.repo_public, repo_type="dataset")
    console.print(f"[green]✓[/green] History of {args.repo_public} squashed to a single commit.")


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if any(a == "--configs" or a.startswith("--configs=") for a in sys.argv[1:]):
        console.print("[yellow]⚠[/yellow] --configs is deprecated; use --config.")
    if args.repo_private == args.repo_public:
        parser.error("Source and target repositories must differ")
    configs = parse_configs(parser, args.config)
    token = ensure_hf_token(console=console)

    if args.squash:
        # Checked before anything is loaded or pushed, so a refused squash
        # never leaves a half-finished run behind.
        try:
            assert_squash_allowed(args.repo_public, token=token)
        except SquashRefusedError as exc:
            console.print(f"[red]✗[/red] --squash refused: {exc}")
            sys.exit(1)

    console.print(Panel(
        f"[bold]Source (private):[/bold] {args.repo_private}\n"
        f"[bold]Target (public):[/bold] {args.repo_public}\n"
        f"[bold]Subsets:[/bold] {', '.join(configs)}\n"
        f"[bold]Mode:[/bold] {'[yellow]dry-run[/yellow]' if args.dry_run else '[green]publish[/green]'}",
        title="[bold blue]Public Projection", border_style="blue",
    ))

    # The write parent is fixed before the projection is built: a publisher
    # that lands while this run prepares must make this push conflict, not
    # become its parent and be overwritten by an older projection (#64).
    try:
        source_revision = get_repo_revision(args.repo_private, token=token)
        target_revision = None if args.dry_run else get_repo_revision(args.repo_public, token=token)
    except HubBaselineUnavailableError as exc:
        console.print(f"[red]✗[/red] {exc}")
        sys.exit(1)

    approve = {c.strip() for c in args.approve_columns.split(",") if c.strip()}
    plans = [
        prepare_subset(cfg, repo=args.repo_private, revision=source_revision,
                       token=token, approve=approve)
        for cfg in configs
    ]
    report_private_authority_links(
        plans, repo=args.repo_private, revision=source_revision, token=token
    )
    show_plan(plans)

    if args.dry_run:
        console.print(Panel("[yellow]Dry run — nothing pushed.[/yellow]", border_style="yellow"))
        return
    if not args.yes and not Confirm.ask(
        f"Push {len(plans)} subset(s) to [cyan]{args.repo_public}[/cyan]?", default=False
    ):
        console.print("[yellow]Cancelled.[/yellow]")
        return

    try:
        current_source_revision = get_repo_revision(args.repo_private, token=token)
        if current_source_revision != source_revision:
            console.print(
                f"[red]✗[/red] The private source changed from {source_revision} to "
                f"{current_source_revision} while the projection was prepared. "
                "Reload and rebuild it; nothing was pushed."
            )
            sys.exit(1)
        publish_plans(plans, args, token=token,
                      source_revision=source_revision, target_revision=target_revision)
    except (
        HubBaselineUnavailableError,
        ConcurrentHubWriteError,
        HubWriteError,
        HubWriteLockedError,
    ) as exc:
        console.print(Panel(
            f"[bold red]Public projection stopped[/bold red]\n\n{exc}",
            title="Hub safety guard",
            border_style="red",
        ))
        sys.exit(1)

    if args.squash:
        squash_history(args, token)
    console.print("[green]✓[/green] Done!")


if __name__ == "__main__":
    main()
