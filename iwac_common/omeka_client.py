"""Async Omeka S API client shared by every IWAC upload script.

Extracted from the (formerly duplicated) infrastructure in:
    articles/upload_newspaper_hf.py
    audiovisual/upload_audiovisual_hf.py
    document/upload_documents_hf.py
    islamic-publications/upload_Islamic_publications_hf.py
    index/upload_index_hf.py
    reference/upload_reference_hf.py

Each subset script builds its own ``Config`` (with the appropriate
``CACHE_DIR``) and either uses ``OmekaApiClient`` directly or subclasses it.
"""

from __future__ import annotations

import asyncio
import functools
import gzip
import hashlib
import io
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Type, Union
from urllib.parse import quote_plus

import aiofiles
import aiohttp
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from . import settings as _settings  # noqa: F401 -- importing it loads .env once
from .field_mappers import IWAC_IDENTIFIER_RE, get_iwac_identifier


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Omeka API + cache settings loaded from environment variables.

    Each subset script instantiates this with its own ``CACHE_DIR`` so the
    on-disk caches stay separated. ``API_URL``, ``API_KEY_IDENTITY`` and
    ``API_KEY_CREDENTIAL`` are read from the environment by default.
    """

    API_URL: str = field(
        default_factory=lambda: os.getenv("OMEKA_BASE_URL", "https://islam.zmo.de/api")
    )
    API_KEY_IDENTITY: str = field(
        default_factory=lambda: os.getenv("OMEKA_KEY_IDENTITY", "")
    )
    API_KEY_CREDENTIAL: str = field(
        default_factory=lambda: os.getenv("OMEKA_KEY_CREDENTIAL", "")
    )
    CACHE_DIR: str = ".cache_omk"
    CACHE_HOURS: int = 24

    def require_full_access_credentials(self) -> None:
        """A full refresh must never silently switch to anonymous records."""
        if not self.API_KEY_IDENTITY.strip() or not self.API_KEY_CREDENTIAL.strip():
            raise ValueError(
                "Full Omeka refresh requires OMEKA_KEY_IDENTITY and "
                "OMEKA_KEY_CREDENTIAL. Anonymous responses omit private "
                "items and values and cannot replace the complete mirror."
            )


# ---------------------------------------------------------------------------
# Disk cache (gzipped JSON)
# ---------------------------------------------------------------------------


class Cache:
    """Async on-disk cache, one gzipped JSON file per request key."""

    def __init__(self, directory: str, hours: int = 24):
        self.dir = directory
        self.duration = timedelta(hours=hours)
        os.makedirs(directory, exist_ok=True)

    def _path(self, key: str) -> str:
        name = hashlib.md5(key.encode()).hexdigest() + ".json.gz"
        return os.path.join(self.dir, name)

    async def get(self, key: str) -> Optional[Any]:
        path = self._path(key)
        if not os.path.exists(path):
            return None
        mtime = datetime.fromtimestamp(os.path.getmtime(path))
        if datetime.now() - mtime > self.duration:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            return None
        try:
            async with aiofiles.open(path, "rb") as f:
                data = await f.read()
            with gzip.open(io.BytesIO(data), "rt", encoding="utf-8") as gz:
                return json.load(gz)
        except (OSError, EOFError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring corrupt cache entry %s: %s", path, exc)
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            return None

    async def set(self, key: str, value: Any) -> None:
        path = self._path(key)
        tmp_path = f"{path}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        buf = io.BytesIO()
        with gzip.open(buf, "wt", encoding="utf-8") as gz:
            json.dump(value, gz)
        try:
            async with aiofiles.open(tmp_path, "wb") as f:
                await f.write(buf.getvalue())
            os.replace(tmp_path, path)
        finally:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------------------
# HTTP connection manager
# ---------------------------------------------------------------------------


class ConnectionManager:
    """Process-wide aiohttp session, lazily created and reused."""

    def __init__(self) -> None:
        self._session: Optional[aiohttp.ClientSession] = None

    async def get(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(limit=20),
                timeout=aiohttp.ClientTimeout(total=30),
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()


conn_manager = ConnectionManager()


# ---------------------------------------------------------------------------
# Credential-safe transport errors
# ---------------------------------------------------------------------------

#: Omeka S authenticates through query parameters, so every request URL
#: carries the key. aiohttp puts that URL into ``str(ClientResponseError)``,
#: which is how a single 503 used to print ``key_credential=…`` into every
#: retry warning and the final abort panel.
_SENSITIVE_PARAMS = ("key_identity", "key_credential")
_SENSITIVE_RE = re.compile(
    r"(?P<name>" + "|".join(_SENSITIVE_PARAMS) + r")=(?P<value>[^&\s'\"]*)",
    re.IGNORECASE,
)

#: HTTP statuses worth retrying. Every other 4xx (401 bad key, 403, 404) is
#: permanent: retrying it only spends the backoff ladder before failing anyway.
RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})


def redact_secrets(text: object, secrets: Iterable[str] = ()) -> str:
    """Mask Omeka key parameters, and any literal ``secrets``, in ``text``.

    Literal values are masked in both plain and URL-encoded form, so a secret
    survives neither in a query string nor in free text.
    """
    result = _SENSITIVE_RE.sub(lambda m: f"{m.group('name')}=***", str(text))
    for secret in secrets:
        if not secret:
            continue
        for form in {secret, quote_plus(secret)}:
            result = result.replace(form, "***")
    return result


class OmekaTransportError(RuntimeError):
    """A sanitized Omeka request failure.

    Raised in place of aiohttp's own exceptions, with ``from None`` so the
    original (whose message and ``request_info`` carry the authenticated URL)
    is not chained into tracebacks. ``retryable`` tells :func:`async_retry`
    whether another attempt can help.
    """

    def __init__(self, message: str, *, status: Optional[int] = None, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


def _sanitized_transport_error(
    exc: BaseException, endpoint: str, secrets: Iterable[str]
) -> OmekaTransportError:
    if isinstance(exc, aiohttp.ClientResponseError):
        return OmekaTransportError(
            f"HTTP {exc.status} ({redact_secrets(exc.message, secrets)}) for "
            f"Omeka endpoint '{endpoint}'",
            status=exc.status,
            retryable=exc.status in RETRYABLE_STATUSES,
        )
    if isinstance(exc, asyncio.TimeoutError):
        return OmekaTransportError(f"Timeout for Omeka endpoint '{endpoint}'")
    return OmekaTransportError(
        f"{type(exc).__name__} for Omeka endpoint '{endpoint}': "
        f"{redact_secrets(exc, secrets)}"
    )


# ---------------------------------------------------------------------------
# Async retry decorator
# ---------------------------------------------------------------------------


def async_retry(
    max_tries: int = 5,
    exceptions: Union[Type[Exception], tuple] = (
        aiohttp.ClientError,
        asyncio.TimeoutError,
        OmekaTransportError,
    ),
):
    """Retry an async callable with exponential backoff (1, 2, 4, … seconds).

    The last failed attempt re-raises the original exception (no trailing
    backoff sleep). An exception whose ``retryable`` attribute is false — a
    permanent HTTP status — is re-raised at once. Warnings go through
    :func:`redact_secrets`, whatever the exception type.
    """

    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(max_tries):
                try:
                    return await func(*args, **kwargs)
                except exceptions as exc:
                    if attempt == max_tries - 1 or not getattr(exc, "retryable", True):
                        raise
                    logger.warning(
                        f"{func.__name__}: tentative {attempt + 1}/{max_tries} échouée "
                        f"({redact_secrets(exc)})"
                    )
                    await asyncio.sleep(2**attempt)

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Omeka API client
# ---------------------------------------------------------------------------


class TruncatedFetchError(RuntimeError):
    """The paginated fetch returned fewer items than the API's
    ``Omeka-S-Total-Results`` header reports — a partial response or a stale
    cache. Aborting protects the Hub dataset from a silent mass-delete."""


class MediaFetchGuardError(RuntimeError):
    """At least one per-item media lookup failed without explicit override.

    A lookup error is different from a genuine absence. By default even one
    fails the run; with the explicit override, item-aware field preservation
    carries the affected values forward from the Hub baseline.

    Observed 2026-07-27: a VPN made islam.zmo.de unreachable mid-run and
    1,501 publications were on course to lose every PDF URL."""


class MediaFetchStats:
    """Counts per-item media lookups and the fields each failure affects.

    Both primary-media and IIIF helpers report here. Absences are never counted
    — an item with no primary media makes no attempt — so the rate measures
    transport/parse failures rather than sparse media coverage.
    """

    def __init__(self) -> None:
        self.attempted = 0
        self.failed = 0
        self.failed_fields_by_item: dict[str, set[str]] = {}

    def reset(self) -> None:
        self.attempted = 0
        self.failed = 0
        self.failed_fields_by_item = {}

    def record_attempt(self) -> None:
        self.attempted += 1

    def record_failure(
        self, item_id: Union[str, int, None] = None, fields: Iterable[str] = ()
    ) -> None:
        self.failed += 1
        if item_id is not None:
            self.failed_fields_by_item.setdefault(str(item_id), set()).update(fields)

    @property
    def failure_rate(self) -> float:
        return self.failed / self.attempted if self.attempted else 0.0

    def check(self, *, allow_failures: bool = False) -> Optional[str]:
        """Raise :class:`MediaFetchGuardError` on any media failure.

        Returns a human-readable summary when failures are explicitly allowed,
        else ``None`` when every attempted lookup succeeded.
        """
        if not self.failed:
            return None
        summary = (
            f"{self.failed:,}/{self.attempted:,} media lookups failed "
            f"({self.failure_rate:.0%})"
        )
        if not allow_failures:
            raise MediaFetchGuardError(
                f"{summary}. Even one transient failure can blank a good "
                "PDF/thumbnail URL or drop a mapper row, so the run fails closed. "
                "Check connectivity to the Omeka host (a VPN or DNS change is "
                "the usual cause) and re-run. Use "
                "--allow-media-failures only if the media really are gone."
            )
        return summary


#: Process-wide media-lookup counters; ``upload_runner`` resets per run.
media_stats = MediaFetchStats()


class OmekaApiClient:
    """Minimal async client for the Omeka S REST API.

    Subset scripts that need to fetch a single resource class call
    :meth:`fetch_items`. Scripts that need multiple classes (``reference``,
    ``index``) loop over them at the call site.
    """

    def __init__(
        self,
        cfg: Config,
        use_cache: bool = True,
        console: Optional[Console] = None,
    ):
        self.cfg = cfg
        self.cache = Cache(cfg.CACHE_DIR, cfg.CACHE_HOURS) if use_cache else None
        self.console = console or Console()

    def _secrets(self) -> tuple[str, ...]:
        return (self.cfg.API_KEY_IDENTITY, self.cfg.API_KEY_CREDENTIAL)

    def _auth_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        request_params = dict(params)
        request_params.update(
            {
                "key_identity": self.cfg.API_KEY_IDENTITY,
                "key_credential": self.cfg.API_KEY_CREDENTIAL,
            }
        )
        return request_params

    @async_retry()
    async def _get(self, endpoint: str, params: Dict[str, Any]) -> Any:
        url = f"{self.cfg.API_URL}/{endpoint}"
        sess = await conn_manager.get()
        try:
            async with sess.get(url, params=self._auth_params(params)) as resp:
                resp.raise_for_status()
                return await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise _sanitized_transport_error(exc, endpoint, self._secrets()) from None
        except json.JSONDecodeError as exc:
            # A 200 whose body was cut off: another attempt can succeed.
            raise OmekaTransportError(
                f"Invalid JSON from Omeka endpoint '{endpoint}': {exc.msg}"
            ) from None

    def _cache_key(self, endpoint: str, params: Dict[str, Any]) -> str:
        # Host + identity are part of the cache namespace. Without them, a run
        # pointed at staging (or using a less privileged identity) can silently
        # reuse production/private response bodies from the same cache folder.
        return (
            f"{self.cfg.API_URL}|{self.cfg.API_KEY_IDENTITY}|{endpoint}:"
            f"{json.dumps(params, sort_keys=True)}"
        )

    async def request(self, endpoint: str, params: Dict[str, Any]) -> Any:
        key = self._cache_key(endpoint, params)
        if self.cache:
            cached = await self.cache.get(key)
            if cached is not None:
                return cached
        data = await self._get(endpoint, params)
        if self.cache:
            await self.cache.set(key, data)
        return data

    async def fetch_items_page(
        self, rcid: int, page: int, per: int = 100
    ) -> List[Dict[str, Any]]:
        """One page of a class listing, always from the API.

        Never cached on its own: pages are positions in a listing, so pages of
        different ages do not add up to one. After a deletion, cached early
        pages plus fresh later ones keep the deleted item, skip a live one and
        still match the reported total. :meth:`fetch_items` caches the
        complete, reconciled listing instead.
        """
        return await self._get(
            "items",
            {
                "resource_class_id": rcid,
                "page": page,
                "per_page": per,
                "sort_by": "o:id",
                "sort_order": "asc",
            },
        )

    @async_retry()
    async def fetch_total_results(self, rcid: int) -> Optional[int]:
        """Read the ``Omeka-S-Total-Results`` header for a resource class.

        Deliberately bypasses the cache (the JSON cache stores bodies, not
        headers) — one cheap per_page=1 request per class.
        """
        params = self._auth_params({"resource_class_id": rcid, "page": 1, "per_page": 1})
        sess = await conn_manager.get()
        try:
            async with sess.get(f"{self.cfg.API_URL}/items", params=params) as resp:
                resp.raise_for_status()
                total = resp.headers.get("Omeka-S-Total-Results")
                return int(total) if total is not None else None
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise _sanitized_transport_error(exc, "items", self._secrets()) from None

    async def fetch_items(self, rcid: int) -> List[Dict[str, Any]]:
        """Fetch every item with the given resource_class_id, paginated.

        The fetched count is always reconciled against the API's
        ``Omeka-S-Total-Results`` header, which also fixes the number of pages
        requested: a transient short-but-200 response would otherwise truncate
        the fetch silently — and a truncated fetch flowing into the Hub merge
        deletes rows. A shortfall raises :class:`TruncatedFetchError`.

        The cache holds the whole reconciled listing as one entry, written
        only after the count check, so an interrupted fetch leaves nothing
        behind. A cached listing whose length no longer matches the reported
        total is refetched.
        """
        per = 100
        try:
            expected = await self.fetch_total_results(rcid)
        except Exception as exc:  # noqa: BLE001
            raise TruncatedFetchError(
                f"Could not read Omeka-S-Total-Results for class {rcid}: "
                f"{redact_secrets(exc, self._secrets())}. Count reconciliation "
                "is required for a safe upload."
            ) from exc
        if expected is None:
            raise TruncatedFetchError(
                f"Omeka returned no Omeka-S-Total-Results header for class {rcid}; "
                "refusing an unreconciled upload."
            )

        listing_key = self._cache_key("items-listing", {"resource_class_id": rcid})
        if self.cache:
            cached = await self.cache.get(listing_key)
            if isinstance(cached, list):
                if len(cached) == expected:
                    self.console.print(
                        f"[green]✓[/green] {len(cached)} items for class {rcid} "
                        f"[dim](cached listing, up to {self.cfg.CACHE_HOURS}h old)[/dim]"
                    )
                    return cached
                self.console.print(
                    f"[yellow]ℹ[/yellow] Cached listing of class {rcid} holds {len(cached)} "
                    f"items but Omeka now reports {expected}; fetching it again."
                )

        first = await self.fetch_items_page(rcid, 1, per)
        items = list(first)
        page_count = max(1, (expected + per - 1) // per)

        if page_count > 1:
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]Fetching pages..."),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                console=self.console,
            ) as progress:
                task = progress.add_task(
                    "[cyan]Fetching item pages", total=page_count - 1
                )
                semaphore = asyncio.Semaphore(4)

                async def fetch_page(page: int):
                    async with semaphore:
                        batch = await self.fetch_items_page(rcid, page, per)
                    progress.update(
                        task, advance=1, description=f"[cyan]Page {page} fetched"
                    )
                    return page, batch

                batches = await asyncio.gather(
                    *(fetch_page(page) for page in range(2, page_count + 1))
                )
                for page, batch in sorted(batches):
                    items.extend(batch)

        if len(items) != expected:
            raise TruncatedFetchError(
                f"Fetched {len(items)} items for class {rcid} but the API "
                f"reports {expected}. Either a page response was truncated, or "
                f"items were added or deleted on Omeka during the fetch. "
                f"Re-run instead of pushing a shrunken dataset."
            )
        if self.cache:
            await self.cache.set(listing_key, items)

        self.console.print(
            f"[green]✓[/green] {len(items)} items retrieved for class {rcid}"
        )
        return items

    async def fetch_media_data(self, media_id: str) -> Any:
        return await self.request(f"media/{media_id}", {})


async def fetch_primary_media_url(
    item: Dict[str, Any],
    api: OmekaApiClient,
    *,
    affected_fields: Iterable[str],
) -> str:
    """Return a primary media URL while recording item-aware failures."""
    primary = item.get("o:primary_media")
    if not primary:
        return ""
    media_stats.record_attempt()
    try:
        media_id = str(primary["@id"]).rstrip("/").split("/")[-1]
        media = await api.fetch_media_data(media_id)
        # Keep the URL in the complete mirror, but prevent a private media
        # resource from becoming public through a parent item's projection.
        if media.get("o:is_public") is not True:
            item["_iwac_private_media"] = True
        # ``or ""`` rather than a dict default: a media that stores no original
        # returns the key with a *null* value, and ``str(None)`` would write the
        # literal string "None" into PDF/image_url. Every YouTube media is this
        # shape (the core ingester keeps thumbnails only, storing no file), so
        # the default would have poisoned every embedded-video row.
        return str(media.get("o:original_url") or "")
    except Exception as exc:  # noqa: BLE001
        media_stats.record_failure(item.get("o:id"), affected_fields)
        logger.warning(
            "Primary media lookup failed for item %s: %s",
            item.get("o:id"), redact_secrets(exc, getattr(api, "_secrets", tuple)()),
        )
        return ""


# ---------------------------------------------------------------------------
# IIIF helpers
# ---------------------------------------------------------------------------

#: Production host. Item-page and IIIF URLs are built from the *configured*
#: Omeka host instead (see :func:`public_base_url`), so a run pointed at a
#: staging instance no longer publishes production links.
DEFAULT_PUBLIC_BASE_URL = "https://islam.zmo.de"
#: Omeka S site slug of the public IWAC site.
SITE_SLUG = "afrique_ouest"


def public_base_url() -> str:
    """Base URL of the public Omeka site, read at call time.

    ``IWAC_PUBLIC_BASE_URL`` wins; otherwise ``OMEKA_BASE_URL`` minus its
    ``/api`` suffix; otherwise the production host. Read lazily so a caller
    (or test) that changes the environment at runtime gets the new host.
    """
    explicit = os.getenv("IWAC_PUBLIC_BASE_URL")
    if explicit:
        return explicit.rstrip("/")
    api = os.getenv("OMEKA_BASE_URL", "").rstrip("/")
    if api.endswith("/api"):
        return api[: -len("/api")]
    return DEFAULT_PUBLIC_BASE_URL


def item_page_url(item_id: Union[str, int], identifier: Optional[str] = "") -> str:
    """Public item page (the ``iwac_url`` column).

    Since IWAC-SEO 1.9.0 the site serves records at
    ``/afrique_ouest/item/<iwac identifier>`` (no ``/s/``), the identifier
    being the record's ``iwac-<kind>-NNNNNNN`` value of ``dcterms:identifier``.
    A record without one (a new authority or reference, until it is assigned)
    keeps ``/afrique_ouest/item/<o:id>``, which the site also serves. The old
    ``/s/afrique_ouest/item/<o:id>`` form answers a 301 and is never emitted.
    """
    slug = (identifier or "").strip()
    if not IWAC_IDENTIFIER_RE.match(slug):
        slug = str(item_id)
    return f"{public_base_url()}/{SITE_SLUG}/item/{slug}"


def item_page_url_for(item: Dict[str, Any]) -> str:
    """:func:`item_page_url` of an Omeka item, from its public IWAC identifier.

    Only an explicitly public identifier value is used: ``iwac_url`` is not
    in any row's ``private_fields``, so a restricted identifier written into
    it would be published. Such a record gets the numeric form instead.
    """
    return item_page_url(item["o:id"], get_iwac_identifier(item, public_only=True))


def iiif_manifest_url(item_id: Union[str, int]) -> str:
    """IIIF Presentation 3 manifest of an item (the ``iiif_manifest`` column)."""
    return f"{public_base_url()}/iiif/3/{item_id}/manifest"


#: Attempts per IIIF manifest, with the same 1, 2, 4… s backoff and retryable
#: statuses as :func:`async_retry`. One unretried timeout used to fail the
#: whole run through :meth:`MediaFetchStats.check` after the full map phase.
IIIF_MAX_TRIES = 5


def _manifest_thumbnail(manifest: Any) -> str:
    """First ``thumbnail[].id`` of a IIIF manifest, or ``""``."""
    thumbnails = manifest.get("thumbnail") if isinstance(manifest, dict) else None
    if isinstance(thumbnails, list) and thumbnails and isinstance(thumbnails[0], dict):
        return str(thumbnails[0].get("id") or "")
    return ""


async def fetch_iiif_thumbnail_url(
    omeka_id: Union[str, int],
    session: Optional[aiohttp.ClientSession] = None,
    *,
    max_tries: int = IIIF_MAX_TRIES,
    affected_fields: Iterable[str] = ("thumbnail", "iiif_manifest"),
    cache: Optional[Cache] = None,
) -> str:
    """Fetch the thumbnail URL from an item's IIIF manifest.

    Returns ``""`` for a genuine absence (404/410, or a manifest without a
    thumbnail). Timeouts, connection errors and :data:`RETRYABLE_STATUSES`
    are retried with backoff; a failure that persists, or a permanent one
    (another status, an unparseable manifest), is recorded once for the
    upload runner's fail-closed guard while all in-flight mappers finish.
    ``session`` defaults to the shared :data:`conn_manager` session.
    ``affected_fields`` are the columns a failure restricts; a subset without
    an ``iiif_manifest`` column (``index``) passes only ``("thumbnail",)``.

    ``cache`` (normally the client's 24 h response cache, ``None`` under
    ``--no-cache``) keeps resolved answers, absences included, so a re-run
    or dry run within the TTL sends no request. Failures are never cached.
    """
    manifest_url = iiif_manifest_url(omeka_id)
    # The manifest is anonymous, so the host-qualified URL is the whole key.
    cache_key = f"iiif-thumbnail|{manifest_url}"
    if cache is not None:
        cached = await cache.get(cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("thumbnail"), str):
            return cached["thumbnail"]
    media_stats.record_attempt()
    thumbnail: Optional[str] = None
    problem = ""
    for attempt in range(max_tries):
        transient = False
        try:
            sess = session if session is not None else await conn_manager.get()
            # Shorter timeout: this request runs once per item.
            async with sess.get(manifest_url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status == 200:
                    thumbnail = _manifest_thumbnail(await resp.json())
                    break
                if resp.status in (404, 410):
                    logger.info(
                        "No IIIF manifest for item %s (HTTP %s)", omeka_id, resp.status
                    )
                    thumbnail = ""
                    break
                problem = f"HTTP {resp.status}"
                transient = resp.status in RETRYABLE_STATUSES
        except (json.JSONDecodeError, aiohttp.ContentTypeError) as exc:
            problem = f"invalid manifest JSON ({exc})"
        except asyncio.TimeoutError:
            problem = "timeout"
            transient = True
        except aiohttp.ClientError as exc:
            problem = f"client error ({exc})"
            transient = True
        except Exception as exc:  # noqa: BLE001
            problem = f"unexpected error ({type(exc).__name__}: {exc})"
        if not transient or attempt == max_tries - 1:
            break
        logger.warning(
            "IIIF manifest %s: attempt %d/%d failed (%s); retrying",
            omeka_id, attempt + 1, max_tries, problem,
        )
        await asyncio.sleep(2**attempt)
    if thumbnail is not None:
        if cache is not None:
            await cache.set(cache_key, {"thumbnail": thumbnail})
        return thumbnail
    media_stats.record_failure(omeka_id, tuple(affected_fields))
    logger.warning(
        "IIIF manifest lookup failed for item %s: %s. URL: %s",
        omeka_id, problem, manifest_url,
    )
    return ""


def iiif_thumbnail_visible(item: Dict[str, Any]) -> bool:
    """Whether an anonymous manifest request can yield this item's thumbnail.

    A private item is not served to an anonymous client, and a private
    primary media (flagged by :func:`fetch_primary_media_url`) yields a
    manifest with no ``thumbnail`` (verified live, 2026-11: HTTP 200, no
    key). Skipping both saves a request per item and keeps an unverified
    403 on a private manifest away from the fail-closed media guard.
    """
    return item.get("o:is_public") is not False and not item.get("_iwac_private_media")


async def fetch_media_pointers(
    item: Dict[str, Any],
    api: OmekaApiClient,
    *,
    file_field: str = "PDF",
    thumbnail_fallback: bool = False,
    thumbnail_requires_file: bool = True,
) -> tuple[str, str, str]:
    """``(file_url, thumbnail_url, manifest_url)`` of an item's primary media.

    The manifest is published only when a file stands behind it (a media
    without a file resolves to a manifest with zero canvases). The thumbnail
    follows the file too, unless ``thumbnail_requires_file`` is false, in which
    case any primary media suffices (audiovisual: a YouTube media has
    thumbnails but no file). ``thumbnail_fallback`` uses the item's baked-in
    ``large`` derivative when the IIIF manifest yields no thumbnail.

    The lookup is skipped where :func:`iiif_thumbnail_visible` already knows
    the anonymous answer, and goes through ``api.cache`` otherwise.
    """
    file_url = await fetch_primary_media_url(
        item, api, affected_fields=(file_field, "thumbnail", "iiif_manifest")
    )
    has_thumbnail_source = file_url if thumbnail_requires_file else item.get("o:primary_media")
    thumbnail_url = ""
    if has_thumbnail_source:
        if iiif_thumbnail_visible(item):
            thumbnail_url = await fetch_iiif_thumbnail_url(
                item["o:id"], cache=getattr(api, "cache", None)
            )
        if not thumbnail_url and thumbnail_fallback:
            thumbnail_url = str((item.get("thumbnail_display_urls") or {}).get("large") or "")
    manifest_url = iiif_manifest_url(item["o:id"]) if file_url else ""
    return file_url, thumbnail_url, manifest_url


__all__ = [
    "Config",
    "Cache",
    "ConnectionManager",
    "conn_manager",
    "async_retry",
    "redact_secrets",
    "OmekaTransportError",
    "RETRYABLE_STATUSES",
    "OmekaApiClient",
    "TruncatedFetchError",
    "DEFAULT_PUBLIC_BASE_URL",
    "SITE_SLUG",
    "public_base_url",
    "item_page_url",
    "item_page_url_for",
    "iiif_manifest_url",
    "fetch_iiif_thumbnail_url",
    "iiif_thumbnail_visible",
    "fetch_media_pointers",
    "fetch_primary_media_url",
    "IIIF_MAX_TRIES",
    "MediaFetchGuardError",
    "media_stats",
]
