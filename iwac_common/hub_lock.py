"""Machine-local write lock that keeps two processes off one Hub repository.

The Hub's parent-commit precondition rejects a conflicting commit from anywhere;
this lock stops a second local run earlier, before it stages or uploads. It is
also used with its own ``root_dir`` to serialize an upload's recovery queue.
"""

from __future__ import annotations

import hashlib
import logging
import os
import socket
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class HubWriteLockedError(RuntimeError):
    """Another local process currently owns this repository's write lock."""


def _lock_root() -> Path:
    configured = os.getenv("IWAC_LOCK_DIR")
    if configured:
        return Path(configured)
    from .paths import workspace_root

    return workspace_root() / ".iwac_locks"


_ERROR_INVALID_PARAMETER = 87  # OpenProcess on a pid that names no process


def _windows_process_alive(pid: int) -> bool:  # pragma: no cover - Windows only
    """Only "no such process" counts as dead. Access denied (error 5) means a
    live process we may not query, such as an elevated writer seen from an
    unelevated run, so it keeps the lock held like the POSIX branch does."""
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ctypes.get_last_error() != _ERROR_INVALID_PARAMETER
    try:
        code = wintypes.DWORD()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return code.value == STILL_ACTIVE
        return True
    finally:
        kernel32.CloseHandle(handle)


def _remove_lock_file(path: Path, attempts: int = 5, delay: float = 0.2) -> None:
    """Delete the lock after the write. On Windows a concurrent reader of the
    owner details can hold the file open for a moment, so a PermissionError
    is retried; if it persists, the stale file is reported rather than raised,
    since the commit itself has already succeeded."""
    import time

    for attempt in range(attempts):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt + 1 < attempts:
                time.sleep(delay)
    logger.warning(
        "Could not remove the write lock %s; its owner has finished, so the next "
        "run will reclaim it as stale.", path,
    )


def _process_alive(pid: int) -> bool:
    """Best-effort liveness check, biased towards reporting "alive".

    A PID can be reused, so a true answer never proves it is *our* writer. That
    is the safe direction: an unrelated live process keeps the lock held (the
    operator investigates), while only a confirmed-dead PID lets it be
    reclaimed automatically.
    """
    if pid <= 0:
        return True
    if os.name == "nt":  # pragma: no cover - exercised on the Windows CI leg
        return _windows_process_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        # PermissionError (alive, another user) and anything unexpected.
        return True
    return True


def _lock_owner(path: Path) -> dict[str, str]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    fields = {}
    for line in raw.splitlines():
        key, _, value = line.partition("=")
        if value:
            fields[key.strip()] = value.strip()
    return fields


def _reclaim_if_dead(path: Path, repo_id: str, console=None) -> bool:
    """Remove a lock whose owning process is gone. Returns True if reclaimed.

    Only a lock written by *this* host is ever reclaimed: the lock directory can
    sit on a shared filesystem, where a remote PID says nothing about the owner.

    Reclaiming is atomic. Two processes can both read the same dead owner; if
    each then unlinked by path, the second would delete the lock the first had
    just created and both would proceed. Instead the lock is renamed to a
    unique name (only one rename of a given file can succeed) and re-read: if
    what was moved is not the dead owner's lock, it is put back, failing closed.
    """
    fields = _lock_owner(path)
    if fields.get("host") != socket.gethostname():
        return False
    try:
        pid = int(fields.get("pid", ""))
    except ValueError:
        return False
    if _process_alive(pid):
        return False
    claimed = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.stale")
    try:
        os.rename(path, claimed)
    except FileNotFoundError:
        return True  # Released or reclaimed meanwhile; the caller retries.
    except OSError:
        return False
    if _lock_owner(claimed) != fields:
        # Another process reclaimed the dead lock first and this rename moved
        # its fresh lock. Restore it without clobbering a newer one.
        try:
            os.link(claimed, path)
        except OSError as exc:
            raise HubWriteLockedError(
                f"Lost a stale-lock reclaim race for {repo_id!r} and could not "
                f"restore the winner's lock from {claimed} to {path} ({exc}). "
                "Another writer may be running; inspect both files before writing."
            ) from exc
        claimed.unlink(missing_ok=True)
        return False
    claimed.unlink(missing_ok=True)
    if console is not None:
        console.print(
            f"[yellow]⚠[/yellow] Reclaimed a stale write lock for {repo_id} "
            f"(pid {pid} on this host is gone; started {fields.get('started', '?')})."
        )
    return True


@contextmanager
def hub_write_lock(repo_id: str, *, console=None, root_dir: Optional[Path] = None):
    """Process-local-machine lock preventing overlapping writes to one repo.

    A lock left behind by a crashed local process is reclaimed automatically;
    one held by a live process, or written by another host, still fails closed.
    """
    root = Path(root_dir) if root_dir is not None else _lock_root()
    root.mkdir(parents=True, exist_ok=True)
    slug = hashlib.sha256(repo_id.encode("utf-8")).hexdigest()[:16]
    path = root / f"{slug}.lock"
    payload = (
        f"repo={repo_id}\npid={os.getpid()}\nhost={socket.gethostname()}\n"
        f"started={datetime.now(timezone.utc).isoformat()}\n"
    )

    def acquire():
        return os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)

    try:
        fd = acquire()
    except FileExistsError as exc:
        reclaimed = _reclaim_if_dead(path, repo_id, console)
        try:
            fd = acquire() if reclaimed else None
        except FileExistsError:
            fd = None  # Another process won the reclaim race.
        if fd is None:
            owner = _lock_owner(path)
            detail = ", ".join(f"{k}={v}" for k, v in owner.items()) or "details unavailable"
            raise HubWriteLockedError(
                f"A write to {repo_id!r} is already locked at {path} ({detail}). "
                "The owning process is still running (or the lock belongs to "
                "another host). Wait for it to finish rather than deleting the "
                "lock — two concurrent pushes lose each other's columns."
            ) from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        yield
    finally:
        _remove_lock_file(path)


__all__ = ["HubWriteLockedError", "hub_write_lock"]
