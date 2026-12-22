"""Separate installed code/resources from writable research workspaces.

Also holds the file checksum shared by mirrors, model bundles and manifests.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path


def workspace_root() -> Path:
    """Use an explicit workspace, the source checkout, or the current directory.

    A wheel must never put datasets, credentials or results in site-packages.
    ``IWAC_WORK_DIR`` also permits several isolated runs from one installation.
    """
    configured = os.getenv("IWAC_WORK_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    candidate = Path(__file__).resolve().parent.parent
    if (candidate / "pyproject.toml").is_file() and (candidate / "iwac_common").is_dir():
        return candidate
    return Path.cwd().resolve()


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = ["sha256_file", "workspace_root"]
