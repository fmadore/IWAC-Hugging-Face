"""Shared test setup: make `post-processing/` (hyphenated, not importable as a
package) and the repo root importable the same way the scripts do it."""

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "post-processing"))

import pytest  # noqa: E402


def require_own_checkout(root=REPO_ROOT, packages=("iwac_pipeline.analyses", "iwac_pipeline.processing")):
    """Stop when the installed mapping points at another checkout.

    ``sys.path`` covers ``iwac_common`` and ``post-processing/``, but an
    editable install maps these packages to the directory it was made from. In
    a git worktree or a second clone the tests would then exercise that other
    code, and pass or fail for it.
    """
    for name in packages:
        spec = importlib.util.find_spec(name)
        for location in (spec.submodule_search_locations or ()) if spec else ():
            if not Path(location).resolve().is_relative_to(Path(root).resolve()):
                raise pytest.UsageError(
                    f"{name} is imported from {location}, not from this checkout ({root}). "
                    f"Run `python -m pip install -e . --no-deps` in {root}, or use that checkout's own venv.")


require_own_checkout()


@pytest.fixture(autouse=True)
def _production_public_urls(monkeypatch):
    """Item/IIIF URLs derive from the configured Omeka host, and the upload
    scripts load ``.env`` on import. Pin the production host so a developer's
    staging ``.env`` cannot change expected URLs; tests of the derivation
    itself delete this variable."""
    monkeypatch.setenv("IWAC_PUBLIC_BASE_URL", "https://islam.zmo.de")
