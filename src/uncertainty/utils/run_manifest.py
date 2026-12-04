"""Stable run identities and local execution provenance."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

from .provenance import collect_environment


def configuration_hash(configuration: Mapping[str, Any]) -> str:
    """Return a short deterministic hash of JSON-compatible run settings."""
    encoded = json.dumps(
        configuration,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _git_commit() -> str | None:
    repository_root = next(
        (
            parent
            for parent in Path(__file__).resolve().parents
            if (parent / ".git").exists()
        ),
        None,
    )
    if repository_root is None:
        return None
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_root,
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def model_revision(
    model_dir: str | Path,
    model_config: Any | None = None,
    configured_revision: str | None = None,
) -> str | None:
    """Resolve a known Hub revision without inventing one for local weights."""
    if configured_revision:
        return configured_revision
    loaded_revision = getattr(model_config, "_commit_hash", None)
    if isinstance(loaded_revision, str) and loaded_revision:
        return loaded_revision
    root = Path(model_dir).resolve()
    if root.parent.name == "snapshots":
        return root.name
    return None


def write_run_manifest(
    path: str | Path,
    configuration: Mapping[str, Any],
    model_name: str,
    model_dir: str | Path,
    model_config: Any | None = None,
    configured_revision: str | None = None,
) -> dict[str, Any]:
    """Write configuration, model revision, environment, and Git provenance."""
    root = Path(model_dir)
    manifest = {
        "configuration": dict(configuration),
        "model": {
            "name": model_name,
            "directory_name": root.name,
            "pinned_hf_revision": model_revision(
                root, model_config, configured_revision
            ),
        },
        "environment": collect_environment(),
        "git_commit": _git_commit(),
    }
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return manifest
