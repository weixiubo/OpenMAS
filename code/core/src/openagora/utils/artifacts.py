"""Artifact manifest/hash/export helpers."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from openagora.types import RunResult
from openagora.utils.hash_utils import sha256_file, sha256_json


def build_file_hashes(paths: list[Path]) -> dict[str, str]:
    """Build sha256 map for existing files."""
    out: dict[str, str] = {}
    for path in paths:
        if path.exists() and path.is_file():
            out[path.name] = sha256_file(str(path))
    return out


def write_hash_manifest(path: Path, hashes: dict[str, str]) -> None:
    """Write deterministic hash manifest JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"hashes": hashes, "manifest_hash": sha256_json(hashes)}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def recorded_hashes_match(path: Path | None, artifacts: list[Path]) -> bool:
    """Check files against the hash manifest saved when the run completed."""
    if path is None:
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    hashes = payload.get("hashes")
    if not isinstance(hashes, dict) or payload.get("manifest_hash") != sha256_json(hashes):
        return False
    actual = build_file_hashes(artifacts)
    return len(actual) == len(artifacts) and hashes == actual


def fingerprint_run_result(result: RunResult) -> str:
    """Return stable fingerprint for deterministic replay checks."""
    payload = {
        "task_id": result.task_id,
        "final_architecture": result.final_architecture.model_dump(mode="json"),
        "result": result.result,
        "ot_alignment": result.ot_alignment.model_dump(mode="json"),
        "metrics": result.metrics,
        "cache_used": result.cache_used,
        "negotiation_rounds": result.negotiation_rounds,
        "reconfig_count": result.reconfig_count,
        "override_used": result.override_used,
        "deadlock_breaker": result.deadlock_breaker,
    }
    return sha256_json(payload)


def export_run_bundle(
    *,
    run_id: str,
    manifest_path: Path,
    events_path: Path,
    result_path: Path,
    output_path: Path,
) -> Path:
    """Export run bundle to zip including hash manifest."""
    sources = {
        "manifest.json": manifest_path,
        "events.jsonl": events_path,
        "result.json": result_path,
    }
    if output_path.resolve() in (path.resolve() for path in sources.values()):
        raise ValueError("Export output must not overwrite a run artifact")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hashes = {name: sha256_file(str(path)) for name, path in sources.items()}
    hash_blob = json.dumps({"hashes": hashes}, ensure_ascii=False, indent=2)

    staged_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=output_path.parent, prefix=".export-", delete=False) as staged:
            staged_path = Path(staged.name)
            with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for name, path in sources.items():
                    zf.write(path, arcname=f"{run_id}/{name}")
                zf.writestr(f"{run_id}/hashes.json", hash_blob)
        staged_path.replace(output_path)
    finally:
        if staged_path is not None:
            staged_path.unlink(missing_ok=True)

    return output_path


def read_run_result(path: Path) -> RunResult:
    """Load RunResult JSON from file."""
    return RunResult.model_validate_json(path.read_text(encoding="utf-8"))
