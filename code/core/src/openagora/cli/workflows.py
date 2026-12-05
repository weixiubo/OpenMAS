"""CLI dispatch boundary between the core runtime and optional experiment jobs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from openagora.core.errors import ConfigurationError, ExternalDependencyError
from openagora.resources import ResourcePaths


def experiment_payload(config: str) -> dict[str, Any] | None:
    payload = yaml.safe_load(Path(config).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Configuration must be a YAML mapping")
    workflow = payload.get("workflow")
    if workflow is None:
        return None
    if workflow != "egor-stage":
        raise ValueError(f"Unsupported workflow {workflow!r}; supported: egor-stage (omit for runtime)")
    return payload


def run_experiment(payload: dict[str, Any], config: str, paths: ResourcePaths, *, check_only: bool) -> dict[str, Any]:
    from openagora_experiments.egor.job import execute_stage, resolve_stage, stage_problems

    cfg = resolve_stage(payload, Path(config).resolve(), paths)
    problems = stage_problems(cfg)
    if check_only:
        return {
            "status": "missing_requirements" if problems else "ok",
            "paths": paths.as_strings(),
            "workflow": cfg.workflow,
            "problems": problems,
        }
    if problems:
        raise ExternalDependencyError("; ".join(problems), code="resource_preflight_failed", retryable=False)
    with _own_stage_output(Path(str(cfg.output))):
        result: dict[str, Any] = execute_stage(cfg)
    return result


@contextmanager
def _own_stage_output(output: Path) -> Iterator[None]:
    """Serialize configured CLI runs sharing a result or its manifest."""
    import fcntl

    manifest = output.resolve().with_suffix(".manifest.json")
    lock_path = manifest.with_suffix(".json.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # The file persists so contenders always lock the same inode.
    with lock_path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ConfigurationError(
                f"Another process is using the stage manifest {manifest}; wait or select a distinct output.",
                code="stage_output_busy",
            ) from exc
        yield
