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
    output = Path(str(cfg.output))
    if check_only:
        if not problems:
            boundary_problem = _resume_boundary_problem(output) if cfg.resume else None
            problems = (
                [boundary_problem]
                if boundary_problem
                else _missing_stage_images(Path(cfg.tasks), output, limit=cfg.limit, resume=cfg.resume)
            )
        return {
            "status": "missing_requirements" if problems else "ok",
            "paths": paths.as_strings(),
            "workflow": cfg.workflow,
            "problems": problems,
        }
    if problems:
        raise ExternalDependencyError("; ".join(problems), code="resource_preflight_failed", retryable=False)
    with _own_stage_output(output):
        boundary_problem = _resume_boundary_problem(output) if cfg.resume else None
        if boundary_problem:
            raise ConfigurationError(boundary_problem, code="stage_output_unterminated")
        result: dict[str, Any] = execute_stage(cfg)
    return result


def _resume_boundary_problem(output: Path) -> str | None:
    if not output.is_file():
        return None
    with output.open("rb") as records:
        if records.seek(0, 2) == 0:
            return None
        records.seek(-1, 2)
        if records.read(1) == b"\n":
            return None
    return (
        f"Existing stage output does not end with a newline: {output}. "
        "Preserve the original and validate the last record before resuming."
    )


def _missing_stage_images(tasks_path: Path, output: Path, *, limit: int, resume: bool) -> list[str]:
    from openagora_experiments.egor.runner import load_successful_stage_records, load_tasks

    tasks = load_tasks(tasks_path)
    completed = load_successful_stage_records(output) if resume and output.is_file() else {}
    missing: set[Path] = set()
    for task in tasks[:limit] if limit else tasks:
        if (task.source_id, task.task_id) in completed:
            continue
        image = Path(task.image_path)
        if not image.is_file():
            missing.add(image)
    problems = [
        f"Task image missing: {path}; restore the images referenced by {tasks_path}" for path in sorted(missing)[:5]
    ]
    if len(missing) > 5:
        problems.append(f"{len(missing) - 5} additional task images missing")
    return problems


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
