"""Verify frozen EGOR-v10 evidence and recompute paired outcome summaries."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from importlib.resources import files
from pathlib import Path
from statistics import fmean
from typing import Any


def verify_evidence(root: Path | None = None, *, recompute_bootstrap: bool = False) -> dict[str, Any]:
    if root is None:
        root = Path(str(files("openagora_experiments").joinpath("evidence/egor-v10")))
    _verify_evidence_hashes(root)
    with (root / "task_rows.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    gate = json.loads((root / "confirmation_gate.json").read_text(encoding="utf-8-sig"))
    if len(rows) != gate["task_denominator"]:
        raise ValueError("Task denominator mismatch")
    expected = gate["pooled"]["v10"]
    left = [float(row["v10_quality"]) for row in rows]
    right = [float(row["baseline_quality"]) for row in rows]
    deltas = [a - b for a, b in zip(left, right, strict=True)]
    counts = {
        "wins": sum(x > 0 for x in deltas),
        "losses": sum(x < 0 for x in deltas),
        "ties": sum(x == 0 for x in deltas),
    }
    mean_delta = fmean(deltas)
    accepted = sum(row["accept_overwrite"].lower() == "true" for row in rows)
    _validate_outcomes(gate, counts, mean_delta, accepted)
    interval = [expected["ci95_low"], expected["ci95_high"]]
    interval_status = "hash-bound recorded interval; not recomputed by this arithmetic verifier"
    if recompute_bootstrap:
        interval = _recompute_bootstrap(left, right, gate["bootstrap"], interval)
        interval_status = "recomputed from the frozen task pairs using the recorded seed and sample count"
    return {
        "tasks": len(rows),
        "sources": dict(Counter(row["source"] for row in rows)),
        **counts,
        "quality_delta": mean_delta,
        "accepted_overwrites": accepted,
        "scientific_gate_passed": gate["passed"],
        "evidence_verified": True,
        "bootstrap_interval": interval,
        "bootstrap_interval_status": interval_status,
    }


def _validate_outcomes(gate: dict[str, Any], counts: dict[str, int], mean_delta: float, accepted: int) -> None:
    expected = gate["pooled"]["v10"]
    if any(counts[key] != expected[key] for key in counts):
        raise ValueError("Paired outcome counts differ from the frozen gate")
    if not math.isclose(mean_delta, expected["quality_delta"], abs_tol=1e-12):
        raise ValueError("Quality delta differs from the frozen gate")
    if accepted != gate["pooled"]["accepted_overwrites"]:
        raise ValueError("Accepted overwrite count mismatch")
    if gate["passed"] != all(criterion["passed"] for criterion in gate["criteria"]):
        raise ValueError("Frozen gate status is inconsistent with its criteria")


def _recompute_bootstrap(
    left: list[float], right: list[float], bootstrap: dict[str, Any], recorded: list[float]
) -> list[float]:
    from openagora_experiments.egor.statistics import paired_bootstrap_contrast

    result = paired_bootstrap_contrast(left, right, bootstrap_samples=bootstrap["samples"], seed=bootstrap["seed"])
    recomputed = [result.ci95_low, result.ci95_high]
    if not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(recorded, recomputed, strict=True)):
        raise ValueError("Recomputed bootstrap interval differs from the frozen gate")
    return recomputed


def _verify_evidence_hashes(root: Path) -> None:
    for filename in ("task_rows.csv", "confirmation_gate.json"):
        digest_file = root / (filename.rsplit(".", 1)[0] + ".sha256")
        fields = digest_file.read_text(encoding="utf-8-sig").split()
        if not fields or len(fields[0]) != 64 or any(c not in "0123456789abcdef" for c in fields[0]):
            raise ValueError(f"Invalid SHA-256 record: {digest_file.name}")
        expected = fields[0]
        actual = hashlib.sha256((root / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen evidence hash mismatch: {filename}")
    return None
