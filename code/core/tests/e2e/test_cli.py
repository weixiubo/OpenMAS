from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from openagora.cli.app import app
from openagora.utils.artifacts import export_run_bundle


def test_cli_run_replay_eval_template_doctor_manifest_export(tmp_path) -> None:
    dataset = tmp_path / "qa.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "task_id": "qa-e2e-1",
                "prompt": "Use tools to answer: what is 2 + 3?",
                "metadata": {
                    "reference_answer": "5",
                    "primary_type": "multi_step_qa",
                    "uncertainty": "medium",
                    "complexity": "medium",
                    "interdependence": "reciprocal",
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "cfg.yaml"
    cfg_payload = {
        "provider": {
            "name": "mock",
            "model": "mock-leader-v1",
            "provider_mode": "mock",
            "temperature": 0.0,
            "seed": 42,
        },
        "paths": {"db_path": str(tmp_path / "openagora.db"), "artifacts_dir": str(tmp_path / "artifacts")},
        "task": {
            "task_id": "qa-e2e-1",
            "prompt": "Use tools to answer: what is 2 + 3?",
            "metadata": {
                "reference_answer": "5",
                "primary_type": "multi_step_qa",
                "uncertainty": "medium",
                "complexity": "medium",
                "interdependence": "reciprocal",
            },
        },
        "eval": {
            "dataset_path": str(dataset),
            "output_csv": str(tmp_path / "eval_rows.csv"),
            "output_summary_csv": str(tmp_path / "eval_summary.csv"),
            "output_failure_csv": str(tmp_path / "eval_failures.csv"),
            "output_manifest_json": str(tmp_path / "eval_manifest.json"),
            "output_hashes_json": str(tmp_path / "eval_hashes.json"),
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg_payload), encoding="utf-8")

    runner = CliRunner()

    validate_result = runner.invoke(app, ["template", "validate", "--config", str(cfg_path)])
    assert validate_result.exit_code == 0

    doctor_result = runner.invoke(app, ["doctor", "--config", str(cfg_path)])
    assert doctor_result.exit_code == 0
    doctor_payload = json.loads(doctor_result.stdout)
    assert doctor_payload["status"] in {"ok", "degraded"}

    run_result = runner.invoke(app, ["run", "--config", str(cfg_path), "--provider-mode", "mock"])
    assert run_result.exit_code == 0
    run_json = json.loads(run_result.stdout)
    run_id = run_json["run_id"]

    replay_result = runner.invoke(app, ["replay", "--run-id", run_id, "--config", str(cfg_path)])
    assert replay_result.exit_code == 0
    replay_json = json.loads(replay_result.stdout)
    assert replay_json["run_id"] == run_id

    verify_result = runner.invoke(
        app,
        [
            "manifest",
            "verify",
            "--run-id",
            run_id,
            "--compare-run-id",
            run_id,
            "--config",
            str(cfg_path),
        ],
    )
    assert verify_result.exit_code == 0
    verify_payload = json.loads(verify_result.stdout)
    assert verify_payload["config_hash_match"]
    assert verify_payload["artifact_hashes_match"]
    assert verify_payload["compare_artifact_hashes_match"]
    assert verify_payload["fingerprint_match"]

    export_path = tmp_path / "bundle.zip"
    export_result = runner.invoke(
        app,
        ["export", "--run-id", run_id, "--config", str(cfg_path), "--output", str(export_path)],
    )
    assert export_result.exit_code == 0
    with zipfile.ZipFile(export_path) as bundle:
        hashes = json.loads(bundle.read(f"{run_id}/hashes.json"))["hashes"]
        assert set(hashes) == {"events.jsonl", "manifest.json", "result.json"}
        for name, digest in hashes.items():
            assert hashlib.sha256(bundle.read(f"{run_id}/{name}")).hexdigest() == digest

    eval_result = runner.invoke(app, ["eval", "--suite", "qa_mini", "--config", str(cfg_path)])
    assert eval_result.exit_code == 0
    assert Path(tmp_path / "eval_rows.csv").exists()
    assert Path(tmp_path / "eval_summary.csv").exists()
    assert Path(tmp_path / "eval_failures.csv").exists()
    assert Path(tmp_path / "eval_manifest.json").exists()
    assert Path(tmp_path / "eval_hashes.json").exists()

    gaia_eval_result = runner.invoke(app, ["eval", "--suite", "gaia_mini", "--config", str(cfg_path)])
    assert gaia_eval_result.exit_code == 0


def test_manifest_compare_reports_different_fingerprints_as_mismatch(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    other_config = tmp_path / "other.yaml"
    payload = {
        "provider": {"provider_mode": "mock"},
        "paths": {
            "db_path": str(tmp_path / "openagora.db"),
            "artifacts_dir": str(tmp_path / "artifacts"),
        },
        "task": {"task_id": "first", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}},
    }
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    payload["task"] = {"task_id": "second", "prompt": "What is 3 + 4?", "metadata": {"reference_answer": "7"}}
    other_config.write_text(yaml.safe_dump(payload), encoding="utf-8")

    runner = CliRunner()
    first = runner.invoke(app, ["run", "--config", str(config)])
    second = runner.invoke(app, ["run", "--config", str(other_config)])
    assert first.exit_code == second.exit_code == 0
    comparison = runner.invoke(
        app,
        [
            "manifest",
            "verify",
            "--config",
            str(config),
            "--run-id",
            json.loads(first.stdout)["run_id"],
            "--compare-run-id",
            json.loads(second.stdout)["run_id"],
        ],
    )

    report = json.loads(comparison.stdout)
    assert report["config_hash_match"] is True
    assert report["fingerprint_match"] is False
    assert report["status"] == "mismatch"
    assert comparison.exit_code != 0


def test_bundle_export_failure_preserves_previous_bundle(tmp_path, monkeypatch) -> None:
    sources = {
        "manifest_path": tmp_path / "manifest.json",
        "events_path": tmp_path / "events.jsonl",
        "result_path": tmp_path / "result.json",
    }
    for path in sources.values():
        path.write_text("{}\n", encoding="utf-8")
    output = tmp_path / "bundle.zip"
    export_run_bundle(run_id="fixture", output_path=output, **sources)
    before = output.read_bytes()
    original_write = zipfile.ZipFile.write

    def fail_on_result(archive, filename, *args, **kwargs):
        if filename == sources["result_path"]:
            raise OSError("simulated write failure")
        return original_write(archive, filename, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "write", fail_on_result)
    with pytest.raises(OSError, match="simulated write failure"):
        export_run_bundle(run_id="fixture", output_path=output, **sources)

    assert output.read_bytes() == before
    assert set(tmp_path.iterdir()) == {output, *sources.values()}


def test_bundle_export_rejects_output_that_is_a_source(tmp_path) -> None:
    manifest = tmp_path / "manifest.json"
    events = tmp_path / "events.jsonl"
    result = tmp_path / "result.json"
    for path in (manifest, events, result):
        path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must not overwrite"):
        export_run_bundle(
            run_id="fixture",
            output_path=result,
            manifest_path=manifest,
            events_path=events,
            result_path=result,
        )
    assert result.read_text(encoding="utf-8") == "{}\n"


@pytest.mark.parametrize("changed", ["result.json", "events.jsonl", "manifest.json", "hashes.json"])
@pytest.mark.parametrize("compare", [False, True])
def test_manifest_verify_rejects_changes_to_recorded_files(tmp_path, changed, compare) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "provider": {"provider_mode": "mock"},
                "paths": {"db_path": str(tmp_path / "db.sqlite3"), "artifacts_dir": str(tmp_path / "runs")},
                "toggles": {"enable_cache": False},
                "task": {"task_id": "fixture", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}},
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    run = runner.invoke(app, ["run", "--config", str(config)])
    assert run.exit_code == 0
    record = json.loads(run.stdout)
    command = ["manifest", "verify", "--config", str(config), "--run-id", record["run_id"]]
    if compare:
        other = runner.invoke(app, ["run", "--config", str(config)])
        assert other.exit_code == 0
        record = json.loads(other.stdout)
        command += ["--compare-run-id", record["run_id"]]

    changed_path = Path(record["manifest_path"]).with_name(changed)
    if changed == "hashes.json":
        changed_path.unlink()
    else:
        original = changed_path.read_bytes()
        changed_path.write_bytes(original + b"\n")

    check = runner.invoke(app, command)
    assert check.exit_code == 5, check.stdout
    payload = json.loads(check.stdout)
    assert payload["status"] == "mismatch"
    field = "compare_artifact_hashes_match" if compare else "artifact_hashes_match"
    assert payload[field] is False


@pytest.mark.parametrize("suite", ["qa_mini", "gaia_mini"])
def test_cli_eval_respects_configured_sample_limit(tmp_path, suite) -> None:
    dataset = tmp_path / "eval.jsonl"
    tasks = [
        {"task_id": f"fixture-{i}", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}} for i in range(3)
    ]
    dataset.write_text("\n\n".join(json.dumps(task) for task in tasks), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "provider": {"provider_mode": "mock"},
                "task": tasks[0],
                "paths": {"db_path": str(tmp_path / "db.sqlite3"), "artifacts_dir": str(tmp_path / "runs")},
                "eval": {
                    "dataset_path": str(dataset),
                    "sample_limit": 2,
                    "output_csv": str(tmp_path / "rows.csv"),
                    "output_summary_csv": str(tmp_path / "summary.csv"),
                    "output_failure_csv": str(tmp_path / "failure.csv"),
                    "output_manifest_json": str(tmp_path / "manifest.json"),
                    "output_hashes_json": str(tmp_path / "hashes.json"),
                },
            }
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["eval", "--suite", suite, "--config", str(config)])
    assert result.exit_code == 0, result.output
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sample_limit"] == manifest["rows"] == 2
    rows = (tmp_path / "rows.csv").read_text(encoding="utf-8")
    assert "fixture-0" in rows and "fixture-1" in rows and "fixture-2" not in rows
    assert len(list((tmp_path / "runs").iterdir())) == 2


def test_replay_uses_saved_data_without_a_model_provider(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    payload = {
        "provider": {"provider_mode": "mock"},
        "paths": {"db_path": str(tmp_path / "run.db"), "artifacts_dir": str(tmp_path / "artifacts")},
        "task": {"task_id": "fixture", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}},
    }
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    runner = CliRunner()
    executed = runner.invoke(app, ["run", "--config", str(config)])
    assert executed.exit_code == 0
    record = json.loads(executed.stdout)
    payload["provider"] = {"provider_mode": "live", "name": "unavailable-provider"}
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")

    replayed = runner.invoke(app, ["replay", "--run-id", record["run_id"], "--config", str(config)])
    assert replayed.exit_code == 0, replayed.output
    assert json.loads(replayed.stdout) == record


def test_replay_rejects_result_file_from_another_run(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "provider": {"provider_mode": "mock"},
                "paths": {"db_path": str(tmp_path / "run.db"), "artifacts_dir": str(tmp_path / "artifacts")},
                "task": {"task_id": "fixture", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}},
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    records = []
    for _ in range(2):
        executed = runner.invoke(app, ["run", "--config", str(config)])
        assert executed.exit_code == 0
        records.append(json.loads(executed.stdout))
    first, second = records
    result_path = Path(first["manifest_path"]).with_name("result.json")
    other_bytes = Path(second["manifest_path"]).with_name("result.json").read_bytes()
    result_path.write_bytes(other_bytes)

    replayed = runner.invoke(app, ["replay", "--run-id", first["run_id"], "--config", str(config)])
    assert replayed.exit_code == 2, replayed.output
    assert json.loads(replayed.stderr)["code"] == "result_identity_mismatch"
    assert result_path.read_bytes() == other_bytes


def test_cli_export_rejects_changed_records_without_overwriting_bundle(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "provider": {"provider_mode": "mock"},
                "paths": {"db_path": str(tmp_path / "run.db"), "artifacts_dir": str(tmp_path / "artifacts")},
                "task": {"task_id": "fixture", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}},
            }
        ),
        encoding="utf-8",
    )
    runner = CliRunner()
    executed = runner.invoke(app, ["run", "--config", str(config)])
    assert executed.exit_code == 0
    record = json.loads(executed.stdout)
    output = tmp_path / "bundle.zip"
    args = ["export", "--run-id", record["run_id"], "--config", str(config), "--output", str(output)]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    previous = output.read_bytes()
    result_path = Path(record["manifest_path"]).with_name("result.json")
    result_path.write_bytes(result_path.read_bytes() + b"\n")

    rejected = runner.invoke(app, args)
    assert rejected.exit_code == 5, rejected.output
    assert "do not match the saved hashes" in rejected.stderr
    assert output.read_bytes() == previous


def test_simple_eval_rejects_hybrid_judge_without_running_or_writing(tmp_path) -> None:
    task = {"task_id": "fixture", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}}
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text(json.dumps(task) + "\n", encoding="utf-8")
    config = tmp_path / "config.yaml"
    rows = tmp_path / "rows.csv"
    rows.write_text("previous report\n", encoding="utf-8")
    config.write_text(
        yaml.safe_dump(
            {
                "provider": {"provider_mode": "mock"},
                "paths": {"db_path": str(tmp_path / "run.db"), "artifacts_dir": str(tmp_path / "artifacts")},
                "task": task,
                "eval": {
                    "dataset_path": str(dataset),
                    "judge_mode": "hybrid",
                    "output_csv": str(rows),
                    "output_summary_csv": str(tmp_path / "summary.csv"),
                    "output_failure_csv": str(tmp_path / "failures.csv"),
                    "output_manifest_json": str(tmp_path / "manifest.json"),
                    "output_hashes_json": str(tmp_path / "hashes.json"),
                },
            }
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(app, ["eval", "--suite", "gaia_mini", "--config", str(config)])
    assert result.exit_code == 2, result.output
    assert json.loads(result.stderr)["code"] == "unsupported_judge_mode"
    assert not (tmp_path / "run.db").exists()
    assert not (tmp_path / "manifest.json").exists()
    assert rows.read_text(encoding="utf-8") == "previous report\n"


@pytest.mark.parametrize("conflict", ["dataset", "config", "report", "hardlink"])
def test_eval_rejects_colliding_paths_before_touching_inputs(tmp_path, conflict) -> None:
    task = {"task_id": "fixture", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}}
    dataset = tmp_path / "tasks.jsonl"
    source = json.dumps(task) + "\n"
    dataset.write_text(source, encoding="utf-8")
    config = tmp_path / "config.yaml"
    rows, summary = tmp_path / "rows.csv", tmp_path / "summary.csv"
    if conflict == "hardlink":
        rows.hardlink_to(dataset)
    configured_rows = {"dataset": dataset, "config": config, "report": summary, "hardlink": rows}[conflict]
    yaml_data = yaml.safe_dump(
        {
            "provider": {"provider_mode": "mock"},
            "paths": {"db_path": str(tmp_path / "run.db"), "artifacts_dir": str(tmp_path / "artifacts")},
            "task": task,
            "eval": {
                "dataset_path": str(dataset),
                "output_csv": str(configured_rows),
                "output_summary_csv": str(summary),
                "output_failure_csv": str(tmp_path / "failures.csv"),
                "output_manifest_json": str(tmp_path / "manifest.json"),
                "output_hashes_json": str(tmp_path / "hashes.json"),
            },
        }
    )
    config.write_text(yaml_data, encoding="utf-8")

    result = CliRunner().invoke(app, ["eval", "--suite", "qa_mini", "--config", str(config)])
    assert result.exit_code == 2, result.output
    assert json.loads(result.stderr)["code"] == "eval_path_collision"
    assert not (tmp_path / "run.db").exists() and not summary.exists()
    assert config.read_text(encoding="utf-8") == yaml_data
    assert dataset.read_text(encoding="utf-8") == source


@pytest.mark.parametrize("bad_input", ["empty", "missing_field", "invalid_json"])
def test_eval_validates_selected_tasks_before_starting_any(tmp_path, bad_input) -> None:
    task = {"task_id": "fixture", "prompt": "What is 2 + 3?", "metadata": {"reference_answer": "5"}}
    dataset = tmp_path / "tasks.jsonl"
    broken = {
        "empty": "\n\n",
        "missing_field": json.dumps(task) + "\n" + json.dumps({"task_id": "no-prompt"}) + "\n",
        "invalid_json": json.dumps(task) + "\n" + "{not json}\n",
    }[bad_input]
    dataset.write_text(broken, encoding="utf-8")
    config = tmp_path / "config.yaml"
    rows = tmp_path / "rows.csv"
    rows.write_text("previous report\n", encoding="utf-8")
    cfg = {
        "provider": {"provider_mode": "mock"},
        "paths": {"db_path": str(tmp_path / "run.db"), "artifacts_dir": str(tmp_path / "artifacts")},
        "task": task,
        "eval": {
            "dataset_path": str(dataset),
            "output_csv": str(rows),
            "output_summary_csv": str(tmp_path / "summary.csv"),
            "output_failure_csv": str(tmp_path / "failures.csv"),
            "output_manifest_json": str(tmp_path / "manifest.json"),
            "output_hashes_json": str(tmp_path / "hashes.json"),
        },
    }
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = CliRunner().invoke(app, ["eval", "--suite", "qa_mini", "--config", str(config)])
    assert result.exit_code == 2, result.output
    error = json.loads(result.stderr)
    assert error["code"] == ("empty_eval_dataset" if bad_input == "empty" else "invalid_eval_task")
    assert str(dataset) in error["message"]
    if bad_input != "empty":
        assert "line 2" in error["message"]
    assert not (tmp_path / "run.db").exists()
    assert not (tmp_path / "artifacts").exists()
    assert rows.read_text(encoding="utf-8") == "previous report\n"
