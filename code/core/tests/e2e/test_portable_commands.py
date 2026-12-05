import json
from importlib import import_module
from pathlib import Path

import yaml
from typer.testing import CliRunner

from openagora.cli.app import app
from openagora.config.loader import load_run_config
from openagora.resources import resolve_paths


def test_experiment_failed_records_signal_failure_to_shell(tmp_path, monkeypatch):
    cli = import_module("openagora.cli.app")
    monkeypatch.setattr(cli, "run_experiment", lambda *args, **kwargs: {"attempted": 2, "successful": 1})
    config = tmp_path / "stage.yaml"
    config.write_text("workflow: egor-stage\n")
    result = CliRunner().invoke(app, ["run", "--config", str(config)])
    assert result.exit_code == 4
    assert json.loads(result.stdout) == {"attempted": 2, "successful": 1}


def test_doctor_is_read_only_and_reports_missing_requirements(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMAS_RUNS_DIR", str(tmp_path / "uncreated-runs"))
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump({"task": {"task_id": "x", "prompt": "2 + 3"}}))
    runner = CliRunner()
    result = runner.invoke(app, ["doctor", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["status"] == "ok"
    assert not (tmp_path / "uncreated-runs").exists()
    result = runner.invoke(app, ["doctor", "--models-dir", str(tmp_path), "--require", "qwen3-vl-8b"])
    assert result.exit_code == 3
    assert "missing" in result.stdout and "how_to_get" in result.stdout


def test_run_preflight_before_database_creation(tmp_path):
    config = tmp_path / "local.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "task": {"task_id": "x", "prompt": "x"},
                "provider": {"provider_mode": "local", "local_model_path": "no-such-model"},
            }
        )
    )
    result = CliRunner().invoke(app, ["run", "--config", str(config), "--runs-dir", str(tmp_path / "runs")])
    assert result.exit_code == 3
    assert "Local model directory missing" in result.output
    assert not (tmp_path / "runs").exists()


def test_installed_commands_from_unrelated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    demo = runner.invoke(app, ["demo"])
    assert demo.exit_code == 0, demo.output
    result = json.loads(demo.stdout)
    assert result["result"]["is_correct"]
    assert result["second_run_cache_hit"]
    reproduction = runner.invoke(app, ["reproduce"])
    assert reproduction.exit_code == 0, reproduction.output
    payload = json.loads(reproduction.stdout)
    assert payload["tasks"] == 800
    assert payload["evidence_verified"] and not payload["scientific_gate_passed"]
    assert list(tmp_path.iterdir()) == []


def test_config_paths_do_not_depend_on_cwd(tmp_path, monkeypatch):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    config = cfg_dir / "tiny.yaml"
    config.write_text(
        yaml.safe_dump({"task": {"task_id": "tiny", "prompt": "tiny"}, "eval": {"dataset_path": "small.jsonl"}})
    )
    paths = resolve_paths(env={}, home=tmp_path)
    first = load_run_config(str(config), resources=paths)
    monkeypatch.chdir(cfg_dir)
    second = load_run_config(str(config), resources=paths)
    assert first == second
    assert Path(first.eval.dataset_path) == cfg_dir / "small.jsonl"
    assert Path(first.paths.artifacts_dir) == tmp_path / "research/runs/OpenMAS"


def test_experiment_doctor_keeps_catalog_and_run_fails_before_outputs(tmp_path):
    config = tmp_path / "stage.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "workflow": "egor-stage",
                "stage": "baseline",
                "tasks": "tasks.jsonl",
                "model_path": "model",
                "model_name": "fixture",
                "model_revision": "fixture-v1",
            }
        )
    )
    runner = CliRunner()
    doctor = runner.invoke(app, ["doctor", "--config", str(config)])
    assert doctor.exit_code == 3
    report = json.loads(doctor.stdout)
    assert report["workflow"] == "egor-stage" and report["resources"]
    assert any("Input missing" in message for message in report["problems"])
    run = runner.invoke(app, ["run", "--config", str(config), "--runs-dir", str(tmp_path / "runs")])
    assert run.exit_code == 3
    assert "resource_preflight_failed" in run.output
    assert not (tmp_path / "runs").exists()


def test_reproduce_option_checks_recomputed_bootstrap(tmp_path):
    from hashlib import sha256

    expected_ci = {"ci95_low": 1.0, "ci95_high": 1.0}
    row = b"source,baseline_quality,v10_quality,accept_overwrite\nfixture,0,1,true\n"
    gate = {
        "task_denominator": 1,
        "pooled": {
            "v10": {"wins": 1, "losses": 0, "ties": 0, "quality_delta": 1.0, **expected_ci},
            "accepted_overwrites": 1,
        },
        "passed": True,
        "criteria": [{"passed": True}],
        "bootstrap": {"samples": 5, "seed": 1},
    }

    def write_record(filename, data):
        path = tmp_path / filename
        path.write_bytes(data)
        path.with_suffix(".sha256").write_text(sha256(data).hexdigest(), encoding="utf-8")

    write_record("task_rows.csv", row)
    write_record("confirmation_gate.json", json.dumps(gate).encode())
    args = ["reproduce", "--evidence", str(tmp_path), "--recompute-bootstrap"]
    runner = CliRunner()
    matched = runner.invoke(app, args)
    assert matched.exit_code == 0, matched.output
    assert json.loads(matched.stdout)["bootstrap_interval"] == [1.0, 1.0]
    assert json.loads(matched.stdout)["bootstrap_interval_status"].startswith("recomputed")

    gate["pooled"]["v10"]["ci95_high"] = 1.5
    write_record("confirmation_gate.json", json.dumps(gate).encode())
    mismatched = runner.invoke(app, args)
    assert mismatched.exit_code == 5
    assert "Recomputed bootstrap interval differs" in mismatched.stderr

    (tmp_path / "task_rows.sha256").write_text("\n", encoding="utf-8")
    invalid = runner.invoke(app, args)
    assert invalid.exit_code == 5
    assert "Invalid SHA-256 record: task_rows.sha256" in invalid.stderr


def test_configured_stage_cli_rejects_parallel_writers(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import pytest
    from openagora_experiments.egor import job

    from openagora.cli.workflows import run_experiment
    from openagora.core.errors import ConfigurationError

    output = tmp_path / "records.jsonl"
    (tmp_path / "fixture.png").write_bytes(b"fixture")
    (tmp_path / "tasks.jsonl").write_text(
        json.dumps(
            {"task_id": "1", "source_id": "fixture", "question": "2+3?", "image_path": "fixture.png", "answer": "5"}
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "config.yaml"
    payload = {
        "stage": "baseline",
        "tasks": "tasks.jsonl",
        "model_path": "model",
        "model_name": "fixture",
        "model_revision": "fixture-v1",
        "output": str(output),
    }
    paths = resolve_paths(env={}, home=tmp_path)
    started = Event()
    release = Event()
    calls = []

    def execute(cfg):
        calls.append(cfg)
        if len(calls) == 1:
            started.set()
            assert release.wait(10)
        output.write_text("first result\n", encoding="utf-8")
        return {"attempted": 1, "successful": 1}

    monkeypatch.setattr(job, "stage_problems", lambda cfg: [])
    monkeypatch.setattr(job, "execute_stage", execute)
    alternate = {**payload, "output": str(output.with_suffix(".csv"))}
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(run_experiment, payload, str(cfg_path), paths, check_only=False)
        try:
            assert started.wait(10)
            assert run_experiment(payload, str(cfg_path), paths, check_only=True)["status"] == "ok"
            for contender in (payload, alternate):
                with pytest.raises(ConfigurationError, match="Another process is using"):
                    run_experiment(contender, str(cfg_path), paths, check_only=False)
            assert len(calls) == 1
        finally:
            release.set()
        assert first.result(timeout=10) == {"attempted": 1, "successful": 1}
    assert output.read_text(encoding="utf-8") == "first result\n"
    assert run_experiment(payload, str(cfg_path), paths, check_only=False)["successful"] == 1


def test_stage_doctor_checks_selected_images_without_starting_a_run(tmp_path, monkeypatch):
    from openagora_experiments.egor import job

    tasks = tmp_path / "tasks.jsonl"
    records = [
        {"task_id": str(i), "source_id": "fixture", "question": "2+3?", "image_path": f"row-{i}.png", "answer": "5"}
        for i in range(2)
    ]
    tasks.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    config = tmp_path / "stage.yaml"
    payload = {
        "workflow": "egor-stage",
        "stage": "baseline",
        "tasks": "tasks.jsonl",
        "model_path": "model",
        "model_name": "fixture",
        "model_revision": "fixture-v1",
        "limit": 1,
    }
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    monkeypatch.setattr(job, "stage_problems", lambda cfg: [])
    runner = CliRunner()
    args = ["doctor", "--config", str(config), "--runs-dir", str(tmp_path / "runs")]
    missing = runner.invoke(app, args)
    assert missing.exit_code == 3, missing.output
    problems = json.loads(missing.stdout)["problems"]
    assert any("row-0.png" in problem for problem in problems)
    assert all("row-1.png" not in problem for problem in problems)

    (tmp_path / "row-0.png").write_bytes(b"fixture; diagnostics only check file presence")
    available = runner.invoke(app, args)
    assert available.exit_code == 0, available.output
    assert not (tmp_path / "runs").exists()

    (tmp_path / "row-0.png").unlink()
    (tmp_path / "row-1.png").write_bytes(b"remaining fixture image")
    output = tmp_path / "existing.jsonl"
    output.write_text(json.dumps({"source_id": "fixture", "task_id": "0", "status": "ok"}) + "\n", encoding="utf-8")
    config.write_text(yaml.safe_dump({**payload, "limit": 2, "resume": True, "output": str(output)}), encoding="utf-8")
    resumed = runner.invoke(app, args)
    assert resumed.exit_code == 0, resumed.output
    assert not (tmp_path / "runs").exists()


def test_cli_rejects_unterminated_resume_before_appending(tmp_path, monkeypatch):
    from openagora_experiments.egor import job

    config = tmp_path / "stage.yaml"
    output = tmp_path / "result.jsonl"
    prior = b'{"source_id":"fixture","task_id":"1","status":"ok"}'
    output.write_bytes(prior)
    config.write_text(
        yaml.safe_dump(
            {
                "workflow": "egor-stage",
                "stage": "baseline",
                "tasks": "tasks.jsonl",
                "model_path": "model",
                "model_name": "fixture",
                "model_revision": "fixture-v1",
                "output": str(output),
                "resume": True,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tasks.jsonl").write_text(
        json.dumps({"task_id": "1", "source_id": "fixture", "question": "2+3?", "answer": "5", "image_path": "1.png"})
        + "\n",
        encoding="utf-8",
    )
    calls = []

    def execute(cfg):
        calls.append(cfg)
        with output.open("ab") as records:
            records.write(b'{"source_id":"fixture","task_id":"2","status":"ok"}\n')
        return {"attempted": 1, "successful": 1}

    monkeypatch.setattr(job, "stage_problems", lambda cfg: [])
    monkeypatch.setattr(job, "execute_stage", execute)
    runner = CliRunner()
    failed = runner.invoke(app, ["run", "--config", str(config)])
    assert failed.exit_code == 2, failed.output
    assert json.loads(failed.stderr)["code"] == "stage_output_unterminated"
    doctor = runner.invoke(app, ["doctor", "--config", str(config)])
    assert doctor.exit_code == 3, doctor.output
    assert "does not end with a newline" in doctor.stdout
    assert output.read_bytes() == prior and not calls

    output.write_bytes(prior + b"\n")
    resumed = runner.invoke(app, ["run", "--config", str(config)])
    assert resumed.exit_code == 0, resumed.output
    assert len(calls) == 1
    assert [json.loads(row)["task_id"] for row in output.read_bytes().splitlines()] == ["1", "2"]
