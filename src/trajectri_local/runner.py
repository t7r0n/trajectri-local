from __future__ import annotations

import json
import shutil
from pathlib import Path

import duckdb

from trajectri_local.engine import evaluate_model, predict, write_tool_schema
from trajectri_local.fixtures import fixtures_dir, generate_demo_fixtures, load_cohort, load_patient
from trajectri_local.models import ModelMetrics, Prediction, project_root


def runs_dir() -> Path:
    return project_root() / "runs" / "latest"


def outputs_dir() -> Path:
    return project_root() / "outputs"


def init_demo(force: bool = False) -> None:
    if force:
        shutil.rmtree(runs_dir(), ignore_errors=True)
        shutil.rmtree(outputs_dir(), ignore_errors=True)
    runs_dir().mkdir(parents=True, exist_ok=True)
    outputs_dir().mkdir(parents=True, exist_ok=True)
    generate_demo_fixtures(force=force)
    _connect().close()


def train_and_evaluate() -> ModelMetrics:
    init_demo(force=False)
    cohort = load_cohort()
    metrics = evaluate_model(cohort)
    predictions = [predict(patient, 36, cohort) for patient in cohort[:80]]
    _write_metrics(metrics, predictions)
    write_tool_schema(outputs_dir() / "tool_schema.json")
    return metrics


def predict_file(path: Path, horizon_weeks: int = 36) -> Prediction:
    init_demo(force=False)
    cohort = load_cohort()
    result = predict(load_patient(path), horizon_weeks, cohort)
    current = []
    predictions_path = outputs_dir() / "predictions.json"
    if predictions_path.exists():
        current = json.loads(predictions_path.read_text(encoding="utf-8"))
    current.append(result.model_dump(mode="json"))
    predictions_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return result


def verify_outputs() -> tuple[bool, dict[str, object]]:
    metrics_path = outputs_dir() / "model_metrics.json"
    schema_path = outputs_dir() / "tool_schema.json"
    if not metrics_path.exists():
        train_and_evaluate()
    metrics = ModelMetrics.model_validate_json(metrics_path.read_text(encoding="utf-8"))
    con = _connect()
    cohort_count = con.execute("select count(*) from cohort").fetchone()[0]
    prediction_count = con.execute("select count(*) from predictions").fetchone()[0]
    con.close()
    checks = {
        "cohort_size_504": cohort_count == 504 and metrics.cohort_size == 504,
        "c_index_gate": metrics.c_index >= 0.72 and metrics.c_index > metrics.baseline_c_index,
        "brier_gate": metrics.brier_score_24w <= 0.18,
        "calibration_gate": metrics.integrated_calibration_index <= 0.05,
        "latency_gate": metrics.p95_latency_ms < 500,
        "prediction_rows": prediction_count >= 80,
        "tool_schema_exists": schema_path.exists(),
        "overall_pass": metrics.pass_gates,
    }
    return all(checks.values()), checks


def export_demo_pack() -> Path:
    if not (outputs_dir() / "model_metrics.json").exists():
        train_and_evaluate()
    pack = outputs_dir() / "demo_pack"
    shutil.rmtree(pack, ignore_errors=True)
    pack.mkdir(parents=True, exist_ok=True)
    for source in [outputs_dir() / "model_metrics.json", outputs_dir() / "tool_schema.json", fixtures_dir() / "visits.csv"]:
        shutil.copy2(source, pack / source.name)
    manifest = {
        "artifact": "trajectri-local demo pack",
        "contents": sorted(path.name for path in pack.iterdir()),
        "clinical_use": "not for clinical use; synthetic engineering demo only",
    }
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return pack


def _write_metrics(metrics: ModelMetrics, predictions: list[Prediction]) -> None:
    con = _connect()
    con.execute("delete from cohort")
    con.execute("delete from predictions")
    for patient in load_cohort():
        con.execute(
            "insert into cohort values (?, ?, ?, ?, ?, ?, ?)",
            [
                patient.patient_id,
                patient.drug_class.value,
                patient.prism_score,
                patient.prior_tnfi_exposed,
                patient.inadequate_response_by_24w,
                patient.remission_by_24w,
                patient.switch_by_36w,
            ],
        )
    for prediction in predictions:
        con.execute(
            "insert into predictions values (?, ?, ?, ?, ?, ?, ?)",
            [
                prediction.patient_id,
                prediction.drug_class.value,
                prediction.horizon_weeks,
                prediction.remission_probability,
                prediction.inadequate_response_probability,
                prediction.switch_recommendation,
                prediction.nearest_switch_rate,
            ],
        )
    con.close()
    (outputs_dir() / "model_metrics.json").write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
    (outputs_dir() / "predictions.json").write_text(
        json.dumps([prediction.model_dump(mode="json") for prediction in predictions], indent=2),
        encoding="utf-8",
    )


def _connect() -> duckdb.DuckDBPyConnection:
    runs_dir().mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(runs_dir() / "trajectri.duckdb"))
    con.execute(
        """
        create table if not exists cohort (
            patient_id varchar,
            drug_class varchar,
            prism_score double,
            prior_tnfi_exposed boolean,
            inadequate_response_by_24w boolean,
            remission_by_24w boolean,
            switch_by_36w boolean
        )
        """
    )
    con.execute(
        """
        create table if not exists predictions (
            patient_id varchar,
            drug_class varchar,
            horizon_weeks integer,
            remission_probability double,
            inadequate_response_probability double,
            switch_recommendation varchar,
            nearest_switch_rate double
        )
        """
    )
    return con
