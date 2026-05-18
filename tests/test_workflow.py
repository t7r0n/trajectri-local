from __future__ import annotations

from trajectri_local.dashboard import build_dashboard
from trajectri_local.engine import nearest_cohort, predict
from trajectri_local.fixtures import fixtures_dir, generate_demo_fixtures, load_cohort, load_patient
from trajectri_local.runner import export_demo_pack, init_demo, train_and_evaluate, verify_outputs


def test_fixture_generation_has_network_style_cohort() -> None:
    generate_demo_fixtures(force=True)
    cohort = load_cohort()
    assert len(cohort) == 504
    assert sum(patient.prior_tnfi_exposed for patient in cohort) == 113


def test_prediction_returns_switch_recommendation_for_non_responder() -> None:
    init_demo(force=True)
    patient = load_patient(fixtures_dir() / "demo_patients" / "classic_tnfi_non_responder.json")
    result = predict(patient, horizon_weeks=36, cohort=load_cohort())
    assert result.inadequate_response_probability >= 0.58
    assert result.switch_recommendation == "consider switch at next visit"
    assert result.nearest_cohort_size == 100


def test_model_metrics_pass_gates_and_beat_baseline() -> None:
    init_demo(force=True)
    metrics = train_and_evaluate()
    assert metrics.pass_gates
    assert metrics.c_index >= 0.72
    assert metrics.c_index > metrics.baseline_c_index
    assert metrics.brier_score_24w <= 0.18
    assert metrics.integrated_calibration_index <= 0.05


def test_nearest_cohort_filters_by_drug_class() -> None:
    init_demo(force=True)
    cohort = load_cohort()
    patient = load_patient(fixtures_dir() / "demo_patients" / "il6_first_line.json")
    neighbors = nearest_cohort(patient, cohort, k=25)
    assert len(neighbors) == 25
    assert {neighbor.drug_class for neighbor in neighbors} == {patient.drug_class}


def test_outputs_dashboard_and_demo_pack_verify() -> None:
    init_demo(force=True)
    train_and_evaluate()
    ok, checks = verify_outputs()
    assert ok, checks
    dashboard = build_dashboard()
    assert "Verification Gates" in dashboard.read_text(encoding="utf-8")
    pack = export_demo_pack()
    assert (pack / "manifest.json").exists()
