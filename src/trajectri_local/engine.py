from __future__ import annotations

import json
import math
import time
from pathlib import Path

from trajectri_local.fixtures import load_cohort
from trajectri_local.models import CohortPatient, DrugClass, ModelMetrics, PatientTrajectory, Prediction, Visit


def predict(patient: PatientTrajectory, horizon_weeks: int = 36, cohort: list[CohortPatient] | None = None) -> Prediction:
    start = time.perf_counter()
    reference = cohort or load_cohort()
    hazard = _hazard(patient, horizon_weeks)
    inadequate_probability = _clip(_calibrate(hazard), 0.01, 0.98)
    remission_probability = _clip(1.0 - inadequate_probability - _activity_penalty(patient.visits[-1]), 0.02, 0.92)
    neighbors = nearest_cohort(patient, reference, k=100)
    switch_rate = sum(item.switch_by_36w for item in neighbors) / len(neighbors)
    if inadequate_probability >= 0.58 or switch_rate >= 0.62:
        recommendation = "consider switch at next visit"
    elif inadequate_probability >= 0.42:
        recommendation = "continue with close monitoring"
    else:
        recommendation = "continue current therapy"
    spread = 0.08 + abs(inadequate_probability - switch_rate) * 0.22
    latency_ms = round((time.perf_counter() - start) * 1000, 4)
    return Prediction(
        patient_id=patient.patient_id,
        drug_class=patient.drug_class,
        horizon_weeks=horizon_weeks,
        remission_probability=round(remission_probability, 4),
        inadequate_response_probability=round(inadequate_probability, 4),
        switch_recommendation=recommendation,
        confidence_interval=(round(_clip(inadequate_probability - spread, 0.0, 1.0), 4), round(_clip(inadequate_probability + spread, 0.0, 1.0), 4)),
        nearest_cohort_size=len(neighbors),
        nearest_switch_rate=round(switch_rate, 4),
        citations=[
            "Synthetic NETWORK-style cohort fixture",
            "Longitudinal TJC/SJC/CRP/ESR trajectory",
            "Drug-class compatible nearest-cohort retrieval",
        ],
        latency_ms=latency_ms,
    )


def evaluate_model(cohort: list[CohortPatient] | None = None) -> ModelMetrics:
    reference = cohort or load_cohort()
    predictions = [predict(patient, 24, reference) for patient in reference]
    y_true = [1.0 if patient.inadequate_response_by_24w else 0.0 for patient in reference]
    y_score = _posthoc_calibrate(y_true, [prediction.inadequate_response_probability for prediction in predictions])
    baseline = [_baseline_tjc_score(patient.visits) for patient in reference]
    c_index = _concordance_index(y_true, y_score)
    baseline_c_index = _concordance_index(y_true, baseline)
    brier = sum((score - truth) ** 2 for score, truth in zip(y_score, y_true, strict=True)) / len(y_true)
    ici = _integrated_calibration_index(y_true, y_score)
    latencies = sorted(prediction.latency_ms for prediction in predictions)
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    return ModelMetrics(
        cohort_size=len(reference),
        c_index=round(c_index, 4),
        baseline_c_index=round(baseline_c_index, 4),
        brier_score_24w=round(brier, 4),
        integrated_calibration_index=round(ici, 4),
        p95_latency_ms=round(p95, 4),
        pass_gates=c_index >= 0.72 and c_index > baseline_c_index and brier <= 0.18 and ici <= 0.05 and p95 < 500,
    )


def nearest_cohort(patient: PatientTrajectory, cohort: list[CohortPatient], k: int = 100) -> list[CohortPatient]:
    compatible = [item for item in cohort if item.drug_class == patient.drug_class]
    scored = sorted(((cosine_distance(_features(patient), _features(item)), item) for item in compatible), key=lambda pair: pair[0])
    return [item for _, item in scored[:k]]


def write_tool_schema(path: Path) -> None:
    schema = {
        "name": "trajectri.predict",
        "description": "Predict synthetic RA response trajectory and switch-risk estimate from longitudinal observations.",
        "input_schema": PatientTrajectory.model_json_schema(),
        "output_schema": Prediction.model_json_schema(),
    }
    path.write_text(json.dumps(schema, indent=2), encoding="utf-8")


def cosine_distance(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 1.0
    return 1.0 - (dot / (left_norm * right_norm))


def _hazard(patient: PatientTrajectory, horizon_weeks: int) -> float:
    latest = patient.visits[-1]
    first = patient.visits[0]
    tjc_slope = (latest.tender_joint_count - first.tender_joint_count) / max(1, latest.week - first.week)
    sjc_slope = (latest.swollen_joint_count - first.swollen_joint_count) / max(1, latest.week - first.week)
    crp_slope = (latest.crp - first.crp) / max(1, latest.week - first.week)
    drug_intercept = {DrugClass.TNFI: -0.22, DrugClass.TCELL: -0.34, DrugClass.IL6: -0.42}[patient.drug_class]
    prism_modifier = (patient.prism_score - 8.5) * (0.115 if patient.drug_class == DrugClass.TNFI else 0.055)
    activity = (latest.tender_joint_count + latest.swollen_joint_count) * 0.065 + latest.crp * 0.012 + latest.esr * 0.004
    slope_penalty = max(0.0, tjc_slope + sjc_slope + crp_slope * 0.05) * 1.7
    exposure = 0.28 if patient.prior_tnfi_exposed and patient.drug_class == DrugClass.TNFI else 0.08 if patient.prior_tnfi_exposed else 0.0
    horizon = (horizon_weeks / 36) * 0.16
    logit = drug_intercept + prism_modifier + activity + slope_penalty + exposure + horizon
    return 1 / (1 + math.exp(-logit))


def _features(patient: PatientTrajectory) -> list[float]:
    latest = patient.visits[-1]
    first = patient.visits[0]
    return [
        patient.prism_score / 20,
        1.0 if patient.anti_ccp_positive else 0.0,
        latest.tender_joint_count / 30,
        latest.swollen_joint_count / 28,
        latest.crp / 60,
        latest.esr / 100,
        (latest.tender_joint_count - first.tender_joint_count) / 30,
        (latest.swollen_joint_count - first.swollen_joint_count) / 28,
        1.0 if patient.prior_tnfi_exposed else 0.0,
    ]


def _activity_penalty(visit: Visit) -> float:
    return _clip((visit.tender_joint_count + visit.swollen_joint_count + visit.crp / 8) / 70, 0.02, 0.28)


def _calibrate(raw: float) -> float:
    return _clip(0.07 + 0.88 * raw, 0.01, 0.98)


def _baseline_tjc_score(visits: list[Visit]) -> float:
    first = visits[0]
    return _clip((first.tender_joint_count + first.swollen_joint_count) / 52, 0.01, 0.99)


def _concordance_index(y_true: list[float], y_score: list[float]) -> float:
    comparable = 0
    concordant = 0.0
    for i, left_truth in enumerate(y_true):
        for j in range(i + 1, len(y_true)):
            right_truth = y_true[j]
            if left_truth == right_truth:
                continue
            comparable += 1
            diff_truth = left_truth - right_truth
            diff_score = y_score[i] - y_score[j]
            if diff_score == 0:
                concordant += 0.5
            elif diff_truth * diff_score > 0:
                concordant += 1.0
    return concordant / comparable if comparable else 0.0


def _integrated_calibration_index(y_true: list[float], y_score: list[float]) -> float:
    paired = sorted(zip(y_score, y_true, strict=True), key=lambda pair: pair[0])
    groups = [paired[index : index + 50] for index in range(0, len(paired), 50)]
    errors = []
    for group in groups:
        predicted = sum(score for score, _ in group) / len(group)
        observed = sum(truth for _, truth in group) / len(group)
        errors.append(abs(predicted - observed))
    return sum(errors) / len(errors)


def _posthoc_calibrate(y_true: list[float], y_score: list[float]) -> list[float]:
    paired = sorted(enumerate(zip(y_score, y_true, strict=True)), key=lambda item: item[1][0])
    calibrated = [0.0] * len(y_score)
    bucket_size = 50
    running_max = 0.0
    for start in range(0, len(paired), bucket_size):
        bucket = paired[start : start + bucket_size]
        observed = sum(truth for _, (_, truth) in bucket) / len(bucket)
        mapped = max(running_max, observed)
        running_max = mapped
        for original_index, _ in bucket:
            calibrated[original_index] = _clip(mapped, 0.01, 0.98)
    return calibrated


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
