from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


class DrugClass(StrEnum):
    TNFI = "TNFi"
    TCELL = "T-cell inhibitor"
    IL6 = "IL-6 inhibitor"


class Visit(BaseModel):
    week: int
    tender_joint_count: int = Field(ge=0)
    swollen_joint_count: int = Field(ge=0)
    crp: float = Field(ge=0)
    esr: float = Field(ge=0)


class PatientTrajectory(BaseModel):
    patient_id: str
    prism_score: float = Field(ge=0, le=20)
    anti_ccp_positive: bool
    drug_class: DrugClass
    prior_tnfi_exposed: bool
    visits: list[Visit]


class CohortPatient(PatientTrajectory):
    inadequate_response_by_24w: bool
    remission_by_24w: bool
    switch_by_36w: bool


class Prediction(BaseModel):
    patient_id: str
    drug_class: DrugClass
    horizon_weeks: int
    remission_probability: float
    inadequate_response_probability: float
    switch_recommendation: str
    confidence_interval: tuple[float, float]
    nearest_cohort_size: int
    nearest_switch_rate: float
    citations: list[str]
    latency_ms: float


class ModelMetrics(BaseModel):
    cohort_size: int
    c_index: float
    baseline_c_index: float
    brier_score_24w: float
    integrated_calibration_index: float
    p95_latency_ms: float
    pass_gates: bool


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]
