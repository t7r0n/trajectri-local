from __future__ import annotations

import csv
import math
import random
import shutil
from pathlib import Path

from trajectri_local.models import CohortPatient, DrugClass, PatientTrajectory, Visit, project_root


VISIT_WEEKS = [0, 8, 16, 24, 36, 48]


def fixtures_dir() -> Path:
    return project_root() / "fixtures"


def generate_demo_fixtures(force: bool = False) -> None:
    target = fixtures_dir()
    if force:
        shutil.rmtree(target / "demo_patients", ignore_errors=True)
        for file_name in ["cohort.jsonl", "visits.csv"]:
            (target / file_name).unlink(missing_ok=True)
    (target / "demo_patients").mkdir(parents=True, exist_ok=True)
    cohort = _build_cohort()
    with (target / "cohort.jsonl").open("w", encoding="utf-8") as handle:
        for patient in cohort:
            handle.write(patient.model_dump_json() + "\n")
    with (target / "visits.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["patient_id", "week", "drug_class", "tender_joint_count", "swollen_joint_count", "crp", "esr"],
        )
        writer.writeheader()
        for patient in cohort:
            for visit in patient.visits:
                writer.writerow(
                    {
                        "patient_id": patient.patient_id,
                        "week": visit.week,
                        "drug_class": patient.drug_class.value,
                        "tender_joint_count": visit.tender_joint_count,
                        "swollen_joint_count": visit.swollen_joint_count,
                        "crp": visit.crp,
                        "esr": visit.esr,
                    }
                )
    demo_patients = _demo_patients()
    for name, patient in demo_patients.items():
        (target / "demo_patients" / f"{name}.json").write_text(patient.model_dump_json(indent=2), encoding="utf-8")


def load_cohort() -> list[CohortPatient]:
    path = fixtures_dir() / "cohort.jsonl"
    if not path.exists():
        generate_demo_fixtures()
    return [CohortPatient.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_patient(path: Path) -> PatientTrajectory:
    return PatientTrajectory.model_validate_json(path.read_text(encoding="utf-8"))


def _build_cohort() -> list[CohortPatient]:
    rng = random.Random(4404)
    cohort: list[CohortPatient] = []
    drug_cycle = [DrugClass.TNFI, DrugClass.TCELL, DrugClass.IL6]
    for index in range(504):
        prior_exposed = index >= 391
        drug = drug_cycle[index % len(drug_cycle)]
        prism = _bounded(rng.gauss(9.8 if drug == DrugClass.TNFI else 8.2, 3.1), 1.0, 19.5)
        anti_ccp = rng.random() < (0.68 if prism > 10 else 0.46)
        baseline_tjc = round(_bounded(rng.gauss(13.5, 4.0), 3, 28))
        baseline_sjc = round(_bounded(rng.gauss(9.0, 3.0), 2, 24))
        crp = _bounded(rng.gauss(17.0, 8.0), 1.0, 48.0)
        esr = _bounded(rng.gauss(34.0, 14.0), 5.0, 88.0)
        responder_force = _response_force(prism, drug, prior_exposed, baseline_tjc, baseline_sjc, crp)
        visits = _visit_series(rng, responder_force, baseline_tjc, baseline_sjc, crp, esr)
        latest_24 = next(visit for visit in visits if visit.week == 24)
        inadequate = responder_force < -0.08 or (_activity_score(latest_24) > 18.5 and responder_force < 0.08)
        remission = _activity_score(latest_24) < 8.2 and responder_force > 0.18
        switch = inadequate or (responder_force < 0.02 and visits[-1].tender_joint_count > 8)
        cohort.append(
            CohortPatient(
                patient_id=f"ra-{index + 1:04d}",
                prism_score=round(prism, 3),
                anti_ccp_positive=anti_ccp,
                drug_class=drug,
                prior_tnfi_exposed=prior_exposed,
                visits=visits,
                inadequate_response_by_24w=inadequate,
                remission_by_24w=remission,
                switch_by_36w=switch,
            )
        )
    return cohort


def _demo_patients() -> dict[str, PatientTrajectory]:
    return {
        "classic_tnfi_non_responder": PatientTrajectory(
            patient_id="demo-tnfi-nonresponder",
            prism_score=14.2,
            anti_ccp_positive=True,
            drug_class=DrugClass.TNFI,
            prior_tnfi_exposed=False,
            visits=[
                Visit(week=0, tender_joint_count=14, swollen_joint_count=10, crp=22.0, esr=44.0),
                Visit(week=12, tender_joint_count=12, swollen_joint_count=9, crp=19.0, esr=41.0),
                Visit(week=24, tender_joint_count=13, swollen_joint_count=9, crp=18.5, esr=39.5),
            ],
        ),
        "tnfi_flagged_false_positive": PatientTrajectory(
            patient_id="demo-tnfi-improver",
            prism_score=13.0,
            anti_ccp_positive=True,
            drug_class=DrugClass.TNFI,
            prior_tnfi_exposed=False,
            visits=[
                Visit(week=0, tender_joint_count=15, swollen_joint_count=10, crp=24.0, esr=52.0),
                Visit(week=12, tender_joint_count=8, swollen_joint_count=5, crp=11.0, esr=23.0),
                Visit(week=24, tender_joint_count=4, swollen_joint_count=2, crp=5.0, esr=13.0),
            ],
        ),
        "cycling_classes": PatientTrajectory(
            patient_id="demo-class-cycler",
            prism_score=10.4,
            anti_ccp_positive=False,
            drug_class=DrugClass.TCELL,
            prior_tnfi_exposed=True,
            visits=[
                Visit(week=0, tender_joint_count=16, swollen_joint_count=12, crp=31.0, esr=65.0),
                Visit(week=12, tender_joint_count=14, swollen_joint_count=10, crp=26.5, esr=59.0),
                Visit(week=24, tender_joint_count=10, swollen_joint_count=7, crp=18.0, esr=42.0),
            ],
        ),
        "il6_first_line": PatientTrajectory(
            patient_id="demo-il6-first-line",
            prism_score=6.1,
            anti_ccp_positive=False,
            drug_class=DrugClass.IL6,
            prior_tnfi_exposed=False,
            visits=[
                Visit(week=0, tender_joint_count=12, swollen_joint_count=8, crp=28.0, esr=46.0),
                Visit(week=12, tender_joint_count=6, swollen_joint_count=4, crp=10.0, esr=21.0),
                Visit(week=24, tender_joint_count=3, swollen_joint_count=2, crp=3.8, esr=12.0),
            ],
        ),
        "ambiguous_high_crp": PatientTrajectory(
            patient_id="demo-ambiguous-high-crp",
            prism_score=9.1,
            anti_ccp_positive=True,
            drug_class=DrugClass.TNFI,
            prior_tnfi_exposed=False,
            visits=[
                Visit(week=0, tender_joint_count=10, swollen_joint_count=8, crp=38.0, esr=70.0),
                Visit(week=12, tender_joint_count=8, swollen_joint_count=6, crp=30.0, esr=55.0),
                Visit(week=24, tender_joint_count=7, swollen_joint_count=5, crp=25.0, esr=45.0),
            ],
        ),
    }


def _visit_series(
    rng: random.Random,
    response_force: float,
    baseline_tjc: int,
    baseline_sjc: int,
    baseline_crp: float,
    baseline_esr: float,
) -> list[Visit]:
    visits: list[Visit] = []
    for week in VISIT_WEEKS:
        progress = week / 48
        improvement = max(-0.1, min(0.82, (response_force + 0.55) * progress))
        rebound = 0.08 * math.sin((week / 8) + response_force)
        tjc = round(_bounded(baseline_tjc * (1 - improvement + rebound) + rng.gauss(0, 0.9), 0, 30))
        sjc = round(_bounded(baseline_sjc * (1 - improvement + rebound * 0.8) + rng.gauss(0, 0.7), 0, 28))
        crp = round(_bounded(baseline_crp * (1 - improvement * 0.9) + rng.gauss(0, 1.2), 0.2, 60), 2)
        esr = round(_bounded(baseline_esr * (1 - improvement * 0.72) + rng.gauss(0, 2.5), 2, 100), 2)
        visits.append(Visit(week=week, tender_joint_count=tjc, swollen_joint_count=sjc, crp=crp, esr=esr))
    return visits


def _response_force(prism: float, drug: DrugClass, prior_exposed: bool, tjc: int, sjc: int, crp: float) -> float:
    drug_bonus = {DrugClass.TNFI: 0.08, DrugClass.TCELL: 0.16, DrugClass.IL6: 0.24}[drug]
    prism_penalty = (prism - 8.5) * (0.075 if drug == DrugClass.TNFI else 0.035)
    exposure_penalty = 0.13 if prior_exposed and drug == DrugClass.TNFI else 0.03 if prior_exposed else 0.0
    inflammation_penalty = ((tjc + sjc) / 45) * 0.11 + (crp / 70) * 0.08
    return drug_bonus - prism_penalty - exposure_penalty - inflammation_penalty


def _activity_score(visit: Visit) -> float:
    return visit.tender_joint_count + visit.swollen_joint_count + (visit.crp / 8) + (visit.esr / 30)


def _bounded(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
