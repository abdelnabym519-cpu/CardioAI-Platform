"""Target product/function catalog.

Phase 00 registers *targets only*. Listing a function here does NOT mean it is
implemented, validated, or clinically usable. `status` must stay TARGET until a
real, provenance-verified model + validation evidence exist (see MODEL_GOVERNANCE).
"""

from __future__ import annotations

from enum import StrEnum


class FunctionStatus(StrEnum):
    TARGET = "target"


class ProductId(StrEnum):
    ECG = "cardio-ecg"
    MUSCLE = "cardio-muscle"
    VALVES = "cardio-valves"
    CORONARY = "cardio-coronary"
    ECHO = "cardio-echo"
    MRI = "cardio-mri"
    CT = "cardio-ct"
    SOUNDS_MONITORING = "cardio-sounds-monitoring"


# Authoritative Phase 00 specification: 48 target functions, stable global IDs 01-48.
# Distribution: ECG 8, Muscle 8, Valves 6, Coronary 6, Echo 7, MRI 3, CT 4,
# Sounds & Monitoring 6 (= 48). Names/descriptions below are verbatim from the
# agreed specification — do not rename, remove, or redistribute.
# `catalog_summary()` must match EXPECTED_DISTRIBUTION exactly (asserted in tests).
EXPECTED_DISTRIBUTION: dict[ProductId, int] = {
    ProductId.ECG: 8,
    ProductId.MUSCLE: 8,
    ProductId.VALVES: 6,
    ProductId.CORONARY: 6,
    ProductId.ECHO: 7,
    ProductId.MRI: 3,
    ProductId.CT: 4,
    ProductId.SOUNDS_MONITORING: 6,
}

CATALOG: dict[ProductId, tuple[str, ...]] = {
    ProductId.ECG: (
        "01 Arrhythmia Detection",
        "02 Atrial Fibrillation Detection",
        "03 Myocardial Infarction Detection",
        "04 Myocardial Ischemia Detection",
        "05 Conduction Disorders Detection",
        "06 QT Prolongation Assessment",
        "07 Electrical Age Estimation",
        "08 Silent Cardiac Disease Indicators",
    ),
    ProductId.MUSCLE: (
        "09 Heart Failure Assessment",
        "10 Ejection Fraction Estimation",
        "11 Cardiomyopathy Detection",
        "12 Hypertrophic Cardiomyopathy (HCM)",
        "13 Dilated Cardiomyopathy (DCM)",
        "14 Myocarditis Detection",
        "15 Cardiac Amyloidosis Detection",
        "16 Right Ventricular Assessment",
    ),
    ProductId.VALVES: (
        "17 Aortic Stenosis",
        "18 Mitral Regurgitation",
        "19 Aortic Regurgitation",
        "20 Mitral Stenosis",
        "21 Tricuspid Valve Diseases",
        "22 General Valve Assessment",
    ),
    ProductId.CORONARY: (
        "23 Coronary Artery Disease (CAD)",
        "24 Coronary Artery Calcium (CAC)",
        "25 Coronary Plaque Assessment",
        "26 Coronary Artery Stenosis",
        "27 Myocardial Ischemia",
        "28 Pulmonary Artery Hypertension",
    ),
    ProductId.ECHO: (
        "29 Echocardiographic View Classification",
        "30 Cardiac Segmentation",
        "31 Chamber Analysis",
        "32 Wall Motion Analysis",
        "33 Myocardial Strain",
        "34 3D Cardiac Reconstruction",
        "35 Fetal Echocardiography",
    ),
    ProductId.MRI: (
        "36 Cardiac MRI Segmentation",
        "37 Myocardial Scar Detection",
        "38 Cardiac Tissue Characterization",
    ),
    ProductId.CT: (
        "39 Cardiac CT Analysis",
        "40 Coronary CT Angiography (CCTA)",
        "41 Aortic Aneurysm Assessment",
        "42 Congenital Heart Defect Assessment",
    ),
    ProductId.SOUNDS_MONITORING: (
        "43 Heart Murmur Detection",
        "44 Heart Sound Classification",
        "45 Wearable Cardiac Monitoring",
        "46 Holter Analysis",
        "47 Heart Rate Variability (HRV)",
        "48 Cardiac Monitoring Event Detection",
    ),
}


def all_function_ids() -> tuple[str, ...]:
    return tuple(fid.split()[0] for fns in CATALOG.values() for fid in fns)


def catalog_summary() -> dict[str, int]:
    return {p.value: len(fns) for p, fns in CATALOG.items()}


# Platform-level product foundation (PR #7). `ecg` is the active engine;
# the other seven are planned pending model-candidate audit (no outputs).
PLATFORM_PRODUCTS: tuple[dict[str, object], ...] = (
    {
        "id": "ecg",
        "name": "Cardio ECG",
        "modality": "12-lead ECG",
        "status": "active",
        "depends_on": [],
    },
    {
        "id": "echo",
        "name": "Cardio Echo",
        "modality": "Echocardiography",
        "status": "planned_audit_pending",
        "depends_on": [],
    },
    {
        "id": "sound",
        "name": "Cardio Sounds",
        "modality": "Heart sounds & monitoring",
        "status": "planned_audit_pending",
        "depends_on": [],
    },
    {
        "id": "ct",
        "name": "Cardio CT",
        "modality": "Cardiac CT",
        "status": "planned_audit_pending",
        "depends_on": [],
    },
    {
        "id": "mri",
        "name": "Cardio MRI",
        "modality": "Cardiac MRI",
        "status": "planned_audit_pending",
        "depends_on": [],
    },
    {
        "id": "valve",
        "name": "Cardio Valves",
        "modality": "Valvular assessment",
        "status": "planned_audit_pending",
        "depends_on": ["echo"],
    },
    {
        "id": "structure",
        "name": "Cardio Structure",
        "modality": "Myocardial structure",
        "status": "planned_audit_pending",
        "depends_on": [],
    },
    {
        "id": "monitor",
        "name": "Cardio Monitor",
        "modality": "Continuous monitoring",
        "status": "planned_audit_pending",
        "depends_on": [],
    },
)
