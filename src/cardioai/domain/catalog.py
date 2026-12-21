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


# Agreed distribution (corrected Phase 00): 8+8+6+6+7+3+4+6 = 48 target functions.
# IDs are stable and never renumbered. `catalog_summary()` must match this exactly
# (asserted in tests/test_catalog.py::test_exact_agreed_distribution).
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
        "ECG-01 rhythm classification (sinus vs non-sinus)",
        "ECG-02 atrial fibrillation screening",
        "ECG-03 PR/QRS/QT interval measurement support",
        "ECG-04 conduction abnormality flagging (bundle branch patterns)",
        "ECG-05 ischemia-pattern flagging for clinician review",
        "ECG-06 signal quality / artifact detection",
        "ECG-07 heart rate variability (HRV) analysis support",
        "ECG-08 premature beat / ectopic beat detection support",
    ),
    ProductId.MUSCLE: (
        "MUSC-01 myocardial strain estimation support",
        "MUSC-02 wall-motion abnormality flagging",
        "MUSC-03 ventricular hypertrophy pattern support",
        "MUSC-04 scar/fibrosis pattern flagging (imaging adjunct)",
        "MUSC-05 contractility index estimation support",
        "MUSC-06 regional function asymmetry scoring",
        "MUSC-07 mechanical dyssynchrony flagging support",
        "MUSC-08 myocardial work index estimation support",
    ),
    ProductId.VALVES: (
        "VALV-01 aortic stenosis severity support",
        "VALV-02 mitral regurgitation severity support",
        "VALV-03 aortic regurgitation severity support",
        "VALV-04 mitral stenosis severity support",
        "VALV-05 tricuspid regurgitation severity support",
        "VALV-06 valve calcification / leaflet mobility flagging",
    ),
    ProductId.CORONARY: (
        "COR-01 coronary calcium burden estimation (CT adjunct)",
        "COR-02 stenosis location flagging (CTA adjunct)",
        "COR-03 plaque burden estimation support",
        "COR-04 vessel segmentation support",
        "COR-05 dominant lesion prioritization for review",
        "COR-06 anatomical variant flagging",
    ),
    ProductId.ECHO: (
        "ECHO-01 LVEF estimation support",
        "ECHO-02 chamber dimension measurement support",
        "ECHO-03 diastolic function grading support",
        "ECHO-04 pericardial effusion flagging",
        "ECHO-05 view classification (standard echo views)",
        "ECHO-06 image quality / foreshortening detection",
        "ECHO-07 global longitudinal strain (GLS) estimation support",
    ),
    ProductId.MRI: (
        "MRI-01 ventricular volume measurement support",
        "MRI-02 LVEF/Mass estimation support (CMR)",
        "MRI-03 late gadolinium enhancement flagging support",
    ),
    ProductId.CT: (
        "CT-01 coronary calcium scoring support",
        "CT-02 aortic dimension measurement support",
        "CT-03 pulmonary embolism flagging support (CTA adjunct)",
        "CT-04 cardiac chamber volume estimation support",
    ),
    ProductId.SOUNDS_MONITORING: (
        "SND-01 heart sound murmur flagging (phonocardiogram)",
        "SND-02 S1/S2 segmentation support",
        "SND-03 arrhythmia event flagging from monitoring streams",
        "SND-04 heart-rate trend / tachy-brady episode flagging",
        "SND-05 signal quality / noise detection",
        "SND-06 multi-source alert prioritization support",
    ),
}


def all_function_ids() -> tuple[str, ...]:
    return tuple(fid.split()[0] for fns in CATALOG.values() for fid in fns)


def catalog_summary() -> dict[str, int]:
    return {p.value: len(fns) for p, fns in CATALOG.items()}
