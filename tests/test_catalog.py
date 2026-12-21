"""Catalog tests against the authoritative 48-function specification."""
from cardioai.domain.catalog import (
    CATALOG,
    EXPECTED_DISTRIBUTION,
    ProductId,
    all_function_ids,
    catalog_summary,
)

# (product, global ID, exact name) — verbatim authoritative specification.
SPEC: tuple[tuple[str, str, str], ...] = (
        ("cardio-ecg", "01", "Arrhythmia Detection"),
        ("cardio-ecg", "02", "Atrial Fibrillation Detection"),
        ("cardio-ecg", "03", "Myocardial Infarction Detection"),
        ("cardio-ecg", "04", "Myocardial Ischemia Detection"),
        ("cardio-ecg", "05", "Conduction Disorders Detection"),
        ("cardio-ecg", "06", "QT Prolongation Assessment"),
        ("cardio-ecg", "07", "Electrical Age Estimation"),
        ("cardio-ecg", "08", "Silent Cardiac Disease Indicators"),
        ("cardio-muscle", "09", "Heart Failure Assessment"),
        ("cardio-muscle", "10", "Ejection Fraction Estimation"),
        ("cardio-muscle", "11", "Cardiomyopathy Detection"),
        ("cardio-muscle", "12", "Hypertrophic Cardiomyopathy (HCM)"),
        ("cardio-muscle", "13", "Dilated Cardiomyopathy (DCM)"),
        ("cardio-muscle", "14", "Myocarditis Detection"),
        ("cardio-muscle", "15", "Cardiac Amyloidosis Detection"),
        ("cardio-muscle", "16", "Right Ventricular Assessment"),
        ("cardio-valves", "17", "Aortic Stenosis"),
        ("cardio-valves", "18", "Mitral Regurgitation"),
        ("cardio-valves", "19", "Aortic Regurgitation"),
        ("cardio-valves", "20", "Mitral Stenosis"),
        ("cardio-valves", "21", "Tricuspid Valve Diseases"),
        ("cardio-valves", "22", "General Valve Assessment"),
        ("cardio-coronary", "23", "Coronary Artery Disease (CAD)"),
        ("cardio-coronary", "24", "Coronary Artery Calcium (CAC)"),
        ("cardio-coronary", "25", "Coronary Plaque Assessment"),
        ("cardio-coronary", "26", "Coronary Artery Stenosis"),
        ("cardio-coronary", "27", "Myocardial Ischemia"),
        ("cardio-coronary", "28", "Pulmonary Artery Hypertension"),
        ("cardio-echo", "29", "Echocardiographic View Classification"),
        ("cardio-echo", "30", "Cardiac Segmentation"),
        ("cardio-echo", "31", "Chamber Analysis"),
        ("cardio-echo", "32", "Wall Motion Analysis"),
        ("cardio-echo", "33", "Myocardial Strain"),
        ("cardio-echo", "34", "3D Cardiac Reconstruction"),
        ("cardio-echo", "35", "Fetal Echocardiography"),
        ("cardio-mri", "36", "Cardiac MRI Segmentation"),
        ("cardio-mri", "37", "Myocardial Scar Detection"),
        ("cardio-mri", "38", "Cardiac Tissue Characterization"),
        ("cardio-ct", "39", "Cardiac CT Analysis"),
        ("cardio-ct", "40", "Coronary CT Angiography (CCTA)"),
        ("cardio-ct", "41", "Aortic Aneurysm Assessment"),
        ("cardio-ct", "42", "Congenital Heart Defect Assessment"),
        ("cardio-sounds-monitoring", "43", "Heart Murmur Detection"),
        ("cardio-sounds-monitoring", "44", "Heart Sound Classification"),
        ("cardio-sounds-monitoring", "45", "Wearable Cardiac Monitoring"),
        ("cardio-sounds-monitoring", "46", "Holter Analysis"),
        ("cardio-sounds-monitoring", "47", "Heart Rate Variability (HRV)"),
        ("cardio-sounds-monitoring", "48", "Cardiac Monitoring Event Detection"),
)


def _actual() -> tuple[tuple[str, str, str], ...]:
    out = []
    for product, fns in CATALOG.items():
        for entry in fns:
            fid, _, name = entry.partition(" ")
            out.append((product.value, fid, name))
    return tuple(out)


def test_exact_names_ids_and_product_assignments():
    assert _actual() == SPEC


def test_stable_global_ids_01_to_48():
    assert all_function_ids() == tuple(f"{n:02d}" for n in range(1, 49))


def test_exact_agreed_distribution():
    assert catalog_summary() == {k.value: v for k, v in EXPECTED_DISTRIBUTION.items()}
    assert {p.value: len(f) for p, f in CATALOG.items()} == {
        "cardio-ecg": 8,
        "cardio-muscle": 8,
        "cardio-valves": 6,
        "cardio-coronary": 6,
        "cardio-echo": 7,
        "cardio-mri": 3,
        "cardio-ct": 4,
        "cardio-sounds-monitoring": 6,
    }
    assert sum(EXPECTED_DISTRIBUTION.values()) == 48


def test_48_unique_function_ids_and_names():
    ids = all_function_ids()
    names = [name for _, _, name in SPEC]
    assert len(ids) == 48 and len(set(ids)) == 48
    assert len(set(names)) == 48


def test_hrv_belongs_to_sounds_and_monitoring():
    sounds = CATALOG[ProductId.SOUNDS_MONITORING]
    assert any("Heart Rate Variability (HRV)" in f for f in sounds)
    assert not any("Heart Rate Variability" in f for f in CATALOG[ProductId.ECG])


def test_all_products_present():
    assert {p.value for p in ProductId} == {
        "cardio-ecg", "cardio-muscle", "cardio-valves", "cardio-coronary",
        "cardio-echo", "cardio-mri", "cardio-ct", "cardio-sounds-monitoring",
    }
