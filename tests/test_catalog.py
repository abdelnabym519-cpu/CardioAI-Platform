from cardioai.domain.catalog import (
    CATALOG,
    EXPECTED_DISTRIBUTION,
    ProductId,
    all_function_ids,
    catalog_summary,
)


def test_exact_agreed_distribution():
    """Agreed Phase 00 distribution: ECG 8, Muscle 8, Valves 6, Coronary 6,
    Echo 7, MRI 3, CT 4, Sounds & Monitoring 6 (total 48)."""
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


def test_48_unique_function_ids():
    ids = all_function_ids()
    assert len(ids) == 48 and len(set(ids)) == 48


def test_all_products_present():
    assert {p.value for p in ProductId} == {
        "cardio-ecg",
        "cardio-muscle",
        "cardio-valves",
        "cardio-coronary",
        "cardio-echo",
        "cardio-mri",
        "cardio-ct",
        "cardio-sounds-monitoring",
    }
