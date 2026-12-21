from cardioai.domain.catalog import CATALOG, ProductId, all_function_ids, catalog_summary


def test_eight_products_six_functions_each():
    assert len(CATALOG) == 8
    assert set(catalog_summary().values()) == {6}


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
