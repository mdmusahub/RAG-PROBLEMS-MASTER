import pandas as pd

from pages.drift_monitor import _resolve_active_datasets


def test_resolve_active_datasets_prefers_session_state_over_bundled_data():
    bundled_ref = pd.DataFrame({"query": ["a"], "category": ["x"], "value": [1.0]})
    bundled_cur = pd.DataFrame({"query": ["b"], "category": ["y"], "value": [2.0]})
    session_state = {
        "drift_reference_df": pd.DataFrame({"query": ["u"], "category": ["z"], "value": [9.0]}),
        "drift_current_df": pd.DataFrame({"query": ["v"], "category": ["w"], "value": [8.0]}),
    }

    reference_df, current_df = _resolve_active_datasets(session_state, bundled_ref, bundled_cur)

    assert reference_df.iloc[0]["value"] == 9.0
    assert current_df.iloc[0]["value"] == 8.0


def test_resolve_active_datasets_falls_back_to_bundled_data_when_missing():
    bundled_ref = pd.DataFrame({"query": ["a"], "category": ["x"], "value": [1.0]})
    bundled_cur = pd.DataFrame({"query": ["b"], "category": ["y"], "value": [2.0]})

    reference_df, current_df = _resolve_active_datasets({}, bundled_ref, bundled_cur)

    assert reference_df.equals(bundled_ref)
    assert current_df.equals(bundled_cur)
