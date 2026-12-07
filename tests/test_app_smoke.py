"""Smoke test: run app.py end to end with a fake Streamlit (no browser needed).

For each sample dataset the app is executed twice, mimicking Streamlit:
  run 1: 'Train and compare models' is clicked, so models are trained;
  run 2: results are re-rendered from session state, a single-record
         prediction is submitted, and a batch CSV is scored.
The test fails if the script raises or calls st.error().
"""

import runpy
import sys
from pathlib import Path
from unittest import mock

import pytest

from tests import fake_streamlit

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"

SAMPLES = [
    "Diabetes progression (regression)",
    "Breast cancer diagnosis (binary classification)",
    "Wine cultivar (multiclass classification)",
    "Messy passenger data (data-quality demo)",
]
FILES = ["sample_regression.csv", "sample_classification.csv", "sample_multiclass.csv", "sample_messy.csv"]


def _modules(st):
    mods = {"streamlit": st}
    try:
        import plotly.express  # noqa: F401  (use the real library when installed)
    except ImportError:
        plotly = mock.MagicMock()
        mods.update({"plotly": plotly, "plotly.express": plotly.express, "plotly.graph_objects": plotly.graph_objects})
    return mods


def _run(st):
    # Swap only the stubbed entries in sys.modules. patch.dict would restore
    # the whole dictionary afterwards and unload numpy, which cannot be re-imported.
    stubs = _modules(st)
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        runpy.run_path(str(APP), run_name="__main__")
    except fake_streamlit.StopApp:
        return "stopped"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return "completed"


def test_landing_page_without_data():
    st = fake_streamlit.build()
    assert _run(st) == "stopped"
    assert st.errors == []


@pytest.mark.parametrize("sample,file", list(zip(SAMPLES, FILES)))
def test_full_workflow(sample, file):
    st = fake_streamlit.build({"source": "Use a sample dataset", "sample_choice": sample, "ml_train": True})
    assert _run(st) == "completed"
    assert st.errors == [], st.errors
    assert "automl" in st.session_state and "perm" in st.session_state

    # Second run: show stored results, submit a prediction, score a batch file.
    st.OVERRIDES.update({"ml_train": False, "form_submit": True,
                         "pred_batch": fake_streamlit.FakeUpload(ROOT / "data" / file)})
    st.metrics.clear()
    assert _run(st) == "completed"
    assert st.errors == [], st.errors
    labels = [m[0] for m in st.metrics]
    assert "Selected model" in labels
    assert any(l.startswith("Predicted ") for l in labels)


def test_switching_dataset_clears_old_model():
    st = fake_streamlit.build({"source": "Use a sample dataset", "sample_choice": SAMPLES[0], "ml_train": True})
    _run(st)
    assert st.session_state["automl"].target == "target"
    st.OVERRIDES.update({"sample_choice": SAMPLES[1], "ml_train": False})
    _run(st)
    assert "automl" not in st.session_state  # stale results from the previous dataset are gone
