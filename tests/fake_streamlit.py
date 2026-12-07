"""A minimal stand-in for Streamlit used by the smoke test.

It lets app.py run top to bottom as a normal Python script, with no
browser and no Streamlit server. Widgets return their default value
unless a value is provided in OVERRIDES (keyed by the widget's `key`).
Every st.error call is recorded so the test can assert that none occurred.
"""

from __future__ import annotations

import types


class StopApp(Exception):
    """Raised by st.stop()."""


class SessionState(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as exc:
            raise AttributeError(k) from exc

    def __setattr__(self, k, v):
        self[k] = v


class _Ctx:
    """Context manager returned by tabs/columns/expander/form/sidebar."""

    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


class _Handle:
    def __getattr__(self, name):
        return lambda *a, **k: self


def build(overrides: dict | None = None) -> types.ModuleType:
    st = types.ModuleType("streamlit")
    st.__version__ = "1.53.0"
    st.OVERRIDES = dict(overrides or {})
    st.session_state = SessionState()
    st.errors, st.warnings, st.metrics = [], [], []
    st.StopApp = StopApp

    def _noop(*a, **k):
        return None

    for name in ["set_page_config", "title", "caption", "header", "subheader", "markdown", "info",
                 "success", "toast", "divider", "text_area", "json", "dataframe", "plotly_chart", "write"]:
        setattr(st, name, _noop)

    st.error = lambda msg, *a, **k: st.errors.append(str(msg))
    st.warning = lambda msg, *a, **k: st.warnings.append(str(msg))
    st.metric = lambda label, value, *a, **k: st.metrics.append((label, value))
    st.download_button = lambda *a, **k: False
    st.progress = lambda *a, **k: _Handle()
    st.empty = lambda *a, **k: _Handle()
    st.stop = lambda: (_ for _ in ()).throw(StopApp())

    def _pick(key, default):
        return st.OVERRIDES.get(key, default)

    st.radio = lambda label, options, index=0, key=None, **k: _pick(key, list(options)[index])
    st.selectbox = lambda label, options, index=0, key=None, **k: _pick(key, list(options)[index] if len(options) else None)
    st.multiselect = lambda label, options, default=None, key=None, **k: _pick(key, list(default or []))
    st.slider = lambda label, min_value=None, max_value=None, value=None, step=None, key=None, **k: _pick(key, value)
    st.number_input = lambda label, min_value=None, max_value=None, value=None, key=None, **k: _pick(key, value)
    st.checkbox = lambda label, value=False, key=None, **k: _pick(key, value)
    st.toggle = st.checkbox
    st.button = lambda label, key=None, **k: _pick(key, False)
    st.form_submit_button = lambda label, **k: _pick("form_submit", False)
    st.file_uploader = lambda label, type=None, key=None, **k: _pick(key, None)

    ctx = lambda *a, **k: _Ctx(st)
    st.expander = st.form = st.container = st.spinner = ctx
    st.sidebar = _Ctx(st)
    st.tabs = lambda labels, **k: [_Ctx(st) for _ in labels]
    st.columns = lambda spec, **k: [_Ctx(st) for _ in range(spec if isinstance(spec, int) else len(spec))]

    def cache_data(func=None, **kwargs):
        return func if func is not None else (lambda f: f)

    st.cache_data = cache_data
    return st


class FakeUpload:
    def __init__(self, path):
        self.name = str(path).split("/")[-1]
        with open(path, "rb") as fh:
            self._data = fh.read()

    def getvalue(self):
        return self._data
