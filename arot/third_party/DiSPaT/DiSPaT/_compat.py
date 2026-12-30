"""Compatibility shims applied before importing vLLM.

vLLM 0.5.4 pulls in outlines 0.0.46, which imports `pyairports` at module load
time. Some package indices only serve a broken `pyairports==0.0.1` that installs
but cannot be imported. Since DiSPaT never uses outlines' airport types, we inject
a minimal stand-in module so the outlines import chain succeeds.

Import this module before `vllm`:
    import _compat  # noqa: F401
    from vllm import LLM
"""
import sys
import importlib.util


def _ensure_pyairports():
    try:
        spec = importlib.util.find_spec("pyairports.airports")
    except ModuleNotFoundError:
        spec = None
    if spec is not None:
        try:
            import pyairports.airports  # noqa: F401
            return
        except Exception:
            pass

    import types

    pkg = types.ModuleType("pyairports")
    pkg.__path__ = []
    airports = types.ModuleType("pyairports.airports")
    # outlines reads index [3] (IATA code) of each record; one entry is enough.
    airports.AIRPORT_LIST = [
        ["Anaa", "Anaa", "French Polynesia", "AAA", "NTGA",
         "-17.05", "-145.41", "7", "-10", "U", "Pacific/Tahiti",
         "airport", "OurAirports"],
    ]
    pkg.airports = airports
    sys.modules["pyairports"] = pkg
    sys.modules["pyairports.airports"] = airports


_ensure_pyairports()
