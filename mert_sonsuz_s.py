# -*- coding: utf-8 -*-
"""The small network (2.98M parameters) as a module of its own, so that one process can hold both sizes:
MERT=mert_sonsuz KARSI=mert_sonsuz_s:small.pt python mac.py large.pt name"""
import importlib.util
import os

_eski = os.environ.get("MERT_SIZE")
os.environ["MERT_SIZE"] = "s"
_s = importlib.util.spec_from_file_location("mert_sonsuz_s_", os.path.join(os.path.dirname(os.path.abspath(__file__)), "mert_sonsuz.py"))
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
if _eski is None:
    del os.environ["MERT_SIZE"]
else:
    os.environ["MERT_SIZE"] = _eski
