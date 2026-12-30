# -*- coding: utf-8 -*-
"""One command for the training data: pack the Lichess evaluation file, then fix the castling targets.

  LICHESS_EVAL=<lichess_db_eval.jsonl.zst> python data.py            full set (16M train, 100K val, 100K test)
  LICHESS_EVAL=<...>                      python data.py --small    1M train positions, to check the pipeline
"""
import argparse
import os
import subprocess
import sys

BURA = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=BURA, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    size = ["--egitim", "1000000"] if a.small else []
    run(os.path.join("tools", "paketle.py"), "--isci", str(a.workers), *size)
    run(os.path.join("tools", "duzelt_paket.py"), "--parca", "1" if a.small else "11", "--isci", str(a.workers))
