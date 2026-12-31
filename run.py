# -*- coding: utf-8 -*-
"""The whole experiment in one command. Finished steps are skipped and an interrupted step continues, so the same command can be repeated.

  python run.py --net <Leela network file>                 full run: data, teacher labels, training, 800 games against DeepMind's 9M
  python run.py --net <Leela network file> --small         the same path in about 15 minutes, to check the installation (not a result)
  python run.py --net <Leela network file> --second        after the first run: the second run (5M new positions, corrected teacher, about 11 hours)

Before the first run: STOCKFISH (engine binary) and LICHESS_EVAL (lichess_db_eval.jsonl.zst) in the environment, and the network
file from https://lczero.org/play/networks/bestnets/ (BT3-768x15x24h-swa-2790000). See README.md.
"""
import argparse
import json
import os
import subprocess
import sys
import time

BURA = os.path.dirname(os.path.abspath(__file__))
yol = lambda *p: os.path.join(BURA, *p)


def adim(ad, bitti, *komut, **ortam):
    if bitti():
        print(f"[{time.strftime('%H:%M')}] {ad}: already done", flush=True)
        return
    print(f"[{time.strftime('%H:%M')}] {ad}", flush=True)
    subprocess.run([sys.executable, "-X", "utf8", "-u", *komut], cwd=BURA, check=True, env=dict(os.environ, **ortam))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True, help="Leela network file (.pb.gz)")
    ap.add_argument("--hours", type=float, default=9.85, help="training time")
    ap.add_argument("--small", action="store_true", help="check the installation")
    ap.add_argument("--second", action="store_true", help="then the second run (needs the full data)")
    a = ap.parse_args()
    if a.small and a.second:
        sys.exit("--second needs the full data; it has no --small path")
    eksik = [x for x in ("STOCKFISH", "LICHESS_EVAL") if not os.path.isfile(os.environ.get(x, ""))]
    if eksik or not os.path.isfile(a.net):
        sys.exit(f"missing: {', '.join(eksik + ([] if os.path.isfile(a.net) else ['--net file']))}")
    parca, sn, acilis = ("1", 60, 4) if a.small else ("11", round(a.hours * 3600), 200)
    ek = "_small" if a.small else ""
    etiket, ckpt = yol(f"labels{ek}.npz"), yol(f"mert{ek}.pt")
    adim("1/6 training data", lambda: os.path.isdir(yol("veri_rok", "val", "shard_00000")), "data.py", *(["--small"] if a.small else []))
    adim("2/6 purity check", lambda: False, "saflik.py", "mert_sonsuz")
    adim("3/6 teacher labels", lambda: os.path.isfile(etiket + ".done"), "label_leela.py", "--net", os.path.abspath(a.net), "--out", etiket, "--parca", parca)
    open(etiket + ".done", "w").close()
    adim("4/6 training", lambda: os.path.isfile(ckpt + ".done"), "mert_sonsuz.py", "--egit", "--butce", str(sn), "--ogretmen", etiket, "--parca", parca, "--ckpt", ckpt)
    open(ckpt + ".done", "w").close()
    adim("5/6 DeepMind's 9M weights", lambda: os.path.isdir(yol("rakip_9M", "indirilen", "9M", "6400000", "params")), "rakip9m.py", "--download")
    puan = []
    for tohum in ("7",) if a.small else ("7", "8"):
        ad = f"run{ek}_9m_openings{tohum}"
        adim(f"6/6 games against 9M, openings {tohum}", lambda: os.path.isfile(yol("maclar", ad + ".json")), "mac.py", ckpt, ad,
             MERT="mert_sonsuz", TOHUM=tohum, ACILIS=str(acilis))
        with open(yol("maclar", ad + ".json"), encoding="utf-8") as f:
            puan += json.load(f)["puanlar"]
    n, m = len(puan), sum(puan) / len(puan)
    h = 1.96 * (sum((x - m) ** 2 for x in puan) / n / n) ** 0.5
    print(f"\nMert-sonsuz against DeepMind's 9M: {100 * m:.2f}% ± {100 * h:.2f} over {n} games "
          f"({puan.count(1.0)} wins, {puan.count(0.5)} draws, {puan.count(0.0)} losses)" + ("  [installation check only]" if a.small else ""))
    if a.second:
        second(a, etiket, ckpt)


def second(a, etiket, ckpt):
    """The second run, as in RULES.md: the 5 parts the first run never saw, the corrected teacher, 31,156 s from the first run's weights."""
    yeni, karisim = yol("labels_new.npz"), yol("labels_blend.npz")
    ckpt2, ort_ = yol("mert2.pt"), yol("mert2_avg.pt")
    adim("second 1/6 targets of the new parts", lambda: os.path.isfile(yol("veri_rok16", "train", "shard_00015", "cevap.npy")),
         os.path.join("tools", "duzelt_paket.py"), "--parca", "16", VERI_ROK=yol("veri_rok16"))
    adim("second 2/6 teacher labels of the new parts", lambda: os.path.isfile(yeni + ".done"),
         "label_leela.py", "--net", os.path.abspath(a.net), "--out", yeni, "--first", "11", "--parca", "5")
    open(yeni + ".done", "w").close()
    adim("second 3/6 corrected teacher", lambda: os.path.isfile(karisim),
         os.path.join("tools", "corrected_teacher.py"), "--labels", etiket, "--new", yeni, "--out", karisim)
    adim("second 4/6 training", lambda: os.path.isfile(ckpt2 + ".done"), "mert_sonsuz.py", "--egit", "--butce", "31156", "--lr", "2e-3",
         "--ogretmen", karisim, "--yukle", ckpt, "--yeni", "--ckpt", ckpt2)
    open(ckpt2 + ".done", "w").close()
    adim("second 5/6 validation labels (Stockfish depth 10)", lambda: os.path.isfile(yol("etiket_val_d10.npz")),
         os.path.join("tools", "etiket_hepsi.py"), "val", "10000", "10", "etiket_val_d10.npz")
    adim("second 6/6 weight average with the first run", lambda: os.path.isfile(ort_),
         os.path.join("tools", "average.py"), ckpt2, ckpt, ort_)
    puan = []
    for tohum in ("7", "8"):
        ad = f"run2_9m_openings{tohum}"
        adim(f"games of the second model against 9M, openings {tohum}", lambda: os.path.isfile(yol("maclar", ad + ".json")),
             "mac.py", ort_, ad, MERT="mert_sonsuz", TOHUM=tohum, ACILIS="200")
        with open(yol("maclar", ad + ".json"), encoding="utf-8") as f:
            puan += json.load(f)["puanlar"]
    n, m = len(puan), sum(puan) / len(puan)
    h = 1.96 * (sum((x - m) ** 2 for x in puan) / n / n) ** 0.5
    print(f"\nSecond model against DeepMind's 9M: {100 * m:.2f}% ± {100 * h:.2f} over {n} games "
          f"({puan.count(1.0)} wins, {puan.count(0.5)} draws, {puan.count(0.0)} losses)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
