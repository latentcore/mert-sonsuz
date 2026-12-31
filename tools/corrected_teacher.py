# -*- coding: utf-8 -*-
"""Corrected teacher for the second run (training only): the Leela distribution tilted by the deep Stockfish lines stored in the Lichess data.

python tools/corrected_teacher.py --labels labels.npz --new labels_new.npz --out labels_blend.npz

pi'(a) is proportional to pi(a) * exp(lambda * (q(a) - q_best)) for the moves of the stored lines; when at least two lines are stored every
other move gets at most the factor of the worst listed one; a share epsilon moves to the best listed move. lambda 6 and epsilon 0.1 were chosen on
the first half of 10,000 validation positions and checked on the second half (RULES.md, second long run). Pool order as in training:
11 shards, the recovered "ek_" shard, then the 5 new shards. CPU only."""
import argparse
import os
import sys
import time

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

VERI = os.environ.get("VERI", os.path.join(BURA, "veri"))
DUZ = os.environ.get("VERI_ROK", os.path.join(BURA, "veri_rok"))
DUZ_YENI = os.environ.get("VERI_ROK16", os.path.join(BURA, "veri_rok16"))


def parts():
    """(folder with positions, folder with fixed targets) in the order the training script loads them."""
    kok = os.path.join(VERI, "train")
    P = [(os.path.join(kok, f"shard_{k:05d}"), os.path.join(DUZ, "train", f"shard_{k:05d}")) for k in range(11)]
    P += [(os.path.join(DUZ, "train", x),) * 2 for x in sorted(os.listdir(os.path.join(DUZ, "train"))) if x.startswith("ek_")]
    ilk = len(P)
    P += [(os.path.join(kok, f"shard_{k:05d}"), os.path.join(DUZ_YENI, "train", f"shard_{k:05d}")) for k in range(11, 16)]
    return P, ilk


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="teacher labels of the first 11 parts and ek_ (label_leela.py)")
    ap.add_argument("--new", required=True, help="teacher labels of parts 11-15 (label_leela.py --first 11 --parca 5)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=6.0)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--only", type=int, default=99, help="correct only the first N parts (for checking)")
    a = ap.parse_args()
    P, ilk = parts()
    boy = [np.load(os.path.join(src, "legal_offsets.npy"), mmap_mode="r").shape[0] - 1 for src, _ in P]
    bas = np.concatenate([[0], np.cumsum(boy)])
    n0 = int(bas[ilk])
    z1, z2 = np.load(a.labels), np.load(a.new)
    sira = np.concatenate([z1["sira"].astype(np.int64), z2["sira"].astype(np.int64) + n0])
    ti, tp = np.concatenate([z1["ti"], z2["ti"]]), np.concatenate([z1["tp"], z2["tp"]])
    assert len(np.unique(sira)) == len(sira) and sira.max() < bas[-1]
    o = np.argsort(sira, kind="stable")
    sira, ti, tp = sira[o], ti[o], tp[o]
    lam, eps = a.lam, a.eps
    print(f"pool {bas[-1]:,} positions, labels {len(sira):,} | lambda {lam} epsilon {eps}", flush=True)

    def fix(s):
        src, fixed = P[s]
        x0, x1 = np.searchsorted(sira, (bas[s], bas[s + 1]))
        if x0 == x1:
            return 0
        j = sira[x0:x1] - bas[s]
        off = np.load(os.path.join(src, "legal_offsets.npy")).astype(np.int64)
        leg = np.load(os.path.join(src, "legal_ids.npy"))
        pv = np.load(os.path.join(fixed, "pv_ids.npy")).astype(np.int32)[j]
        w = np.load(os.path.join(fixed, "pv_w.npy")).astype(np.float32)[j]
        w = np.where(pv >= 0, w, 0)
        T, pr = ti[x0:x1].astype(np.int64), tp[x0:x1].astype(np.float32)
        u = off[j + 1] - off[j]
        yer = off[j][:, None] + T
        ok = T < u[:, None]                                                     # padding when fewer than 16 legal moves
        who = np.where(ok, leg[np.minimum(yer, len(leg) - 1)].astype(np.int32), -9)
        wm = w.max(1, keepdims=True)
        q4 = np.where(w > 0, 0.03 * np.log(np.maximum(w, 1e-9) / np.maximum(wm, 1e-9)), 0.0)
        es = (who[:, :, None] == pv[:, None, :]) & (w > 0)[:, None, :]
        ql = (es * q4[:, None, :]).sum(2)
        lis, kac = es.any(2), (w > 0).sum(1)
        f = np.where(lis, ql, np.where((kac >= 2)[:, None], q4.min(1, keepdims=True), 0.0))
        x = np.where(ok, pr, 0) * np.exp(lam * f)
        x /= np.maximum(x.sum(1, keepdims=True), 1e-20)
        if eps:
            best = w.argmax(1)
            eni = es[np.arange(len(j)), :, best]                               # where the best line sits among the 16
            for r in np.flatnonzero(~eni.any(1) & (wm[:, 0] > 0)):            # not among the teacher's 16: put it last
                h = leg[off[j[r]]:off[j[r] + 1]]
                y = np.flatnonzero(h == pv[r, best[r]])
                if len(y) and y[0] < 128:
                    k = int(x[r].argmin())
                    T[r, k], x[r, k] = y[0], 0
                    x[r] /= x[r].sum()
                    eni[r, k] = True
            v = eni.any(1, keepdims=True)
            x = np.where(v, (1 - eps) * x + eps * eni, x)
        ti[x0:x1], tp[x0:x1] = T.astype(np.uint8), x.astype(np.float16)
        return int(x1 - x0)

    t = time.time()
    if lam or eps:
        for s in range(min(len(P), a.only)):
            print(f"   {os.path.basename(P[s][1])}: {fix(s):,} | {time.time() - t:.0f} s", flush=True)
    assert np.isfinite(tp).all()
    p = np.random.default_rng(7).permutation(len(sira))
    np.savez(a.out, ti=ti[p], tp=tp[p], sira=sira[p].astype(np.int32))
    print(f"RESULT: {len(sira):,} labels -> {a.out} | {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
