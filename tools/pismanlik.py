# -*- coding: utf-8 -*-
"""Regret: on positions where Stockfish has scored every legal move (etiket_hepsi.py), how much win probability
does the move chosen in one forward pass lose against the best move?

python tools/pismanlik.py etiket_val_d10.npz 9M mert_sonsuz:mert.pt [module:ckpt ...]

Reported on the second half of the file. Regret = best move's win probability - chosen move's (points);
a big error is 20 points or more. A cheap screen before matches; the verdict is still the match.
"""
import importlib
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

BURA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BURA)


def yukle(yol):
    z = np.load(os.path.join(BURA, yol))
    P, M, leg, q, ofs = z["pieces"], z["meta"], z["legal"], z["q"].astype(np.float32), z["ofs"]
    n, uz = len(P), np.diff(ofs)
    K = int(uz.max())
    L = np.zeros((n, K), np.int64)
    Q = np.full((n, K), -1.0, np.float32)
    for i in range(n):
        L[i, :uz[i]] = leg[ofs[i]:ofs[i + 1]]
        Q[i, :uz[i]] = q[ofs[i]:ofs[i + 1]]
    return P, M, L, Q


def olcu(Q, sec, dilim):
    maske = Q >= 0
    enb = np.where(maske, Q, -1.0).max(1)
    r = (enb - Q[np.arange(len(Q)), sec])[dilim]
    return 100 * r.mean(), 100 * (r >= 0.2).mean(), 100 * (r >= 0.1).mean(), 100 * (r <= 0.005).mean()


def yaz(ad, o):
    print(f"{ad:44s} regret {o[0]:5.2f} | big errors {o[1]:5.2f}% | >=10 points {o[2]:5.2f}% | equal to best {o[3]:5.1f}%", flush=True)


@torch.no_grad()
def bizim(tanim, P, M, L, Q, dev, yari):
    mod, ck = tanim.split(":", 1)
    Mo = importlib.import_module(mod)
    model = Mo.MertSonsuz().to(dev).eval()
    model.load_state_dict(torch.load(os.path.join(BURA, ck), map_location=dev, weights_only=True)["model"])
    maske = torch.from_numpy(Q >= 0)
    sec = []
    for i in range(0, len(P), 1000):
        p = torch.from_numpy(P[i:i + 1000].astype(np.int64)).to(dev)
        m = torch.from_numpy(M[i:i + 1000].astype(np.int64)).to(dev)
        lg = torch.from_numpy(L[i:i + 1000]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pol = model(p, m, lg)[0]
        sec.append(pol.float().masked_fill(~maske[i:i + 1000].to(dev), -1e9).argmax(1).cpu())
    yaz(tanim, olcu(Q, torch.cat(sec).numpy(), slice(yari, None)))


@torch.no_grad()
def dokuz(P, M, L, Q, dev, yari):
    import rakip9m as R
    import tahta as TB
    from etiket_hepsi import tahta

    model = R.Dokuz().to(dev)
    orta = (torch.arange(128, device=dev) + 0.5) / 128
    sec = np.zeros(len(P), np.int64)
    satir, sahip = [], []

    def bosalt():
        g = torch.tensor(satir, device=dev)
        v = torch.cat([model.forward(g[i:i + 2048]).float().softmax(-1) @ orta for i in range(0, len(g), 2048)]).cpu().numpy()
        bas = 0
        for n, sira in sahip:
            sec[n] = sira[int(v[bas:bas + len(sira)].argmax())]
            bas += len(sira)
        satir.clear()
        sahip.clear()

    for n in range(len(P)):
        fen = R.jetonla(tahta(P[n], M[n]).fen())
        sira = list(range(int((Q[n] >= 0).sum())))
        satir.extend([0] + fen + [R.HAMLE[TB.ID_TO_MOVE[int(L[n, j])]]] for j in sira)
        sahip.append((n, sira))
        if len(satir) >= 8192:
            bosalt()
    if satir:
        bosalt()
    yaz("DeepMind 9M", olcu(Q, sec, slice(yari, None)))


def main():
    dev = torch.device("cuda")
    P, M, L, Q = yukle(sys.argv[1])
    yari = len(P) // 2
    print(f"{len(P):,} positions; reported on the second half ({len(P) - yari:,})", flush=True)
    for t in sys.argv[2:]:
        if t == "9M":
            dokuz(P, M, L, Q, dev, yari)
        else:
            bizim(t, P, M, L, Q, dev, yari)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
