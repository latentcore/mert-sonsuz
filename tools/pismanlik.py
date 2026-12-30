# -*- coding: utf-8 -*-
"""«Seçtiğim hamle ne kadar kaybettirdi?» Bütün hamleleri puanlı val konumlarında, tek bakışla seçilen hamle.

python pismanlik.py etiket_val_d10.npz 9M mert_sonsuz_0_6:ckpt_0.6_300.pt mert_sonsuz_0_7:ckpt_0.7_300.pt

Ölçü: pişmanlık = en iyi hamlenin kazanma şansı − seçileninki (puan). Büyük hata: ≥20 puan.
Q başlığı olan sürümde seçim kuralı (politika + λ×Q ya da ilk k politika adayında Q) val'in İLK yarısında
seçilir, hepsi İKİNCİ yarıda raporlanır. Maçtan ucuz bir eleme ölçüsüdür; hüküm yine maçtır.
"""
import importlib
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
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
    print(f"{ad:44s} pişmanlık {o[0]:5.2f} | büyük hata %{o[1]:5.2f} | ≥10 puan %{o[2]:5.2f} | en iyiyle eşit %{o[3]:5.1f}", flush=True)


@torch.no_grad()
def bizim(tanim, P, M, L, Q, dev, yari):
    mod, ck = tanim.split(":")
    Mo = importlib.import_module(mod)
    model = Mo.MertSonsuz().to(dev).eval()
    model.load_state_dict(torch.load(os.path.join(BURA, ck), map_location=dev, weights_only=True)["model"])
    pol, qq = [], []
    maske = torch.from_numpy(Q >= 0)
    for i in range(0, len(P), 1000):
        p = torch.from_numpy(P[i:i + 1000].astype(np.int64)).to(dev)
        m = torch.from_numpy(M[i:i + 1000].astype(np.int64)).to(dev)
        lg = torch.from_numpy(L[i:i + 1000]).to(dev)
        mk = maske[i:i + 1000].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c = model(p, m, lg)
        pol.append(torch.log_softmax(c[0].float().masked_fill(~mk, -1e4), -1).cpu())
        if len(c) > 3:
            qq.append(torch.sigmoid(c[3].float()).masked_fill(~mk, -1.0).cpu())
    pol = torch.cat(pol).masked_fill(~maske, -1e9)
    ilk, son = slice(0, yari), slice(yari, None)
    yaz(f"{tanim} [politika]", olcu(Q, pol.argmax(1).numpy(), son))
    if not qq:
        return
    qq = torch.cat(qq)
    kurallar = {f"politika + {l}×Q": (pol + l * qq).argmax(1) for l in (1, 2, 4, 8, 16, 32)}
    sira = pol.topk(8, dim=1).indices
    for k in (3, 5, 8):
        kurallar[f"ilk {k} adayda en yüksek Q"] = sira[:, :k].gather(1, qq.gather(1, sira[:, :k]).argmax(1, keepdim=True))[:, 0]
    kurallar["yalnız Q"] = qq.argmax(1)
    en = min(kurallar, key=lambda a: olcu(Q, kurallar[a].numpy(), ilk)[0])
    yaz(f"{tanim} [{en}]", olcu(Q, kurallar[en].numpy(), son))
    lam = min((0, 1, 2, 4, 8, 16, 32, 64, 128, 256), key=lambda l: olcu(Q, (pol + l * qq).argmax(1).numpy(), ilk)[0])
    print(f"MAÇ-λ {tanim} {lam}", flush=True)


@torch.no_grad()
def dokuz(P, M, L, Q, dev, yari):
    import chess
    import rakip9m as R
    from etiket_hepsi import tahta
    from chessformer import board as TB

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
        b = tahta(P[n], M[n])
        fen = R.jetonla(b.fen())
        sira = [j for j in range(int((Q[n] >= 0).sum()))]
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
    print(f"{len(P):,} konum; rapor ikinci yarıda ({len(P) - yari:,})", flush=True)
    for t in sys.argv[2:]:
        if t == "9M":
            dokuz(P, M, L, Q, dev, yari)
        else:
            bizim(t, P, M, L, Q, dev, yari)


if __name__ == "__main__":
    main()
