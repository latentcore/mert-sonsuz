# -*- coding: utf-8 -*-
"""Teacher labels for training: the first 16 moves of a Leela Chess Zero policy network for every training position.

  python label_leela.py --net BT3-768x15x24h-swa-2790000.pb.gz                 labels.npz, about 100 minutes on an RTX 4060 Laptop
  python label_leela.py --net <file> --check 64                                compare with an existing labels.npz (CPU, seconds)
  python label_leela.py --net <file> --first 11 --parca 5 --out labels_new.npz  the parts the second run adds

Get the network from https://lczero.org/play/networks/bestnets/ yourself. We found no licence statement for the network files, so the
network is neither in this repository nor downloaded by it. It only labels training positions; it is never used during a game.
An interrupted run continues from the labels already written.

Licence of this file: GPL-3.0-or-later, because the reader and the network follow lc0's net.proto and converter.cc. It is a separate
program: it imports nothing from this repository and nothing imports it. It reads the packed positions and writes labels.npz, plain data.
"""
# SPDX-License-Identifier: GPL-3.0-or-later
import argparse
import gzip
import os
import struct
import sys
import time

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.abspath(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

VERI = os.environ.get("VERI", os.path.join(BURA, "veri"))             # packed positions (data.py)
DUZ = os.environ.get("VERI_ROK", os.path.join(BURA, "veri_rok"))
PAD = 128


# ------------------------------------------------------------------ positions, in the order the training script loads them
def hamleler():
    """Move ids of the packed data: every ordered pair of squares, then the promotions."""
    ad = lambda k: "abcdefgh"[k & 7] + str((k >> 3) + 1)
    L = [ad(a) + ad(b) for a in range(64) for b in range(64) if a != b]
    for f in range(8):
        for y in (-1, 0, 1):
            if 0 <= f + y < 8:
                for t in "qrbn":
                    L += [ad(48 + f) + ad(56 + f + y) + t, ad(8 + f) + ad(f + y) + t]
    return L


class Havuz:
    def __init__(self, dev, parca, ilk=0):
        kok = os.path.join(VERI, "train")
        L = [os.path.join(kok, x) for x in sorted(os.listdir(kok)) if x.startswith("shard_")][ilk:ilk + parca]
        if ilk == 0:                                          # recovered castling positions belong to the first pool
            kok = os.path.join(DUZ, "train")
            L += [os.path.join(kok, x) for x in sorted(os.listdir(kok)) if x.startswith("ek_")]
        oku = lambda ad, tip: np.concatenate([np.load(os.path.join(s, ad + ".npy")).astype(tip) for s in L])
        self.P, self.M = (torch.from_numpy(oku(ad, np.int8)).to(dev) for ad in ("pieces", "meta"))
        self.leg = torch.from_numpy(oku("legal_ids", np.int16)).to(dev)
        uz = np.concatenate([np.diff(np.load(os.path.join(s, "legal_offsets.npy"))) for s in L])
        self.off = torch.from_numpy(np.concatenate(([0], np.cumsum(uz, dtype=np.int64)))).to(dev)
        self.n, self.sira = len(self.P), torch.arange(PAD, device=dev)

    def parti(self, idx):
        """(pieces, meta, legal move ids, mask)"""
        bas = self.off[idx]
        maske = self.sira < (self.off[idx + 1] - bas)[:, None]
        return self.P[idx].long(), self.M[idx].long(), self.leg[(bas[:, None] + self.sira).clamp(max=len(self.leg) - 1)].long() * maske, maske


# ------------------------------------------------------------------ network file (protobuf), only the fields used here
_K = "Layer"
SEMA = {                    # message → {field number: (name, message type or None, repeated)}
    "Net": {4: ("format", "Format", 0), 10: ("weights", "Weights", 0)},
    "Format": {2: ("network_format", "NetworkFormat", 0)},
    "NetworkFormat": {7: ("default_activation", None, 0), 8: ("smolgen_activation", None, 0), 9: ("ffn_activation", None, 0)},
    "Weights": {25: ("emb_w", _K, 0), 26: ("emb_b", _K, 0), 27: ("encoder", "EncoderLayer", 1), 28: ("headcount", None, 0), 33: ("mult_gate", _K, 0),
                34: ("add_gate", _K, 0), 35: ("smolgen_w", _K, 0), 37: ("pre_w", _K, 0), 38: ("pre_b", _K, 0), 39: ("emb_ln_g", _K, 0),
                40: ("emb_ln_b", _K, 0), 41: ("emb_ffn", "FFN", 0), 42: ("emb_ffn_ln_g", _K, 0), 43: ("emb_ffn_ln_b", _K, 0),
                45: ("policy_heads", "PolicyHeads", 0)},
    "Layer": {1: ("min_val", None, 0), 2: ("max_val", None, 0), 3: ("params", None, 0), 4: ("encoding", None, 0)},
    "EncoderLayer": {1: ("mha", "MHA", 0), 2: ("ln1_g", _K, 0), 3: ("ln1_b", _K, 0), 4: ("ffn", "FFN", 0), 5: ("ln2_g", _K, 0), 6: ("ln2_b", _K, 0)},
    "MHA": {1: ("q_w", _K, 0), 2: ("q_b", _K, 0), 3: ("k_w", _K, 0), 4: ("k_b", _K, 0), 5: ("v_w", _K, 0), 6: ("v_b", _K, 0), 7: ("o_w", _K, 0),
            8: ("o_b", _K, 0), 9: ("smolgen", "Smolgen", 0)},
    "Smolgen": {1: ("compress", _K, 0), 2: ("d1_w", _K, 0), 3: ("d1_b", _K, 0), 4: ("ln1_g", _K, 0), 5: ("ln1_b", _K, 0), 6: ("d2_w", _K, 0),
                7: ("d2_b", _K, 0), 8: ("ln2_g", _K, 0), 9: ("ln2_b", _K, 0)},
    "FFN": {1: ("d1_w", _K, 0), 2: ("d1_b", _K, 0), 3: ("d2_w", _K, 0), 4: ("d2_b", _K, 0)},
    "PolicyHeads": {1: ("pol_w", _K, 0), 2: ("pol_b", _K, 0), 3: ("vanilla", "PolicyHead", 0)},
    "PolicyHead": {1: ("pol_w", _K, 0), 2: ("pol_b", _K, 0), 3: ("q_w", _K, 0), 4: ("q_b", _K, 0), 5: ("k_w", _K, 0), 6: ("k_b", _K, 0),
                   7: ("promo_w", _K, 0)},
}


def varint(b, i):
    v = k = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 127) << k
        k += 7
        if c < 128:
            return v, i


def coz(b, ad):
    """Decode one protobuf message into a dict."""
    i, o = 0, {}
    while i < len(b):
        a, i = varint(b, i)
        no, tip = a >> 3, a & 7
        if tip == 0:
            v, i = varint(b, i)
        elif tip == 5:
            v = struct.unpack("<f", b[i:i + 4])[0]
            i += 4
        elif tip == 1:
            v = b[i:i + 8]
            i += 8
        else:
            u, i = varint(b, i)
            v = b[i:i + u]
            i += u
        if no in SEMA[ad]:
            isim, tur, cok = SEMA[ad][no]
            v = coz(v, tur) if tur else v
            if cok:
                o.setdefault(isim, []).append(v)
            else:
                o[isim] = v
    return o


def dizi(k):
    """Layer → float32 array. Encoding 1: 16-bit linear between min and max; 2: float16."""
    if k.get("encoding", 1) == 1:
        return k["min_val"] + np.frombuffer(k["params"], "<u2").astype(np.float32) / 65535.0 * (k["max_val"] - k["min_val"])
    assert k["encoding"] == 2, k["encoding"]
    return np.frombuffer(k["params"], "<f2").astype(np.float32)


# ------------------------------------------------------------------ the network (policy path only)
class Leela:
    def __init__(self, yol, dev, dt):
        with gzip.open(yol) as f:
            net = coz(memoryview(f.read()), "Net")
        bicim, w = net["format"]["network_format"], net["weights"]
        self.dev, self.dt = dev, dt
        t = lambda k: torch.from_numpy(np.array(dizi(k), np.float32)).to(dev, dt)

        def lin(o, a):                                        # (weight [out, in], bias)
            b = t(o[a + "_b"])
            return t(o[a + "_w"]).view(len(b), -1), b

        ln = lambda o, a: (t(o[a + "_g"]), t(o[a + "_b"]))
        ffn = lambda f: (lin(f, "d1"), lin(f, "d2"))
        self.H = w["headcount"]
        self.on, self.emb, self.emb_ln = lin(w, "pre"), lin(w, "emb"), ln(w, "emb_ln")
        self.D = len(self.emb[1])
        kapi = lambda a: t(w[a]).view(self.D, 64).T if a in w and len(w[a]["params"]) else None
        self.carp, self.ek = kapi("mult_gate"), kapi("add_gate")
        self.effn, self.effn_ln = ffn(w["emb_ffn"]), ln(w, "emb_ffn_ln")
        self.smol = t(w["smolgen_w"]).view(4096, -1)
        self.K = []
        for e in w["encoder"]:
            m, s = e["mha"], e["mha"]["smolgen"]
            self.K.append(dict(q=lin(m, "q"), k=lin(m, "k"), v=lin(m, "v"), o=lin(m, "o"), sc=t(s["compress"]).view(-1, self.D), s1=lin(s, "d1"),
                               n1=ln(s, "ln1"), s2=lin(s, "d2"), n2=ln(s, "ln2"), l1=ln(e, "ln1"), l2=ln(e, "ln2"), f=ffn(e["ffn"])))
        self.alfa = (2.0 * len(self.K)) ** -0.25
        ph = w["policy_heads"]
        h = ph["vanilla"]
        self.pe = lin(h if "pol_b" in h else ph, "pol")
        self.pq, self.pk, self.pp = lin(h, "q"), lin(h, "k"), t(h["promo_w"]).view(4, -1)
        a = {0: F.mish if bicim.get("default_activation") == 1 else F.relu, 1: F.mish, 2: F.relu, 3: lambda x: x, 7: F.silu}
        self.akt, self.sakt, self.fakt = a[0], a[bicim.get("smolgen_activation", 0)], a[bicim.get("ffn_activation", 0)]

    @staticmethod
    def ln(x, g):
        return F.layer_norm(x, (x.shape[-1],), g[0], g[1], 1e-3)

    def ffn(self, x, f):
        return x + self.alfa * F.linear(self.fakt(F.linear(x, *f[0])), *f[1])

    @torch.no_grad()
    def politika(self, x):
        """x: (B,64,112) → (B,64,64) from × to and (B,8,8,3) promotions (queen, rook, bishop; a knight is the plain move)."""
        B, x = len(x), x.to(self.dt)
        p = F.linear(x[:, :, :12].reshape(B, 768), *self.on).view(B, 64, -1)
        x = self.ln(self.akt(F.linear(torch.cat((x, p), -1), *self.emb)), self.emb_ln)
        if self.carp is not None:
            x = x * self.carp
        if self.ek is not None:
            x = x + self.ek
        x = self.ln(self.ffn(x, self.effn), self.effn_ln)
        for k in self.K:
            s = F.linear(x, k["sc"]).reshape(B, -1)
            s = self.ln(self.sakt(F.linear(s, *k["s1"])), k["n1"])
            s = self.ln(self.sakt(F.linear(s, *k["s2"])), k["n2"]).view(B, self.H, -1)
            s = F.linear(s, self.smol).view(B, self.H, 64, 64)
            q, a, v = (F.linear(x, *k[c]).view(B, 64, self.H, -1).transpose(1, 2) for c in "qkv")
            y = F.scaled_dot_product_attention(q, a, v, attn_mask=s).transpose(1, 2).reshape(B, 64, -1)
            x = self.ln(x + self.alfa * F.linear(y, *k["o"]), k["l1"])
            x = self.ln(self.ffn(x, k["f"]), k["l2"])
        x = self.akt(F.linear(x, *self.pe))
        q, a = F.linear(x, *self.pq), F.linear(x, *self.pk)
        d = (q @ a.transpose(1, 2)).float() / q.shape[-1] ** 0.5
        t = F.linear(a[:, 56:], self.pp).float()                         # (B, to-file, 4)
        return d, d[:, 48:56, 56:, None] + (t[..., :3] + t[..., 3:])[:, None]


def girdi(P, Me):
    """Our encoding (side to move is white, a1 = 0) → 112 planes. No history: the position is repeated, as lc0 does from a FEN."""
    B = len(P)
    x = torch.zeros(B, 64, 112, device=P.device)
    tas = F.one_hot(P.long(), 13)[..., 1:].float()                      # P N B R Q K p n b r q k
    onceki = tas.clone()                                                # en passant: one move earlier the pawn stood on its first square
    g = Me[:, 5].long()
    i = torch.nonzero(g > 0)[:, 0]
    if len(i):
        s = g[i] - 1
        onceki[i, 32 + s, 6] = 0
        onceki[i, 48 + s, 6] = 1
    x[:, :, :12] = tas
    for h in range(1, 8):
        x[:, :, 13 * h:13 * h + 12] = onceki
    for d, k in ((104, 2), (105, 1), (106, 4), (107, 3)):               # our and their queen-side, king-side castling rights
        x[:, :, d] = Me[:, k, None].float()
    x[:, :, 111] = 1
    return x


def tablo():
    """Move id → (from, to, promotion): 0 plain or knight, 1 queen, 2 rook, 3 bishop."""
    k = lambda s: "abcdefgh".index(s[0]) + 8 * int(s[1]) - 8
    return torch.tensor([(k(u[:2]), k(u[2:4]), {"": 0, "n": 0, "q": 1, "r": 2, "b": 3}[u[4:]]) for u in hamleler()], dtype=torch.long)


def logit(ag, P, Me, L, maske, T):
    d, t = ag.politika(girdi(P, Me))
    B = len(P)
    f, v, c = T[L].unbind(-1)
    sah = (P.long().gather(1, f) == 6) & (f == 4)                       # castling is written king takes rook (e1h1)
    v = torch.where(sah & (v == 6), 7, torch.where(sah & (v == 2), 0, v))
    duz = d.view(B, -1).gather(1, f * 64 + v)
    ter = t.reshape(B, -1).gather(1, ((f - 48).clamp(0, 7) * 24 + (v - 56).clamp(0, 7) * 3 + (c - 1).clamp(min=0)))
    return torch.where(c > 0, ter, duz).masked_fill(~maske, -1e9)


@torch.no_grad()
def ilk16(ag, veri, idx, T):
    q = veri.parti(idx)
    c = torch.softmax(logit(ag, q[0], q[1], q[2], q[3], T), -1).topk(16, 1)
    return c.indices.to(torch.uint8), (c.values / c.values.sum(-1, keepdim=True)).half()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True, help="Leela network file (.pb.gz)")
    ap.add_argument("--out", default=os.path.join(BURA, "labels.npz"))
    ap.add_argument("--parca", type=int, default=11, help="1M-position shards, as in training")
    ap.add_argument("--first", type=int, default=0, help="first shard (11 for the new part of the second run)")
    ap.add_argument("--check", type=int, default=0, help="compare this many positions with --out, on the CPU")
    a = ap.parse_args()
    if a.check:
        torch.set_num_threads(4)
        dev = torch.device("cpu")
        ag, T, veri = Leela(a.net, dev, torch.float32), tablo(), Havuz(dev, 1)
        z = np.load(a.out)
        r = torch.arange(0, a.check) * (1_000_000 // a.check)
        yer = {int(k): i for i, k in enumerate(z["sira"]) if int(k) < 1_000_000 and int(k) % (1_000_000 // a.check) == 0}
        ti, tp = ilk16(ag, veri, r, T)
        A, B = torch.zeros(a.check, 128), torch.zeros(a.check, 128)
        j = [yer[int(k)] for k in r]
        A.scatter_(1, ti.long(), tp.float())
        B.scatter_(1, torch.from_numpy(z["ti"][j]).long(), torch.from_numpy(z["tp"][j]).float())
        print(f"{a.check} positions: same first move {100 * float((A.argmax(1) == B.argmax(1)).float().mean()):.1f}% | "
              f"mean total probability difference {float((A - B).abs().sum(1).mean()):.4f} (float32 on the CPU against stored float16 labels)")
        return
    dev = torch.device("cuda")
    ag, T = Leela(a.net, dev, torch.float16), tablo().to(dev)
    ag.politika = torch.compile(ag.politika, dynamic=False)
    veri = Havuz(dev, a.parca, a.first)
    B, n, I, V, m = 256, veri.n - veri.n % 256, [], [], 0
    if os.path.isfile(a.out):
        with np.load(a.out) as z:
            m = len(z["ti"])
            I, V = [torch.from_numpy(np.array(z["ti"]))], [torch.from_numpy(np.array(z["tp"]))]
        print(f"continuing from {m:,}", flush=True)

    def yaz():
        ti, tp = torch.cat(I).numpy(), torch.cat(V).numpy()
        assert np.isfinite(tp).all()
        np.savez(a.out + ".yeni.npz", ti=ti, tp=tp, sira=np.arange(len(ti), dtype=np.int32))
        os.replace(a.out + ".yeni.npz", a.out)

    t = time.time()
    for i in range(m, n, B):
        ti, tp = ilk16(ag, veri, torch.arange(i, i + B, device=dev), T)
        I.append(ti.cpu())
        V.append(tp.cpu())
        if (i // B) % 200 == 0:
            print(f"{i + B:,}/{n:,} | {(i + B - m) / (time.time() - t):,.0f} positions/s", flush=True)
        if (i // B) % 1000 == 999:
            yaz()
    yaz()
    print(f"RESULT: {n:,} positions labelled in {time.time() - t:.0f} s → {a.out}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
