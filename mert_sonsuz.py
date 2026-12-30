# -*- coding: utf-8 -*-
"""Mert∞ 0.38: a searchless chess network that picks its move in one forward pass. 2,979,516 parameters.

  64 square tokens · ray transmittance · Geometric Attention Bias · piece-relative geometry · from x to policy

  python mert_sonsuz.py --egit                 train with the recipe behind the results (28 min)
  python mert_sonsuz.py --egit --butce 300     a 5-minute run
  python mert_sonsuz.py --sina                 data and mirroring self-check (CPU)
  python mert_sonsuz.py --hiz                  100-step speed check

Identifiers are Turkish: egit train, butce time budget (s), hamle move, deger value, parti batch,
tahta board, sina test, faz game phase, Veri data, Kayip loss, Katman layer.
"""
import argparse
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURA)

import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import tahta as TB  # noqa: E402
from tahta import META_CARDINALITIES  # noqa: E402

try:                        # torch.compile on Windows: triton-windows ships a C compiler it does not find by itself
    import triton

    _tcc = os.path.join(os.path.dirname(triton.__file__), "runtime", "tcc", "tcc.exe")
    if os.path.isfile(_tcc):
        os.environ.setdefault("CC", _tcc)
except ImportError:
    pass

VERI = os.environ.get("VERI", os.path.join(BURA, "veri"))             # packed positions
DUZ = os.environ.get("VERI_ROK", os.path.join(BURA, "veri_rok"))      # targets with the castling fix
STOCKFISH = os.environ.get("STOCKFISH", "stockfish")
CKPT = os.path.join(BURA, "mert.pt")

V = TB.VOCAB_SIZE
PAD = 128                   # legal moves per position (at most 118 seen in the data)
D, H, L, FF = 192, 6, 8, 320
G1, G2, GS = 8, 32, 32      # Geometric Attention Bias: 8 numbers per square → 32 → 32 templates per head
DA = 0.2                    # value loss weight
AG, AC = 0.4, 0.2           # auxiliary losses (future board, opponent's reply)


# ------------------------------------------------------------------ geometry
def yol_matrisi():
    """P[k, i*64+j] = 1 when square k lies strictly between squares i and j."""
    P = torch.zeros(64, 64 * 64)
    for i in range(64):
        for j in range(64):
            for k in chess.SquareSet(chess.between(i, j)):
                P[k, i * 64 + j] = 1.0
    return P


def goreli_indeks():
    r, f = torch.arange(64) // 8, torch.arange(64) % 8
    return (r[None, :] - r[:, None] + 7) * 15 + (f[None, :] - f[:, None] + 7)


def hamle_tablolari():
    """(from*64+to, from*5+promotion, file-mirrored move id) for every move id."""
    ft = torch.from_numpy(TB.MOVE_FROM_SQ * 64 + TB.MOVE_TO_SQ).long()
    pr = torch.from_numpy(TB.MOVE_FROM_SQ * 5 + TB.MOVE_PROMO).long()
    yansi = []
    for u in TB.MOVE_VOCAB:
        m = chess.Move.from_uci(u)
        yansi.append(TB.MOVE_TO_ID[chess.Move(m.from_square ^ 7, m.to_square ^ 7, promotion=m.promotion).uci()])
    return ft, pr, torch.tensor(yansi, dtype=torch.long)


def build_hl_gauss_table(bins=128, sigma_ratio=0.75, levels=1024):
    """HL-Gauss targets (arXiv 2403.03950) for every stored win-probability level: [levels, bins]."""
    p = np.arange(levels, dtype=np.float64) / (levels - 1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    z = (edges[None, :] - p[:, None]) / (sigma_ratio / bins * math.sqrt(2.0))
    mass = np.diff(0.5 * (1.0 + np.vectorize(math.erf)(z)), axis=1)
    return torch.from_numpy((mass / mass.sum(1, keepdims=True)).astype(np.float32))


# ------------------------------------------------------------------ model
class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        # keep the input dtype: no large float32 intermediate
        olcek = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6).to(x.dtype)
        return x * olcek * self.g.to(x.dtype)


class Katman(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.f1 = nn.Linear(D, FF)
        self.f2 = nn.Linear(FF, D)
        self.g1 = nn.Linear(D, G1, bias=False)               # GAB: squeeze the position
        self.g2 = nn.Linear(64 * G1, G2)
        self.gn2 = nn.LayerNorm(G2)
        self.g3 = nn.Linear(G2, H * GS)
        self.gn3 = nn.LayerNorm(GS)
        self.goreli = nn.Parameter(torch.zeros(H, 225))      # bias per relative square offset
        self.isin = nn.Parameter(torch.ones(H))              # how much this layer obeys ray blocking

    def forward(self, x, golge, gidx, sablon):
        B, hd = x.shape[0], D // H
        n = self.n1(x)
        q, k, v = self.qkv(n).view(B, 64, 3, H, hd).unbind(2)                   # (B, 64, h, hd)
        z = self.gn2(F.gelu(self.g2(self.g1(n).flatten(1))))
        z = self.gn3(F.gelu(self.g3(z)).view(B, H, GS))
        gab = (z.to(v.dtype) @ sablon.to(v.dtype)).view(B, H, 64, 64)             # position-specific bias
        q = F.rms_norm(q, (hd,)).to(v.dtype)
        k = F.rms_norm(k, (hd,)).to(v.dtype)
        duragan = self.goreli[:, gidx].to(v.dtype)                                # (h, 64, 64), position-free
        maske = duragan[None] + gab + self.isin.to(v.dtype)[None, :, None, None] * golge   # golge = -tau (ray blocking)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=maske)
        x = x + self.o(y.transpose(1, 2).reshape(B, 64, D))
        return x + self.f2(F.mish(self.f1(self.n2(x))))


class MertSonsuz(nn.Module):
    def __init__(self):
        super().__init__()
        self.tas = nn.Embedding(13, D)                        # piece
        self.kare_carp = nn.Parameter(torch.zeros(64, D))     # square
        self.kare_ek = nn.Parameter(torch.randn(64, D) * 0.02)
        # pure input (PURITY.md): only the castling rights (meta 1-4) and the en passant file (meta 5)
        self.meta = nn.ModuleList(nn.Embedding(c, D) for c in META_CARDINALITIES[1:6])
        self.geo_a = nn.Parameter(torch.zeros(H, 13, 225))    # attending piece x relative square
        self.geo_b = nn.Parameter(torch.zeros(H, 13, 225))    # attended piece x relative square
        self.opak = nn.Parameter(torch.zeros(H, 13))          # opacity of each piece, per head
        self.katmanlar = nn.ModuleList(Katman() for _ in range(L))
        self.sablon = nn.Parameter(torch.zeros(GS, 64 * 64))  # shared attention templates (no effect at start)
        self.nf = RMSNorm(D)
        self.pol = nn.Linear(D, D)
        self.nereden = nn.Linear(D, 128)                      # from-square
        self.nereye = nn.Linear(D, 128)                       # to-square
        self.terfi = nn.Linear(D, 5)                          # promotion
        self.hamle_yanlilik = nn.Parameter(torch.zeros(V))
        self.d1 = nn.Linear(D, 32)
        self.d2 = nn.Linear(64 * 32, 128)
        self.deger = nn.Linear(128, 128)                      # value bins
        self.wdl = nn.Linear(128, 3)
        self.gelecek = nn.Linear(D, 26)                       # training only: square 4 and 8 plies later (13 + 13)
        self.c_nereden = nn.Linear(D, 64)                     # training only: the opponent's reply
        self.c_nereye = nn.Linear(D, 64)
        ft, pr, _ = hamle_tablolari()
        self.register_buffer("ft", ft, persistent=False)
        self.register_buffer("pr", pr, persistent=False)
        self.register_buffer("yol", yol_matrisi(), persistent=False)
        self.register_buffer("gidx", goreli_indeks(), persistent=False)
        for n, p in self.named_parameters():
            if p.dim() == 2 and (n.startswith("katmanlar.") and not n.endswith("goreli")
                                 or n.split(".")[0] in ("pol", "nereden", "nereye", "terfi", "d1", "d2", "deger", "wdl", "meta", "tas", "gelecek", "c_nereden", "c_nereye")):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * L) if n.endswith(("o.weight", "f2.weight")) else 0.02)
            elif n.endswith(".bias"):
                nn.init.zeros_(p)
        with torch.no_grad():
            self.opak[:, 0] = -4.0                            # empty squares start transparent

    def forward(self, p, m, legal, ek=False):
        """p: (B,64) pieces, m: (B,12) meta, legal: (B,n) move ids → (policy (B,n), value (B,128), wdl (B,3))."""
        B = p.shape[0]
        g = sum(emb(m[:, i]) for i, emb in enumerate(self.meta, 1))
        x = self.tas(p) * (1.0 + self.kare_carp) + self.kare_ek + g[:, None, :]
        sig = F.softplus(self.opak[:, p]).permute(1, 0, 2).reshape(B * H, 64)     # (B*h, 64)
        with torch.autocast("cuda", enabled=False):
            tau = (sig @ self.yol).view(B, H, 64, 64)                             # opacity between i and j
        golge = -tau.to(x.dtype if not torch.is_autocast_enabled("cuda") else torch.bfloat16)
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.bfloat16)          # a float32 residual would convert in every layer
        with torch.autocast("cuda", enabled=False):              # piece-relative geometry, added once to golge
            ta = self.geo_a[:, :, self.gidx].permute(1, 2, 0, 3).reshape(13 * 64, H * 64)   # [piece, i, head, j]
            tb = self.geo_b[:, :, self.gidx].permute(1, 3, 0, 2).reshape(13 * 64, H * 64)   # [piece, j, head, i]
            satir = p * 64 + torch.arange(64, device=p.device)
            geo = (F.embedding(satir, ta).view(B, 64, H, 64).permute(0, 2, 1, 3)
                   + F.embedding(satir, tb).view(B, 64, H, 64).permute(0, 2, 3, 1))           # (B, H, i, j)
        golge = golge + geo.to(golge.dtype)
        for k in self.katmanlar:
            x = k(x, golge, self.gidx, self.sablon)
        x = self.nf(x)
        h = F.mish(self.pol(x))
        ft = (self.nereden(h) @ self.nereye(h).transpose(1, 2)).reshape(B, 4096) / math.sqrt(128.0)
        pr = self.terfi(h).reshape(B, 320)
        pol = ft.gather(1, self.ft[legal]) + pr.gather(1, self.pr[legal]) + self.hamle_yanlilik[legal]
        z = F.mish(self.d2(F.mish(self.d1(x)).reshape(B, -1)))
        if not ek:
            return pol, self.deger(z), self.wdl(z)
        cev = (self.c_nereden(x) @ self.c_nereye(x).transpose(1, 2)).reshape(B, 4096) / 8.0
        return pol, self.deger(z), self.wdl(z), self.gelecek(x).view(B, 64, 2, 13), cev


class Kayip(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("tablo", build_hl_gauss_table(128), persistent=False)

    def forward(self, p, m, legal, maske, pv, w, deger, wdl, g4, g8, cevap):
        pol, vl, wl, gel, cev = self.model(p, m, legal, ek=True)
        lp = F.log_softmax(pol.float().masked_fill(~maske, -1e4), dim=-1)
        hedef = (((legal[:, :, None] == pv[:, None, :]) & maske[:, :, None]) * w[:, None, :]).sum(-1)
        hedef = hedef / hedef.sum(-1, keepdim=True).clamp(min=1e-8)
        k1 = -(hedef * lp).sum(-1).mean()                                        # policy: engine's best lines
        gec = deger >= 0                                                         # rows with an engine value
        k2 = -((self.tablo[deger.clamp(min=0)] * F.log_softmax(vl.float(), dim=-1)).sum(-1) * gec).sum() / gec.sum()
        k3 = (F.cross_entropy(wl.float(), wdl, reduction="none") * gec).sum() / gec.sum()
        top1 = (lp.argmax(-1) == hedef.argmax(-1)).float().mean()
        # future board: changed and unchanged squares averaged apart (few change; they are the lesson)
        kg = 0.0
        for h, g in enumerate((g4, g8)):
            var = g >= 0
            ce = F.cross_entropy(gel[:, :, h].float().reshape(-1, 13), g.clamp(min=0).reshape(-1), reduction="none").view(g.shape)
            deg, ayn = var & (g != p), var & (g == p)
            kg = kg + 0.5 * ((ce * deg).sum() / deg.sum().clamp(min=1) + (ce * ayn).sum() / ayn.sum().clamp(min=1))
        cv = cevap >= 0
        kc = (F.cross_entropy(cev.float(), self.model.ft[cevap.clamp(min=0)], reduction="none") * cv).sum() / cv.sum().clamp(min=1)
        return k1 + DA * k2 + 0.15 * k3 + AG * kg + AC * kc, top1.detach()


# ------------------------------------------------------------------ data (all on the GPU)
class Veri:
    def __init__(self, ayrim, dev, en_cok=99):
        kok = os.path.join(VERI, ayrim)
        parcalar = sorted(os.path.join(kok, x) for x in os.listdir(kok) if x.startswith("shard_"))[:en_cok]
        # castling fix: targets come from veri_rok; "ek_" shards (positions once dropped) come entirely from there
        hedefli = {"pv_ids", "pv_w", "value_level", "wdl", "g4", "g8", "cevap"}
        duz = {s: os.path.join(DUZ, ayrim, os.path.basename(s)) for s in parcalar}
        eksik = [d for d in duz.values() if not os.path.isfile(os.path.join(d, "pv_ids.npy"))]
        assert not eksik, f"fixed targets missing: {eksik[:2]}"
        parcalar += sorted(os.path.join(DUZ, ayrim, x) for x in os.listdir(os.path.join(DUZ, ayrim)) if x.startswith("ek_"))
        yol = lambda s, ad: os.path.join(duz[s] if s in duz and ad in hedefli else s, ad + ".npy")
        boy = lambda ad: sum(np.load(yol(s, ad), mmap_mode="r").shape[0] for s in parcalar)
        N, M = boy("value_level"), boy("legal_ids")
        self.n, self.dev = N, dev
        bos = lambda *s, t: torch.empty(*s, dtype=t, device=dev)
        self.P, self.M = bos(N, 64, t=torch.int8), bos(N, 12, t=torch.int8)
        self.PV, self.W = bos(N, 4, t=torch.int16), bos(N, 4, t=torch.float16)
        self.val, self.wdl = bos(N, t=torch.int16), bos(N, t=torch.int8)
        self.leg, self.off = bos(M, t=torch.int16), torch.zeros(N + 1, dtype=torch.int64, device=dev)
        self.G4 = self.G8 = self.C = None
        if ayrim == "train":
            self.G4, self.G8, self.C = bos(N, 64, t=torch.int8), bos(N, 64, t=torch.int8), bos(N, t=torch.int16)
        i, j = 0, 0
        for s in parcalar:
            yukle = lambda ad: np.load(yol(s, ad))
            p = yukle("pieces")
            n = len(p)
            self.P[i:i + n] = torch.from_numpy(p)
            self.M[i:i + n] = torch.from_numpy(yukle("meta"))
            self.PV[i:i + n] = torch.from_numpy(yukle("pv_ids").astype(np.int16))
            self.W[i:i + n] = torch.from_numpy(yukle("pv_w").astype(np.float16))
            self.val[i:i + n] = torch.from_numpy(yukle("value_level").astype(np.int16))
            self.wdl[i:i + n] = torch.from_numpy(yukle("wdl").astype(np.int8))
            if self.G4 is not None:
                self.G4[i:i + n] = torch.from_numpy(yukle("g4"))
                self.G8[i:i + n] = torch.from_numpy(yukle("g8"))
                self.C[i:i + n] = torch.from_numpy(yukle("cevap"))
            leg = yukle("legal_ids")
            self.leg[j:j + len(leg)] = torch.from_numpy(leg)
            self.off[i + 1:i + n + 1] = torch.from_numpy(yukle("legal_offsets").astype(np.int64)[1:]).to(dev) + j
            i, j = i + n, j + len(leg)
        self.sira = torch.arange(PAD, device=dev)

    def devam(self, idx, f, tablo):
        """Future-board and reply targets; f = rows that were mirrored."""
        ters = torch.arange(64, device=idx.device) ^ 7
        g4, g8, c = self.G4[idx].long(), self.G8[idx].long(), self.C[idx].long()
        g4 = torch.where(f[:, None], g4[:, ters], g4)
        g8 = torch.where(f[:, None], g8[:, ters], g8)
        return g4, g8, torch.where(f & (c >= 0), tablo[c.clamp(min=0)], c)

    def parti(self, idx):
        bas = self.off[idx]
        uz = self.off[idx + 1] - bas
        maske = self.sira < uz[:, None]
        yer = (bas[:, None] + self.sira).clamp(max=len(self.leg) - 1)
        legal = self.leg[yer].long() * maske
        return (self.P[idx].long(), self.M[idx].long(), legal, maske, self.PV[idx].long(), self.W[idx].float(),
                self.val[idx].long(), self.wdl[idx].long())


def yansit(t, tablo, hangi=None):
    """File mirror (a↔h). Only where no castling right is left, so the rules stay the same."""
    p, m, legal, maske, pv, w, deger, wdl = t
    f = m[:, 1:5].sum(1) == 0
    f = f & (torch.rand(len(p), device=p.device) < 0.5 if hangi is None else hangi)
    ters = torch.arange(64, device=p.device) ^ 7
    p = torch.where(f[:, None], p[:, ters], p)
    ep = m[:, 5]
    m = m.clone()
    m[:, 5] = torch.where(f & (ep > 0), 9 - ep, ep)
    legal = torch.where(f[:, None] & maske, tablo[legal], legal)
    pv = torch.where(f[:, None] & (pv >= 0), tablo[pv.clamp(min=0)], pv)
    return (p, m, legal, maske, pv, w, deger, wdl), f


# ------------------------------------------------------------------ optimizer
class Muon:
    """Matrices of the same shape are stacked and orthogonalised at once (Newton-Schulz, 5 steps)."""

    def __init__(self, ps, wd=0.1, mom=0.95):
        g = {}
        for p in ps:
            g.setdefault(tuple(p.shape), []).append(p)
        self.gruplar, self.buf, self.wd, self.mom = list(g.values()), [None] * len(g), wd, mom

    @torch.no_grad()
    def step(self, lr):
        a, b, c = 3.4445, -4.7750, 2.0315
        for i, ps in enumerate(self.gruplar):
            G = torch.stack([p.grad for p in ps])
            if self.buf[i] is None:
                self.buf[i] = torch.zeros_like(G)
            self.buf[i].lerp_(G, 1 - self.mom)
            X = G.lerp(self.buf[i], self.mom)
            r, s = X.shape[1:]
            if r > s:
                X = X.transpose(1, 2)
            X = X / (X.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
            for _ in range(5):
                A = X @ X.transpose(1, 2)
                X = a * X + (b * A + c * (A @ A)) @ X
            if r > s:
                X = X.transpose(1, 2)
            torch._foreach_mul_(ps, 1 - lr * self.wd)
            torch._foreach_add_(ps, list(X.unbind(0)), alpha=-lr * 0.2 * max(r, s) ** 0.5)


def optlar_kur(model):
    """Muon for the matrices inside the layers, AdamW for everything else."""
    mu = [p for n, p in model.named_parameters()
          if p.dim() == 2 and n.startswith("katmanlar.") and not n.endswith("goreli")]
    kim = {id(p) for p in mu}
    ek = [p for n, p in model.named_parameters() if id(p) not in kim]
    curut = [p for n, p in model.named_parameters() if id(p) not in kim and n.endswith("weight") and p.dim() == 2]
    ck = {id(p) for p in curut}
    adam = torch.optim.AdamW([{"params": curut, "weight_decay": 0.1}, {"params": [p for p in ek if id(p) not in ck], "weight_decay": 0.0}],
                             lr=1e-3, betas=(0.9, 0.95), fused=True)
    return Muon(mu), adam


# ------------------------------------------------------------------ training
@torch.no_grad()
def olc(model, val, n):
    """Top-1 agreement with the engine's best move."""
    top1, say = 0.0, 0
    for i in range(0, n, 1000):
        t = val.parti(torch.arange(i, min(i + 1000, n), device=val.dev))
        p, m, legal, maske, pv, w = t[:6]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pol, _, _ = model(p, m, legal)
        en = legal.gather(1, pol.float().masked_fill(~maske, -1e4).argmax(1, keepdim=True))[:, 0]
        iyi = pv.gather(1, w.argmax(1, keepdim=True))[:, 0]
        top1 += float((en == iyi).float().sum())
        say += len(p)
    return top1 / say


def faz_agirligi(veri, yol):
    """Sampling weight = target share of this piece count / share in the pool (at most 4, mean 1)."""
    with open(yol, encoding="utf-8") as f:
        hedef = torch.tensor(json.load(f)["p"], device=veri.dev, dtype=torch.float64)
    tas = torch.empty(veri.n, dtype=torch.long, device=veri.dev)
    for i in range(0, veri.n, 500_000):
        tas[i:i + 500_000] = (veri.P[i:i + 500_000] != 0).sum(1).clamp(max=32)    # 624 pool positions have 32+
    havuz = torch.bincount(tas, minlength=33).double() / veri.n
    oran = (hedef / havuz.clamp(min=1e-12)).clamp(max=4.0)
    w = oran[tas]
    w = w / w.mean()
    etkin = float(w.sum() ** 2 / (w ** 2).sum()) / veri.n
    pay = torch.bincount(tas, weights=w, minlength=33) / w.sum()
    kova = lambda p: " ".join(f"{a}-{b}:{100 * float(p[a:b + 1].sum()):.0f}%" for a, b in ((2, 6), (7, 14), (15, 24), (25, 32)))
    print(f"phase sampling: effective positions {100 * etkin:.0f}% | pool {kova(havuz)} → drawn {kova(pay)} | target {kova(hedef)}", flush=True)
    return w.float()


def sira_cek(veri, agirlik):
    if agirlik is None:
        return torch.randperm(veri.n, device=veri.dev)
    return torch.multinomial(agirlik, veri.n, replacement=True)


def egit(a):
    dev = torch.device("cuda")
    torch.manual_seed(1)
    t = time.time()
    veri = Veri("train", dev, a.parca)
    val = Veri("val", dev)
    print(f"data on GPU: {veri.n:,} + {val.n:,} positions, {time.time() - t:.0f} s", flush=True)
    model = MertSonsuz().to(dev)
    ort = MertSonsuz().to(dev)                              # weight average (EMA)
    ort.load_state_dict(model.state_dict())
    ort.eval()
    print(f"Mert∞ 0.38: {sum(p.numel() for p in model.parameters()):,} parameters | batch {a.parti} | budget {a.butce:.0f} s", flush=True)
    muon, adam = optlar_kur(model)
    ileri = torch.compile(Kayip(model).to(dev))
    yansi = hamle_tablolari()[2].to(dev)
    agirlik = faz_agirligi(veri, a.faz) if a.faz else None
    perm, yer = sira_cek(veri, agirlik), 0
    ps, os_ = list(model.parameters()), list(ort.parameters())
    s, t0, son_olcum = 0, time.time(), 0.0
    while True:
        gecen = time.time() - t0
        k = gecen / a.butce
        if k >= 1 or (a.adim and s >= a.adim):
            break
        c = min(1.0, (s + 1) / 400)                         # warm-up, then cosine to 2%
        if k > 0.08:
            c *= 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (k - 0.08) / 0.92))
        lr = a.lr * c
        if yer + a.parti > veri.n:
            perm, yer = sira_cek(veri, agirlik), 0
        idx = perm[yer:yer + a.parti]
        yer += a.parti
        parti, f = yansit(veri.parti(idx), yansi)
        parti = parti + veri.devam(idx, f, yansi)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kayip, top1 = ileri(*parti)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        for g in adam.param_groups:
            g["lr"] = lr
        adam.step()
        muon.step(lr)
        adam.zero_grad(set_to_none=True)
        for p in muon.gruplar:
            for q in p:
                q.grad = None
        s += 1
        with torch.no_grad():
            if k < 0.15:
                torch._foreach_copy_(os_, ps)
            else:
                torch._foreach_lerp_(os_, ps, 0.002)
        if s == 1:
            torch.cuda.synchronize()
            print(f"first step (compile included) {time.time() - t0:.0f} s", flush=True)
            t0 = time.time()        # compile time is not part of the training budget
            t_h, s_h = time.time(), 1
        elif s % 20 == 0:
            torch.cuda.synchronize()
        if s == 20:
            t_h, s_h = time.time(), s
        if s % 200 == 0 or (a.adim and s == a.adim):
            torch.cuda.synchronize()
            hiz = (s - s_h) * a.parti / max(1e-6, time.time() - t_h)
            print(f"[{time.strftime('%H:%M:%S')}] step {s} | {time.time() - t0:.0f}/{a.butce:.0f} s | loss {float(kayip):.3f} "
                  f"top1 {float(top1):.3f} | {hiz:,.0f} positions/s | {s * a.parti / 1e6:.1f}M positions", flush=True)
        if not a.adim and time.time() - t0 - son_olcum > 330:
            son_olcum = time.time() - t0
            v_top = olc(ort, val, 20000)
            torch.save(dict(model=ort.state_dict(), adim=s, konum=s * a.parti), a.ckpt)
            print(f"   validation (averaged weights, 20k) top1 {v_top:.4f}, saved", flush=True)
    torch.cuda.synchronize()
    if a.adim:
        print(f"VRAM {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)
        return
    ham, ema = olc(model, val, val.n), olc(ort, val, val.n)
    iyi = ort if ema >= ham else model
    torch.save(dict(model=iyi.state_dict(), adim=s, konum=s * a.parti, val_top1=max(ham, ema)), a.ckpt)
    print(f"RESULT: {s * a.parti:,} positions | val top-1 raw {ham:.4f}, averaged {ema:.4f} | {a.ckpt}", flush=True)


# ------------------------------------------------------------------ play
@torch.no_grad()
def duz_tahta(b):
    """As in the training data: en passant is marked only when a capture is legal (python-chess marks every double push)."""
    if b.ep_square is not None and not b.has_legal_en_passant():
        b = b.copy(stack=False)
        b.ep_square = None
    return b


def hamle_sec(model, b, dev):
    """One forward pass, highest scoring legal move."""
    p, m, ters = TB.encode_position(duz_tahta(b))
    legal = TB.legal_move_ids(b, flipped=ters)
    with torch.no_grad():
        pol, deger, _ = model(torch.from_numpy(p[None].astype(np.int64)).to(dev), torch.from_numpy(m[None].astype(np.int64)).to(dev),
                              torch.from_numpy(legal[None].astype(np.int64)).to(dev))
    mid = int(legal[int(pol[0].float().argmax())])
    if ters:
        mid = int(TB.MOVE_MIRROR[mid])
    return chess.Move.from_uci(TB.ID_TO_MOVE[mid])


def sina():
    """Game encoding = training encoding, and the mirrored legal moves are the legal moves of the mirrored board."""
    dev = torch.device("cpu")
    s = os.path.join(VERI, "val", sorted(x for x in os.listdir(os.path.join(VERI, "val")) if x.startswith("shard_"))[0])
    yukle = lambda ad: np.load(os.path.join(s, ad + ".npy"))
    P, M, leg, off = yukle("pieces"), yukle("meta"), yukle("legal_ids"), yukle("legal_offsets")
    tip = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
    yansi = hamle_tablolari()[2]

    def tahta_kur(p, ep):
        b = chess.Board(None)
        for sq in range(64):
            v = int(p[sq])
            if v:
                b.set_piece_at(sq, chess.Piece(tip[(v - 1) % 6], v <= 6))
        b.turn = chess.WHITE
        b.ep_square = chess.square(ep - 1, 5) if ep else None
        return b

    say, hata_kod, hata_yansi = 0, 0, 0
    for n in range(4000):
        if M[n, 1:5].sum() or say >= 600:
            continue
        b = tahta_kur(P[n], int(M[n, 5]))
        kayitli = set(int(x) for x in leg[off[n]:off[n + 1]])
        p2, m2, _ = TB.encode_position(b)
        hata_kod += int(not (np.array_equal(p2, P[n]) and np.array_equal(m2, M[n]) and set(TB.legal_move_ids(b).tolist()) == kayitli))
        t = (torch.from_numpy(P[n:n + 1].astype(np.int64)), torch.from_numpy(M[n:n + 1].astype(np.int64)),
             torch.tensor([sorted(kayitli)]), torch.ones(1, len(kayitli), dtype=torch.bool), torch.full((1, 4), -1),
             torch.zeros(1, 4), torch.zeros(1), torch.zeros(1))
        (p3, m3, l3, *_), _f = yansit(t, yansi, torch.tensor([True]))
        a = tahta_kur(p3[0], int(m3[0, 5]))
        hata_yansi += int(set(TB.legal_move_ids(a).tolist()) != set(l3[0].tolist()))
        say += 1
    print(f"{say} positions: game encoding != training encoding: {hata_kod} | mirrored legal-move errors: {hata_yansi}", flush=True)
    assert hata_kod == 0 and hata_yansi == 0
    m = MertSonsuz()
    b = chess.Board()
    b.push_uci("e2e4")
    mv = hamle_sec(m.eval(), b, dev)
    assert mv in b.legal_moves
    print(f"untrained move as Black is legal: {mv} | parameters {sum(p.numel() for p in m.parameters()):,}", flush=True)
    print("SELF TEST PASSED", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sina", action="store_true", help="self-check (CPU)")
    ap.add_argument("--hiz", action="store_true", help="100-step speed check")
    ap.add_argument("--egit", action="store_true", help="train")
    ap.add_argument("--butce", type=float, default=1680.0, help="training seconds")
    ap.add_argument("--parti", type=int, default=1024, help="batch size")
    ap.add_argument("--parca", type=int, default=11, help="1M-position shards to load (what 8 GB holds)")
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--faz", default=os.path.join(BURA, "faz_hedef.json"), help="piece-count sampling target; '' = off")
    ap.add_argument("--deger", type=float, default=DA, help="value loss weight")
    ap.add_argument("--ag", type=float, default=AG, help="future-board loss weight")
    ap.add_argument("--ac", type=float, default=AC, help="reply loss weight")
    ap.add_argument("--ckpt", default=CKPT)
    a = ap.parse_args()
    a.adim = 0
    AG, AC, DA = a.ag, a.ac, a.deger
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.sina:
        sina()
    if a.hiz:
        a.adim = 100
        egit(a)
    if a.egit:
        egit(a)
