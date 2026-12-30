# -*- coding: utf-8 -*-
"""Mert∞ (0.38) — aramasız satranç ağı: tek geçiş, tek hamle. 2.979.516 parametre.

  64 kare jetonu · ışın geçirgenliği · GAB (konuma göre dikkat şablonları) · taşa göre geometri · nereden×nereye politika

  python mert_sonsuz.py --sina                              veri ve yansı sınaması
  python mert_sonsuz.py --hiz                               100 adım hız ölçümü
  python mert_sonsuz.py --egit --butce 1680 --lr 6e-3 --deger 0.2 --ag 0.4 --ac 0.2 --faz faz_hedef.json --ckpt mert.pt
"""
import argparse
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.abspath(__file__))
CF = BURA                                   # chessformer paketi depo içinde
VERI = os.environ.get("VERI", os.path.join(BURA, "veri"))
STOCKFISH = os.environ.get("STOCKFISH", "stockfish")
sys.path.insert(0, CF)

import chess  # noqa: E402
import chess.engine  # noqa: E402
import chess.pgn  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from chessformer import board as TB  # noqa: E402
from chessformer.config import META_CARDINALITIES  # noqa: E402
from chessformer.data.dataset import build_hl_gauss_table  # noqa: E402

import triton  # noqa: E402

# Triton paketle gelen derleyiciyi yanlış klasörde arıyor; yolu elle ver
os.environ.setdefault("CC", os.path.join(os.path.dirname(triton.__file__), "runtime", "tcc", "tcc.exe"))

V = TB.VOCAB_SIZE
PAD = 128          # bir konumdaki en çok yasal hamle (veride en çok 118 görüldü)
D, H, L, FF = 192, 6, 8, 320
G1, G2, GS = 8, 32, 32      # GAB: kare başına 8 sayı → 32 → kafa başına 32 şablon ağırlığı (makalenin 2,5M ayarı)
CKPT = os.path.join(BURA, "mert.pt")
DA = 0.6                       # değer kaybı ağırlığı
AG, AC = 0.2, 0.1            # yardımcı kayıp ağırlıkları (gelecek tahta, cevap)
DUZ = os.path.join(BURA, "veri_rok")
BULMACA = os.path.join(BURA, "bulmaca_egitim.npz")


# ------------------------------------------------------------------ geometri
def yol_matrisi():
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
    ft = torch.from_numpy(TB.MOVE_FROM_SQ * 64 + TB.MOVE_TO_SQ).long()
    pr = torch.from_numpy(TB.MOVE_FROM_SQ * 5 + TB.MOVE_PROMO).long()
    yansi = []
    for u in TB.MOVE_VOCAB:
        m = chess.Move.from_uci(u)
        yansi.append(TB.MOVE_TO_ID[chess.Move(m.from_square ^ 7, m.to_square ^ 7, promotion=m.promotion).uci()])
    return ft, pr, torch.tensor(yansi, dtype=torch.long)


# ------------------------------------------------------------------ model
class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        # girdi tipinde kal: büyük float32 ara tensörü yok (0.3)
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
        self.g1 = nn.Linear(D, G1, bias=False)               # GAB: konumu sıkıştır
        self.g2 = nn.Linear(64 * G1, G2)
        self.gn2 = nn.LayerNorm(G2)
        self.g3 = nn.Linear(G2, H * GS)
        self.gn3 = nn.LayerNorm(GS)
        self.goreli = nn.Parameter(torch.zeros(H, 225))      # yer değiştirme yanlılığı
        self.isin = nn.Parameter(torch.ones(H))              # bu katman ışın kesilmesine ne kadar uyuyor

    def forward(self, x, golge, gidx, sablon):
        B, hd = x.shape[0], D // H
        n = self.n1(x)
        q, k, v = self.qkv(n).view(B, 64, 3, H, hd).unbind(2)                   # (B, 64, h, hd)
        z = self.gn2(F.gelu(self.g2(self.g1(n).flatten(1))))
        z = self.gn3(F.gelu(self.g3(z)).view(B, H, GS))
        gab = (z.to(v.dtype) @ sablon.to(v.dtype)).view(B, H, 64, 64)             # konuma özel yanlılık
        q = F.rms_norm(q, (hd,)).to(v.dtype)
        k = F.rms_norm(k, (hd,)).to(v.dtype)
        duragan = self.goreli[:, gidx].to(v.dtype)                                # (h, 64, 64) konumdan bağımsız
        maske = duragan[None] + gab + self.isin.to(v.dtype)[None, :, None, None] * golge   # golge = −τ (ışın kesilmesi)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=maske)
        x = x + self.o(y.transpose(1, 2).reshape(B, 64, D))
        return x + self.f2(F.mish(self.f1(self.n2(x))))


class MertSonsuz(nn.Module):
    def __init__(self):
        super().__init__()
        self.tas = nn.Embedding(13, D)
        self.kare_carp = nn.Parameter(torch.zeros(64, D))
        self.kare_ek = nn.Parameter(torch.randn(64, D) * 0.02)
        # saf girdi (SAFLIK.md): yalnız rok hakları (1-4) ve geçerken alma (5); şah/yasal sayısı/materyal YOK
        self.meta = nn.ModuleList(nn.Embedding(c, D) for c in META_CARDINALITIES[1:6])
        self.geo_a = nn.Parameter(torch.zeros(H, 13, 225))     # 0.37: bakan taş × göreli yer
        self.geo_b = nn.Parameter(torch.zeros(H, 13, 225))     # 0.37: bakılan taş × göreli yer
        self.opak = nn.Parameter(torch.zeros(H, 13))          # her taşın her kafa için opaklığı
        self.katmanlar = nn.ModuleList(Katman() for _ in range(L))
        self.sablon = nn.Parameter(torch.zeros(GS, 64 * 64))   # ortak dikkat şablonları (başta etkisiz)
        self.nf = RMSNorm(D)
        self.pol = nn.Linear(D, D)
        self.nereden = nn.Linear(D, 128)
        self.nereye = nn.Linear(D, 128)
        self.terfi = nn.Linear(D, 5)
        self.hamle_yanlilik = nn.Parameter(torch.zeros(V))
        self.d1 = nn.Linear(D, 32)
        self.d2 = nn.Linear(64 * 32, 128)
        self.deger = nn.Linear(128, 128)
        self.wdl = nn.Linear(128, 3)
        self.gelecek = nn.Linear(D, 26)                      # eğitim: 4 ve 8 yarım hamle sonraki kare (13 + 13)
        self.c_nereden = nn.Linear(D, 64)                    # eğitim: rakibin cevabı (nereden × nereye)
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
            self.opak[:, 0] = -4.0                            # boş kare başta saydam

    def forward(self, p, m, legal, ek=False):
        """p: (B,64) taş, m: (B,12) meta, legal: (B,n) hamle kimlikleri → (politika (B,n), değer (B,128), wdl (B,3))"""
        B = p.shape[0]
        g = sum(emb(m[:, i]) for i, emb in enumerate(self.meta, 1))
        x = self.tas(p) * (1.0 + self.kare_carp) + self.kare_ek + g[:, None, :]
        sig = F.softplus(self.opak[:, p]).permute(1, 0, 2).reshape(B * H, 64)     # (B*h, 64)
        with torch.autocast("cuda", enabled=False):
            tau = (sig @ self.yol).view(B, H, 64, 64)
        golge = -tau.to(x.dtype if not torch.is_autocast_enabled("cuda") else torch.bfloat16)
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.bfloat16)          # kalan bağlantı float32 ise her katmanda dönüşüm olur
        with torch.autocast("cuda", enabled=False):              # 0.37: taşa göre geometri, gölgeye bir kez eklenir
            ta = self.geo_a[:, :, self.gidx].permute(1, 2, 0, 3).reshape(13 * 64, H * 64)   # [taş, i, kafa, j]
            tb = self.geo_b[:, :, self.gidx].permute(1, 3, 0, 2).reshape(13 * 64, H * 64)   # [taş, j, kafa, i]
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
        k1 = -(hedef * lp).sum(-1).mean()
        gec = deger >= 0          # taktik konumlarında motor değeri yok: değer kaybına girmez
        k2 = -((self.tablo[deger.clamp(min=0)] * F.log_softmax(vl.float(), dim=-1)).sum(-1) * gec).sum() / gec.sum()
        k3 = (F.cross_entropy(wl.float(), wdl, reduction="none") * gec).sum() / gec.sum()
        top1 = (lp.argmax(-1) == hedef.argmax(-1)).float().mean()
        # gelecek tahta: değişen ve değişmeyen karelerin ortalamaları ayrı (değişen az, asıl ders o)
        kg = 0.0
        for h, g in enumerate((g4, g8)):
            var = g >= 0
            ce = F.cross_entropy(gel[:, :, h].float().reshape(-1, 13), g.clamp(min=0).reshape(-1), reduction="none").view(g.shape)
            deg, ayn = var & (g != p), var & (g == p)
            kg = kg + 0.5 * ((ce * deg).sum() / deg.sum().clamp(min=1) + (ce * ayn).sum() / ayn.sum().clamp(min=1))
        cv = cevap >= 0
        kc = (F.cross_entropy(cev.float(), self.model.ft[cevap.clamp(min=0)], reduction="none") * cv).sum() / cv.sum().clamp(min=1)
        return k1 + DA * k2 + 0.15 * k3 + AG * kg + AC * kc, top1.detach()


# ------------------------------------------------------------------ veri (hepsi GPU'da)
class Veri:
    def __init__(self, ayrim, dev, en_cok=99):
        kok = os.path.join(VERI, ayrim)
        parcalar = sorted(os.path.join(kok, x) for x in os.listdir(kok) if x.startswith("shard_"))[:en_cok]
        # rok hatası: hedefler veri_rok'tan; «ek» parçaları (eskiden düşen konumlar) bütünüyle oradan
        hedefli = {"pv_ids", "pv_w", "value_level", "wdl", "g4", "g8", "cevap"}
        duz = {s: os.path.join(DUZ, ayrim, os.path.basename(s)) for s in parcalar}
        eksik = [d for d in duz.values() if not os.path.isfile(os.path.join(d, "pv_ids.npy"))]
        assert not eksik, f"düzeltilmiş parça yok: {eksik[:2]}"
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
        """Devam hamlesi hedefleri; f = sütun yansısı uygulanan satırlar."""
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


class Karisik:
    """Partinin bir kısmı taktik (bulmaca) konumu: hedef tek hamle."""

    def __init__(self, veri, yol, nb):
        z, d = np.load(yol), veri.dev
        self.veri, self.nb, self.n, self.dev = veri, nb, veri.n, d
        self.P, self.M, self.H, self.leg, self.off = (torch.from_numpy(z[k]).to(d) for k in ("pieces", "meta", "hedef", "legal", "ofs"))
        self.sira = veri.sira
        self.D = torch.from_numpy(z["deger"]).to(d) if "deger" in z.files else None   # «karşı cevap» paketinde var
        self.S = torch.from_numpy(z["wdl"]).to(d) if "wdl" in z.files else None

    def parti(self, idx):
        a = self.veri.parti(idx[: len(idx) - self.nb])
        nb, d = self.nb, self.dev
        j = torch.randint(len(self.H), (nb,), device=d)
        bas = self.off[j]
        maske = self.sira < (self.off[j + 1] - bas)[:, None]
        legal = self.leg[(bas[:, None] + self.sira).clamp(max=len(self.leg) - 1)].long() * maske
        pv = torch.full((nb, 4), -1, device=d)
        pv[:, 0] = self.H[j].long()
        w = torch.zeros(nb, 4, device=d)
        w[:, 0] = 1.0
        b = (self.P[j].long(), self.M[j].long(), legal, maske, pv, w,
             torch.full((nb,), -1, device=d) if self.D is None else self.D[j].long(),
             torch.zeros(nb, dtype=torch.long, device=d) if self.S is None else self.S[j].long())
        return tuple(torch.cat((x, y)) for x, y in zip(a, b))


def yansit(t, tablo, hangi=None):
    """Sütun yansısı (a↔h). Yalnız rok hakkı kalmamış konumlarda kurallar aynı kalır."""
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
    """Aynı biçimli matrisleri yığıp tek seferde dikleştirir (Newton–Schulz 5)."""

    def __init__(self, ps, wd=0.1, mom=0.95):
        g = {}
        for p in ps:
            g.setdefault(tuple(p.shape), []).append(p)
        self.gruplar, self.buf, self.wd, self.mom = list(g.values()), [None] * len(g), wd, mom
        self.R = [None] * len(g)

    @torch.no_grad()
    def step(self, lr, hb=False):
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
            if hb:                      # Hyperball: W ← W − η·R·u/‖u‖, sonra W ← R·W/‖W‖ (çürüme yok)
                W = torch.stack(list(ps))
                if self.R[i] is None:
                    self.R[i] = W.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-8)
                W = W - lr * self.R[i] * X / X.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-8)
                W = W * (self.R[i] / W.flatten(1).norm(dim=1)[:, None, None].clamp_min(1e-8))
                torch._foreach_copy_(list(ps), list(W.unbind(0)))
                continue
            torch._foreach_mul_(ps, 1 - lr * self.wd)
            torch._foreach_add_(ps, list(X.unbind(0)), alpha=-lr * 0.2 * max(r, s) ** 0.5)


def optlar_kur(model):
    mu = [p for n, p in model.named_parameters()
          if p.dim() == 2 and n.startswith("katmanlar.") and not n.endswith("goreli")]
    kim = {id(p) for p in mu}
    ek = [p for n, p in model.named_parameters() if id(p) not in kim]
    curut = [p for n, p in model.named_parameters() if id(p) not in kim and n.endswith("weight") and p.dim() == 2]
    ck = {id(p) for p in curut}
    adam = torch.optim.AdamW([{"params": curut, "weight_decay": 0.1}, {"params": [p for p in ek if id(p) not in ck], "weight_decay": 0.0}],
                             lr=1e-3, betas=(0.9, 0.95), fused=True)
    return Muon(mu), adam


# ------------------------------------------------------------------ eğitim
@torch.no_grad()
def olc(model, val, n):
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
    """Konum ağırlığı = hedef taş sayısı payı / havuzdaki pay (en çok 4, ortalaması 1)."""
    hedef = torch.tensor(json.load(open(yol, encoding="utf-8"))["p"], device=veri.dev, dtype=torch.float64)
    tas = torch.empty(veri.n, dtype=torch.long, device=veri.dev)
    for i in range(0, veri.n, 500_000):
        tas[i:i + 500_000] = (veri.P[i:i + 500_000] != 0).sum(1).clamp(max=32)    # havuzda 624 konum 32+ taşlı
    havuz = torch.bincount(tas, minlength=33).double() / veri.n
    oran = (hedef / havuz.clamp(min=1e-12)).clamp(max=4.0)
    w = oran[tas]
    w = w / w.mean()
    etkin = float(w.sum() ** 2 / (w ** 2).sum()) / veri.n
    pay = torch.bincount(tas, weights=w, minlength=33) / w.sum()
    kova = lambda p: " ".join(f"{a}-{b}:%{100 * float(p[a:b + 1].sum()):.0f}" for a, b in ((2, 6), (7, 14), (15, 24), (25, 32)))
    print(f"faz örneklemesi: etkin konum %{100 * etkin:.0f} | havuz {kova(havuz)} → seçilen {kova(pay)} | hedef {kova(hedef)}", flush=True)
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
    if a.oran > 0:
        veri = Karisik(veri, a.ek, round(a.parti * a.oran))
        print(f"ek ders %{100 * a.oran:.0f}: {len(veri.H):,} konum ({os.path.basename(a.ek)})", flush=True)
    print(f"veri GPU'da: {veri.n:,} + {val.n:,} konum, {time.time() - t:.0f} sn", flush=True)
    model = MertSonsuz().to(dev)
    ort = MertSonsuz().to(dev)
    ort.load_state_dict(model.state_dict())
    ort.eval()
    print(f"Mert∞ 0.38: {sum(p.numel() for p in model.parameters()):,} parametre | parti {a.parti} | bütçe {a.butce:.0f} sn", flush=True)
    muon, adam = optlar_kur(model)
    ileri = torch.compile(Kayip(model).to(dev))
    yansi = hamle_tablolari()[2].to(dev)
    agirlik = faz_agirligi(veri, a.faz) if a.faz else None
    perm, yer = sira_cek(veri, agirlik), 0
    ps, os_ = list(model.parameters()), list(ort.parameters())
    s, t0, ilk, son_olcum, adim_say = 0, time.time(), None, 0.0, 0
    hiz_iz = []
    while True:
        gecen = time.time() - t0
        k = gecen / a.butce
        if k >= 1 or (a.adim and s >= a.adim):
            break
        c = min(1.0, (s + 1) / 400)
        if a.wsd:
            if k > 0.55:
                c *= 1 - 0.9 * (k - 0.55) / 0.45
        elif k > 0.08:
            c *= 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (k - 0.08) / 0.92))
        lr = a.lr * c
        if yer + a.parti > veri.n:
            perm, yer = sira_cek(veri, agirlik), 0
        idx = perm[yer:yer + a.parti]
        yer += a.parti
        parti, f = yansit(veri.parti(idx), yansi)
        parti = parti + veri.devam(idx, f, yansi)
        if a.keskin != 1.0:
            parti = parti[:5] + (parti[5] ** a.keskin,) + parti[6:]      # w_i^p: hedef dağılım keskinleşir
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kayip, top1 = ileri(*parti)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        for g in adam.param_groups:
            g["lr"] = lr
        adam.step()
        if a.hb:
            muon.step(a.hb * c, hb=True)
        else:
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
            ilk = time.time() - t0
            print(f"ilk adım (derleme dahil) {ilk:.0f} sn", flush=True)
            t0 = time.time()        # derleme süresi eğitim bütçesine sayılmaz
            t_h, s_h = time.time(), 1
        elif s % 20 == 0:
            torch.cuda.synchronize()
        if s == 20:
            t_h, s_h = time.time(), s
        if s % 200 == 0 or (a.adim and s == a.adim):
            torch.cuda.synchronize()
            hiz = (s - s_h) * a.parti / max(1e-6, time.time() - t_h)
            print(f"[{time.strftime('%H:%M:%S')}] adım {s} | {time.time() - t0:.0f}/{a.butce:.0f} sn | kayıp {float(kayip):.3f} "
                  f"top1 {float(top1):.3f} | {hiz:,.0f} konum/sn | {s * a.parti / 1e6:.1f}M konum", flush=True)
        if not a.adim and time.time() - t0 - son_olcum > 330:
            son_olcum = time.time() - t0
            v_top = olc(ort, val, 20000)
            torch.save(dict(model=ort.state_dict(), adim=s, konum=s * a.parti), a.ckpt)
            print(f"   doğrulama (ortalama ağırlık, 20k) top1 {v_top:.4f} — kaydedildi", flush=True)
    torch.cuda.synchronize()
    if a.adim:
        print(f"VRAM {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)
        return
    ham, ema = olc(model, val, val.n), olc(ort, val, val.n)
    iyi = ort if ema >= ham else model
    torch.save(dict(model=iyi.state_dict(), adim=s, konum=s * a.parti, val_top1=max(ham, ema)), a.ckpt)
    print(f"SONUÇ: {s * a.parti:,} konum | val top-1 ham {ham:.4f}, ortalama {ema:.4f} (IŞIK 0,4629 · ÇARK 0,4827) | {a.ckpt}", flush=True)


# ------------------------------------------------------------------ oyun
@torch.no_grad()
def duz_tahta(b):
    """Eğitim verisindeki yazım: geçerken alma yalnız gerçekten alınabiliyorsa işaretli (python-chess her çift sürüşte işaretler)."""
    if b.ep_square is not None and not b.has_legal_en_passant():
        b = b.copy(stack=False)
        b.ep_square = None
    return b


def hamle_sec(model, b, dev):
    p, m, ters = TB.encode_position(duz_tahta(b))
    legal = TB.legal_move_ids(b, flipped=ters)
    pol, deger, _ = model(torch.from_numpy(p[None].astype(np.int64)).to(dev), torch.from_numpy(m[None].astype(np.int64)).to(dev),
                          torch.from_numpy(legal[None].astype(np.int64)).to(dev))
    mid = int(legal[int(pol[0].float().argmax())])
    if ters:
        mid = int(TB.MOVE_MIRROR[mid])
    return chess.Move.from_uci(TB.ID_TO_MOVE[mid])


def mac(a):
    dev = torch.device("cuda")
    k = torch.load(a.ckpt, map_location=dev, weights_only=True)
    model = MertSonsuz().to(dev).eval()
    model.load_state_dict(k["model"])
    motor = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    motor.configure({"Threads": 1, "Hash": 64, "UCI_LimitStrength": True, "UCI_Elo": a.elo})
    klasor = os.path.join(BURA, f"maclar_sf{a.elo}_{time.strftime('%H%M%S')}")
    os.makedirs(klasor, exist_ok=True)
    say = {"galibiyet": 0, "beraberlik": 0, "mağlubiyet": 0}
    try:
        for i in range(a.mac):
            beyaz = i % 2 == 0
            b = chess.Board()
            while not b.is_game_over(claim_draw=True) and b.ply() < 300:
                if (b.turn == chess.WHITE) == beyaz:
                    mv = hamle_sec(model, b, dev)
                else:
                    mv = motor.play(b, chess.engine.Limit(time=0.1)).move
                b.push(mv)
            o = b.outcome(claim_draw=True)
            sonuc = o.result() if o else "1/2-1/2"
            neden = o.termination.name if o else "HAMLE_SINIRI"
            if o is None or o.winner is None:
                say["beraberlik"] += 1
                ozet = "beraberlik"
            else:
                ozet = "galibiyet" if (o.winner == chess.WHITE) == beyaz else "mağlubiyet"
                say[ozet] += 1
            oyun = chess.pgn.Game.from_board(b)
            oyun.headers.update({"Event": f"Mert-sonsuz 0.3 vs Stockfish UCI_Elo {a.elo} (100 ms)",
                                 "White": "Mert-sonsuz 0.3" if beyaz else f"Stockfish {a.elo}",
                                 "Black": f"Stockfish {a.elo}" if beyaz else "Mert-sonsuz 0.3", "Result": sonuc})
            with open(os.path.join(klasor, f"oyun_{i + 1}.pgn"), "w", encoding="utf-8", newline="\n") as f:
                f.write(str(oyun) + "\n")
            print(f"maç {i + 1}/{a.mac}: Mert∞ {'beyaz' if beyaz else 'siyah'} → {ozet} ({sonuc}, {neden}, {(b.ply() + 1) // 2} hamle)", flush=True)
    finally:
        motor.quit()
    print(f"TOPLAM (SF {a.elo}): {say} | PGN: {klasor}", flush=True)


def sina():
    dev = torch.device("cpu")
    s = os.path.join(VERI, "val", sorted(x for x in os.listdir(os.path.join(VERI, "val")) if x.startswith("shard_"))[0])
    yukle = lambda ad: np.load(os.path.join(s, ad + ".npy"))
    P, M, leg, off = yukle("pieces"), yukle("meta"), yukle("legal_ids"), yukle("legal_offsets")
    tip = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
    yansi = hamle_tablolari()[2]
    say, hata_kod, hata_yansi = 0, 0, 0
    for n in range(4000):
        if M[n, 1:5].sum() or say >= 600:
            continue
        b = chess.Board(None)
        for sq in range(64):
            v = int(P[n, sq])
            if v:
                b.set_piece_at(sq, chess.Piece(tip[(v - 1) % 6], v <= 6))
        b.turn = chess.WHITE
        ep = int(M[n, 5])
        b.ep_square = chess.square(ep - 1, 5) if ep else None
        kayitli = set(int(x) for x in leg[off[n]:off[n + 1]])
        p2, m2, _ = TB.encode_position(b)
        hata_kod += int(not (np.array_equal(p2, P[n]) and np.array_equal(m2, M[n]) and set(TB.legal_move_ids(b).tolist()) == kayitli))
        t = (torch.from_numpy(P[n:n + 1].astype(np.int64)), torch.from_numpy(M[n:n + 1].astype(np.int64)),
             torch.tensor([sorted(kayitli)]), torch.ones(1, len(kayitli), dtype=torch.bool), torch.full((1, 4), -1),
             torch.zeros(1, 4), torch.zeros(1), torch.zeros(1))
        (p3, m3, l3, *_), _f = yansit(t, yansi, torch.tensor([True]))
        a = chess.Board(None)
        for sq in range(64):
            v = int(p3[0, sq])
            if v:
                a.set_piece_at(sq, chess.Piece(tip[(v - 1) % 6], v <= 6))
        a.turn = chess.WHITE
        ep = int(m3[0, 5])
        a.ep_square = chess.square(ep - 1, 5) if ep else None
        hata_yansi += int(set(TB.legal_move_ids(a).tolist()) != set(l3[0].tolist()))
        say += 1
    print(f"{say} konum: oyun kodlaması ≠ eğitim kodlaması: {hata_kod} | yansı yasal hamle hatası: {hata_yansi}", flush=True)
    assert hata_kod == 0 and hata_yansi == 0
    m = MertSonsuz()
    b = chess.Board()
    b.push_uci("e2e4")
    mv = hamle_sec(m.eval(), b, dev)
    assert mv in b.legal_moves
    print(f"siyahla eğitilmemiş hamle yasal: {mv} | parametre {sum(p.numel() for p in m.parameters()):,}", flush=True)
    print("SINAMA GEÇTİ", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sina", action="store_true")
    ap.add_argument("--hiz", action="store_true")
    ap.add_argument("--egit", action="store_true")
    ap.add_argument("--butce", type=float, default=1680.0)
    ap.add_argument("--parti", type=int, default=1024)
    ap.add_argument("--parca", type=int, default=11)      # 11 × 1M konum: kart belleğine sığan
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--faz", default="")              # 0.34: taş sayısı hedef dağılımı
    ap.add_argument("--keskin", type=float, default=1.0)
    ap.add_argument("--hb", type=float, default=0.0)
    ap.add_argument("--wsd", action="store_true")
    ap.add_argument("--ag", type=float, default=AG)
    ap.add_argument("--ac", type=float, default=AC)
    ap.add_argument("--deger", type=float, default=DA)
    ap.add_argument("--mac", type=int, default=0)
    ap.add_argument("--elo", type=int, default=2000)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--oran", type=float, default=0.0)
    ap.add_argument("--ek", default=BULMACA)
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
    if a.mac:
        mac(a)
