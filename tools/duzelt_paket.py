# -*- coding: utf-8 -*-
"""Castling fix + targets of the future-position helpers (29 December 2026).

BUG: the source writes castling the UCI_Chess960 way (e1h1); the parser did not accept it as legal and dropped
that line, teaching the second-best move as the best one, and positions whose only line was castling were lost.
HERE: the first move of each line is rewritten and fed to the SAME parser.
  * veri_rok/train/shard_*  : the same positions row for row as veri/ (the pieces are checked in every shard);
    only pv_ids, pv_w, value_level, wdl + g4, g8, cevap.
  * veri_rok/train/ek_00000 : positions that used to be dropped (all arrays).
  * veri_rok/val/shard_00000: validation targets, same format.
g4/g8 = the board 4 and 8 plies down the best line (-1 = line too short); cevap = the opponent's reply
(-1 = none). All of it is TRAINING data; nothing is used during a game.

python tools/duzelt_paket.py --sina       small check (writes nothing)
python tools/duzelt_paket.py --parca 11"""
import argparse
import io
import multiprocessing as mp
import os
import sys
import time
from collections import deque

import numpy as np
import orjson

sys.dont_write_bytecode = True
ARAC = os.path.dirname(os.path.abspath(__file__))
BURA = os.path.dirname(ARAC)
KAYNAK = os.environ.get("LICHESS_EVAL", os.path.join(BURA, "lichess_db_eval.jsonl.zst"))
ESKI = os.environ.get("VERI", os.path.join(BURA, "veri"))
CIKTI = os.environ.get("VERI_ROK", os.path.join(BURA, "veri_rok"))
PARCA = 2000
BOY = 1_000_000
ROK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
TERFI = {"n": 2, "b": 3, "r": 4, "q": 5}
HEDEF = ("pv_ids", "pv_w", "value_level", "wdl", "g4", "g8", "cevap")
PP = SPLIT_FN = TB = None


def hedefler():
    """Position counts written by the packer (small runs); the full-run counts otherwise."""
    yol = os.path.join(ESKI, "dataset_manifest.json")
    if not os.path.isfile(yol):
        return 16_000_000, 100_000, 100_000
    with open(yol, "rb") as f:
        s = orjson.loads(f.read())["splits"]
    return tuple(s[a]["positions"] for a in ("train", "val", "test"))


def isci_kur():
    global PP, SPLIT_FN, TB
    sys.dont_write_bytecode = True
    sys.path.insert(0, ARAC)
    import lichess

    PP, TB = lichess, lichess.TB
    SPLIT_FN = PP.make_split_fn(*hedefler())


def kare(s, ters):
    return ((ord(s[1]) - 49) * 8 + ord(s[0]) - 97) ^ (56 if ters else 0)


def rok_mu(tas, u, ters):
    """Is u castling here? tas: canonical 64-list (1..6 one colour, 7..12 the other)."""
    f, t = kare(u[:2], ters), kare(u[2:4], ters)
    p = tas[f]
    if not p or (p - 1) % 6 != 5:
        return False
    return abs((f & 7) - (t & 7)) > 1 or (tas[t] != 0 and (tas[t] <= 6) == (p <= 6))


def std_rok(u):
    """Usual spelling of a castling move: king to the g or c file."""
    return u[:2] + ("g" if u[2] > u[0] else "c") + u[3]


def uygula(tas, u, ters):
    """Play a move on the canonical board (both castling spellings, 960 included; en passant; promotion)."""
    f, t = kare(u[:2], ters), kare(u[2:4], ters)
    p = tas[f]
    if not p:
        return False
    tur = (p - 1) % 6 + 1
    if rok_mu(tas, u, ters):
        kisa, sira = (t & 7) > (f & 7), f & 56
        # in the king-takes-rook spelling the rook stands on the target square (not the corner in 960)
        ks = t if tas[t] and (tas[t] - 1) % 6 == 3 and (tas[t] <= 6) == (p <= 6) else sira + (7 if kisa else 0)
        kale = tas[ks]
        tas[f] = tas[ks] = 0
        tas[sira + (6 if kisa else 2)] = p
        tas[sira + (5 if kisa else 3)] = kale
        return True
    if tur == 1 and (f & 7) != (t & 7) and not tas[t]:
        tas[(f & 56) + (t & 7)] = 0
    if len(u) == 5:
        p = TERFI[u[4]] + (0 if p <= 6 else 6)
    tas[t], tas[f] = p, 0
    return True


def kimlik(u, ters):
    """Move id in network space."""
    i = TB.MOVE_TO_ID[u]
    return int(TB.MOVE_MIRROR[i]) if ters else i


def fen_tasi(fen, ad):
    """The piece on one square, read from the FEN placement field ('' = empty)."""
    sira = fen.split(" ", 1)[0].split("/")[7 - (ord(ad[1]) - 49)]
    s, hedef = 0, ord(ad[0]) - 97
    for c in sira:
        if c.isdigit():
            s += int(c)
            if s > hedef:
                return ""
        else:
            if s == hedef:
                return c
            s += 1
    return ""


def duzelt(rec):
    """The record with castling respelled in its deepest evaluation; None when nothing changes."""
    best = max(rec["evals"], key=lambda e: (int(e.get("depth", 0) or 0), int(e.get("knodes", 0) or 0)))
    fen, degisti, pvs = rec["fen"], False, []
    beyaz = fen.split(" ")[1] == "w"
    for p in best.get("pvs") or []:
        line = p.get("line") if isinstance(p, dict) else None
        if isinstance(line, str) and line[:4] in ROK and line[1] == ("1" if beyaz else "8") \
                and fen_tasi(fen, line[:2]) == ("K" if beyaz else "k") and fen_tasi(fen, line[2:4]) == ("R" if beyaz else "r"):
            p = dict(p, line=ROK[line[:4]] + line[4:])
            degisti = True
        pvs.append(p)
    return dict(fen=fen, evals=[dict(best, pvs=pvs)]) if degisti else None


def en_iyi_cizgi(kayit, pos, ters):
    best = max(kayit["evals"], key=lambda e: (int(e.get("depth", 0) or 0), int(e.get("knodes", 0) or 0)))
    iyi = int(pos.pv_ids[0])
    for p in best["pvs"][:4]:
        line = p.get("line") if isinstance(p, dict) else None
        if isinstance(line, str) and line:
            u = line.split(" ", 1)[0]
            if u in TB.MOVE_TO_ID and kimlik(u, ters) == iyi:
                return line
    return ""


def devam(tas, cizgi, ters):
    """(g4, g8, reply) from the best line."""
    g4 = g8 = None
    cevap = -1
    t = list(tas)
    for n, u in enumerate(cizgi.split()[:8]):
        if len(u) < 4:
            break
        if n == 1 and t[kare(u[:2], ters)]:
            v = std_rok(u) if rok_mu(t, u, ters) else u
            if v in TB.MOVE_TO_ID:
                cevap = kimlik(v, ters)
        if not uygula(t, u, ters):
            break
        if n == 3:
            g4 = list(t)
        elif n == 7:
            g8 = list(t)
    bos = [-1] * 64
    return g4 or bos, g8 or bos, cevap


def ayristir(rec):
    """(result without the fix, result with it, fixed record)."""
    ayar = dict(min_depth=12, max_pvs=4, soft_tau=0.03)
    eski = PP.parse_record(rec, **ayar)
    try:
        yeni_kayit = duzelt(rec) if rec.get("evals") else None
    except (KeyError, IndexError, ValueError, AttributeError):
        yeni_kayit = None
    if yeni_kayit is None:
        return eski, eski, rec
    return eski, PP.parse_record(yeni_kayit, **ayar), yeni_kayit


def satir_isle(rec, pos, kayit):
    ters = rec["fen"].split(" ")[1] == "b"
    tas = pos.piece_ids.tolist()
    g4, g8, cevap = devam(tas, en_iyi_cizgi(kayit, pos, ters), ters)
    seviye = int(min(1023, max(0, round(pos.win_prob * 1023))))
    return dict(pieces=pos.piece_ids, meta=pos.meta, legal=pos.legal_ids, pv_ids=pos.pv_ids, pv_w=pos.pv_weights,
                value_level=seviye, wdl=TB.win_prob_to_wdl_class(pos.win_prob), g4=g4, g8=g8, cevap=cevap)


def topla(L):
    tip = dict(pieces=np.int8, meta=np.int8, pv_ids=np.int16, pv_w=np.float32, value_level=np.uint16, wdl=np.int8,
               g4=np.int8, g8=np.int8, cevap=np.int16, degisti=bool)
    a = {k: np.asarray([x[k] for x in L], dtype=t) for k, t in tip.items() if k in L[0]}
    a["uzunluk"] = np.asarray([len(x["legal"]) for x in L], np.int64)
    a["legal"] = np.concatenate([x["legal"] for x in L]).astype(np.int16)
    return a


def isle(arg):
    satirlar, yalniz_val = arg
    cik = {"train": [], "val": [], "ek": []}
    for line in satirlar:
        try:
            rec = orjson.loads(line)
        except orjson.JSONDecodeError:
            continue
        fen = rec.get("fen")
        if not isinstance(fen, str):
            continue
        ayrim = SPLIT_FN(" ".join(fen.split(" ")[:4]).encode("utf-8"))
        if ayrim == "test" or (yalniz_val and ayrim != "val"):
            continue
        eski, pos, kayit = ayristir(rec)
        if pos is None:
            continue
        x = satir_isle(rec, pos, kayit)
        if eski is None:
            if ayrim == "train":
                cik["ek"].append(x)
            continue
        x["degisti"] = int(pos.pv_ids[0]) != int(eski.pv_ids[0])
        cik[ayrim].append(x)
    return {k: topla(L) for k, L in cik.items() if L}


def satir_parcalari():
    import zstandard as zstd
    with open(KAYNAK, "rb") as raw:
        r = zstd.ZstdDecompressor().stream_reader(raw, read_across_frames=True)
        t = io.TextIOWrapper(r, encoding="utf-8", errors="ignore")
        buf = []
        while True:
            try:
                line = t.readline()
            except (OSError, ValueError, zstd.ZstdError):
                break
            if not line or not line.endswith("\n"):
                break
            buf.append(line)
            if len(buf) >= PARCA:
                yield buf
                buf = []
        if buf:
            yield buf


class Yazici:
    """Writes targets aligned with the existing shards."""

    def __init__(self, ayrim, parca_sayisi, boy):
        self.ayrim, self.parca_sayisi, self.boy = ayrim, parca_sayisi, boy
        self.bek, self.n, self.no, self.degisen, self.toplam = [], 0, 0, 0, 0

    def bitti(self):
        return self.no >= self.parca_sayisi

    def ekle(self, a):
        if self.bitti():
            return
        sutun = ("pieces", "degisti") + HEDEF
        self.bek.append({k: a[k] for k in sutun})
        self.n += len(a["pieces"])
        while self.n >= self.boy and not self.bitti():
            al = {k: np.concatenate([b[k] for b in self.bek]) for k in sutun}
            ad = f"shard_{self.no:05d}"
            eski = np.load(os.path.join(ESKI, self.ayrim, ad, "pieces.npy"), mmap_mode="r")
            assert len(eski) == self.boy, (ad, len(eski))
            fark = np.flatnonzero((al["pieces"][:self.boy] != eski).any(1))
            assert not len(fark), f"HİZA BOZUK {self.ayrim}/{ad}: ilk fark {fark[0]}, {len(fark)} konum"
            d = os.path.join(CIKTI, self.ayrim, ad)
            os.makedirs(d, exist_ok=True)
            for k in HEDEF:
                np.save(os.path.join(d, f"{k}.npy"), al[k][:self.boy])
            deg = al["degisti"][:self.boy]
            self.degisen += int(deg.sum())
            self.toplam += self.boy
            print(f"{self.ayrim}/{ad} yazıldı | hiza tam | en iyi hamlesi değişen %{100 * deg.mean():.2f} "
                  f"| g4 var %{100 * (al['g4'][:self.boy, 0] >= 0).mean():.1f} | g8 var %{100 * (al['g8'][:self.boy, 0] >= 0).mean():.1f} "
                  f"| cevap var %{100 * (al['cevap'][:self.boy] >= 0).mean():.1f}", flush=True)
            kalan = self.n - self.boy
            self.bek = [{k: v[self.boy:] for k, v in al.items()}] if kalan else []
            self.n = kalan
            self.no += 1


def ek_yaz(L):
    d = os.path.join(CIKTI, "train", "ek_00000")
    os.makedirs(d, exist_ok=True)
    for k in ("pieces", "meta") + HEDEF:
        np.save(os.path.join(d, f"{k}.npy"), np.concatenate([a[k] for a in L]))
    uz = np.concatenate([a["uzunluk"] for a in L])
    ofs = np.zeros(len(uz) + 1, np.int64)
    np.cumsum(uz, out=ofs[1:])
    np.save(os.path.join(d, "legal_offsets.npy"), ofs)
    np.save(os.path.join(d, "legal_ids.npy"), np.concatenate([a["legal"] for a in L]))
    return len(uz)


def sina():
    isci_kur()
    import chess
    P = np.load(os.path.join(ESKI, "train", "shard_00000", "pieces.npy"), mmap_mode="r")
    n = rok = ek = tahta_say = uyusmaz = 0
    for d, satirlar in enumerate(satir_parcalari()):
        if d >= 8:
            break
        for line in satirlar:
            rec = orjson.loads(line)
            fen = rec["fen"]
            if SPLIT_FN(" ".join(fen.split(" ")[:4]).encode("utf-8")) != "train":
                continue
            eski, pos, kayit = ayristir(rec)
            if eski is None:
                ek += pos is not None
                if pos is None:
                    continue
            else:
                assert np.array_equal(eski.piece_ids, P[n]), f"hiza bozuk: {n}"
                n += 1
            ters = fen.split(" ")[1] == "b"
            tas = pos.piece_ids.tolist()
            if eski is None or int(pos.pv_ids[0]) != int(eski.pv_ids[0]):
                u = TB.ID_TO_MOVE[int(TB.MOVE_MIRROR[int(pos.pv_ids[0])] if ters else pos.pv_ids[0])]
                assert u in ROK.values() and chess.Board(fen).is_castling(chess.Move.from_uci(u)), f"rok dışı değişim: {fen} {u}"
                rok += eski is not None
            cizgi = en_iyi_cizgi(kayit, pos, ters)
            assert cizgi, f"en iyi çizgi bulunamadı: {fen}"
            g4, g8, cevap = devam(tas, cizgi, ters)
            b = chess.Board(fen, chess960=True)       # 960 mode accepts both castling spellings
            for k, u in enumerate(cizgi.split()[:8]):
                try:
                    b.push_uci(u)
                except ValueError:
                    uyusmaz += 1
                    break
                if k in (3, 7):
                    v = b.mirror() if ters else b
                    ref = [TB.piece_to_id(v.piece_at(s)) for s in range(64)]
                    assert ref == (g4 if k == 3 else g8), f"tahta uyuşmadı: {fen} {cizgi} ply {k + 1}"
                    tahta_say += 1
    assert uyusmaz <= n // 1000, f"çok fazla oynanamayan çizgi: {uyusmaz}"
    print(f"{n} hizalı konum | en iyi hamlesi roka dönen {rok} (%{100 * rok / n:.2f}) | geri kazanılan konum {ek} (%{100 * ek / n:.2f}) "
          f"| python-chess ile doğrulanan gelecek tahta {tahta_say} | oynanamayan çizgi {uyusmaz}")
    print("SINAMA GEÇTİ", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parca", type=int, default=11)
    ap.add_argument("--isci", type=int, default=14)
    ap.add_argument("--sina", action="store_true")
    a = ap.parse_args()
    if a.sina:
        sina()
        return
    egitim, val, ek = Yazici("train", a.parca, BOY), Yazici("val", 1, hedefler()[1]), []
    t0, satir, son = time.time(), 0, time.time()
    with mp.Pool(a.isci, initializer=isci_kur) as havuz:
        kuyruk, kaynak, bitti = deque(), satir_parcalari(), False
        while not (egitim.bitti() and val.bitti()):
            while not bitti and len(kuyruk) < 3 * a.isci:
                p = next(kaynak, None)
                if p is None:
                    bitti = True
                    break
                satir += len(p)
                kuyruk.append(havuz.apply_async(isle, ((p, egitim.bitti()),)))
            if not kuyruk:
                break
            paket = kuyruk.popleft().get()
            if "ek" in paket and not egitim.bitti():
                ek.append(paket["ek"])
            if "train" in paket:
                egitim.ekle(paket["train"])
            if "val" in paket:
                val.ekle(paket["val"])
            if time.time() - son > 60:
                son = time.time()
                print(f"satır {satir:,} | {satir / (son - t0):,.0f} satır/sn", flush=True)
    assert egitim.bitti() and val.bitti(), (egitim.no, val.no)
    n_ek = ek_yaz(ek)
    print(f"BİTTİ: hizalı {egitim.toplam:,} konum (en iyi hamlesi değişen %{100 * egitim.degisen / egitim.toplam:.2f}) "
          f"+ geri kazanılan {n_ek:,} | {time.time() - t0:.0f} sn | {CIKTI}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
