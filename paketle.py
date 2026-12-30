# -*- coding: utf-8 -*-
"""ÇARK satranç — paralel veri paketleyici (5 Aralık 2026).

ChessFormerAI'nin parse_record / make_split_fn'i yalnız içe aktarılır (o klasör değiştirilmez).
Ayarlar özgün koşuyla aynı: min_depth 12, max_pvs 4, soft_tau 0,03; 16M eğitim + 100K val + 100K test.
Çıktı biçimi ChessFormer parçalarıyla aynıdır (veri\\{train,val,test}\\shard_*\\*.npy)."""
import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import time
from collections import deque

import numpy as np

sys.dont_write_bytecode = True
CF = os.path.dirname(os.path.abspath(__file__))
KAYNAK = os.environ.get("LICHESS_EVAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "lichess_db_eval.jsonl.zst"))
BURA = os.path.dirname(os.path.abspath(__file__))
SPLITLER = ("train", "val", "test")
PARCA = 2000
PP = SPLIT_FN = None


def isci_kur(hedef):
    global PP, SPLIT_FN
    sys.dont_write_bytecode = True
    sys.path.insert(0, CF)
    from chessformer.data import preprocess
    PP = preprocess
    SPLIT_FN = PP.make_split_fn(hedef["train"], hedef["val"], hedef["test"])[0]


def isle(satirlar):
    st = PP.ParseStats()
    P, M, PI, PW, V, W, D, L, S = [], [], [], [], [], [], [], [], []
    for line in satirlar:
        st.lines_read += 1
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            st.json_errors += 1
            continue
        pos = PP.parse_record(rec, min_depth=12, max_pvs=4, soft_tau=0.03, stats=st)
        if pos is None:
            continue
        P.append(pos.piece_ids)
        M.append(pos.meta)
        PI.append(pos.pv_ids)
        PW.append(pos.pv_weights)
        V.append(int(min(PP.VALUE_LEVELS - 1, max(0, round(pos.win_prob * (PP.VALUE_LEVELS - 1))))))
        W.append(PP.win_prob_to_wdl_class(pos.win_prob))
        D.append(pos.depth)
        L.append(pos.legal_ids)
        S.append(SPLITLER.index(SPLIT_FN(pos.key)))
    if not V:
        return None, st.lines_read
    return dict(pieces=np.stack(P).astype(np.int8), meta=np.stack(M).astype(np.int8),
                pv_ids=np.stack(PI).astype(np.int16), pv_w=np.stack(PW).astype(np.float32),
                value_level=np.asarray(V, np.uint16), wdl=np.asarray(W, np.int8), depth=np.asarray(D, np.uint8),
                uzunluk=np.asarray([len(x) for x in L], np.int64), legal=np.concatenate(L).astype(np.int16),
                split=np.asarray(S, np.int8)), st.lines_read


def satir_parcalari(yol):
    import zstandard as zstd
    with open(yol, "rb") as raw:
        r = zstd.ZstdDecompressor().stream_reader(raw, read_across_frames=True)
        t = io.TextIOWrapper(r, encoding="utf-8", errors="ignore")
        buf = []
        while True:
            try:
                line = t.readline()
            except (OSError, ValueError, zstd.ZstdError):
                break  # ön parça: son çerçeve yarım
            if not line or not line.endswith("\n"):
                break
            buf.append(line)
            if len(buf) >= PARCA:
                yield buf
                buf = []
        if buf:
            yield buf


class Yazici:
    ALANLAR = ("pieces", "meta", "pv_ids", "pv_w", "value_level", "wdl", "depth", "uzunluk")

    def __init__(self, kok, ad, tavan, parca):
        self.kok, self.ad, self.tavan, self.parca = os.path.join(kok, ad), ad, tavan, parca
        self.toplam, self.no, self.bek, self.n_bek, self.parcalar = 0, 0, [], 0, []
        os.makedirs(self.kok, exist_ok=True)

    def dolu(self):
        return self.toplam + self.n_bek >= self.tavan

    def ekle(self, a, secim):
        kalan = self.tavan - self.toplam - self.n_bek
        idx = np.flatnonzero(secim)[:max(0, kalan)]
        if not len(idx):
            return
        bas = np.concatenate(([0], np.cumsum(a["uzunluk"])))
        legal = np.concatenate([a["legal"][bas[i]:bas[i + 1]] for i in idx])
        self.bek.append(({k: a[k][idx] for k in self.ALANLAR}, legal))
        self.n_bek += len(idx)
        while self.n_bek >= self.parca:
            self.bosalt(self.parca)

    def bosalt(self, n=None):
        if not self.n_bek:
            return
        al = {k: np.concatenate([b[0][k] for b in self.bek]) for k in self.ALANLAR}
        legal = np.concatenate([b[1] for b in self.bek])
        n = self.n_bek if n is None else n
        bas = np.concatenate(([0], np.cumsum(al["uzunluk"])))
        d = os.path.join(self.kok, f"shard_{self.no:05d}")
        os.makedirs(d, exist_ok=True)
        for k in self.ALANLAR[:-1]:
            np.save(os.path.join(d, f"{k}.npy"), al[k][:n])
        np.save(os.path.join(d, "legal_offsets.npy"), bas[:n + 1])
        np.save(os.path.join(d, "legal_ids.npy"), legal[:bas[n]])
        self.parcalar.append(dict(path=d, positions=int(n)))
        self.toplam += n
        self.no += 1
        kalan = self.n_bek - n
        self.bek = [({k: al[k][n:] for k in self.ALANLAR}, legal[bas[n]:])] if kalan else []
        self.n_bek = kalan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isci", type=int, default=6)
    ap.add_argument("--egitim", type=int, default=16_000_000)
    ap.add_argument("--val", type=int, default=100_000)
    ap.add_argument("--test", type=int, default=100_000)
    ap.add_argument("--cikti", default=os.path.join(BURA, "veri"))
    a = ap.parse_args()
    hedef = dict(train=a.egitim, val=a.val, test=a.test)
    yaz = {s: Yazici(a.cikti, s, hedef[s], 1_000_000 if s == "train" else hedef[s]) for s in SPLITLER}
    t0, satir, son = time.time(), 0, time.time()
    with mp.Pool(a.isci, initializer=isci_kur, initargs=(hedef,)) as havuz:
        kuyruk = deque()
        kaynak = satir_parcalari(KAYNAK)
        bitti = False
        while True:
            while not bitti and len(kuyruk) < 3 * a.isci:
                p = next(kaynak, None)
                if p is None:
                    bitti = True
                    break
                kuyruk.append(havuz.apply_async(isle, (p,)))
            if not kuyruk:
                break
            r, n = kuyruk.popleft().get()
            satir += n
            if r is not None:
                for i, s in enumerate(SPLITLER):
                    if not yaz[s].dolu():
                        yaz[s].ekle(r, r["split"] == i)
            if time.time() - son > 30:
                son = time.time()
                print(f"satır {satir:,} | eğitim {yaz['train'].toplam + yaz['train'].n_bek:,} | "
                      f"{satir / (son - t0):,.0f} satır/sn", flush=True)
            if all(y.dolu() for y in yaz.values()):
                break
    for y in yaz.values():
        y.bosalt()
    m = dict(kaynak=KAYNAK, kaynak_bayt=os.path.getsize(KAYNAK), satir=satir, sn=round(time.time() - t0, 1),
             ayar=dict(min_depth=12, max_pvs=4, soft_tau=0.03),
             splits={s: dict(positions=y.toplam, shards=y.no) for s, y in yaz.items()})
    with open(os.path.join(a.cikti, "dataset_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(m, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
