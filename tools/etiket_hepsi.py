# -*- coding: utf-8 -*-
"""Stockfish scores for every legal move. Training labels and measurement only; no engine during games.

python tools/etiket_hepsi.py hiz                                          quick one-worker speed check
python tools/etiket_hepsi.py val   20000 10 etiket_val_d10.npz
python tools/etiket_hepsi.py train 600000 7 etiket_egitim.npz --sure 600

Positions are rebuilt from the packed data (side to move = White). "train" draws from shards the model does
not load (--parca, default 11 and up); the val/test split is kept.
Output: pieces, meta, legal, ofs, q (win probability per move), pv, w, deger, wdl (from the pack)."""
import argparse
import math
import multiprocessing as mp
import os
import sys
import time

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.environ.get("VERI", os.path.join(BURA, "veri"))
STOCKFISH = os.environ.get("STOCKFISH", "stockfish")
sys.path.insert(0, BURA)

import chess  # noqa: E402
import chess.engine  # noqa: E402
import numpy as np  # noqa: E402

MOTOR = None
DERINLIK = 7


def tahta(p, m):
    b = chess.Board(None)
    for sq in range(64):
        v = int(p[sq])
        if v:
            b.set_piece_at(sq, chess.Piece((v - 1) % 6 + 1, v <= 6))
    b.turn = chess.WHITE
    rok = 0
    for i, kare in ((1, chess.BB_H1), (2, chess.BB_A1), (3, chess.BB_H8), (4, chess.BB_A8)):
        if m[i]:
            rok |= kare
    b.castling_rights = rok
    b.ep_square = chess.square(int(m[5]) - 1, 5) if m[5] else None
    return b


def sans(skor):
    """Engine score (side to move) → win probability (Lichess scale, as in the pack)."""
    if skor.is_mate():
        k = skor.mate()
        if k == 0:
            return 0.0
        b = 0.995 - min(0.045, 0.0015 * (abs(k) - 1))
        return b if k > 0 else 1.0 - b
    cp = max(-2500, min(2500, skor.score()))
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def motor_ac(derinlik):
    global MOTOR, DERINLIK
    DERINLIK = derinlik
    MOTOR = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    MOTOR.configure({"Threads": 1, "Hash": 16})


def puanla(is_):
    no, p, m = is_
    b = tahta(p, m)
    b.castling_rights = b.clean_castling_rights()
    if not b.is_valid():  # an impossible rebuilt position would crash the engine; skip it
        return no, {}
    n = b.legal_moves.count()
    try:
        bilgi = MOTOR.analyse(b, chess.engine.Limit(depth=DERINLIK), multipv=n)
    except chess.engine.EngineError:  # the engine died: open a new one, skip this position
        try:
            MOTOR.close()
        except Exception:
            pass
        motor_ac(DERINLIK)
        return no, {}
    return no, {x["pv"][0].uci(): sans(x["score"].pov(b.turn)) for x in bilgi if x.get("pv") and "score" in x}


def oku(ayrim, adet, parca_bas, tohum):
    kok = os.path.join(VERI, ayrim)
    parcalar = sorted(x for x in os.listdir(kok) if x.startswith("shard_"))
    if ayrim == "train":
        parcalar = parcalar[parca_bas:]
    rng = np.random.default_rng(tohum)
    pay = -(-adet // len(parcalar))
    al = {k: [] for k in ("pieces", "meta", "pv", "w", "deger", "wdl", "uz", "legal")}
    for ad in parcalar:
        s = os.path.join(kok, ad)
        yukle = lambda a: np.load(os.path.join(s, a + ".npy"))
        P = yukle("pieces")
        sec = np.sort(rng.choice(len(P), min(pay, len(P)), replace=False))
        leg, off = yukle("legal_ids"), yukle("legal_offsets")
        al["pieces"].append(P[sec])
        al["meta"].append(yukle("meta")[sec])
        al["pv"].append(yukle("pv_ids")[sec])
        al["w"].append(yukle("pv_w")[sec])
        al["deger"].append(yukle("value_level")[sec])
        al["wdl"].append(yukle("wdl")[sec])
        al["uz"].append(off[sec + 1] - off[sec])
        al["legal"].append(np.concatenate([leg[off[i]:off[i + 1]] for i in sec]))
    d = {k: np.concatenate(v) for k, v in al.items()}
    # shuffled order, so that a run cut short by --sure still draws from every shard
    ofs = np.concatenate(([0], np.cumsum(d["uz"])))
    sira = rng.permutation(len(d["uz"]))[:adet]
    d["legal"] = np.concatenate([d["legal"][ofs[i]:ofs[i + 1]] for i in sira])
    for k in ("pieces", "meta", "pv", "w", "deger", "wdl", "uz"):
        d[k] = d[k][sira]
    d["ofs"] = np.concatenate(([0], np.cumsum(d.pop("uz"))))
    return d


def yaz(yol, d, q, bitti):
    ofs = d["ofs"]
    sec = np.flatnonzero(bitti)
    yeni = np.concatenate(([0], np.cumsum(ofs[sec + 1] - ofs[sec])))
    al = lambda a: np.concatenate([a[ofs[i]:ofs[i + 1]] for i in sec])
    np.savez(yol, pieces=d["pieces"][sec], meta=d["meta"][sec], pv=d["pv"][sec], w=d["w"][sec].astype(np.float16),
             deger=d["deger"][sec].astype(np.int16), wdl=d["wdl"][sec], legal=al(d["legal"]).astype(np.int16),
             q=al(q).astype(np.float16), ofs=yeni.astype(np.int64))
    return len(sec), int(yeni[-1])


def hiz():
    d = oku("val", 200, 0, 5)
    motor_ac(6)
    global DERINLIK
    try:
        for derinlik in (6, 8, 10):
            DERINLIK = derinlik
            t, n = time.time(), 0
            while time.time() - t < 6 and n < 200:
                puanla((n, d["pieces"][n], d["meta"][n]))
                n += 1
            sn = (time.time() - t) / n
            print(f"derinlik {derinlik}: konum başı {1000 * sn:.0f} ms (tek işçi) → 12 işçiyle ≈{12 / sn:,.0f} konum/sn", flush=True)
    finally:
        MOTOR.quit()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "hiz":
        return hiz()
    ap = argparse.ArgumentParser()
    ap.add_argument("ayrim", choices=("train", "val"))
    ap.add_argument("adet", type=int)
    ap.add_argument("derinlik", type=int)
    ap.add_argument("cikti")
    ap.add_argument("--sure", type=float, default=0)
    ap.add_argument("--isci", type=int, default=14)
    ap.add_argument("--parca", type=int, default=11)
    ap.add_argument("--tohum", type=int, default=2026)     # another seed = other positions
    a = ap.parse_args()
    import tahta as TB

    d = oku(a.ayrim, a.adet, a.parca, a.tohum)
    n, ofs = len(d["pieces"]), d["ofs"]
    q, bitti = np.full(len(d["legal"]), np.nan, np.float32), np.zeros(n, bool)
    print(f"{n:,} konum, {len(q):,} hamle, derinlik {a.derinlik}, {a.isci} işçi", flush=True)
    yol = os.path.join(BURA, a.cikti)
    t, say, eksik = time.time(), 0, 0
    havuz = mp.Pool(a.isci, initializer=motor_ac, initargs=(a.derinlik,))
    isler = ((i, d["pieces"][i], d["meta"][i]) for i in range(n))
    for no, puan in havuz.imap_unordered(puanla, isler, chunksize=8):
        ids = d["legal"][ofs[no]:ofs[no + 1]]
        v = [puan.get(TB.ID_TO_MOVE[int(x)]) for x in ids]
        if any(x is None for x in v):
            eksik += 1
        else:
            q[ofs[no]:ofs[no + 1]] = v
            bitti[no] = True
        say += 1
        if say % 20000 == 0:
            print(f"{say:,}/{n:,} | {say / (time.time() - t):,.0f} konum/sn", flush=True)
        if a.sure and time.time() - t > a.sure:
            break
    havuz.terminate()
    k, m = yaz(yol, d, q, bitti)
    print(f"SONUÇ: {k:,} konum, {m:,} hamle puanı, eksik {eksik}, {time.time() - t:.0f} sn → {a.cikti}", flush=True)


if __name__ == "__main__":
    main()
