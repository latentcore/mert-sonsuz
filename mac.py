# -*- coding: utf-8 -*-
"""Matches under DeepMind's published rules (searchless_chess: tournament.py, neural_engines.py).

  MERT=mert_sonsuz ACILIS=100 python -X utf8 -u mac.py <ckpt> <name>

Game end: mate, stalemate, insufficient material, claimable 50 moves, a real threefold repetition; an 8-ply
Stockfish referee ends games beyond 13 pawns and never chooses a move.
Opponent: DeepMind's 9M by default, with its repetition setting (a move that allows a threefold gets 0.5).
Our model: one forward pass per move, no repetition setting. Games run in parallel (batched passes).

KARSI=<module>:<ckpt>   another model as the opponent (our versions, or rakip_dm arms)
KARSI=sf:<elo>          Stockfish UCI_Elo (100 ms, one thread): the ladder
BIZ=9M                  9M plays our side (to place 9M on the ladder; only with KARSI=sf:)
RAKIP=ham               9M without the repetition setting
ACILIS=<n>              openings (two games each)     TOHUM=<n>   opening seed (7 = development set)"""
import importlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

sys.dont_write_bytecode = True
M = importlib.import_module(os.environ.get("MERT", "mert_sonsuz"))
import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
import rakip9m as R

sys.stdout.reconfigure(encoding="utf-8")
TB = M.TB
BURA = M.BURA


def acilislar(n, tohum):
    """6 plies, each drawn from Stockfish's 4 best moves within 0.5 pawns of the best; the final position within
    ±0.6 pawns. Generated once and read from the file, so every model plays the same openings."""
    yol = os.path.join(BURA, "openings", f"acilis_{tohum}.json")
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as f:
            A = json.load(f)
        if len(A) >= n:
            return A[:n]
    r, e = random.Random(tohum), chess.engine.SimpleEngine.popen_uci(M.STOCKFISH)
    e.configure({"Threads": 1})
    gor, sonuc = set(), []
    try:
        while len(sonuc) < max(n, 200):
            b, izi = chess.Board(), []
            for _ in range(6):
                bilgi = e.analyse(b, chess.engine.Limit(depth=8), multipv=4)
                iyi = bilgi[0]["score"].relative.score(mate_score=10000)
                aday = [x["pv"][0] for x in bilgi if iyi - x["score"].relative.score(mate_score=10000) <= 50]
                m = r.choice(aday)
                izi.append(m.uci())
                b.push(m)
            anahtar = " ".join(b.fen().split()[:4])
            if anahtar in gor or abs(e.analyse(b, chess.engine.Limit(depth=10))["score"].white().score(mate_score=10000)) > 60:
                continue
            gor.add(anahtar)
            sonuc.append(izi)
    finally:
        e.quit()
    with open(yol, "w", encoding="utf-8", newline="\n") as f:
        json.dump(sonuc, f)
    return sonuc[:n]


@torch.no_grad()
def bizim_hamleler(model, tahtalar, dev, M=M, ep_duz=True):
    """The same choice as M.hamle_sec, batched: one pass per board. ep_duz: en passant marked as in the training
    data, only when a capture is legal (EP=eski / EP_KARSI=eski: the old encoding)."""
    giris = [b.copy(stack=False) for b in tahtalar] if ep_duz else tahtalar
    if ep_duz:
        for g in giris:
            if g.ep_square is not None and not g.has_legal_en_passant():
                g.ep_square = None
    kod = [TB.encode_position(g) for g in giris]
    leg = [TB.legal_move_ids(b, flipped=k[2]) for b, k in zip(tahtalar, kod)]
    n = max(len(x) for x in leg)
    legal = torch.zeros(len(tahtalar), n, dtype=torch.long)
    maske = torch.zeros(len(tahtalar), n, dtype=torch.bool)
    for i, x in enumerate(leg):
        legal[i, :len(x)] = torch.from_numpy(x.astype(np.int64))
        maske[i, :len(x)] = True
    p = torch.from_numpy(np.stack([k[0] for k in kod]).astype(np.int64)).to(dev)
    m = torch.from_numpy(np.stack([k[1] for k in kod]).astype(np.int64)).to(dev)
    legal, maske = legal.to(dev), maske.to(dev)
    s = model(p, m, legal)[0]
    en = s.float().masked_fill(~maske, -1e9).argmax(1)
    kimlik = legal.gather(1, en[:, None])[:, 0].tolist()
    sonuc = []
    for k, mid in zip(kod, kimlik):
        if k[2]:
            mid = int(TB.MOVE_MIRROR[mid])
        sonuc.append(chess.Move.from_uci(TB.ID_TO_MOVE[mid]))
    return sonuc


@torch.no_grad()
def dokuz_hamleler(dokuz, tahtalar, dev, tekrar_ayari):
    satir, hamle = [], []
    for b in tahtalar:
        L = list(b.legal_moves)
        L.sort(key=lambda m: R.HAMLE[m.uci()])
        fen = R.jetonla(b.fen())
        satir.extend([0] + fen + [R.HAMLE[m.uci()]] for m in L)
        hamle.append(L)
    g = torch.tensor(satir, device=dev)
    orta = (torch.arange(128, device=dev) + 0.5) / 128
    v = torch.cat([dokuz.forward(g[i:i + 2048]).float().softmax(-1) @ orta for i in range(0, len(g), 2048)]).cpu().numpy()
    sonuc, bas = [], 0
    for b, L in zip(tahtalar, hamle):
        puan = v[bas:bas + len(L)].copy()
        bas += len(L)
        if tekrar_ayari:
            for i, m in enumerate(L):
                b.push(m)
                # a threefold needs at least 7 reversible plies, so shorter clocks cannot reach it
                if b.halfmove_clock >= 7 and (b.is_fivefold_repetition() or b.can_claim_threefold_repetition()):
                    puan[i] = 0.5
                b.pop()
        sonuc.append(L[int(puan.argmax())])
    return sonuc


def bitti_mi(b):
    """(result, reason) or None. Result: 1 White, -1 Black, 0 draw."""
    o = b.outcome()
    if o:
        return (0 if o.winner is None else 1 if o.winner == chess.WHITE else -1), o.termination.name
    if b.can_claim_fifty_moves():
        return 0, "ELLI_HAMLE"
    if b.is_repetition(3):
        return 0, "UC_TEKRAR"
    if b.ply() >= 600:
        return 0, "HAMLE_SINIRI"
    return None


def yukle(modul, yol, dev):
    """The module's own loader if it has one (rakip_dm), otherwise its MertSonsuz network."""
    if hasattr(modul, "yukle"):
        return modul.yukle(yol, dev)
    model = modul.MertSonsuz().to(dev).eval()
    model.load_state_dict(torch.load(yol, map_location=dev, weights_only=True)["model"])
    return model


def hamle_secici(modul, ep_duz):
    """(model, boards, dev) → moves: the module's own chooser (rakip_dm: DeepMind's engine rule) or one pass."""
    if hasattr(modul, "hamleler"):
        return modul.hamleler
    return lambda model, tahtalar, dev: bizim_hamleler(model, tahtalar, dev, modul, ep_duz)


def main():
    ckpt = sys.argv[1]
    ad = sys.argv[2]
    n_acilis = int(os.environ.get("ACILIS", "100"))
    tohum = int(os.environ.get("TOHUM", "7"))
    tekrar_ayari = os.environ.get("RAKIP", "yayin") != "ham"
    dev = torch.device("cuda")
    model = yukle(M, ckpt, dev)
    karsi = os.environ.get("KARSI")
    sfler = None
    if karsi and karsi.startswith("sf:"):
        sfler = Queue()
        for _ in range(8):
            e = chess.engine.SimpleEngine.popen_uci(M.STOCKFISH)
            e.configure({"Threads": 1, "Hash": 64, "UCI_LimitStrength": True, "UCI_Elo": int(karsi[3:])})
            sfler.put(e)
    elif karsi:
        kmod_ad, kck = karsi.split(":", 1)
        kmod = importlib.import_module(kmod_ad)
        kmodel = yukle(kmod, kck, dev)
    else:
        dokuz = R.Dokuz().to(dev).eval()
    A = acilislar(n_acilis, tohum)
    ep_biz = os.environ.get("EP") != "eski"
    ep_kar = os.environ.get("EP_KARSI", os.environ.get("EP")) != "eski"
    biz9m = os.environ.get("BIZ") == "9M"
    assert not biz9m or sfler, "BIZ=9M only with KARSI=sf:"
    dokuz9 = R.Dokuz().to(dev).eval() if biz9m else None
    sec_biz = hamle_secici(M, ep_biz)
    sec_kar = hamle_secici(kmod, ep_kar) if karsi and not sfler else None

    oyunlar = []
    for i, izi in enumerate(A):
        for beyaz in (True, False):
            b = chess.Board()
            for u in izi:
                b.push_uci(u)
            oyunlar.append(dict(b=b, beyaz=beyaz, son=None, acilis=i))

    hakemler = Queue()
    for _ in range(8):
        e = chess.engine.SimpleEngine.popen_uci(M.STOCKFISH)
        e.configure({"Threads": 1, "Hash": 16})
        hakemler.put(e)

    def hakem(o):
        e = hakemler.get()
        try:
            s = e.analyse(o["b"], chess.engine.Limit(depth=8))["score"].white()
        finally:
            hakemler.put(e)
        cp = s.score(mate_score=100000)
        if abs(cp) > 1300:
            o["son"] = (1 if cp > 0 else -1), "HAKEM"

    def sf_oyna(o):
        e = sfler.get()
        try:
            return o, e.play(o["b"], chess.engine.Limit(time=0.1), game=o["acilis"] * 2 + o["beyaz"]).move
        finally:
            sfler.put(e)

    t, tur = time.time(), 0
    with ThreadPoolExecutor(8) as havuz:
        while True:
            acik = [o for o in oyunlar if o["son"] is None]
            if not acik:
                break
            bizde = [o for o in acik if (o["b"].turn == chess.WHITE) == o["beyaz"]]
            onda = [o for o in acik if (o["b"].turn == chess.WHITE) != o["beyaz"]]
            hamleler = []
            if bizde and biz9m:
                hamleler += list(zip(bizde, dokuz_hamleler(dokuz9, [o["b"] for o in bizde], dev, tekrar_ayari)))
            elif bizde:
                hamleler += list(zip(bizde, sec_biz(model, [o["b"] for o in bizde], dev)))
            if onda and sfler:
                hamleler += list(havuz.map(sf_oyna, onda))
            elif onda:
                tahtalar = [o["b"] for o in onda]
                hamleler += list(zip(onda, sec_kar(kmodel, tahtalar, dev) if karsi
                                     else dokuz_hamleler(dokuz, tahtalar, dev, tekrar_ayari)))
            for o, m in hamleler:
                o["b"].push(m)
                o["son"] = bitti_mi(o["b"])
            list(havuz.map(hakem, [o for o in acik if o["son"] is None]))
            tur += 1
            if tur % 25 == 0:
                print(f"round {tur}: open games {sum(o['son'] is None for o in oyunlar)} | {time.time() - t:.0f} s", flush=True)
    while not hakemler.empty():
        hakemler.get().quit()
    while sfler and not sfler.empty():
        sfler.get().quit()

    klasor = os.path.join(BURA, "maclar", ad)
    os.makedirs(klasor, exist_ok=True)
    say, neden, puanlar = {"g": 0, "b": 0, "m": 0}, {}, []
    for n, o in enumerate(oyunlar):
        r, sebep = o["son"]
        k = "b" if r == 0 else "g" if (r == 1) == o["beyaz"] else "m"
        say[k] += 1
        neden[sebep] = neden.get(sebep, 0) + 1
        puanlar.append({"g": 1.0, "b": 0.5, "m": 0.0}[k])
        oyun = chess.pgn.Game.from_board(o["b"])
        rakip_ad = karsi.split(":", 1)[0] if karsi else "DeepMind 9M"
        oyun.headers.update({"White": f"Mert-sonsuz {ad}" if o["beyaz"] else rakip_ad,
                             "Black": rakip_ad if o["beyaz"] else f"Mert-sonsuz {ad}",
                             "Result": "1/2-1/2" if r == 0 else "1-0" if r == 1 else "0-1", "Termination": sebep})
        with open(os.path.join(klasor, f"oyun_{n:03d}.pgn"), "w", encoding="utf-8", newline="\n") as f:
            f.write(str(oyun) + "\n")
    skor = sum(puanlar) / len(puanlar)
    if sfler and 0 < skor < 1:
        import math
        print(f"Elo estimate (SF {karsi[3:]} ladder): {int(karsi[3:]) - 400 * math.log10(1 / skor - 1):.0f}", flush=True)
    ozet = dict(ad=ad, ckpt=ckpt, modul=M.__name__, tohum=tohum, acilis=n_acilis, rakip=karsi or ("yayin" if tekrar_ayari else "ham"),
                say=say, neden=neden, skor=skor, puanlar=puanlar, ep="duz" if ep_biz else "eski")
    with open(os.path.join(BURA, "maclar", ad + ".json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(ozet, f, ensure_ascii=False)
    print(f"RESULT {ad}: {len(puanlar)} games | {say['g']}W {say['b']}D {say['m']}L | score {100 * skor:.1f}% | "
          f"opponent {ozet['rakip']} | {time.time() - t:.0f} s | {neden}", flush=True)


if __name__ == "__main__":
    main()
