# -*- coding: utf-8 -*-
"""DeepMind's published 9M searchless model (searchless_chess, weights CC-BY 4.0), ported to PyTorch: the opponent.
It is never used as a teacher. Tokenizer, move vocabulary and architecture follow google-deepmind/searchless_chess
(Apache 2.0). No search and no engine; the repetition setting of DeepMind's engine is applied in mac.py.

The port scores 86.2% on DeepMind's puzzles with the published `params` weights (used in matches) and 86.4% with
`params_ema`; the paper reports 88.9% (tools/puzzles.py).

python rakip9m.py --download        fetch DeepMind's published 9M weights (66 MB)
python rakip9m.py --sina            sanity positions
python rakip9m.py --bulmaca 500     Lichess puzzles (LICHESS_BULMACA=<lichess_db_puzzle.csv.zst>)"""
import argparse
import io
import json
import math
import os
import random
import sys
import time

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.abspath(__file__))
AGIRLIK = os.path.join(BURA, "rakip_9M", "indirilen", "9M", "6400000", "params")
URL = "https://storage.googleapis.com/searchless_chess/checkpoints/9M.zip"


def indir():
    """DeepMind'ın yayınladığı 9M ağırlığını kendi adresinden indirip açar."""
    import urllib.request
    import zipfile
    hedef = os.path.join(BURA, "rakip_9M", "indirilen")
    os.makedirs(hedef, exist_ok=True)
    zipyol = os.path.join(hedef, "9M.zip")
    if not os.path.isfile(zipyol):
        print("downloading", URL, flush=True)
        urllib.request.urlretrieve(URL, zipyol + ".part")
        os.replace(zipyol + ".part", zipyol)
    with zipfile.ZipFile(zipyol) as z:
        z.extractall(hedef)
    assert os.path.isdir(AGIRLIK), AGIRLIK
    print("ready:", AGIRLIK, flush=True)


import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

HARF = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
        'p', 'n', 'r', 'k', 'q', 'P', 'B', 'N', 'R', 'Q', 'K', 'w', '.']
HI = {c: i for i, c in enumerate(HARF)}


def jetonla(fen):
    tahta, taraf, rok, gecerken, yarim, tam = fen.split(' ')
    d = []
    for c in taraf + tahta.replace('/', ''):
        d.extend([HI['.']] * int(c) if c in '12345678' else [HI[c]])
    d.extend([HI['.']] * 4 if rok == '-' else [HI[c] for c in rok] + [HI['.']] * (4 - len(rok)))
    d.extend([HI['.']] * 2 if gecerken == '-' else [HI[c] for c in gecerken])
    for s in (yarim, tam):
        d.extend(HI[c] for c in s + '.' * (3 - len(s)))
    assert len(d) == 77, fen
    return d


def _hamleler():
    tum, b = [], chess.BaseBoard.empty()
    for k in range(64):
        sonraki = []
        b.set_piece_at(k, chess.Piece.from_symbol('Q'))
        sonraki += b.attacks(k)
        b.set_piece_at(k, chess.Piece.from_symbol('N'))
        sonraki += b.attacks(k)
        b.remove_piece_at(k)
        tum += [chess.square_name(k) + chess.square_name(s) for s in sonraki]
    for r, nr in (('2', '1'), ('7', '8')):
        for i, f in enumerate('abcdefgh'):
            tum += [f'{f}{r}{f}{nr}' + p for p in 'qrbn']
            if f > 'a':
                tum += [f'{f}{r}{"abcdefgh"[i - 1]}{nr}' + p for p in 'qrbn']
            if f < 'h':
                tum += [f'{f}{r}{"abcdefgh"[i + 1]}{nr}' + p for p in 'qrbn']
    return {m: i for i, m in enumerate(tum)}


HAMLE = _hamleler()
assert len(HAMLE) == 1968


class Dokuz(torch.nn.Module):
    def __init__(self, yol=AGIRLIK):
        super().__init__()
        import tensorstore as ts
        kv = ts.KvStore.open({'driver': 'ocdbt', 'base': {'driver': 'file', 'path': yol}}).result()
        adlar = sorted({k.decode().rsplit('/', 1)[0] for k in kv.list().result() if k.decode().endswith('.zarray')})
        self.n_param = 0
        for a in adlar:
            z = ts.open({'driver': 'zarr', 'kvstore': {'driver': 'ocdbt', 'base': {'driver': 'file', 'path': yol}, 'path': a + '/'}},
                        open=True).result()
            t = torch.from_numpy(np.array(z.read().result()))
            self.n_param += t.numel()
            self.register_buffer(a.replace('/', '__').replace('.', '__'), t)

    def w(self, ad):
        return getattr(self, ad)

    def ln(self, x, i):
        ad = 'layer_norm' + (f'_{i}' if i else '')
        return F.layer_norm(x, (256,), self.w(ad + '__scale'), self.w(ad + '__offset'), 1e-5)

    @torch.no_grad()
    def forward(self, jeton):                                  # (B, 79) sağa kaydırılmış girdi
        x = self.w('embed__embeddings')[jeton] * 16.0 + self.w('embed_1__embeddings')[None]
        B, T = jeton.shape
        for i in range(8):
            y = self.ln(x, 2 * i)
            a = 'multi_head_dot_product_attention' + (f'_{i}' if i else '') + '__linear'
            q, k, v = ((y @ self.w(a + s + '__w')).view(B, T, 8, 32).transpose(1, 2) for s in ('', '_1', '_2'))
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, 256)
            x = x + o @ self.w(a + '_3__w')
            y = self.ln(x, 2 * i + 1)
            L = lambda n: self.w('linear' + (f'_{n}' if n else '') + '__w')  # noqa: E731
            x = x + (F.silu(y @ L(3 * i)) * (y @ L(3 * i + 1))) @ L(3 * i + 2)
        return self.ln(x[:, -1], 16) @ self.w('linear_24__w') + self.w('linear_24__b')

    @torch.no_grad()
    def puanlar(self, tahta):
        """Her yasal hamlenin beklenen kazanma olasılığı."""
        L = list(tahta.legal_moves)
        fen = jetonla(tahta.fen())
        dev = self.w('embed__embeddings').device
        g = torch.tensor([[0] + fen + [HAMLE[m.uci()]] for m in L], device=dev)
        p = self.forward(g).float().softmax(-1)
        orta = (torch.arange(128, device=dev) + 0.5) / 128
        return L, p @ orta

    def sec(self, tahta):
        L, v = self.puanlar(tahta)
        return L[int(v.argmax())]


def bulmacalar(n):
    import zstandard
    yol = os.environ.get('LICHESS_BULMACA', 'lichess_db_puzzle.csv.zst')
    with open(yol, 'rb') as ham:
        t = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(ham, read_across_frames=True), encoding='utf-8')
        t.readline()
        havuz = [t.readline() for _ in range(200_000)]
    return [s.split(',')[1:3] for s in random.Random(42).sample(havuz, n)]


def coz(sec, P):
    dogru = 0
    for fen, hamleler in P:
        H = hamleler.split()
        b = chess.Board(fen)
        b.push_uci(H[0])
        ok = True
        for i in range(1, len(H), 2):
            m = sec(b)
            if m.uci() != H[i]:
                b.push(m)
                ok = b.is_checkmate()  # Lichess kuralı: her mat doğru sayılır
                break
            b.push(m)
            if i + 1 < len(H):
                b.push_uci(H[i + 1])
        dogru += ok
    return dogru / len(P)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('--sina', action='store_true')
    ap.add_argument('--bulmaca', type=int, default=0)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--download', action='store_true')
    a = ap.parse_args()
    if a.download:
        indir()
        sys.exit(0)
    dev = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    if dev.type == 'cpu':
        torch.set_num_threads(2)
    t = time.time()
    d = Dokuz().to(dev)
    print(f'9M yüklendi: {d.n_param:,} parametre, {time.time() - t:.0f} sn, {dev}', flush=True)
    if a.sina:
        for ad, fen in (('tek hamlede mat', '6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1'),
                        ('bedava vezir', 'rnb1kbnr/pppp1ppp/8/4p1q1/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3'),
                        ('başlangıç', chess.STARTING_FEN)):
            b = chess.Board(fen)
            L, v = d.puanlar(b)
            s = sorted(zip(v.tolist(), [b.san(m) for m in L]), reverse=True)[:3]
            print(ad, '→', ', '.join(f'{m} %{100 * p:.0f}' for p, m in s), flush=True)
    if a.bulmaca:
        P = bulmacalar(a.bulmaca)
        for ad, sec, n in [('9M', d.sec, d.n_param)]:
            t = time.time()
            r = coz(sec, P)
            print(f'{ad}: {n:,} parametre | {len(P)} bulmacada birebir %{100 * r:.1f} | {time.time() - t:.0f} sn', flush=True)
