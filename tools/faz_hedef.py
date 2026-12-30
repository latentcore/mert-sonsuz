# -*- coding: utf-8 -*-
"""Kendi modellerimizin birbiriyle oynadığı maçlardaki konumların taş sayısı dağılımı (2..32) → faz_hedef.json.
9M maçları kullanılmaz. python faz_hedef.py maclar/a33_karsi_02 [...]"""
import glob
import json
import sys

sys.dont_write_bytecode = True
import chess.pgn
import numpy as np

say = np.zeros(33)
oyun = 0
for d in sys.argv[1:]:
    assert "9m" not in d.lower() and "9M" not in d, "9M maçı alınmaz"
    for f in glob.glob(d + "/oyun_*.pgn"):
        with open(f, encoding="utf-8") as fh:
            g = chess.pgn.read_game(fh)
        b = g.board()
        for mv in g.mainline_moves():
            say[len(b.piece_map())] += 1
            b.push(mv)
        oyun += 1
assert say.sum() > 10_000, f"az konum: {say.sum()}"
p = say / say.sum()
json.dump(dict(kaynak=sys.argv[1:], oyun=oyun, konum=int(say.sum()), p=p.tolist()), open("faz_hedef.json", "w"), indent=0)
print(f"{oyun} oyun, {int(say.sum()):,} konum → faz_hedef.json")
