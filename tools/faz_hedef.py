# -*- coding: utf-8 -*-
"""Piece-count distribution (2..32) of the positions in games between our own models → faz_hedef.json, the target
of the phase sampling. Games against 9M are not used. python tools/faz_hedef.py maclar/<name> [...]"""
import glob
import json
import sys

sys.dont_write_bytecode = True
import chess.pgn
import numpy as np

say = np.zeros(33)
oyun = 0
for d in sys.argv[1:]:
    assert "9m" not in d.lower(), "games against 9M are not used"
    for f in glob.glob(d + "/oyun_*.pgn"):
        with open(f, encoding="utf-8") as fh:
            g = chess.pgn.read_game(fh)
        b = g.board()
        for mv in g.mainline_moves():
            say[len(b.piece_map())] += 1
            b.push(mv)
        oyun += 1
assert say.sum() > 10_000, f"too few positions: {say.sum()}"
p = say / say.sum()
json.dump(dict(kaynak=sys.argv[1:], oyun=oyun, konum=int(say.sum()), p=p.tolist()), open("faz_hedef.json", "w"), indent=0)
print(f"{oyun} games, {int(say.sum()):,} positions → faz_hedef.json")
