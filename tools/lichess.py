# -*- coding: utf-8 -*-
"""One record of the Lichess evaluation database → one training position.

Record: {"fen": 4-field FEN, "evals": [{"depth", "knodes", "pvs": [{"cp" | "mate", "line"}]}]}.
cp and mate are from White's point of view (checked against material on 3,189 positions: the white reading
agrees with the material sign 69% of the time, the side-to-move reading 50%); they are flipped here when
Black is to move. The source FENs have no clocks.
"""
import math
import os
import sys
from hashlib import blake2b

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tahta as TB  # noqa: E402

VALUE_LEVELS = 1024            # win probability stored per position (uint16)
MAX_PV = 4                     # width of the soft policy target
SPLIT_BUCKETS = 10_000


def make_split_fn(train, val, test):
    """Split by a hash of the position, so a repeated FEN can never land in two splits."""
    total = max(1, train + val + test)
    test_max = max(1, round(SPLIT_BUCKETS * test / total))
    val_max = min(test_max + max(1, round(SPLIT_BUCKETS * val / total)), SPLIT_BUCKETS - 1)

    def split(key):
        b = int.from_bytes(blake2b(key, digest_size=8).digest(), "big") % SPLIT_BUCKETS
        return "test" if b < test_max else "val" if b < val_max else "train"

    return split


class Position:
    __slots__ = ("piece_ids", "meta", "pv_ids", "pv_weights", "legal_ids", "win_prob", "depth", "key")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def parse_record(record, min_depth=12, max_pvs=4, soft_tau=0.03):
    """Position, or None when the record is unusable. The deepest analysis wins (knodes break ties)."""
    fen = record.get("fen")
    if not isinstance(fen, str):
        return None
    try:
        board = chess.Board(fen)
    except Exception:
        return None
    evals = record.get("evals") or []
    if not isinstance(evals, list) or not evals:
        return None
    best = max(evals, key=lambda e: (int(e.get("depth", 0) or 0), int(e.get("knodes", 0) or 0)))
    depth = int(best.get("depth", 0) or 0)
    pvs = best.get("pvs") or []
    if depth < min_depth or not isinstance(pvs, list) or not pvs:
        return None
    legal = list(board.legal_moves)
    if not legal:
        return None
    legal_uci = {m.uci() for m in legal}
    white = board.turn == chess.WHITE

    scores = {}
    for pv in pvs[: max(1, max_pvs)]:
        if not isinstance(pv, dict):
            continue
        line = pv.get("line")
        if not isinstance(line, str) or not line:
            continue
        first = line.split(" ", 1)[0]
        if first not in legal_uci:
            continue
        if pv.get("mate") is not None:
            p = TB.mate_to_win_prob(int(pv["mate"]))
        elif pv.get("cp") is not None:
            p = TB.cp_to_win_prob(float(pv["cp"]))
        else:
            continue
        p = p if white else 1.0 - p
        move = TB.MOVE_TO_ID.get(first)
        if move is not None and (move not in scores or p > scores[move]):
            scores[move] = p
    if not scores:
        return None
    items = sorted(scores.items(), key=lambda kv: -kv[1])[:MAX_PV]

    # soft target: weight falls exponentially with the win probability lost against the best line
    top = items[0][1]
    raw = np.array([math.exp((p - top) / max(1e-3, soft_tau)) for _, p in items], dtype=np.float64)
    weights = (raw / raw.sum()).astype(np.float32)

    piece_ids, meta, flipped = TB.encode_position(board, legal_move_count=len(legal))
    pv_ids = np.full(MAX_PV, -1, dtype=np.int16)
    pv_weights = np.zeros(MAX_PV, dtype=np.float32)
    for slot, ((move, _), w) in enumerate(zip(items, weights)):
        pv_ids[slot] = np.int16(TB.MOVE_MIRROR[move] if flipped else move)
        pv_weights[slot] = w
    return Position(piece_ids=piece_ids, meta=meta, pv_ids=pv_ids, pv_weights=pv_weights,
                    legal_ids=TB.legal_move_ids(board, flipped=flipped), win_prob=float(top), depth=depth,
                    key=" ".join(fen.split(" ")[:4]).encode("utf-8"))
