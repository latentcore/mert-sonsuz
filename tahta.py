# -*- coding: utf-8 -*-
"""Board encoding and move vocabulary (no torch; shared by the model, the match code and the data tools).

The network always sees the position from the side to move: when Black moves, the board is mirrored
vertically and the colours are swapped, and move ids are mirrored back after the network has chosen.
"""
import math

import chess
import numpy as np

# 12 meta columns are stored per position; the network reads only columns 1-5 (castling rights, en passant
# file). Columns 0 and 6-11 (side, clocks, check, legal move count, material) are kept for the packed data
# format and never reach the network; saflik.py proves it.
META_CARDINALITIES = (2, 2, 2, 2, 2, 9, 16, 32, 2, 32, 40, 40)


# ------------------------------------------------------------------ move vocabulary (4208 moves)
def _vocabulary():
    moves = [chess.square_name(a) + chess.square_name(b) for a in chess.SQUARES for b in chess.SQUARES if a != b]
    for f in range(8):
        for d in (-1, 0, 1):
            if 0 <= f + d < 8:
                for p in "qrbn":
                    moves.append(chess.square_name(chess.square(f, 6)) + chess.square_name(chess.square(f + d, 7)) + p)
                    moves.append(chess.square_name(chess.square(f, 1)) + chess.square_name(chess.square(f + d, 0)) + p)
    return moves


MOVE_VOCAB = _vocabulary()
MOVE_TO_ID = {u: i for i, u in enumerate(MOVE_VOCAB)}
ID_TO_MOVE = dict(enumerate(MOVE_VOCAB))
VOCAB_SIZE = len(MOVE_VOCAB)

_PROMO = {None: 0, chess.QUEEN: 1, chess.ROOK: 2, chess.BISHOP: 3, chess.KNIGHT: 4}
_moves = [chess.Move.from_uci(u) for u in MOVE_VOCAB]
MOVE_FROM_SQ = np.array([m.from_square for m in _moves], dtype=np.int64)
MOVE_TO_SQ = np.array([m.to_square for m in _moves], dtype=np.int64)
MOVE_PROMO = np.array([_PROMO[m.promotion] for m in _moves], dtype=np.int64)
MOVE_MIRROR = np.array([MOVE_TO_ID[chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square),
                                              promotion=m.promotion).uci()] for m in _moves], dtype=np.int64)


# ------------------------------------------------------------------ position
def piece_to_id(piece):
    """0 empty, 1-6 white P N B R Q K, 7-12 black."""
    if piece is None:
        return 0
    return piece.piece_type + (0 if piece.color == chess.WHITE else 6)


def _material(board, color):
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return min(39, sum(len(board.pieces(t, color)) * v for t, v in values.items()))


def encode_position(board, legal_move_count=None):
    """(pieces[64] int8, meta[12] int8, flipped) from the side to move."""
    flipped = board.turn == chess.BLACK
    view = board.mirror() if flipped else board
    if legal_move_count is None:
        legal_move_count = board.legal_moves.count()
    pieces = np.fromiter((piece_to_id(view.piece_at(s)) for s in chess.SQUARES), dtype=np.int8, count=64)
    ep = view.ep_square
    meta = np.array([
        int(view.turn),
        int(view.has_kingside_castling_rights(chess.WHITE)), int(view.has_queenside_castling_rights(chess.WHITE)),
        int(view.has_kingside_castling_rights(chess.BLACK)), int(view.has_queenside_castling_rights(chess.BLACK)),
        0 if ep is None else chess.square_file(ep) + 1,
        0, 0,                                   # clocks: the Lichess data has none, so both sides use 0
        int(view.is_check()), min(31, int(legal_move_count) // 2),
        _material(view, chess.WHITE), _material(view, chess.BLACK),
    ], dtype=np.int8)
    return pieces, meta, flipped


def legal_move_ids(board, flipped=False):
    """Sorted ids of the legal moves in network space."""
    ids = [MOVE_TO_ID[m.uci()] for m in board.legal_moves]
    if flipped:
        ids = [MOVE_MIRROR[i] for i in ids]
    return np.asarray(sorted(ids), dtype=np.int16)


# ------------------------------------------------------------------ win probability (Lichess scale)
_K = 0.00368208            # Lichess centipawn → win% constant
_CP_MAX = 2500.0
_EPS = 1e-4


def cp_to_win_prob(cp):
    p = 1.0 / (1.0 + math.exp(-_K * max(-_CP_MAX, min(_CP_MAX, float(cp)))))
    return min(1.0 - _EPS, max(_EPS, p))


def mate_to_win_prob(mate_in):
    if mate_in == 0:
        return 0.5
    m = 0.995 - min(0.045, 0.0015 * (abs(mate_in) - 1))
    return m if mate_in > 0 else 1.0 - m


def win_prob_to_wdl_class(p, draw_margin=0.10):
    """0 loss, 1 draw, 2 win, side to move."""
    return 0 if p <= 0.5 - draw_margin else 2 if p >= 0.5 + draw_margin else 1
