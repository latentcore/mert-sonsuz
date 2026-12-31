# -*- coding: utf-8 -*-
"""Multiply-adds per move: this network (one forward pass) against DeepMind's 9M (one pass per legal move).

python tools/compute.py <folder of match PGNs> [<folder> ...]
The average number of legal moves is taken from the positions of those games where the 9M model was to move.
Counted with torch's FlopCounterMode (matrix products and attention); embedding lookups and additions are not multiply-adds."""
import glob
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess  # noqa: E402
import chess.pgn  # noqa: E402
import torch  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import mert_sonsuz as M  # noqa: E402
import rakip9m as R  # noqa: E402


def macs(fn):
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as f:   # plain attention so that it is counted
        fn()
    ops = {str(k).split(".")[-1]: v for k, v in f.get_flop_counts().get("Global", {}).items()}
    return f.get_total_flops() / 2, ops


def legal_average(folders):
    n, total, games = 0, 0, 0
    for folder in folders:
        for path in sorted(glob.glob(os.path.join(folder, "*.pgn"))):
            with open(path, encoding="utf-8") as fh:
                game = chess.pgn.read_game(fh)
            side = chess.WHITE if game.headers.get("White", "").startswith("DeepMind") else chess.BLACK
            board, games = game.board(), games + 1
            for move in game.mainline_moves():
                if board.turn == side:
                    n, total = n + 1, total + board.legal_moves.count()
                board.push(move)
    return total / n, n, games


if __name__ == "__main__":
    avg, positions, games = legal_average(sys.argv[1:])
    dev = torch.device("cpu")
    ours = M.MertSonsuz().eval()
    ours_macs, ours_ops = macs(lambda: M.hamle_sec(ours, chess.Board(), dev))
    nine = R.Dokuz()
    start = chess.Board()
    nine_total, nine_ops = macs(lambda: nine.puanlar(start))
    nine_per_pass = nine_total / start.legal_moves.count()
    print(f"ours: {sum(p.numel() for p in ours.parameters()):,} parameters in the model file, {ours_macs / 1e6:.0f} M multiply-adds per move (one pass) | ops {list(ours_ops)}")
    print(f"9M:   {nine.n_param:,} parameters, {nine_per_pass / 1e6:.0f} M multiply-adds per pass | ops {list(nine_ops)}")
    print(f"legal moves when 9M was to move: {avg:.1f} (mean over {positions:,} positions, {games} games)")
    print(f"9M per move: {nine_per_pass * avg / 1e9:.2f} G | ratio 9M / ours: {nine_per_pass * avg / ours_macs:.0f}x")
