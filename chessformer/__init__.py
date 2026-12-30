"""ChessFormer: a chess policy/value network on the MertFormer Build30 trunk.

Layout
------
``arch/``        mirrored canonical layers (see arch/__init__ and the parity tests)
``board.py``     tokenization, 4208-move UCI vocabulary, value binning
``model.py``     trunk + factorized policy head + HL-Gauss value head
``data/``        streaming download -> packed memmap shards -> dataset
``train.py``     resume-safe training loop
``profiling.py`` measured step-time attribution and A/B harness
``eval/``        holdout, Lichess puzzles, Stockfish UCI_Elo ladder
``pipeline.py``  end-to-end orchestration
``gui/``         local web dashboard
"""

__version__ = "1.0.0"

from .board import (  # noqa: F401
    ID_TO_MOVE,
    MOVE_TO_ID,
    MOVE_VOCAB,
    MOVE_VOCAB_HASH,
    VOCAB_SIZE,
)

__all__ = [
    "__version__",
    "MOVE_VOCAB",
    "MOVE_TO_ID",
    "ID_TO_MOVE",
    "VOCAB_SIZE",
    "MOVE_VOCAB_HASH",
]
