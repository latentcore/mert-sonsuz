# Purity contract

The claim is only worth something if the network does the work. These rules are fixed before any match.

## During a game
1. The network looks at the position **once**; the highest scoring legal move is played.
2. No search, no MCTS, no trying moves on a board, no engine, no opening book, no tablebase, no repetition
   check, no hand-written move filter.
3. Inputs are only: piece placement (from the side to move), castling rights, en passant file.
   Nothing computed from the rules (in check, number of legal moves, material, threat maps).
4. A move's score may not depend on which other moves are legal.

## In a comparison
5. The opponent (DeepMind 9M) plays with its own published settings: the repetition setting and the
   tournament ending rules from DeepMind's repository (`mac.py`). Our model gets no repetition
   setting. Stockfish only ends games that are already decided (|eval| > 13 pawns) and never chooses a move
   for either side.
6. A verdict is given on openings never used during development; the rule is written before the match;
   code, weights and game records are opened together with the claim.

## In training (declared)
Targets come from Stockfish evaluations in the public Lichess database (DeepMind's 9M was also trained on
Stockfish targets). The compute spent to create those evaluations is not ours and is not counted in our
30 minutes.

The long run of 31 December learns its move choices from a teacher instead: the move distributions of a Leela Chess Zero network
(BT3), written once for the training positions on the same laptop (about 100 minutes, reported separately). The value, future-board and
reply targets still come from the Lichess evaluations. Nothing from Google is used: no data, weights, hardware or teacher. The teacher is
never consulted during a game.

## Open point
Ray transmittance: the architecture knows which squares lie between two squares and learns how much each
piece blocks them. It is not a move rule and not search, but 9M does not have it.

## Check
    python saflik.py mert_sonsuz
runs rules 1-4 automatically. A version that fails is not used.
