# Mert-sonsuz (Mert∞)

**A chess network that picks its move in a single forward pass, trained from scratch on one laptop GPU.** No search, no engine at
play time.

The goal is to beat DeepMind's published 9M searchless chess model head to head with a smaller network and far less compute.
**It did not get there: the best model scores 33.7%.**

**Status: closed on 1 January 2027.** The results below are final and the repository is not maintained.

| Class | Network | Training on one RTX 4060 Laptop | vs DeepMind 9M, 800 games |
|---|---|---|---|
| 30 minutes | 2,999,009 parameters | 28 minutes, move targets from a Leela network | **11.9%**, about 348 Elo behind |
| One night | 7,624,381 parameters (the 9M has 8,954,240) | 9 h 50 min, move targets from a Leela network | 27.8%, about 166 Elo behind |
| Two runs | the same network, trained further | 18 h 30 min in total | **33.7%**, about 118 Elo behind |

This repository holds the model, the training code, the match harness and the records, so that every number can be checked.
A smaller single-pass network beating the 9M would not be a first on its own ([prior work](#prior-work)); what is measured here is
the budget.

## 30-minute class (1 January 2027, version 0.68)

| Test | Result | Record |
|---|---|---|
| vs DeepMind 9M, its own settings, 800 games | **11.9% ± 1.6** (17 W, 156 D, 627 L) | [results/thirty_minutes](results/thirty_minutes/) |
| vs the earlier 28-minute model 0.38, 1,200 games | 56.9% (437 W, 492 D, 271 L) | [results/thirty_minutes](results/thirty_minutes/) |
| vs Stockfish `UCI_Elo 2000`, 100 ms, 200 games | 82.0% (141 W, 46 D, 13 L), about 2263 on that ladder | [results/thirty_minutes](results/thirty_minutes/) |

From scratch in 1,680 seconds (10.6M positions) with the data, teacher and recipe of the second run. The teacher's labels are not inside the 30 minutes:
they took about 145 minutes on the same card. New best of its class, **not a record**.

## Third stage (1 January 2027): no improvement

The second run's model was trained for 4 h 53 min more (55.0M positions, 23 h 23 min over the three stages). It scores **31.4% ± 2.4** against 9M over 800 games
(105 W, 292 D, 403 L), 52.0% ± 2.0 against the second run's model over 1,200 games and 95.0% against Stockfish 2000
([results/third_stage](results/third_stage/)). The rule asked for more than 33.69% against 9M, so the second run's model stays the best.

## Second run (31 December 2026, version 0.67): the best model

| Test | Result | Record |
|---|---|---|
| vs DeepMind 9M, its own settings, 800 games | **33.7% ± 2.4** (110 W, 319 D, 371 L) | [results/second_run](results/second_run/) |
| vs the first long run below, 1,200 games | 52.5% (353 W, 553 D, 294 L) | [results/second_run](results/second_run/) |
| vs Stockfish `UCI_Elo 2000`, 100 ms, 200 games | 94.2% (179 W, 19 D, 2 L), near the top of that ladder | [results/second_run](results/second_run/) |

It continues from the first run's weights for 8 h 39 min more (95.3M positions, 5 million of them new to it) with a teacher corrected by the engine lines in
the Lichess data. By the rules written before the run ([RULES.md](RULES.md)) this is a new best and **not a record**: a record needs more than 50%, and then
800 more games on unseen openings.

## Long run (31 December 2026, version 0.66)

| Test | Result | Record |
|---|---|---|
| vs DeepMind 9M, its own settings, 800 games | **27.8% ± 2.4** (94 W, 256 D, 450 L) | [results/long_run](results/long_run/) |
| vs our 28-minute model below, 1,200 games | 79.4% (780 W, 345 D, 75 L) | [results/long_run](results/long_run/) |
| vs Stockfish `UCI_Elo 2000`, 100 ms, 200 games | 93.8% (180 W, 15 D, 5 L) | [results/long_run](results/long_run/) |
| Mean winning-chance lost per move (5,000 positions) | 1.69 points (28-minute model 2.54, DeepMind 9M 1.29) | `tools/pismanlik.py` |

The match rows are corrected rematches: the match code had run the network with a different `rms_norm` constant than training. The first
readings with that constant were 26.7%, 74.3% and 91.0% ([RULES.md](RULES.md)).

7,624,381 parameters, 108.9M positions in 9 h 50 min on one RTX 4060 Laptop. (The code here counts 7,614,109: a training-only head from a dropped experiment was removed.) Its move targets come from a Leela network, whose labels took about
100 more minutes on the same card. The rules were committed before the run ([RULES.md](RULES.md)); by them this is a new best and **not a record**.

[Türkçe özet](README.tr.md)

## 28-minute budget (30 December 2026, version 0.38)

| Test | Result | Record |
|---|---|---|
| vs DeepMind 9M, its own settings, 800 games | **7.81%** (10 W, 105 D, 685 L) | [results/](results/) |
| vs Stockfish `UCI_Elo 2000`, 100 ms, 200 games | **76.5%**, about 2205 on that ladder | [results/](results/) |
| vs our previous best, 600 games | 55.2% | [results/](results/) |
| DeepMind's 10,000 puzzles (their counting rule) | **73.89%** (their 9M: 86.20%) | [results/](results/) |
| Top-1 agreement with the engine (validation) | 0.5155 | printed by training |
| Mean winning-chance lost per move (5,000 positions) | 2.54 points | `tools/pismanlik.py` |

The matches use the openings in `openings/`, which were also used while developing the model. They are
measurements, not a claim: a claim would use openings never seen before ([rules](RULES.md)).

The Stockfish ladder numbers are not FIDE Elo and are not comparable with the Elo in DeepMind's paper.

## Side by side

| | Mert∞ 0.38 | Mert∞ 0.67 (best) | DeepMind 9M |
|---|---|---|---|
| Parameters | 2,979,516 | 7,624,381 | 8,954,240 |
| Forward passes per move | 1 | 1 | one per legal move |
| Multiply-adds per move, measured (`tools/compute.py`) | 167 M | 468 M | 18.7 G |
| Training | 28 minutes, RTX 4060 Laptop (8 GB), about 12M positions | 18 h 30 min on the same card, 204M positions in two runs | batches of 4,096 on TPUs; the published checkpoint is from step 6.4M |
| Move targets | the engine lines stored in the Lichess data | the move distribution of a Leela network, in the second run corrected by engine lines | the engine's value of every move |
| Input | 64 squares, castling, en passant | the same | FEN characters and the candidate move |

Per move the 9M model runs once for every legal move (688 M each, 27.2 moves on average where it was to move in our 800 games), so it does
**40 times** the arithmetic of the overnight network and **112 times** that of the 30-minute one.

**Note on the opponent.** `rakip9m.py` is our PyTorch port of DeepMind's published weights. On their puzzle set it
scores 86.20% with the weights used in our matches (86.38% with their averaged weights); their paper reports
88.9%. An independent paper measures the released 9M at 86.2% on the same puzzles (arXiv 2605.19091, Table 2), which suggests
that the gap comes from the released weights rather than from our port. Read "9M" here as "the published weights, as run by
this port".

## How the network works
- One token per square; 8 transformer layers, width 192, 6 heads.
- Attention biases: relative square offset, position-dependent templates (Geometric Attention Bias),
  learned **ray transmittance** (how much each piece blocks a line) and piece-relative geometry.
- From-square x to-square policy head; HL-Gauss value and WDL heads.
- Training-only helpers: the board 4 and 8 plies later, and the opponent's reply.
- Muon for the matrices, AdamW for the rest, weight averaging, cosine schedule, all data kept on the GPU.
- The long run adds: width 320 and 10 heads, move distributions from a stronger network (Leela BT3) as the policy target, and an
  extra training-only head for a softened version of that target.

## Quick start
Needs Python 3.13, an NVIDIA GPU with 8 GB and a [Stockfish](https://stockfishchess.org/download/) binary
(used to generate the balanced openings, to end decided games and as the ladder opponent).

```bash
pip install -r requirements.txt
export STOCKFISH=/path/to/stockfish
export LICHESS_EVAL=/path/to/lichess_db_eval.jsonl.zst   # database.lichess.org, CC0

# the long run, start to finish: data, teacher labels, training, 800 games against 9M (add --small to check the installation)
python run.py --net BT3-768x15x24h-swa-2790000.pb.gz     # the teacher, from lczero.org/play/networks/bestnets

# then the second run: 5 million new positions, the corrected teacher, about 11 more hours
python run.py --net BT3-768x15x24h-swa-2790000.pb.gz --second

# the earlier 28-minute network, without a teacher
export MERT_SIZE=s
python data.py
python saflik.py mert_sonsuz    # purity check
python mert_sonsuz.py --egit --butce 1680 --parti 1024 --lr 6e-3 --ogretmen "" --ckpt mert.pt   # the 0.38 recipe (7.8%)
python rakip9m.py --download    # DeepMind's published weights
MERT=mert_sonsuz ACILIS=200 python mac.py mert.pt run1   # matches against 9M
python tools/puzzles.py --download && python tools/puzzles.py mert.pt
```

PowerShell uses `$env:STOCKFISH="..."` instead of `export`.

**Reproducibility.** The full data set and the recipes in RULES.md are what produced the tables. `--small` only
proves the pipeline runs. Trained weights are not in the repository, and training is limited by time, not by steps,
so expect small differences. Since version 0.66 the positions are drawn more evenly than in the 0.38 run. The data file used was 1,184,094,867 bytes
(sha256 starting `379bb89b39947b78`); Lichess replaces its file every month. The second run's code (`--second`) was checked on the CPU against
the code that produced the run (identical batches, teacher file and network output); it was never run end to end on a GPU.
As a last check the code in this repository replayed the 30-minute model's first 400 games against 9M: 12.0% against the recorded 12.5%, 396 of 400 results the same.

## Layout
| Path | What it is |
|---|---|
| `run.py` | everything in one command |
| `mert_sonsuz.py` | model and training, one file; `mert_sonsuz_s.py` is its small size as a module |
| `label_leela.py` | teacher labels for training (separate program, GPL-3.0-or-later) |
| `tahta.py` | board encoding and move vocabulary |
| `data.py`, `tools/` | training data (packing, castling fix, move labels), puzzles, regret, sampling, the second run's corrected teacher and weight average |
| `mac.py` | matches against 9M, Stockfish or another of our models |
| `rakip9m.py` | DeepMind's published 9M in PyTorch |
| `rakip_dm.py` | DeepMind's published methods, trained on our budget ([rules](RULES.md), test B) |
| `tools/compute.py` | multiply-adds per move, this network against the 9M |
| `saflik.py`, [`PURITY.md`](PURITY.md) | the purity rules and their automatic check |
| [`RULES.md`](RULES.md) | how each result is judged, written before the run |
| `openings/`, `results/` | the openings and match records behind the numbers |
| `faz_hedef.json` | target piece-count mix for sampling, from 1,200 games between two earlier models of ours (`tools/faz_hedef.py`) |

Identifiers are Turkish: `egit` train, `butce` time budget (s), `mac` match, `saflik` purity, `rakip`
opponent, `acilis` opening, `tahta` board, `veri` data.

## What worked and what did not
Each idea got a pass/fail rule written before it was run.

**Kept:** position-dependent attention templates, a much higher learning rate, a lower value-loss weight, the
future-board and reply targets, sampling positions by game phase, and fixing a data bug that had silently
removed every castling move from the targets. Since then: labels from a stronger network, smaller batches and the softened
extra target. The second long run adds that network's move distribution tilted toward the deep engine lines stored in the
Lichess data (it passed its test, see [RULES.md](RULES.md)).

**Dropped** (did not clear the bar): training on per-move values (several forms), per-move tokens, looping
the middle layers for "longer thinking", extra puzzle data, hard-position resampling, wider or deeper
variants at this time budget, most optimizer tweaks, self-play style data, two kinds of blunder penalties, copying the teacher's
inner view of the board, a final polish with engine-scored moves, a multiplicative piece-pair term and a destination-square
reader in attention, and, before the second long run, switching the training-only lessons off late and sampling positions by
how far the model is from its teacher. In the last night, three training-only lessons missed their bars: predicting the opponent's threats (by 0.0003 in KL),
NorMuon, and an extra penalty on the top move.

## Bugs we found in our own pipeline
Each one had changed a number we had reported; the corrected number replaced it.
- The data source writes castling as king takes rook (`e1h1`); our parser dropped those lines, so no model before 0.10 ever castled.
- An early match script ended a game as soon as a repetition could be claimed, which turned many lost games into draws: an early
  score of 20.2% against 9M fell to 1.5% under the correct rules. `mac.py` follows DeepMind's tournament rules instead.
- Training runs in bfloat16 and the matches ran in float32, where PyTorch's default `rms_norm` constant is different. For the
  long-run network this changed 16.8% of its moves; the constant is now written in the code (26.7% became 27.8%).
- The en passant flag was set differently in training and in play; fixed, with no measurable effect.

## Prior work
A 6M-parameter single-pass network, CF-6M, is reported about 100 Elo above DeepMind's 9M in its own tournament (arXiv
2409.12272, Table II); it was trained on a server GPU. Beating the 9M with a smaller network is therefore not new by itself.
What this project measures is how far one consumer laptop GPU gets in 30 minutes, or in one night.

## Credits
Ideas and data this builds on: DeepMind's *Amortized Planning with Large-Scale Transformers* and the
[`searchless_chess`](https://github.com/google-deepmind/searchless_chess) code and weights (Apache 2.0 /
CC-BY 4.0), Geometric Attention Bias, Muon, HL-Gauss, the softened policy target of KataGo, the
[Leela Chess Zero](https://lczero.org/) network BT3 as the teacher of the long run, and the [Lichess database](https://database.lichess.org/)
(CC0). The code was written with Claude. This project is not affiliated with Google, DeepMind or Anthropic.

## Licence
© 2026 Mert Yünlü. **All rights reserved.** Shared privately for review; see [`LICENSE`](LICENSE).
