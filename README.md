# Mert-sonsuz (Mert∞)

**A 3-million-parameter chess network that picks its move in a single forward pass, trained in 28 minutes on
one laptop GPU.** No search, no engine at play time.

The goal is to beat DeepMind's published 9M searchless chess model head to head under that budget.
**We are not there yet.** Under the 28-minute budget the model scores 7.8% over 800 games. A larger version, still smaller than
the 9M and still one pass per move, trained for ten hours on the same laptop and scores **27.8%**, roughly 166 Elo behind. This repository holds the model, the
training code, the match harness and the records, so that every number can be checked.

## Long run (31 December 2026, version 0.66)

| Test | Result | Record |
|---|---|---|
| vs DeepMind 9M, its own settings, 800 games | **27.8% ± 2.4** (94 W, 256 D, 450 L) | [results/long_run](results/long_run/) |
| vs our 28-minute model below, 1,200 games | 74.3% (665 W, 454 D, 81 L) | [results/long_run](results/long_run/) |
| vs Stockfish `UCI_Elo 2000`, 100 ms, 200 games | 91.0%, about 2402 on that ladder | [results/long_run](results/long_run/) |
| Mean winning-chance lost per move (5,000 positions) | 1.69 points (28-minute model 2.54, DeepMind 9M 1.29) | `tools/pismanlik.py` |

The 9M row is the corrected rematch: the match code had run the network with a different `rms_norm` constant than training, and the first
reading with that constant was 26.7% ([RULES.md](RULES.md)). The next two rows still carry the old constant and are rerun tonight.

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

| | Mert∞ 0.38 | DeepMind 9M |
|---|---|---|
| Parameters | 2,979,516 | 8,954,240 |
| Forward passes per move | 1 | one per legal move |
| Training | 28 minutes, RTX 4060 Laptop (8 GB), about 12M positions | 10M steps of 4,096 examples on TPUs |
| Input | 64 squares, castling, en passant | FEN characters and the candidate move |

**Note on the opponent.** `rakip9m.py` is our PyTorch port of DeepMind's published weights. On their puzzle set it
scores 86.20% with the weights used in our matches (86.38% with their averaged weights); their paper reports
88.9%, and we have not found the cause. Read "9M" here as "the published weights, as run by this port".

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

# the 28-minute network behind the table above
export MERT_SIZE=s
python data.py
python saflik.py mert_sonsuz    # purity check
python mert_sonsuz.py --egit --butce 1680 --parti 1024 --lr 6e-3 --ogretmen "" --ckpt mert.pt
python rakip9m.py --download    # DeepMind's published weights
MERT=mert_sonsuz ACILIS=200 python mac.py mert.pt run1   # matches against 9M
python tools/puzzles.py --download && python tools/puzzles.py mert.pt
```

PowerShell uses `$env:STOCKFISH="..."` instead of `export`.

**Reproducibility.** The full data set and the 28-minute recipe are what produced the table. `--small` only
proves the pipeline runs. Trained weights are not in the repository, and training is limited by time, not by steps,
so expect small differences. Since version 0.66 the positions are drawn more evenly than in the 0.38 run. The data file used was 1,184,094,867 bytes
(sha256 starting `379bb89b39947b78`); Lichess replaces its file every month.

## Layout
| Path | What it is |
|---|---|
| `run.py` | everything in one command |
| `mert_sonsuz.py` | model and training, one file; `mert_sonsuz_s.py` is its small size as a module |
| `label_leela.py` | teacher labels for training (separate program, GPL-3.0-or-later) |
| `tahta.py` | board encoding and move vocabulary |
| `data.py`, `tools/` | training data (packing, castling fix, move labels), puzzles, regret, sampling |
| `mac.py` | matches against 9M, Stockfish or another of our models |
| `rakip9m.py` | DeepMind's published 9M in PyTorch |
| `rakip_dm.py` | DeepMind's published methods, trained on our budget ([rules](RULES.md), test B) |
| `saflik.py`, [`PURITY.md`](PURITY.md) | the purity rules and their automatic check |
| [`RULES.md`](RULES.md) | how each result is judged, written before the run |
| `openings/`, `results/` | the openings and match records behind the numbers |

Identifiers are Turkish: `egit` train, `butce` time budget (s), `mac` match, `saflik` purity, `rakip`
opponent, `acilis` opening, `tahta` board, `veri` data.

## What worked and what did not
Each idea got a pass/fail rule written before it was run.

**Kept:** position-dependent attention templates, a much higher learning rate, a lower value-loss weight, the
future-board and reply targets, sampling positions by game phase, and fixing a data bug that had silently
removed every castling move from the targets. Since then: labels from a stronger network, smaller batches and the softened
extra target.

**Dropped** (did not clear the bar): training on per-move values (several forms), per-move tokens, looping
the middle layers for "longer thinking", extra puzzle data, hard-position resampling, wider or deeper
variants at this time budget, most optimizer tweaks, self-play style data, two kinds of blunder penalties, copying the teacher's
inner view of the board, and a final polish with engine-scored moves.

## Credits
Ideas and data this builds on: DeepMind's *Amortized Planning with Large-Scale Transformers* and the
[`searchless_chess`](https://github.com/google-deepmind/searchless_chess) code and weights (Apache 2.0 /
CC-BY 4.0), Geometric Attention Bias, Muon, HL-Gauss, the softened policy target of KataGo, the
[Leela Chess Zero](https://lczero.org/) network BT3 as the teacher of the long run, and the [Lichess database](https://database.lichess.org/)
(CC0). The code was written with Claude. This project is not affiliated with Google, DeepMind or Anthropic.

## Licence
© 2026 Mert Yünlü. **All rights reserved.** Shared privately for review; see [`LICENSE`](LICENSE).
