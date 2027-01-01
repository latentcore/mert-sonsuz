# Records

The records behind the numbers in [README.md](../README.md): the 28-minute model 0.38 (`ckpt_birlesik2_uzun.pt`, 30 December 2026) and the long-run model 0.66 (31 December 2026).

## Matches
Each file holds the settings, the W/D/L count, how games ended and the score of every game. Openings are in
`openings/` (the number is the seed). Score = (W + D/2) / games. Internal version names (`mert_sonsuz_0_38`,
`0_14`) are kept as recorded.

| File | Opponent | Games | W | D | L | Score |
|---|---|---|---|---|---|---|
| `9m_openings7.json` | DeepMind 9M (published weights) | 400 | 5 | 52 | 343 | 7.75% |
| `9m_openings8.json` | DeepMind 9M (published weights) | 400 | 5 | 53 | 342 | 7.88% |
| `stockfish2000_openings7.json` | Stockfish `UCI_Elo 2000`, 100 ms | 200 | 128 | 50 | 22 | 76.5% |
| `previous_best_openings9.json` | our previous best model | 600 | 183 | 296 | 121 | 55.2% |

### 30-minute class, version 0.68 (`thirty_minutes/`)
| File | Opponent | Games | W | D | L | Score |
|---|---|---|---|---|---|---|
| `9m_openings7.json` | DeepMind 9M (published weights) | 400 | 11 | 78 | 311 | 12.5% |
| `9m_openings8.json` | DeepMind 9M (published weights) | 400 | 6 | 78 | 316 | 11.2% |
| `mert038_openings9.json` | Mert∞ 0.38 (28 minutes) | 1,200 | 437 | 492 | 271 | 56.9% |
| `stockfish2000_openings7.json` | Stockfish `UCI_Elo 2000`, 100 ms | 200 | 141 | 46 | 13 | 82.0% |

### Third stage, version 0.67 (`third_stage/`)
| File | Opponent | Games | W | D | L | Score |
|---|---|---|---|---|---|---|
| `9m_openings7.json` | DeepMind 9M (published weights) | 400 | 59 | 132 | 209 | 31.2% |
| `9m_openings8.json` | DeepMind 9M (published weights) | 400 | 46 | 160 | 194 | 31.5% |
| `second_run_openings9.json` | the second run's model | 1,200 | 313 | 623 | 264 | 52.0% |
| `stockfish2000_openings7.json` | Stockfish `UCI_Elo 2000`, 100 ms | 200 | 184 | 12 | 4 | 95.0% |

### Second run, version 0.67 (`second_run/`)
| File | Opponent | Games | W | D | L | Score |
|---|---|---|---|---|---|---|
| `9m_openings7.json` | DeepMind 9M (published weights) | 400 | 55 | 166 | 179 | 34.5% |
| `9m_openings8.json` | DeepMind 9M (published weights) | 400 | 55 | 153 | 192 | 32.9% |
| `first_run_openings9.json` | the first long run (0.66) | 1,200 | 353 | 553 | 294 | 52.5% |
| `stockfish2000_openings7.json` | Stockfish `UCI_Elo 2000`, 100 ms | 200 | 179 | 19 | 2 | 94.2% |

In `long_run/`, files ending in `_corrected` are the rematches of 0.66 with the constant it was trained with.

## DeepMind's 10,000 puzzles (`tools/puzzles.py`)
Their counting rule: every solver move of the line must match; any mate counts. The set is DeepMind's
`puzzles.csv`; the files break the score down by puzzle rating.

| File | Model | Solved | Score |
|---|---|---|---|
| `dm_puzzles_mert038.json` | Mert∞ 0.38 (3M, one forward pass) | 7,389 | 73.89% |
| `dm_puzzles_9m.json` | DeepMind 9M, published weights (used in matches) | 8,620 | 86.20% |
| `dm_puzzles_9m_ema.json` | DeepMind 9M, published averaged weights | 8,638 | 86.38% |

The model names inside the JSON files are those of the script at the time of the run.

## Same-budget duel, test B (results)
300 s arms R1-R4 (DeepMind's methods, our data and time). R4 was rerun after the NaN fix. Score is for the first name.

| Match | Score | W | D | L |
|---|---|---|---|---|
| R1 × R2 | 43.9% | 125 | 101 | 174 |
| R1 × R3 | 37.8% | 112 | 78 | 210 |
| R2 × R3 | 36.9% | 109 | 77 | 214 |
| R1 × R4 | 31.2% | 88 | 74 | 238 |
| R2 × R4 | 31.2% | 89 | 72 | 239 |
| R3 × R4 | 27.4% | 93 | 33 | 274 |
| **signal: Mert∞ 0.38 (300 s) × R4** | 97.6% | 1142 | 58 | 0 |

The signal passed the 75% rule. The full 28-minute duel has not been run yet, so there is no duel claim.

## Training-lesson experiments (5-minute arms unless stated)

| Experiment | Score | W | D | L | Verdict |
|---|---|---|---|---|---|
| 0.44 one-step self-look lesson × 0.38 (300 s) | 48.6% | 300 | 566 | 334 | dead |
| 0.45 two-ply lesson × control | 48.9% | 298 | 577 | 325 | dead |
| 0.46 punishment loss × control | 49.8% | 303 | 590 | 307 | dead |
| 0.47 clean labels (teacher: our own 28-min model) × 0.38 (300 s) | 53.9% | 358 | 577 | 265 | **kept** |
| 0.48 4.86M model (28 min) × best 3M | 48.8% | 274 | 623 | 303 | no gain |
| 0.48 4.86M model (28 min) × DeepMind 9M | 8.1% | 4 | 57 | 339 | info |
| 0.49 half Leela labels × 0.47 | 50.6% | 334 | 547 | 319 | ambiguous |
| 0.49b Leela labels only × 0.49 | 53.4% | 412 | 457 | 331 | better than half |
| 0.49b Leela labels only × 0.47 | 51.9% | 364 | 517 | 319 | ambiguous, rerun as 0.49d (see RULES.md) |
| 0.49d Leela labels on the whole training order × 0.47 (equal terms) | 53.0% | 407 | 459 | 334 | **kept**, narrowly (threshold 52.5%) |
| 0.54 multiplicative piece-pair relation in attention × 0.49d | 47.8% | 353 | 440 | 407 | dead |
| 0.55 each candidate move reads who attacks its destination square × 0.49d | 50.0% | 392 | 417 | 391 | dead |
| 0.56 a quarter of each batch from positions of our own model's games against Stockfish, labelled by Leela × 0.49d | 49.8% | 368 | 458 | 374 | dead |
| polish: fine-tuning on the model's own top moves scored by Stockfish (depth 8) × the same model fine-tuned without it | 50.4% | 293 | 623 | 284 | dead |

## Night of 31 December: judged by a finer ruler (300-second arms)
KL to the teacher's move distribution on 40,960 validation positions, weighted by game phase; *teacher regret* is the probability the
teacher gives its own first move minus the one it gives the model's choice, in points. Lower is better for both. Two identical control
runs differ by 0.0045 in KL, so a change needed 0.009.

| Experiment | KL | Teacher regret | Verdict |
|---|---|---|---|
| control, batch 1,024 | 0.4021 | 10.83 | reference |
| batch 512 | 0.3905 | 10.56 | **kept** |
| softened extra target, batch 1,024 | 0.3944 | 10.62 | not enough alone |
| softened extra target, batch 512 | 0.3809 | 10.27 | **kept** |
| teacher's internal board view as an extra target | 0.4082 | 10.98 | dead |
| future-board and reply lessons switched off | 0.4294 | 11.64 | they stay |

The same ruler on older networks (teacher regret): 28 minutes at learning rate 3e-3 / 6e-3 / 1.2e-2: 9.37 / 9.56 / 9.72; 28 minutes with
2.98M / 4.86M parameters: 9.12 / 9.22.

`mert_sonsuz.py` holds the recipe that survived. The dead versions are described here and in RULES.md but their code is not kept. The Leela
network (BT3) only labels training positions; its page states no terms of use, so the file is not here.

## Long run of 31 December (version 0.66, `long_run/`)
| File | Opponent | Games | W | D | L | Score |
|---|---|---|---|---|---|---|
| `9m_openings7.json` | DeepMind 9M (published weights) | 400 | 32 | 155 | 213 | 27.4% |
| `9m_openings8.json` | DeepMind 9M (published weights) | 400 | 29 | 150 | 221 | 26.0% |
| `mert038_openings9.json` | Mert∞ 0.38 (28 minutes) | 1,200 | 665 | 454 | 81 | 74.3% |
| `stockfish2000_openings7.json` | Stockfish `UCI_Elo 2000` | 200 | 168 | 28 | 4 | 91.0% |
| `9m_openings7_corrected.json` | DeepMind 9M, corrected constant | 400 | 51 | 126 | 223 | 28.5% |
| `9m_openings8_corrected.json` | DeepMind 9M, corrected constant | 400 | 43 | 130 | 227 | 27.0% |

The first four rows were played with the wrong `rms_norm` constant (see RULES.md). With the constant used in training the same weights score
**27.8% ± 2.4** against 9M over the same 800 openings (94 W, 256 D, 450 L); this is the model's number.

Memorisation check: on 40,960 training positions the network picks the teacher's move 74.5% of the time (KL 0.150), on 40,960 positions it
never saw 72.1% (KL 0.171).
