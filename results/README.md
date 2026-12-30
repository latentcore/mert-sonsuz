# Match records

Model: Mert-sonsuz 0.38 (`ckpt_birlesik2_uzun.pt`), 30 December 2026. Each file holds the settings, the
W/D/L count, how games ended and the score of every game. Openings are in `openings/` (the number is the seed).
Score = (W + D/2) / games. Internal version names (`mert_sonsuz_0_38`, `0_14`) are kept as recorded.

| File | Opponent | Games | W | D | L | Score |
|---|---|---|---|---|---|---|
| `9m_openings7.json` | DeepMind 9M (published weights) | 400 | 5 | 52 | 343 | 7.75% |
| `9m_openings8.json` | DeepMind 9M (published weights) | 400 | 5 | 53 | 342 | 7.88% |
| `stockfish2000_openings7.json` | Stockfish `UCI_Elo 2000`, 100 ms | 200 | 128 | 50 | 22 | 76.5% |
| `previous_best_openings9.json` | our previous best model | 600 | 183 | 296 | 121 | 55.2% |
