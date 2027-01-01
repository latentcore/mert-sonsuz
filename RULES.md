# Verdict rules

Each rule is committed before the run it judges; the commit time is the proof. Changes made after a run has
started are listed at the bottom, never edited in place.

## Every comparison
- Purity: [PURITY.md](PURITY.md). Mert∞ uses one forward pass per move.
- Matches: `mac.py`, both colours from every opening.
- A **claim** needs at least 800 games on openings never used during development, with the lower 95% bound of our
  score above 50%. Anything else is reported as a measurement.

## Test A: DeepMind's 10,000 puzzles (30 December 2026)
Model: our best so far (0.38, 28-minute run). Counting: DeepMind's rule (every solver move of the line; any mate
counts), as in `tools/puzzles.py`.

Reference points from DeepMind's ablation (9M-size model, 1M training games): behaviour cloning 65.7%, state
value 77.5%, action value 83.3%. Their published 9M, trained on ten times more games, scores 86.2% (the weights
our matches use) and 86.4% (EMA weights) in our port.

| Our score | Reading |
|---|---|
| 83.3% or more | above all three ablation targets |
| 77.5% to 83.3% | above state value and behaviour cloning |
| 65.7% to 77.5% | above behaviour cloning only |
| below 65.7% | above none |

Limits: their ablation used a different data unit and amount (1M games against our ~12M labelled positions), and
puzzle accuracy is not match strength.

## Test B: same-budget duel (30 December 2026)
Question: on the same laptop, with the same training time and the same public data, does Mert∞ beat DeepMind's
published searchless **methods**?

Rival arms, each trained for 300 s on the positions Mert∞ trains on, with the same castling fix:

| Arm | Network | Target | Optimizer |
|---|---|---|---|
| R1 | DeepMind 9M shape (d 256, 8 layers, 8 heads, SwiGLU, FEN characters) | state value | Adam 1e-4 (their setting), batch 1024 |
| R2 | as R1 | state value | Adam 6e-4 |
| R3 | same family, at most 3M parameters | state value | Muon + AdamW (ours) |
| R4 | same family, at most 3M parameters | behaviour cloning | Muon + AdamW (ours) |

Chosen in the rival's favour: HL-Gauss value targets (the paper's best), our learning-rate schedule, weight
averaging and mirror augmentation, and exact results for terminal child positions (their engine has none).
The arms play each other (400 games per pair, opening seed 9); the highest total score is **the rival**.

Playing: the rival follows DeepMind's engine for its target. State value: every legal move is evaluated, the
child's value is flipped, with the published repetition setting. Behaviour cloning: the most likely legal move.

- **Signal:** Mert∞ (300 s) against the rival, 1,200 games, seed 9. 75% or more: go to the duel. 60% to 75%:
  report only. Below 60%: no claim.
- **Duel:** the rival arm retrained for 28 minutes against Mert∞'s 28-minute model, 800 games, opening seed 10
  (generated for this duel, never used before). Claim only if the lower 95% bound is above 50%.

What this would **not** be: beating DeepMind's 9M. That model was trained on thousands of times more data.

## Changes after a run started
- 30 December, test B, arm R1: the first run was stopped before any result. At 1,024 positions per forward pass
  the 9M-size network spilled out of the 8 GB card and crawled, which would have handicapped the rival. The batch
  of 1,024 is now accumulated from two forward passes of 512 (the same update); the chain was restarted.
- 30 December, test B, arm R4: its first run turned into NaN in the first steps. Cause: with an odd head size
  (136 / 8 = 17), torch 2.6's compiled attention backward returns NaN when the residual stream enters the first
  block in float32. Fix: that arm casts the embedding sum to bf16 before the first block (same mathematics, same
  settings). R1 to R3 (even head sizes) are unaffected and are not retrained: a NaN in any of them would have
  spread to every weight through gradient clipping. R4 is retrained for 300 s and its three pairings replayed.
- 30 December, test B, arm R4, follow-up: the bf16 cast above removed the NaN in a one-step check but not in the
  full run (NaN by step 100; stopped after two minutes, before any result). It is replaced by writing out the same
  softmax attention for that arm (odd head size only), checked over several hundred training steps before the
  rerun. Settings unchanged; R1 to R3 use the same code path as before.

## Test C: training lessons (added 30 December, evening)
Versions 0.44 to 0.49b: a change is kept only if it scores at least 52.5% over 1,200 games against its control. These
rules were written in the run scripts before each run; the scripts are not in this repository, so the commit time of
this entry is not proof for them.

### 0.49d (committed before its match result exists)
Written at 21:05 (TR) in the run script, committed while the run was still in progress. The Leela network labels the
whole training order; same order and settings as 0.47, Leela share 1.0; 1,200 games against the 0.47 model
(opening seed 9, 600 openings). At least 52.5%: Leela becomes the teacher of the long run. Otherwise our own model
stays the teacher and the Leela question is closed. Any long run claimed with that teacher says so.

**Result (added after the run):** 53.0% over 1,200 games (407 W, 459 D, 334 L), above the 52.5% line by a narrow
margin (the 95% interval of one such match is about ±2 points). By the rule above, Leela is the teacher of the long run.

### 0.54 and 0.55 (architecture, 30 December evening)
Both against the 0.49d model: same order, same Leela labels, same 300 seconds, 1,200 games (seed 9, 600 openings),
kept only at 52.5% or more. The rules were in the run scripts before the runs but were not committed beforehand.
0.54 (a multiplicative piece-pair relation added to the attention bias): 47.8%, dead. 0.55 (each candidate move reads,
through a learned table, which pieces attack its destination square): 50.0%, dead.

### 0.56 master-apprentice / DAgger (committed before its result exists)
Written at about 22:30 (TR) in the run script and committed before the training starts. Our best 28-minute model
(0.38) plays Stockfish (UCI_Elo 2300 to 2900, 30 ms per move); the first 6 to 12 plies are sampled from its own policy.
Every position the games pass through is kept, except games whose first six plies equal one of the test openings. The
Leela network labels these positions. In a 300-second run, a quarter of every batch (256 of 1,024, weighted by piece
count toward the piece-count mix of our match positions) comes from them; the rest is the same Lichess order as 0.49d.
These positions have no value or continuation target; their policy target is Leela's. Play is unchanged: one forward
pass per move, no search. Rule: 1,200 games against 0.49d (seed 9, 600 openings); at least 52.5% and the method enters
the long run, otherwise it is dead in this form. Any claim that uses these positions says that part of the training
positions come from games of an earlier model of ours against Stockfish, labelled by Leela.

**Result (added after the run):** 49.8% over 1,200 games (368 W, 458 D, 374 L): dead in this form. The apprentice data was
639,407 positions from the games finished by the generator's last checkpoint (7,000 games were planned; it was stopped
there, before any result was seen). Training saw 2,173,952 positions against 2,179,072 for 0.49d. On the Lichess exam:
regret 3.01 against 2.91, best move found 56.9% against 55.9%.

### Long runs (committed before either starts)
Written in the run scripts on 30 December (21:36 and 21:48 TR) and committed here while the training labels are still
being written, before either training run starts.

**2-hour run (0.52).** Our recipe (learning rate 6e-3, value weight 0.2, continuation weights 0.4 and 0.2, piece-count
sampling), Leela labels on the whole training pool (share 1.0), 7,200 seconds on one RTX 4060 laptop, 2.98M parameters.
It becomes our new best only if it scores above 7.81% against 9M over 800 games (opening seeds 7 and 8) and at least
50% against the previous best (0.38) over 1,200 games (seed 9).

**2-hour run, 4.86M model (0.53).** Same recipe, labels and time (batch 512). Size verdict: at least 52.5% against the
3M 2-hour model over 1,200 games means the larger model is used for later long runs.

**Record threshold (both).** If a run scores above 50% against 9M over 800 games, 800 more games are played on an
opening seed never used before (11); it counts only if the 95% lower bound of that score is above 50%. A 2-hour run is
not a 30-minute claim and a 4.86M model is not in the 3M class; time, size and teacher are stated with any claim. The
licence of the Leela network is not verified: its labels are used for our own experiments only until the Leela team has
been asked.

### Night run (committed before any long-run training starts)
Written at about 23:35 (TR) on 30 December, while the training labels were still being written. It replaces the 2-hour
4.86M run above with a 5-hour run (18,000 seconds), chosen by the 2-hour 3M model's score s against 9M (800 games):

| s | Next |
|---|---|
| above 50% | the record procedure above; no night run |
| 35% to 50% | 5 hours with the 3M model (0.52) |
| 12% to 35% | 5 hours with the 4.86M model (0.53, batch 512) |
| below 12%, or a broken run | no night run; the cause is examined first |

Same recipe, labels and matches: 9M over 800 games (seeds 7 and 8), the 2-hour model and the previous best over 1,200
games each (seed 9), Stockfish 2000 over 200 games. The record threshold above applies. A night run is neither a
30-minute nor a 2-hour claim. A night-run model becomes our new best only if its score against 9M over 800 games is
above the current best's and it scores at least 50% against that model over 1,200 games.

### One night run instead (committed before any long-run training starts)
Written at about 23:40 (TR) on 30 December, while labels were still being written. The author wants tonight's attempt to
be as strong as possible, so neither the 2-hour 3M run nor the score-gated 5-hour run above is played. One run replaces
them: the 4.86M model (0.53, batch 512), same recipe and labels, trained until 07:15 (TR) on 31 December (about 7 hours).
Matches: 9M over 800 games (seeds 7 and 8), the previous best (0.38) over 1,200 games (seed 9), Stockfish 2000 over 200
games. New best: above 7.81% against 9M and at least 50% against 0.38. The record threshold above applies. This is not a
30-minute, 2-hour or 3M-class claim.

### Twelve-hour plan instead (committed before any long-run training starts)
Written at about 00:11 (TR) on 31 December, after the training labels were finished. The author moved the deadline to
noon. The one night run above never started: its script stopped at a wrong length check before training. It is replaced by:

1. **Short experiments** until about 02:00, 300 seconds each, same positions, order and labels as 0.49d. They are judged by
   a finer ruler than matches: the KL divergence from the teacher's move distribution on 40,960 held-out validation
   positions, weighted by game phase. Two identical control runs set the noise. A change enters the recipe if its KL beats
   the best recipe so far by more than twice the difference between the controls and its teacher regret (probability the
   teacher gives its own first move minus the one it gives the student's) is not worse. Checked first on nine older
   checkpoints: teacher regret puts all eight earlier match results of this family in the right order or within noise.
2. **Polish lesson**: fine-tuning on the model's own candidate moves, scored by Stockfish at depth 8 (training only). Tested on
   the 28-minute model; kept at 52.5% or more over 1,200 games (seed 9) against the same model fine-tuned equally long without it.
3. **One long run** with the resulting recipe until about 10:00 (TR), then the polish lesson if it was kept. The size is fixed
   before the run starts and stays below the 9M model's 8,954,240 parameters.
4. **Matches**: 9M over 800 games (seeds 7 and 8), the previous best (0.38) over 1,200 games (seed 9), Stockfish 2000 over
   200 games. New best and record thresholds are unchanged (record: above 50%, then 800 more games on seed 11).

**Prior work found while planning.** A 6M-parameter single-pass network, CF-6M (arXiv 2409.12272, Table II), is reported about
100 Elo above DeepMind's 9M model; it was trained on a server GPU. Beating the 9M model with a small network would
therefore not be a first. Any claim here is about the training budget: one consumer laptop GPU, one night. A second paper
(arXiv 2605.19091, Table 2) measures the released 9M model at 86.2% on DeepMind's puzzles, the same as our copy of it.

### Final recipe of the long run (committed before it starts)
Written at 01:18 (TR) on 31 December. The two identical control runs differ by 0.0045 in KL, so a change needs 0.009.

| 300-second experiment | KL to teacher | teacher regret | decision |
|---|---|---|---|
| control (batch 1,024) | 0.4021 | 10.83 | reference |
| 0.49d (same recipe, one day earlier) | 0.3976 | 10.72 | reference |
| teacher's internal board view as an extra target | 0.4082 | 10.98 | dropped |
| batch 512 | 0.3905 | 10.56 | **kept** |
| extra head with a softened teacher target (batch 1,024) | 0.3944 | 10.62 | not enough alone |
| extra head with a softened teacher target + batch 512 | 0.3809 | 10.27 | **kept** (0.0096 better) |
| auxiliary lessons (future board, reply) switched off | 0.4294 | 11.64 | they stay |

**Polish lesson:** dead. After 300 more seconds on the 28-minute model, with half of each batch taken from positions of its own games, it scored 50.4%
(293 wins, 623 draws, 284 losses over 1,200 games) against the same model trained equally long without the lesson. The threshold was 52.5%.

**Learning rate and size** were chosen by measuring the older 28-minute checkpoints with the same ruler (teacher regret,
lower is better): learning rate 3e-3 / 6e-3 / 1.2e-2 gave 9.37 / 9.56 / 9.72; 2.98M / 4.86M parameters gave 9.12 / 9.22.
At 300 seconds the higher rates had won (3e-3: 14.11, 6e-3: 13.79 on the older data; 6e-3: 12.83, 1.2e-2: 12.69 on the corrected data),
so the best rate falls as the run gets longer; the long run uses 3e-3. Stockfish regret of the same three checkpoints points the other
way (2.61 / 2.52 / 2.44), so this choice is a judgement, not a proven gain. The 4.86M network matched the 2.98M one after seeing a
third fewer positions, so with about twenty times the training time the larger size is preferred.

**The run:** 7,624,381 parameters (below the 9M model's 8,954,240), batch 512, learning rate 3e-3 with cosine decay, Leela labels (weight 1.0), value weight 0.2,
auxiliary weights 0.4 / 0.2, phase sampling, softened-target weight 8, until about 11:15 (TR) on 31 December. If the 100-step check runs out of memory
or falls below 3,300 positions per second, the next smaller size (6.32M, then 4.88M) is used with everything else unchanged. If the run is
interrupted it resumes from its last full state; the interruption is reported.
One change was made after the experiments, while reading the whole code before the start: positions are now drawn in passes in which each
appears floor or ceiling of its sampling weight, because the GPU sampler used in the experiments rounds badly at 11 million positions. There is no
polish stage, so training runs until 11:15 instead of 10:00.
Matches and thresholds are the ones written above. If the 800 games against 9M score above 50%, the 800 confirmation games
on seed 11 are played automatically.

**Result (31 December, 11:37):** the run finished without interruption: 108,894,720 positions in 35,444 seconds. Against DeepMind's 9M it scored **26.7%** over 800
games (61 wins, 305 draws, 434 losses; 95% interval 24.5 to 28.9), and 74.3% over 1,200 games against 0.38. By the rules above it is the new best and
not a record; the confirmation games on seed 11 were not played.

### Second long run: measurements first (committed before any of them)
Written at 12:57 (TR) on 31 December. The first long run's student loses 1.69 points per move; its teacher, Leela, loses about 1.03 (2,048
positions). A student cannot be expected to pass its teacher, so the two levers left are a better teacher and more training.
The games against 9M (800, analysed at depth 10) are lost in the middlegame: the lasting drop comes around move 29 (quartiles 21 to 37),
mostly with 13 to 25 pieces on the board.

1. **Corrected teacher.** Lichess stores up to four deep Stockfish lines (depth 12 or more) for every training position. The teacher's
   move distribution is tilted by them: pi'(a) is proportional to pi(a) * exp(lambda * (q(a) - q_best)) for the listed moves; if at least two
   lines are stored, every other move gets at most the factor of the worst listed one; a share epsilon can be moved to the best listed move.
   Grid: lambda 0, 3, 6 and epsilon 0, 0.1. Chosen on the first half of the 10,000 validation positions scored at depth 10, reported on the
   second half. Used only if, there, its first move loses at least 0.10 points less than pure Leela's and the mean KL(pi' || pi) is at most 0.05.
2. **Phase tilt.** If the first long run's KL from the teacher with 13 to 25 pieces is at least 10% above its phase-weighted mean, those
   positions are drawn 1.3 times as often.
3. **Late-stage experiments**, 300 seconds each, all continuing from the first long run's weights (learning rate 1e-3, cosine decay) on the same
   positions, judged by the same ruler as last night (KL from the teacher on 40,960 held-out positions, and teacher regret). Two baselines with
   different random seeds set the noise. A change enters the long run if its KL beats the better baseline by more than twice the difference
   between the baselines, and by at least 0.0010, and its teacher regret is not worse than that baseline's.
   a. the training-only lessons (future board, reply, softened target) switched off at this stage;
   b. positions drawn in proportion to the square root of their KL (factor between 0.3 and 3), measured with the starting weights.
4. **The run.** From the first long run's weights, size unchanged (7,624,381 parameters), 5 million positions the model has never seen added to the
   pool, with the changes that passed, until about 22:30 (TR).
5. **Matches and thresholds.** 9M over 800 games (seeds 7 and 8), the first long run's model over 1,200 games (seed 9), Stockfish 2000 over 200
   games. New best: above 26.7% against 9M and at least 50% against the first long run's model. Record: above 50% against 9M, then 800 more games
   on seed 11 with the 95% lower bound above 50%. Training time is stated as the sum of both runs.

### Correction: the network was played with a different constant than it was trained with (committed before the rematch)
Written at 13:18 (TR) on 31 December. Training runs the network in bfloat16, where PyTorch's `rms_norm` uses 2^-7 as its default epsilon. The match
code ran the same weights in float32, where the default is 1.2e-7. The queries and keys of the long-run network are small, so the constant matters:
on 40,960 held-out positions the network as played chose a different move in 16.8% of them, its teacher regret was 5.66 instead of 4.53, and
over 10,000 positions it lost 1.92 points per move instead of 1.73. The older, shorter-trained networks are barely affected (the 28-minute model
loses 2.57 against 2.55), so the earlier decisions stand. The constant is now written in the model code; in bfloat16 the output is bit for bit the one
used in training.

The first long run's games against 9M are played again with the corrected code, same weights and openings: 800 games, seeds 7 and 8. Both results
are reported, and the corrected one is this model's number whichever is higher. Its games against 0.38 and Stockfish follow with tonight's matches.
Thresholds are unchanged; for the second long run "new best" now means above the corrected score against 9M, and at least 50% against the
corrected first-run model.

**Rematch result:** 27.8% over 800 games (94 wins, 256 draws, 450 losses; 95% interval 25.3 to 30.2), against 26.7% with the wrong constant.

**Measurements done before this note:** the corrected teacher passed (its first move loses 0.79 points instead of 1.01 on the second half, mean KL
0.030, lambda 6, epsilon 0.1). The phase tilt did not: KL with 13 to 25 pieces is 6.9% above the mean, not 10%.

### Final recipe of the second long run (committed before it starts)
Written at 14:03 (TR) on 31 December by the decision script, from the rules above. The two baselines differ by 0.0000 in KL, so a change needed 0.0010.

| 300-second experiment, from the first long run's weights | KL to teacher | teacher regret | decision |
|---|---|---|---|
| baseline, seed 1 | 0.2452 | 5.76 | reference |
| baseline, seed 2 | 0.2452 | 5.75 | reference |
| training-only lessons off | 0.2554 | 6.07 | dropped |
| positions drawn by the square root of their KL | 0.2444 | 5.76 | dropped |

**The run:** starts from the first long run's weights (7,624,381 parameters), pool of 16,105,859 positions (5 million of them never seen), labels from the corrected
teacher, batch 512, learning rate 2e-3 with cosine decay (a judgement, not measured), value weight 0.2, auxiliary weights 0.4 / 0.2, softened-target weight 8, phase
sampling, until 22:45 (TR). It resumes from its last full state if interrupted; interruptions are reported.
After training, weight averages of the two runs' models (0, 15, 30 and 50% of the first) are compared on the 10,000 validation positions scored by Stockfish, and the best one plays;
no match result is used for that choice. Matches and thresholds are the ones written above.

**Result (matches finished 23:12 TR):** 33.7% against 9M over 800 games (110 wins, 319 draws, 371 losses; 95% interval 31.2 to 36.1) and 52.5% over 1,200
games against the corrected first-run model (353 / 553 / 294). Both parts of the "new best" rule are met; the record rule (above 50%) is not, so seed 11 stays
unused. The run ended on time without interruption: 31,156 seconds, 95.3M positions. No weight average helped (validation regret 1.76 points for the second run
alone, 3.76 to 14.28 with 15 to 50% of the first), so the unaveraged model played. Its regret is not better than the first run's 1.73, while the matches are.
Stockfish 2000, 200 games: 94.2%. The first-run model with the corrected constant: 79.4% against 0.38 and 93.8% against Stockfish 2000.
While it was training, copies of three intermediate checkpoints played 40, 20 and 10 games against 9M on seed-7 openings out of curiosity (23.8%, 32.5%, 40.0%);
nothing was decided from them.

### Night of 31 December to 1 January: the 30-minute class, and a third stage only if needed (committed before any of it)
Written at 16:26 (TR) on 31 December, while the second long run is training (started 14:04) and before any of its results. Let *s* be its score against
9M over 800 games (seeds 7 and 8), for the model chosen by the weight-average step.

**30-minute class, played whatever s is.** It starts at 00:30 (TR) on 1 January, after the card has been left free from 23:45.
- Network: the same family at width 192, 6 heads, 8 layers and feed-forward 320; 2,999,009 parameters including training-only heads, 2,949,794 used at play time.
- From scratch, 1,680 seconds of training on the second long run's data and recipe: pool of 16,105,859 positions, corrected teacher, batch 512, learning rate 6e-3
  with warm-up and cosine decay to 2%, value weight 0.2, auxiliary weights 0.4 / 0.2, softened-target weight 8, phase sampling, averaged weights, random seed 1.
  6e-3 is the rate of the earlier 30-minute runs. Batch 512 and the softened target were tested at 300 seconds on the larger network only.
- Not inside the 30 minutes, and stated with any claim: the teacher labels took about 145 minutes on the same laptop GPU.
- Matches: 9M over 800 games (seeds 7 and 8), the previous 30-minute best (0.38) over 1,200 games (seed 9), Stockfish 2000 over 200 games.
- New 30-minute best: above 7.81% against 9M and at least 50% against 0.38. 30-minute record: above 50% against 9M, then 800 more games on seed 11 with the
  95% lower bound (mean game points minus 1.96 standard errors) above 50%.

**Third stage, only if the one-night record does not hold** (s at or below 50%, or the seed-11 lower bound not above 50%). It starts after the 30-minute matches.
- Continues from the model that played the second run's matches, with the same recipe, pool and labels; random seed 3; learning rate warming up to 1e-3 (half the
  second stage's peak; a judgement, not measured) and decaying to 2%; ends at 06:15 (TR) on 1 January.
- The best model at that moment is the second run's if it met the "new best" rule above, otherwise the first long run's (27.75%).
- Matches: 9M over 800 games (seeds 7 and 8), the best model at that moment over 1,200 games (seed 9), Stockfish 2000 over 200 games.
- New best: above that model's score against 9M and at least 50% against it. Record: above 50% against 9M, then 800 more games on seed 11 (seed 12 if seed 11 was
  already used in a confirmation that failed) with the 95% lower bound above 50%.
- Training time is stated as the sum of all three stages.

**If the one-night record holds**, there is no third stage. After the 30-minute matches the same small network is trained for 2 hours (7,200 seconds, same recipe)
and played over 800 games against 9M, 200 against Stockfish 2000 and 1,200 (seed 9) against the 30-minute model. It is the first entry of the 2-hour class; a
record there needs the same thresholds as above.

If the second run's matches do not finish, only the 30-minute class is played. An interrupted run resumes from its last full state and the interruption is
reported. The lab freezes its jobs while a game is open on the machine; frozen time is lost from that run's budget.

### Three training lessons for the night, tested before they enter (committed before the second run's result)
Written at 17:47 (TR) on 31 December, while the second long run is still training and before any of its results. All three act only during training: at play
time the network still makes one forward pass, its play path is unchanged, and the purity tests pass for both new versions.
1. **Threat lesson.** An extra training head predicts what the opponent would play if it were the opponent's turn in the same position (the null-move position;
   positions where the side to move is in check are skipped, about 8%). Labels: the top 8 moves, with probabilities, of our own best network on that position
   (the model that plays the second run's matches; the first long run's model if the second run stops), written once for the whole pool. Head: low-rank
   from x to (rank 48 on the large network, 18 on the small one); weight 0.5. To stay within 3M parameters the small network drops its unused 0.58 head:
   2,999,781 parameters including training-only heads, 2,949,794 at play time (unchanged). Large network: 7,655,197 including training-only heads.
2. **NorMuon** (arXiv 2510.05491): each output row of the orthogonalised update is divided by its running second moment (0.95); same step size as Muon.
3. **Top-move lesson.** Games are played with the highest-scoring move, while the main loss teaches the whole distribution. On rows with a teacher, with *b* the
   teacher's best move and *c* the student's strongest other move: loss = (q_b - q_c) * max(0, min(ln(q_b / q_c), 1) - (z_b - z_c)); weight 1.0.

**Test**, after the card is free at 00:30 and the threat labels are complete: the small network from scratch, 300 seconds each, with the 30-minute class recipe
above: T0 control, T1 threat, T2 NorMuon, T3 top-move. Judged on the KL scale (cetvel.py). T1 and T2 enter if their KL is at least 0.009 better than T0's and
hocap (the teacher's probability of its best move minus its probability of the chosen move) is not worse. T3 enters if its hocap is at least 0.25 better
(about twice the run-to-run spread seen before) and its KL at most 0.009 worse; it aims at the order of the top moves, not at the distribution. All lessons that
pass enter together without a further test. If none passes, the earlier recipe runs unchanged (the 0.68 and 0.67 code). If the tests fail or run past 01:15,
the chain continues with the earlier recipe.

Lessons that pass enter the 30-minute class and, if it runs, the third stage or the 2-hour class. In the third stage, which starts from a trained network, their
weights rise linearly from zero over the first 10% of the stage; the new head starts from scratch; everything else stays as written above. The threat labels'
time is stated together with the teacher labels (not inside the 30 minutes). Their legal moves were prepared on the CPU while the second run trained (349 s);
the labels themselves are written on the GPU between the end of the second run's matches and 23:44, and finished after 00:30. Lab code: mert_sonsuz_0_69.py
(small) and mert_sonsuz_0_70.py (large), tehdit_hazir.py, tehdit_yaz.py; moved into this repository if a reported result uses them.

Change, written at 17:51 (TR) on 31 December, before any of these results: the tests run in the order T0, T1, T2, T3, and a test that would end after 01:25
is not started; its lesson does not enter and the others are judged as written. This replaces the 01:15 sentence above (the threat labels may finish late).
T0 is required: without it no lesson enters.

Change, written at 23:26 (TR) on 31 December, before any threat label or lesson test is complete: the card is no longer left free between 23:45 and 00:30. The rest of
the threat labels and the four tests run in that gap instead of after 00:30. Order, recipes, thresholds, the 01:25 limit and everything after the tests are unchanged.

**Results of the night (written on 1 January 2027, after the last match at 06:34 TR).**

*Lessons, 300 seconds each.* None entered; the earlier recipe ran unchanged.

| Arm | KL | hocap | Needed | Verdict |
|---|---|---|---|---|
| T0 control | 0.3956 | 10.72 | | reference |
| T1 threat | 0.3869 | 10.31 | KL 0.009 better | out: 0.0087 better |
| T2 NorMuon | 0.3934 | 10.57 | KL 0.009 better | out: 0.0022 better |
| T3 top move | 0.4125 | 10.99 | hocap 0.25 better | out: worse on both |

*30-minute class.* 11.875% against 9M over 800 games (17 / 156 / 627, ± 1.6) and 56.9% over 1,200 games against 0.38: a new 30-minute best, not a record.
1,680 seconds, 10,567,680 positions, started 00:31. An unrelated browser page was open on the same GPU for two short moments during the run, which can only have cost it positions.

*Third stage.* 31.375% against 9M over 800 games (105 / 292 / 403, ± 2.4) and 52.0% ± 2.0 over 1,200 games against the second run's model. The first part of the
"new best" rule (above 33.69%) is not met, so the second run's model stays the best. 17,559 seconds, 54,951,936 positions, no interruption.

Seed 11 was never used. The project closed with these numbers on 1 January 2027.
