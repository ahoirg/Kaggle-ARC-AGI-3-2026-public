# Experiment notes

Scores, the version history and what I learned. The [solution page](solution.md) describes the code.

## Contents

1. [Final result](#final-result)
2. [Hidden-set submissions](#hidden-set-submissions)
3. [Public games (offline runs)](#public-games-offline-runs)
4. [Version history](#version-history)
5. [Side projects](#side-projects)
6. [What I learned](#what-i-learned)
7. [Limitations](#limitations)

## Final result

| | |
| --- | --- |
| Final private score | **30.14** |
| Rank | **1586 of 4926** teams (1062 places lower than on the public leaderboard) |
| Winning score, for scale | 72.56 (Tufa Labs) |

Kaggle scores the better of the two selected submissions on the private leaderboard.

| Selected submission | What it ran | Public | Private |
| --- | --- | ---: | ---: |
| `THE BOYS \| I AM BETTER` v1 | Franzen's Milestone 2 notebook. Only the settings for offline public runs differ, so the hidden-set run is his code. | 31.53 | **30.14** |
| `notebook42691abc18` | My harness from early October (action evidence era) | 31.07 | 29.79 |

**My final score came from Franzen's notebook, not from my harness.** My harness was about 0.35 points lower on
its selected run, which is well inside run-to-run noise.

## Hidden-set submissions

The private leaderboard uses about half of the 110 hidden games and the public leaderboard uses the other half.
Each submission plays them once, so a single score says little. To estimate the noise, I reran Franzen's notebook
seven times without changing his code.

![Private scores of all successful submissions, Franzen's notebook against my harness versions](figures/submissions.svg)

| Group | Successful runs | Private mean | Private SD | Range |
| --- | ---: | ---: | ---: | ---: |
| Franzen's notebook, rerun | 7 | 30.2 | 2.8 | 25.6–34.6 |
| My harness, all versions | 18 | 27.9 | 4.3 | 16.2–34.3 |
| My harness, without the two late r18 runs | 16 | 29.2 | 2.2 | 26.2–34.3 |

- Copies of Franzen's notebook submitted by many teams scored a **mean of 25.8 and SD of 3.9 on the public
  leaderboard** ([discussion](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/745062)).
  My seven reruns averaged 26.6 on public.
- My best single private score was 34.30 (`arc-agi-3-final-solution-11`, 13 October). It was not selected,
  because its public score was only 24.51.
- The same notebook version submitted three times (`arc-agi-3-final-solution-7` v2) scored 31.40, 26.56 and
  29.69 private. That spread is as large as any difference between my versions.
- The last two runs, from the `arc-agi-3-final-solution-r18` notebook, scored 16.22 and 19.50. The harness in
  this repository is r23, which is r18 plus request logging. I did not find the cause before the deadline.

The notebook loads the harness from a Kaggle dataset, so the notebook name does not always identify the harness
version exactly. Every submission, with its date and both scores, is in
[`figures/submissions.csv`](figures/submissions.csv). Three uploaded `submission.parquet` files of unknown
origin and five failed runs are left out of the figure.

## Public games (offline runs)

The notebook can play the 25 public games offline. `RUN_STAGE="FULL"` plays all 25 for 120 minutes each.
`RUN_STAGE="PILOT"` plays 10 of them for 45 minutes each.

| Run | Games | Mean score | Levels completed |
| --- | ---: | ---: | ---: |
| r23 FULL, Kaggle | 25 | 35.35 | 88 / 183 |
| r23 FULL, Colab run 1 | 25 | 43.26 | 95 / 183 |
| r23 FULL, Colab run 2 | 25 | 45.52 | 104 / 183 |
| 45-minute PILOT runs, r4–r10 (11 runs) | 10 | 62.3 ± 6.0 | — |
| r15 PILOT, Colab / Kaggle (identical code) | 10 | 56.6 / 70.4 | 48 / 55 of 76 |

The pilot did not predict the hidden set:

- I developed every change after 10 October while watching these 10 games.
- In the same FULL runs, the 10 pilot games scored about twice as much as the other 15. For example, r13 FULL
  scored 62.9 on the pilot games and 31.8 on the rest.
- The same code differed by 7 levels between two runs (r15).

## Version history

**How I tested.** PILOT runs (10 games, 45 minutes each), usually two per change. FULL runs (25 games, 120 minutes
each) for larger changes. One change at a time. Rejected code was deleted, not left behind a flag.

| Version | Date | Change | Result |
| --- | --- | --- | --- |
| base | 9 Oct | Franzen's Milestone 2 notebook, harness patch loaded from a dataset, serving pinned to Python 3.12. | Reference. |
| pre-r1 | 10–12 Oct | Action evidence; recovery guidance, target-ID helpers, a shared planner and an evidence workspace. | Most of these were removed again in r1. Extra prompt text and tools did not move scores. |
| r1–r3 | 12 Oct | Slim notebook loading the versioned `harness/`; one prompt contract; exploration note. | Cleaner records of what ran; no measurable score change. |
| r4 | 13 Oct | Goal check; pilot time per game 30 → 45 min. | The longer time added about 22 points to the pilot. That was the time budget, not the code. |
| r5–r7 | 13 Oct | View-shift registration and corrections for scrolling games. | Worked in the logs; no score effect. |
| r9–r10 | 13–14 Oct | Escalation for never-pressed keys; motion summary, prediction check, level ledger. | Pilot between 52 and 72; with an SD of about 6, no ordering is supported. A medium `reasoning_effort` was much worse, so I kept the default. |
| r12 | 14 Oct | Lean harness: removed escalation, prediction check and the in-batch line; temperature 1.0. | Same range with fewer moving parts. |
| r13 | 14 Oct | Auto-probe (the harness presses an untried key once); simulator check. | Net effect of auto-probe in a FULL run: about zero. |
| r14 | 14 Oct | Death context. | 43 of 76 levels; within noise. |
| r15 | 14 Oct | Simulator contract (`observe` / `step`, `search`, batch guard). | Best pilot (70.4 on Kaggle), but the gain came from games that never used the contract, and the same code scored 56.6 on Colab. Hidden set: 26.23 private twice. The model sometimes weakened `observe` to get past the guard. |
| r16 | 15 Oct | Auto-probe removed; scheduler token scale 62k → 250k. | Scheduler replay: +0.8 (25 games) and +1.1 (110 games), simulated. |
| r17–r18 | 15 Oct | Context compaction (r17); the notes request reuses the prefix cache (r18). | 58 compactions, no failures, accurate notes; no visible pilot gain (44.4 / 57.0). |
| r19, r22 | 15–16 Oct | Qwen3.8-27B-FP8 instead of Flash-Next. | Serving failed in r19 and worked in r22 (about 437 against 640 tokens per second). Pilot: 20 of 76 levels against about 48. Dropped. |
| r20 | 16 Oct | Starting a level from a saved checkpoint by replaying known moves. | From a cold start the agent solved 15% of levels; starting one level earlier, 25%. Most of the work is done by what the agent learned on earlier levels. Reverted. |
| r21 | 16 Oct | Prompt changes from comparing successful and failed runs. | Prepared but not committed; the main line went back to r18. |
| r23 | 17 Oct | r18 plus a log of every request. | Three FULL runs: 35.35 / 43.26 / 45.52. This is the version in the repository. |

## Side projects

These are not part of the submitted code.

- **Action-effect model.** A small model that predicts which click changes the board. A lookup table beat an online
  CNN on unseen games. However, the LLM already wastes only about 2.3% of its clicks, so this was not the
  bottleneck. Not integrated.
- **LoRA fine-tuning of Flash-Next.** I built a fine-tuning dataset from r23 request logs (15 training,
  3 validation and 7 test games) and the CPU checks passed. No published recipe fit a single 96 GB GPU, and stock
  SGLang cannot serve a LoRA adapter on this architecture, so the adapter would have had to be merged into the
  weights. No model was trained before the deadline.
- **Action-outcome oracle.** A pre-registered three-arm pilot to test whether correct feedback on action outcomes
  helps the agent. It was not finished.

## What I learned

1. **The score is lost in levels never reached, not in wasted actions.** On the levels it completes, the agent is
   at or near the human action count. Almost all lost points are unfinished levels, and later levels count more:
   the last level of a 6-level game is worth 28.6% of that game.
2. **Time per game mattered more than any feature.** Going from 30 to 45 minutes per pilot game added about
   22 points. On the hidden set, the same 10 decode streams are shared by 4.4 times as many games.
3. **A feature that works is not a feature that scores.** Every addition after r3 did what it was built to do in
   the transcripts. None showed a score effect I could measure with two runs.
4. **The pilot overfitted.** Ten games watched for two weeks scored about twice as much as the other public games.
   I should have held out more games from the start and judged changes on FULL runs and the leaderboard.
5. **Pushing the model's reasoning directly made things worse.** More rules in the prompt, forced probes and a lower
   `reasoning_effort` either hurt or did nothing. In failed runs the model held on to wrong hypotheses and repeated
   failing plans, even though the prompt already warned against both.
6. **Where the unfinished games went** (r13 FULL, 18 unfinished games, judged from transcripts): model reasoning
   about 41%, not enough scheduler time about 40%, a correct plan cut off by time about 12%, the harness in the way
   about 6%.
7. **Other write-ups agree.** For Franzen, for Tufa and for others, better perception (upscaling, animations)
   helped more than extra machinery. Most of what I added was machinery.

## Limitations

- Leaderboard numbers are single submissions, reported as Kaggle shows them.
- Offline numbers come from one to three runs per version. On identical code the pilot varies by 6–7 levels
  between runs.
- Much of the version history was summarised from my working notes. The raw run bundles are several GB and are not
  published.
- The harness still contains some unused upstream options, such as the OpenRouter config and the Slurm targets.
