# ARC-AGI-3 Game Agent

ARC-AGI-3 games come with no instructions. An agent has to work out the rules, the goal and the controls of each
game by playing it. This repository contains my solution to the
[ARC Prize 2026 – ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3) competition on Kaggle:
a language-model agent that plays the games through Python, and a single notebook that runs it on Kaggle and
Colab.

<p align="center">
  <img src="docs/figures/ar25.gif" alt="The agent completing the public game ar25" width="44%">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/figures/cd82.gif" alt="The agent completing the public game cd82" width="44%">
</p>
<p align="center"><sub>The r23 agent completing two public games with its own moves, replayed from an offline run.
More replays: <a href="docs/figures/ft09.gif">ft09</a>, <a href="docs/figures/lp85.gif">lp85</a>,
<a href="docs/figures/r11l.gif">r11l</a>.</sub></p>

## What I built

I started from [Daniel Franzen's Milestone 2 solution](https://github.com/da-fr/arc-agi-3-solution), which runs
Tufa Labs' Duck agent on Qwen3.8-Flash-Next. I kept his model and serving setup and worked on what the agent
sees and checks on each turn:

- **Action evidence.** The agent is told what each action actually changed, so that unclear results are not
  recorded as "nothing happened".
- **Goal check and simulator contract.** The model can write a goal test and a small simulator of the game. The
  harness runs them against the real transitions, reports where they are wrong, and stops a batch of actions at
  the first wrong prediction.
- **Exploration note and death context.** Each turn lists the actions not yet tried on the level. After a game
  over, the agent sees the fatal animation and what the lost object touched.
- **Context compaction.** When the context is full, the model writes notes that replace its oldest turns instead
  of losing them silently.
- **One reproducible notebook.** The same notebook runs on Kaggle and Colab. All agent code lives in one versioned
  directory with a SHA-256 manifest, and every run records the files, settings and system prompt it used.

The [solution page](docs/solution.md) describes each addition and links its code.
[THIRD_PARTY.md](THIRD_PARTY.md) shows, file by file, what is mine and what comes from Franzen and Tufa Labs.

## Result

![Private scores of all successful submissions: Franzen's notebook averaged 30.2 over 7 runs, my harness versions 27.9 over 18 runs](docs/figures/submissions.svg)

> [!NOTE]
> **Public and private scores.** Kaggle split the 110 hidden games into two halves. The public leaderboard was
> visible during the competition. The private leaderboard was revealed after the deadline and decided the
> ranking, using the better of two selected submissions.

## Run it

> [!TIP]
> **These checks run on a CPU.** You do not need a GPU, model weights or a Kaggle account. The self-test needs
> Linux (WSL works) and Python 3.12, because the sandbox starts its subprocess the way Kaggle does.

```bash
# Self-test of the prompt contract and the Python sandbox (14 checks, prints "status": "PASS")
python -m pip install pillow numpy requests
cd harness/ARC3-Inference && python -m inference.agent.selftest

# Redraw the submissions figure (standard library only)
python docs/figures/plot_submissions.py
```

**Full run on Kaggle.**

1. Attach the inputs listed in [`kernel-metadata.example.json`](kernel-metadata.example.json): the SGLang
   wheelhouse, the TAAF source bundle, the two model mirrors and the competition data.
2. Upload [`harness/`](harness) as a Kaggle dataset and set `HARNESS_DIR_KAGGLE` in the first code cell.
3. Select the RTX Pro 6000 GPU, turn internet off, choose `RUN_STAGE` (`PILOT` or `FULL`) and run all cells.

Colab runs, the CPU notebook test with a fake model, and reading a run bundle are covered on the
[solution page](docs/solution.md#how-to-run-it).

## Repository layout

| Path | Contents |
| --- | --- |
| [`arc-agi-3-final-solution.ipynb`](arc-agi-3-final-solution.ipynb) | The notebook (Kaggle and Colab). |
| [`harness/`](harness) | Everything the notebook loads. This is the exact directory that ran on Kaggle. |
| [`docs/`](docs) | [Solution](docs/solution.md), [experiment notes](docs/experiments.md) and figures. |
| [`THIRD_PARTY.md`](THIRD_PARTY.md), [`NOTICE`](NOTICE), [`licenses/`](licenses) | Attribution and third-party licenses. |

## Credits and license

This solution builds on the work of others. [Daniel Franzen](https://github.com/da-fr/arc-agi-3-solution) chose the
model and built the serving setup, the scheduler and the perception images. Jeroen Cottaar and
[Tufa Labs](https://github.com/Tufalabs/duck-harness) built the Duck agent and the TAAF game framework. The serving
stack builds on work by John Pezzulli, Mamy Ratsimbazafy, Gabriel Olympie and the SGLang project. The models
come from the Qwen team, Intel and the albucino authors. Thank you all.

Copyright 2026 ahoirg. My code is released under [MIT-0](LICENSE). Third-party code keeps its original license
(Tufa Labs: MIT; Daniel Franzen: Apache 2.0). See [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md).
