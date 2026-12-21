# Solution

This page explains how the solution runs, what I added to the agent and how to run it. The
[experiment notes](experiments.md) cover the scores, the version history and what I learned.
[THIRD_PARTY.md](../THIRD_PARTY.md) lists the source of every file.

## Contents

1. [Overview](#overview)
2. [Model and serving](#model-and-serving)
3. [The agent](#the-agent)
4. [What I added](#what-i-added)
5. [How to run it](#how-to-run-it)
6. [Reading a run](#reading-a-run)
7. [Repository layout](#repository-layout)

## Overview

One notebook runs everything. It loads the agent code from a single versioned directory, `harness/`, which is
uploaded as a Kaggle dataset.

```
arc-agi-3-final-solution.ipynb
 ├─ configuration   runtime (Kaggle or Colab), RUN_STAGE (PILOT or FULL), harness location, Kaggle inputs
 ├─ harness install copy the TAAF source bundle and replace its src/ARC3-Inference with harness/ARC3-Inference
 ├─ settings        every agent, scheduler and framework option, set as an environment variable
 ├─ self-test       CPU check of the prompt contract and sandbox; manifest, system prompt and file digests recorded
 ├─ model server    SGLang serving Qwen3.8-Flash-Next W4A16 with the albucino MTP drafter
 ├─ benchmark       restore the TAAF target and benchmark; set budgets and concurrency
 ├─ run             offline public games, or the hidden games through the Kaggle gateway
 └─ export          run_summary.json and a run bundle (transcripts, observations, request logs)
```

## Model and serving

I kept Daniel Franzen's serving setup. The only change is the sampling temperature.

| | Setting |
| --- | --- |
| Hardware | One RTX PRO 6000 (96 GB), no internet, 9-hour notebook limit |
| Model | Qwen3.8-Flash-Next W4A16 (Intel AutoRound), a mixture-of-experts model with about 6B active parameters |
| Serving | SGLang, INT4 MTP drafter (3 draft steps), FP8 KV cache, up to 10 parallel requests |
| Context | 128k tokens, at most 12k output tokens per turn |
| Sampling | temperature 1.0, top-p 0.95, top-k 20, thinking on. These are the values on the Qwen model card; Franzen used temperature 0.7. |
| Hidden-set run | All 110 games are admitted; 10 decode at a time, and the priority scheduler picks which game gets the next turn. |

## The agent

The agent is Tufa Labs' Duck. It plays each game through a single Python tool. On each turn the model gets an
upscaled image of the board, a difference image, animation frames and a short text message. It then calls
`python` to inspect the frame and to send actions. Functions it writes stay available for the rest of the game.

## What I added

Each addition has its own environment variable, so it can be turned off in the notebook's settings cell. All of
them are on in r23, the version in this repository.

| Addition | Version | What it does | Code |
| --- | --- | --- | --- |
| **One notebook, one harness directory** | r1 | The same notebook runs on Kaggle and Colab. All agent code sits in `harness/` with a SHA-256 manifest, so no patch files are needed and every run records exactly which files it used. | [`notebook/`](../harness/notebook), [`tools/`](../harness/tools) |
| **Action evidence** (`ARC3_ACTION_EVIDENCE`) | before r1 | Tells the model what an action really did: a change inside the board, a change only at the border, or no change. Unclear cases are never stored as no-ops. | [`action_observation.py`](../harness/ARC3-Inference/inference/agent/action_observation.py) |
| **One prompt contract** | r1–r3 | A single system prompt, plus a short per-turn message with only what changed. Adds recovery from cut-off replies (`ARC3_TRUNCATION_RECOVERY`), a note when a turn stalls (`ARC3_STALL_SECONDS`) and the remaining time (`ARC3_TIME_CUES`). | [`prompts.py`](../harness/ARC3-Inference/inference/agent/prompts.py) |
| **Exploration note** (`ARC3_EXPLORATION_NOTE`) | r3 | Lists actions never tried on the current level and actions that did nothing in the current state. | [`exploration.py`](../harness/ARC3-Inference/inference/agent/exploration.py) |
| **Goal check** (`ARC3_GOAL_CHECK`) | r4 | If the model has written `goal_violations(frame)`, it runs on every turn and the result is shown. Otherwise the model is asked once per level to write one. | [`goal_check.py`](../harness/ARC3-Inference/inference/agent/goal_check.py) |
| **View shift and level ledger** | r5–r10 | Registers the view in scrolling games and keeps a short per-level record that survives context trimming. | [`view_shift.py`](../harness/ARC3-Inference/inference/utils/view_shift.py), [`ledger.py`](../harness/ARC3-Inference/inference/agent/ledger.py) |
| **Simulator contract** (`ARC3_SIM_CHECK`, `ARC3_SIM_GUARD`) | r13–r15 | If the model writes `observe(frame)` and `step(state, action)`, they are replayed over the level's real transitions. `search(goal)` plans with them, and a batch of actions stops at the first wrong prediction. | [`sim_contract.py`](../harness/ARC3-Inference/inference/agent/sim_contract.py), [`sim_check.py`](../harness/ARC3-Inference/inference/agent/sim_check.py) |
| **Death context** (`ARC3_DEATH_CONTEXT`) | r14 | On a game-over turn, shows the fatal animation, the object tracks and what the vanished object touched. | [`death_context.py`](../harness/ARC3-Inference/inference/agent/death_context.py), [`motion.py`](../harness/ARC3-Inference/inference/utils/motion.py) |
| **Scheduler tuning** (`ARC3_PRIORITY_TOKEN_SCALE=250000`) | r16 | Tuned by replaying logged runs. After about 40k tokens on a level, the chance of finishing it stays flat. | settings cell |
| **Context compaction** (`ARC3_CONTEXT_COMPACTION`) | r17–r18 | When the context is full, the model writes notes that replace the oldest turns, instead of losing them silently. The notes request reuses the server's prefix cache. | [`tool_agent.py`](../harness/ARC3-Inference/inference/agent/tool_agent.py) |
| **Request logs** | r23 | Saves every model request and response per game (`requests.zip`) for analysis and fine-tuning data. Logging only. | [`solver.py`](../harness/ARC3-Inference/inference/framework/solver.py) |
| **Self-test** | r1+ | A CPU test that checks the prompt and the sandbox agree, run before every GPU job. | [`selftest.py`](../harness/ARC3-Inference/inference/agent/selftest.py) |
| **Colab runtime** | r1 | Runs the harness in a pinned Python 3.12 process on Colab, with checksummed inputs from Google Drive. The notebook cells are the same on both platforms. | [`colab_adapter.py`](../harness/notebook/colab_adapter.py) |

Every one of these worked as intended in the transcripts. None of them gave a gain on the hidden set that I could
separate from run-to-run noise. The [experiment notes](experiments.md) give the numbers.

## How to run it

### On Kaggle

1. **Attach the inputs** listed in [`kernel-metadata.example.json`](../kernel-metadata.example.json):
   - datasets `dfranzen/pennyroyal-v253` and `dfranzen/taaf-kaggle-source-bundle-copy`;
   - models `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` and `dfranzen/albucino-qwen3-8-flash-next-drafter`;
   - the `arc-prize-2026-arc-agi-3` competition data.
2. **Upload `harness/`** unchanged as a Kaggle dataset (my copy is `ahoirg/arc3-harness`) and set
   `HARNESS_DIR_KAGGLE` in the first code cell. If the path is wrong, the notebook searches `/kaggle/input`.
3. **Select the RTX Pro 6000 GPU** and turn internet off.
4. **Choose `RUN_STAGE`** and run all cells in a fresh session.
   - `PILOT` plays 10 public games for 45 minutes each; `FULL` plays all 25 public games for 120 minutes each.
   - When Kaggle reruns the notebook for scoring (`KAGGLE_IS_COMPETITION_RERUN`), it plays the hidden games through
     the gateway with minimal diagnostics.
5. **Optional: push with the Kaggle CLI.** Copy `kernel-metadata.example.json` to `kernel-metadata.json`, set your
   kernel id, then run `push_to_kaggle.bat` or `kaggle kernels push -p .`.

### On Colab

1. Copy the wheelhouse, the TAAF source bundle, the competition data and `harness/` to Google Drive.
2. Create `/content/drive/MyDrive/ARC3/colab_config.json` with `schema_version: 1` and:
   - `inputs`: `main_model` with the 50 checkpoint files, each with its size, SHA-256 and Drive file id;
     `wheelhouse`, `draft_model` and `source_bundle`, each with its handle, version 1 and a Drive `local_path`;
     `competition`;
   - `outputs`: `local_work_dir` and `drive_results_dir`.

   The loader rejects any checkpoint file that does not match. The full validation is in
   [`colab_adapter.py`](../harness/notebook/colab_adapter.py).
3. Set `RUNTIME_ENVIRONMENT = "colab"` and run all cells. The GPU must hold the model; I used an RTX PRO 6000
   class runtime.

### Without a GPU

```bash
# CPU self-test of the prompt contract and the sandbox (Linux or WSL, Python 3.12)
python -m pip install pillow numpy requests
cd harness/ARC3-Inference && python -m inference.agent.selftest

# The whole notebook on CPU, against a scripted fake model that replays recorded actions
python harness/tools/notebook_cpu_test.py NOTEBOOK SOURCE_BUNDLE ENV_FILES WORK_DIR [--games lf52,vc33] [--minutes 3]

# After editing anything in harness/, rebuild the manifest
python harness/tools/build_manifest.py --version <label> --note "<what changed>"
```

## Reading a run

Each run writes a bundle zip that contains:

- `experiment_manifest.json`: the settings, the harness file digests and the exact system prompt;
- `run_summary.json`: levels completed and score per game;
- per-game transcripts, per-action observations and `requests.zip`.

Tufa's viewer opens a run directory: `cd harness/ARC3-Inference && make view VIEW_RUN_DIR=/path/to/run`.

## Repository layout

| Path | Contents |
| --- | --- |
| `arc-agi-3-final-solution.ipynb` | The notebook (Kaggle and Colab). |
| `harness/` | The exact directory uploaded to Kaggle. Do not reorganise it: the manifest and the notebook depend on its layout. |
| `harness/ARC3-Inference/` | The agent: Tufa's Duck with Franzen's changes and mine. My modules are in `inference/agent/` and `inference/utils/` (see [THIRD_PARTY.md](../THIRD_PARTY.md)). |
| `harness/notebook/` | Notebook helpers, Kaggle SGLang launcher, Colab runtime. |
| `harness/tools/` | Manifest builder, CPU notebook test, fake model. |
| `docs/` | This page, the [experiment notes](experiments.md) and the figures. |
| `LICENSE`, `NOTICE`, `THIRD_PARTY.md`, `licenses/` | Licenses and attribution. |
