# Sources and attribution

My own code is released under [MIT-0](LICENSE). Code adapted from other projects keeps its original license:
MIT for Tufa Labs and [Apache 2.0](licenses/Apache-2.0.txt) for Daniel Franzen.

The agent in [`harness/ARC3-Inference/`](harness/ARC3-Inference) is not my design. It is Tufa Labs' Duck harness,
with Daniel Franzen's Milestone 2 changes and then my changes, all applied in place. I kept it as one tree on
purpose: it is the exact directory that ran on Kaggle, and its file digests are recorded in
[`HARNESS_MANIFEST.json`](harness/HARNESS_MANIFEST.json). The table below shows the source of every file instead.

## How the origin of each file was determined

Each file was compared against two references:

1. Tufa Labs' [Duck harness](https://github.com/Tufalabs/duck-harness) at commit `7652836`;
2. the same commit with Franzen's `harness-changes.patch` applied (SHA-256 `80aef535…`), taken from his
   [competition notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution).

Line counts are the difference from reference 2, ignoring line endings.

## Files I wrote

| Path | What it is |
| --- | --- |
| [`arc-agi-3-final-solution.ipynb`](arc-agi-3-final-solution.ipynb) | One notebook for Kaggle and Colab. Its cell layout follows Franzen's notebook (see below). |
| [`inference/agent/action_observation.py`](harness/ARC3-Inference/inference/agent/action_observation.py) | Action evidence: what an action actually changed. |
| [`inference/agent/exploration.py`](harness/ARC3-Inference/inference/agent/exploration.py) | Exploration note: untried actions and state-specific no-ops. |
| [`inference/agent/goal_check.py`](harness/ARC3-Inference/inference/agent/goal_check.py) | Goal check: runs the model's own `goal_violations(frame)`. |
| [`inference/agent/sim_contract.py`](harness/ARC3-Inference/inference/agent/sim_contract.py), [`sim_check.py`](harness/ARC3-Inference/inference/agent/sim_check.py) | Simulator contract: replays the model's `observe` / `step` and plans with `search`. |
| [`inference/agent/death_context.py`](harness/ARC3-Inference/inference/agent/death_context.py) | Death context on game-over turns. |
| [`inference/agent/ledger.py`](harness/ARC3-Inference/inference/agent/ledger.py) | Level ledger kept across context drains. |
| [`inference/agent/observation_recorder.py`](harness/ARC3-Inference/inference/agent/observation_recorder.py) | Per-action archive for analysis, never shown to the model. |
| [`inference/agent/selftest.py`](harness/ARC3-Inference/inference/agent/selftest.py) | CPU self-test of the prompt contract and the sandbox. |
| [`inference/utils/motion.py`](harness/ARC3-Inference/inference/utils/motion.py), [`view_shift.py`](harness/ARC3-Inference/inference/utils/view_shift.py) | Object tracks and view-shift registration for scrolling games. |
| [`harness/notebook/colab_adapter.py`](harness/notebook/colab_adapter.py), [`colab_model_loader.py`](harness/notebook/colab_model_loader.py), [`colab_bridge_child.py`](harness/notebook/colab_bridge_child.py) | Colab runtime. |
| [`harness/tools/`](harness/tools) | Manifest builder, CPU notebook test and fake model. |
| [`harness/HARNESS_MANIFEST.json`](harness/HARNESS_MANIFEST.json), [`harness/README.md`](harness/README.md) | Harness manifest and notes. |
| [`docs/`](docs), [`kernel-metadata.example.json`](kernel-metadata.example.json), [`push_to_kaggle.bat`](push_to_kaggle.bat) | Write-up, figures and Kaggle push template. |

## Upstream files I changed

| Path | Based on | My change (lines) |
| --- | --- | ---: |
| `inference/agent/tool_agent.py` | Duck + Franzen | +858 / −3166 |
| `inference/agent/python_tool_sandbox.py` | Duck + Franzen | +287 / −70 |
| `inference/agent/prompts.py` | Duck + Franzen | +191 / −334 |
| `inference/framework/solver.py` | Duck + Franzen | +165 / −104 |
| `inference/framework/run.py` | Duck + Franzen | +70 / −22 |
| `inference/utils/retained_functions.py` | Franzen | +7 / −1 |
| `inference/utils/segmentation.py` | Duck + Franzen | +7 / −0 |
| `inference/utils/animation.py` | Franzen | +5 / −4 |
| [`harness/notebook/arc3nb.py`](harness/notebook/arc3nb.py) | parts of Franzen's notebook cells | rewritten as a module |
| [`harness/notebook/kaggle_sglang_launcher.py`](harness/notebook/kaggle_sglang_launcher.py) | Franzen's launcher cell | adapted |

The large removals in `tool_agent.py` and `prompts.py` come from the r1–r3 cleanup, which replaced several prompt
paths with one system prompt and deleted unused features. The removed code was Franzen's and Tufa's, not mine.

## Upstream files included without my changes

**Franzen's Milestone 2 changes, as he published them:**
`inference/agent/action_names.py`, `priority_scheduler.py`, `runtime_state.py`, `vision_context.py`,
`inference/utils/frame_diff.py`, `openai_compat.py`.

**Tufa Labs' Duck harness:** everything else under `harness/ARC3-Inference/`, including `viewer/`, `scripts/`,
`inference/framework/kaggle.py` and most of `inference/tools/`.

Some of these Duck files (`Makefile`, `README.md`, `pyproject.toml`, `configs/inference*.json`,
`inference/tools/eval.py`, `significance.py`, `traces.py`, `inference/utils/rearc_*.py`) differ slightly from
commit `7652836`. The differences point to Tufa's internal cluster paths and their `re-arc-3` package. They come
from the TAAF source bundle, not from me.

## Projects used at run time but not included

These inputs are attached on Kaggle. They are not part of this repository, and their own terms apply.

- **TAAF source bundle** (`dfranzen/taaf-kaggle-source-bundle-copy`): Tufa Labs' game framework and a pickled benchmark.
- **SGLang wheelhouse** (`dfranzen/pennyroyal-v253`): builds on work by
  [John Pezzulli (Pennyroyal)](https://github.com/jpezzulli/sglang-rtxpro6000),
  [Mamy Ratsimbazafy](https://github.com/mratsim/sglang-qwen38fn-sm120-turbo),
  [Gabriel Olympie](https://github.com/gabrielolympie/sglang-flashnext-sm120) and the
  [SGLang](https://github.com/sgl-project/sglang) project.
- **Model weights:** [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team,
  [quantized to W4A16](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) by Intel AutoRound, and
  the [albucino](https://huggingface.co/albucino/Qwen3.8-Flash-Next-W4A16-FP8PLE) MTP drafter. Kaggle mirrors by
  Daniel Franzen.
- **Competition data and game environments** from the ARC Prize Foundation (`arc-prize-2026-arc-agi-3`).

## Prior work this solution depends on

- **Daniel Franzen**, [ARC-AGI-3 Milestone 2 solution](https://github.com/da-fr/arc-agi-3-solution)
  ([notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution)). He chose the model and built
  the SGLang serving setup, the priority scheduler, context management, the perception images (board difference,
  death, animation), executable undo, retained Python functions and the stale-state / no-op guards. Every result
  in this repository runs on top of his work.
- **Jeroen Cottaar and Tufa Labs**, [The Duck harness](https://github.com/Tufalabs/duck-harness) and TAAF, the
  winning solution of ARC-AGI-3 Milestone 1
  ([write-up](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/717133)).

The notebook carries the same credits in its first cells.
