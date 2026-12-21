# Dexterous citrus transfer with residual reinforcement learning

## Overview

This repository provides a MuJoCo environment for studying how mechanics-aware residual control and recurrent policies affect grasping and fruit transfer. A six-axis arm follows a prescribed trajectory. A controller commands the six channels of a five-finger hand. A Burgers viscoelastic model estimates irreversible deformation from simulated contact loads.

The repository supports two training workflows. **L-MR-PPO at 20 Hz** is one of the six controllers in the main comparison. **L-MR-PPO fine-tuning at 5 Hz** starts from the final 20 Hz policy trained by the user. Both workflows sample synthetic fruit from the same joint distribution.

**This distribution contains no model weights.** Obtain the robot assets first. FFC runs without a learned model. All five learning methods require a calibrated mechanics observer, which you can fit locally before policy training.

## Repository structure

| Location | Purpose |
|---|---|
| `paper.py` | Training, fine-tuning and evaluation commands |
| `scene.xml`, `tabletop_task.xml`, `paper_paths.py` | Task scene and external model paths |
| `joint_fruit_sampler.py`, `burgers_mechanics.py` | Fruit sampling and viscoelastic response |
| `hand_transfer_task.py`, `hand_transfer_reward.py` | Task transitions, physical criteria and reward |
| `method_registry.py`, `recurrent_policy.py` | Controller and policy construction |
| `policy_observation.py`, `online_mechanics_observer.py` | Policy inputs and observer network architecture |
| `train_observer.py`, `calibrate_observer.py` | Synthetic data collection, supervised fitting and calibration |
| `observer/` | Reference feature statistics, member names and calibration parameters only |
| `training_curriculum.py`, `docs/` | Stage transitions and numerical configurations |
| `low_frequency_env.py`, `fine_tuning.py` | 5 Hz control, weight transfer and training |
| `tests/` | Offline checks with optional geometry-dependent tests |

## Requirements

Use CPython 3.12 on Linux with support for symbolic links. The reference environment used Python 3.12.13, MuJoCo 3.9.0, Gymnasium 1.3.0, NumPy 2.4.4, PyTorch 2.11.0, Stable-Baselines3 2.9.0 and sb3-contrib 2.9.0. CPU execution is supported. Use a compatible PyTorch build for GPU training.

## Installation

Run the following commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

<a id="obtain-and-prepare-the-robot-assets"></a>

## External robot model requirements

Obtain the RM63-B arm and RH56DFX-R right-hand models directly from their manufacturers. The scene also requires the camera, mount and an authorized assembled MuJoCo include with the expected joint, actuator and collision names. Obtain the corresponding files from the relevant rights holders. A standalone URDF does not provide this assembled scene. See the [file manifest](docs/mesh_manifest.json) and [third-party notices](THIRD_PARTY_NOTICES.md).

Keep `robot_system.xml` next to the `assets/` directory containing the case-sensitive mesh filenames. Set the path to the **mesh directory** or supply `--mesh-dir` to the command. The loader links the local files into a temporary scene directory.

```bash
export CITRUS_MESH_DIR="$HOME/robot-assets/assets"
```

## Mechanics observer

The observer estimates compressive load and loading direction from 89 policy-visible features. It supplies five additional values to every learning method, including direct PPO. Its estimates also contribute to mechanics-aware residual regulation.

### Fit and calibrate a new ensemble

Use a fresh workspace outside the repository. Keep the same environment variables in effect for all four commands.

```bash
export CITRUS_OBSERVER_WORKDIR="$HOME/citrus-observer"
python train_observer.py --collect fit
python train_observer.py --collect calibration
python train_observer.py --fit
python calibrate_observer.py
export CITRUS_OBSERVER_DIR="$CITRUS_OBSERVER_WORKDIR/calibrated/models"
```

The simulator generates 576 fitting episodes and 144 independent calibration episodes at 20 Hz using FFC and fixed closure under four conditions. Contact and mechanics data supply the supervised targets. This process requires the external scene but no policy weights, measured-fruit CSV or previous trajectories. The fitting command computes input statistics and trains five networks for 40 epochs each. Calibration selects the loaded-state threshold and the conservative load allowance. Use the calibrated directory for both policy training and fine-tuning. Keep its own normalization and calibration together with the fitted weights.

### Use an existing calibrated ensemble

Point `CITRUS_OBSERVER_DIR` or `--observer-dir` to an external directory containing `ensemble_manifest.json`, `runtime_calibration.json` and `member_seed20260902.pt` through `member_seed20260906.pt`. The command-line option takes precedence. If neither is set, the loader looks under `calibrated/models` in `CITRUS_OBSERVER_WORKDIR` (default workspace `observer-work`).

The JSON files in `observer/` describe the reference ensemble. Use them only with the five corresponding reference weights obtained separately. The [reference file identifiers](docs/source_provenance.json) identify those files. Locally fitted ensembles use their own manifests and may yield different predictions. Missing weights cause an error before policy training begins.

## Simulation environment

Each episode starts with the arm in the pregrasp pose and the fruit supported. The task checks grasp stability before and after removing support, then proceeds through lift, transfer, hover, release and settling. The task uses physical contact and motion criteria independently of the controller's force thresholds. The deformation estimate is a model output.

The [fruit sampler](docs/fruit_sampler_config.json) draws mass and axial and radial diameters jointly. The [curriculum](docs/training_config.json) introduces friction variation in S2, transfer disturbances in S3 and pose errors in S4. S1 uses nominal conditions. A new stage takes effect on the next reset.

## Control methods

| CLI name | Observation size | Controller |
|---|---:|---|
| FFC | 89 | Force-feedback controller with no learned policy |
| D-PPO | 94 | Direct PPO commands |
| R-PPO | 94 | PPO residuals around FFC |
| MR-PPO | 97 | Mechanics-aware residual control |
| L-R-PPO | 94 | Recurrent residual control |
| L-MR-PPO | 97 | Recurrent mechanics-aware residual control |

The hand channels are little, ring, middle and index finger flexion, thumb flexion and thumb abduction, in that order. The 12 actions specify six position and six speed components. All five flexion channels accept 0 to 1000 raw. For thumb flexion, 0 raw is the fully open target used at reset and at the end of fixed release. Thumb abduction spans 0 to 890 raw. Each range maps linearly to the corresponding joint limits.

The learned controllers receive five observer features. The two mechanics-aware controllers also receive estimates of deformation rate, load concentration and loading rate. Policy training uses fixed observer weights.

## Training at 20 Hz

Train one method and seed per command. Use a new output directory each time. The following command creates the source policy for fine-tuning.

```bash
python paper.py train --method LMRPPO --seed 10 --device auto --output outputs/lmrppo-20hz-s10
```

Replace `LMRPPO` with any of the other four learning methods to train a comparison policy. The supported seeds are 10 through 19. Each full run saves its configuration, a monitor file, stage checkpoints and `final_model.zip`. The optional `--smoke` flag performs one 2,048-step rollout and a PPO update. Its output cannot be used for fine-tuning.

## Fine-tuning at 5 Hz

Use the completed 20 Hz run with the same seed. The reference seed is 10.

```bash
python paper.py finetune --source-model outputs/lmrppo-20hz-s10/final_model.zip --seed 10 --device auto --output outputs/lmrppo-5hz-s10
```

The loader checks the source method, seed, training budget, observation layout and network tensors. Final models produced by this repository record the fixed observation scales and the identities of the observer files. Use the same external observer directory for both commands. No running normalization statistics are required.

The actor and critic weights initialize a new recurrent PPO learner. All policy parameters remain trainable. The optimizer, rollout buffer, recurrent state and training counters start fresh. The 5 Hz run saves checkpoints every 32,768 steps and writes `final_model.zip` only when the full additional budget is reached. It stops for review if no episode has reached lift by 131,072 steps or if no S1 episode succeeded after the last S1 episode ends.

## Training configurations

| Setting | Training at 20 Hz | L-MR-PPO fine-tuning at 5 Hz |
|---|---|---|
| Physics step × substeps | 2 ms × 25 | 2 ms × 100 |
| Episode limit | 20 s (400 decisions) | 20 s (100 decisions) |
| Initial hand position (raw) | [0, 0, 0, 0, 0, 0] | [0, 0, 0, 0, 0, 0] |
| Ordinary position step limits (raw) | 40 on all channels | [10, 10, 10, 10, 10, 40] |
| Nominal FFC hold threshold | Absolute feedback ≥ 10 gf | Signed feedback ≥ [20, 20, 20, 20, 20, 30] gf |
| Contact flags in policy input | Absolute feedback ≥ 10 gf | Signed feedback ≥ 20 gf on each channel |
| Position / speed residual scale | ±40 / ±100 | ±40 / ±100 |
| Ordinary speed change limit | 100 | 100 |
| Observer interval / force increment multiplier | 0.05 s / 1 | 0.20 s / 0.25 |
| Dynamic grasp-loss rule | Immediate | Continue |
| PPO and potential discount | 0.99 | 0.99⁴ = 0.96059601 |
| GAE λ | 0.95 | 0.95⁴ ≈ 0.81450625 |
| Rollout / minibatch | 2,048 / 64 | 512 / 64 |
| Learning rate / epochs | 0.0003 / 10 | 0.0003 / 10 |
| Steps per stage / total | 262,144 / 1,048,576 | 262,144 / 1,048,576 additional steps |

At 5 Hz, limits apply both to nominal advance and to changes in the final position target. The controller limits nominal lead to 40 counts, caps thumb abduction at 890 and permits reverse corrections. Protective unloading takes priority over ordinary step limits. The position history encodes the applied target increment divided by 40. Fixed release has separate position and speed changes of up to 160 and 400 counts per step.

The 5 Hz observer integrates over 0.20 s. The force increment is scaled once to a 50 ms equivalent before observation normalization and observer inference. Both recurrent policies use separate actor and critic LSTMs with 256 hidden units each.

Under Immediate, 150 ms of continuous instability during lift, transfer or hover ends the episode. Under Continue, the controller records this event and continues the scheduled motion while the physical failure and drop checks remain active. A time limit truncates the episode. The reward combines potential change, terminal outcome and the increment in estimated irreversible deformation.

See the [recurrent network settings](docs/recurrent_policy_config.json), [residual control parameters](docs/residual_safety_config.json) and [fine-tuning settings](docs/fine_tuning_config.json).

## Usage examples

Run the offline checks without learning. The test suite skips checks that require unavailable external resources. For full coverage, set both `CITRUS_MESH_DIR` and `CITRUS_OBSERVER_DIR`.

```bash
python -m unittest discover -s tests -v
python paper.py train --help
python paper.py finetune --help
```

The existing `evaluate` command runs a **20 Hz** controller under Continue on user-supplied fruit. Supply a CSV such as `inputs/fruit.csv` with unique integer sample IDs below 1,000,000, mass in grams and diameters in millimetres. An optional `split` column selects the randomization stream (`validation` by default or `test`).

```csv
sample_id,mass_g,axial_diameter_mm,radial_diameter_mm
881,181,63,73
```

```bash
mkdir -p outputs
python paper.py evaluate --method FFC --fruit inputs/fruit.csv --output outputs/ffc.json
python paper.py evaluate --method LMRPPO --fruit inputs/fruit.csv --policy outputs/lmrppo-20hz-s10/final_model.zip --output outputs/lmrppo.json
```

Use only trusted policy files. The evaluator accepts a single controller per run. It does not implement 5 Hz evaluation or physical robot control. The file list for this source-only distribution excludes all trained weights, including the observer members mentioned in the [data statement](DATA_AVAILABILITY.md). See [citation information](CITATION.cff) and the [license](LICENSE).
