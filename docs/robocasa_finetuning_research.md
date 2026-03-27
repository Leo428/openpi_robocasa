# Robocasa Pi0.5 Finetuning Research

Research findings for finetuning pi0.5 on two robocasa tasks: **PickPlaceCounterToCabinet** and **PickPlaceCounterToStove**.

## 1. Robocasa Dataset Overview

### Dataset Locations
```
/home/huzheyuan/robocasa/datasets/v1.0/target/atomic/PickPlaceCounterToCabinet/20250811/lerobot/
/home/huzheyuan/robocasa/datasets/v1.0/target/atomic/PickPlaceCounterToStove/20250818/lerobot/
```

### Format
Both datasets are **LeRobot v2.1** format with this structure:
```
lerobot/
  meta/
    info.json           # Dataset metadata (features, shapes, fps)
    modality.json       # Semantic labels for state/action indices
    tasks.jsonl         # Language instructions indexed by task_index
    episodes.jsonl      # Per-episode metadata (task list, length)
    stats.json          # Aggregate statistics (mean, std, min, max, q01, q99)
  data/chunk-000/
    episode_XXXXXX.parquet   # Low-dim trajectory data per episode
  videos/chunk-000/
    observation.images.robot0_agentview_left/episode_XXXXXX.mp4
    observation.images.robot0_agentview_right/episode_XXXXXX.mp4
    observation.images.robot0_eye_in_hand/episode_XXXXXX.mp4
```

### Scale
| Task | Episodes | Frames | Unique Tasks | FPS | Avg Episode Length |
|------|----------|--------|--------------|-----|-------------------|
| PickPlaceCounterToCabinet | 502 | 131,904 | 105 | 20 | ~263 frames (13s) |
| PickPlaceCounterToStove | 501 | 129,560 | 28 | 20 | ~259 frames (13s) |

### Robot: PandaOmron
Mobile manipulator: Franka Panda arm on Omron LD-250 holonomic base. Uses hybrid controller: OSC_POSE for arm, JOINT_VELOCITY for base, GRIP for gripper. All modalities at 20 Hz.

---

## 2. Robocasa Observation Space

### State (16D) — key: `observation.state`
| Index | Name | Dims | Description |
|-------|------|------|-------------|
| 0:3   | base_position | 3 | Robot base XYZ in world frame |
| 3:7   | base_rotation | 4 | Base quaternion orientation |
| 7:10  | end_effector_position_relative | 3 | EE position relative to base |
| 10:14 | end_effector_rotation_relative | 4 | EE quaternion relative to base |
| 14:16 | gripper_qpos | 2 | Gripper joint positions (symmetric) |

### Images (3 cameras, 256x256 RGB, stored as h264 video)
| Key | Description |
|-----|-------------|
| `observation.images.robot0_agentview_left` | Left third-person view |
| `observation.images.robot0_agentview_right` | Right third-person view |
| `observation.images.robot0_eye_in_hand` | Wrist-mounted camera |

### Language Prompts
Stored in `meta/tasks.jsonl`, referenced by `task_index` per frame.

Examples:
- `"Pick the honey bottle from the counter and place it in the cabinet."`
- `"Pick the apple from the plate and place it in the pan."`

---

## 3. Robocasa Action Space

### Actions (12D) — key: `action`
| Index | Name | Dims | Type | Range | Description |
|-------|------|------|------|-------|-------------|
| 0:4   | base_motion | 4 | Delta velocity | [-1, 1] | 3D linear + 1D angular base velocity |
| 4:5   | control_mode | 1 | Discrete | {-1, 1} | Wheelchair vs joystick mode switch |
| 5:8   | end_effector_position | 3 | Delta | [-1, 1] | EE position delta (OSC_POSE) |
| 8:11  | end_effector_rotation | 3 | Delta | [-1, 1] | EE rotation delta (axis-angle) |
| 11:12 | gripper_close | 1 | Absolute | [-1, 1] | Gripper command (-1=open, 1=close) |

**Key observations from stats.json:**
- `base_motion` [0:4]: Mostly near zero (mean ~0.004), rarely used
- `control_mode` [4:5]: Mean -0.95, almost always wheelchair mode. **Std = 0.0 in some dims.** The `control_mode` dim [4] has std=0.307, but dim [3] (base angular) has std=0.056
- `ee_position` [5:8]: The active manipulation dimensions
- `ee_rotation` [8:11]: Active during manipulation
- `gripper_close` [11:12]: Binary-ish (mean ~-0.086)

**Action nature:** EE position/rotation actions are already **delta** (relative to current pose). Gripper and base_motion are **absolute** commands. No extra delta transform is needed for EE dims.

---

## 4. Pi0.5 Action Space Convention

### Pre-trained Layout (from `docs/norm_stats.md`)
The pi0.5 base model was pre-trained with this fixed semantic layout:
```
dim_0:dim_5   → left arm joint angles (6D, radians)
dim_6         → left arm gripper position (1D, [0,1])
dim_7:dim_12  → right arm joint angles (bimanual only, 6D)
dim_13        → right arm gripper position (bimanual only, 1D)
dim_14:dim_15 → x-y base velocity (mobile only, 2D)
```
For 7-DoF robots (Franka): dims 0-6 for joints, dim 7 for gripper.
State uses the same layout (minus base velocity).

### Mismatch with Robocasa
Robocasa uses **Cartesian EE delta** actions (OSC_POSE), not joint angle actions. The pi0.5 base model was pre-trained on **joint position/velocity** actions. There is no semantic alignment between the pre-trained action dimensions and robocasa's 12D action space.

### Decision: Pack as-is (Option B)
We pack robocasa's 12D actions into dims 0-11 without trying to remap to the pre-trained layout. The model will learn the new action representation through finetuning. Fresh norm stats will be computed on robocasa data. This is the simplest approach and avoids error-prone remapping.

---

## 5. Pi0.5 LIBERO Pipeline (Reference)

### LIBERO Specs for Comparison
| Property | LIBERO | Robocasa |
|----------|--------|----------|
| State dim | 8 (EEF pos + axis-angle + gripper) | 16 (base pose + EE pose + gripper) |
| Action dim | 7 (6 joints + 1 gripper) | 12 (4 base + 1 mode + 3 EE pos + 3 EE rot + 1 gripper) |
| Cameras | 2 (base + wrist) | 3 (left + right + wrist) |
| Action type | Delta (already in data) | Mixed (EE delta, gripper absolute) |
| FPS | 10 | 20 |
| Dataset key for actions | `actions` (plural) | `action` (singular) |

### Pi05 LIBERO Config (`src/openpi/training/config.py:743`)
```python
TrainConfig(
    name="pi05_libero",
    model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
    data=LeRobotLiberoDataConfig(
        repo_id="physical-intelligence/libero",
        base_config=DataConfig(prompt_from_task=True),
        extra_delta_transform=False,
    ),
    batch_size=256,
    lr_schedule=CosineDecaySchedule(warmup_steps=10_000, peak_lr=5e-5, ...),
    optimizer=AdamW(clip_gradient_norm=1.0),
    ema_decay=0.999,
    weight_loader=CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
    num_train_steps=30_000,
)
```

### LIBERO Transform Pipeline
1. **RepackTransform**: `observation/image` -> `image`, `observation/wrist_image` -> `wrist_image`, `observation/state` -> `state`, `actions` -> `actions`, `prompt` -> `prompt`
2. **LiberoInputs**: Parses images to uint8 (H,W,C), maps to `base_0_rgb`/`left_wrist_0_rgb`/`right_wrist_0_rgb` (3rd zero-padded), passes state and actions
3. **Normalize**: Quantile normalization (q01/q99) for pi0.5
4. **ModelTransforms**: InjectDefaultPrompt, ResizeImages(224,224), TokenizePrompt, PadStatesAndActions(32)
5. **LiberoOutputs** (inference only): Slices padded actions back to 7 dims

### Key Files to Modify
- `src/openpi/policies/libero_policy.py` — pattern to follow for `robocasa_policy.py`
- `src/openpi/training/config.py` — add robocasa data config + train config
- `scripts/compute_norm_stats.py` — run to compute norm stats

---

## 6. Integration Plan

### What Needs to Be Created

#### A. `src/openpi/policies/robocasa_policy.py`

**RobocasaInputs** — maps robocasa data to model format:
- State: `observation.state` (16D) — pass through as-is
- Images: Map 3 robocasa cameras to pi0.5's 3 image slots:
  - `observation.images.robot0_agentview_left` -> `base_0_rgb`
  - `observation.images.robot0_eye_in_hand` -> `left_wrist_0_rgb`
  - `observation.images.robot0_agentview_right` -> `right_wrist_0_rgb`
- All 3 image masks set to `True` (we have all 3 cameras)
- Actions: pass through 12D actions
- Prompt: pass through

**RobocasaOutputs** — slices model output back to 12D actions:
```python
return {"actions": np.asarray(data["actions"][:, :12])}
```

#### B. `LeRobotRobocasaDataConfig` in `config.py`

**RepackTransform** — maps LeRobot keys to standard keys:
```python
{
    "observation.images.robot0_agentview_left": "agentview_left",
    "observation.images.robot0_agentview_right": "agentview_right",
    "observation.images.robot0_eye_in_hand": "eye_in_hand",
    "observation.state": "state",
    "action": "actions",      # Note: robocasa uses "action" (singular)
}
```

**Critical:** set `action_sequence_keys=("action",)` since robocasa uses singular `action`.

**Delta actions:** The EE position/rotation dims [5:8, 8:11] are already delta in the data. Base motion [0:4] is velocity (delta-like). Control mode [4:5] and gripper [11:12] are absolute. No extra delta transform needed (same as LIBERO's `extra_delta_transform=False`).

#### C. TrainConfig for robocasa

```python
TrainConfig(
    name="pi05_robocasa",
    model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
    data=LeRobotRobocasaDataConfig(
        repo_id="<local-path-to-combined-dataset>",
        base_config=DataConfig(prompt_from_task=True),
    ),
    batch_size=256,  # May need to reduce based on GPU memory
    lr_schedule=CosineDecaySchedule(warmup_steps=10_000, peak_lr=5e-5, ...),
    optimizer=AdamW(clip_gradient_norm=1.0),
    ema_decay=0.999,
    weight_loader=CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
    num_train_steps=30_000,
)
```

### D. Local Dataset Handling

LeRobot `repo_id` can be a local path. The two task datasets need to be either:
1. **Combined into a single LeRobot dataset** — merge both tasks' episodes into one dataset with a unified task index
2. **Loaded separately** — train on each task individually

Option 1 (combined) is preferred for multi-task finetuning. This requires writing a small script to merge the two datasets.

Alternatively, `repo_id` can point to a local directory path. LeRobot's `LeRobotDatasetMetadata(repo_id)` handles local paths.

---

## 7. Design Decisions

### Camera Mapping
The pi0.5 model has exactly 3 image slots: `base_0_rgb`, `left_wrist_0_rgb`, `right_wrist_0_rgb`. Robocasa has exactly 3 cameras, so we have a perfect 1:1 mapping. The natural mapping:
- `robot0_agentview_left` -> `base_0_rgb` (third-person view = "base" camera)
- `robot0_eye_in_hand` -> `left_wrist_0_rgb` (wrist camera = "wrist" slot)
- `robot0_agentview_right` -> `right_wrist_0_rgb` (second third-person view)

All image masks = True (no zero-padding needed).

### Action Horizon
LIBERO uses `action_horizon=10`. Robocasa is at 20 fps (vs LIBERO at 10 fps), so action chunks span half the real-time duration. Options:
- Keep `action_horizon=10` (0.5 seconds of actions at 20fps) — simpler, good starting point
- Increase to `action_horizon=20` to match the same real-time window — may improve long-horizon behaviors

Start with `action_horizon=10`.

### State Representation
Robocasa state is 16D vs LIBERO's 8D. The pi0.5 model pads state to `action_dim=32`, so 16D fits fine. The state includes base pose information that LIBERO doesn't have, but this should be handled naturally by normalization.

### Delta Actions
Robocasa EE actions [5:11] are already delta. Base velocity [0:4] is effectively delta. Control mode [4:5] and gripper [11:12] are absolute. This matches the "no extra delta" pattern from LIBERO. Set `extra_delta_transform=False`.

### Normalization Strategy
Pi0.5 uses **quantile normalization**: `(x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0`

**Problem dims that should NOT be normalized:**
- `control_mode` [4]: Nearly constant (-1), q01 ~= q99 → division near zero → huge values
- `base_motion` [0:3]: Mostly zero, very tight q01/q99 → same problem
- `gripper_close` [11]: Binary (-1/1), already in correct range

**Solution:** After computing norm stats, manually set identity normalization for these dims by editing `norm_stats.json`:
- Set `q01 = -1.0` and `q99 = 1.0` for action dims [0:5, 11] (base_motion, control_mode, gripper)
- This makes the quantile formula an identity: `(x - (-1)) / (1 - (-1)) * 2 - 1 = x`
- Let the remaining dims [5:11] (EE position/rotation deltas) be normalized normally

For state, similar inspection needed — base rotation quaternion dims [3:7] are constant (0,0,~0.3,~0.6) and may also need identity normalization.

### LoRA vs Full Finetuning
For initial experiments, use **LoRA finetuning** to reduce memory:
```python
model=pi0_config.Pi0Config(
    pi05=True, action_horizon=10, discrete_state_input=False,
    paligemma_variant="gemma_2b_lora",
    action_expert_variant="gemma_300m_lora",
)
```
This freezes the main model and only trains LoRA adapters. Requires less GPU memory (~22.5GB vs ~70GB for full finetuning).

---

## 8. Workflow Steps

1. **Create `robocasa_policy.py`** with `RobocasaInputs` and `RobocasaOutputs`
2. **Create `LeRobotRobocasaDataConfig`** in `config.py` with repack transforms
3. **Add `TrainConfig`** for `pi05_robocasa` in `config.py`
4. **Point `repo_id`** to local dataset path (or merge datasets)
5. **Compute norm stats**: `uv run scripts/compute_norm_stats.py --config-name pi05_robocasa`
6. **Fix norm stats**: Set identity normalization (q01=-1, q99=1) for degenerate action dims [0:5, 11] and any degenerate state dims in the generated `norm_stats.json`
7. **Train**: `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_robocasa --exp-name=robocasa_test`
8. **Serve**: `uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_robocasa --policy.dir=<checkpoint>`

---

## 9. Potential Issues

1. **Action space mismatch with pre-training**: Pi0.5 was pre-trained on joint angle actions; robocasa uses EE delta (Cartesian) actions. The model must learn a completely new action representation through finetuning. This may require more training steps or data than a matched-action-space finetuning.

2. **Normalization of degenerate dims**: `control_mode` [4] and `base_motion` [0:3] are near-constant. Normalizing them with quantile normalization would produce near-zero denominators and extreme values. These dims must use identity normalization (q01=-1, q99=1). See Section 7 Normalization Strategy.

3. **State quaternions**: State includes quaternion components (indices 3:7 and 10:14). Quaternions have the antipodal equivalence issue (q and -q represent the same rotation). The model should learn to handle this, but it's worth noting.

4. **FPS mismatch**: Robocasa at 20fps vs typical pi0 training at 10fps. The model will predict action chunks at the data's native rate. This is fine as long as inference runs at matching rate.

5. **Dataset combination**: If training on both tasks simultaneously, task diversity within each dataset (105 vs 28 unique instructions) may cause imbalance. The PickPlaceCounterToCabinet task has much more variety.

6. **Local dataset path**: Need to verify that `LeRobotDatasetMetadata` correctly reads from an absolute local path for `repo_id`.
