import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

ROBOCASA_ACTION_DIM = 12
ROBOCASA_STATE_DIM = 16

# Reorder actions from robocasa native to pi0-aligned layout:
#   native:  [base_motion(4), control_mode(1), ee_pos(3), ee_rot(3), gripper(1)]
#   pi0:     [ee_pos(3), ee_rot(3), gripper(1), base_motion(4), control_mode(1)]
_ACTION_REORDER = [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4]
_ACTION_UNREORDER = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]

# Reorder state from robocasa native to pi0-aligned layout:
#   native:  [base_pos(3), base_rot(4), ee_pos_rel(3), ee_rot_rel(4), gripper(2)]
#   pi0:     [ee_pos_rel(3), ee_rot_rel(4), base_pos(3), base_rot(4), gripper(2)]
_STATE_REORDER = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]


def make_robocasa_example() -> dict:
    """Creates a random input example for the Robocasa policy."""
    return {
        "observation/state": np.random.rand(ROBOCASA_STATE_DIM).astype(np.float32),
        "observation/agentview_left": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "observation/agentview_right": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "observation/eye_in_hand": np.random.randint(256, size=(256, 256, 3), dtype=np.uint8),
        "prompt": "pick up the object",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class RobocasaInputs(transforms.DataTransformFn):
    """Converts robocasa dataset inputs to the model's expected format.

    Reorders state and actions to align with pi0's pre-trained layout:
    - Actions: EE dims first (0-5), gripper (6), then base/control_mode (7-11)
    - State: EE dims first (0-6), then base pose (7-13), gripper (14-15)
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        agentview_left = _parse_image(data["observation/agentview_left"])
        agentview_right = _parse_image(data["observation/agentview_right"])
        eye_in_hand = _parse_image(data["observation/eye_in_hand"])

        # Reorder state: EE first, then base, then gripper
        state = np.asarray(data["observation/state"], dtype=np.float32)
        state = state[..., _STATE_REORDER]

        inputs = {
            "state": state,
            "image": {
                "base_0_rgb": agentview_left,
                "left_wrist_0_rgb": eye_in_hand,
                "right_wrist_0_rgb": agentview_right,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_,
            },
        }

        if "actions" in data:
            # Reorder actions: EE first, gripper, then base/control_mode
            actions = np.asarray(data["actions"], dtype=np.float32)
            actions = actions[..., _ACTION_REORDER]
            inputs["actions"] = actions

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class RobocasaOutputs(transforms.DataTransformFn):
    """Converts model outputs back to robocasa's native 12D action format.

    Reverses the reordering done by RobocasaInputs.
    """

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"][:, :ROBOCASA_ACTION_DIM])
        # Unreorder: pi0 layout -> robocasa native layout
        actions = actions[..., _ACTION_UNREORDER]
        return {"actions": actions}
