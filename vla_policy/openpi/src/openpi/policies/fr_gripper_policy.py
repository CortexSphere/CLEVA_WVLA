import dataclasses
import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

def make_fr3gripper_example() -> dict:
    """Creates a random input example for the FR3 Gripper policy."""
    return {
        "state": np.random.rand(7),
        "image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "store the medium red-and-white paper Manner Coffee bag in the SpongeBob box and close the lid",
    }

def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image

@dataclasses.dataclass(frozen=True)
class FR3GripperInputs(transforms.DataTransformFn):
    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:

        base_image = _parse_image(data["image"])
        wrist_image = _parse_image(data["wrist_image"])

        inputs = {
            "state": data["state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        if "value" in data:
            inputs["value"] = data["value"]

        if "prompt_emb" in data:
            inputs["prompt_emb"] = data["prompt_emb"]
            
        # if "advantage_indicator" in data:
        #     inputs["advantage_indicator"] = data["advantage_indicator"]

        return inputs

@dataclasses.dataclass(frozen=True)
class FR3GripperOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:

        outputs = {"actions": np.asarray(data["actions"][:, :7])}
        

        for key in ["action_candidates", "trajectory_values", "best_candidate_idx"]:
            if key in data:

                if key == "action_candidates":
                    outputs[key] = np.asarray(data[key][..., :7])
                else:
                    outputs[key] = data[key]
                    

        if "state" in data:
            outputs["state"] = data["state"]
            
        return outputs