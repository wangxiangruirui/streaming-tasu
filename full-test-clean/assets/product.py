"""Inference entry for a v3.1 export and its adjacent recipe.json."""
from pathlib import Path
import hashlib
import json

import torch

from v31_lookahead import Lookahead
from v31_stream import load_streaming_sensevoice


def load_product(checkpoint, model_dir, device="cpu"):
    path = Path(checkpoint)
    recipe = json.loads((path.parent / "recipe.json").read_text())
    assert recipe["name"] == "v3.1" and recipe["history_floor_frames"] == 30
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == recipe["sha256"]
    sv = load_streaming_sensevoice(str(model_dir), pos_offset=recipe["pos_offset"],
                                   keep_task_embedding=False, attention_mode=recipe["attention_mode"],
                                   history_multiplier=recipe["history_multiplier"],
                                   history_floor_frames=recipe["history_floor_frames"], verbose=False)
    sv.model.load_state_dict(torch.load(path, map_location="cpu", mmap=True, weights_only=True), strict=True)
    return sv.to(device).eval()


def online_mode(model, right_context):
    if right_context not in (0, 1, 2):
        raise ValueError("R must be 0, 1 or 2")
    return Lookahead(model, right_context)
