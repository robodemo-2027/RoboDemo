"""One RGB camera observation to the existing initial-only encoder contract."""

import hashlib
from pathlib import Path

from PIL import Image

from .frozen_bank import commit_json
from .preprocessing import letterbox
from .schema import Frame, InitialEvidence, digest, file_hash


def prepare_observation(instruction, image, camera_group, output):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("nonempty original instruction required; no automatic rewriting")
    if not isinstance(camera_group, str) or not camera_group.strip():
        raise ValueError("explicit compatible camera identity required")
    if (not isinstance(image, Image.Image) or image.mode != "RGB"
            or min(image.size) < 1 or max(image.size) > 8192
            or image.getexif().get(274, 1) != 1):
        raise ValueError("upright RGB image up to 8192 pixels per side required")
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("observation output must be new; never overwrite query evidence")
    output.mkdir(parents=True, exist_ok=False)
    source, canonical = output / "initial-source.png", output / "initial-qwen.png"
    # This is frozen encoder input preprocessing, not publication-figure rendering.
    image.save(source, format="PNG")
    boxed, _, transform = letterbox(image, 448)
    boxed.save(canonical, format="PNG")
    frame = Frame(
        frame_id="initial-" + file_hash(source)[:24], source_index=0,
        timestamp=0., normalized_time=0.,
        image_path=str(canonical), image_sha256=file_hash(canonical), width=448, height=448,
        original_image_path=str(source), original_image_sha256=file_hash(source),
        source_width=image.width, source_height=image.height, letterbox=transform.to_dict())
    value = InitialEvidence(
        instruction=instruction, instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
        camera_group=camera_group, initial=frame)
    commit_json(output / "initial-evidence.json", {
        "schema": "refreward-single-rgb-initial-observation-v1", "evidence": value.model_dump(),
        "evidence_sha256": digest(value), "input_frames": 1,
        "query_future_used": False, "instruction_rewritten": False,
        "source_rgb_pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "source_rgb_shape": [image.height, image.width, 3],
    })
    return value
