"""Read released evidence while keeping query inputs strictly initial-only."""

import json
from pathlib import Path

from .release_integrity import contained_file, relative_name
from .schema import CandidateEvidence, InitialEvidence, digest


def load_episode(root, episode, *, initial_only=True, media_root=None):
    if type(episode) is not int or episode < 0 or type(initial_only) is not bool:
        raise ValueError("nonnegative episode ID and explicit query/candidate mode required")
    root = Path(root).resolve()
    media_root = Path(media_root).resolve() if media_root is not None else root
    found = None
    with contained_file(root, "episodes.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["source_episode"] == episode:
                if found is not None:
                    raise ValueError("duplicate released episode")
                found = row
    if found is None:
        raise ValueError("episode absent from released evidence")
    original = found["portable_evidence"]
    if digest(original) != found["portable_evidence_sha256"]:
        raise ValueError("portable evidence identity mismatch")
    schema = InitialEvidence if initial_only else CandidateEvidence
    value = {k: original[k] for k in schema.model_fields}
    frames = [value["initial"]] if initial_only else [value["initial"], *value["process"]]
    for frame in frames:
        for key in ("image_path", "original_image_path"):
            name = relative_name(frame[key])
            if not name.startswith(f"evidence/episode-{episode:06d}/"):
                raise ValueError("evidence path points to another episode")
            frame[key] = str(contained_file(media_root, name))
    return schema.model_validate(value)
