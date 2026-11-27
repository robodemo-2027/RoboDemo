"""Read-only RoboDojo LeRobot v2.1 adapter; generated evidence stays remote."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .preprocessing import letterbox, sample_indices
from .schema import CandidateEvidence, Episode, Frame, digest, file_hash


class RoboDojo:
    def __init__(self, root, camera="observation.images.cam_high"):
        self.root = Path(root).resolve()
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.episodes = [json.loads(x) for x in (self.root / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
        self.camera = camera
        if self.info["codebase_version"] != "v2.1":
            raise ValueError("only verified LeRobot v2.1 schema is supported")
        if camera not in self.info["features"] or self.info["features"][camera]["dtype"] != "video":
            raise ValueError("requested camera is not a declared video stream")
        if len(self.episodes) != self.info["total_episodes"]:
            raise ValueError("episode metadata count mismatch")
        if len({x["episode_index"] for x in self.episodes}) != len(self.episodes):
            raise ValueError("duplicate episode index in dataset")
        self.by_index = {x["episode_index"]: x for x in self.episodes}
        self.dataset_hash = digest({"info": file_hash(self.root / "meta/info.json"),
                                    "episodes": file_hash(self.root / "meta/episodes.jsonl")})

    def paths(self, index):
        values = {"episode_chunk": index // self.info["chunks_size"],
                  "episode_index": index, "video_key": self.camera}
        video = self.root / self.info["video_path"].format(**values)
        parquet = self.root / self.info["data_path"].format(**values)
        for path in (video, parquet):
            if not path.is_file() or not path.resolve().is_relative_to(self.root):
                raise ValueError("missing media or path outside declared dataset")
        return video, parquet

    def inventory(self):
        return {
            "dataset_root": str(self.root), "schema": self.info["codebase_version"],
            "metadata_episode_count": len(self.episodes),
            "metadata_frame_count": sum(x["length"] for x in self.episodes),
            "declared_tasks": self.info["total_tasks"], "camera": self.camera,
            "dataset_sha256": self.dataset_hash,
            "all_media_verified": False, "duplicate_scene_groups_verified": False,
        }

    def build_smoke_episode(self, index, output):
        import av
        import pyarrow.parquet as pq

        row = self.by_index[index]
        if len(row["tasks"]) != 1:
            raise ValueError("ambiguous episode instruction")
        video, parquet = self.paths(index)
        table = pq.read_table(parquet, columns=["timestamp", "frame_index", "episode_index"])
        timestamps = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
        frame_ids = table["frame_index"].to_numpy()
        if len(timestamps) != row["length"] or not np.array_equal(frame_ids, np.arange(len(timestamps))):
            raise ValueError("parquet frame sequence/length mismatch")
        if not np.all(table["episode_index"].to_numpy() == index) or np.any(np.diff(timestamps) <= 0):
            raise ValueError("parquet identity or timestamp mismatch")
        selected = sample_indices(len(timestamps))
        video_hash = file_hash(video)
        output = Path(output) / f"episode-{index:06d}-{video_hash[:12]}"
        output.mkdir(parents=True, exist_ok=True)
        frames, count = [], 0
        decoder = {}
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            decoder = {"codec": stream.codec_context.name, "width": stream.width,
                       "height": stream.height, "average_rate": str(stream.average_rate)}
            for count, decoded in enumerate(container.decode(stream), start=1):
                source_index = count - 1
                if source_index not in selected:
                    continue
                if decoded.time is None or abs(float(decoded.time) - timestamps[source_index]) > 0.51 / self.info["fps"]:
                    raise ValueError("video/parquet timestamp disagreement")
                original = decoded.to_image().convert("RGB")
                canonical, mask, transform = letterbox(original, 448)
                original_path = output / f"source-{source_index:06d}.png"
                path = output / f"qwen-{source_index:06d}.png"
                for image, dest in ((original, original_path), (canonical, path)):
                    if dest.exists():
                        from PIL import Image
                        if Image.open(dest).convert("RGB").tobytes() != image.tobytes():
                            raise ValueError("independent/conflicting evidence already exists")
                    else:
                        image.save(dest)
                tau = (timestamps[source_index] - timestamps[0]) / max(1e-12, timestamps[-1] - timestamps[0])
                frames.append(Frame(
                    frame_id=f"frame-{source_index:06d}", source_index=source_index,
                    timestamp=float(timestamps[source_index]), normalized_time=float(tau),
                    image_path=str(path), image_sha256=file_hash(path), width=448, height=448,
                    original_image_path=str(original_path), original_image_sha256=file_hash(original_path),
                    source_width=original.width, source_height=original.height, letterbox=transform.to_dict(),
                ))
                # Per-frame mask/transform artifacts are shared by student and teacher manifests.
                np.save(output / f"valid-{source_index:06d}.npy", mask, allow_pickle=False)
        if count != row["length"] or len(frames) != len(selected):
            raise ValueError("decoded video count does not match metadata")
        instruction = row["tasks"][0]
        evidence = CandidateEvidence(
            instruction=instruction, instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
            camera_group=f"robodojo-cam-high-v1:{self.dataset_hash[:16]}",
            initial=frames[0], process=frames, video_sha256=video_hash,
        )
        # Exact-video grouping only; near-duplicate scenes/seeds remain unaudited.
        episode = Episode(
            schema_version="refreward-evidence-v1", episode_hash=digest({
                "dataset": self.dataset_hash, "index": index, "video": video_hash,
            }), duplicate_group=video_hash, split="smoke", grouping_verified=False,
            source_dataset=str(self.root), source_episode=index, evidence=evidence,
        )
        (output / "episode.json").write_text(episode.model_dump_json(indent=2))
        (output / "decode.json").write_text(json.dumps({
            "decoded_frames": count, "sampled_frames": len(frames), "decoder": decoder,
            "parquet_sha256": file_hash(parquet), "dataset_sha256": self.dataset_hash,
        }, indent=2))
        return episode, decoder

