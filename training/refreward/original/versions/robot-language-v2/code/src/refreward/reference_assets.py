"""Checksum-bound full reference assets; no robot action normalization or execution."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .release_integrity import contained_file, relative_name
from .schema import digest, file_hash


CATALOG_SCHEMA = "refreward-full-reference-catalog-v1"


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def checked_catalog(value):
    if not isinstance(value, dict) or value.get("schema") != CATALOG_SCHEMA:
        raise ValueError("unsupported full-reference catalog")
    if digest({k: v for k, v in value.items() if k != "sha256"}) != value.get("sha256"):
        raise ValueError("full-reference catalog checksum mismatch")
    if not _sha(value.get("source_archive_index")) or not value.get("camera_group"):
        raise ValueError("catalog archive/camera binding missing")
    datasets = value.get("datasets")
    if not isinstance(datasets, dict) or "joint" not in datasets or set(datasets) - {"joint", "eef"}:
        raise ValueError("explicit joint and optional EEF datasets required")
    for description in datasets.values():
        if (set(description) != {"metadata_files", "dataset_sha256", "state_width", "action_width"}
                or set(description["metadata_files"]) != {"meta/info.json", "meta/episodes.jsonl"}
                or any(not _sha(s) for s in description["metadata_files"].values())
                or not _sha(description["dataset_sha256"])
                or description["dataset_sha256"] != digest({
                    "info": description["metadata_files"]["meta/info.json"],
                    "episodes": description["metadata_files"]["meta/episodes.jsonl"]})
                or any(type(description[k]) is not int or description[k] < 1
                       for k in ("state_width", "action_width"))):
            raise ValueError("invalid dataset metadata binding")
    entries = value.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("nonempty reference catalog required")
    seen = set()
    for row in entries:
        episode = row.get("episode")
        if type(episode) is not int or episode < 0 or episode in seen:
            raise ValueError("distinct nonnegative reference episode IDs required")
        seen.add(episode)
        if (type(row.get("length")) is not int or row["length"] < 1
                or type(row.get("fps")) not in (int, float) or not np.isfinite(row["fps"]) or row["fps"] <= 0
                or not isinstance(row.get("instruction"), str) or not row["instruction"].strip()
                or hashlib.sha256(row["instruction"].encode()).hexdigest() != row.get("instruction_sha256")
                or not _sha(row.get("source_evidence_sha256")) or not _sha(row.get("timeline_sha256"))):
            raise ValueError("invalid reference identity, length or timeline")
        if set(row.get("tables", {})) != set(datasets) or not row.get("videos"):
            raise ValueError("all declared trajectory datasets and reference videos required")
        if row.get("primary_camera") not in row["videos"]:
            raise ValueError("primary camera not in reference video inventory")
        for group in ("tables", "videos"):
            for key, asset in row[group].items():
                relative_name(asset["path"])
                if (set(asset) != {"dataset", "path", "sha256", "bytes"}
                        or asset["dataset"] not in datasets or not _sha(asset["sha256"])
                        or type(asset["bytes"]) is not int or asset["bytes"] < 1
                        or (group == "tables" and asset["dataset"] != key)
                        or (group == "videos" and asset["dataset"] != "joint")):
                    raise ValueError("invalid reference asset descriptor")
    return value


def trajectory_arrays(path, *, episode, length, state_width, action_width):
    """Read and validate source units without inventing a policy action conversion."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=[
        "episode_index", "frame_index", "timestamp", "observation.state", "action",
    ], use_threads=False)
    times = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if (table.num_rows != length or not np.all(table["episode_index"].to_numpy() == episode)
            or not np.array_equal(table["frame_index"].to_numpy(), np.arange(length))
            or times.shape != (length,) or not np.isfinite(times).all() or np.any(times < 0)
            or np.any(np.diff(times) <= 0)
            or states.shape != (length, state_width) or actions.shape != (length, action_width)
            or not np.isfinite(states).all() or not np.isfinite(actions).all()):
        raise ValueError("source trajectory identity, timeline, shape or finite-value mismatch")
    return {"timestamps": times, "states": states, "actions": actions}


def timeline_hash(timestamps):
    return hashlib.sha256(np.asarray(timestamps, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class ReferenceHandle:
    episode: int
    instruction: str
    length: int
    fps: float
    source_evidence_sha256: str
    catalog_sha256: str
    primary_camera: str
    video_paths: dict
    table_paths: dict

    def receipt(self):
        return {
            "episode": self.episode, "instruction": self.instruction,
            "length": self.length, "fps": self.fps,
            "source_evidence_sha256": self.source_evidence_sha256,
            "catalog_sha256": self.catalog_sha256, "primary_camera": self.primary_camera,
            "video_paths": {k: str(v) for k, v in self.video_paths.items()},
            "table_paths": {k: str(v) for k, v in self.table_paths.items()},
            "raw_assets_verified": True, "policy_actions_normalized": False,
            "execution_authorized": False,
        }


class ReferenceCatalog:
    def __init__(self, manifest, dataset_roots, *, expected_sha256, archive=None):
        self.path = Path(manifest)
        self.document_sha256 = file_hash(self.path)
        self.value = checked_catalog(json.loads(self.path.read_text()))
        if not _sha(expected_sha256) or self.value["sha256"] != expected_sha256:
            raise ValueError("catalog differs from expected trusted identity")
        if set(dataset_roots) != set(self.value["datasets"]):
            raise ValueError("explicit roots for exactly the catalog datasets required")
        self.roots = {k: Path(v).resolve() for k, v in dataset_roots.items()}
        self.entries = {row["episode"]: row for row in self.value["entries"]}
        self.verify_metadata()
        if archive is not None:
            if (archive.index_key != self.value["source_archive_index"]
                    or set(archive.entries) != set(self.entries)):
                raise ValueError("catalog does not cover exactly the frozen feature archive")
            for i, entry in archive.entries.items():
                row = self.entries[i]
                instruction_sha = entry.get("instruction_sha256")
                if instruction_sha is None:
                    instruction_sha = entry["evidence"]["instruction_sha256"]
                if (entry["evidence_sha256"] != row["source_evidence_sha256"]
                        or instruction_sha != row["instruction_sha256"]):
                    raise ValueError("reference catalog/feature evidence identity mismatch")

    def verify_metadata(self):
        if file_hash(self.path) != self.document_sha256:
            raise ValueError("reference catalog changed after loading")
        if digest({k: v for k, v in self.value.items() if k != "sha256"}) != self.value["sha256"]:
            raise ValueError("in-memory reference catalog changed")
        for label, description in self.value["datasets"].items():
            for name, checksum in description["metadata_files"].items():
                if file_hash(contained_file(self.roots[label], name)) != checksum:
                    raise ValueError("reference source metadata changed")

    def _asset(self, descriptor):
        path = contained_file(self.roots[descriptor["dataset"]], descriptor["path"])
        if path.stat().st_size != descriptor["bytes"] or file_hash(path) != descriptor["sha256"]:
            raise ValueError("full reference asset checksum/size mismatch")
        return path

    def resolve(self, episode):
        if type(episode) is not int or episode not in self.entries:
            raise ValueError("reference episode absent from catalog")
        self.verify_metadata()
        row = self.entries[episode]
        return ReferenceHandle(
            episode, row["instruction"], row["length"], float(row["fps"]),
            row["source_evidence_sha256"], self.value["sha256"], row["primary_camera"],
            {k: self._asset(v) for k, v in row["videos"].items()},
            {k: self._asset(v) for k, v in row["tables"].items()},
        )

    def trajectories(self, handle):
        if handle.catalog_sha256 != self.value["sha256"] or handle != self.resolve(handle.episode):
            raise ValueError("reference handle identity changed")
        row = self.entries[handle.episode]
        arrays = {}
        for label, path in handle.table_paths.items():
            spec = self.value["datasets"][label]
            arrays[label] = trajectory_arrays(
                path, episode=handle.episode, length=handle.length,
                state_width=spec["state_width"], action_width=spec["action_width"])
            if timeline_hash(arrays[label]["timestamps"]) != row["timeline_sha256"]:
                raise ValueError("paired reference trajectory timelines differ")
            self._asset(row["tables"][label])
        return arrays

    def frames(self, handle, indices, *, cameras=None):
        """Decode exact source frame indices; complete candidate video is permitted."""
        import av

        if (not isinstance(indices, (list, tuple)) or not indices
                or any(type(i) is not int for i in indices)
                or list(indices) != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= handle.length):
            raise ValueError("sorted distinct valid candidate frame indices required")
        if handle != self.resolve(handle.episode):
            raise ValueError("reference handle changed")
        chosen = list(handle.video_paths) if cameras is None else list(cameras)
        if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(handle.video_paths):
            raise ValueError("explicit declared reference cameras required")
        arrays = self.trajectories(handle)
        times = arrays["joint"]["timestamps"]
        wanted, output = set(indices), {}
        for camera in chosen:
            frames, count = [], 0
            with av.open(str(handle.video_paths[camera])) as container:
                if len(container.streams.video) != 1:
                    raise ValueError("one video stream per declared camera required")
                stream = container.streams.video[0]
                stream.thread_type = "NONE"
                stream.codec_context.thread_count = 1
                for count, frame in enumerate(container.decode(stream), start=1):
                    index = count - 1
                    if index in wanted:
                        if frame.time is None or abs(float(frame.time) - times[index]) > .51 / handle.fps:
                            raise ValueError("reference video and trajectory timestamps differ")
                        frames.append(frame.to_image().convert("RGB"))
            if count != handle.length or len(frames) != len(indices):
                raise ValueError("decoded reference video frame count differs")
            self._asset(self.entries[handle.episode]["videos"][camera])
            output[camera] = frames
        return output
