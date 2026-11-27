"""IG-10K full-shot data with human references and recorded robot transitions."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from demottt.data.robodojo import EpisodeTBPTTBatchSampler


ACTION_KEY = "action.qpos_gripper_actions"
STATE_KEY = "observation.qpos_gripper_states"
VIDEO_KEY = "observation.images.zed2i"
SAMPLING = {
    "version": "ig-human-uniform-quarters-v1",
    "chunks": 4,
    "semantic_frames_per_chunk": 12,
    "temporal_frames_per_chunk": 16,
    "partition": "equal_nonoverlapping_frame_quarters",
    "sampling": "rounded_linspace_including_endpoints",
    "short_clips": "explicit_repeated_indices_not_fabricated_motion",
}
SAMPLER_HASH = hashlib.sha256(json.dumps(SAMPLING, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sampling_indices(length, count):
    if length < 4:
        raise ValueError("A human demonstration must contain at least four frames")
    return np.stack([
        np.rint(np.linspace(part[0], part[-1], count)).astype(np.int64)
        for part in np.array_split(np.arange(length), 4)
    ])


def normalize_slots(values, bounds, width):
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1] != width or not np.isfinite(values).all():
        raise ValueError(f"Expected finite source vectors of width {width}")
    low, high = np.asarray(bounds["min"]), np.asarray(bounds["max"])
    scale = high - low
    normalized = np.where(scale > 1e-8, 2 * (values - low) / np.maximum(scale, 1e-8) - 1, 0)
    if not np.isfinite(normalized).all():
        raise ValueError("Non-finite normalized data")
    output = np.zeros((*values.shape[:-1], 60), dtype=np.float32)
    output[..., :width] = normalized
    return output


def denormalize_actions(values, bounds):
    values = np.asarray(values)[..., :16]
    low, high = np.asarray(bounds["min"]), np.asarray(bounds["max"])
    return (values + 1) * (high - low) / 2 + low


def choose_reference(seed, robot_uid, count):
    if count <= 0:
        raise ValueError("Empty human candidate pool")
    digest = hashlib.sha256(f"{seed}:{robot_uid}:human-reference".encode()).digest()
    return int.from_bytes(digest[:8], "little") % count


def read_frames(path, frame_indices, fps, *, max_width=384):
    """Seek by presentation timestamps; never infer episodes from video filenames."""
    import av

    requested = [int(i) for i in frame_indices]
    wanted = set(requested)
    if not wanted or min(wanted) < 0:
        raise ValueError("Invalid frame request")
    found = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        target = int(min(wanted) / fps / float(stream.time_base))
        container.seek(target, stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Dataset video frame has no presentation timestamp")
            index = round(float(frame.pts * stream.time_base) * fps)
            if index > max(wanted):
                break
            if index in wanted:
                width = min(max_width, frame.width)
                height = max(2, round(frame.height * width / frame.width / 2) * 2)
                found[index] = frame.reformat(width=width, height=height, format="rgb24").to_ndarray()
                if len(found) == len(wanted):
                    break
    if wanted - found.keys():
        raise ValueError(f"Missing exact source frames in {path}: {sorted(wanted - found.keys())[:8]}")
    return [found[index] for index in requested]


def _repo_episodes(root, relative, source_hashes):
    import pyarrow.parquet as pq

    repo = root / relative
    info_path = repo / "meta/info.json"
    info = json.loads(info_path.read_text())
    source_hashes[str(info_path)] = file_hash(info_path)
    metadata_paths = sorted((repo / "meta/episodes").rglob("*.parquet"))
    episodes = []
    for path in metadata_paths:
        source_hashes[str(path)] = file_hash(path)
        for row in pq.read_table(path).to_pylist():
            key = f"videos/{VIDEO_KEY}"
            video = repo / info["video_path"].format(
                video_key=VIDEO_KEY, chunk_index=row[f"{key}/chunk_index"],
                file_index=row[f"{key}/file_index"],
            )
            data = repo / info["data_path"].format(
                chunk_index=row["data/chunk_index"], file_index=row["data/file_index"],
            )
            if not video.is_file() or not data.is_file():
                raise FileNotFoundError(f"Incomplete episode media/data: {repo}")
            episodes.append({
                "repo": relative, "episode": int(row["episode_index"]),
                "length": int(row["length"]), "fps": float(info["fps"]),
                "video": str(video), "data": str(data),
                "video_start_frame": round(float(row[f"{key}/from_timestamp"]) * info["fps"]),
            })
    if len(episodes) != int(info["total_episodes"]):
        raise ValueError(f"Episode count mismatch: {repo}")
    return sorted(episodes, key=lambda value: value["episode"])


def prepare_manifest(dataset_root, mapping_path, descriptions_path, destination, *, seed=42):
    root = Path(dataset_root).resolve()
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {destination}")
    all_mappings = json.loads(Path(mapping_path).read_text())["task_mappings"]
    mapping = [task for task in all_mappings if task["sim_task_id"]]
    if len(mapping) != 50 or any(len(task["sim_task_id"]) != 4 for task in mapping):
        raise ValueError("Full-shot requires exactly 50 task mappings with four simulation levels")
    descriptions = json.loads(Path(descriptions_path).read_text())
    source_hashes = {
        str(Path(mapping_path).resolve()): file_hash(mapping_path),
        str(Path(descriptions_path).resolve()): file_hash(descriptions_path),
    }
    robots, humans, all_stats = [], {}, []
    for task in mapping:
        human_id = task["human_task_id"]
        refs = _repo_episodes(root, f"imitator_human_v1/{human_id}", source_hashes)
        for ref in refs:
            ref["uid"] = f"{human_id}:{ref['episode']}"
            ref["task"] = human_id
        humans[human_id] = refs
        # Human task text is allowed; simulator-specific solutions and level IDs are not policy inputs.
        language = str(descriptions[human_id][0]).split(";")[0].strip()
        for sim_id in task["sim_task_id"]:
            relative = f"imitator_sim_v1_zed2i/{sim_id}"
            episodes = _repo_episodes(root, relative, source_hashes)
            if len(episodes) != 50:
                raise ValueError(f"Expected all 50 episodes: {relative}")
            stats_path = root / relative / "meta/stats.json"
            source_hashes[str(stats_path)] = file_hash(stats_path)
            all_stats.append(json.loads(stats_path.read_text()))
            for episode in episodes:
                episode["uid"] = f"{sim_id}:{episode['episode']}"
                episode["task"], episode["language"] = human_id, language
                episode["reference_index"] = choose_reference(seed, episode["uid"], len(refs))
                robots.append(episode)
    if len(mapping) != 50 or len(robots) != 10000:
        raise ValueError(f"Full-shot requires 50 tasks / 10,000 robots, got {len(mapping)} / {len(robots)}")
    bounds = {}
    for key, width in ((ACTION_KEY, 16), (STATE_KEY, 18)):
        low = np.min([value[key]["min"] for value in all_stats], axis=0)
        high = np.max([value[key]["max"] for value in all_stats], axis=0)
        if low.shape != (width,) or not np.isfinite([low, high]).all() or np.any(high < low):
            raise ValueError("Invalid global full-shot normalization bounds")
        bounds[key] = {"min": low.tolist(), "max": high.tolist()}
    manifest = {
        "schema": "demottt-imitationgame-fullshot-v1", "seed": int(seed),
        "dataset_root": str(root), "robot_count": len(robots), "task_count": len(mapping),
        "human_count": sum(map(len, humans.values())), "robots": robots, "humans": humans,
        "normalization": bounds, "normalization_source": "global_training_release_min_max",
        "action_slots": list(range(16)), "state_slots": list(range(18)),
        "sampler": SAMPLING, "sampler_sha256": SAMPLER_HASH,
        "reference_selection": "seeded_uniform_base_human_pool_fixed_per_robot_episode",
        "source_hashes": source_hashes, "terminal_action": "exclude_last_duplicated_row",
        "excluded_non_simulation_mappings": [
            task["human_task_id"] for task in all_mappings if not task["sim_task_id"]
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def prepare_task_subset(source, destination, tasks):
    """Select whole tasks; never mix a subset run with the full-shot receipt."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {destination}")
    manifest = json.loads(source.read_text())
    if manifest["schema"] != "demottt-imitationgame-fullshot-v1":
        raise ValueError("Subset source must be the original full-shot manifest")
    tasks = list(tasks)
    if not 1 <= len(tasks) <= 50 or len(set(tasks)) != len(tasks) or set(tasks) - manifest["humans"].keys():
        raise ValueError("The subset requires 1-50 distinct available task IDs")
    manifest["robots"] = [row for row in manifest["robots"] if row["task"] in tasks]
    manifest["humans"] = {task: manifest["humans"][task] for task in tasks}
    manifest.update(
        schema="demottt-imitationgame-task-subset-v1",
        selected_tasks=tasks, task_count=len(tasks), robot_count=len(manifest["robots"]),
        human_count=sum(map(len, manifest["humans"].values())),
        parent_manifest=str(source.resolve()), parent_manifest_sha256=file_hash(source),
        normalization_source="selected_tasks_training_release_min_max",
    )
    stats = [
        json.loads((Path(manifest["dataset_root"]) / repo / "meta/stats.json").read_text())
        for repo in sorted({row["repo"] for row in manifest["robots"]})
    ]
    for key, width in ((ACTION_KEY, 16), (STATE_KEY, 18)):
        low = np.min([row[key]["min"] for row in stats], axis=0)
        high = np.max([row[key]["max"] for row in stats], axis=0)
        if low.shape != (width,) or not np.isfinite([low, high]).all() or np.any(high < low):
            raise ValueError("Invalid selected-task normalization")
        manifest["normalization"][key] = {"min": low.tolist(), "max": high.tolist()}
    validate_task_inventory(manifest, tasks)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_task_inventory(manifest, selected_tasks=None):
    expected = set(selected_tasks or manifest["humans"])
    if set(manifest["humans"]) != expected or {row["task"] for row in manifest["robots"]} != expected:
        raise ValueError("Manifest tasks do not match the requested task scope")
    if manifest["task_count"] != len(expected) or manifest["robot_count"] != 200 * len(expected):
        raise ValueError("Task/robot inventory counts do not match")
    if len(manifest["robots"]) != manifest["robot_count"]:
        raise ValueError("Robot inventory length mismatch")
    if len({row["uid"] for row in manifest["robots"]}) != len(manifest["robots"]):
        raise ValueError("Duplicate robot episode IDs")
    for task in expected:
        counts = Counter(row["repo"] for row in manifest["robots"] if row["task"] == task)
        if len(counts) != 4 or set(counts.values()) != {50}:
            raise ValueError("Every selected task must retain four complete 50-episode levels")


class ImitationGameDataset(Dataset):
    def __init__(self, manifest_path, *, expected_sha256, segment_length=8, reference_cache_size=4):
        if file_hash(manifest_path) != expected_sha256:
            raise ValueError("ImitationGame manifest checksum mismatch")
        self.manifest = json.loads(Path(manifest_path).read_text())
        if self.manifest["schema"] not in {
            "demottt-imitationgame-fullshot-v1", "demottt-imitationgame-task-subset-v1",
        }:
            raise ValueError("Unsupported ImitationGame manifest")
        if self.manifest["sampler_sha256"] != SAMPLER_HASH:
            raise ValueError("Human sampling contract changed")
        self.robots = self.manifest["robots"]
        self.segment_length = int(segment_length)
        self.reference_cache_size = int(reference_cache_size)
        if self.reference_cache_size < 1:
            raise ValueError("Reference decode cache size must be positive")
        self.samples, self.tbptt_episode_sequences = [], []
        self._tables, self._references = OrderedDict(), OrderedDict()
        for robot_index, episode in enumerate(self.robots):
            # Only full windows are supervised; never invent a terminal action.
            count = (episode["length"] - 1) // self.segment_length
            if count < 1:
                raise ValueError(f"No full supervised window: {episode['uid']}")
            sequence = []
            for chunk in range(count):
                sequence.append(len(self.samples))
                self.samples.append((robot_index, chunk, count))
            self.tbptt_episode_sequences.append(sequence)

    def __len__(self):
        return len(self.samples)

    def _trajectory_arrays(self, episode):
        import pyarrow.parquet as pq

        key = episode["data"]
        if key not in self._tables:
            self._tables[key] = pq.read_table(key, columns=[
                "episode_index", "frame_index", ACTION_KEY, STATE_KEY,
            ])
            while len(self._tables) > 8:
                self._tables.popitem(last=False)
        self._tables.move_to_end(key)
        table = self._tables[key]
        selected = table.filter(np.asarray(table["episode_index"]) == episode["episode"])
        if selected.num_rows != episode["length"]:
            raise ValueError(f"Robot rows do not match metadata: {episode['uid']}")
        if not np.array_equal(np.asarray(selected["frame_index"]), np.arange(episode["length"])):
            raise ValueError("Non-contiguous robot frames")
        actions = np.asarray(selected[ACTION_KEY].to_pylist(), dtype=np.float32)
        states = np.asarray(selected[STATE_KEY].to_pylist(), dtype=np.float32)
        return (
            normalize_slots(actions, self.manifest["normalization"][ACTION_KEY], 16),
            normalize_slots(states, self.manifest["normalization"][STATE_KEY], 18),
        )

    def _reference(self, episode):
        ref = self.manifest["humans"][episode["task"]][episode["reference_index"]]
        if ref["uid"] not in self._references:
            semantic = sampling_indices(ref["length"], 12)
            temporal = sampling_indices(ref["length"], 16)
            needed = sorted(set(semantic.flatten()) | set(temporal.flatten()))
            frames = read_frames(ref["video"], np.asarray(needed) + ref["video_start_frame"], ref["fps"])
            by_frame = dict(zip(needed, frames))
            demo = [{
                "image": [by_frame[int(index)]], "phase_id": phase,
                "relative_timestamp_s": int(index) / ref["fps"],
                "frame_index": int(index), "context_fps": ref["fps"],
                "motion_ttt_writer_valid": True,
                "reference_cache_key": ref["uid"],
            } for phase in range(4) for index in semantic[phase]]
            clips = np.stack([[by_frame[int(index)] for index in phase] for phase in temporal])
            self._references[ref["uid"]] = (demo, torch.from_numpy(clips).permute(0, 1, 4, 2, 3))
            while len(self._references) > self.reference_cache_size:
                self._references.popitem(last=False)
        demo, clips = self._references[ref["uid"]]
        self._references.move_to_end(ref["uid"])
        return ref, demo, clips

    def __getitem__(self, index):
        robot_index, chunk, count = self.samples[int(index)]
        episode = self.robots[robot_index]
        start = chunk * self.segment_length
        anchors = np.arange(start, start + self.segment_length)
        images = read_frames(
            episode["video"], anchors + episode["video_start_frame"], episode["fps"],
        )
        actions, states = self._trajectory_arrays(episode)
        steps = []
        for frame, image in zip(anchors, images):
            valid = min(30, episode["length"] - 1 - int(frame))
            action = np.zeros((30, 60), np.float32)
            mask = np.zeros((30, 60), np.int32)
            action[:valid] = actions[frame:frame + valid]
            if valid < 30:
                action[valid:] = action[valid - 1]
            mask[:valid, :16] = 1
            steps.append({
                "image": [image], "lang": episode["language"], "state": states[frame:frame + 1],
                "action": action, "action_mask": mask, "valid_action_steps": valid,
                "frame_index": int(frame), "context_fps": episode["fps"],
                "relative_timestamp_s": int(frame) / episode["fps"],
                "task_id": episode["task"], "constraint_id": "unconstrained",
                "semantic_id": episode["task"], "motion_ttt_writer_valid": True,
            })
        ref, demonstration, clips = self._reference(episode)
        result = {
            "trajectory": steps, "demonstration": demonstration, "memory_prefix": [],
            "demonstration_episode_id": ref["uid"], "reference_cache_key": ref["uid"],
            "retrieval_temporal_frames": clips,
            "demonstration_metadata": {
                "task_id": episode["task"], "constraint_id": "unconstrained", "semantic_id": episode["task"],
            },
            "tbptt_episode_id": episode["uid"], "tbptt_reset": chunk == 0,
            "tbptt_chunk_index": chunk, "tbptt_expected_age": max(0, start - 1),
            "tbptt_terminal": chunk == count - 1,
        }
        if chunk > 0:
            result["execution_previous_step"] = {"action": actions[start - 1:start], "valid_action_steps": 1}
        return result


def identity_collate(samples):
    return samples


class FullShotEpisodeSampler(EpisodeTBPTTBatchSampler):
    """Balance lane lengths, then randomize episode order without breaking TBPTT."""

    def __init__(self, *args, pad_lanes=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.pad_lanes = bool(pad_lanes)

    def _rank_lanes(self):
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.episode_sequences)))
        rng.shuffle(order)
        lanes = [[] for _ in range(self.world_size * self.batch_size)]
        loads = [0] * len(lanes)
        for index in sorted(order, key=lambda i: len(self.episode_sequences[i]), reverse=True):
            lane = min(range(len(lanes)), key=lambda i: loads[i])
            lanes[lane].append(self.episode_sequences[index])
            loads[lane] += len(self.episode_sequences[index])
        for lane in lanes:
            rng.shuffle(lane)
        flattened = [[index for episode in lane for index in episode] for lane in lanes]
        waves = min(map(len, flattened))
        if waves <= 0:
            raise ValueError("Too few episodes for the assigned GPU lanes")
        if self.pad_lanes:
            # Replay only each lane's own real episodes, from their reset boundary.
            # This covers every original window without inventing terminal frames.
            waves = max(map(len, flattened))
            for lane in flattened:
                original = list(lane)
                while len(lane) < waves:
                    lane.extend(original[:waves - len(lane)])
        return [
            flattened[rank * self.batch_size:(rank + 1) * self.batch_size]
            for rank in range(self.world_size)
        ], waves


def build_imitationgame_dataloader(cfg):
    data = cfg.datasets.vla_data
    dataset = ImitationGameDataset(
        data.imitationgame_manifest, expected_sha256=data.imitationgame_manifest_sha256,
        segment_length=data.segment_length,
        reference_cache_size=max(4, 2 * int(data.per_device_batch_size)),
    )
    world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    sampler = FullShotEpisodeSampler(
        dataset.tbptt_episode_sequences, per_device_batch_size=int(data.per_device_batch_size),
        world_size=world, seed=int(cfg.seed),
        pad_lanes=bool(data.get("pad_episode_lanes", False)),
    )
    workers = int(data.num_workers)
    collate = identity_collate
    if bool(data.get("prepare_main_in_workers", False)):
        from demottt.data.imitationgame_worker import ImitationGameWorkerCollator
        collate = ImitationGameWorkerCollator(
            str(cfg.framework.qwenvl.base_vlm), int(cfg.framework.backbone.max_length),
            chunk_size=1, prepare_auxiliary=False,
        )
    return DataLoader(
        dataset, batch_sampler=sampler, collate_fn=collate, num_workers=workers,
        prefetch_factor=int(data.prefetch_factor) if workers else None,
        persistent_workers=bool(data.persistent_workers) if workers else False,
        pin_memory=bool(data.pin_memory),
    )
