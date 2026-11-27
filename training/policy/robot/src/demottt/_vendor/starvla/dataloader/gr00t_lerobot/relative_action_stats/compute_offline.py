#!/usr/bin/env python3
"""Compute state-relative action statistics offline with multiple workers.

The generated JSON is the versioned cache consumed by training. Every valid
window follows the runtime order exactly:

    camera-frame correction -> SE(3) relative -> rotvec chunk unwrap -> stats

Mean/std/min/max are exact. By default, q01/q99 use a second full scan with an
independent fixed-width histogram for every horizon/pose dimension. This keeps
memory bounded for billion-window datasets while still reading every valid
window. ``--quantile-method exact`` retains all windows and is intended only
for bounded validation runs. Set ``--quantile-samples`` to a positive value to
use a deterministic uniform window sample selected from a hash of
``(episode, base_index)``. The sampled result does not change when
``--workers`` or ``--shards`` changes.

Frames marked by ``is_outlier`` or ``rotvec_episode_unwrap_bad`` are detected
automatically. A complete window is rejected when its state reference or any
of its action target frames is marked bad.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

# --workers owns parallelism. Avoid multiplying it by BLAS/Arrow thread pools.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

try:
    from numba import njit
except ImportError:  # pragma: no cover - exercised only in minimal envs
    njit = None

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[4]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_configs import MODALITY_CONFIGS
from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.camera_quality import (
    CAMERA_FILTER_VERSION,
    CameraFilterConfig,
    evaluate_camera_trajectory,
    invalid_camera_windows,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.relative_stats import (
    _build_meta_signature,
    _effective_delta_indices,
    _iso_now,
    _stats_meta_matches,
    _versioned_stats_filename,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.types import (
    ActionFormat,
    ActionRepresentation,
    ActionType,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.utils import (
    to_json_serializable,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.state_action.batch_ops import (
    compute_relative_xyz_rotvec_chunks,
    to_nvwa_reference_frame_xyz_rotvec,
    to_world_frame_xyz_rotvec,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.rotation_align import (
    unwrap_rotvec_sequence,
)


OFFLINE_STATS_VERSION = 3
SUPPORTED_OFFLINE_STATS_VERSIONS = {OFFLINE_STATS_VERSION}
AUTO_OUTLIER_COLUMNS = ("is_outlier", "rotvec_episode_unwrap_bad", "mibot_invalid")
_U64_MAX = np.iinfo(np.uint64).max
TOTAL_KEYS = (
    "episodes",
    "candidate_windows",
    "valid_windows",
    "outlier_window_rejects",
    "invalid_window_rejects",
    "camera_window_rejects",
    "camera_frame_window_rejects",
    "camera_edge_window_rejects",
    "camera_motion_window_rejects",
    "camera_bad_frames",
    "camera_bad_edges",
    "camera_nonfinite_pose_frames",
    "camera_bad_quaternion_frames",
    "camera_nonfinite_timestamp_frames",
    "camera_nonpositive_dt_edges",
    "camera_translation_jump_edges",
    "camera_rotation_jump_edges",
    "camera_linear_speed_edges",
    "camera_angular_speed_edges",
)


def _empty_totals(*, episodes: int = 0) -> dict[str, int]:
    totals = {key: 0 for key in TOTAL_KEYS}
    totals["episodes"] = episodes
    return totals


def _column_spec(modality: dict[str, Any], group: str, key: str) -> dict[str, Any]:
    if key not in modality.get(group, {}):
        raise KeyError(
            f"{group}.{key} is absent from modality.json; "
            f"available={sorted(modality.get(group, {}))}"
        )
    raw = modality[group][key]
    default_key = "observation.state" if group == "state" else "action"
    return {
        "column": raw.get("original_key", default_key),
        "start": int(raw.get("start", 0)),
        "end": int(raw["end"]),
    }


def _infer_tag(dataset_path: Path, modality: dict[str, Any]) -> str:
    """Infer only the layouts used by the target 0720 training mixture."""
    action_keys = set(modality.get("action", {}))
    if {"left_wrist_pose", "right_wrist_pose"} <= action_keys:
        try:
            with (dataset_path / "meta" / "info.json").open() as file:
                contract = json.load(file).get("handpose_eef_contract", {})
            if contract.get("version") == "handpose_mibot_v1":
                return "handpose_nvwa_mibot_subtask"
        except (OSError, ValueError, TypeError):
            pass
        return "handpose_nvwa_subtask"
    if {"left_pose", "right_pose", "left_gripper", "right_gripper"} <= action_keys:
        try:
            with (dataset_path / "meta" / "info.json").open() as file:
                contract = json.load(file).get("retarget_eef_contract", {})
            if contract.get("version") == "retarget_g1_mibot_v1" and contract.get("verified") is True:
                return "retarget_g1_mibot_subtask"
        except (OSError, ValueError, TypeError):
            pass
    if {"left_arm", "right_arm"} <= action_keys:
        if "g1_task_all" in str(dataset_path).lower():
            return "agibot_genie1_subtask1_q99"
        return "agibot_genie1_subtask_q99"
    raise ValueError(
        "Cannot safely infer an embodiment tag. Pass --embodiment-tag explicitly."
    )


def _build_job_config(
    dataset_path: Path,
    embodiment_tag: EmbodimentTag,
    temporal_downsample_stride: int,
    action_index_shift: int,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    with (dataset_path / "meta" / "modality.json").open() as f:
        modality = json.load(f)

    tag = embodiment_tag.value
    if tag not in MODALITY_CONFIGS:
        raise KeyError(f"No MODALITY_CONFIGS entry for {tag!r}")
    state_meta = MODALITY_CONFIGS[tag]["state"]
    action_meta = MODALITY_CONFIGS[tag]["action"]
    if action_meta.action_configs is None:
        raise ValueError(f"{tag} has no action_configs")
    if len(action_meta.modality_keys) != len(action_meta.action_configs):
        raise ValueError(
            f"{tag} action modality/config length mismatch: "
            f"{len(action_meta.modality_keys)} keys vs "
            f"{len(action_meta.action_configs)} configs"
        )

    delta_indices = _effective_delta_indices(
        action_meta.delta_indices,
        temporal_downsample_stride=temporal_downsample_stride,
        action_index_shift=action_index_shift,
    )
    if not delta_indices or min(delta_indices) < 0:
        raise ValueError(f"Action offsets must be non-negative: {delta_indices}")
    if not state_meta.delta_indices:
        raise ValueError(f"{tag} has no state delta indices")
    # Runtime RelativeActionTransform uses reference_index=0. Select the same
    # state sample here instead of assuming the last configured state sample.
    reference_index = 0
    state_ref_offset = int(state_meta.delta_indices[reference_index])
    if state_ref_offset > min(delta_indices):
        raise ValueError(
            f"State reference offset {state_ref_offset} is after first action "
            f"offset {min(delta_indices)}"
        )

    keys: list[dict[str, Any]] = []
    per_key_dim: dict[str, int] = {}
    formats: set[ActionFormat] = set()
    camera_corrected = False
    state_camera_reference = False
    camera_pose_conventions: set[str] = set()
    for action_key, cfg in zip(
        action_meta.modality_keys, action_meta.action_configs
    ):
        if cfg.rep != ActionRepresentation.RELATIVE:
            continue
        if not (
            cfg.type == ActionType.EEF
            and cfg.format == ActionFormat.XYZ_ROTVEC
        ):
            raise NotImplementedError(
                "Offline parallel stats currently support RELATIVE EEF "
                f"xyz+rotvec only; got {action_key}: {cfg}"
            )
        state_key = cfg.state_key or action_key
        camera_spec = None
        if cfg.camera_frame_key is not None:
            # A configured moving-camera dataset must contain the key. Failing
            # here is safer than silently generating incompatible static stats.
            camera_spec = _column_spec(modality, "action", cfg.camera_frame_key)
            camera_corrected = True
            convention = getattr(cfg, "camera_pose_convention", None)
            if convention is not None:
                camera_pose_conventions.add(convention)
            state_camera_reference = state_camera_reference or (
                tag in {
                    "handpose_nvwa_mibot_subtask",
                    "retarget_g1_mibot_subtask",
                    "retarget_g1_mibot_subtask_nvwa_v2",
                }
                and cfg.camera_frame_key in modality.get("state", {})
            )
        key_cfg = {
            "key": action_key,
            "state": _column_spec(modality, "state", state_key),
            "action": _column_spec(modality, "action", action_key),
            "camera": camera_spec,
        }
        state_dim = key_cfg["state"]["end"] - key_cfg["state"]["start"]
        action_dim = key_cfg["action"]["end"] - key_cfg["action"]["start"]
        if state_dim != 6 or action_dim != 6:
            raise ValueError(
                f"{action_key} must be 6D xyz+rotvec; "
                f"state={state_dim}, action={action_dim}"
            )
        keys.append(key_cfg)
        per_key_dim[action_key] = 6
        formats.add(cfg.format)

    if not keys:
        raise ValueError(f"{tag} has no RELATIVE action keys")
    if len(camera_pose_conventions) > 1:
        raise ValueError(f"{tag} mixes camera pose conventions: {camera_pose_conventions}")
    camera_pose_convention = next(iter(camera_pose_conventions), None)
    if len(formats) != 1:
        raise ValueError(f"Relative keys use mixed formats: {formats}")
    if camera_corrected and action_index_shift != 0 and not state_camera_reference:
        raise ValueError(
            "camera-corrected offline stats currently require "
            "action_index_shift=0 unless the versioned dataset exposes an "
            "independently sampled state-camera reference"
        )
    action_format = next(iter(formats))
    expected_meta = _build_meta_signature(
        action_horizon=len(delta_indices),
        action_delta_indices=delta_indices,
        reference_index=reference_index,
        action_format=action_format,
        d_per_key=per_key_dim,
        rotvec_continuity=True,
        camera_corrected=camera_corrected,
        camera_pose_convention=camera_pose_convention,
    )
    if camera_corrected:
        expected_meta["camera_reference"] = "state" if state_camera_reference else "action"
    filename = _versioned_stats_filename(
        len(delta_indices),
        0,
        action_format,
        delta_indices,
        camera_corrected=camera_corrected,
        camera_pose_convention=camera_pose_convention,
    )
    return (
        {
            "dataset_path": str(dataset_path),
            "embodiment_tag": tag,
            "keys": keys,
            "delta_indices": delta_indices,
            "state_ref_offset": state_ref_offset,
            "camera_pose_convention": camera_pose_convention,
        },
        expected_meta,
        filename,
    )


def _dense_column(table, column: str) -> np.ndarray:
    values = table[column].combine_chunks().to_numpy(zero_copy_only=False)
    if values.dtype == object and len(values):
        first = values[0]
        if isinstance(first, (np.ndarray, list, tuple)):
            return np.stack([np.asarray(v) for v in values])
    return np.asarray(values)


def _read_spec(table, spec: dict[str, Any], cache: dict[str, np.ndarray]) -> np.ndarray:
    column = spec["column"]
    if column not in cache:
        cache[column] = _dense_column(table, column)
    arr = cache[column]
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    start, end = spec["start"], spec["end"]
    if end > arr.shape[1]:
        raise ValueError(
            f"Column {column!r} width={arr.shape[1]}, cannot slice [{start}:{end}]"
        )
    return np.asarray(arr[:, start:end], dtype=np.float64)


def _splitmix64(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.uint64).copy()
    with np.errstate(over="ignore"):
        x += np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _window_scores(episode_ordinal: int, starts: np.ndarray, seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        episode_bits = np.uint64(episode_ordinal) * np.uint64(0xD6E8FEB86659FD93)
        raw = np.asarray(starts, dtype=np.uint64) ^ episode_bits ^ np.uint64(seed)
    return _splitmix64(raw)


def _window_hits(
    frame_mask: np.ndarray,
    starts: np.ndarray,
    state_ref_offset: int,
    delta_indices: np.ndarray,
) -> np.ndarray:
    hit = frame_mask[starts + state_ref_offset].copy()
    for delta in delta_indices:
        hit |= frame_mask[starts + int(delta)]
    return hit


def _span_hits(
    frame_mask: np.ndarray,
    starts: np.ndarray,
    minimum_offset: int,
    maximum_offset: int,
) -> np.ndarray:
    """Whether any frame in each contiguous sampled span is marked bad."""
    prefix = np.empty(len(frame_mask) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(frame_mask, dtype=np.int64, out=prefix[1:])
    begin = starts + minimum_offset
    end = starts + maximum_offset
    return prefix[end + 1] != prefix[begin]


def _batch_moments(values: np.ndarray) -> dict[str, Any]:
    mean = values.mean(axis=0, dtype=np.float64)
    diff = values.astype(np.float64, copy=False) - mean
    return {
        "n": int(values.shape[0]),
        "mean": mean,
        "M2": np.sum(diff * diff, axis=0, dtype=np.float64),
        "min": values.min(axis=0).astype(np.float64),
        "max": values.max(axis=0).astype(np.float64),
    }


def _merge_moments(
    dst: dict[str, Any] | None, src: dict[str, Any]
) -> dict[str, Any]:
    if dst is None or int(dst["n"]) == 0:
        return {
            "n": int(src["n"]),
            "mean": np.asarray(src["mean"], dtype=np.float64),
            "M2": np.asarray(src["M2"], dtype=np.float64),
            "min": np.asarray(src["min"], dtype=np.float64),
            "max": np.asarray(src["max"], dtype=np.float64),
        }
    n_a, n_b = int(dst["n"]), int(src["n"])
    if n_b == 0:
        return dst
    n = n_a + n_b
    delta = src["mean"] - dst["mean"]
    dst["mean"] = dst["mean"] + delta * (n_b / n)
    dst["M2"] = (
        dst["M2"]
        + src["M2"]
        + delta * delta * (n_a * n_b / n)
    )
    dst["min"] = np.minimum(dst["min"], src["min"])
    dst["max"] = np.maximum(dst["max"], src["max"])
    dst["n"] = n
    return dst


def _load_valid_episode_chunks(
    episode_ordinal: int,
    path_str: str,
    job: dict[str, Any],
    outlier_columns: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int], list[str]]:
    """Build runtime-equivalent relative chunks for one episode.

    Both the exact-moment pass and histogram pass call this function so frame
    filtering, camera correction, SE(3) relative conversion, and rotvec
    continuity cannot drift between passes.
    """
    delta_indices = np.asarray(job["delta_indices"], dtype=np.int64)
    state_ref_offset = int(job["state_ref_offset"])
    totals = _empty_totals(episodes=1)
    path = Path(path_str)
    schema_names = set(pq.ParquetFile(path).schema_arrow.names)
    required_columns = {
        spec["column"]
        for cfg in job["keys"]
        for spec in (cfg["state"], cfg["action"])
    }
    required_columns.update(
        cfg["camera"]["column"]
        for cfg in job["keys"]
        if cfg["camera"] is not None
    )
    missing = required_columns - schema_names
    if missing:
        raise KeyError(f"{path}: missing columns {sorted(missing)}")
    present_outliers = [c for c in outlier_columns if c in schema_names]
    has_camera = any(cfg["camera"] is not None for cfg in job["keys"])
    if has_camera and "timestamp" in schema_names:
        required_columns.add("timestamp")
    if "subtask_index" in schema_names:
        required_columns.add("subtask_index")
    table = pq.read_table(
        path,
        columns=sorted(required_columns | set(present_outliers)),
        use_threads=False,
    )
    T = table.num_rows
    max_needed = max(int(delta_indices.max()), state_ref_offset)
    M = T - max_needed
    if M <= 0:
        return {}, np.empty(0, dtype=np.int64), totals, present_outliers
    starts = np.arange(M, dtype=np.int64)
    totals["candidate_windows"] = M
    cache: dict[str, np.ndarray] = {}

    explicit_bad = np.zeros(T, dtype=bool)
    retarget_span_bad = np.zeros(T, dtype=bool)
    for column in present_outliers:
        raw_bad = _dense_column(table, column)
        column_bad = (
            raw_bad.astype(bool)
            if raw_bad.ndim == 1
            else np.any(raw_bad.astype(bool), axis=1)
        )
        if column == "mibot_invalid":
            # The training cache rejects any invalid frame in the full
            # state-to-last-action span, including frames skipped by stride 4.
            retarget_span_bad |= column_bad
        else:
            explicit_bad |= column_bad

    invalid_bad = np.zeros(T, dtype=bool)
    episode_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    shared_camera: np.ndarray | None = None
    for cfg in job["keys"]:
        state = _read_spec(table, cfg["state"], cache)
        action = _read_spec(table, cfg["action"], cache)
        camera = (
            _read_spec(table, cfg["camera"], cache)
            if cfg["camera"] is not None
            else None
        )
        if len(state) != T or len(action) != T or (
            camera is not None and len(camera) != T
        ):
            raise ValueError(f"{path}: state/action/camera lengths differ")
        invalid_bad |= ~np.isfinite(state).all(axis=1)
        invalid_bad |= ~np.isfinite(action).all(axis=1)
        if camera is not None:
            if camera.shape[1] != 7:
                raise ValueError(f"{path}: camera_pos shape is {camera.shape}")
            if shared_camera is None:
                shared_camera = camera
            elif not np.array_equal(shared_camera, camera, equal_nan=True):
                raise ValueError(
                    f"{path}: relative EEF keys resolved to different camera_pos data"
                )
        episode_data[cfg["key"]] = (state, action, camera)

    camera_quality = None
    camera_windows = np.zeros(M, dtype=bool)
    if shared_camera is not None:
        timestamps = (
            np.asarray(_dense_column(table, "timestamp"), dtype=np.float64).reshape(-1)
            if "timestamp" in table.column_names
            else None
        )
        camera_config = job["camera_filter_config"]
        camera_quality = evaluate_camera_trajectory(
            shared_camera, timestamps, camera_config
        )
        camera_windows, camera_counts = invalid_camera_windows(
            camera_quality,
            starts,
            state_ref_offset,
            delta_indices,
            camera_config,
            clip_to_episode=False,
        )
        for name, value in camera_quality.counts().items():
            totals[name] = int(value)
        for name, value in camera_counts.items():
            totals[name] = int(value)

    sampled_offsets = np.concatenate(([state_ref_offset], delta_indices))
    minimum_offset = int(sampled_offsets.min())
    maximum_offset = int(sampled_offsets.max())
    outlier_windows = _window_hits(explicit_bad, starts, state_ref_offset, delta_indices)
    outlier_windows |= _span_hits(
        retarget_span_bad, starts, minimum_offset, maximum_offset
    )
    invalid_windows = _window_hits(
        invalid_bad, starts, state_ref_offset, delta_indices
    )
    if "subtask_index" in table.column_names:
        subtasks = np.asarray(_dense_column(table, "subtask_index"), dtype=np.int64).reshape(-1)
        changes = np.zeros(T, dtype=np.int8)
        if T > 1:
            changes[1:] = subtasks[1:] != subtasks[:-1]
        change_prefix = np.empty(T + 1, dtype=np.int64)
        change_prefix[0] = 0
        np.cumsum(changes, dtype=np.int64, out=change_prefix[1:])
        span_start = starts + minimum_offset
        span_end = starts + maximum_offset
        invalid_windows |= (
            change_prefix[span_end + 1] != change_prefix[span_start + 1]
        )
    valid = ~(outlier_windows | invalid_windows | camera_windows)
    totals["outlier_window_rejects"] = int(outlier_windows.sum())
    totals["invalid_window_rejects"] = int(
        (invalid_windows & ~outlier_windows).sum()
    )
    totals["camera_window_rejects"] = int(
        (camera_windows & ~outlier_windows & ~invalid_windows).sum()
    )

    chunks: dict[str, np.ndarray] = {}
    relative_bad = np.zeros(M, dtype=bool)
    for cfg in job["keys"]:
        key = cfg["key"]
        state, action, camera = episode_data[key]
        # Bad rows are excluded at window level. Sanitizing them here lets
        # scipy transform the remaining episode in one vectorized batch.
        state_safe = np.where(np.isfinite(state), state, 0.0)
        action_safe = np.where(np.isfinite(action), action, 0.0)
        if camera is not None:
            camera_safe = camera.copy()
            assert camera_quality is not None
            bad_camera = camera_quality.frame_bad
            camera_safe[bad_camera] = np.array(
                [0, 0, 0, 0, 0, 0, 1], dtype=np.float64
            )
            camera_transform = (
                to_nvwa_reference_frame_xyz_rotvec
                if job.get("camera_pose_convention") == "nvwa_c0_from_ck_v2"
                else to_world_frame_xyz_rotvec
            )
            state_common = camera_transform(state_safe, camera_safe)
            action_common = camera_transform(action_safe, camera_safe)
        else:
            state_common = state_safe
            action_common = action_safe
        refs = state_common[state_ref_offset : state_ref_offset + M]
        relative = compute_relative_xyz_rotvec_chunks(
            actions=action_common,
            refs=refs,
            delta_indices=delta_indices,
        )
        key_bad = ~np.isfinite(relative).all(axis=(1, 2))
        relative_bad |= key_bad
        if key_bad.any():
            relative = relative.copy()
            relative[~np.isfinite(relative)] = 0.0
        relative[..., 3:6] = unwrap_rotvec_sequence(
            relative[..., 3:6], time_axis=-2
        )
        chunks[key] = relative.astype(np.float32, copy=False)

    totals["invalid_window_rejects"] += int((relative_bad & valid).sum())
    valid &= ~relative_bad
    valid_starts = np.flatnonzero(valid)
    totals["valid_windows"] = len(valid_starts)
    return chunks, valid_starts, totals, present_outliers


def _process_shard(args: tuple[Any, ...]) -> dict[str, Any]:
    (
        indexed_files,
        job,
        outlier_columns,
        sample_probability,
        seed,
        collect_samples,
    ) = args
    key_names = [cfg["key"] for cfg in job["keys"]]
    accumulators: dict[str, dict[str, Any] | None] = {k: None for k in key_names}
    sample_scores: list[np.ndarray] = []
    sample_values: dict[str, list[np.ndarray]] = {k: [] for k in key_names}
    totals = _empty_totals()
    used_outlier_columns: set[str] = set()
    score_threshold = None
    if collect_samples and sample_probability < 1.0:
        score_threshold = np.uint64(sample_probability * float(_U64_MAX))

    for episode_ordinal, path_str in indexed_files:
        chunks, valid_starts, episode_totals, present_outliers = (
            _load_valid_episode_chunks(
                episode_ordinal, path_str, job, outlier_columns
            )
        )
        used_outlier_columns.update(present_outliers)
        for name in totals:
            totals[name] += int(episode_totals[name])
        if not len(valid_starts):
            continue

        for key in key_names:
            accumulators[key] = _merge_moments(
                accumulators[key], _batch_moments(chunks[key][valid_starts])
            )

        if not collect_samples:
            continue
        scores = _window_scores(episode_ordinal, valid_starts, seed)
        selected = (
            np.ones(len(scores), dtype=bool)
            if score_threshold is None
            else scores <= score_threshold
        )
        if selected.any():
            sample_scores.append(scores[selected])
            for key in key_names:
                sample_values[key].append(chunks[key][valid_starts[selected]])

    empty_shape = (0, len(job["delta_indices"]), 6)
    return {
        "accumulators": accumulators,
        "sample_scores": (
            np.concatenate(sample_scores)
            if sample_scores
            else np.empty(0, dtype=np.uint64)
        ),
        "sample_values": {
            key: (
                np.concatenate(parts, axis=0)
                if parts
                else np.empty(empty_shape, dtype=np.float32)
            )
            for key, parts in sample_values.items()
        },
        "totals": totals,
        "used_outlier_columns": sorted(used_outlier_columns),
    }


def _histogram_update_numpy(
    values: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    counts: np.ndarray,
) -> None:
    bins = counts.shape[-1]
    for horizon in range(values.shape[1]):
        for dim in range(values.shape[2]):
            lo = mins[horizon, dim]
            hi = maxs[horizon, dim]
            if hi <= lo:
                counts[horizon, dim, 0] += values.shape[0]
                continue
            indices = np.floor(
                (values[:, horizon, dim].astype(np.float64) - lo)
                * bins
                / (hi - lo)
            ).astype(np.int64)
            np.clip(indices, 0, bins - 1, out=indices)
            counts[horizon, dim] += np.bincount(
                indices, minlength=bins
            ).astype(counts.dtype, copy=False)


if njit is not None:

    @njit(nogil=True)
    def _histogram_update_numba(
        values: np.ndarray,
        mins: np.ndarray,
        maxs: np.ndarray,
        counts: np.ndarray,
    ) -> None:
        bins = counts.shape[2]
        for row in range(values.shape[0]):
            for horizon in range(values.shape[1]):
                for dim in range(values.shape[2]):
                    lo = mins[horizon, dim]
                    hi = maxs[horizon, dim]
                    if hi <= lo:
                        bin_index = 0
                    else:
                        bin_index = int(
                            (float(values[row, horizon, dim]) - lo)
                            * bins
                            / (hi - lo)
                        )
                        if bin_index < 0:
                            bin_index = 0
                        elif bin_index >= bins:
                            bin_index = bins - 1
                    counts[horizon, dim, bin_index] += 1

else:
    _histogram_update_numba = None


def _process_histogram_shard(args: tuple[Any, ...]) -> dict[str, Any]:
    indexed_files, job, outlier_columns, ranges, bins, count_dtype = args
    key_names = [cfg["key"] for cfg in job["keys"]]
    histograms = {
        key: np.zeros(
            (len(job["delta_indices"]), 6, bins), dtype=count_dtype
        )
        for key in key_names
    }
    totals = _empty_totals()
    used_outlier_columns: set[str] = set()
    update = _histogram_update_numba or _histogram_update_numpy

    for episode_ordinal, path_str in indexed_files:
        chunks, valid_starts, episode_totals, present_outliers = (
            _load_valid_episode_chunks(
                episode_ordinal, path_str, job, outlier_columns
            )
        )
        used_outlier_columns.update(present_outliers)
        for name in totals:
            totals[name] += int(episode_totals[name])
        if not len(valid_starts):
            continue
        for key in key_names:
            update(
                chunks[key][valid_starts],
                ranges[key]["min"],
                ranges[key]["max"],
                histograms[key],
            )

    return {
        "histograms": histograms,
        "totals": totals,
        "used_outlier_columns": sorted(used_outlier_columns),
    }


def _histogram_quantile(
    counts: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
    quantile: float,
    expected_count: int,
) -> np.ndarray:
    """Approximate NumPy's linear quantile from fixed-width histograms."""
    result = np.empty(mins.shape, dtype=np.float64)
    rank = quantile * (expected_count - 1)
    lower_rank = int(np.floor(rank))
    upper_rank = int(np.ceil(rank))
    fraction = rank - lower_rank
    bins = counts.shape[-1]

    for index in np.ndindex(mins.shape):
        row = counts[index]
        observed = int(row.sum(dtype=np.uint64))
        if observed != expected_count:
            raise RuntimeError(
                f"Histogram count mismatch at {index}: "
                f"observed={observed}, expected={expected_count}"
            )
        lo = float(mins[index])
        hi = float(maxs[index])
        if hi <= lo:
            result[index] = lo
            continue
        cumulative = np.cumsum(row, dtype=np.uint64)
        lower_bin = min(
            int(np.searchsorted(cumulative, lower_rank, side="right")),
            bins - 1,
        )
        upper_bin = min(
            int(np.searchsorted(cumulative, upper_rank, side="right")),
            bins - 1,
        )
        width = (hi - lo) / bins
        lower_value = lo + (lower_bin + 0.5) * width
        upper_value = lo + (upper_bin + 0.5) * width
        result[index] = (
            lower_value * (1.0 - fraction) + upper_value * fraction
        )
    return result


def _estimate_candidate_windows(
    dataset_path: Path,
    files: list[Path],
    max_needed: int,
    max_episodes: int,
) -> int:
    if max_episodes >= 0:
        return sum(
            max(0, pq.ParquetFile(path).metadata.num_rows - max_needed)
            for path in files
        )
    try:
        with (dataset_path / "meta" / "info.json").open() as f:
            info = json.load(f)
        return max(
            1,
            int(info["total_frames"]) - max_needed * int(info["total_episodes"]),
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return sum(
            max(0, pq.ParquetFile(path).metadata.num_rows - max_needed)
            for path in files
        )


def compute_offline_stats(args: argparse.Namespace) -> Path:
    dataset_path = Path(args.dataset_path).resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset does not exist: {dataset_path}")
    with (dataset_path / "meta" / "modality.json").open() as f:
        modality = json.load(f)
    tag_name = args.embodiment_tag or _infer_tag(dataset_path, modality)
    embodiment_tag = EmbodimentTag(tag_name)
    job, expected_meta, relative_filename = _build_job_config(
        dataset_path,
        embodiment_tag,
        args.temporal_downsample_stride,
        args.action_index_shift,
    )
    camera_filter_config = CameraFilterConfig(
        quaternion_norm_tolerance=args.quaternion_norm_tolerance,
        minimum_quaternion_norm=args.minimum_quaternion_norm,
        maximum_translation_per_step_m=args.maximum_translation_per_step_m,
        maximum_rotation_per_step_deg=args.maximum_rotation_per_step_deg,
        maximum_linear_speed_mps=args.maximum_linear_speed_mps,
        maximum_angular_speed_deg_s=args.maximum_angular_speed_deg_s,
        maximum_window_translation_m=args.maximum_window_translation_m,
    )
    job["camera_filter_config"] = camera_filter_config
    if expected_meta["camera_corrected"]:
        expected_meta["camera_filter_version"] = CAMERA_FILTER_VERSION
        expected_meta["camera_filter"] = camera_filter_config.to_dict()
    output_path = (
        Path(args.output_path).resolve()
        if args.output_path
        else dataset_path / relative_filename
    )
    if output_path.exists() and not args.force:
        with output_path.open() as f:
            existing = json.load(f)
        matches, reason = _stats_meta_matches(
            existing.get("_meta", {}), expected_meta
        )
        is_offline = existing.get("_meta", {}).get(
            "offline_stats_version"
        ) in SUPPORTED_OFFLINE_STATS_VERSIONS
        if matches and is_offline:
            print(f"[offline-relative-stats] compatible cache exists: {output_path}")
            return output_path
        raise FileExistsError(
            f"Output exists but is not a compatible offline cache "
            f"({reason or 'offline marker missing'}): {output_path}. Use --force."
        )
    backup_path = None
    if output_path.exists() and args.force:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = output_path.with_name(
            f"{output_path.stem}.pre_camera_filter.{stamp}.bak"
        )
        counter = 1
        while backup_path.exists():
            backup_path = output_path.with_name(
                f"{output_path.stem}.pre_camera_filter.{stamp}.{counter}.bak"
            )
            counter += 1
        shutil.copy2(output_path, backup_path)
        print(f"[offline-relative-stats] backed up {output_path} -> {backup_path}")

    files = sorted((dataset_path / "data").glob("chunk-*/*.parquet"))
    if args.max_episodes >= 0:
        files = files[: args.max_episodes]
    if not files:
        raise FileNotFoundError(f"No parquet files under {dataset_path / 'data'}")

    workers = max(1, min(int(args.workers), len(files)))
    shard_count = min(len(files), max(workers, int(args.shards or workers * 4)))
    indexed_files = [(i, str(path)) for i, path in enumerate(files)]
    shards = [indexed_files[i::shard_count] for i in range(shard_count)]
    max_needed = max(max(job["delta_indices"]), int(job["state_ref_offset"]))
    estimated_windows = _estimate_candidate_windows(
        dataset_path, files, max_needed, args.max_episodes
    )
    requested_quantile_samples = int(args.quantile_samples)
    if requested_quantile_samples < 0:
        raise ValueError("--quantile-samples must be non-negative")
    quantile_mode = (
        "sample" if requested_quantile_samples > 0 else args.quantile_method
    )
    target_samples = (
        requested_quantile_samples if quantile_mode == "sample" else None
    )
    collect_samples = quantile_mode in {"exact", "sample"}
    # Sampled mode oversamples before retaining the globally smallest hashes
    # so outlier rejection does not leave the final sample unnecessarily short.
    sample_probability = 0.0
    if quantile_mode == "exact":
        sample_probability = 1.0
    elif quantile_mode == "sample":
        sample_probability = min(
            1.0, 1.5 * target_samples / max(1, estimated_windows)
        )
    histogram_bins = int(args.quantile_bins)
    if histogram_bins < 2:
        raise ValueError("--quantile-bins must be at least 2")
    # A worker cannot add more counts to one bin than the dataset's total
    # candidate windows. Use compact uint32 shards when that upper bound fits,
    # while retaining uint64 in the parent accumulator for overflow-safe merge.
    histogram_worker_dtype = (
        np.dtype(np.uint32)
        if estimated_windows <= np.iinfo(np.uint32).max
        else np.dtype(np.uint64)
    )
    full_quantile_bytes = (
        estimated_windows
        * len(job["keys"])
        * len(job["delta_indices"])
        * 6
        * np.dtype(np.float32).itemsize
    )
    histogram_bytes_per_worker = (
        len(job["keys"])
        * len(job["delta_indices"])
        * 6
        * histogram_bins
        * histogram_worker_dtype.itemsize
    )
    outlier_columns = tuple(
        dict.fromkeys(AUTO_OUTLIER_COLUMNS + tuple(args.outlier_column or []))
    )
    print(
        f"[offline-relative-stats] dataset={dataset_path}\n"
        f"  tag={tag_name} keys={[cfg['key'] for cfg in job['keys']]}\n"
        f"  deltas={job['delta_indices']} "
        f"camera_corrected={expected_meta['camera_corrected']} "
        f"rotvec_continuity=True\n"
        f"  episodes={len(files)} workers={workers} shards={shard_count}\n"
        f"  quantile_method={quantile_mode} "
        f"quantile_target="
        f"{'all_valid_windows' if quantile_mode != 'sample' else target_samples} "
        f"sample_probability={sample_probability:.8g}\n"
        f"  histogram_bins={histogram_bins} "
        f"histogram_worker_dtype={histogram_worker_dtype.name} "
        f"histogram_mib_per_worker="
        f"{histogram_bytes_per_worker / (1024 ** 2):.2f}\n"
        f"  full_quantile_value_storage_gib="
        f"{full_quantile_bytes / (1024 ** 3):.2f} "
        "(excludes multiprocessing/concatenation copies)\n"
        f"  outlier_columns={list(outlier_columns)}\n"
        f"  camera_filter={camera_filter_config.to_dict()}\n"
        f"  output={output_path}",
        flush=True,
    )

    worker_args = [
        (
            shard,
            job,
            outlier_columns,
            sample_probability,
            int(args.seed),
            collect_samples,
        )
        for shard in shards
        if shard
    ]
    accumulators: dict[str, dict[str, Any] | None] = {
        cfg["key"]: None for cfg in job["keys"]
    }
    global_scores = np.empty(0, dtype=np.uint64)
    global_samples = {
        cfg["key"]: np.empty(
            (0, len(job["delta_indices"]), 6), dtype=np.float32
        )
        for cfg in job["keys"]
    }
    totals = _empty_totals()
    used_outlier_columns: set[str] = set()

    def merge_partial(partial: dict[str, Any]) -> None:
        nonlocal global_scores, global_samples
        for key, acc in partial["accumulators"].items():
            if acc is not None:
                accumulators[key] = _merge_moments(accumulators[key], acc)
        for name in totals:
            totals[name] += int(partial["totals"][name])
        used_outlier_columns.update(partial["used_outlier_columns"])
        scores = partial["sample_scores"]
        if not len(scores):
            return
        global_scores = np.concatenate([global_scores, scores])
        for key in global_samples:
            global_samples[key] = np.concatenate(
                [global_samples[key], partial["sample_values"][key]], axis=0
            )
        if target_samples is not None and len(global_scores) > target_samples:
            keep = np.argpartition(global_scores, target_samples - 1)[:target_samples]
            global_scores = global_scores[keep]
            for key in global_samples:
                global_samples[key] = global_samples[key][keep]

    start = time.time()
    if workers == 1:
        iterator = (_process_shard(item) for item in worker_args)
        for partial in tqdm(
            iterator, total=len(worker_args), desc="relative stats shards"
        ):
            merge_partial(partial)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            # Let as_completed own the Future set so yielded results can be
            # released immediately instead of being retained by a side list.
            futures = as_completed(
                pool.submit(_process_shard, item) for item in worker_args
            )
            for future in tqdm(
                futures,
                total=len(worker_args),
                desc="relative stats shards",
            ):
                merge_partial(future.result())

    if collect_samples and not len(global_scores):
        raise RuntimeError("No valid quantile samples were collected")

    histogram_quantiles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    histogram_totals = None
    histogram_widths: dict[str, float] = {}
    histogram_width_arrays: dict[str, np.ndarray] = {}
    histogram_width_over_qspan: dict[str, float] = {}
    if quantile_mode == "histogram":
        ranges: dict[str, dict[str, np.ndarray]] = {}
        for key, acc in accumulators.items():
            if acc is None or int(acc["n"]) == 0:
                raise RuntimeError(f"No valid windows were collected for {key}")
            ranges[key] = {"min": acc["min"], "max": acc["max"]}
            widths = (acc["max"] - acc["min"]) / histogram_bins
            histogram_width_arrays[key] = widths
            histogram_widths[key] = float(np.max(widths))

        # Compile once before forking. Linux workers inherit the compiled
        # kernel, avoiding one JIT compilation per worker.
        if _histogram_update_numba is not None:
            dummy_values = np.zeros(
                (1, len(job["delta_indices"]), 6), dtype=np.float32
            )
            dummy_bounds = np.zeros(dummy_values.shape[1:], dtype=np.float64)
            dummy_counts = np.zeros(
                (*dummy_values.shape[1:], 2), dtype=histogram_worker_dtype
            )
            _histogram_update_numba(
                dummy_values, dummy_bounds, dummy_bounds, dummy_counts
            )

        # One histogram shard per worker bounds returned IPC payloads to
        # workers * histogram_size instead of shards * histogram_size.
        histogram_shard_count = min(workers, len(indexed_files))
        histogram_shards = [
            indexed_files[i::histogram_shard_count]
            for i in range(histogram_shard_count)
        ]
        histogram_worker_args = [
            (
                shard,
                job,
                outlier_columns,
                ranges,
                histogram_bins,
                histogram_worker_dtype,
            )
            for shard in histogram_shards
            if shard
        ]
        histograms = {
            key: np.zeros(
                (len(job["delta_indices"]), 6, histogram_bins),
                dtype=np.uint64,
            )
            for key in accumulators
        }
        histogram_totals = {name: 0 for name in totals}
        histogram_outlier_columns: set[str] = set()

        def merge_histogram_partial(partial: dict[str, Any]) -> None:
            for key in histograms:
                histograms[key] += partial["histograms"][key]
            for name in histogram_totals:
                histogram_totals[name] += int(partial["totals"][name])
            histogram_outlier_columns.update(partial["used_outlier_columns"])

        if workers == 1:
            iterator = (
                _process_histogram_shard(item)
                for item in histogram_worker_args
            )
            for partial in tqdm(
                iterator,
                total=len(histogram_worker_args),
                desc="relative stats histogram",
            ):
                merge_histogram_partial(partial)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                # Histogram results are large. Avoid a side list retaining
                # every completed Future (and its array payload) until the
                # whole pass exits.
                futures = as_completed(
                    pool.submit(_process_histogram_shard, item)
                    for item in histogram_worker_args
                )
                for future in tqdm(
                    futures,
                    total=len(histogram_worker_args),
                    desc="relative stats histogram",
                ):
                    merge_histogram_partial(future.result())

        if histogram_totals != totals:
            raise RuntimeError(
                "Histogram pass selected different windows: "
                f"moments={totals}, histogram={histogram_totals}"
            )
        if histogram_outlier_columns != used_outlier_columns:
            raise RuntimeError(
                "Histogram pass detected different outlier columns: "
                f"moments={sorted(used_outlier_columns)}, "
                f"histogram={sorted(histogram_outlier_columns)}"
            )
        for key, acc in accumulators.items():
            histogram_quantiles[key] = (
                _histogram_quantile(
                    histograms[key],
                    acc["min"],
                    acc["max"],
                    0.01,
                    int(acc["n"]),
                ),
                _histogram_quantile(
                    histograms[key],
                    acc["min"],
                    acc["max"],
                    0.99,
                    int(acc["n"]),
                ),
            )
            q01, q99 = histogram_quantiles[key]
            qspan = q99 - q01
            active = qspan > np.finfo(np.float64).eps
            histogram_width_over_qspan[key] = (
                float(
                    np.max(
                        histogram_width_arrays[key][active] / qspan[active]
                    )
                )
                if active.any()
                else 0.0
            )

    stats: dict[str, dict[str, Any]] = {}
    for key, acc in accumulators.items():
        if acc is None or int(acc["n"]) == 0:
            raise RuntimeError(f"No valid windows were collected for {key}")
        if quantile_mode == "histogram":
            q01, q99 = histogram_quantiles[key]
        else:
            samples = global_samples[key]
            q01 = np.quantile(samples, 0.01, axis=0)
            q99 = np.quantile(samples, 0.99, axis=0)
        variance = np.maximum(acc["M2"] / acc["n"], 0.0)
        stats[key] = {
            "max": acc["max"],
            "min": acc["min"],
            "q01": q01,
            "q99": q99,
            "mean": acc["mean"],
            "std": np.sqrt(variance),
        }

    meta = {
        **expected_meta,
        "generated_at": _iso_now(),
        "dataset_path": str(dataset_path),
        "offline_stats_version": OFFLINE_STATS_VERSION,
        "workers": workers,
        "shards": shard_count,
        "quantile_method": (
            "full_scan_fixed_width_histogram"
            if quantile_mode == "histogram"
            else (
                "exact_all_valid_windows"
                if quantile_mode == "exact"
                else "deterministic_splitmix64_window_sample"
            )
        ),
        "quantile_samples_requested": (
            "all_valid_windows" if quantile_mode != "sample" else target_samples
        ),
        "quantile_samples_used": (
            int(totals["valid_windows"])
            if quantile_mode == "histogram"
            else int(len(global_scores))
        ),
        "quantile_seed": int(args.seed),
        "quantile_histogram_bins": (
            histogram_bins if quantile_mode == "histogram" else None
        ),
        "quantile_histogram_worker_count_dtype": (
            histogram_worker_dtype.name
            if quantile_mode == "histogram"
            else None
        ),
        "quantile_histogram_max_bin_width": (
            histogram_widths if quantile_mode == "histogram" else None
        ),
        "quantile_histogram_bin_width": (
            histogram_width_arrays if quantile_mode == "histogram" else None
        ),
        "quantile_histogram_max_bin_width_over_qspan": (
            histogram_width_over_qspan
            if quantile_mode == "histogram"
            else None
        ),
        "quantile_histogram_rank_estimator": (
            "numpy_linear_floor_ceil_ranks_with_bin_midpoints"
            if quantile_mode == "histogram"
            else None
        ),
        "outlier_filter_policy": (
            "reject_window_if_state_ref_or_any_action_frame_is_flagged"
        ),
        "outlier_columns_used": sorted(used_outlier_columns),
        "camera_filter": (
            camera_filter_config.to_dict()
            if expected_meta["camera_corrected"]
            else None
        ),
        "previous_stats_backup": str(backup_path) if backup_path else None,
        "totals": totals,
        "elapsed_seconds": time.time() - start,
    }
    payload = {"_meta": meta, **stats}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w") as f:
        json.dump(to_json_serializable(payload), f, indent=2)
    os.replace(tmp_path, output_path)
    print(
        f"[offline-relative-stats] wrote {output_path}\n"
        f"  totals={totals}\n"
        f"  quantile_values="
        f"{totals['valid_windows'] if quantile_mode == 'histogram' else len(global_scores)} "
        f"histogram_max_bin_width_over_qspan="
        f"{histogram_width_over_qspan if quantile_mode == 'histogram' else None} "
        f"elapsed={time.time() - start:.1f}s",
        flush=True,
    )
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument(
        "--embodiment-tag",
        default=None,
        help=(
            "Embodiment tag. Known Agibot/G1 and handpose NVWA layouts are "
            "inferred when omitted."
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--shards",
        type=int,
        default=None,
        help="Work shards; default: 4x workers.",
    )
    parser.add_argument(
        "--quantile-samples",
        type=int,
        default=0,
        help=(
            "Number of deterministic window samples for q01/q99. "
            "A positive value overrides --quantile-method. Default 0 uses "
            "the selected full-scan method."
        ),
    )
    parser.add_argument(
        "--quantile-method",
        choices=["histogram", "exact"],
        default="histogram",
        help=(
            "Full-scan q01/q99 method when --quantile-samples=0. "
            "histogram is bounded-memory and scans all valid windows twice; "
            "exact retains all windows and is only suitable for small runs."
        ),
    )
    parser.add_argument(
        "--quantile-bins",
        type=int,
        default=65536,
        help="Bins per horizon/pose dimension in histogram mode.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temporal-downsample-stride", type=int, default=1)
    parser.add_argument("--action-index-shift", type=int, default=0)
    parser.add_argument("--quaternion-norm-tolerance", type=float, default=0.05)
    parser.add_argument("--minimum-quaternion-norm", type=float, default=1.0e-6)
    parser.add_argument("--maximum-translation-per-step-m", type=float, default=1.0)
    parser.add_argument("--maximum-rotation-per-step-deg", type=float, default=90.0)
    parser.add_argument("--maximum-linear-speed-mps", type=float, default=3.0)
    parser.add_argument("--maximum-angular-speed-deg-s", type=float, default=1080.0)
    parser.add_argument("--maximum-window-translation-m", type=float, default=5.0)
    parser.add_argument("--max-episodes", type=int, default=-1)
    parser.add_argument(
        "--outlier-column",
        action="append",
        default=None,
        help=(
            "Additional boolean outlier column. is_outlier and "
            "rotvec_episode_unwrap_bad are auto-detected."
        ),
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Override output JSON path, useful for smoke tests.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    compute_offline_stats(_parse_args())


if __name__ == "__main__":
    main()
