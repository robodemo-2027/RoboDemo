# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by starVLA community in 2026.
# Modification: Strict Xiaomi backbone paired RoboDojo data and statistics pipeline.

"""Build official backbone state/action tensors from paired RoboDojo datasets.

The EEF and joint RoboDojo conversions contain the same episodes and frames.
backbone uses them together: images and absolute EEF targets come from the EEF
dataset, while the proprioceptive condition comes from the joint dataset.
"""

from __future__ import annotations

import copy
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import adjust_brightness, adjust_contrast, adjust_hue, adjust_saturation

from demottt._vendor.starvla.dataloader.lerobot_datasets import get_vla_dataset


ACTION_LENGTH = 30
DEFAULT_TRAJECTORY_STRIDE = 1
BACKBONE_DIM = 60
ACTION_EPS = 1e-6
ROBODOJO_ACTION_SLICES = (slice(0, 7), slice(8, 15))
BACKBONE_EEF_STATE_SLICES = (slice(16, 23), slice(23, 30))
STATE_LAYOUT_OFFICIAL = "backbone_joints_v1"
STATE_LAYOUT_EEF = "backbone_joints_plus_mibot_eef_v1"
ROBODOJO_EEF_REFRAME = np.asarray(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)
EEF_REFRAME_ROBODOJO = "robodojo"
EEF_REFRAME_MIBOT = "mibot"
EEF_REFRAME_CHOICES = (EEF_REFRAME_ROBODOJO, EEF_REFRAME_MIBOT)
STATISTICS_MODE_LEGACY = "legacy"
STATISTICS_MODE_OFFICIAL = "official"
STATISTICS_MODE_CHOICES = (STATISTICS_MODE_LEGACY, STATISTICS_MODE_OFFICIAL)
MOTION_EPS = 1e-4
MIN_MOTION_FRAMES = 10


def validate_eef_reframe(eef_reframe: str) -> str:
    eef_reframe = str(eef_reframe).lower()
    if eef_reframe not in EEF_REFRAME_CHOICES:
        raise ValueError(f"Unsupported backbone EEF reframe {eef_reframe!r}; expected one of {EEF_REFRAME_CHOICES}")
    return eef_reframe


def validate_statistics_mode(statistics_mode: str) -> str:
    statistics_mode = str(statistics_mode).lower()
    if statistics_mode not in STATISTICS_MODE_CHOICES:
        raise ValueError(
            f"Unsupported backbone statistics mode {statistics_mode!r}; expected one of {STATISTICS_MODE_CHOICES}"
        )
    return statistics_mode


def quaternion_wxyz_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32)
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    fallback = np.zeros_like(quaternion)
    fallback[..., 0] = 1.0
    quaternion = np.where(norm > 1e-8, quaternion / np.maximum(norm, 1e-8), fallback)
    w, x, y, z = np.moveaxis(quaternion, -1, 0)
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(*quaternion.shape[:-1], 3, 3).astype(np.float32)


def _axis_from_pi(rotation: np.ndarray) -> np.ndarray:
    diagonal = np.diag(rotation)
    index = int(np.argmax(diagonal))
    axis = np.zeros(3, dtype=np.float64)
    axis[index] = np.sqrt(max((diagonal[index] + 1.0) / 2.0, 0.0))
    if axis[index] > 1e-8:
        if index == 0:
            axis[1], axis[2] = rotation[0, 1] / (2 * axis[0]), rotation[0, 2] / (2 * axis[0])
        elif index == 1:
            axis[0], axis[2] = rotation[0, 1] / (2 * axis[1]), rotation[1, 2] / (2 * axis[1])
        else:
            axis[0], axis[1] = rotation[0, 2] / (2 * axis[2]), rotation[1, 2] / (2 * axis[2])
    norm = np.linalg.norm(axis)
    return axis / norm if norm > 1e-12 else np.asarray([1.0, 0.0, 0.0])


def rotation_matrix_to_axis_angle(rotation: np.ndarray) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=np.float32)
    flat = rotation.reshape(-1, 3, 3)
    theta = np.arccos(np.clip((np.einsum("nii->n", flat) - 1.0) / 2.0, -1.0, 1.0))
    output = np.zeros((len(flat), 3), dtype=np.float64)
    near_zero = theta <= 1e-6
    near_pi = np.abs(theta - np.pi) <= 1e-6
    normal = ~(near_zero | near_pi)
    if np.any(normal):
        axis = np.stack(
            [
                flat[:, 2, 1] - flat[:, 1, 2],
                flat[:, 0, 2] - flat[:, 2, 0],
                flat[:, 1, 0] - flat[:, 0, 1],
            ],
            axis=-1,
        )
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True) + 1e-12
        output[normal] = axis[normal] * theta[normal, None]
    for index in np.flatnonzero(near_pi):
        output[index] = _axis_from_pi(flat[index]) * theta[index]
    return output.reshape(*rotation.shape[:-2], 3).astype(np.float32)


def compose_backbone_state(
    joint_state: np.ndarray,
    eef_state: np.ndarray | None = None,
    eef_reframe: str = EEF_REFRAME_ROBODOJO,
) -> np.ndarray:
    """Map RoboDojo joints and optional absolute MiBot EEF poses into 60-D state slots."""
    joint_state = np.asarray(joint_state, dtype=np.float32)
    if joint_state.shape[-1] != 14:
        raise ValueError(f"Expected RoboDojo joint state [14], got {joint_state.shape}")
    state = np.zeros((*joint_state.shape[:-1], 1, BACKBONE_DIM), dtype=np.float32)
    state[..., 0, :6] = joint_state[..., :6]
    state[..., 0, 7] = joint_state[..., 6]
    state[..., 0, 8:14] = joint_state[..., 7:13]
    state[..., 0, 15] = joint_state[..., 13]
    if eef_state is None:
        return state

    eef_state = np.asarray(eef_state, dtype=np.float32)
    if eef_state.shape[:-1] != joint_state.shape[:-1] or eef_state.shape[-1] != 16:
        raise ValueError(
            f"Expected aligned RoboDojo EEF state [...,16], got joints={joint_state.shape}, eef={eef_state.shape}"
        )
    eef_reframe = validate_eef_reframe(eef_reframe)
    for raw_start, state_slice in zip((0, 8), BACKBONE_EEF_STATE_SLICES, strict=True):
        rotation = quaternion_wxyz_to_matrix(eef_state[..., raw_start + 3 : raw_start + 7])
        if eef_reframe == EEF_REFRAME_MIBOT:
            rotation = np.matmul(rotation, ROBODOJO_EEF_REFRAME)
        packed = np.concatenate(
            [
                eef_state[..., raw_start : raw_start + 3],
                rotation_matrix_to_axis_angle(rotation),
                eef_state[..., raw_start + 7 : raw_start + 8],
            ],
            axis=-1,
        )
        state[..., 0, state_slice] = packed
    return state


def compose_relative_action(
    current_state: np.ndarray,
    future_action: np.ndarray,
    eef_reframe: str = EEF_REFRAME_ROBODOJO,
) -> np.ndarray:
    """Build local EEF deltas, optionally in the latest official MiBot basis."""
    current_state = np.asarray(current_state, dtype=np.float32)
    future_action = np.asarray(future_action, dtype=np.float32)
    eef_reframe = validate_eef_reframe(eef_reframe)
    if current_state.shape[-1] != 16 or future_action.shape[-2:] != (ACTION_LENGTH, 16):
        raise ValueError(
            f"Expected current [...,16] and future [...,30,16], got {current_state.shape} and {future_action.shape}"
        )
    if current_state.shape[:-1] != future_action.shape[:-2]:
        raise ValueError(f"Current/future batch dimensions differ: {current_state.shape} and {future_action.shape}")
    output = np.zeros((*future_action.shape[:-1], BACKBONE_DIM), dtype=np.float32)
    for raw_start, backbone_start in ((0, 0), (8, 8)):
        current_position = current_state[..., raw_start : raw_start + 3]
        current_rotation = quaternion_wxyz_to_matrix(current_state[..., raw_start + 3 : raw_start + 7])
        if eef_reframe == EEF_REFRAME_MIBOT:
            current_rotation = np.matmul(current_rotation, ROBODOJO_EEF_REFRAME)
        current_rotation_t = np.swapaxes(current_rotation, -1, -2)
        target_position = future_action[..., raw_start : raw_start + 3]
        target_rotation = quaternion_wxyz_to_matrix(future_action[..., raw_start + 3 : raw_start + 7])
        if eef_reframe == EEF_REFRAME_MIBOT:
            target_rotation = np.matmul(target_rotation, ROBODOJO_EEF_REFRAME)
        output[..., backbone_start : backbone_start + 3] = np.einsum(
            "...ij,...tj->...ti", current_rotation_t, target_position - current_position[..., None, :]
        )
        relative_rotation = np.einsum("...ij,...tjk->...tik", current_rotation_t, target_rotation)
        output[..., backbone_start + 3 : backbone_start + 6] = rotation_matrix_to_axis_angle(relative_rotation)
        output[..., backbone_start + 6] = (
            future_action[..., raw_start + 7] - current_state[..., raw_start + 7, None]
        )
    return output


def robodojo_action_mask(valid_steps: int) -> np.ndarray:
    mask = np.zeros((ACTION_LENGTH, BACKBONE_DIM), dtype=np.int32)
    for action_slice in ROBODOJO_ACTION_SLICES:
        mask[:valid_steps, action_slice] = 1
    return mask


def normalize_action(action: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    normalized = np.zeros_like(action, dtype=np.float32)
    for action_slice in ROBODOJO_ACTION_SLICES:
        normalized[:, action_slice] = (action[:, action_slice] - mean[:, action_slice]) / (
            std[:, action_slice] + ACTION_EPS
        )
    return normalized


def normalize_state(state: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    normalized = np.zeros_like(state, dtype=np.float32)
    valid = q99 > q01
    normalized[valid] = 2.0 * (state[valid] - q01[valid]) / (q99[valid] - q01[valid] + ACTION_EPS) - 1.0
    return np.clip(normalized, -1.0, 1.0)


def _parquet_path(root: Path, episode_id: int, chunk_size: int = 1000) -> Path:
    return root / "data" / f"chunk-{episode_id // chunk_size:03d}" / f"episode_{episode_id:06d}.parquet"


def _array_column(path: Path, column: str) -> np.ndarray:
    values = pq.read_table(path, columns=[column]).column(column).to_pylist()
    return np.asarray(values, dtype=np.float32)


def compute_strict_statistics(
    ee_root: Path,
    joint_root: Path,
    output_path: Path,
    eef_reframe: str = EEF_REFRAME_ROBODOJO,
    statistics_mode: str = STATISTICS_MODE_LEGACY,
    include_eef_state: bool = False,
) -> None:
    """Compute per-horizon action mean/std and state q01/q99."""
    eef_reframe = validate_eef_reframe(eef_reframe)
    statistics_mode = validate_statistics_mode(statistics_mode)
    ee_info = json.loads((ee_root / "meta" / "info.json").read_text())
    joint_info = json.loads((joint_root / "meta" / "info.json").read_text())
    if (ee_info["total_episodes"], ee_info["total_frames"]) != (
        joint_info["total_episodes"],
        joint_info["total_frames"],
    ):
        raise ValueError("RoboDojo EEF and joint datasets are not frame-aligned")
    total = np.zeros((ACTION_LENGTH, BACKBONE_DIM), dtype=np.float64)
    total_square = np.zeros_like(total)
    count = np.zeros_like(total) if statistics_mode == STATISTICS_MODE_OFFICIAL else 0
    state_values: list[np.ndarray] = []
    offsets = np.arange(ACTION_LENGTH, dtype=np.int64)
    for episode_id in range(int(ee_info["total_episodes"])):
        ee_path = _parquet_path(ee_root, episode_id)
        joint_path = _parquet_path(joint_root, episode_id)
        ee_state = _array_column(ee_path, "observation.state")
        ee_action = _array_column(ee_path, "action")
        joint_state = _array_column(joint_path, "observation.state")
        if len(ee_state) != len(joint_state):
            raise ValueError(f"Episode {episode_id} is not aligned: {len(ee_state)} != {len(joint_state)}")
        if statistics_mode == STATISTICS_MODE_OFFICIAL:
            valid_frames = max(0, len(ee_state) - ACTION_LENGTH + 1)
            if valid_frames == 0:
                continue
            indices = np.arange(valid_frames)[:, None] + offsets[None]
            chunks = compose_relative_action(
                ee_state[:valid_frames], ee_action[indices], eef_reframe=eef_reframe
            ).astype(np.float64)
            moving = np.abs(chunks) >= MOTION_EPS
            total += np.where(moving, chunks, 0.0).sum(axis=0, dtype=np.float64)
            total_square += np.where(moving, np.square(chunks), 0.0).sum(axis=0, dtype=np.float64)
            count += moving.sum(axis=0)
            state_values.append(
                compose_backbone_state(
                    joint_state[:valid_frames],
                    ee_state[:valid_frames] if include_eef_state else None,
                    eef_reframe=eef_reframe,
                )[:, 0]
            )
        else:
            indices = np.minimum(np.arange(len(ee_state))[:, None] + offsets[None], len(ee_state) - 1)
            chunks = compose_relative_action(ee_state, ee_action[indices], eef_reframe=eef_reframe)
            total += chunks.sum(axis=0, dtype=np.float64)
            total_square += np.square(chunks, dtype=np.float64).sum(axis=0, dtype=np.float64)
            count += len(chunks)
            state_values.append(
                compose_backbone_state(
                    joint_state,
                    ee_state if include_eef_state else None,
                    eef_reframe=eef_reframe,
                )[:, 0]
            )
        if episode_id % 100 == 0:
            print(f"backbone strict statistics: episode {episode_id}/{ee_info['total_episodes']}", flush=True)
    if not state_values:
        raise ValueError(f"No episode contains a complete {ACTION_LENGTH}-step action horizon")
    if statistics_mode == STATISTICS_MODE_OFFICIAL:
        sufficient = count >= MIN_MOTION_FRAMES
        mean = np.zeros_like(total)
        std = np.ones_like(total)
        mean[sufficient] = total[sufficient] / count[sufficient]
        variance = np.maximum(total_square[sufficient] / count[sufficient] - np.square(mean[sufficient]), 0.0)
        std[sufficient] = np.maximum(np.sqrt(variance), ACTION_EPS)
    else:
        mean = total / count
        variance = np.maximum(total_square / count - np.square(mean), 0.0)
        std = np.sqrt(variance)
    states = np.concatenate(state_values, axis=0)
    q01 = np.quantile(states, 0.01, axis=0, keepdims=True)
    q99 = np.quantile(states, 0.99, axis=0, keepdims=True)
    active = np.zeros(BACKBONE_DIM, dtype=bool)
    for action_slice in ROBODOJO_ACTION_SLICES:
        active[action_slice] = True
    mean[:, ~active] = 0.0
    std[:, ~active] = 1.0
    if statistics_mode == STATISTICS_MODE_OFFICIAL:
        for gripper_index in (6, 14):
            mean[:, gripper_index] = 0.0
            std[:, gripper_index] = 1.0
        for gripper_index in (7, 15):
            q01[:, gripper_index] = 0.0
            q99[:, gripper_index] = 1.0
        if include_eef_state:
            for gripper_index in (22, 29):
                q01[:, gripper_index] = 0.0
                q99[:, gripper_index] = 1.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        q01=q01.astype(np.float32),
        q99=q99.astype(np.float32),
        total_frames=np.asarray(len(states), dtype=np.int64),
        eef_reframe=np.asarray(eef_reframe),
        statistics_mode=np.asarray(statistics_mode),
        state_layout=np.asarray(STATE_LAYOUT_EEF if include_eef_state else STATE_LAYOUT_OFFICIAL),
    )
    print(f"Saved strict backbone RoboDojo statistics ({eef_reframe=}, {statistics_mode=}) to {output_path}")


class BACKBONEStrictRoboDojoDataset(Dataset):
    def __init__(
        self,
        single_dataset: Any,
        joint_root: Path,
        statistics_path: Path,
        eef_reframe: str = EEF_REFRAME_ROBODOJO,
        statistics_mode: str = STATISTICS_MODE_LEGACY,
        include_eef_state: bool = False,
        future_video_offset: int | None = None,
        augment: bool = True,
    ) -> None:
        self.single_dataset = single_dataset
        self.joint_root = Path(joint_root)
        self.eef_reframe = validate_eef_reframe(eef_reframe)
        self.statistics_mode = validate_statistics_mode(statistics_mode)
        self.include_eef_state = bool(include_eef_state)
        self.future_video_offset = None if future_video_offset is None else int(future_video_offset)
        if self.future_video_offset is not None and self.future_video_offset <= 0:
            raise ValueError(f"future_video_offset must be positive, got {self.future_video_offset}")
        self.augment = bool(augment)
        with np.load(statistics_path) as statistics:
            self.mean = statistics["mean"].astype(np.float32)
            self.std = statistics["std"].astype(np.float32)
            self.q01 = statistics["q01"].astype(np.float32)
            self.q99 = statistics["q99"].astype(np.float32)
            statistics_reframe = str(statistics["eef_reframe"].item()) if "eef_reframe" in statistics else None
            stored_statistics_mode = (
                str(statistics["statistics_mode"].item())
                if "statistics_mode" in statistics
                else STATISTICS_MODE_LEGACY
            )
            stored_state_layout = (
                str(statistics["state_layout"].item())
                if "state_layout" in statistics
                else STATE_LAYOUT_OFFICIAL
            )
        if self.mean.shape != (ACTION_LENGTH, BACKBONE_DIM) or self.q01.shape != (1, BACKBONE_DIM):
            raise ValueError(f"Invalid backbone strict statistics in {statistics_path}")
        if statistics_reframe is None and self.eef_reframe != EEF_REFRAME_ROBODOJO:
            raise ValueError(
                f"Statistics {statistics_path} have no EEF reframe metadata and cannot be used with "
                f"eef_reframe={self.eef_reframe!r}"
            )
        if statistics_reframe is not None and statistics_reframe != self.eef_reframe:
            raise ValueError(
                f"Statistics EEF reframe {statistics_reframe!r} does not match dataset reframe {self.eef_reframe!r}"
            )
        if stored_statistics_mode != self.statistics_mode:
            raise ValueError(
                f"Statistics mode {stored_statistics_mode!r} does not match dataset mode {self.statistics_mode!r}"
            )
        expected_state_layout = STATE_LAYOUT_EEF if self.include_eef_state else STATE_LAYOUT_OFFICIAL
        if stored_state_layout != expected_state_layout:
            raise ValueError(
                f"Statistics state layout {stored_state_layout!r} does not match requested "
                f"layout {expected_state_layout!r}"
            )

    def __len__(self) -> int:
        return len(self.single_dataset)

    @lru_cache(maxsize=128)
    def _joint_episode(self, episode_id: int) -> np.ndarray:
        return _array_column(_parquet_path(self.joint_root, episode_id), "observation.state")

    @staticmethod
    def _resize(image: Image.Image, factor: int = 32, max_pixels: int = 160000) -> Image.Image:
        width, height = image.size
        new_height = max(factor, round(height / factor) * factor)
        new_width = max(factor, round(width / factor) * factor)
        if new_height * new_width > max_pixels:
            scale = np.sqrt(height * width / max_pixels)
            new_height = max(factor, int(np.floor(height / scale / factor)) * factor)
            new_width = max(factor, int(np.floor(width / scale / factor)) * factor)
        return image.resize((new_width, new_height), Image.Resampling.BILINEAR)

    class Augmentation(NamedTuple):
        brightness: tuple[bool, float]
        contrast: tuple[bool, float]
        saturation: tuple[bool, float]
        hue: tuple[bool, float]

    def sample_augmentation(self) -> Augmentation:
        """Sample one color transform that can be shared by a full subtrajectory."""
        return self.Augmentation(
            (self.augment and random.randint(0, 1) == 0, 1.0 + random.uniform(-32.0 / 255.0, 32.0 / 255.0)),
            (self.augment and random.randint(0, 1) == 0, random.uniform(0.5, 1.5)),
            (self.augment and random.randint(0, 1) == 0, random.uniform(0.5, 1.5)),
            (self.augment and random.randint(0, 1) == 0, 0.0),
        )

    def _images(
        self,
        data: dict[str, Any],
        future_primary: np.ndarray | None = None,
        augmentation: Augmentation | None = None,
    ) -> tuple[list[np.ndarray], np.ndarray | None]:
        images = [
            Image.fromarray(np.asarray(data[key][0])).convert("RGB")
            for key in self.single_dataset.modality_keys["video"]
        ]
        current_count = len(images)
        if future_primary is not None:
            images.append(Image.fromarray(np.asarray(future_primary)).convert("RGB"))
        augmentation = augmentation or self.sample_augmentation()
        operations = (adjust_brightness, adjust_contrast, adjust_saturation, adjust_hue)
        output = []
        for image in images:
            image = self._resize(image)
            for operation, (enabled, value) in zip(operations, augmentation, strict=True):
                if enabled:
                    image = operation(image, value)
            output.append(np.asarray(image))
        future_output = output[-1] if future_primary is not None else None
        return output[:current_count], future_output

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_id, base_index = (int(value) for value in self.single_dataset.all_steps[index])
        return self.get_episode_step(episode_id, base_index)

    def get_episode_step(
        self,
        episode_id: int,
        base_index: int,
        augmentation: Augmentation | None = None,
    ) -> dict[str, Any]:
        """Build one strict sample, optionally sharing augmentation with neighboring anchors."""
        future_video = None
        primary_video_key = None
        if self.future_video_offset is None:
            data = self.single_dataset.get_step_data(episode_id, base_index)
        else:
            video_keys = list(self.single_dataset.modality_keys["video"])
            primary_video_key = next(
                (key for key in video_keys if "wrist" not in key and "hand" not in key),
                video_keys[0],
            )
            data, future_video = self.single_dataset.get_step_data(
                episode_id,
                base_index,
                future_video_offsets_by_key={primary_video_key: [self.future_video_offset]},
            )
        current_state = np.concatenate([np.asarray(data[key])[0] for key in self.single_dataset.modality_keys["state"]])
        future_action = np.concatenate(
            [np.asarray(data[key]) for key in self.single_dataset.modality_keys["action"]],
            axis=-1,
        )
        relative_action = compose_relative_action(current_state, future_action, eef_reframe=self.eef_reframe)
        trajectory_index = self.single_dataset.get_trajectory_index(episode_id)
        valid_steps = min(
            ACTION_LENGTH,
            int(self.single_dataset.trajectory_lengths[trajectory_index]) - base_index,
        )
        language_values = data[self.single_dataset.modality_keys["language"][0]]
        language = language_values[0] if language_values and language_values[0] else "Perform the task."
        state = compose_backbone_state(
            self._joint_episode(episode_id)[base_index],
            current_state if self.include_eef_state else None,
            eef_reframe=self.eef_reframe,
        )
        future_primary = None if future_video is None else future_video[primary_video_key][0]
        images, future_image = self._images(data, future_primary=future_primary, augmentation=augmentation)
        output = {
            "image": images,
            "lang": str(language),
            "action": normalize_action(relative_action, self.mean, self.std),
            "action_mask": robodojo_action_mask(valid_steps),
            "state": normalize_state(state, self.q01, self.q99),
        }
        if self.future_video_offset is not None:
            trajectory_length = int(self.single_dataset.trajectory_lengths[trajectory_index])
            output["future_image"] = [future_image]
            output["future_video_mask"] = np.asarray(
                [base_index + self.future_video_offset < trajectory_length],
                dtype=np.bool_,
            )
        return output


class BACKBONEStrictRoboDojoTrajectoryDataset(Dataset):
    """Use either full episodes or fixed-length same-episode sequences as samples."""

    def __init__(
        self,
        frame_dataset: BACKBONEStrictRoboDojoDataset,
        length: int,
        stride: int,
        full_trajectory: bool = False,
        same_task_demo_context: bool = False,
    ) -> None:
        self.frame_dataset = frame_dataset
        self.length = int(length)
        self.stride = int(stride)
        self.full_trajectory = bool(full_trajectory)
        self.same_task_demo_context = bool(same_task_demo_context)
        if self.length <= 0:
            raise ValueError(f"trajectory_length must be positive, got {self.length}")
        if self.stride <= 0:
            raise ValueError(f"trajectory_stride must be positive, got {self.stride}")
        if self.full_trajectory and self.stride > ACTION_LENGTH:
            raise ValueError(
                f"Full-trajectory stride {self.stride} exceeds action horizon {ACTION_LENGTH} and would leave "
                "unsupervised action gaps"
            )

        available = {(int(episode), int(step)) for episode, step in frame_dataset.single_dataset.all_steps}
        self.samples: list[tuple[int, list[int]]] = []
        if self.full_trajectory:
            steps_by_episode: dict[int, list[int]] = {}
            for episode_id, base_index in sorted(available):
                steps_by_episode.setdefault(episode_id, []).append(base_index)
            for episode_id, steps in steps_by_episode.items():
                first_step = steps[0]
                anchors = [step for step in steps if (step - first_step) % self.stride == 0]
                if anchors and anchors[-1] != steps[-1]:
                    anchors.append(steps[-1])
                if len(anchors) >= 2:
                    self.samples.append((episode_id, anchors))
        else:
            for episode_id, base_index in sorted(available):
                anchors = [base_index + offset * self.stride for offset in range(self.length)]
                if all((episode_id, anchor) in available for anchor in anchors):
                    self.samples.append((episode_id, anchors))
        if not self.samples:
            raise ValueError(
                "No valid RoboDojo trajectory for "
                f"full_trajectory={self.full_trajectory}, length={self.length}, stride={self.stride}"
            )
        if self.same_task_demo_context and not self.full_trajectory:
            raise ValueError("Same-task demonstration context requires full_trajectory=true")

        self.sample_by_episode = {episode_id: anchors for episode_id, anchors in self.samples}
        self.demo_candidates: dict[int, list[int]] = {}
        if self.same_task_demo_context:
            episodes_path = Path(frame_dataset.single_dataset.dataset_path) / "meta" / "episodes.jsonl"
            task_by_episode = {}
            with episodes_path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    metadata = json.loads(line)
                    task_by_episode[int(metadata["episode_index"])] = tuple(metadata.get("tasks", []))
            episodes_by_task: dict[tuple[str, ...], list[int]] = {}
            for episode_id in self.sample_by_episode:
                task = task_by_episode.get(episode_id)
                if not task:
                    raise ValueError(f"Episode {episode_id} has no task metadata in {episodes_path}")
                episodes_by_task.setdefault(task, []).append(episode_id)
            for episode_id in self.sample_by_episode:
                candidates = [item for item in episodes_by_task[task_by_episode[episode_id]] if item != episode_id]
                if not candidates:
                    raise ValueError(f"Episode {episode_id} has no different demonstration for the same task")
                self.demo_candidates[episode_id] = candidates

    def __len__(self) -> int:
        return len(self.samples)

    def _build_trajectory(self, episode_id: int, anchors: list[int]) -> list[dict[str, Any]]:
        augmentation = self.frame_dataset.sample_augmentation()
        steps = [
            self.frame_dataset.get_episode_step(
                episode_id,
                anchor,
                augmentation=augmentation,
            )
            for anchor in anchors
        ]
        for step_index, step in enumerate(steps[:-1]):
            step["trajectory_delta_to_next"] = anchors[step_index + 1] - anchors[step_index]
        return steps

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_id, anchors = self.samples[index]
        steps = self._build_trajectory(episode_id, anchors)
        output = {
            "trajectory": steps,
            "episode_id": episode_id,
            "start_step": anchors[0],
            "trajectory_stride": self.stride,
            # The generic trainer's periodic evaluator scores the final anchor.
            "action": steps[-1]["action"],
            "action_mask": steps[-1]["action_mask"],
        }
        if self.same_task_demo_context:
            demo_episode_id = random.choice(self.demo_candidates[episode_id])
            output["demonstration"] = self._build_trajectory(
                demo_episode_id,
                self.sample_by_episode[demo_episode_id],
            )
            output["demonstration_episode_id"] = demo_episode_id
        return output


class BACKBONEStrictRoboDojoHistoryDataset(Dataset):
    """Sample a random target frame with bounded causal history and a same-task demonstration."""

    def __init__(
        self,
        frame_dataset: BACKBONEStrictRoboDojoDataset,
        history_length: int,
        history_stride: int,
        same_task_demo_context: bool = True,
        demo_context_frames: int = 8,
        context_fps: float = 25.0,
    ) -> None:
        self.frame_dataset = frame_dataset
        self.history_length = int(history_length)
        self.history_stride = int(history_stride)
        self.same_task_demo_context = bool(same_task_demo_context)
        self.demo_context_frames = int(demo_context_frames)
        self.context_fps = float(context_fps)
        if self.history_length < 0:
            raise ValueError(f"history_length must be non-negative, got {self.history_length}")
        if self.history_stride <= 0:
            raise ValueError(f"history_stride must be positive, got {self.history_stride}")
        if self.same_task_demo_context and self.demo_context_frames <= 0:
            raise ValueError(f"demo_context_frames must be positive, got {self.demo_context_frames}")
        if self.context_fps <= 0:
            raise ValueError(f"context_fps must be positive, got {self.context_fps}")

        self.steps_by_episode: dict[int, list[int]] = {}
        for episode_id, base_index in frame_dataset.single_dataset.all_steps:
            self.steps_by_episode.setdefault(int(episode_id), []).append(int(base_index))
        self.steps_by_episode = {
            episode_id: sorted(set(steps)) for episode_id, steps in self.steps_by_episode.items()
        }
        self.samples = [
            (episode_id, position)
            for episode_id, steps in sorted(self.steps_by_episode.items())
            for position in range(len(steps))
        ]
        if not self.samples:
            raise ValueError("No RoboDojo target frames are available for explicit-history training")

        self.demo_candidates: dict[int, list[int]] = {}
        if self.same_task_demo_context:
            episodes_path = Path(frame_dataset.single_dataset.dataset_path) / "meta" / "episodes.jsonl"
            task_by_episode = {}
            with episodes_path.open("r", encoding="utf-8") as stream:
                for line in stream:
                    metadata = json.loads(line)
                    task_by_episode[int(metadata["episode_index"])] = tuple(metadata.get("tasks", []))
            episodes_by_task: dict[tuple[str, ...], list[int]] = {}
            for episode_id in self.steps_by_episode:
                task = task_by_episode.get(episode_id)
                if not task:
                    raise ValueError(f"Episode {episode_id} has no task metadata in {episodes_path}")
                episodes_by_task.setdefault(task, []).append(episode_id)
            for episode_id in self.steps_by_episode:
                self.demo_candidates[episode_id] = [
                    candidate
                    for candidate in episodes_by_task[task_by_episode[episode_id]]
                    if candidate != episode_id
                ]
                if not self.demo_candidates[episode_id]:
                    raise ValueError(f"Episode {episode_id} has no different demonstration for the same task")

    def __len__(self) -> int:
        return len(self.samples)

    def _build_steps(
        self,
        episode_id: int,
        anchors: list[int],
        augmentation: BACKBONEStrictRoboDojoDataset.Augmentation,
    ) -> list[dict[str, Any]]:
        steps = [
            self.frame_dataset.get_episode_step(episode_id, anchor, augmentation=augmentation)
            for anchor in anchors
        ]
        for step, anchor in zip(steps, anchors, strict=True):
            step["frame_index"] = anchor
            step["context_fps"] = self.context_fps
        for step_index, step in enumerate(steps[:-1]):
            step["trajectory_delta_to_next"] = anchors[step_index + 1] - anchors[step_index]
        return steps

    def _demonstration_anchors(self, episode_id: int) -> list[int]:
        anchors = self.steps_by_episode[episode_id]
        if len(anchors) <= self.demo_context_frames:
            return anchors
        positions = np.linspace(0, len(anchors) - 1, num=self.demo_context_frames, dtype=np.int64)
        return [anchors[int(position)] for position in positions]

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_id, target_position = self.samples[index]
        episode_steps = self.steps_by_episode[episode_id]
        history_positions = list(range(target_position - 1, -1, -self.history_stride))[: self.history_length]
        history_anchors = [episode_steps[position] for position in reversed(history_positions)]
        target_anchor = episode_steps[target_position]

        rollout_augmentation = self.frame_dataset.sample_augmentation()
        rollout = self._build_steps(
            episode_id,
            history_anchors + [target_anchor],
            augmentation=rollout_augmentation,
        )
        target = dict(rollout[-1])
        target.update(
            {
                "history": rollout[:-1],
                "episode_id": episode_id,
                "target_step": target_anchor,
                "history_start_step": history_anchors[0] if history_anchors else target_anchor,
            }
        )
        if self.same_task_demo_context:
            demo_episode_id = random.choice(self.demo_candidates[episode_id])
            target["demonstration"] = self._build_steps(
                demo_episode_id,
                self._demonstration_anchors(demo_episode_id),
                augmentation=self.frame_dataset.sample_augmentation(),
            )
            target["demonstration_episode_id"] = demo_episode_id
        return target


def collate_examples(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def build_strict_dataloader(cfg: Any) -> DataLoader:
    data_cfg = copy.deepcopy(cfg.datasets.vla_data)
    data_cfg.action_horizon = ACTION_LENGTH
    data_cfg.enable_action_alignment = False
    data_cfg.enable_relative_action = False
    data_cfg.enable_state_relative_eef = False
    data_cfg.pre_transform_image_resize = False
    data_cfg.save_dataset_statistics = False
    mixture = get_vla_dataset(data_cfg=data_cfg, mode="train")
    if len(mixture.datasets) != 1:
        raise ValueError("Strict backbone RoboDojo training requires exactly one EEF dataset")
    dataset = BACKBONEStrictRoboDojoDataset(
        mixture.datasets[0],
        Path(data_cfg.backbone_joint_dataset_path),
        Path(data_cfg.backbone_statistics_path),
        eef_reframe=str(data_cfg.get("backbone_eef_reframe", EEF_REFRAME_ROBODOJO)),
        statistics_mode=str(data_cfg.get("backbone_statistics_mode", STATISTICS_MODE_LEGACY)),
        include_eef_state=bool(data_cfg.get("backbone_include_eef_state", False)),
        future_video_offset=data_cfg.get("backbone_future_video_offset", None),
        augment=True,
    )
    workers = int(data_cfg.get("num_workers", 8))
    return DataLoader(
        dataset,
        batch_size=int(data_cfg.per_device_batch_size),
        shuffle=True,
        collate_fn=collate_examples,
        num_workers=workers,
        prefetch_factor=int(data_cfg.get("prefetch_factor", 4)) if workers else None,
        persistent_workers=bool(data_cfg.get("persistent_workers", True)) if workers else False,
        pin_memory=bool(data_cfg.get("pin_memory", True)),
    )


def build_strict_trajectory_dataloader(cfg: Any) -> DataLoader:
    """Build the strict loader with full episodes or subtrajectories as the sample unit."""
    data_cfg = copy.deepcopy(cfg.datasets.vla_data)
    data_cfg.action_horizon = ACTION_LENGTH
    data_cfg.enable_action_alignment = False
    data_cfg.enable_relative_action = False
    data_cfg.enable_state_relative_eef = False
    data_cfg.pre_transform_image_resize = False
    data_cfg.save_dataset_statistics = False
    mixture = get_vla_dataset(data_cfg=data_cfg, mode="train")
    if len(mixture.datasets) != 1:
        raise ValueError("Strict backbone RoboDojo trajectory training requires exactly one EEF dataset")
    frame_dataset = BACKBONEStrictRoboDojoDataset(
        mixture.datasets[0],
        Path(data_cfg.backbone_joint_dataset_path),
        Path(data_cfg.backbone_statistics_path),
        eef_reframe=str(data_cfg.get("backbone_eef_reframe", EEF_REFRAME_ROBODOJO)),
        statistics_mode=str(data_cfg.get("backbone_statistics_mode", STATISTICS_MODE_LEGACY)),
        include_eef_state=bool(data_cfg.get("backbone_include_eef_state", False)),
        future_video_offset=None,
        augment=True,
    )
    dataset = BACKBONEStrictRoboDojoTrajectoryDataset(
        frame_dataset,
        length=int(data_cfg.get("trajectory_length", 4)),
        stride=int(data_cfg.get("trajectory_stride", DEFAULT_TRAJECTORY_STRIDE)),
        full_trajectory=bool(data_cfg.get("full_trajectory", False)),
        same_task_demo_context=bool(data_cfg.get("same_task_demo_context", False)),
    )
    batch_size = int(data_cfg.per_device_batch_size)
    if dataset.full_trajectory and batch_size != 1:
        raise ValueError(f"Full-trajectory backbone training currently requires per_device_batch_size=1, got {batch_size}")
    workers = int(data_cfg.get("num_workers", 8))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_examples,
        num_workers=workers,
        prefetch_factor=int(data_cfg.get("prefetch_factor", 4)) if workers else None,
        persistent_workers=bool(data_cfg.get("persistent_workers", True)) if workers else False,
        pin_memory=bool(data_cfg.get("pin_memory", True)),
    )


def build_strict_history_dataloader(cfg: Any) -> DataLoader:
    """Build shuffled target-frame batches with explicit bounded visual history."""
    data_cfg = copy.deepcopy(cfg.datasets.vla_data)
    data_cfg.action_horizon = ACTION_LENGTH
    data_cfg.enable_action_alignment = False
    data_cfg.enable_relative_action = False
    data_cfg.enable_state_relative_eef = False
    data_cfg.pre_transform_image_resize = False
    data_cfg.save_dataset_statistics = False
    mixture = get_vla_dataset(data_cfg=data_cfg, mode="train")
    if len(mixture.datasets) != 1:
        raise ValueError("Strict backbone explicit-history training requires exactly one EEF dataset")
    frame_dataset = BACKBONEStrictRoboDojoDataset(
        mixture.datasets[0],
        Path(data_cfg.backbone_joint_dataset_path),
        Path(data_cfg.backbone_statistics_path),
        eef_reframe=str(data_cfg.get("backbone_eef_reframe", EEF_REFRAME_ROBODOJO)),
        statistics_mode=str(data_cfg.get("backbone_statistics_mode", STATISTICS_MODE_LEGACY)),
        include_eef_state=bool(data_cfg.get("backbone_include_eef_state", False)),
        future_video_offset=None,
        augment=True,
    )
    dataset = BACKBONEStrictRoboDojoHistoryDataset(
        frame_dataset,
        history_length=int(data_cfg.get("history_context_frames", 8)),
        history_stride=int(data_cfg.get("history_context_stride", 1)),
        same_task_demo_context=bool(data_cfg.get("same_task_demo_context", True)),
        demo_context_frames=int(data_cfg.get("demo_context_frames", 8)),
        context_fps=float(data_cfg.get("context_fps", 25.0)),
    )
    workers = int(data_cfg.get("num_workers", 8))
    return DataLoader(
        dataset,
        batch_size=int(data_cfg.per_device_batch_size),
        shuffle=True,
        collate_fn=collate_examples,
        num_workers=workers,
        prefetch_factor=int(data_cfg.get("prefetch_factor", 4)) if workers else None,
        persistent_workers=bool(data_cfg.get("persistent_workers", True)) if workers else False,
        pin_memory=bool(data_cfg.get("pin_memory", True)),
    )
