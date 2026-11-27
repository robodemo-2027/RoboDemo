"""Shared camera trajectory validation for relative-action data.

``camera_pos[t]`` is expected to be ``T_{Ct<-C0}`` in xyz+quat_xyzw form.
Absolute translation values are not thresholded: a long, valid trajectory may
move far from its anchor.  Instead, this module rejects invalid poses and
physically impossible changes between consecutive camera frames.  Both the
relative step-cache builder and the offline statistics pass use these exact
functions so they cannot silently select different camera windows.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


CAMERA_FILTER_VERSION = 2


@dataclass(frozen=True)
class CameraFilterConfig:
    """Conservative hard limits for indisputably broken camera trajectories."""

    quaternion_norm_tolerance: float = 0.05
    minimum_quaternion_norm: float = 1.0e-6
    maximum_translation_per_step_m: float = 1.0
    maximum_rotation_per_step_deg: float = 90.0
    maximum_linear_speed_mps: float = 3.0
    maximum_angular_speed_deg_s: float = 1080.0
    maximum_window_translation_m: float = 5.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive, got {value}")

    def to_dict(self) -> dict[str, Any]:
        return {"version": CAMERA_FILTER_VERSION, **asdict(self)}


@dataclass(frozen=True)
class CameraTrajectoryQuality:
    frame_bad: np.ndarray
    edge_bad: np.ndarray
    centers_in_anchor: np.ndarray
    frame_nonfinite_pose: np.ndarray
    frame_bad_quaternion: np.ndarray
    frame_nonfinite_timestamp: np.ndarray
    edge_nonpositive_dt: np.ndarray
    edge_translation_jump: np.ndarray
    edge_rotation_jump: np.ndarray
    edge_linear_speed: np.ndarray
    edge_angular_speed: np.ndarray

    def counts(self) -> dict[str, int]:
        return {
            "camera_bad_frames": int(self.frame_bad.sum()),
            "camera_bad_edges": int(self.edge_bad.sum()),
            "camera_nonfinite_pose_frames": int(self.frame_nonfinite_pose.sum()),
            "camera_bad_quaternion_frames": int(self.frame_bad_quaternion.sum()),
            "camera_nonfinite_timestamp_frames": int(
                self.frame_nonfinite_timestamp.sum()
            ),
            "camera_nonpositive_dt_edges": int(self.edge_nonpositive_dt.sum()),
            "camera_translation_jump_edges": int(
                self.edge_translation_jump.sum()
            ),
            "camera_rotation_jump_edges": int(self.edge_rotation_jump.sum()),
            "camera_linear_speed_edges": int(self.edge_linear_speed.sum()),
            "camera_angular_speed_edges": int(self.edge_angular_speed.sum()),
        }


def evaluate_camera_trajectory(
    camera_pos: np.ndarray,
    timestamps: np.ndarray | None,
    config: CameraFilterConfig,
) -> CameraTrajectoryQuality:
    """Validate one episode and return frame/transition masks.

    Quaternion signs are intentionally ignored by converting normalized
    quaternions to rotation matrices. Therefore a harmless q/-q sign flip is
    never classified as camera motion.
    """

    camera = np.asarray(camera_pos, dtype=np.float64)
    if camera.ndim != 2 or camera.shape[1] != 7:
        raise ValueError(f"camera_pos must have shape (T, 7), got {camera.shape}")
    length = camera.shape[0]

    frame_nonfinite_pose = ~np.isfinite(camera).all(axis=1)
    quaternion = camera[:, 3:7]
    quaternion_norm = np.linalg.norm(
        np.where(np.isfinite(quaternion), quaternion, 0.0), axis=1
    )
    frame_bad_quaternion = (
        quaternion_norm < config.minimum_quaternion_norm
    ) | (
        np.abs(quaternion_norm - 1.0) > config.quaternion_norm_tolerance
    )

    if timestamps is None:
        timestamp = None
        frame_nonfinite_timestamp = np.zeros(length, dtype=bool)
    else:
        timestamp = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if timestamp.shape != (length,):
            raise ValueError(
                f"timestamps must have shape ({length},), got {timestamp.shape}"
            )
        frame_nonfinite_timestamp = ~np.isfinite(timestamp)

    frame_bad = (
        frame_nonfinite_pose
        | frame_bad_quaternion
        | frame_nonfinite_timestamp
    )

    safe_quaternion = quaternion.copy()
    safe_quaternion[~np.isfinite(safe_quaternion)] = 0.0
    safe_norm = np.linalg.norm(safe_quaternion, axis=1)
    usable = ~frame_bad & (safe_norm >= config.minimum_quaternion_norm)
    safe_quaternion[usable] /= safe_norm[usable, None]
    safe_quaternion[~usable] = np.array([0.0, 0.0, 0.0, 1.0])
    rotation = Rotation.from_quat(safe_quaternion).as_matrix()

    safe_translation = camera[:, :3].copy()
    safe_translation[~np.isfinite(safe_translation)] = 0.0
    # For P_t = T_{Ct<-C0} = [R_t, p_t], the camera center expressed in C0 is
    # -R_t^T p_t. Distances between these centers are frame-invariant physical
    # camera displacements, unlike raw p_t component differences.
    centers = -np.einsum("tji,tj->ti", rotation, safe_translation)

    edge_shape = (max(0, length - 1),)
    edge_nonpositive_dt = np.zeros(edge_shape, dtype=bool)
    edge_translation_jump = np.zeros(edge_shape, dtype=bool)
    edge_rotation_jump = np.zeros(edge_shape, dtype=bool)
    edge_linear_speed = np.zeros(edge_shape, dtype=bool)
    edge_angular_speed = np.zeros(edge_shape, dtype=bool)

    if length > 1:
        translation_delta = np.linalg.norm(np.diff(centers, axis=0), axis=1)
        relative_rotation = np.einsum(
            "tij,tkj->tik", rotation[:-1], rotation[1:]
        )
        rotation_delta = Rotation.from_matrix(relative_rotation).magnitude()
        edge_translation_jump = (
            translation_delta > config.maximum_translation_per_step_m
        )
        edge_rotation_jump = rotation_delta > np.deg2rad(
            config.maximum_rotation_per_step_deg
        )

        if timestamp is not None:
            dt = np.diff(timestamp)
            edge_nonpositive_dt = ~np.isfinite(dt) | (dt <= 0.0)
            safe_dt = np.where(edge_nonpositive_dt, np.inf, dt)
            edge_linear_speed = (
                translation_delta / safe_dt > config.maximum_linear_speed_mps
            )
            edge_angular_speed = rotation_delta / safe_dt > np.deg2rad(
                config.maximum_angular_speed_deg_s
            )

    edge_bad = (
        frame_bad[:-1]
        | frame_bad[1:]
        | edge_nonpositive_dt
        | edge_translation_jump
        | edge_rotation_jump
        | edge_linear_speed
        | edge_angular_speed
    )
    return CameraTrajectoryQuality(
        frame_bad=frame_bad,
        edge_bad=edge_bad,
        centers_in_anchor=centers,
        frame_nonfinite_pose=frame_nonfinite_pose,
        frame_bad_quaternion=frame_bad_quaternion,
        frame_nonfinite_timestamp=frame_nonfinite_timestamp,
        edge_nonpositive_dt=edge_nonpositive_dt,
        edge_translation_jump=edge_translation_jump,
        edge_rotation_jump=edge_rotation_jump,
        edge_linear_speed=edge_linear_speed,
        edge_angular_speed=edge_angular_speed,
    )


def _range_has_true(mask: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Return whether inclusive ranges [lower, upper] contain a true value."""

    result = np.zeros(lower.shape, dtype=bool)
    valid = upper >= lower
    if not valid.any() or len(mask) == 0:
        return result
    prefix = np.empty(len(mask) + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(mask, dtype=np.int64, out=prefix[1:])
    result[valid] = (
        prefix[upper[valid] + 1] - prefix[lower[valid]]
    ) > 0
    return result


def invalid_camera_windows(
    quality: CameraTrajectoryQuality,
    starts: np.ndarray,
    reference_offset: int,
    action_offsets: np.ndarray,
    config: CameraFilterConfig,
    *,
    clip_to_episode: bool,
) -> tuple[np.ndarray, dict[str, int]]:
    """Reject windows touching invalid camera rows or transitions.

    ``clip_to_episode=True`` mirrors dataloader edge padding for step caches.
    Offline stats use only complete windows and pass ``False``.
    """

    starts = np.asarray(starts, dtype=np.int64).reshape(-1)
    offsets = np.unique(
        np.r_[int(reference_offset), np.asarray(action_offsets, dtype=np.int64)]
    )
    if offsets.size == 0 or offsets[0] < 0:
        raise ValueError(f"camera offsets must be non-negative, got {offsets}")
    length = len(quality.frame_bad)
    if length == 0:
        return np.ones(len(starts), dtype=bool), {
            "camera_frame_window_rejects": len(starts),
            "camera_edge_window_rejects": 0,
            "camera_motion_window_rejects": 0,
            "camera_window_rejects": len(starts),
        }
    lower = starts + int(offsets[0])
    upper = starts + int(offsets[-1])
    if clip_to_episode:
        np.clip(lower, 0, length - 1, out=lower)
        np.clip(upper, 0, length - 1, out=upper)
    elif (
        (lower < 0).any()
        or (upper >= length).any()
    ):
        raise IndexError("complete-window camera indices are outside the episode")

    frame_window_bad = _range_has_true(quality.frame_bad, lower, upper)
    # Edges crossed by frames [lower, upper] are [lower, upper - 1].
    edge_window_bad = _range_has_true(
        quality.edge_bad,
        lower,
        np.maximum(lower - 1, upper - 1),
    )

    reference_indices = starts + int(reference_offset)
    if clip_to_episode:
        np.clip(reference_indices, 0, length - 1, out=reference_indices)
    motion_window_bad = np.zeros(len(starts), dtype=bool)
    reference_centers = quality.centers_in_anchor[reference_indices]
    for offset in action_offsets:
        target = starts + int(offset)
        if clip_to_episode:
            np.clip(target, 0, length - 1, out=target)
        displacement = np.linalg.norm(
            quality.centers_in_anchor[target] - reference_centers, axis=1
        )
        motion_window_bad |= displacement > config.maximum_window_translation_m

    bad = frame_window_bad | edge_window_bad | motion_window_bad
    return bad, {
        "camera_frame_window_rejects": int(frame_window_bad.sum()),
        "camera_edge_window_rejects": int(edge_window_bad.sum()),
        "camera_motion_window_rejects": int(motion_window_bad.sum()),
        "camera_window_rejects": int(bad.sum()),
    }
