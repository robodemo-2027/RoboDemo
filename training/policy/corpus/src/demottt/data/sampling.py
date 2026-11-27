# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by starVLA community in 2026.
# Modification: Deterministic hybrid semantic/event/clip sampling for Retrieval phases.

"""Phase-local frame sampling without pretending sparse frames are a dense video."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PhaseSamplingProfile:
    global_frames: int
    event_frames: int
    temporal_clip_frames: int


@dataclass(frozen=True)
class HybridPhaseSample:
    semantic_indices: np.ndarray
    semantic_mask: np.ndarray
    clip_indices: np.ndarray
    clip_mask: np.ndarray
    unique_indices: np.ndarray
    semantic_types: tuple[str, ...]
    event_scores: np.ndarray


class HybridPhaseSampler:
    """Select global/event keyframes and one fixed-rate dense clip per phase."""

    INTERFACE_VERSION = "motionttt-hybrid-phase-v2"

    PROFILES = {
        "hybrid_8": PhaseSamplingProfile(2, 2, 4),
        "hybrid_12": PhaseSamplingProfile(4, 4, 4),
        "hybrid_16": PhaseSamplingProfile(4, 4, 8),
    }

    def __init__(
        self,
        profile: str = "hybrid_12",
        *,
        clip_fps: float = 4.0,
        nms_seconds: float = 0.4,
        event_weights: tuple[float, float, float] = (0.40, 0.35, 0.25),
    ) -> None:
        if profile not in self.PROFILES:
            raise ValueError(f"unknown phase sampling profile {profile!r}")
        if clip_fps <= 0.0 or nms_seconds < 0.0:
            raise ValueError("clip_fps must be positive and nms_seconds non-negative")
        weights = np.asarray(event_weights, dtype=np.float64)
        if weights.shape != (3,) or np.any(weights < 0.0) or weights.sum() <= 0.0:
            raise ValueError("event_weights must contain three non-negative values with positive sum")
        self.profile = self.PROFILES[profile]
        self.clip_fps = float(clip_fps)
        self.nms_seconds = float(nms_seconds)
        self.event_weights = weights / weights.sum()

    @staticmethod
    def _robust_normalize(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        lo, hi = np.percentile(values, (10.0, 90.0))
        if hi <= lo:
            return np.zeros_like(values)
        return np.clip((values - lo) / (hi - lo), 0.0, 1.0)

    @staticmethod
    def _nearest_indices(timestamps: np.ndarray, targets: np.ndarray) -> np.ndarray:
        distances = np.abs(timestamps[:, None] - targets[None])
        return np.argmin(distances, axis=0).astype(np.int64)

    @staticmethod
    def _pad_positions(positions: list[int], count: int, fallback: int) -> tuple[np.ndarray, np.ndarray]:
        kept = positions[:count]
        valid = [True] * len(kept)
        if len(kept) < count:
            kept.extend([kept[-1] if kept else fallback] * (count - len(kept)))
            valid.extend([False] * (count - len(valid)))
        return np.asarray(kept, dtype=np.int64), np.asarray(valid, dtype=np.bool_)

    @staticmethod
    def _largest_gap_backfill(timestamps: np.ndarray, selected: set[int]) -> list[int]:
        """Rank unused frames by distance from the nearest selected timestamp."""

        unused = [position for position in range(len(timestamps)) if position not in selected]
        if not selected:
            return unused
        selected_times = timestamps[np.asarray(sorted(selected), dtype=np.int64)]
        return sorted(
            unused,
            key=lambda position: (-float(np.min(np.abs(selected_times - timestamps[position]))), position),
        )

    def sample(
        self,
        frame_indices: np.ndarray,
        timestamps_s: np.ndarray,
        *,
        optical_flow_speed: np.ndarray,
        robot_motion_speed: np.ndarray,
        gripper_speed: np.ndarray,
    ) -> HybridPhaseSample:
        frame_indices = np.asarray(frame_indices, dtype=np.int64)
        timestamps = np.asarray(timestamps_s, dtype=np.float64)
        signals = [
            np.asarray(optical_flow_speed, dtype=np.float64),
            np.asarray(robot_motion_speed, dtype=np.float64),
            np.asarray(gripper_speed, dtype=np.float64),
        ]
        if frame_indices.ndim != 1 or len(frame_indices) == 0:
            raise ValueError("a phase must contain at least one frame")
        if timestamps.shape != frame_indices.shape or any(value.shape != frame_indices.shape for value in signals):
            raise ValueError("timestamps and event signals must match frame_indices")
        if np.any(np.diff(timestamps) < 0.0):
            raise ValueError("phase timestamps must be non-decreasing")

        score = sum(weight * self._robust_normalize(value) for weight, value in zip(self.event_weights, signals))
        global_targets = np.linspace(timestamps[0], timestamps[-1], self.profile.global_frames + 2)[1:-1]
        nearest_global = self._nearest_indices(timestamps, global_targets)
        global_positions = list(dict.fromkeys(int(position) for position in nearest_global))
        selected = set(global_positions)
        for position in self._largest_gap_backfill(timestamps, selected):
            if len(global_positions) == self.profile.global_frames:
                break
            global_positions.append(position)
            selected.add(position)
        global_positions, global_mask = self._pad_positions(
            global_positions,
            self.profile.global_frames,
            0,
        )

        order = np.argsort(-score, kind="stable")
        event_positions: list[int] = []
        for position in order:
            if int(position) in selected:
                continue
            if all(abs(timestamps[position] - timestamps[kept]) >= self.nms_seconds for kept in event_positions):
                event_positions.append(int(position))
            if len(event_positions) == self.profile.event_frames:
                break
        for position in order:
            if len(event_positions) == self.profile.event_frames:
                break
            if int(position) not in selected and int(position) not in event_positions:
                event_positions.append(int(position))

        selected.update(event_positions)
        for position in self._largest_gap_backfill(timestamps, selected):
            if len(event_positions) == self.profile.event_frames:
                break
            event_positions.append(position)
            selected.add(position)

        center = event_positions[0] if event_positions else int(np.argmax(score))
        event_positions, event_mask = self._pad_positions(
            event_positions,
            self.profile.event_frames,
            center,
        )
        clip_duration = (self.profile.temporal_clip_frames - 1) / self.clip_fps
        latest_start = max(float(timestamps[0]), float(timestamps[-1] - clip_duration))
        clip_start = float(np.clip(timestamps[center] - clip_duration / 2.0, timestamps[0], latest_start))
        clip_targets = clip_start + np.arange(self.profile.temporal_clip_frames) / self.clip_fps
        clip_positions = self._nearest_indices(timestamps, np.minimum(clip_targets, timestamps[-1]))
        clip_mask = clip_targets <= timestamps[-1] + 1.0e-9
        if len(clip_positions) > 1:
            clip_mask[1:] &= clip_positions[1:] != clip_positions[:-1]

        base_semantic_positions = np.concatenate((global_positions, event_positions))
        base_semantic_mask = np.concatenate((global_mask, event_mask))
        used = set(int(value) for value in base_semantic_positions[base_semantic_mask])
        used.update(int(value) for value in clip_positions[clip_mask])
        target_unique = min(
            len(frame_indices),
            self.profile.global_frames + self.profile.event_frames + self.profile.temporal_clip_frames,
        )
        backfill_positions: list[int] = []
        ranked_candidates = [int(value) for value in order if int(value) not in used]
        ranked_candidates.extend(
            value for value in self._largest_gap_backfill(timestamps, used) if value not in ranked_candidates
        )
        for position in ranked_candidates:
            if len(used) >= target_unique:
                break
            backfill_positions.append(position)
            used.add(position)
        backfill_positions_array, backfill_mask = self._pad_positions(
            backfill_positions,
            self.profile.temporal_clip_frames,
            center,
        )

        semantic_positions = np.concatenate(
            (base_semantic_positions, backfill_positions_array)
        )
        semantic_mask = np.concatenate((base_semantic_mask, backfill_mask))
        semantic_types = (
            ("global",) * self.profile.global_frames
            + ("event",) * self.profile.event_frames
            + ("backfill",) * self.profile.temporal_clip_frames
        )
        semantic_indices = frame_indices[semantic_positions]
        clip_indices = frame_indices[clip_positions]
        unique_indices = np.unique(
            np.concatenate((semantic_indices[semantic_mask], clip_indices[clip_mask]))
        )
        return HybridPhaseSample(
            semantic_indices,
            semantic_mask,
            clip_indices,
            clip_mask,
            unique_indices,
            semantic_types,
            score,
        )
