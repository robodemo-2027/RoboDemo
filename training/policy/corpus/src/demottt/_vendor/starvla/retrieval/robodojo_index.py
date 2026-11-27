# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by starVLA community in 2026.
# Modification: Prompt-and-initial-scene retrieval for MotionTTT.

"""A deterministic, offline RoboDojo retrieval index.

The dataset has a small closed task vocabulary but many scene realizations per
task.  We therefore use text similarity to select the task and initial ego-view
features to rank scene similarity.  This avoids a network dependency while
remaining inspectable and reproducible on the isolated training containers.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
DEFAULT_EGO_KEY = "observation.images.cam_high"


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def _text_tokens(text: str) -> set[str]:
    return set(TOKEN_PATTERN.findall(text.lower()))


def text_similarity(left: str, right: str) -> float:
    """Token Jaccard with an exact-match fast path for RoboDojo task names."""
    normalized_left = " ".join(TOKEN_PATTERN.findall(left.lower()))
    normalized_right = " ".join(TOKEN_PATTERN.findall(right.lower()))
    if normalized_left == normalized_right:
        return 1.0
    left_tokens, right_tokens = _text_tokens(left), _text_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def visual_feature(image: Image.Image | np.ndarray) -> np.ndarray:
    """Compact scene descriptor combining layout, color, and edges."""
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image).astype(np.uint8))
    rgb = image.convert("RGB").resize((32, 24), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    layout = array.reshape(-1)
    histograms = [
        np.histogram(array[..., channel], bins=16, range=(0.0, 1.0), density=True)[0]
        for channel in range(3)
    ]
    gray = array.mean(axis=-1)
    dx = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    dy = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    return _normalize(np.concatenate([layout, *histograms, dx, dy]).astype(np.float32))


def read_video_frame(path: Path, frame_index: int = 0) -> Image.Image:
    """Read one RGB frame with OpenCV, the backend already used by RoboDojo."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - exercised on remote runtime
        raise RuntimeError("opencv-python is required to index RoboDojo videos") from exc
    capture = cv2.VideoCapture(str(path))
    if frame_index:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index} from {path}")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


@dataclass(frozen=True)
class RetrievalResult:
    episode_id: int
    prompt: str
    length: int
    text_score: float
    scene_score: float
    combined_score: float
    video_path: str

    def to_dict(self) -> dict:
        return asdict(self)


class RoboDojoRetrievalIndex:
    """In-memory metadata and initial-frame features for one RoboDojo dataset."""

    def __init__(
        self,
        dataset_root: str | Path,
        episode_ids: np.ndarray,
        prompts: list[str],
        lengths: np.ndarray,
        visual_features: np.ndarray,
        ego_key: str = DEFAULT_EGO_KEY,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.episode_ids = np.asarray(episode_ids, dtype=np.int64)
        self.prompts = list(prompts)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.visual_features = np.asarray(visual_features, dtype=np.float32)
        self.ego_key = str(ego_key)
        if not (len(self.episode_ids) == len(self.prompts) == len(self.lengths) == len(self.visual_features)):
            raise ValueError("Retrieval index arrays have inconsistent lengths")

    @staticmethod
    def video_path_for(dataset_root: Path, episode_id: int, video_key: str = DEFAULT_EGO_KEY) -> Path:
        return (
            dataset_root
            / "videos"
            / f"chunk-{episode_id // 1000:03d}"
            / video_key
            / f"episode_{episode_id:06d}.mp4"
        )

    @classmethod
    def build(
        cls,
        dataset_root: str | Path,
        *,
        ego_key: str = DEFAULT_EGO_KEY,
        max_episodes: int | None = None,
        episode_filter: Iterable[int] | None = None,
    ) -> "RoboDojoRetrievalIndex":
        root = Path(dataset_root)
        metadata_path = root / "meta" / "episodes.jsonl"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Missing RoboDojo metadata: {metadata_path}")
        allowed = None if episode_filter is None else {int(value) for value in episode_filter}
        rows = []
        with metadata_path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                episode_id = int(row["episode_index"])
                if allowed is not None and episode_id not in allowed:
                    continue
                tasks = row.get("tasks") or ["Perform the task."]
                video_path = cls.video_path_for(root, episode_id, ego_key)
                if not video_path.is_file():
                    continue
                feature = visual_feature(read_video_frame(video_path))
                rows.append((episode_id, str(tasks[0]), int(row["length"]), feature))
                if max_episodes is not None and len(rows) >= int(max_episodes):
                    break
        if not rows:
            raise ValueError(f"No readable ego videos found under {root}")
        episode_ids, prompts, lengths, features = zip(*rows, strict=True)
        return cls(root, np.asarray(episode_ids), list(prompts), np.asarray(lengths), np.stack(features), ego_key)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            dataset_root=str(self.dataset_root),
            episode_ids=self.episode_ids,
            prompts=np.asarray(self.prompts),
            lengths=self.lengths,
            visual_features=self.visual_features,
            ego_key=self.ego_key,
        )
        return path

    @classmethod
    def load(cls, path: str | Path, dataset_root: str | Path | None = None) -> "RoboDojoRetrievalIndex":
        with np.load(path, allow_pickle=False) as data:
            stored_root = str(data["dataset_root"].item())
            return cls(
                dataset_root or stored_root,
                data["episode_ids"],
                data["prompts"].tolist(),
                data["lengths"],
                data["visual_features"],
                str(data["ego_key"].item()),
            )

    def retrieve(
        self,
        prompt: str,
        initial_ego: Image.Image | np.ndarray,
        *,
        exclude_episode_id: int | None = None,
        top_k: int = 5,
        text_weight: float = 0.65,
    ) -> list[RetrievalResult]:
        """Retrieve from an arbitrary prompt and initial ego observation."""
        return self.retrieve_feature(
            prompt,
            visual_feature(initial_ego),
            exclude_episode_id=exclude_episode_id,
            top_k=top_k,
            text_weight=text_weight,
        )

    def retrieve_episode(
        self,
        episode_id: int,
        *,
        top_k: int = 5,
        text_weight: float = 0.65,
    ) -> list[RetrievalResult]:
        """Retrieve once from an episode's task-start observation.

        Both the prompt and visual descriptor come from the immutable index,
        so every segment sampled from one episode receives the same retrieved
        demonstration.  This mirrors deployment, where retrieval is performed
        once at task start and then kept fixed.
        """
        matches = np.flatnonzero(self.episode_ids == int(episode_id))
        if len(matches) != 1:
            raise KeyError(f"Expected one index row for episode {episode_id}, found {len(matches)}")
        index = int(matches[0])
        return self.retrieve_feature(
            self.prompts[index],
            self.visual_features[index],
            exclude_episode_id=int(episode_id),
            top_k=top_k,
            text_weight=text_weight,
        )

    def retrieve_feature(
        self,
        prompt: str,
        initial_ego_feature: np.ndarray,
        *,
        exclude_episode_id: int | None = None,
        top_k: int = 5,
        text_weight: float = 0.65,
    ) -> list[RetrievalResult]:
        """Retrieve from a precomputed initial-ego descriptor."""
        if not 0.0 <= text_weight <= 1.0:
            raise ValueError(f"text_weight must be in [0,1], got {text_weight}")
        query_feature = _normalize(np.asarray(initial_ego_feature, dtype=np.float32))
        if query_feature.shape != self.visual_features.shape[1:]:
            raise ValueError(
                f"Expected visual feature shape {self.visual_features.shape[1:]}, got {query_feature.shape}"
            )
        scene_scores = np.clip(self.visual_features @ query_feature, -1.0, 1.0)
        scene_scores = (scene_scores + 1.0) / 2.0
        text_scores = np.asarray([text_similarity(prompt, candidate) for candidate in self.prompts])
        combined = text_weight * text_scores + (1.0 - text_weight) * scene_scores
        if exclude_episode_id is not None:
            combined[self.episode_ids == int(exclude_episode_id)] = -math.inf
        ranking = np.argsort(-combined)[: max(1, int(top_k))]
        return [
            RetrievalResult(
                episode_id=int(self.episode_ids[index]),
                prompt=self.prompts[index],
                length=int(self.lengths[index]),
                text_score=float(text_scores[index]),
                scene_score=float(scene_scores[index]),
                combined_score=float(combined[index]),
                video_path=str(self.video_path_for(self.dataset_root, int(self.episode_ids[index]), self.ego_key)),
            )
            for index in ranking
        ]
