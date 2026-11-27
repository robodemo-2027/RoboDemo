# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by starVLA community in 2026.
# Modification: Add a strict manifest for causally attributed success--failure pairs.

"""Validated metadata index for minimal success--failure trajectory pairs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from demottt._vendor.starvla.retrieval.robodojo_index import RoboDojoRetrievalIndex, text_similarity, visual_feature


FAILURE_TYPES = {
    "task_failure",
    "stalled",
    "kinematic_infeasibility",
    "safety_violation",
}


def normalized_prompt(value: str) -> str:
    return " ".join(str(value).casefold().split()).rstrip(" .!?")


@dataclass(frozen=True)
class ConstraintPairRecord:
    """One temporally aligned and outcome-verified local boundary."""

    pair_id: str
    task_prompt: str
    query_episode_id: int
    query_frame_index: int
    success_episode_id: int
    success_frame_index: int
    failure_episode_id: int
    failure_frame_index: int
    failure_type: str
    confidence: float
    alignment_score: float
    causal_score: float
    object_id: str
    verified: bool

    @property
    def evidence_weight(self) -> float:
        return self.confidence * self.alignment_score * self.causal_score

    @classmethod
    def from_dict(cls, row: dict) -> "ConstraintPairRecord":
        required = {
            "pair_id",
            "task_prompt",
            "query_episode_id",
            "query_frame_index",
            "success_episode_id",
            "success_frame_index",
            "failure_episode_id",
            "failure_frame_index",
            "failure_type",
            "confidence",
            "alignment_score",
            "causal_score",
            "object_id",
            "verified",
        }
        missing = sorted(required - row.keys())
        if missing:
            raise ValueError(f"Constraint pair is missing required fields: {missing}")
        failure_type = str(row["failure_type"])
        if failure_type not in FAILURE_TYPES:
            raise ValueError(f"Unknown failure_type {failure_type!r}")
        scores = {
            name: float(row[name])
            for name in ("confidence", "alignment_score", "causal_score")
        }
        invalid = {name: value for name, value in scores.items() if not 0.0 <= value <= 1.0}
        if invalid:
            raise ValueError(f"Constraint pair scores must be in [0,1], got {invalid}")
        if not bool(row["verified"]):
            raise ValueError("Offline constraint-pair manifests may contain only verified outcomes")
        if not str(row["object_id"]).strip():
            raise ValueError("Constraint pair object_id must be non-empty")
        if not normalized_prompt(str(row["task_prompt"])):
            raise ValueError("Constraint pair task_prompt must be non-empty")
        record = cls(
            pair_id=str(row["pair_id"]),
            task_prompt=str(row["task_prompt"]),
            query_episode_id=int(row["query_episode_id"]),
            query_frame_index=int(row["query_frame_index"]),
            success_episode_id=int(row["success_episode_id"]),
            success_frame_index=int(row["success_frame_index"]),
            failure_episode_id=int(row["failure_episode_id"]),
            failure_frame_index=int(row["failure_frame_index"]),
            failure_type=failure_type,
            confidence=scores["confidence"],
            alignment_score=scores["alignment_score"],
            causal_score=scores["causal_score"],
            object_id=str(row["object_id"]),
            verified=True,
        )
        if record.success_episode_id == record.failure_episode_id:
            raise ValueError(f"Pair {record.pair_id!r} uses the same success and failure episode")
        return record


class ConstraintPairIndex:
    """Task-indexed pair collection with deterministic sample assignment."""

    def __init__(
        self,
        records: list[ConstraintPairRecord],
        *,
        minimum_alignment: float = 0.0,
        minimum_causal_score: float = 0.0,
    ) -> None:
        if not 0.0 <= minimum_alignment <= 1.0:
            raise ValueError("minimum_alignment must be in [0,1]")
        if not 0.0 <= minimum_causal_score <= 1.0:
            raise ValueError("minimum_causal_score must be in [0,1]")
        pair_ids = [record.pair_id for record in records]
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError("Constraint pair_id values must be unique")
        self.records = [
            record
            for record in records
            if record.alignment_score >= minimum_alignment
            and record.causal_score >= minimum_causal_score
        ]
        if not self.records:
            raise ValueError("No constraint pairs remain after confidence filtering")
        self.by_task: dict[str, list[ConstraintPairRecord]] = {}
        for record in self.records:
            self.by_task.setdefault(normalized_prompt(record.task_prompt), []).append(record)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        minimum_alignment: float = 0.0,
        minimum_causal_score: float = 0.0,
    ) -> "ConstraintPairIndex":
        manifest_path = Path(path)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing constraint-pair manifest: {manifest_path}")
        records = []
        with manifest_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Constraint pair line {line_number} must be a JSON object")
                records.append(ConstraintPairRecord.from_dict(row))
        if not records:
            raise ValueError(f"Constraint-pair manifest is empty: {manifest_path}")
        return cls(
            records,
            minimum_alignment=minimum_alignment,
            minimum_causal_score=minimum_causal_score,
        )

    @property
    def referenced_episode_ids(self) -> set[int]:
        return {
            episode_id
            for record in self.records
            for episode_id in (
                record.query_episode_id,
                record.success_episode_id,
                record.failure_episode_id,
            )
        }

    @property
    def failure_episode_ids(self) -> set[int]:
        return {record.failure_episode_id for record in self.records}

    def select(self, task_prompt: str, sample_index: int) -> ConstraintPairRecord:
        task = normalized_prompt(task_prompt)
        candidates = self.by_task.get(task)
        if not candidates:
            raise KeyError(f"No verified constraint pair is available for task {task_prompt!r}")
        return candidates[int(sample_index) % len(candidates)]


@dataclass(frozen=True)
class ConstraintPairRetrievalResult:
    record: ConstraintPairRecord
    text_score: float
    scene_score: float
    combined_score: float


class ConstraintPairRetriever:
    """Retrieve verified pairs by task identity and initial-scene similarity."""

    def __init__(
        self,
        pair_index: ConstraintPairIndex,
        scene_index: RoboDojoRetrievalIndex,
    ) -> None:
        self.pair_index = pair_index
        self.scene_index = scene_index
        self.scene_row_by_episode = {}
        for row, episode_id in enumerate(scene_index.episode_ids):
            episode_id = int(episode_id)
            if episode_id in self.scene_row_by_episode:
                raise ValueError(f"Scene index contains duplicate episode {episode_id}")
            self.scene_row_by_episode[episode_id] = row
        missing = {
            record.success_episode_id
            for record in pair_index.records
            if record.success_episode_id not in self.scene_row_by_episode
        }
        if missing:
            raise ValueError(
                "Constraint-pair success episodes are absent from the success-only scene index: "
                f"{sorted(missing)}"
            )

    def retrieve(
        self,
        prompt: str,
        initial_ego: Image.Image | np.ndarray,
        *,
        top_k: int = 1,
        text_weight: float = 0.65,
        require_exact_task: bool = True,
    ) -> list[ConstraintPairRetrievalResult]:
        return self.retrieve_feature(
            prompt,
            visual_feature(initial_ego),
            top_k=top_k,
            text_weight=text_weight,
            require_exact_task=require_exact_task,
        )

    def retrieve_feature(
        self,
        prompt: str,
        initial_ego_feature: np.ndarray,
        *,
        top_k: int = 1,
        text_weight: float = 0.65,
        require_exact_task: bool = True,
    ) -> list[ConstraintPairRetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not 0.0 <= text_weight <= 1.0:
            raise ValueError("text_weight must be in [0,1]")
        query = np.asarray(initial_ego_feature, dtype=np.float32)
        query = query / max(float(np.linalg.norm(query)), 1e-8)
        if query.shape != self.scene_index.visual_features.shape[1:]:
            raise ValueError(
                f"Expected initial feature shape {self.scene_index.visual_features.shape[1:]}, got {query.shape}"
            )
        exact_prompt = normalized_prompt(prompt)
        results = []
        for record in self.pair_index.records:
            text_score = text_similarity(prompt, record.task_prompt)
            if require_exact_task and normalized_prompt(record.task_prompt) != exact_prompt:
                continue
            # The retrieval index is intentionally success-only.  The failed
            # pre-action query is still used to train the boundary, while its
            # paired successful episode supplies a non-leaking scene proxy for
            # pre-execution retrieval.
            row = self.scene_row_by_episode[record.success_episode_id]
            scene_score = float(np.clip(self.scene_index.visual_features[row] @ query, -1.0, 1.0))
            scene_score = (scene_score + 1.0) / 2.0
            combined = text_weight * text_score + (1.0 - text_weight) * scene_score
            results.append(
                ConstraintPairRetrievalResult(
                    record=record,
                    text_score=float(text_score),
                    scene_score=scene_score,
                    combined_score=float(combined),
                )
            )
        if not results:
            raise KeyError(f"No constraint pair matches task {prompt!r}")
        results.sort(key=lambda item: (-item.combined_score, item.record.pair_id))
        return results[: min(int(top_k), len(results))]
