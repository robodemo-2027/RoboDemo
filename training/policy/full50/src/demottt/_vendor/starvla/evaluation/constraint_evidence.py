# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by starVLA community in 2026.
# Modification: Load auditable deployment evidence for ConstraintTTT prewrites.

"""Read-only deployment bundle for verified success--failure pairs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image

from demottt._vendor.starvla.retrieval.constraint_pair_index import normalized_prompt
from demottt._vendor.starvla.retrieval.robodojo_index import visual_feature


LEGACY_SCHEMA = "constraint_ttt.deployment_evidence.v1"
SCHEMA = "constraint_ttt.deployment_evidence.v2"


def _resolve_file(root: Path, value: Any, name: str) -> Path:
    relative = Path(str(value))
    if relative.is_absolute():
        raise ValueError(f"{name} must be relative to the evidence bundle")
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"{name} escapes the evidence bundle: {relative}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}: {path}")
    return path


def _load_array(root: Path, value: Any, name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    path = _resolve_file(root, value, name)
    array = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if array.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {array.shape} in {path}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values: {path}")
    return array


def _load_step(root: Path, value: Any, name: str) -> dict[str, Any]:
    metadata_path = _resolve_file(root, value, name)
    row = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(row, Mapping):
        raise ValueError(f"{name} must contain one JSON object: {metadata_path}")
    image_values = row.get("images")
    if not isinstance(image_values, list) or len(image_values) != 3:
        raise ValueError(f"{name}.images must list exactly three camera files")
    images = []
    for index, image_value in enumerate(image_values):
        image_path = _resolve_file(root, image_value, f"{name}.images[{index}]")
        with Image.open(image_path) as image:
            images.append(np.asarray(image.convert("RGB")).copy())
    state = _load_array(root, row.get("state"), f"{name}.state", (1, 60))
    action_path = _resolve_file(root, row.get("action"), f"{name}.action")
    action = np.load(action_path, allow_pickle=False).astype(np.float32, copy=False)
    if action.ndim != 2 or action.shape[0] <= 0 or action.shape[1] != 60:
        raise ValueError(f"{name}.action must be [H,60], got {action.shape} in {action_path}")
    if not np.isfinite(action).all():
        raise ValueError(f"{name}.action contains non-finite values: {action_path}")
    action_mask_value = row.get("action_mask")
    if action_mask_value is None:
        action_mask = np.zeros_like(action, dtype=np.int32)
        action_mask[:, 0:7] = 1
        action_mask[:, 8:15] = 1
    else:
        mask_path = _resolve_file(root, action_mask_value, f"{name}.action_mask")
        action_mask = np.load(mask_path, allow_pickle=False)
        if action_mask.shape != action.shape:
            raise ValueError(
                f"{name}.action_mask must match action {action.shape}, got {action_mask.shape} in {mask_path}"
            )
        action_mask = action_mask.astype(np.int32, copy=False)
    language = str(row.get("lang", "")).strip()
    if not language:
        raise ValueError(f"{name}.lang must be non-empty")
    return {
        "image": images,
        "lang": language,
        "state": state,
        "action": action,
        "action_mask": action_mask,
        "frame_index": int(row.get("frame_index", 0)),
        "episode_length": int(row.get("episode_length", 1)),
        "context_fps": float(row.get("context_fps", 25.0)),
        "trajectory_delta_to_next": int(row.get("trajectory_delta_to_next", 1)),
    }


@dataclass(frozen=True)
class ConstraintDeploymentPair:
    """One self-contained, deployment-ready minimal pair."""

    pair_id: str
    task_prompt: str
    success_episode_id: int | str
    failure_episode_id: int | str
    success_frame_index: int
    failure_frame_index: int
    failure_type: str
    object_id: str
    confidence: float
    alignment_score: float
    causal_score: float
    context_distance: float
    action_distance: float
    effect_distance: float
    scene_feature: np.ndarray
    query: dict[str, Any]
    success_action: np.ndarray
    failure_action: np.ndarray
    demonstration: list[dict[str, Any]]

    def policy_payload(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "query": self.query,
            "success_action": self.success_action,
            "failure_action": self.failure_action,
            "confidence": self.confidence,
            "alignment_score": self.alignment_score,
            "causal_score": self.causal_score,
            "failure_type": self.failure_type,
            "object_id": self.object_id,
            "verified": True,
        }


class ConstraintDeploymentEvidence:
    """Select a verified pair and success demonstration from an immutable bundle."""

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Missing ConstraintTTT deployment manifest: {self.manifest_path}")
        self.root = self.manifest_path.parent
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, Mapping) or manifest.get("schema") not in {SCHEMA, LEGACY_SCHEMA}:
            raise ValueError(
                f"Expected deployment evidence schema {SCHEMA!r} or {LEGACY_SCHEMA!r}: "
                f"{self.manifest_path}"
            )
        self.schema = str(manifest["schema"])
        self.synthetic_contract_fixture = bool(manifest.get("synthetic_contract_fixture", False))
        rows = manifest.get("pairs")
        if not isinstance(rows, list) or not rows:
            raise ValueError("ConstraintTTT deployment evidence must contain a non-empty pairs list")
        self.pairs = [self._load_pair(row, index) for index, row in enumerate(rows)]
        pair_ids = [pair.pair_id for pair in self.pairs]
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError("ConstraintTTT deployment evidence contains duplicate pair_id values")
        source_boundaries = [
            (pair.failure_episode_id, pair.failure_frame_index) for pair in self.pairs
        ]
        if len(source_boundaries) != len(set(source_boundaries)):
            raise ValueError("ConstraintTTT evidence reuses one failed transition in multiple pairs")
        self._pairs_by_task: dict[str, list[ConstraintDeploymentPair]] = {}
        self._boundary_directions: dict[str, np.ndarray] = {}
        for pair in self.pairs:
            self._pairs_by_task.setdefault(normalized_prompt(pair.task_prompt), []).append(pair)
            direction = (pair.success_action - pair.failure_action).reshape(-1).astype(np.float64)
            self._boundary_directions[pair.pair_id] = direction / float(
                np.linalg.norm(direction)
            )

    def _load_pair(self, row: Any, index: int) -> ConstraintDeploymentPair:
        if not isinstance(row, Mapping):
            raise ValueError(f"pairs[{index}] must be a JSON object")
        if not bool(row.get("verified", False)):
            raise ValueError(f"pairs[{index}] is not outcome-verified")
        confidence = float(row.get("confidence", -1.0))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"pairs[{index}].confidence must be in [0,1]")
        pair_id = str(row.get("pair_id", "")).strip()
        task_prompt = str(row.get("task_prompt", "")).strip()
        object_id = str(row.get("object_id", "")).strip()
        if not pair_id or not normalized_prompt(task_prompt) or not object_id:
            raise ValueError(f"pairs[{index}] requires pair_id, task_prompt, and object_id")
        failure_type = str(row.get("failure_type", ""))
        if failure_type not in {"task_failure", "stalled", "safety_violation"}:
            raise ValueError(f"pairs[{index}] has unsupported failure_type {failure_type!r}")
        if self.schema == SCHEMA:
            required_provenance = {
                "success_episode_id",
                "failure_episode_id",
                "success_frame_index",
                "failure_frame_index",
                "alignment_score",
                "causal_score",
                "context_distance",
                "action_distance",
                "effect_distance",
            }
            missing = sorted(required_provenance - row.keys())
            if missing:
                raise ValueError(f"pairs[{index}] is missing v2 provenance fields: {missing}")
        alignment_score = float(row.get("alignment_score", confidence))
        causal_score = float(row.get("causal_score", confidence))
        for name, value in (
            ("alignment_score", alignment_score),
            ("causal_score", causal_score),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"pairs[{index}].{name} must be in [0,1], got {value}")
        distances = {
            name: float(row.get(name, 0.0))
            for name in ("context_distance", "action_distance", "effect_distance")
        }
        invalid_distances = {
            name: value for name, value in distances.items() if not np.isfinite(value) or value < 0.0
        }
        if invalid_distances:
            raise ValueError(f"pairs[{index}] has invalid non-negative distances: {invalid_distances}")
        scene_path = _resolve_file(self.root, row.get("scene_feature"), f"pairs[{index}].scene_feature")
        scene_feature = np.load(scene_path, allow_pickle=False).astype(np.float32, copy=False).reshape(-1)
        if scene_feature.size == 0 or not np.isfinite(scene_feature).all():
            raise ValueError(f"pairs[{index}].scene_feature must be a finite non-empty vector")
        scene_norm = float(np.linalg.norm(scene_feature))
        if scene_norm <= 1e-8:
            raise ValueError(f"pairs[{index}].scene_feature must have non-zero norm")
        scene_feature = scene_feature / scene_norm
        query = _load_step(self.root, row.get("query"), f"pairs[{index}].query")
        success_path = _resolve_file(self.root, row.get("success_action"), f"pairs[{index}].success_action")
        failure_path = _resolve_file(self.root, row.get("failure_action"), f"pairs[{index}].failure_action")
        success_action = np.load(success_path, allow_pickle=False).astype(np.float32, copy=False)
        failure_action = np.load(failure_path, allow_pickle=False).astype(np.float32, copy=False)
        if success_action.ndim != 2 or success_action.shape[1] != 60 or success_action.shape[0] <= 0:
            raise ValueError(f"pairs[{index}].success_action must be [H,60], got {success_action.shape}")
        if failure_action.shape != success_action.shape:
            raise ValueError(
                f"pairs[{index}] success/failure actions differ: {success_action.shape} vs {failure_action.shape}"
            )
        if not np.isfinite(success_action).all() or not np.isfinite(failure_action).all():
            raise ValueError(f"pairs[{index}] contains non-finite action values")
        if float(np.linalg.norm(success_action - failure_action)) <= 1e-8:
            raise ValueError(
                f"pairs[{index}] success/failure actions must define a non-zero boundary"
            )
        demonstration_rows = row.get("demonstration")
        if not isinstance(demonstration_rows, list) or not demonstration_rows:
            raise ValueError(f"pairs[{index}].demonstration must be a non-empty list")
        demonstration = [
            _load_step(self.root, value, f"pairs[{index}].demonstration[{step_index}]")
            for step_index, value in enumerate(demonstration_rows)
        ]
        if any(normalized_prompt(step["lang"]) != normalized_prompt(task_prompt) for step in demonstration):
            raise ValueError(f"pairs[{index}] demonstration task does not match task_prompt")
        if normalized_prompt(query["lang"]) != normalized_prompt(task_prompt):
            raise ValueError(f"pairs[{index}] query task does not match task_prompt")
        frame_indices = [step["frame_index"] for step in demonstration]
        if any(current <= previous for previous, current in zip(frame_indices, frame_indices[1:])):
            raise ValueError(f"pairs[{index}] demonstration frame indices must increase strictly")
        return ConstraintDeploymentPair(
            pair_id=pair_id,
            task_prompt=task_prompt,
            success_episode_id=row["success_episode_id"],
            failure_episode_id=row.get("failure_episode_id", f"legacy-failure-{index}"),
            success_frame_index=int(row.get("success_frame_index", 0)),
            failure_frame_index=int(row.get("failure_frame_index", query["frame_index"])),
            failure_type=failure_type,
            object_id=object_id,
            confidence=confidence,
            alignment_score=alignment_score,
            causal_score=causal_score,
            context_distance=distances["context_distance"],
            action_distance=distances["action_distance"],
            effect_distance=distances["effect_distance"],
            scene_feature=scene_feature,
            query=query,
            success_action=success_action,
            failure_action=failure_action,
            demonstration=demonstration,
        )

    def audit(self) -> dict[str, Any]:
        tasks: dict[str, int] = {}
        failure_types: dict[str, int] = {}
        for pair in self.pairs:
            task = normalized_prompt(pair.task_prompt)
            tasks[task] = tasks.get(task, 0) + 1
            failure_types[pair.failure_type] = failure_types.get(pair.failure_type, 0) + 1
        return {
            "schema": self.schema,
            "pair_count": len(self.pairs),
            "task_count": len(tasks),
            "tasks": dict(sorted(tasks.items())),
            "failure_types": dict(sorted(failure_types.items())),
            "minimum_confidence": min(pair.confidence for pair in self.pairs),
            "minimum_alignment": min(pair.alignment_score for pair in self.pairs),
            "minimum_causal_score": min(pair.causal_score for pair in self.pairs),
            "mean_action_distance": float(np.mean([pair.action_distance for pair in self.pairs])),
            "mean_effect_distance": float(np.mean([pair.effect_distance for pair in self.pairs])),
        }

    def select(self, task_prompt: str, initial_ego: Any) -> ConstraintDeploymentPair:
        return self.select_feature(task_prompt, visual_feature(initial_ego))

    def select_set(
        self,
        task_prompt: str,
        initial_ego: Any,
        *,
        top_k: int,
        ambiguity_margin: float,
        minimum_boundary_distance: float = 0.0,
    ) -> list[ConstraintDeploymentPair]:
        return self.select_feature_set(
            task_prompt,
            visual_feature(initial_ego),
            top_k=top_k,
            ambiguity_margin=ambiguity_margin,
            minimum_boundary_distance=minimum_boundary_distance,
        )

    def select_feature(
        self,
        task_prompt: str,
        initial_ego_feature: np.ndarray,
    ) -> ConstraintDeploymentPair:
        return self.select_feature_set(
            task_prompt,
            initial_ego_feature,
            top_k=1,
            ambiguity_margin=0.0,
        )[0]

    def select_feature_set(
        self,
        task_prompt: str,
        initial_ego_feature: np.ndarray,
        *,
        top_k: int,
        ambiguity_margin: float,
        minimum_boundary_distance: float = 0.0,
    ) -> list[ConstraintDeploymentPair]:
        """Select a scene-compatible, action-diverse set of local boundaries.

        The nearest pair is always retained. Additional pairs are considered
        only when their scene score is within ``ambiguity_margin`` of the best
        score, then greedily chosen to maximize the minimum cosine distance
        between success-minus-failure action directions. This avoids treating
        numerically tiny same-layout scene-score differences as certain while
        keeping dissimilar scenes out of the prewrite set.
        """

        if isinstance(top_k, bool) or int(top_k) != top_k or int(top_k) <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
        top_k = int(top_k)
        ambiguity_margin = float(ambiguity_margin)
        if not np.isfinite(ambiguity_margin) or ambiguity_margin < 0.0:
            raise ValueError(
                f"ambiguity_margin must be finite and non-negative, got {ambiguity_margin!r}"
            )
        minimum_boundary_distance = float(minimum_boundary_distance)
        if not np.isfinite(minimum_boundary_distance) or not 0.0 <= minimum_boundary_distance <= 2.0:
            raise ValueError(
                "minimum_boundary_distance must be finite and in [0,2], got "
                f"{minimum_boundary_distance!r}"
            )
        task = normalized_prompt(task_prompt)
        candidates = self._pairs_by_task.get(task, [])
        if not candidates:
            raise KeyError(f"No verified deployment pair matches task {task_prompt!r}")
        query_feature = np.asarray(initial_ego_feature, dtype=np.float32).reshape(-1)
        if query_feature.size == 0 or not np.isfinite(query_feature).all():
            raise ValueError("initial_ego_feature must be a finite non-empty vector")
        query_norm = float(np.linalg.norm(query_feature))
        if query_norm <= 1e-8:
            raise ValueError("initial_ego_feature must have non-zero norm")
        query_feature = query_feature / query_norm
        dimensions = {pair.scene_feature.shape for pair in candidates}
        if dimensions != {query_feature.shape}:
            raise ValueError(
                f"Scene feature shape {query_feature.shape} does not match evidence dimensions {sorted(dimensions)}"
            )
        scores = [float(pair.scene_feature @ query_feature) for pair in candidates]
        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda item: (-item[1], item[0].pair_id),
        )
        selected = [ranked[0][0]]
        if top_k == 1:
            return selected
        best_score = ranked[0][1]
        pool = [
            pair
            for pair, score in ranked[1:]
            if best_score - score <= ambiguity_margin
        ]

        scene_scores = {pair.pair_id: score for pair, score in ranked}
        while pool and len(selected) < top_k:
            ranked_pool = sorted(
                (
                    (
                        min(
                            1.0
                            - float(
                                self._boundary_directions[pair.pair_id]
                                @ self._boundary_directions[current.pair_id]
                            )
                            for current in selected
                        ),
                        scene_scores[pair.pair_id],
                        pair,
                    )
                    for pair in pool
                ),
                key=lambda item: (-item[0], -item[1], item[2].pair_id),
            )
            diversity, _, choice = ranked_pool[0]
            if diversity < minimum_boundary_distance:
                break
            selected.append(choice)
            pool.remove(choice)
        return selected
