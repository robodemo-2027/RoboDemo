# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by starVLA community in 2026.
# Modification: Segment-level RoboDojo trajectories with retrieved demonstrations.

"""MotionTTT dataloader: contiguous target segments plus retrieved ego episodes."""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from demottt.data.images import to_pil_preserve
from demottt._vendor.starvla.dataloader.lerobot_datasets import get_vla_dataset
from demottt._vendor.starvla.dataloader.backbone_robodojo_strict import (
    ACTION_LENGTH,
    DEFAULT_TRAJECTORY_STRIDE,
    EEF_REFRAME_ROBODOJO,
    STATISTICS_MODE_LEGACY,
    BACKBONEStrictRoboDojoDataset,
    collate_examples,
)
from demottt._vendor.starvla.retrieval import RoboDojoRetrievalIndex
from demottt._vendor.starvla.retrieval.constraint_pair_index import ConstraintPairIndex, normalized_prompt
from demottt._vendor.starvla.evaluation.constraint_evidence import ConstraintDeploymentEvidence


@dataclass
class MotionTTTWorkerEgoBatch:
    """CPU-resident packed inputs transferred one chunk at a time by the policy."""

    group_names: list[str]
    group_lengths: list[int]
    chunk_sizes: list[int]
    batches: list[dict[str, Any]]
    main_batch: dict[str, Any] | None = None
    main_selected_indices: list[int] | None = None

    def pin_memory(self):
        return MotionTTTWorkerEgoBatch(
            group_names=self.group_names,
            group_lengths=self.group_lengths,
            chunk_sizes=self.chunk_sizes,
            batches=[
                {
                    key: value.pin_memory() if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
                for batch in self.batches
            ],
            main_batch=(
                {
                    key: value.pin_memory() if torch.is_tensor(value) else value
                    for key, value in self.main_batch.items()
                }
                if self.main_batch is not None
                else None
            ),
            main_selected_indices=self.main_selected_indices,
        )


class MotionTTTWorkerEgoCollator:
    """Prepare deterministic Qwen inputs inside DataLoader workers.

    The VLM forward passes still run in the training process. Moving PIL
    conversion, image patchification, tokenization, and position-id
    construction for both the auxiliary ego stream and the main three-view
    action stream here overlaps deterministic CPU work with the preceding GPU
    step without changing model inputs or targets.
    """

    def __init__(
        self,
        processor_path: str,
        max_length: int,
        chunk_size: int,
        *,
        prepare_auxiliary: bool = True,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("MotionTTT worker ego chunk_size must be positive")
        self.processor_path = str(processor_path)
        self.max_length = int(max_length)
        self.chunk_size = int(chunk_size)
        self.prepare_auxiliary = bool(prepare_auxiliary)
        self._packed_collator = None

    def _collator(self):
        if self._packed_collator is None:
            from demottt._vendor.starvla.model.framework.BackbonePolicy import _BackbonePackedCollator

            self._packed_collator = _BackbonePackedCollator(self.processor_path, self.max_length)
        return self._packed_collator

    @staticmethod
    def _annotate_valid_action_steps(steps: list[dict[str, Any]]) -> None:
        """Cache action-mask lengths before Accelerate moves examples to CUDA."""

        for step in steps:
            mask_value = step.get("action_mask")
            if mask_value is None:
                step["valid_action_steps"] = int(np.asarray(step["action"]).shape[0])
                continue
            mask = mask_value if torch.is_tensor(mask_value) else torch.as_tensor(np.asarray(mask_value))
            step["valid_action_steps"] = max(1, int(mask.any(dim=-1).long().sum().item()))

    @staticmethod
    def _messages(step: dict[str, Any]) -> list[dict[str, Any]]:
        from demottt._vendor.starvla.model.framework.BackbonePolicy import _resize_backbone_image

        ego = _resize_backbone_image(to_pil_preserve(step["image"][0]))
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "# Ego View\n"},
                    {"type": "image", "image": ego},
                    {
                        "type": "text",
                        "text": f"\nEncode robot context for the task:\n{step['lang']} /no_cot",
                    },
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
        ]

    @staticmethod
    def _first_contiguous_token_segment(input_ids: torch.Tensor, token_id: int) -> tuple[int, int]:
        """Return the first contiguous token run using CPU-side packed ids."""

        if input_ids.ndim != 1:
            raise ValueError(f"Expected one-dimensional token ids, got {tuple(input_ids.shape)}")
        positions = torch.nonzero(input_ids == int(token_id), as_tuple=False).flatten()
        if positions.numel() == 0:
            raise ValueError(f"Packed prompt does not contain token id {int(token_id)}")
        first = int(positions[0])
        gaps = torch.nonzero(positions[1:] != positions[:-1] + 1, as_tuple=False).flatten()
        last = int(positions[int(gaps[0])]) + 1 if gaps.numel() else int(positions[-1]) + 1
        return first, last

    def _pack_chunk(self, steps: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        from demottt._vendor.starvla.model.framework.BackbonePolicy import IMAGE_ID, IM_START_ID

        collator = self._collator()
        processed = collator.processor.apply_chat_template(
            [self._messages(step) for step in steps],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={
                "do_sample_frames": False,
                "do_resize": False,
                "padding": True,
            },
        )
        attention_mask = processed.pop("attention_mask").bool()
        if attention_mask.ndim != 2 or attention_mask.shape[0] != len(steps):
            raise RuntimeError(
                "Worker ego processor returned an invalid attention mask: "
                f"{tuple(attention_mask.shape)}"
            )
        image_grid_thw = processed.get("image_grid_thw")
        if image_grid_thw is None or image_grid_thw.shape[0] != len(steps):
            raise RuntimeError("Worker ego processor must return exactly one image grid per frame")
        input_ids = [
            processed["input_ids"][index][attention_mask[index]].view(1, -1)
            for index in range(len(steps))
        ]
        lengths = [value.shape[1] for value in input_ids]
        if sum(lengths) > self.max_length:
            raise ValueError(
                "Worker ego context batch exceeded framework.backbone.max_length: "
                f"tokens={sum(lengths)}, max_length={self.max_length}"
            )
        position_ids = [
            collator._position_ids(
                {
                    "input_ids": input_ids[index],
                    "image_grid_thw": image_grid_thw[index : index + 1],
                }
            )
            for index in range(len(steps))
        ]
        condition_ends = []
        for value in input_ids:
            im_starts = torch.nonzero(value[0] == IM_START_ID, as_tuple=False).flatten()
            if im_starts.numel() == 0:
                raise RuntimeError("backbone worker ego prompt has no assistant message boundary")
            condition_ends.append(int(im_starts[-1]))
        offsets = [0] + list(itertools.accumulate(lengths))
        first_image_segments = []
        for index, value in enumerate(input_ids):
            first, last = self._first_contiguous_token_segment(value[0], IMAGE_ID)
            first_image_segments.append([offsets[index] + first, offsets[index] + last])
        return {
            "input_ids": torch.cat(input_ids, dim=1),
            "position_ids": torch.cat(position_ids, dim=2),
            "cu_seq_lens_q": torch.tensor(offsets, dtype=torch.int32),
            "cu_seq_lens_k": torch.tensor(offsets, dtype=torch.int32),
            "max_length_q": max(lengths),
            "max_length_k": max(lengths),
            "action_segments": torch.tensor(list(zip(offsets[:-1], offsets[1:])), dtype=torch.long),
            "action_vlm_condition_segments": torch.tensor(
                [
                    [offsets[index], offsets[index] + condition_end]
                    for index, condition_end in enumerate(condition_ends)
                ],
                dtype=torch.long,
            ),
            "context_first_image_segments": torch.tensor(first_image_segments, dtype=torch.long),
            "pixel_values": processed["pixel_values"],
            "image_grid_thw": image_grid_thw,
        }

    @staticmethod
    def _strict_backbone_tensor(value: Any, *, length: int) -> torch.Tensor:
        """Apply the strict identity 60-D backbone mapping without model access."""

        tensor = value.to(dtype=torch.bfloat16) if torch.is_tensor(value) else torch.as_tensor(
            np.asarray(value), dtype=torch.bfloat16
        )
        if tensor.ndim != 2 or tensor.shape[-1] != 60:
            raise ValueError(f"Strict worker backbone input must be [time, 60], got {tuple(tensor.shape)}")
        tensor = tensor[-length:]
        if tensor.shape[0] < length:
            tensor = torch.cat([tensor, tensor[-1:].expand(length - tensor.shape[0], -1)], dim=0)
        return tensor

    @staticmethod
    def _main_messages(step: dict[str, Any], actual_length: int) -> list[dict[str, Any]]:
        """Match StrictBackbonePolicy training prompts exactly."""

        from demottt._vendor.starvla.model.framework.BackbonePolicy import _resize_backbone_image

        images = [_resize_backbone_image(to_pil_preserve(image)) for image in step["image"]]
        if len(images) != 3:
            raise ValueError(f"Strict backbone RoboDojo requires exactly three views, got {len(images)}")
        labels = ("Ego", "Left-Wrist", "Right-Wrist")
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": "The following observations are captured from multiple views.\n# Ego View\n",
            }
        ]
        for index, image in enumerate(images):
            if index:
                content.append({"type": "text", "text": f"\n# {labels[index]} View\n"})
            content.append({"type": "image", "image": image})
        content.append(
            {
                "type": "text",
                "text": f"\nGenerate robot actions for the task:\n{step['lang']} /no_cot",
            }
        )
        action_tokens = "".join(f"<a_{index}>" for index in range(actual_length))
        return [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
            {"role": "user", "content": [{"type": "text", "text": "Robot state: <state>"}]},
            {"role": "assistant", "content": [{"type": "text", "text": action_tokens + "<score>"}]},
        ]

    def _pack_main_training(self, steps: list[dict[str, Any]]) -> tuple[dict[str, Any], list[int]]:
        """Move deterministic three-view training collation into loader workers."""

        samples = []
        for step in steps:
            action = self._strict_backbone_tensor(step["action"], length=ACTION_LENGTH)
            state = self._strict_backbone_tensor(
                step.get("state", np.zeros((1, 60), dtype=np.float32)),
                length=1,
            )
            source_mask = step.get("action_mask")
            mask = (
                torch.ones_like(action, dtype=torch.int32)
                if source_mask is None
                else self._strict_backbone_tensor(source_mask, length=ACTION_LENGTH).ne(0).to(torch.int32)
            )
            actual_length = int(mask.any(dim=-1).long().sum().clamp(min=1, max=ACTION_LENGTH))
            samples.append(
                {
                    "messages": self._main_messages(step, actual_length),
                    "action": action,
                    "action_mask": mask,
                    "state": state,
                    "vlm_action_target": action[:actual_length],
                    "vlm_action_mask": mask[:actual_length],
                    "vlm_action_actual_length": actual_length,
                }
            )
        collator = self._collator()
        batch = collator(samples, training=True)
        selected = list(collator.last_selected_indices)
        if selected != list(range(len(steps))):
            raise ValueError(
                "Worker main backbone batch exceeded framework.backbone.max_length: "
                f"selected={selected}, requested={len(steps)}"
            )
        return batch, selected

    @staticmethod
    def _groups(examples: list[dict[str, Any]]) -> tuple[list[str], list[list[dict[str, Any]]]]:
        lengths = {len(item.get("trajectory", [])) for item in examples}
        if len(lengths) != 1 or next(iter(lengths)) <= 0:
            raise ValueError(f"MotionTTT requires equal non-empty trajectory lengths, got {sorted(lengths)}")
        time = next(iter(lengths))
        demonstrations = [item.get("demonstration") for item in examples]
        if any(not demonstration for demonstration in demonstrations):
            raise ValueError("MotionTTT training requires a retrieved demonstration for every trajectory")
        demo_lengths = {len(demonstration) for demonstration in demonstrations}
        if len(demo_lengths) != 1:
            raise ValueError(f"Retrieved demonstrations must have equal sampled lengths, got {sorted(demo_lengths)}")

        names = ["target", "retrieval"]
        groups = [
            [item["trajectory"][step] for step in range(time) for item in examples],
            [step for demonstration in demonstrations for step in demonstration],
        ]
        negatives = [item.get("negative_demonstration") for item in examples]
        if any(negatives) and not all(negatives):
            raise ValueError("Consistency negatives must be present for every sample or none")
        if all(negatives):
            negative_lengths = {len(demonstration) for demonstration in negatives}
            if negative_lengths != demo_lengths:
                raise ValueError(
                    f"Negative demonstrations must have {next(iter(demo_lengths))} frames, "
                    f"got {sorted(negative_lengths)}"
                )
            names.append("negative")
            groups.append([step for demonstration in negatives for step in demonstration])
        pairs = [item.get("constraint_pair") for item in examples]
        if any(pairs) and not all(pairs):
            raise ValueError("constraint_pair must be present for every sample in a training batch or none")
        if all(pairs):
            names.append("constraint")
            groups.append([pair["query"] for pair in pairs])
        return names, groups

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        examples = collate_examples(batch)
        names, groups = self._groups(examples)
        lengths = [len(group) for group in groups]
        flat_steps = [step for group in groups for step in group]
        self._annotate_valid_action_steps(flat_steps if self.prepare_auxiliary else groups[0])
        main_batch, main_selected_indices = self._pack_main_training(groups[0])
        starts = list(range(0, len(flat_steps), self.chunk_size)) if self.prepare_auxiliary else []
        return {
            "examples": examples,
            "motion_ttt_worker_ego": MotionTTTWorkerEgoBatch(
                group_names=names,
                group_lengths=lengths,
                chunk_sizes=[min(self.chunk_size, len(flat_steps) - start) for start in starts],
                batches=[
                    self._pack_chunk(flat_steps[start : start + self.chunk_size])
                    for start in starts
                ],
                main_batch=main_batch,
                main_selected_indices=main_selected_indices,
            ),
        }


class MotionTTTRoboDojoDataset(Dataset):
    """Use Video-TTT-style fixed segments without truncating their graph."""

    def __init__(
        self,
        frame_dataset: BACKBONEStrictRoboDojoDataset,
        retrieval_index: RoboDojoRetrievalIndex,
        segment_length: int,
        stride: int,
        retrieval_context_frames: int,
        context_fps: float = 25.0,
        task_prompt: str | None = None,
        max_task_episodes: int | None = None,
        include_consistency_negative: bool = False,
        constraint_pair_index: ConstraintPairIndex | None = None,
        constraint_evidence: ConstraintDeploymentEvidence | None = None,
        constraint_training_top_k: int = 1,
        constraint_training_ambiguity_margin: float = 0.0,
        constraint_training_minimum_boundary_distance: float = 0.0,
    ) -> None:
        self.frame_dataset = frame_dataset
        self.retrieval_index = retrieval_index
        self.segment_length = int(segment_length)
        self.stride = int(stride)
        self.retrieval_context_frames = int(retrieval_context_frames)
        self.context_fps = float(context_fps)
        self.include_consistency_negative = bool(include_consistency_negative)
        self.constraint_pair_index = constraint_pair_index
        self.constraint_evidence = constraint_evidence
        frozen_selector = getattr(retrieval_index, "selection_backend", None) == "refreward"
        if frozen_selector and (include_consistency_negative or constraint_pair_index or constraint_evidence):
            raise ValueError("legacy scene-negative/constraint mining is not a RefReward selection path")
        if (
            isinstance(constraint_training_top_k, bool)
            or int(constraint_training_top_k) != constraint_training_top_k
            or int(constraint_training_top_k) <= 0
        ):
            raise ValueError("constraint_training_top_k must be a positive integer")
        self.constraint_training_top_k = int(constraint_training_top_k)
        self.constraint_training_ambiguity_margin = float(
            constraint_training_ambiguity_margin
        )
        self.constraint_training_minimum_boundary_distance = float(
            constraint_training_minimum_boundary_distance
        )
        if (
            not np.isfinite(self.constraint_training_ambiguity_margin)
            or self.constraint_training_ambiguity_margin < 0.0
        ):
            raise ValueError(
                "constraint_training_ambiguity_margin must be finite and non-negative"
            )
        if (
            not np.isfinite(self.constraint_training_minimum_boundary_distance)
            or not 0.0 <= self.constraint_training_minimum_boundary_distance <= 2.0
        ):
            raise ValueError(
                "constraint_training_minimum_boundary_distance must be finite and in [0,2]"
            )
        if self.constraint_pair_index is not None and self.constraint_evidence is not None:
            raise ValueError("Configure either constraint_pair_manifest or constraint_evidence_manifest, not both")
        if self.constraint_pair_index is not None:
            retrieval_episodes = {int(value) for value in self.retrieval_index.episode_ids}
            leaked_failures = retrieval_episodes & self.constraint_pair_index.failure_episode_ids
            if leaked_failures:
                raise ValueError(
                    "The success-demonstration retrieval index contains verified failure episodes: "
                    f"{sorted(leaked_failures)[:16]}"
                )
        if self.segment_length <= 0 or self.stride <= 0 or self.retrieval_context_frames <= 0:
            raise ValueError("MotionTTT segment length, stride, and retrieval frame count must be positive")
        allowed_episodes = set(retrieval_index.query_episode_ids) if frozen_selector else None
        if task_prompt:
            requested_prompt = normalized_prompt(task_prompt)
            matching = [
                int(episode_id)
                for episode_id, prompt in zip(
                    retrieval_index.episode_ids,
                    retrieval_index.prompts,
                    strict=True,
                )
                if normalized_prompt(prompt) == requested_prompt
            ]
            if max_task_episodes is not None:
                matching = matching[: int(max_task_episodes)]
            if not matching:
                raise ValueError(f"No retrieval-index episodes match task_prompt={task_prompt!r}")
            allowed_episodes = set(matching) if allowed_episodes is None else allowed_episodes & set(matching)
        self.steps_by_episode: dict[int, list[int]] = {}
        for episode_id, step in sorted(
            (int(episode), int(step)) for episode, step in frame_dataset.single_dataset.all_steps
        ):
            self.steps_by_episode.setdefault(episode_id, []).append(step)
        if frozen_selector and not set(retrieval_index.query_episode_ids) <= self.steps_by_episode.keys():
            raise ValueError("frozen RefReward query split is missing from the strict dataset")
        self.samples: list[tuple[int, list[int]]] = []
        for episode_id, available in self.steps_by_episode.items():
            if allowed_episodes is not None and episode_id not in allowed_episodes:
                continue
            if self.constraint_pair_index is not None and episode_id in self.constraint_pair_index.failure_episode_ids:
                continue
            available_set = set(available)
            for start in available:
                anchors = [start + offset * self.stride for offset in range(self.segment_length)]
                if all(anchor in available_set for anchor in anchors):
                    self.samples.append((episode_id, anchors))
        if not self.samples:
            raise ValueError("No valid MotionTTT segments were found")
        if self.constraint_pair_index is not None:
            missing_episodes = self.constraint_pair_index.referenced_episode_ids - self.steps_by_episode.keys()
            if missing_episodes:
                raise ValueError(
                    "Constraint-pair manifest references episodes absent from the configured frame dataset: "
                    f"{sorted(missing_episodes)}"
                )
            available_steps = {
                episode_id: set(steps) for episode_id, steps in self.steps_by_episode.items()
            }
            missing_frames = []
            for record in self.constraint_pair_index.records:
                for role, episode_id, frame_index in (
                    ("query", record.query_episode_id, record.query_frame_index),
                    ("success", record.success_episode_id, record.success_frame_index),
                    ("failure", record.failure_episode_id, record.failure_frame_index),
                ):
                    if frame_index not in available_steps[episode_id]:
                        missing_frames.append((record.pair_id, role, episode_id, frame_index))
            if missing_frames:
                raise ValueError(f"Constraint-pair manifest references unavailable frames: {missing_frames[:8]}")
        self._negative_episode_cache: dict[int, int] = {}
        self._retrieval_result_cache: dict[int, Any] = {}
        self._constraint_evidence_set_cache: dict[tuple[int, str], list[Any]] = {}
        self._scene_feature_by_episode = {} if frozen_selector else {
            int(episode_id): retrieval_index.visual_features[row]
            for row, episode_id in enumerate(retrieval_index.episode_ids)
        }
        self.no_augmentation = frame_dataset.Augmentation(
            (False, 1.0), (False, 1.0), (False, 1.0), (False, 0.0)
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _build_steps(self, episode_id: int, anchors: list[int], *, augment: bool) -> list[dict]:
        augmentation = self.frame_dataset.sample_augmentation() if augment else self.no_augmentation
        steps = [
            self.frame_dataset.get_episode_step(episode_id, anchor, augmentation=augmentation)
            for anchor in anchors
        ]
        for index, (step, anchor) in enumerate(zip(steps, anchors, strict=True)):
            step["episode_id"] = episode_id
            step["frame_index"] = anchor
            step["context_fps"] = self.context_fps
            step["episode_length"] = len(self.steps_by_episode[episode_id])
            if index + 1 < len(anchors):
                step["trajectory_delta_to_next"] = anchors[index + 1] - anchor
        return steps

    def _sample_retrieval_anchors(self, episode_id: int) -> list[int]:
        available = self.steps_by_episode.get(episode_id)
        if not available:
            raise KeyError(f"Retrieved episode {episode_id} is unavailable in the strict dataset")
        count = min(self.retrieval_context_frames, len(available))
        indices = np.linspace(0, len(available) - 1, num=count, dtype=np.int64)
        return [available[int(index)] for index in indices]

    def _retrieval_result(self, episode_id: int) -> Any:
        """Cache the immutable task-start retrieval decision per worker."""

        cached = self._retrieval_result_cache.get(episode_id)
        if cached is None:
            cached = self.retrieval_index.retrieve_episode(episode_id, top_k=1)[0]
            self._retrieval_result_cache[episode_id] = cached
        return cached

    def _scene_near_wrong_task(self, episode_id: int) -> int:
        cached = self._negative_episode_cache.get(episode_id)
        if cached is not None:
            return cached
        matches = np.flatnonzero(self.retrieval_index.episode_ids == int(episode_id))
        if len(matches) != 1:
            raise KeyError(f"Episode {episode_id} is absent from the retrieval index")
        source = int(matches[0])
        prompt = normalized_prompt(self.retrieval_index.prompts[source])
        candidates = np.asarray(
            [normalized_prompt(value) != prompt for value in self.retrieval_index.prompts]
        )
        candidates &= self.retrieval_index.episode_ids != int(episode_id)
        scores = self.retrieval_index.visual_features @ self.retrieval_index.visual_features[source]
        scores[~candidates] = -np.inf
        negative = int(self.retrieval_index.episode_ids[int(np.argmax(scores))])
        self._negative_episode_cache[episode_id] = negative
        return negative

    def _select_constraint_evidence_pair(
        self,
        episode_id: int,
        task_prompt: str,
        sample_index: int,
    ) -> Any:
        """Select one diverse ambiguous boundary without changing batch shape.

        The candidate set is scene-gated and deterministic. Cycling by dataset
        sample index exposes all eligible local boundaries across trajectory
        segments while preserving exactly one pair loss per training sample.
        """

        if self.constraint_evidence is None:
            raise RuntimeError("constraint evidence is not configured")
        if episode_id not in self._scene_feature_by_episode:
            raise KeyError(f"Episode {episode_id} is absent from the retrieval scene index")
        cache_key = (int(episode_id), normalized_prompt(task_prompt))
        candidates = self._constraint_evidence_set_cache.get(cache_key)
        if candidates is None:
            candidates = self.constraint_evidence.select_feature_set(
                task_prompt,
                self._scene_feature_by_episode[episode_id],
                top_k=self.constraint_training_top_k,
                ambiguity_margin=self.constraint_training_ambiguity_margin,
                minimum_boundary_distance=(
                    self.constraint_training_minimum_boundary_distance
                ),
            )
            self._constraint_evidence_set_cache[cache_key] = candidates
        return candidates[int(sample_index) % len(candidates)]

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_id, anchors = self.samples[index]
        trajectory = self._build_steps(episode_id, anchors, augment=True)
        # Retrieval is an episode-level decision: always use the immutable
        # task-start prompt and initial ego feature stored in the index.  Never
        # let augmentation or a later segment boundary change the demonstration.
        result = self._retrieval_result(episode_id)
        demonstration = self._build_steps(
            result.episode_id,
            self._sample_retrieval_anchors(result.episode_id),
            augment=False,
        )
        # Retrieval frames are sparse summaries, not one action rollout whose
        # target is the next sampled frame.  Pair every frame/state with the
        # immediately executed action at that frame.
        for step in demonstration:
            step["trajectory_delta_to_next"] = 1
        result = {
            "trajectory": trajectory,
            "demonstration": demonstration,
            "episode_id": episode_id,
            "start_step": anchors[0],
            "trajectory_stride": self.stride,
            "demonstration_episode_id": result.episode_id,
            "retrieval_score": result.combined_score,
            "action": trajectory[-1]["action"],
            "action_mask": trajectory[-1]["action_mask"],
        }
        if self.include_consistency_negative:
            negative_episode = self._scene_near_wrong_task(episode_id)
            negative = self._build_steps(
                negative_episode,
                self._sample_retrieval_anchors(negative_episode),
                augment=False,
            )
            for step in negative:
                step["trajectory_delta_to_next"] = 1
            result["negative_demonstration"] = negative
            result["negative_demonstration_episode_id"] = negative_episode
        if self.constraint_pair_index is not None:
            pair = self.constraint_pair_index.select(trajectory[0]["lang"], index)
            query = self._build_steps(pair.query_episode_id, [pair.query_frame_index], augment=False)[0]
            success = self._build_steps(pair.success_episode_id, [pair.success_frame_index], augment=False)[0]
            failure = self._build_steps(pair.failure_episode_id, [pair.failure_frame_index], augment=False)[0]
            result["constraint_pair"] = {
                "pair_id": pair.pair_id,
                "query": query,
                "success_action": success["action"],
                "failure_action": failure["action"],
                "confidence": pair.evidence_weight,
                "failure_type": pair.failure_type,
                "object_id": pair.object_id,
                "verified": pair.verified,
            }
        if self.constraint_evidence is not None:
            pair = self._select_constraint_evidence_pair(
                episode_id,
                trajectory[0]["lang"],
                index,
            )
            result["constraint_pair"] = pair.policy_payload()
        return result


def build_motion_ttt_dataloader(cfg: Any) -> DataLoader:
    data_cfg = copy.deepcopy(cfg.datasets.vla_data)
    data_cfg.action_horizon = ACTION_LENGTH
    data_cfg.enable_action_alignment = False
    data_cfg.enable_relative_action = False
    data_cfg.enable_state_relative_eef = False
    data_cfg.pre_transform_image_resize = False
    data_cfg.save_dataset_statistics = False
    mixture = get_vla_dataset(data_cfg=data_cfg, mode="train")
    if len(mixture.datasets) != 1:
        raise ValueError("MotionTTT currently requires exactly one paired RoboDojo dataset")
    frame_dataset = BACKBONEStrictRoboDojoDataset(
        mixture.datasets[0],
        Path(data_cfg.backbone_joint_dataset_path),
        Path(data_cfg.backbone_statistics_path),
        eef_reframe=str(data_cfg.get("backbone_eef_reframe", EEF_REFRAME_ROBODOJO)),
        statistics_mode=str(data_cfg.get("backbone_statistics_mode", STATISTICS_MODE_LEGACY)),
        include_eef_state=bool(data_cfg.get("backbone_include_eef_state", False)),
        future_video_offset=None,
        augment=bool(data_cfg.get("augment", True)),
    )
    from demottt.retrieval.data_index import load_reference_index
    retrieval_index = load_reference_index(cfg, frame_dataset)
    constraint_pair_index = None
    constraint_pair_manifest = data_cfg.get("constraint_pair_manifest")
    if constraint_pair_manifest:
        constraint_pair_index = ConstraintPairIndex.load(
            Path(constraint_pair_manifest),
            minimum_alignment=float(data_cfg.get("constraint_minimum_alignment", 0.8)),
            minimum_causal_score=float(data_cfg.get("constraint_minimum_causal_score", 0.7)),
        )
    constraint_evidence = None
    constraint_evidence_manifest = data_cfg.get("constraint_evidence_manifest")
    if constraint_evidence_manifest:
        constraint_evidence = ConstraintDeploymentEvidence(Path(constraint_evidence_manifest))
    dataset = MotionTTTRoboDojoDataset(
        frame_dataset,
        retrieval_index,
        segment_length=int(data_cfg.get("segment_length", 2)),
        stride=int(data_cfg.get("trajectory_stride", DEFAULT_TRAJECTORY_STRIDE)),
        retrieval_context_frames=int(data_cfg.get("retrieval_context_frames", 8)),
        context_fps=float(data_cfg.get("context_fps", 25.0)),
        task_prompt=data_cfg.get("task_prompt"),
        max_task_episodes=data_cfg.get("max_task_episodes"),
        include_consistency_negative=bool(data_cfg.get("include_consistency_negative", False)),
        constraint_pair_index=constraint_pair_index,
        constraint_evidence=constraint_evidence,
        constraint_training_top_k=int(data_cfg.get("constraint_training_top_k", 1)),
        constraint_training_ambiguity_margin=float(
            data_cfg.get("constraint_training_ambiguity_margin", 0.0)
        ),
        constraint_training_minimum_boundary_distance=float(
            data_cfg.get("constraint_training_minimum_boundary_distance", 0.0)
        ),
    )
    workers = int(data_cfg.get("num_workers", 2))
    worker_ego_preprocessing = bool(data_cfg.get("worker_ego_preprocessing", False))
    selected_collate_fn = collate_examples
    if worker_ego_preprocessing:
        motion_cfg = cfg.framework.get("motion_ttt", {})
        backbone_cfg = cfg.framework.get("backbone", {})
        processor_path = str(backbone_cfg.get("processor_path", cfg.framework.qwenvl.base_vlm))
        selected_collate_fn = MotionTTTWorkerEgoCollator(
            processor_path,
            int(backbone_cfg.get("max_length", 20000)),
            int(motion_cfg.get("training_ego_encode_chunk_size", 72)),
        )
        print(
            "motion_ttt_dataloader: worker-side auxiliary ego preprocessing enabled "
            f"(workers={workers}, chunk_size={selected_collate_fn.chunk_size})"
        )
    return DataLoader(
        dataset,
        batch_size=int(data_cfg.per_device_batch_size),
        shuffle=True,
        collate_fn=selected_collate_fn,
        num_workers=workers,
        prefetch_factor=int(data_cfg.get("prefetch_factor", 2)) if workers else None,
        persistent_workers=bool(data_cfg.get("persistent_workers", True)) if workers else False,
        pin_memory=bool(data_cfg.get("pin_memory", True)),
    )
