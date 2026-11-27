# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by starVLA community in 2026.
# Modification: Long-prefix DemoTTT trajectory sampling.

"""Add causal Execution prefixes and explicit compatibility metadata to v1 data."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler

from demottt.data.cache import (
    CACHED_MASK_KEY,
    MotionTTTRetrievalTemporalCache,
    MotionTTTVisionTokenCache,
)
from demottt._vendor.starvla.retrieval.constraint_pair_index import normalized_prompt


class DemoTTTRoboDojoDataset(Dataset):
    """Deterministic age sampling over a validated v1 trajectory dataset."""

    def __init__(
        self,
        base_dataset: Dataset,
        *,
        age_values: list[int],
        global_seed: int,
        reject_short_prefix: bool,
        synchronize_age_across_ranks: bool,
        require_different_positive_episode: bool,
        phase_count: int,
        vision_token_cache_path: str | None = None,
        writer_views: tuple[int, ...] = (0,),
        base_vlm: str = "",
        processor_path: str = "",
        execution_training_mode: str = "prefix_rebuild",
        retrieval_temporal_cache_path: str | None = None,
        retrieval_temporal_backend: str = "vjepa2",
        retrieval_sampler_hash: str = "",
    ) -> None:
        self.base_dataset = base_dataset
        self.age_values = tuple(sorted({int(value) for value in age_values}))
        if not self.age_values or self.age_values[0] < 0:
            raise ValueError("memory_prefix.age_values must contain non-negative integers")
        self.global_seed = int(global_seed)
        self.reject_short_prefix = bool(reject_short_prefix)
        self.synchronize_age_across_ranks = bool(synchronize_age_across_ranks)
        self.require_different_positive_episode = bool(require_different_positive_episode)
        self.phase_count = int(phase_count)
        if self.phase_count <= 0:
            raise ValueError("retrieval_phases must be positive")
        self.epoch = 0
        self.execution_training_mode = str(execution_training_mode)
        if self.execution_training_mode not in {"prefix_rebuild", "tbptt"}:
            raise ValueError("execution_training_mode must be 'prefix_rebuild' or 'tbptt'")
        self.vision_token_cache = (
            MotionTTTVisionTokenCache(
                vision_token_cache_path,
                expected_views=writer_views,
                expected_base_vlm=base_vlm,
                expected_processor_path=processor_path,
            )
            if vision_token_cache_path
            else None
        )
        self.retrieval_temporal_cache = (
            MotionTTTRetrievalTemporalCache(
                retrieval_temporal_cache_path,
                expected_phase_count=self.phase_count,
                expected_backend=retrieval_temporal_backend,
                expected_sampler_hash=retrieval_sampler_hash,
            )
            if retrieval_temporal_cache_path
            else None
        )

        samples = getattr(base_dataset, "samples", None)
        steps_by_episode = getattr(base_dataset, "steps_by_episode", None)
        if samples is None or steps_by_episode is None:
            raise TypeError("DemoTTT requires a MotionTTTRoboDojoDataset base")
        maximum_age = max(self.age_values)
        dataset_root = Path(str(base_dataset.frame_dataset.single_dataset.dataset_path))
        parquet_episodes = {
            int(path.stem.removeprefix("episode_"))
            for path in dataset_root.glob("data/chunk-*/episode_*.parquet")
        }
        video_episode_sets = [
            {
                int(path.stem.removeprefix("episode_"))
                for path in dataset_root.glob(f"videos/chunk-*/{view}/episode_*.mp4")
            }
            for view in (
                "observation.images.cam_high",
                "observation.images.cam_left_wrist",
                "observation.images.cam_right_wrist",
            )
        ]
        available_media_episodes = parquet_episodes.intersection(*video_episode_sets)
        if not available_media_episodes:
            raise ValueError(f"no complete three-view episodes found under {dataset_root}")
        eligible: list[tuple[int, int, int]] = []
        frozen_selector = getattr(getattr(base_dataset, "retrieval_index", None), "selection_backend", None) == "refreward"
        for base_index, (episode_id, anchors) in enumerate(samples):
            if int(episode_id) not in available_media_episodes:
                if frozen_selector:
                    raise ValueError("a frozen RefReward query lacks complete policy media")
                continue
            available = steps_by_episode[int(episode_id)]
            position_by_step = {int(step): index for index, step in enumerate(available)}
            start_position = position_by_step[int(anchors[0])]
            if (
                self.execution_training_mode == "prefix_rebuild"
                and self.reject_short_prefix
                and start_position < maximum_age
            ):
                continue
            retrieval = base_dataset._retrieval_result(int(episode_id))
            if int(retrieval.episode_id) not in available_media_episodes:
                if frozen_selector:
                    raise ValueError("a selected RefReward reference lacks complete policy media")
                continue
            if self.require_different_positive_episode and int(retrieval.episode_id) == int(episode_id):
                if frozen_selector:
                    raise ValueError("a frozen RefReward reference cannot be its own query")
                continue
            eligible.append((base_index, int(episode_id), start_position))
        self.sample_indices: list[int] = []
        self.tbptt_metadata: dict[int, tuple[int, int, bool, bool]] = {}
        self.tbptt_episode_sequences: list[list[int]] = []
        if self.execution_training_mode == "prefix_rebuild":
            self.sample_indices = [base_index for base_index, _, _ in eligible]
        else:
            eligible_by_position = {
                (episode_id, start_position): base_index
                for base_index, episode_id, start_position in eligible
            }
            segment_length = int(base_dataset.segment_length)
            stride = int(base_dataset.stride)
            for episode_id in sorted({episode_id for _, episode_id, _ in eligible}):
                sequence = []
                chunk_index = 0
                while True:
                    start_position = chunk_index * segment_length * stride
                    base_index = eligible_by_position.get((episode_id, start_position))
                    if base_index is None:
                        break
                    wrapper_index = len(self.sample_indices)
                    self.sample_indices.append(base_index)
                    sequence.append(wrapper_index)
                    chunk_index += 1
                if sequence:
                    self.tbptt_episode_sequences.append(sequence)
                    for ordinal, wrapper_index in enumerate(sequence):
                        self.tbptt_metadata[wrapper_index] = (
                            episode_id,
                            ordinal * segment_length,
                            ordinal == 0,
                            ordinal + 1 == len(sequence),
                        )
        if not self.sample_indices:
            raise ValueError(
                "no valid DemoTTT trajectory segment was found for the configured execution mode"
            )

    def __len__(self) -> int:
        return len(self.sample_indices)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _sample_age(self, sample_uid: str, occurrence_id: int, maximum_legal_age: int) -> int:
        legal = [value for value in self.age_values if value <= maximum_legal_age]
        if not legal:
            raise ValueError(f"sample {sample_uid} has no legal configured memory age")
        payload = f"{self.global_seed}:{self.epoch}:{sample_uid}:{occurrence_id}".encode("utf-8")
        draw = int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="little", signed=False)
        return legal[draw % len(legal)]

    @staticmethod
    def _compatibility_fields(step: dict[str, Any]) -> tuple[str, str, str]:
        task = normalized_prompt(str(step.get("task_id", step["lang"])))
        constraint = normalized_prompt(str(step.get("constraint_id", "unconstrained")))
        semantic = normalized_prompt(str(step.get("semantic_id", task)))
        if not task or not constraint or not semantic:
            raise ValueError("normalized compatibility fields must be non-empty")
        return task, constraint, semantic

    def _annotate_sequence(self, sequence: list[dict[str, Any]]) -> tuple[str, str, str]:
        key = self._compatibility_fields(sequence[0])
        for timestep, step in enumerate(sequence):
            if self._compatibility_fields(step) != key:
                raise ValueError("compatibility key changed inside one trajectory")
            step["task_id"], step["constraint_id"], step["semantic_id"] = key
            if "phase_id" not in step:
                frame = int(step.get("frame_index", timestep))
                length = int(step.get("episode_length", len(sequence)))
                step["phase_id"] = min(self.phase_count - 1, frame * self.phase_count // max(1, length))
        return key

    def _attach_cached_visuals(self, sequence: list[dict[str, Any]]) -> None:
        if self.vision_token_cache is None:
            return
        for step in sequence:
            self.vision_token_cache.attach(step)
            if not bool(step.get("motion_ttt_writer_valid", True)):
                step[CACHED_MASK_KEY] = torch.zeros_like(step[CACHED_MASK_KEY], dtype=torch.bool)

    def _joint_sampler_demonstration(self, episode_id: int) -> list[dict[str, Any]]:
        if self.retrieval_temporal_cache is None:
            raise RuntimeError("joint sampler demonstration requires a temporal cache")
        anchors, phase_ids, writer_valid = (
            self.retrieval_temporal_cache.padded_semantic_sampling_plan(episode_id)
        )
        if self.vision_token_cache is None:
            demonstration = self.base_dataset._build_steps(episode_id, anchors, augment=False)
        else:
            demonstration = [
                self.vision_token_cache.cached_step(
                    episode_id,
                    anchor,
                    context_fps=float(self.base_dataset.context_fps),
                )
                for anchor in anchors
            ]
        for step, phase_id, valid in zip(demonstration, phase_ids, writer_valid, strict=True):
            step["phase_id"] = phase_id
            step["trajectory_delta_to_next"] = 1
            step["motion_ttt_writer_valid"] = valid
            if not valid:
                if self.vision_token_cache is None:
                    step["image"] = [None for _ in step.get("image", [])]
                else:
                    step[CACHED_MASK_KEY] = torch.zeros_like(step[CACHED_MASK_KEY], dtype=torch.bool)
        return demonstration

    def __getitem__(self, index: int) -> dict[str, Any]:
        base_index = self.sample_indices[int(index)]
        episode_id, anchors = self.base_dataset.samples[base_index]
        if (
            self.vision_token_cache is not None
            and not self.base_dataset.include_consistency_negative
            and self.base_dataset.constraint_pair_index is None
            and self.base_dataset.constraint_evidence is None
        ):
            trajectory = self.base_dataset._build_steps(int(episode_id), anchors, augment=True)
            retrieval = self.base_dataset._retrieval_result(int(episode_id))
            demo_anchors = self.base_dataset._sample_retrieval_anchors(int(retrieval.episode_id))
            demonstration = [
                self.vision_token_cache.cached_step(
                    int(retrieval.episode_id),
                    int(anchor),
                    context_fps=float(self.base_dataset.context_fps),
                )
                for anchor in demo_anchors
            ]
            for step in demonstration:
                step["trajectory_delta_to_next"] = 1
            result = {
                "trajectory": trajectory,
                "demonstration": demonstration,
                "episode_id": int(episode_id),
                "start_step": int(anchors[0]),
                "trajectory_stride": int(self.base_dataset.stride),
                "demonstration_episode_id": int(retrieval.episode_id),
                "retrieval_score": float(retrieval.combined_score),
                "action": trajectory[-1]["action"],
                "action_mask": trajectory[-1]["action_mask"],
            }
        else:
            result = self.base_dataset[base_index]
        index = getattr(self.base_dataset, "retrieval_index", None)
        if getattr(index, "selection_backend", None) == "refreward":
            result["reference_selection"] = {
                "method": "refreward",
                "manifest_sha256": index.value["sha256"],
                "checkpoint_sha256": index.value["bindings"]["checkpoint_sha256"],
                "receipt_sha256": index.rows[int(episode_id)]["receipt_sha256"],
            }
        if self.retrieval_temporal_cache is not None:
            result["demonstration"] = self._joint_sampler_demonstration(
                int(result["demonstration_episode_id"])
            )
        available = self.base_dataset.steps_by_episode[int(episode_id)]
        position_by_step = {int(step): position for position, step in enumerate(available)}
        start_position = position_by_step[int(anchors[0])]
        sample_uid = f"{int(episode_id)}:{int(anchors[0])}"
        age = 0
        if self.execution_training_mode == "prefix_rebuild":
            age = (
                max(self.age_values)
                if self.synchronize_age_across_ranks
                else self._sample_age(sample_uid, int(index), start_position)
            )
        prefix_anchors = available[start_position - age : start_position]
        if age and self.vision_token_cache is not None:
            prefix = [
                self.vision_token_cache.cached_step(
                    int(episode_id),
                    int(anchor),
                    context_fps=float(self.base_dataset.context_fps),
                )
                for anchor in prefix_anchors
            ]
        else:
            prefix = self.base_dataset._build_steps(int(episode_id), prefix_anchors, augment=True) if age else []
        for step in prefix:
            step["trajectory_delta_to_next"] = int(getattr(self.base_dataset, "stride", 1))

        current_key = self._annotate_sequence(result["trajectory"])
        for step in prefix:
            step["task_id"], step["constraint_id"], step["semantic_id"] = current_key
        demonstration_key = self._annotate_sequence(result["demonstration"])
        if current_key != demonstration_key:
            raise ValueError(
                f"positive demonstration compatibility mismatch: current={current_key}, demo={demonstration_key}"
            )
        if self.require_different_positive_episode and int(result["demonstration_episode_id"]) == int(episode_id):
            raise ValueError("positive retrieval must use a different episode")

        self._attach_cached_visuals(result["trajectory"])
        self._attach_cached_visuals(prefix)
        self._attach_cached_visuals(result["demonstration"])

        result["memory_prefix"] = prefix
        result["requested_memory_age"] = age
        result["sample_uid"] = sample_uid
        result["sample_occurrence_id"] = int(index)
        result["task_id"], result["constraint_id"], result["semantic_id"] = current_key
        result["demonstration_metadata"] = {
            "task_id": demonstration_key[0],
            "constraint_id": demonstration_key[1],
            "semantic_id": demonstration_key[2],
        }
        if self.retrieval_temporal_cache is not None:
            self.retrieval_temporal_cache.attach(result, int(result["demonstration_episode_id"]))
        if self.execution_training_mode == "tbptt":
            tbptt_episode, expected_age, reset, terminal = self.tbptt_metadata[int(index)]
            if tbptt_episode != int(episode_id):
                raise RuntimeError("TBPTT dataset metadata does not match the materialized episode")
            result["tbptt_episode_id"] = str(tbptt_episode)
            result["tbptt_reset"] = reset
            result["tbptt_chunk_index"] = expected_age // len(result["trajectory"])
            result["tbptt_expected_age"] = max(0, expected_age - 1)
            result["tbptt_terminal"] = terminal
            if not reset:
                previous_position = start_position - int(self.base_dataset.stride)
                if previous_position < 0:
                    raise ValueError("TBPTT continuation has no preceding executed action")
                result["execution_previous_step"] = self.base_dataset._build_steps(
                    int(episode_id), [int(available[previous_position])], augment=False
                )[0]
        return result


class EpisodeTBPTTBatchSampler(Sampler[list[int]]):
    """Keep each episode in one stable per-rank lane across sequential batches.

    The raw DataLoader emits batches in ``[wave, rank]`` order. Accelerate's
    non-splitting BatchSamplerShard consequently assigns every rank its own
    stable lanes while all ranks execute the same number of optimizer steps.
    """

    def __init__(
        self,
        episode_sequences: list[list[int]],
        *,
        per_device_batch_size: int,
        world_size: int,
        seed: int,
    ) -> None:
        if per_device_batch_size <= 0 or world_size <= 0:
            raise ValueError("TBPTT batch size and world size must be positive")
        if not episode_sequences or any(not sequence for sequence in episode_sequences):
            raise ValueError("TBPTT batch sampler requires non-empty episode sequences")
        self.episode_sequences = tuple(tuple(sequence) for sequence in episode_sequences)
        self.batch_size = int(per_device_batch_size)
        self.world_size = int(world_size)
        # Accelerate requires fixed-size batches unless even_batches is
        # disabled globally. Truncating to the shortest greedily balanced lane
        # keeps every DDP rank at exactly B samples without replay padding.
        self.drop_last = True
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _rank_lanes(self) -> tuple[list[list[int]], int]:
        order = list(range(len(self.episode_sequences)))
        random.Random(self.seed + self.epoch).shuffle(order)
        total_lanes = self.world_size * self.batch_size
        lanes: list[list[int]] = [[] for _ in range(total_lanes)]
        lane_loads = [0] * total_lanes
        for episode_index in sorted(order, key=lambda value: len(self.episode_sequences[value]), reverse=True):
            minimum = min(lane_loads)
            candidates = [index for index, load in enumerate(lane_loads) if load == minimum]
            lane = candidates[(self.seed + self.epoch + episode_index) % len(candidates)]
            sequence = self.episode_sequences[episode_index]
            lanes[lane].extend(sequence)
            lane_loads[lane] += len(sequence)

        rank_lanes = [
            lanes[rank * self.batch_size : (rank + 1) * self.batch_size]
            for rank in range(self.world_size)
        ]
        waves = min(map(len, lanes), default=0)
        if waves <= 0:
            raise ValueError(
                "TBPTT requires at least one episode lane per distributed rank; "
                f"episodes={len(self.episode_sequences)}, world_size={self.world_size}"
            )
        return rank_lanes, waves

    def __iter__(self) -> Iterator[list[int]]:
        rank_lanes, waves = self._rank_lanes()
        for wave in range(waves):
            for rank in range(self.world_size):
                batch = [lane[wave] for lane in rank_lanes[rank] if wave < len(lane)]
                if not batch:
                    raise RuntimeError("TBPTT rank produced an empty synchronized batch")
                yield batch
        self.epoch += 1

    def __len__(self) -> int:
        _, waves = self._rank_lanes()
        return waves * self.world_size


def build_demottt_dataloader(cfg: Any) -> DataLoader:
    """Reuse validated RoboDojo decoding, then add v2 causal sampling."""

    from demottt._vendor.starvla.dataloader.motion_ttt_robodojo import (
        MotionTTTWorkerEgoCollator,
        build_motion_ttt_dataloader,
    )

    base_loader = build_motion_ttt_dataloader(cfg)
    data_cfg = cfg.datasets.vla_data
    motion_cfg = cfg.framework.demottt
    prefix_cfg = motion_cfg.get("memory_prefix", {})
    execution_training_cfg = motion_cfg.get("execution_training", {})
    execution_training_mode = str(execution_training_cfg.get("mode", "prefix_rebuild"))
    dataset = DemoTTTRoboDojoDataset(
        base_loader.dataset,
        age_values=list(prefix_cfg.get("age_values", [0, 1, 3, 7, 15, 31, 63])),
        global_seed=int(getattr(cfg, "seed", 0)),
        reject_short_prefix=bool(prefix_cfg.get("reject_short_prefix", True)),
        synchronize_age_across_ranks=bool(prefix_cfg.get("synchronize_across_ranks", False)),
        require_different_positive_episode=bool(
            motion_cfg.get("retrieval_positive", {}).get("require_different_episode", True)
        ),
        phase_count=int(motion_cfg.get("retrieval_phases", 4)),
        vision_token_cache_path=data_cfg.get("vision_token_cache_path"),
        writer_views=tuple(
            int({"ego": 0, "left_wrist": 1, "right_wrist": 2}.get(str(value), value))
            for value in motion_cfg.get("retrieval_writer_views", ["ego"])
        ),
        base_vlm=str(cfg.framework.qwenvl.base_vlm),
        processor_path=str(cfg.framework.backbone.processor_path),
        execution_training_mode=execution_training_mode,
        retrieval_temporal_cache_path=data_cfg.get("retrieval_temporal_cache_path"),
        retrieval_temporal_backend=str(
            motion_cfg.get("retrieval_temporal_encoder", {}).get("backend", "vjepa2")
        ),
        retrieval_sampler_hash=str(
            motion_cfg.get("retrieval_phase_sampling", {}).get("sampler_manifest_hash", "")
        ),
    )
    workers = int(data_cfg.get("num_workers", 2))
    selected_collate_fn = base_loader.collate_fn
    if bool(data_cfg.get("worker_main_preprocessing", False)):
        backbone_cfg = cfg.framework.get("backbone", {})
        selected_collate_fn = MotionTTTWorkerEgoCollator(
            str(backbone_cfg.get("processor_path", cfg.framework.qwenvl.base_vlm)),
            int(backbone_cfg.get("max_length", 20000)),
            chunk_size=1,
            prepare_auxiliary=False,
        )
        print(
            "demottt_dataloader: worker-side main backbone preprocessing enabled "
            f"(workers={workers})"
        )
    loader_kwargs = {
        "dataset": dataset,
        "collate_fn": selected_collate_fn,
        "num_workers": workers,
        "prefetch_factor": int(data_cfg.get("prefetch_factor", 2)) if workers else None,
        "persistent_workers": bool(data_cfg.get("persistent_workers", True)) if workers else False,
        "pin_memory": bool(data_cfg.get("pin_memory", True)),
    }
    if execution_training_mode == "tbptt":
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        batch_sampler = EpisodeTBPTTBatchSampler(
            dataset.tbptt_episode_sequences,
            per_device_batch_size=int(data_cfg.per_device_batch_size),
            world_size=world_size,
            seed=int(getattr(cfg, "seed", 0)),
        )
        print(
            "demottt_dataloader: stateful TBPTT enabled "
            f"(episodes={len(dataset.tbptt_episode_sequences)}, world_size={world_size}, "
            f"per_device_batch_size={int(data_cfg.per_device_batch_size)})"
        )
        return DataLoader(batch_sampler=batch_sampler, **loader_kwargs)
    return DataLoader(
        batch_size=int(data_cfg.per_device_batch_size),
        shuffle=True,
        **loader_kwargs,
    )
