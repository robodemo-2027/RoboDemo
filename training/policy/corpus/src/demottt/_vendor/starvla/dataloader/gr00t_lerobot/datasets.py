# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""
In this file, we define 3 types of datasets:
1. LeRobotSingleDataset: a single dataset for a given embodiment tag
2. LeRobotMixtureDataset: a mixture of datasets for a given list of embodiment tags
3. CachedLeRobotSingleDataset: a single dataset for a given embodiment tag,
                                with caching for the video frames

See `scripts/load_dataset.py` for examples on how to use these datasets.
"""
import os
import hashlib
import json, torch
from collections import defaultdict
from pathlib import Path
from typing import Sequence
import os, random
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from torch.utils.data import Dataset
from tqdm import tqdm
from PIL import Image, ImageOps

from demottt._vendor.starvla.dataloader.gr00t_lerobot.video import get_all_frames, get_frames_by_timestamps

from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag, EMBODIMENT_TAG_MAPPING
from demottt._vendor.starvla.dataloader.gr00t_lerobot.schema import (
    DatasetMetadata,
    DatasetStatisticalValues,
    LeRobotModalityMetadata,
    LeRobotStateActionMetadata,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform import ComposedModalityTransform
from demottt._vendor.starvla.dataloader.gr00t_lerobot.canonical_action import (
    CANONICAL_ACTION_DIM,
    CANONICAL_STATE_DIM,
    CanonicalSlot,
    is_action_alignment_enabled,
    is_state_relative_eef_enabled,
)

from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.relative_stats import generate_rel_stats
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.camera_quality import (
    CameraFilterConfig,
)

from functools import partial
from typing import Tuple, List
import pickle
import gc

# LeRobot v2.0 dataset file names
LE_ROBOT_MODALITY_FILENAME = "meta/modality.json"
LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_STATS_FILENAME = "meta/stats.json"
LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"
LE_ROBOT_STEPS_FILENAME = "meta/steps.pkl"
LE_ROBOT_SUBTASKS_FILENAME = "meta/subtasks.jsonl"
EPSILON = 5e-4

# Modality subkeys that are declared in modality.json (so the episode loader
# fetches their parquet column) but are NOT real state/action modalities:
# they are auxiliary inputs consumed by transforms (e.g. camera_pos feeds the
# camera-frame correction in RelativeActionTransform). They have no stats.json
# entry and are never concatenated into the model tensors, so they are excluded
# from the dataset metadata / statistics construction.
_AUXILIARY_MODALITY_SUBKEYS = {"camera_pos", "mibot_invalid"}

#  LeRobot v3.0 dataset file names
LE_ROBOT3_TASKS_FILENAME = "meta/tasks.parquet"
LE_ROBOT3_EPISODE_FILENAME = "meta/episodes/*/*.parquet"


LE_ROBOT_REL_STATS_FILENAME = "meta/relative_stats.json"
from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_configs import MODALITY_CONFIGS
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.types import ActionRepresentation





def _parse_column_to_array(series: pd.Series) -> np.ndarray:
    """Convert a pandas object-dtype Series to a 2-D float64 numpy array.

    Fast path: ``np.array(series.tolist())`` handles the common case where every
    element has the same length.  Falls back to the slower per-row ``np.vstack``
    when the fast path fails (e.g. ragged arrays).
    """
    try:
        arr = np.array(series.tolist(), dtype=np.float64)
    except (ValueError, TypeError):
        arr = np.vstack([np.asarray(x, dtype=np.float64) for x in series])
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def _compute_partial_stats(args: tuple) -> dict:
    """Process one parquet file and return per-column partial statistics.

    Returned per column: ``{n, mean, M2, min, max, samples}`` where *M2* is
    the sum of squared deviations from the batch mean (needed by Chan's
    algorithm) and *samples* is a bounded subsample for quantile estimation.
    """
    path, columns, samples_per_file, filter_column = args
    df = pd.read_parquet(path)
    if filter_column is not None:
        if filter_column not in df.columns:
            raise KeyError(f"{path}: missing statistics filter column {filter_column!r}")
        invalid = _parse_column_to_array(df[filter_column]).astype(bool)
        keep = ~np.any(invalid, axis=1)
        df = df.loc[keep]
    result = {}
    for col in columns:
        if col not in df.columns:
            continue
        try:
            chunk = _parse_column_to_array(df[col])
        except Exception:
            continue
        n = chunk.shape[0]
        if n == 0:
            continue
        mean = chunk.mean(axis=0)
        M2 = np.sum((chunk - mean) ** 2, axis=0)

        if n <= samples_per_file:
            sampled = chunk
        else:
            idx = np.random.choice(n, samples_per_file, replace=False)
            sampled = chunk[idx]

        result[col] = dict(
            n=n, mean=mean, M2=M2,
            min=chunk.min(axis=0), max=chunk.max(axis=0),
            samples=sampled,
        )
    del df
    return result


def calculate_dataset_statistics(
    parquet_paths: list[Path],
    num_workers: int = 8,
    quantile_samples_per_file: int = 1000,
    filter_column: str | None = None,
) -> dict:
    """Calculate dataset statistics for all columns across parquet files.

    Optimised for large-scale datasets (100 GB+):
    * Files are processed **one at a time** — no full-dataset ``pd.concat``.
    * Mean / variance use **Chan's parallel algorithm** (numerically stable,
      single-pass, constant memory per column).
    * Quantiles (q01, q99) are estimated from a **bounded subsample**
      (``quantile_samples_per_file`` rows kept per file).
    * Column conversion uses a bulk ``np.array(series.tolist())`` fast-path
      instead of the per-row ``np.asarray`` + ``np.vstack`` loop.
    * Parquet files can be read in parallel via *num_workers* processes.

    Args:
        parquet_paths: Parquet files to aggregate.
        num_workers: Parallel reader processes.  Set to 1 for sequential.
        quantile_samples_per_file: Max rows kept per file for quantile
            estimation.  Higher → more accurate q01/q99 but more memory.
        filter_column: Optional boolean scalar/list column. Rows where any
            element is true are excluded from every statistic.
    """
    from multiprocessing import Pool as _Pool

    sorted_paths = sorted(parquet_paths)
    if not sorted_paths:
        return {}

    first_df = pd.read_parquet(sorted_paths[0])
    all_columns = [c for c in first_df.columns if "task_info" not in c]
    del first_df

    # --- per-column accumulators (Chan's algorithm) -------------------------
    acc: dict = {}           # col -> {n, mean, M2, min, max}
    all_samples: dict = {}   # col -> [array, ...]

    def _merge(partial: dict):
        for col, p in partial.items():
            if col not in acc:
                acc[col] = {k: p[k] for k in ("n", "mean", "M2", "min", "max")}
                all_samples[col] = [p["samples"]]
            else:
                a = acc[col]
                n_a, n_b = a["n"], p["n"]
                n_ab = n_a + n_b
                delta = p["mean"] - a["mean"]
                a["mean"] = a["mean"] + delta * (n_b / n_ab)
                a["M2"] = a["M2"] + p["M2"] + delta ** 2 * (n_a * n_b / n_ab)
                a["min"] = np.minimum(a["min"], p["min"])
                a["max"] = np.maximum(a["max"], p["max"])
                a["n"] = n_ab
                all_samples[col].append(p["samples"])

    job_args = [
        (p, all_columns, quantile_samples_per_file, filter_column)
        for p in sorted_paths
    ]

    if num_workers > 1:
        with _Pool(processes=num_workers) as pool:
            for partial in tqdm(
                pool.imap_unordered(_compute_partial_stats, job_args),
                total=len(sorted_paths),
                desc="Computing dataset statistics (parallel)",
            ):
                _merge(partial)
    else:
        for args in tqdm(job_args, desc="Computing dataset statistics"):
            _merge(_compute_partial_stats(args))

    # --- finalise -----------------------------------------------------------
    dataset_statistics = {}
    for col, a in tqdm(acc.items(), total=len(acc), desc="Finalising statistics"):
        std = np.sqrt(a["M2"] / a["n"])
        sampled = np.concatenate(all_samples[col], axis=0)
        dataset_statistics[col] = {
            "mean": a["mean"].tolist(),
            "std": std.tolist(),
            "min": a["min"].tolist(),
            "max": a["max"].tolist(),
            "q01": np.quantile(sampled, 0.01, axis=0).tolist(),
            "q99": np.quantile(sampled, 0.99, axis=0).tolist(),
        }
        del sampled

    del all_samples
    gc.collect()
    return dataset_statistics


class ModalityConfig(BaseModel):
    """Configuration for a modality."""

    delta_indices: list[int]
    """Delta indices to sample relative to the current index. The returned data will correspond to the original data at a sampled base index + delta indices."""
    modality_keys: list[str]
    """The keys to load for the modality in the dataset."""


class LeRobotSingleDataset(Dataset):
    """
    Base dataset class for LeRobot that supports sharding.
    """
    def __init__(
        self,
        dataset_path: Path | str,
        modality_configs: dict[str, ModalityConfig],
        embodiment_tag: str | EmbodimentTag,
        video_backend: str = "decord",
        video_backend_kwargs: dict | None = None,
        transforms: ComposedModalityTransform | None = None,
        delete_pause_frame: bool = False,
        data_cfg = None,
        enable_relative_action: bool = False,
        control_mode: str | None = None,
        language_embodiment: str | None = None,
        eef_frame: str | None = None,
        **kwargs,
    ):
        """
        Initialize the dataset.

        Args:
            dataset_path (Path | str): The path to the dataset.
            modality_configs (dict[str, ModalityConfig]): The configuration for each modality. The keys are the modality names, and the values are the modality configurations.
                See `ModalityConfig` for more details.
            video_backend (str): Backend for video reading.
            video_backend_kwargs (dict): Keyword arguments for the video backend when initializing the video reader.
            transforms (ComposedModalityTransform): The transforms to apply to the dataset.
            embodiment_tag (EmbodimentTag): Overload the embodiment tag for the dataset. e.g. define it as "new_embodiment"
        """
        # first check if the path directory exists
        self.data_cfg = data_cfg or {}
        self.enable_relative_action = enable_relative_action
        self.control_mode = control_mode
        self.language_embodiment = language_embodiment
        self.eef_frame = eef_frame
        if not Path(dataset_path).exists():
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")
        # indict letobot version
        self._lerobot_version = self.data_cfg.get("lerobot_version", "v2.0") #self._indict_lerobot_version(**kwargs)
        self.temporal_downsample_stride = max(
            1, int(self.data_cfg.get("temporal_downsample_stride", 1))
        )
        self.base_step_stride = max(
            1, int(self.data_cfg.get("base_step_stride", self.temporal_downsample_stride))
        )

        self.delete_pause_frame = delete_pause_frame

        self.modality_configs = modality_configs
        self.video_backend = video_backend
        self.video_backend_kwargs = video_backend_kwargs if video_backend_kwargs is not None else {}
        self.transforms = (
            transforms if transforms is not None else ComposedModalityTransform(transforms=[])
        )

        self._dataset_path = Path(dataset_path)
        self._dataset_name = self._dataset_path.name
        if isinstance(embodiment_tag, EmbodimentTag):
            self.tag = embodiment_tag.value
            self.tag_index = EMBODIMENT_TAG_MAPPING[self.tag]
        else:
            self.tag = embodiment_tag
            self.tag_index = EMBODIMENT_TAG_MAPPING[EmbodimentTag.NEW_EMBODIMENT.value]

        if self.tag in {
            EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK.value,
            EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NOCAM.value,
            EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NVWA_V2.value,
        }:
            self._validate_retarget_g1_mibot_contract()

        self._metadata = self._get_metadata(EmbodimentTag(self.tag), self.enable_relative_action)

        # LeRobot-specific config
        self._lerobot_modality_meta = self._get_lerobot_modality_meta()
        self._lerobot_info_meta = self._get_lerobot_info_meta()
        self._data_path_pattern = self._get_data_path_pattern()
        self._video_path_pattern = self._get_video_path_pattern()
        self._chunk_size = self._get_chunk_size()
        self._tasks = self._get_tasks()
        self._subtasks = self._get_subtasks()
        # self._episodes = self._get_episode_info() # TODO why we need this func
        self.curr_traj_data = None
        self.curr_traj_id = None

        self._trajectory_ids, self._trajectory_lengths = self._get_trajectories()
        self._modality_keys = self._get_modality_keys()
        self._delta_indices = self._get_delta_indices()
        self._all_steps = self._get_all_steps()
        self.set_transforms_metadata(self.metadata)
        self.set_epoch(0)

        print(f"Initialized dataset {self.dataset_name} with {embodiment_tag}")

        # Check if the dataset is valid
        self._check_integrity()

    @property
    def dataset_path(self) -> Path:
        """The path to the dataset that contains the METADATA_FILENAME file."""
        return self._dataset_path

    @property
    def metadata(self) -> DatasetMetadata:
        """The metadata for the dataset, loaded from metadata.json in the dataset directory"""
        return self._metadata

    @property
    def trajectory_ids(self) -> np.ndarray:
        """The trajectory IDs in the dataset, stored as a 1D numpy array of strings."""
        return self._trajectory_ids

    @property
    def trajectory_lengths(self) -> np.ndarray:
        """The trajectory lengths in the dataset, stored as a 1D numpy array of integers.
        The order of the lengths is the same as the order of the trajectory IDs.
        """
        return self._trajectory_lengths

    @property
    def all_steps(self) -> np.ndarray:
        """The trajectory IDs and base indices for all steps in the dataset.

        Returns:
            np.ndarray of shape (N, 2) with dtype int64.  Each row is
            [trajectory_id, base_index].

        Example:
            self.trajectory_ids: [0, 1, 2]
            self.trajectory_lengths: [3, 2, 4]
            return: array([[0,0],[0,1],[0,2],[1,0],[1,1],[2,0],[2,1],[2,2],[2,3]])
        """
        return self._all_steps

    @property
    def modality_keys(self) -> dict:
        """The modality keys for the dataset. The keys are the modality names, and the values are the keys for each modality.

        Example: {
            "video": ["video.image_side_0", "video.image_side_1"],
            "state": ["state.eef_position", "state.eef_rotation"],
            "action": ["action.eef_position", "action.eef_rotation"],
            "language": ["language.human.task"],
            "timestamp": ["timestamp"],
            "reward": ["reward"],
        }
        """
        return self._modality_keys

    @property
    def delta_indices(self) -> dict[str, np.ndarray]:
        """The delta indices for the dataset. The keys are the modality.key, and the values are the delta indices for each modality.key."""
        return self._delta_indices

    @property
    def dataset_name(self) -> str:
        """The name of the dataset."""
        return self._dataset_name

    @property
    def lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        """The metadata for the LeRobot dataset."""
        return self._lerobot_modality_meta

    @property
    def lerobot_info_meta(self) -> dict:
        """The metadata for the LeRobot dataset."""
        return self._lerobot_info_meta

    @property
    def subtasks(self) -> dict:
        """The subtasks for the dataset."""
        return self._subtasks

    @property
    def data_path_pattern(self) -> str:
        """The path pattern for the LeRobot dataset."""
        return self._data_path_pattern

    @property
    def video_path_pattern(self) -> str:
        """The path pattern for the LeRobot dataset."""
        return self._video_path_pattern

    @property
    def chunk_size(self) -> int:
        """The chunk size for the LeRobot dataset."""
        return self._chunk_size

    @property
    def tasks(self) -> pd.DataFrame:
        """The tasks for the dataset."""
        return self._tasks

    def _get_metadata(self, embodiment_tag: EmbodimentTag, enable_relative_action: bool = True) -> DatasetMetadata:
        """Get the metadata for the dataset.

        Args:
            embodiment_tag: The embodiment tag for the dataset.
            enable_relative_action: Whether to compute relative action statistics.

        Returns:
            dict: The metadata for the dataset.
        """

        # 1. Modality metadata
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {self.dataset_path}"
        # 1.1. State and action modalities
        simplified_modality_meta: dict[str, dict] = {}
        with open(modality_meta_path, "r") as f:
            le_modality_meta = LeRobotModalityMetadata.model_validate(json.load(f))
        for modality in ["state", "action"]:
            simplified_modality_meta[modality] = {}
            le_state_action_meta: dict[str, LeRobotStateActionMetadata] = getattr(
                le_modality_meta, modality
            )
            for subkey in le_state_action_meta:
                # Auxiliary inputs (e.g. camera_pos) are declared in modality.json
                # so the episode loader fetches the column, but they are not real
                # state/action modalities: they are never normalized (no stats.json
                # entry) and never concatenated into the model tensors. Exclude
                # them from the modality metadata and the stats loops below.
                if subkey in _AUXILIARY_MODALITY_SUBKEYS:
                    continue
                state_action_dtype = np.dtype(le_state_action_meta[subkey].dtype)
                if np.issubdtype(state_action_dtype, np.floating):
                    continuous = True
                else:
                    continuous = False
                simplified_modality_meta[modality][subkey] = {
                    "absolute": le_state_action_meta[subkey].absolute,
                    "rotation_type": le_state_action_meta[subkey].rotation_type,
                    "shape": [
                        le_state_action_meta[subkey].end - le_state_action_meta[subkey].start
                    ],
                    "continuous": continuous,
                }

        # 1.2. Video modalities
        le_info_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        assert (
            le_info_path.exists()
        ), f"Please provide a {LE_ROBOT_INFO_FILENAME} file in {self.dataset_path}"
        with open(le_info_path, "r") as f:
            le_info = json.load(f)
        simplified_modality_meta["video"] = {}
        for new_key in le_modality_meta.video:
            original_key = le_modality_meta.video[new_key].original_key
            if original_key is None:
                original_key = new_key
            le_video_meta = le_info["features"][original_key]
            height = le_video_meta["shape"][le_video_meta["names"].index("height")]
            width = le_video_meta["shape"][le_video_meta["names"].index("width")]
            # NOTE(FH): different lerobot dataset versions have different keys for the number of channels and fps
            try:
                channels = le_video_meta["shape"][le_video_meta["names"].index("channel")]
                fps = le_video_meta["video_info"]["video.fps"]
            except (ValueError, KeyError):
                # channels = le_video_meta["shape"][le_video_meta["names"].index("channels")]
                channels = le_video_meta["info"]["video.channels"]
                fps = le_video_meta["info"]["video.fps"]
            simplified_modality_meta["video"][new_key] = {
                "resolution": [width, height],
                "channels": channels,
                "fps": fps,
            }

        # 2. Dataset statistics
        stats_path = self.dataset_path / LE_ROBOT_STATS_FILENAME
        try:
            with open(stats_path, "r") as f:
                le_statistics = json.load(f)
            for stat in le_statistics.values():
                DatasetStatisticalValues.model_validate(stat)
        except (FileNotFoundError, ValidationError) as e:
            print(f"Failed to load dataset statistics: {e}")
            print(f"Calculating dataset statistics for {self.dataset_name}")
            # Get all parquet files in the dataset paths
            parquet_files = list((self.dataset_path).glob(LE_ROBOT_DATA_FILENAME))
            parquet_files_filtered = []
            #  parquet_files[0].name = "episode_033675.parquet" is broken file
            for pf in parquet_files:
                # if "episode_033675.parquet" in pf.name:
                #     continue
                parquet_files_filtered.append(pf)

            le_statistics = calculate_dataset_statistics(parquet_files_filtered)
            with open(stats_path, "w") as f:
                json.dump(le_statistics, f, indent=4)

        
        # Optionally generate relative action statistics
        if enable_relative_action:
            rel_stats = generate_rel_stats(
                self.dataset_path,
                EmbodimentTag(self.tag),
                temporal_downsample_stride=self.temporal_downsample_stride,
                action_index_shift=int(self.data_cfg.get("action_index_shift", 0)),
            )
        else:
            rel_stats = {}
            print(f"Skipping relative action statistics calculation (enable_relative_action=False)")

        
        #这段代码的作用是将 LeRobot 原始格式的扁平统计数据 转换为 按语义分组的层次化统计数据。
        dataset_statistics = {}
        for our_modality in ["state", "action"]:
            dataset_statistics[our_modality] = {}
            for subkey in simplified_modality_meta[our_modality]:
                dataset_statistics[our_modality][subkey] = {}
                state_action_meta = le_modality_meta.get_key_meta(f"{our_modality}.{subkey}")
                assert isinstance(state_action_meta, LeRobotStateActionMetadata)
                le_modality = state_action_meta.original_key
                for stat_name in le_statistics[le_modality]:
                    indices = np.arange(
                        state_action_meta.start,
                        state_action_meta.end,
                    )
                    stat = np.array(le_statistics[le_modality][stat_name])
                    dataset_statistics[our_modality][subkey][stat_name] = stat[indices].tolist()
        
        # Initialize relative_action statistics only if enabled
        dataset_statistics["relative_action"] = {}
        if enable_relative_action:
            for key, value in rel_stats.items():
                dataset_statistics["relative_action"][key] = value

        #import pdb; pdb.set_trace()

        # 3. Full dataset metadata
        metadata = DatasetMetadata(
            statistics=dataset_statistics,  # type: ignore
            modalities=simplified_modality_meta,  # type: ignore
            embodiment_tag=embodiment_tag,
        )

        return metadata

    def _validate_retarget_g1_mibot_contract(self) -> None:
        """Reject unverified/smoke basis data before statistics or samples load."""
        info_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        with info_path.open(encoding="utf-8") as stream:
            contract = json.load(stream).get("retarget_eef_contract", {})
        expected = {
            "version": "retarget_g1_mibot_v1",
            "verified": True,
            "target_basis": "mibot_official",
            "requires_subtask_safe_steps_cache": True,
            "requires_camera_corrected_relative_actions": True,
            "pose_reference_frame": "per_frame_head_camera",
            "action_horizon": 30,
        }
        mismatches = {
            key: (contract.get(key), value)
            for key, value in expected.items()
            if contract.get(key) != value
        }
        if mismatches:
            raise ValueError(
                f"{self.dataset_path}: invalid retarget MiBot contract: {mismatches}. "
                "Unverified identity smoke outputs are intentionally not trainable."
            )

        basis = {
            key: contract[key]
            for key in (
                "version",
                "verified",
                "source_basis",
                "target_basis",
                "pose_reference_frame",
                "right_multiply",
            )
        }
        basis_sha256 = hashlib.sha256(
            json.dumps(basis, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        no_camera_compensation = (
            self.tag == EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NOCAM.value
        )
        nvwa_v2 = self.tag == EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NVWA_V2.value
        sidecar_name = (
            "retarget_g1_mibot_stats_contract_nocam.json"
            if no_camera_compensation
            else (
                "retarget_g1_mibot_stats_contract_nvwa_v2_s4.json"
                if nvwa_v2
                else "retarget_g1_mibot_stats_contract.json"
            )
        )
        sidecar_path = self.dataset_path / "meta" / sidecar_name
        if not sidecar_path.is_file():
            raise FileNotFoundError(
                f"Missing {sidecar_path}; compute statistics for this verified basis first"
            )
        with sidecar_path.open(encoding="utf-8") as stream:
            stats_contract = json.load(stream)
        expected_stats = {
            "version": (
                "retarget_g1_mibot_stats_nocam_v1"
                if no_camera_compensation
                else (
                    "retarget_g1_mibot_stats_nvwa_v2_s4"
                    if nvwa_v2
                    else "retarget_g1_mibot_stats_v1"
                )
            ),
            "basis_sha256": basis_sha256,
            "action_index_shift": int(self.data_cfg.get("action_index_shift", 0)),
            "temporal_downsample_stride": self.temporal_downsample_stride,
        }
        if no_camera_compensation:
            expected_stats["camera_corrected"] = False
        elif nvwa_v2:
            expected_stats.update(
                camera_corrected=True,
                camera_pose_convention="nvwa_c0_from_ck_v2",
            )
        stats_mismatches = {
            key: (stats_contract.get(key), value)
            for key, value in expected_stats.items()
            if stats_contract.get(key) != value
        }
        if stats_mismatches:
            raise ValueError(
                f"{sidecar_path} does not match the runtime/basis contract: "
                f"{stats_mismatches}"
            )
        artifacts = stats_contract.get("artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            raise ValueError(f"{sidecar_path} has no locked statistics artifacts")
        for name, expected_digest in artifacts.items():
            artifact_path = self.dataset_path / "meta" / name
            digest = hashlib.sha256()
            try:
                with artifact_path.open("rb") as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        digest.update(block)
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"Statistics artifact locked by {sidecar_path} is missing: {artifact_path}"
                ) from error
            if digest.hexdigest() != expected_digest:
                raise ValueError(
                    f"Statistics artifact changed after contract creation: {artifact_path}"
                )

    def _get_trajectories(self) -> tuple[np.ndarray, np.ndarray]:
        """Get the trajectories in the dataset."""
        # Get trajectory lengths, IDs, and whitelist from dataset metadata
        # v2.0
        if self._lerobot_version == "v2.0":
            file_path = self.dataset_path / LE_ROBOT_EPISODE_FILENAME
            with open(file_path, "r") as f:
                episode_metadata = [json.loads(line) for line in f]
            trajectory_ids = []
            trajectory_lengths = []
            for episode in episode_metadata:
                trajectory_ids.append(episode["episode_index"])
                trajectory_lengths.append(episode["length"])
            return np.array(trajectory_ids), np.array(trajectory_lengths)
        # v3.0
        elif self._lerobot_version == "v3.0":
            file_paths = list((self.dataset_path).glob(LE_ROBOT3_EPISODE_FILENAME))
            trajectory_ids = []
            trajectory_lengths = []
            # data_chunck_index = []
            # data_file_index = []
            # vido_from_index = []
            self.trajectory_ids_to_metadata = {}
            for file_path in file_paths:
                episodes_data = pd.read_parquet(file_path)
                for index, episode in episodes_data.iterrows():
                    trajectory_ids.append(episode["episode_index"])
                    trajectory_lengths.append(episode["length"])

                    # TODO auto map key? just map to file_path and file_from_index
                    episode_meta = {
                        "data/chunk_index": episode["data/chunk_index"],
                        "data/file_index": episode["data/file_index"],
                        "data/file_from_index": index,
                        "videos/observation.images.wrist/from_timestamp": episode["videos/observation.images.wrist/from_timestamp"],
                    }
                    self.trajectory_ids_to_metadata[trajectory_ids[-1]] = episode_meta

            # 这里应该可以直接读取到 save index 信息
            return np.array(trajectory_ids), np.array(trajectory_lengths)

    def _get_all_steps(self) -> np.ndarray:
        """Get the trajectory IDs and base indices for all steps in the dataset.

        Returns:
            np.ndarray of shape (N, 2) with dtype int64.  Each row is
            [trajectory_id, base_index].
        """
        # Create a hash key based on configuration to ensure cache validity
        config_key = self._get_steps_config_key()

        # Create a unique filename based on config_key
        # steps_filename = f"steps_{config_key}.pkl"
        # @BUG
        # fast get static steps @fangjing --> don't use hash to dynamic sample
        #
        # Dataset DataConfigs only describe which columns to load; the
        # per-key RELATIVE/camera semantics live in MODALITY_CONFIGS.
        embodiment_action_config = MODALITY_CONFIGS.get(self.tag, {}).get("action")
        embodiment_action_configs = getattr(
            embodiment_action_config, "action_configs", None
        )
        moving_action_items = [
            (key, config)
            for key, config in zip(
                getattr(embodiment_action_config, "modality_keys", []),
                embodiment_action_configs or [],
            )
            if getattr(config, "camera_frame_key", None) is not None
        ]
        use_relative_camera_cache = (
            self.enable_relative_action
            and is_state_relative_eef_enabled()
            and bool(moving_action_items)
        )
        nvwa_v2 = self.tag == EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NVWA_V2.value
        if nvwa_v2:
            steps_filename = (
                "steps_data_index_relative_nvwa_v2_s4.pkl"
                if use_relative_camera_cache
                else "steps_data_index_nvwa_v2_s4.pkl"
            )
        elif self.base_step_stride == 1:
            steps_filename = (
                "steps_data_index_relative.pkl"
                if use_relative_camera_cache
                else "steps_data_index.pkl"
            )
        else:
            steps_filename = (
                f"steps_data_index_relative_{self.base_step_stride}.pkl"
                if use_relative_camera_cache
                else f"steps_data_index_{self.base_step_stride}.pkl"
            )
        steps_path = self.dataset_path / "meta" / steps_filename

        # Relative camera filtering is an offline, trajectory-aware operation.
        # Falling back to the ordinary on-the-fly cache builder here would
        # silently recreate an unfiltered file under the relative filename.
        if use_relative_camera_cache and not steps_path.exists():
            raise FileNotFoundError(
                f"Missing relative steps cache: {steps_path}. Generate it from "
                "the ordinary steps_data_index.pkl with "
                "relative_action_stats/build_relative_steps_cache.py."
            )

        # Try to load cached steps first
        try:
            if steps_path.exists():
                with open(steps_path, "rb") as f:
                    cached_data = pickle.load(f)
                if self.tag in {
                    EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK.value,
                    EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NOCAM.value,
                    EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NVWA_V2.value,
                }:
                    retarget_filter = cached_data.get("retarget_mibot_filter")
                    expected_retarget_filter = {
                        "version": "retarget_g1_mibot_subtask_v1",
                        "action_horizon": len(
                            self.modality_configs["action"].delta_indices
                        ),
                        "action_index_shift": int(
                            self.data_cfg.get("action_index_shift", 0)
                        ),
                        "temporal_downsample_stride": self.temporal_downsample_stride,
                        "state_offset": int(
                            self.modality_configs["state"].delta_indices[0]
                        ),
                    }
                    observed_retarget_filter = (
                        retarget_filter if isinstance(retarget_filter, dict) else {}
                    )
                    mismatches = {
                        key: (observed_retarget_filter.get(key), value)
                        for key, value in expected_retarget_filter.items()
                        if observed_retarget_filter.get(key) != value
                    }
                    if mismatches:
                        raise ValueError(
                            f"{steps_path} is not the required subtask-safe "
                            f"retarget MiBot cache: {mismatches}"
                        )
                if use_relative_camera_cache:
                    camera_filter = cached_data.get("relative_camera_filter")
                    if not isinstance(camera_filter, dict):
                        raise ValueError(
                            f"{steps_path} has no relative_camera_filter metadata"
                        )
                    expected_filter = CameraFilterConfig().to_dict()
                    mismatched_filter = {
                        key: (camera_filter.get(key), value)
                        for key, value in expected_filter.items()
                        if camera_filter.get(key) != value
                    }
                    if mismatched_filter:
                        raise ValueError(
                            f"{steps_path} camera filter config does not match "
                            f"runtime defaults: {mismatched_filter}"
                        )

                    action_offsets = set()
                    reference_offsets = set()
                    camera_offsets = set()
                    for action_key, config in moving_action_items:
                        full_action_key = (
                            action_key
                            if action_key.startswith("action.")
                            else f"action.{action_key}"
                        )
                        state_key = config.state_key or action_key
                        full_state_key = (
                            state_key
                            if state_key.startswith("state.")
                            else f"state.{state_key}"
                        )
                        camera_key = f"action.{config.camera_frame_key}"
                        action_offsets.add(
                            tuple(self.delta_indices[full_action_key].tolist())
                        )
                        reference_offsets.add(
                            int(self.delta_indices[full_state_key][0])
                        )
                        camera_offsets.add(
                            tuple(self.delta_indices[camera_key].tolist())
                        )
                    if len(action_offsets) != 1 or len(reference_offsets) != 1:
                        raise ValueError(
                            "Moving-camera EEF keys must share action/reference "
                            f"offsets, got action={action_offsets}, "
                            f"reference={reference_offsets}"
                        )
                    expected_action_offsets = list(next(iter(action_offsets)))
                    expected_reference_offset = next(iter(reference_offsets))
                    if camera_offsets != action_offsets:
                        raise ValueError(
                            "Camera/action sampling offsets differ: "
                            f"camera={camera_offsets}, action={action_offsets}"
                        )
                    if camera_filter.get("action_offsets") != expected_action_offsets:
                        raise ValueError(
                            f"{steps_path} action offsets "
                            f"{camera_filter.get('action_offsets')} != runtime "
                            f"{expected_action_offsets}"
                        )
                    if camera_filter.get("reference_offset") != expected_reference_offset:
                        raise ValueError(
                            f"{steps_path} reference offset "
                            f"{camera_filter.get('reference_offset')} != runtime "
                            f"{expected_reference_offset}"
                        )
                    expected_shift = int(self.data_cfg.get("action_index_shift", 0))
                    if camera_filter.get("action_index_shift") != expected_shift:
                        raise ValueError(
                            f"{steps_path} action_index_shift "
                            f"{camera_filter.get('action_index_shift')} != runtime "
                            f"{expected_shift}"
                        )
                    if (
                        camera_filter.get("temporal_downsample_stride")
                        != self.temporal_downsample_stride
                    ):
                        raise ValueError(
                            f"{steps_path} temporal_downsample_stride "
                            f"{camera_filter.get('temporal_downsample_stride')} "
                            f"!= runtime {self.temporal_downsample_stride}"
                        )
                steps = cached_data["steps"]
                # Backward compatibility: convert old list[tuple] cache to ndarray.
                if isinstance(steps, list):
                    steps = (
                        np.array(steps, dtype=np.int64)
                        if steps
                        else np.empty((0, 2), dtype=np.int64)
                    )
                return steps
        except (FileNotFoundError, pickle.PickleError, KeyError) as e:
            if use_relative_camera_cache:
                raise RuntimeError(
                    f"Failed to load required relative steps cache {steps_path}"
                ) from e
            print(f"Failed to load cached steps: {e}")
            print("Computing steps from scratch...")

        # Compute ordinary steps using single process. Relative mode cannot
        # reach this branch because its dedicated cache is required above.
        all_steps = self._get_all_steps_single_process()

        # Cache the computed steps with unique filename
        try:
            cache_data = {
                "config_key": config_key,
                "steps": all_steps,
                "num_trajectories": len(self.trajectory_ids),
                "total_steps": len(all_steps),
                "computed_timestamp": pd.Timestamp.now().isoformat(),
                "delete_pause_frame": self.delete_pause_frame,
            }

            # Ensure the meta directory exists
            steps_path.parent.mkdir(parents=True, exist_ok=True)

            with open(steps_path, "wb") as f:
                pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Cached steps saved to {steps_path}")
        except Exception as e:
            print(f"Failed to cache steps: {e}")

        return all_steps

    def _get_steps_config_key(self) -> str:
        """Generate a configuration key for steps caching."""
        config_dict = {
            "delete_pause_frame": self.delete_pause_frame,
            "dataset_name": self.dataset_name,
            "temporal_downsample_stride": self.temporal_downsample_stride,
            "base_step_stride": self.base_step_stride,
        }
        # Create a hash of the configuration
        config_str = str(sorted(config_dict.items()))
        return hashlib.md5(config_str.encode()).hexdigest()[:12]  #


    def _get_all_steps_single_process(self) -> np.ndarray:
        # Accumulate as a plain Python list first (fast extend), then convert to
        # a contiguous int64 ndarray once.  This avoids the huge per-object
        # overhead of list[tuple[int,int]] (~56 bytes/entry) and prevents
        # Python reference-counting COW when DataLoader workers fork the process.
        all_steps_list: list[list[int]] = []
        skipped_trajectories = 0
        processed_trajectories = 0

        has_language_modality = ("language" in self.modality_keys) and (len(self.modality_keys["language"]) > 0)
        lang_key = self.modality_keys["language"][0] if has_language_modality else None

        for trajectory_id, trajectory_length in tqdm(
                zip(self.trajectory_ids, self.trajectory_lengths),
                total=len(self.trajectory_ids),
                desc="Getting All Step (fast)",
        ):
            try:
                # 关键：只读一次（如果你必须依赖 parquet 的 language mapping）
                if self._lerobot_version == "v2.0":
                    data = self.get_trajectory_data(trajectory_id)
                else:
                    data = self.get_trajectory_data_lerobot_v3(trajectory_id)
                self.curr_traj_data = data

                if has_language_modality:
                    # 只检查一次：base_index=0
                    try:
                        language_instruction = self.get_language(trajectory_id, lang_key, 0)
                        valid = bool(language_instruction) and len(language_instruction) > 0 and (language_instruction[0] not in ["", None])
                    except Exception:
                        valid = False

                    if not valid:
                        skipped_trajectories += 1
                        continue

                # 直接整段加入（比逐步 append 快很多）
                traj_id_int = int(trajectory_id)
                
                # 针对 subtask 过滤
                # 判断是否需要按 subtask 过滤
                language_keys = self.modality_keys.get("language", [])
                uses_subtask = (
                    self._subtasks is not None
                    and "subtask_index" in data.columns
                    and any("subtask_description" in k for k in language_keys)
                )
                valid_step_indices = range(0, int(trajectory_length), self.base_step_stride)
                if uses_subtask:
                    subtask_series = data["subtask_index"]
                    valid_subtask_index = set(self._subtasks.index.tolist())
                    valid_step_indices = (
                        i for i in valid_step_indices
                        if (lambda v: (v.item() if hasattr(v, "item") else int(v)))(subtask_series.iloc[i]) >= 0
                        and (lambda v: (v.item() if hasattr(v, "item") else int(v)))(subtask_series.iloc[i]) in valid_subtask_index
                    )
                for i in valid_step_indices:
                    all_steps_list.append([traj_id_int, i])
                # 过滤结束
                
                # all_steps_list.extend(
                #     [traj_id_int, i]
                #     for i in range(0, int(trajectory_length), self.base_step_stride)
                # )
                processed_trajectories += 1

            except Exception as e:
                print(f"Skipping trajectory {trajectory_id} due to read error: {e}")
                skipped_trajectories += 1
                continue

        print(f"Processed {processed_trajectories} trajectories, skipped {skipped_trajectories} trajectories")
        print(f"Total steps: {len(all_steps_list)}")
        if not all_steps_list:
            return np.empty((0, 2), dtype=np.int64)
        return np.array(all_steps_list, dtype=np.int64)


    def _get_position_and_gripper_values(self, data: pd.DataFrame) -> tuple[list, list]:
        """Get position and gripper values based on available columns in the dataset."""
        # Get action keys from modality_keys
        action_keys = self.modality_keys.get('action', [])

        # Extract position data
        delta_position_values = None
        position_candidates = ['delta_eef_position']
        coordinate_candidates = ['x', 'y', 'z']

        # First try combined position fields
        for pos_key in position_candidates:
            full_key = f"action.{pos_key}"
            if full_key in action_keys:
                try:
                    # Get the lerobot key for this modality
                    le_action_cfg = self.lerobot_modality_meta.action
                    subkey = pos_key
                    if subkey in le_action_cfg:
                        le_key = le_action_cfg[subkey].original_key or subkey
                        if le_key in data.columns:
                            data_array = np.stack(data[le_key])
                            le_indices = np.arange(le_action_cfg[subkey].start, le_action_cfg[subkey].end)
                            filtered_data = data_array[:, le_indices]
                            delta_position_values = filtered_data.tolist()
                            break
                except Exception:
                    continue

        # If combined fields not found, try individual x,y,z coordinates
        if delta_position_values is None:
            x_data, y_data, z_data = None, None, None
            for coord in coordinate_candidates:
                full_key = f"action.{coord}"
                if full_key in action_keys:
                    try:
                        le_action_cfg = self.lerobot_modality_meta.action
                        if coord in le_action_cfg:
                            le_key = le_action_cfg[coord].original_key or coord
                            if le_key in data.columns:
                                data_array = np.stack(data[le_key])
                                le_indices = np.arange(le_action_cfg[coord].start, le_action_cfg[coord].end)
                                coord_data = data_array[:, le_indices].flatten()
                                if coord == 'x':
                                    x_data = coord_data
                                elif coord == 'y':
                                    y_data = coord_data
                                elif coord == 'z':
                                    z_data = coord_data
                    except Exception:
                        continue

            if x_data is not None and y_data is not None and z_data is not None:
                delta_position_values = np.column_stack((x_data, y_data, z_data)).tolist()

        if delta_position_values is None:
            # Fallback to the old hardcoded approach if metadata approach fails
            if 'action.delta_eef_position' in data.columns:
                delta_position_values = data['action.delta_eef_position'].to_numpy().tolist()
            elif all(col in data.columns for col in ['action.x', 'action.y', 'action.z']):
                x_vals = data['action.x'].to_numpy()
                y_vals = data['action.y'].to_numpy()
                z_vals = data['action.z'].to_numpy()
                delta_position_values = np.column_stack((x_vals, y_vals, z_vals)).tolist()
            else:
                raise ValueError(f"No suitable position columns found. Available columns: {data.columns.tolist()}")

        # Extract gripper data
        gripper_values = None
        gripper_candidates = ['gripper_close', 'gripper']

        for grip_key in gripper_candidates:
            full_key = f"action.{grip_key}"
            if full_key in action_keys:
                try:
                    le_action_cfg = self.lerobot_modality_meta.action
                    if grip_key in le_action_cfg:
                        le_key = le_action_cfg[grip_key].original_key or grip_key
                        if le_key in data.columns:
                            data_array = np.stack(data[le_key])
                            le_indices = np.arange(le_action_cfg[grip_key].start, le_action_cfg[grip_key].end)
                            gripper_data = data_array[:, le_indices].flatten()
                            gripper_values = gripper_data.tolist()
                            break
                except Exception:
                    continue

        if gripper_values is None:
            # Fallback to the old hardcoded approach if metadata approach fails
            if 'action.gripper_close' in data.columns:
                gripper_values = data['action.gripper_close'].to_numpy().tolist()
            elif 'action.gripper' in data.columns:
                gripper_values = data['action.gripper'].to_numpy().tolist()
            else:
                raise ValueError(f"No suitable gripper columns found. Available columns: {data.columns.tolist()}")

        return delta_position_values, gripper_values

    def _get_modality_keys(self) -> dict:
        """Get the modality keys for the dataset.
        The keys are the modality names, and the values are the keys for each modality.
        See property `modality_keys` for the expected format.
        """
        modality_keys = defaultdict(list)
        for modality, config in self.modality_configs.items():
            modality_keys[modality] = config.modality_keys
        return modality_keys

    def _get_delta_indices(self) -> dict[str, np.ndarray]:
        """Restructure the delta indices to use modality.key as keys instead of just the modalities.

        Mirror datasets (where action[t] == state[t] verbatim, e.g. mocap-style
        handpose / robocoin_agilexcobot / tienkung_xsens / etc.) carry a
        nonzero ``action_index_shift`` in data_cfg. We add that offset to
        every action-modality delta index so the model trains on action[t+s..]
        instead of action[t..] -- otherwise it just learns the identity.
        """
        action_index_shift = int(self.data_cfg.get("action_index_shift", 0))
        delta_indices: dict[str, np.ndarray] = {}
        for modality_name, config in self.modality_configs.items():
            extra_shift = action_index_shift if modality_name == "action" else 0
            for key in config.modality_keys:
                delta_indices[key] = (
                    np.array(config.delta_indices, dtype=np.int64) * self.temporal_downsample_stride
                    + extra_shift
                )
        return delta_indices

    def _get_lerobot_modality_meta(self) -> LeRobotModalityMetadata:
        """Get the metadata for the LeRobot dataset."""
        modality_meta_path = self.dataset_path / LE_ROBOT_MODALITY_FILENAME
        assert (
            modality_meta_path.exists()
        ), f"Please provide a {LE_ROBOT_MODALITY_FILENAME} file in {self.dataset_path}"
        with open(modality_meta_path, "r") as f:
            modality_meta = LeRobotModalityMetadata.model_validate(json.load(f))
        return modality_meta

    def _get_lerobot_info_meta(self) -> dict:
        """Get the metadata for the LeRobot dataset."""
        info_meta_path = self.dataset_path / LE_ROBOT_INFO_FILENAME
        with open(info_meta_path, "r") as f:
            info_meta = json.load(f)
        return info_meta

    def _get_data_path_pattern(self) -> str:
        """Get the data path pattern for the LeRobot dataset."""
        return self.lerobot_info_meta["data_path"]

    def _get_video_path_pattern(self) -> str:
        """Get the video path pattern for the LeRobot dataset."""
        return self.lerobot_info_meta["video_path"]

    def _get_chunk_size(self) -> int:
        """Get the chunk size for the LeRobot dataset."""
        return self.lerobot_info_meta["chunks_size"]

    def _process_task_text(self, task_text: str) -> str:
        """Process task text to extract English part after @ and validate.
        
        Args:
            task_text: Original task text, may contain Chinese and English separated by @
            
        Returns:
            Processed task text (English part only), or None if invalid
        """
        if not isinstance(task_text, str):
            return None

        # Extract English part after @
        if "@" in task_text:
            parts = task_text.split("@", 1)
            if len(parts) > 1:
                english_part = parts[1].strip()
            else:
                english_part = task_text.strip()
        else:
            # If no @, use the whole text
            english_part = task_text.strip()

        # Filter out invalid instructions
        invalid_keywords = ["null", "unqualified", "qualified"]
        if english_part.lower() in invalid_keywords:
            return None

        # Return empty string if result is empty
        if not english_part:
            return None

        return english_part

    def _get_tasks(self) -> pd.DataFrame:
        """Get the tasks for the dataset."""
        if self._lerobot_version == "v2.0":
            tasks_path = self.dataset_path / LE_ROBOT_TASKS_FILENAME
            with open(tasks_path, "r") as f:
                tasks = [json.loads(line) for line in f]
            df = pd.DataFrame(tasks)
            # Process task text: extract English part and filter invalid ones
            df["task"] = df["task"].apply(self._process_task_text)
            return df.set_index("task_index")

        elif self._lerobot_version == "v3.0":
            tasks_path = self.dataset_path / LE_ROBOT3_TASKS_FILENAME
            df = pd.read_parquet(tasks_path)
            df = df.reset_index()  # 把索引变成一列，列名通常为 'index'
            df = df.rename(columns={'index': 'task'})  # 把 'index' 列重命名为 'task'
            df = df[['task_index', 'task']]  # 调整列顺序
            # Process task text: extract English part and filter invalid ones
            df["task"] = df["task"].apply(self._process_task_text)
            return df
    def _get_subtasks(self) -> dict:
        """Get the subtasks for the dataset."""
        subtasks_path = self.dataset_path / LE_ROBOT_SUBTASKS_FILENAME
        # Split datasets can retain global subtask_index values in parquet while
        # their local subtasks.jsonl is reindexed from zero. Prefer the unsplit
        # sibling's global metadata when it follows the conventional
        # ``<base>-split_part*`` naming scheme.
        if "-split_part" in self.dataset_path.name:
            unsplit_name = self.dataset_path.name.split("-split_part", 1)[0]
            global_subtasks_path = (
                self.dataset_path.parent / unsplit_name / LE_ROBOT_SUBTASKS_FILENAME
            )
            if global_subtasks_path.exists():
                subtasks_path = global_subtasks_path
                print(
                    f"Using global subtask metadata for {self.dataset_name}: "
                    f"{global_subtasks_path}"
                )
        # check if the file exists, if not, return None
        if not subtasks_path.exists():
            # check if subtask in episodes.json
            episodes_path = self.dataset_path / LE_ROBOT_EPISODE_FILENAME
            with open(episodes_path, "r") as f:
                episodes = [json.loads(line) for line in f]
            if "subtask" in episodes[0]:
                print(f"Subtask not found in {subtasks_path}, extracting from {episodes_path}")
                self._extract_subtasks(episodes_path, subtasks_path)
            else:
                return None
        with open(subtasks_path, "r") as f:
            subtasks = [json.loads(line) for line in f]
        df = pd.DataFrame(subtasks)
        df["task"] = df["task"].apply(self._process_task_text)
        return df.set_index("subtask_index")

    def _extract_subtasks(self, input_path, output_path):
        """Extract all subtasks from episodes.jsonl and write them to output_path in subtask_index order."""
        all_subtasks = []

        with open(input_path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    episode = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"警告：第 {idx + 1} 行解析失败，已跳过 - {e}")
                    continue

                subtask_list = episode.get('subtask', [])
                for st in subtask_list:
                    subtask_index = st.get('subtask_index')
                    task = st.get('task', '')
                    all_subtasks.append({"subtask_index": subtask_index, "task": task})

        # 按 subtask_index 排序（应对可能的乱序）
        all_subtasks.sort(key=lambda x: x['subtask_index'])

        with open(output_path, 'w', encoding='utf-8') as f:
            for item in all_subtasks:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f"已从 {input_path} 提取 {len(all_subtasks)} 条 subtask，写入 {output_path}")


    def _check_integrity(self):
        """Use the config to check if the keys are valid and detect silent data corruption."""
        ERROR_MSG_HEADER = f"Error occurred in initializing dataset {self.dataset_name}:\n"

        for modality_config in self.modality_configs.values():
            for key in modality_config.modality_keys:
                if key == "lapa_action" or key == "dream_actions":
                    continue  # no need for any metadata for lapa actions because it comes normalized
                # Check if the key is valid
                try:
                    self.lerobot_modality_meta.get_key_meta(key)
                except Exception as e:
                    raise ValueError(
                        ERROR_MSG_HEADER + f"Unable to find key {key} in modality metadata:\n{e}"
                    )

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        """Set the metadata for the transforms. This is useful for transforms that need to know the metadata, such as the normalization values."""
        self.transforms.set_metadata(metadata)

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset.

        Args:
            epoch (int): The epoch to set.
        """
        self.epoch = epoch

    def __len__(self) -> int:
        """Get the total number of data points in the dataset.

        Returns:
            int: the total number of data points in the dataset.
        """
        return len(self.all_steps)

    def __str__(self) -> str:
        """Get the description of the dataset."""
        return f"{self.dataset_name} ({len(self)} steps)"


    def __getitem__(self, index: int) -> dict:
        """Get the data for a single step in a trajectory.

        Args:
            index (int): The index of the step to get.

        Returns:
            dict: The data for the step.
        """
        row = self.all_steps[index]
        trajectory_id, base_index = int(row[0]), int(row[1])
        data = self.get_step_data(trajectory_id, base_index)

        # Process all video keys dynamically
        images = []
        for video_key in self.modality_keys["video"]:
            image = data[video_key][0]

            # Apply image cropping if enabled and the video key is base_view
            # Note: crop_obs_camera functionality has been removed

            # image = Image.fromarray(image).resize((224, 224))
            images.append(image)

        # Get language and action data
        # Language instruction should already be validated in _get_all_steps_single_process
        language_list = data[self.modality_keys["language"][0]]
        # Get the first language instruction (should be valid after filtering)
        language = language_list[0] if language_list and language_list[0] is not None else "Perform the task."

        action = []
        for action_key in self.modality_keys["action"]:
            action.append(data[action_key])
        action = np.concatenate(action, axis=1)

        return dict(action=action, image=images, language=language)

    def get_step_data(
        self,
        trajectory_id: int,
        base_index: int,
        future_video_offsets_by_key: dict[str, list[int]] | None = None,
    ) -> dict | tuple[dict, dict[str, np.ndarray]]:
        """Get the RAW data for a single step in a trajectory. No transforms are applied.

        Args:
            trajectory_id (int): The name of the trajectory.
            base_index (int): The base step index in the trajectory.

        Returns:
            dict: The RAW data for the step.

        Example return:
            {
                "video": {
                    "video.image_side_0": [B, T, H, W, C],
                    "video.image_side_1": [B, T, H, W, C],
                },
                "state": {
                    "state.eef_position": [B, T, state_dim],
                    "state.eef_rotation": [B, T, state_dim],
                },
                "action": {
                    "action.eef_position": [B, T, action_dim],
                    "action.eef_rotation": [B, T, action_dim],
                },
            }
        """
        data = {}
        future_video_data: dict[str, np.ndarray] = {}
        # Get the data for all modalities # just for action base data
        self.curr_traj_data = self.get_trajectory_data(trajectory_id)
        self.curr_traj_id = trajectory_id     # ✅ 关键：让缓存真的生效
        # TODO @JinhuiYE The logic below is poorly implemented. Data reading should be directly based on curr_traj_data.
        for modality in self.modality_keys:
            # Get the data corresponding to each key in the modality
            for key in self.modality_keys[modality]:
                future_offsets = (
                    future_video_offsets_by_key.get(key)
                    if modality == "video" and future_video_offsets_by_key is not None
                    else None
                )
                if future_offsets:
                    observation_offsets = self.delta_indices[key]
                    combined_offsets = np.concatenate(
                        [observation_offsets, np.asarray(future_offsets, dtype=np.int64)]
                    )
                    combined_video = self.get_video_by_offsets(
                        trajectory_id,
                        key,
                        base_index,
                        combined_offsets,
                    )
                    observation_count = len(observation_offsets)
                    data[key] = combined_video[:observation_count]
                    future_video_data[key] = combined_video[observation_count:]
                else:
                    data[key] = self.get_data_by_modality(trajectory_id, modality, key, base_index)
        if future_video_offsets_by_key is not None:
            return data, future_video_data
        return data

    def get_trajectory_data(self, trajectory_id: int) -> pd.DataFrame:
        """Get the data for a trajectory."""
        if self._lerobot_version == "v2.0":

            if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
                return self.curr_traj_data
            else:
                chunk_index = self.get_episode_chunk(trajectory_id)
                parquet_path = self.dataset_path / self.data_path_pattern.format(
                    episode_chunk=chunk_index, episode_index=trajectory_id
                )
                assert parquet_path.exists(), f"Parquet file not found at {parquet_path}"
                df = pd.read_parquet(parquet_path)
                self.curr_traj_id = trajectory_id
                self.curr_traj_data = df
                return df
        elif self._lerobot_version == "v3.0":
            return self.get_trajectory_data_lerobot_v3(trajectory_id)

    def get_trajectory_data_lerobot_v3(self, trajectory_id: int) -> pd.DataFrame:
        """Get the data for a trajectory from lerobot v3."""
        if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
            return self.curr_traj_data
        else: #TODO check detail later
            chunk_index = self.get_episode_chunk(trajectory_id)

            file_index = self.get_episode_file_index(trajectory_id)
            # file_from_index = self.get_episode_file_from_index(trajectory_id)


            parquet_path = self.dataset_path / self.data_path_pattern.format(
                chunk_index=chunk_index, file_index=file_index
            )
            assert parquet_path.exists(), f"Parquet file not found at {parquet_path}"
            file_data = pd.read_parquet(parquet_path)

            # filter by trajectory_id
            episode_data = file_data.loc[file_data["episode_index"] == trajectory_id].copy()

            # fix timestamp from epis index to file index
            from_timestamp = self.trajectory_ids_to_metadata[trajectory_id]["videos/observation.images.wrist/from_timestamp"]
            episode_data["timestamp"] = episode_data["timestamp"] + from_timestamp

            return episode_data


    def get_trajectory_index(self, trajectory_id: int) -> int:
        """Get the index of the trajectory in the dataset by the trajectory ID.
        This is useful when you need to get the trajectory length or sampling weight corresponding to the trajectory ID.

        Args:
            trajectory_id (str): The ID of the trajectory.

        Returns:
            int: The index of the trajectory in the dataset.
        """
        trajectory_indices = np.where(self.trajectory_ids == trajectory_id)[0]
        if len(trajectory_indices) != 1:
            raise ValueError(
                f"Error finding trajectory index for {trajectory_id}, found {trajectory_indices=}"
            )
        return trajectory_indices[0]

    def get_episode_chunk(self, ep_index: int) -> int:
        """Get the chunk index for an episode index."""
        return ep_index // self.chunk_size
    def get_episode_file_index(self, ep_index: int) -> int:
        """Get the file index for an episode index."""
        episode_meta = self.trajectory_ids_to_metadata[ep_index]
        return episode_meta["data/file_index"]

    def get_episode_file_from_index(self, ep_index: int) -> int:
        """Get the file from index for an episode index."""
        episode_meta = self.trajectory_ids_to_metadata[ep_index]
        return episode_meta["data/file_from_index"]


    def retrieve_data_and_pad(
        self,
        array: np.ndarray,
        step_indices: np.ndarray,
        max_length: int,
        padding_strategy: str = "first_last",
    ) -> np.ndarray:
        """Retrieve the data from the dataset and pad it if necessary.
        Args:
            array (np.ndarray): The array to retrieve the data from.
            step_indices (np.ndarray): The step indices to retrieve the data for.
            max_length (int): The maximum length of the data.
            padding_strategy (str): The padding strategy, either "first" or "last".
        """
        # Get the padding indices
        front_padding_indices = step_indices < 0
        end_padding_indices = step_indices >= max_length
        padding_positions = np.logical_or(front_padding_indices, end_padding_indices)
        # Retrieve the data with the non-padding indices
        # If there exists some padding, Given T step_indices, the shape of the retrieved data will be (T', ...) where T' < T
        raw_data = array[step_indices[~padding_positions]]
        assert isinstance(raw_data, np.ndarray), f"{type(raw_data)=}"
        # This is the shape of the output, (T, ...)
        if raw_data.ndim == 1:
            expected_shape = (len(step_indices),)
        else:
            expected_shape = (len(step_indices), *array.shape[1:])

        # Pad the data
        output = np.zeros(expected_shape)
        # Assign the non-padded data
        output[~padding_positions] = raw_data
        # If there exists some padding, pad the data
        if padding_positions.any():
            if padding_strategy == "first_last":
                # Use first / last step data to pad
                front_padding_data = array[0]
                end_padding_data = array[-1]
                output[front_padding_indices] = front_padding_data
                output[end_padding_indices] = end_padding_data
            elif padding_strategy == "zero":
                # Use zero padding
                output[padding_positions] = 0
            else:
                raise ValueError(f"Invalid padding strategy: {padding_strategy}")
        return output

    def get_video_path(self, trajectory_id: int, key: str) -> Path:
        chunk_index = self.get_episode_chunk(trajectory_id)
        original_key = self.lerobot_modality_meta.video[key].original_key
        if original_key is None:
            original_key = key
        if self._lerobot_version == "v2.0":
            video_filename = self.video_path_pattern.format(
                episode_chunk=chunk_index, episode_index=trajectory_id, video_key=original_key
            )
        elif self._lerobot_version == "v3.0":
            episode_meta = self.trajectory_ids_to_metadata[trajectory_id]
            video_filename = self.video_path_pattern.format(
                video_key=original_key,
                chunk_index=episode_meta["data/chunk_index"],
                file_index=episode_meta["data/file_index"],
            )
        return self.dataset_path / video_filename

    def get_video(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Get the video frames for a trajectory by a base index.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (str): The ID of the trajectory.
            key (str): The key of the video.
            base_index (int): The base index of the trajectory.

        Returns:
            np.ndarray: The video frames for the trajectory and frame indices. Shape: (T, H, W, C)
        """
        return self.get_video_by_offsets(
            trajectory_id,
            key,
            base_index,
            self.delta_indices[key],
        )

    def get_video_by_offsets(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
        offsets: list[int] | np.ndarray,
    ) -> np.ndarray:
        """Decode all requested relative offsets from one video open/seek operation."""
        step_indices = np.asarray(offsets, dtype=np.int64) + base_index
        # print(f"{step_indices=}")
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Ensure the indices are within the valid range
        # This is equivalent to padding the video with extra frames at the beginning and end
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, self.trajectory_lengths[trajectory_index] - 1)
        assert key.startswith("video."), f"Video key must start with 'video.', got {key}"
        # Get the sub-key
        key = key.replace("video.", "")
        video_path = self.get_video_path(trajectory_id, key)
        # Get the action/state timestamps for each frame in the video
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert "timestamp" in self.curr_traj_data.columns, f"No timestamp found in {trajectory_id=}"
        timestamp: np.ndarray = self.curr_traj_data["timestamp"].to_numpy()
        # Get the corresponding video timestamps from the step indices
        # import ipdb; ipdb.set_trace()
        video_timestamp = timestamp[step_indices]
        # try:
        return get_frames_by_timestamps(
            video_path.as_posix(),
            video_timestamp,
            video_backend=self.video_backend, # TODO
            video_backend_kwargs=self.video_backend_kwargs,
        )
        # except Exception as e:
        #     print("\n[VIDEO READ FAIL]")
        #     print("video_path:", video_path.as_posix())
        #     print("trajectory_id:", trajectory_id, "key:", key)
        #     print("base_index:", base_index)
        #     print("step_indices:", step_indices[:10], "...", "len=", len(step_indices))
        #     print("video_timestamp:", video_timestamp[:10], "...", "min/max=", float(np.min(video_timestamp)), float(np.max(video_timestamp)))
        #     raise

    def get_state_or_action(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ) -> np.ndarray:
        """Get the state or action data for a trajectory by a base index.
        If the step indices are out of range, pad with the data:
            if the data is stored in absolute format, pad with the first or last step data;
            otherwise, pad with zero.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            modality (str): The modality of the data.
            key (str): The key of the data.
            base_index (int): The base index of the trajectory.

        Returns:
            np.ndarray: The data for the trajectory and step indices.
        """
        # Get the step indices
        step_indices = self.delta_indices[key] + base_index
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Get the maximum length of the trajectory
        max_length = self.trajectory_lengths[trajectory_index]
        assert key.startswith(modality + "."), f"{key} must start with {modality + '.'}, got {key}"
        # Get the sub-key, e.g. state.joint_angles -> joint_angles
        key = key.replace(modality + ".", "")
        # Get the lerobot key
        le_state_or_action_cfg = getattr(self.lerobot_modality_meta, modality)
        le_key = le_state_or_action_cfg[key].original_key
        if le_key is None:
            le_key = key
        # Get the data array, shape: (T, D)

        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        assert le_key in self.curr_traj_data.columns, f"No {le_key} found in {trajectory_id=}"
        # We only materialize the rows we need (step_indices), with padding logic.
        col = self.curr_traj_data[le_key]     # pandas Series, each element is array-like

        # Determine feature slice for this subkey
        le_indices = np.arange(
            le_state_or_action_cfg[key].start,
            le_state_or_action_cfg[key].end,
        )

        # Determine padding strategy (same as before)
        # Auxiliary keys (e.g. camera_pos) are absent from metadata.modalities by
        # design; they are absolute poses, so pad by repeating the edge frame.
        modality_bucket = getattr(self.metadata.modalities, modality)
        if key in _AUXILIARY_MODALITY_SUBKEYS or key not in modality_bucket:
            pad_mode = "first_last"
        else:
            state_or_action_cfg = modality_bucket[key]
            pad_mode = "first_last" if state_or_action_cfg.absolute else "zero"

        # Helper: fetch one row -> np.ndarray (D,)
        def _row_to_1d(idx: int) -> np.ndarray:
            v = col.iloc[idx]
            if not isinstance(v, np.ndarray):
                v = np.asarray(v)
            # scalar -> (1,)
            if v.ndim == 0:
                v = v.reshape(1)
            # if (D,) OK; if (1, D) or something odd, flatten
            if v.ndim > 1:
                v = v.reshape(-1)
            return v

        T = int(max_length)

        # Pre-fetch pad rows if needed
        if pad_mode == "first_last":
            first_row = _row_to_1d(0)[le_indices]
            last_row = _row_to_1d(T - 1)[le_indices]

        out = []
        for si in step_indices:
            if 0 <= int(si) < T:
                out.append(_row_to_1d(int(si))[le_indices])
            else:
                if pad_mode == "zero":
                    out.append(np.zeros(len(le_indices), dtype=np.float32))
                else:
                    # first_last
                    out.append(first_row if int(si) < 0 else last_row)

        data_out = np.stack(out, axis=0)

        return data_out

    def get_language(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
    ) -> list[str]:
        """Get the language annotation data for a trajectory by step indices.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            key (str): The key of the annotation.
            base_index (int): The base index of the trajectory.

        Returns:
            list[str]: The annotation data for the trajectory and step indices. If no matching data is found, return empty strings.
        """
        assert self.curr_traj_data is not None, f"No data found for {trajectory_id=}"
        # Get the step indices
        step_indices = self.delta_indices[key] + base_index
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Get the maximum length of the trajectory
        max_length = self.trajectory_lengths[trajectory_index]
        # Get the end times corresponding to the closest indices
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, max_length - 1)
        # Get the annotations
        task_indices: list[int] = []
        assert key.startswith(
            "annotation."
        ), f"Language key must start with 'annotation.', got {key}"
        subkey = key.replace("annotation.", "")
        annotation_meta = self.lerobot_modality_meta.annotation
        assert annotation_meta is not None, f"Annotation metadata is None for {subkey}"
        assert (
            subkey in annotation_meta
        ), f"Annotation key {subkey} not found in metadata, available annotation keys: {annotation_meta.keys()}"
        subkey_meta = annotation_meta[subkey]
        original_key = subkey_meta.original_key
        if original_key is None:
            original_key = key
        for i in range(len(step_indices)): #
            # task_indices.append(self.curr_traj_data[original_key][step_indices[i]].item())
            value = self.curr_traj_data[original_key].iloc[step_indices[i]] # TODO check v2.0
            task_indices.append(value if isinstance(value, (int, float)) else value.item())

        # Get language instructions and filter out None values (invalid instructions)
        if original_key == "subtask_index":
            # Cached steps can contain legacy invalid subtask IDs such as -1.
            # Reindex preserves the requested length and lets those samples fall
            # back to task-only prompts instead of triggering retry storms.
            language_list = (
                self.subtasks.reindex(task_indices)["task"].fillna("").tolist()
            )
        else:
            language_list = self.tasks.loc[task_indices]["task"].tolist()
        # Filter out None values (invalid instructions that were filtered in _process_task_text)
        language_list = [lang for lang in language_list if lang is not None]

        return language_list

    def get_data_by_modality(
        self,
        trajectory_id: int,
        modality: str,
        key: str,
        base_index: int,
    ):
        """Get the data corresponding to the modality for a trajectory by a base index.
        This method will call the corresponding helper method based on the modality.
        See the helper methods for more details.
        NOTE: For the language modality, the data is padded with empty strings if no matching data is found.

        Args:
            dataset (BaseSingleDataset): The dataset to retrieve the data from.
            trajectory_id (int): The ID of the trajectory.
            modality (str): The modality of the data.
            key (str): The key of the data.
            base_index (int): The base index of the trajectory.
        """
        if modality == "video":
            return self.get_video(trajectory_id, key, base_index)
        elif modality == "state" or modality == "action":
            return self.get_state_or_action(trajectory_id, modality, key, base_index)
        elif modality == "language":
            return self.get_language(trajectory_id, key, base_index)
        else:
            raise ValueError(f"Invalid modality: {modality}")

    def _save_dataset_statistics_(self, save_path: Path | str, format: str = "json") -> None:
        """
        Save dataset statistics to specified path in the required format.
        Only includes statistics for keys that are actually used in the dataset.
        Gripper-related keys will be placed at the end.
        
        Args:
            save_path (Path | str): Path to save the statistics file
            format (str): Save format, currently only supports "json"
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Build the data structure to save
        statistics_data = {}

        # Get used modality keys
        used_action_keys, used_state_keys = get_used_modality_keys(self.modality_keys)

        # Organize statistics by tag
        tag = self.tag
        tag_stats = {}

        # Process action statistics (only for used keys)
        if hasattr(self.metadata.statistics, 'action') and self.metadata.statistics.action:
            action_stats = self.metadata.statistics.action

            # Filter to only include used action keys and reorder: non-gripper first, gripper last
            non_gripper_keys = []
            gripper_keys = []

            for key in action_stats.keys():
                if key in used_action_keys:
                    if "gripper" in key.lower():
                        gripper_keys.append(key)
                    else:
                        non_gripper_keys.append(key)

            # Reorder: non-gripper first, gripper last
            reordered_keys = non_gripper_keys + gripper_keys

            filtered_action_stats = {}
            for key in reordered_keys:
                filtered_action_stats[key] = action_stats[key]

            if filtered_action_stats:
                # Combine statistics from filtered action sub-keys
                #import pdb; pdb.set_trace()

                combined_action_stats = combine_modality_stats(filtered_action_stats)

                # Add mask field based on whether it's gripper or not
                mask = generate_action_mask_for_used_keys(
                    self.metadata.modalities.action, filtered_action_stats.keys()
                )
                combined_action_stats["mask"] = mask

                tag_stats["action"] = combined_action_stats

                 ### 相对动作加入统计值中（仅在启用时）
                if self.enable_relative_action:
                    action_config = MODALITY_CONFIGS[tag]["action"]
                    if action_config.action_configs is not None:
                        relative_action_keys = [
                            key
                            for key, action_config in zip(action_config.modality_keys, action_config.action_configs)
                            if action_config.rep == ActionRepresentation.RELATIVE
                        ]
                        relative_action_stats = self.metadata.statistics.relative_action
                        for key in relative_action_keys:
                            # Convert DatasetStatisticalValues to dict for JSON serialization
                            stats_obj = relative_action_stats[key]
                            stats_dict = {
                                "mean": stats_obj.mean.tolist() if hasattr(stats_obj.mean, 'tolist') else stats_obj.mean,
                                "std": stats_obj.std.tolist() if hasattr(stats_obj.std, 'tolist') else stats_obj.std,
                                "max": stats_obj.max.tolist() if hasattr(stats_obj.max, 'tolist') else stats_obj.max,
                                "min": stats_obj.min.tolist() if hasattr(stats_obj.min, 'tolist') else stats_obj.min,
                                "q01": stats_obj.q01.tolist() if hasattr(stats_obj.q01, 'tolist') else stats_obj.q01,
                                "q99": stats_obj.q99.tolist() if hasattr(stats_obj.q99, 'tolist') else stats_obj.q99,
                            }
                            tag_stats[f"relative_action.{key}"] = stats_dict

        # Process state statistics (only for used keys)
        if hasattr(self.metadata.statistics, 'state') and self.metadata.statistics.state:
            state_stats = self.metadata.statistics.state

            # Filter to only include used state keys, optionally reorder gripper to end
            non_gripper_keys = []
            gripper_keys = []

            for key in state_stats.keys():
                if key in used_state_keys:
                    if "gripper" in key.lower():
                        gripper_keys.append(key)
                    else:
                        non_gripper_keys.append(key)

            # Reorder: non-gripper first, gripper last
            reordered_keys = non_gripper_keys + gripper_keys

            filtered_state_stats = {}
            for key in reordered_keys:
                filtered_state_stats[key] = state_stats[key]

            if filtered_state_stats:
                combined_state_stats = combine_modality_stats(filtered_state_stats)
                tag_stats["state"] = combined_state_stats

        # Add dataset counts
        tag_stats["num_transitions"] = len(self)
        tag_stats["num_trajectories"] = len(self.trajectory_ids)

        statistics_data[tag] = tag_stats

        # Save as JSON file
        if format.lower() == "json":
            if not str(save_path).endswith('.json'):
                save_path = save_path.with_suffix('.json')
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(statistics_data, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported format: {format}. Currently only 'json' is supported.")

        print(f"Single dataset statistics saved to: {save_path}")
        print(f"Used action keys (reordered): {list(used_action_keys)}")
        print(f"Used state keys (reordered): {list(used_state_keys)}")

    def save_raw_dataset_statistics(
        self,
        save_path: Path | str,
        format: str = "json",
        raw_statistics: dict | None = None,
    ) -> None:
        """
        Save raw single-dataset statistics in the same flat format as `stats.json`.

        The saved json is keyed by original parquet column names (e.g. "observation.state",
        "action", "episode_index"), and each key contains:
        ["mean", "std", "min", "max", "q01", "q99"].
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Compute statistics directly from parquet files to match raw stats.json format.
        if raw_statistics is None:
            parquet_files = list(self.dataset_path.glob(LE_ROBOT_DATA_FILENAME))
            parquet_files_filtered = []
            for pf in parquet_files:
                # Keep behavior consistent with metadata-loading path.
                if "episode_033675.parquet" in pf.name:
                    continue
                parquet_files_filtered.append(pf)

            raw_statistics = calculate_dataset_statistics(parquet_files_filtered)

        if format.lower() == "json":
            if not str(save_path).endswith(".json"):
                save_path = save_path.with_suffix(".json")
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(raw_statistics, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported format: {format}. Currently only 'json' is supported.")

        print(f"Raw single dataset statistics saved to: {save_path}")


class CachedLeRobotSingleDataset(LeRobotSingleDataset):
    def __init__(self, img_resize: tuple[int, int] | None = None, *args, **kwargs):
        """
        This class caches the video frames for each trajectory and key.
        It is recommended to use this class if the video frames need to be accessed multiple times.

        Args:
            resize_img (tuple[int, int], optional): The size to resize the video frames to reduce memory usage.
        """
        # Convert img_resize to tuple if it is not already
        if img_resize is not None and not isinstance(img_resize, tuple):
            img_resize = tuple(img_resize)
            assert len(img_resize) == 2, f"Expected tuple of length 2, got {img_resize}"
        self.img_resize = img_resize

        # Initialize img_resize attribute first to ensure it exists
        super().__init__(*args, **kwargs)
        cached_frames: dict[str, np.ndarray] = {}

        for key in self.modality_keys["video"]:
            all_frames = []
            original_key = key
            key = key.replace("video.", "")
            for trajectory_id, trajectory_length in tqdm(
                zip(self.trajectory_ids, self.trajectory_lengths),
                total=len(self.trajectory_ids),
                desc=f"Caching {key} frames",
            ):
                video_path = self.get_video_path(trajectory_id, key)
                frames = get_all_frames(
                    video_path.as_posix(),
                    video_backend=self.video_backend,
                    video_backend_kwargs=self.video_backend_kwargs,
                    resize_size=img_resize,
                )
                assert frames.ndim == 4, f"Expected 4D array, got {frames.shape} array"
                assert frames.shape[3] == 3, f"Expected 3 channels, got {frames.shape[3]} channels"

                # Apply image cropping if enabled and the video key is base_view
                # Note: crop_obs_camera functionality has been removed

                # assert (
                #     frames.shape[0] == trajectory_length
                # ), f"Expected {trajectory_length} frames, got {frames.shape[0]} frames"
                all_frames.append(frames)
            cached_frames[key] = np.concatenate(all_frames, axis=0)
            print(f"{key}: {cached_frames[key].shape}")
        self.cached_frames = cached_frames
        self.start_indices = np.cumsum(self.trajectory_lengths) - self.trajectory_lengths

    def get_video(self, trajectory_id: int, key: str, base_index: int) -> np.ndarray:
        return self.get_video_by_offsets(
            trajectory_id,
            key,
            base_index,
            self.delta_indices[key],
        )

    def get_video_by_offsets(
        self,
        trajectory_id: int,
        key: str,
        base_index: int,
        offsets: list[int] | np.ndarray,
    ) -> np.ndarray:
        step_indices = np.asarray(offsets, dtype=np.int64) + base_index
        # Get the trajectory index
        trajectory_index = self.get_trajectory_index(trajectory_id)
        # Ensure the indices are within the valid range
        # This is equivalent to padding the video with extra frames at the beginning and end
        step_indices = np.maximum(step_indices, 0)
        step_indices = np.minimum(step_indices, self.trajectory_lengths[trajectory_index] - 1)
        assert key.startswith("video."), f"Video key must start with 'video.', got {key}"
        # Get the sub-key
        key = key.replace("video.", "")
        # Calculate the absolute indices
        absolute_indices = self.start_indices[trajectory_index] + step_indices
        return self.cached_frames[key][absolute_indices]

    def get_step_data(
        self,
        trajectory_id: int,
        base_index: int,
        future_video_offsets_by_key: dict[str, list[int]] | None = None,
    ) -> dict | tuple[dict, dict[str, np.ndarray]]:
        return super().get_step_data(
            trajectory_id,
            base_index,
            future_video_offsets_by_key=future_video_offsets_by_key,
        )

    def set_transforms_metadata(self, metadata: DatasetMetadata):
        """Set the metadata for the transforms. This is useful for transforms that need to know the metadata, such as the normalization values."""
        if self.img_resize is not None:
            all_video_keys = [key for key in self.modality_keys["video"]]
            for key in metadata.modalities.video:
                if key in all_video_keys:
                    metadata.modalities.video[key].resolution = self.img_resize
        super().set_transforms_metadata(metadata)


def safe_hash(input_tuple):
    # keep 128 bits of the hash
    tuple_string = repr(input_tuple).encode("utf-8")
    sha256 = hashlib.sha256()
    sha256.update(tuple_string)

    seed = int(sha256.hexdigest(), 16)

    return seed & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF


class MixtureSpecElement(BaseModel):
    dataset_path: list[Path] | Path = Field(..., description="The path to the dataset.")
    dataset_weight: float = Field(..., description="The weight of the dataset in the mixture.")
    distribute_weights: bool = Field(
        default=False,
        description="Whether to distribute the weights of the dataset across all the paths. If True, the weights will be evenly distributed across all the paths.",
    )


# Helper functions for dataset statistics

def combine_modality_stats(modality_stats: dict) -> dict:
    """
    Combine statistics from all sub-keys under a modality.
    
    Args:
        modality_stats (dict): Statistics for a modality, containing multiple sub-keys.
                               Each sub-key contains DatasetStatisticalValues object.
        
    Returns:
        dict: Combined statistics
    """
    combined_stats = {
        "mean": [],
        "std": [],
        "max": [],
        "min": [],
        "q01": [],
        "q99": []
    }

    # Combine statistics in sub-key order
    for subkey in modality_stats.keys():
        subkey_stats = modality_stats[subkey]  # This is a DatasetStatisticalValues object

        # Convert DatasetStatisticalValues to dict-like access
        for stat_name in ["mean", "std", "max", "min", "q01", "q99"]:
            stat_value = getattr(subkey_stats, stat_name)
            if isinstance(stat_value, (list, tuple)):
                combined_stats[stat_name].extend(stat_value)
            else:
                # Handle NDArray case - convert to list
                if hasattr(stat_value, 'tolist'):
                    combined_stats[stat_name].extend(stat_value.tolist())
                else:
                    combined_stats[stat_name].append(float(stat_value))

    return combined_stats

def generate_action_mask_for_used_keys(action_modalities: dict, used_action_keys_ordered) -> list[bool]:
    """
    Generate mask based on action modalities, but only for used keys.
    Gripper-related are False, others are True.
    
    Args:
        action_modalities (dict): Configuration information for action modalities.
        used_action_keys_ordered: Iterable of actually used action keys in the correct order.
        
    Returns:
        list[bool]: List of mask values
    """
    mask = []

    # Generate mask in the same order as the statistics were combined
    for subkey in used_action_keys_ordered:
        if subkey in action_modalities:
            subkey_config = action_modalities[subkey]

            # Get dimension count from shape
            if hasattr(subkey_config, 'shape') and len(subkey_config.shape) > 0:
                dim_count = subkey_config.shape[0]
            else:
                dim_count = 1

            # Check if it's gripper-related
            is_gripper = "gripper" in subkey.lower()

            # Generate mask value for each dimension
            for _ in range(dim_count):
                mask.append(not is_gripper)  # gripper is False, others are True

    return mask

def get_used_modality_keys(modality_keys: dict) -> tuple[list, list]:
    """Extract used action and state keys from modality configuration."""
    used_action_keys = []
    used_state_keys = []

    # Extract action keys (remove "action." prefix)
    for action_key in modality_keys.get("action", []):
        if action_key.startswith("action."):
            clean_key = action_key.replace("action.", "")
            used_action_keys.append(clean_key)

    # Extract state keys (remove "state." prefix)
    for state_key in modality_keys.get("state", []):
        if state_key.startswith("state."):
            clean_key = state_key.replace("state.", "")
            used_state_keys.append(clean_key)

    return used_action_keys, used_state_keys

class LeRobotMixtureDataset(Dataset):
    """
    A mixture of multiple datasets. This class samples a single dataset based on the dataset weights and then calls the `__getitem__` method of the sampled dataset.
    It is recommended to modify the single dataset class instead of this class.
    """

    def __init__(
        self,
        data_mixture: Sequence[tuple[LeRobotSingleDataset, float]],
        mode: str,
        balance_dataset_weights: bool = True,
        balance_trajectory_weights: bool = True,
        seed: int = 42,
        metadata_config: dict = {
            "percentile_mixing_method": "min_max",
        },
        **kwargs,
    ):
        """
        Initialize the mixture dataset.

        Args:
            data_mixture (list[tuple[LeRobotSingleDataset, float]]): Datasets and their corresponding weights.
            mode (str): If "train", __getitem__ will return different samples every epoch; if "val" or "test", __getitem__ will return the same sample every epoch.
            balance_dataset_weights (bool): If True, the weight of dataset will be multiplied by the total trajectory length of each dataset.
            balance_trajectory_weights (bool): If True, sample trajectories within a dataset weighted by their length; otherwise, use equal weighting.
            seed (int): Random seed for sampling.
        """
        datasets: list[LeRobotSingleDataset] = []
        dataset_sampling_weights: list[float] = []
        for dataset, weight in data_mixture:
            # Check if dataset is valid and has data
            if len(dataset) == 0:
                print(f"Warning: Skipping empty dataset {dataset.dataset_name}")
                continue
            datasets.append(dataset)
            dataset_sampling_weights.append(weight)

        if len(datasets) == 0:
            raise ValueError("No valid datasets found in the mixture. All datasets are empty.")

        self.datasets = datasets
        self.balance_dataset_weights = balance_dataset_weights
        self.balance_trajectory_weights = balance_trajectory_weights
        self.seed = seed
        self.mode = mode
        self.data_cfg = kwargs["data_cfg"] if "data_cfg" in kwargs else None

        # Set properties for sampling

        # 1. Dataset lengths
        self._dataset_lengths = np.array([len(dataset) for dataset in self.datasets])
        print(f"Dataset lengths: {self._dataset_lengths}")

        # 2. Dataset sampling weights
        self._dataset_sampling_weights = np.array(dataset_sampling_weights)
        print(f"Dataset sampling weights: {self._dataset_sampling_weights}")
        print(f"balance_dataset_weights: {self.balance_dataset_weights}")
        if self.balance_dataset_weights:
            self._dataset_sampling_weights *= self._dataset_lengths
        print(f"After balance_dataset_weights: {self._dataset_sampling_weights}")
        # Check for zero or negative weights before normalization
        if np.any(self._dataset_sampling_weights <= 0):
            print(f"Warning: Found zero or negative sampling weights: {self._dataset_sampling_weights}")
            # Set minimum weight to prevent division issues
            self._dataset_sampling_weights = np.maximum(self._dataset_sampling_weights, 1e-8)

        # Normalize weights
        weights_sum = self._dataset_sampling_weights.sum()
        if weights_sum == 0 or np.isnan(weights_sum):
            print(f"Error: Invalid weights sum: {weights_sum}")
            # Fallback to equal weights
            self._dataset_sampling_weights = np.ones(len(self.datasets)) / len(self.datasets)
            print(f"Fallback to equal weights")
        else:
            self._dataset_sampling_weights /= weights_sum
        print(f'After normalize weights: {self._dataset_sampling_weights}')
        # 3. Trajectory sampling weights
        self._trajectory_sampling_weights: list[np.ndarray] = []
        for i, dataset in enumerate(self.datasets):
            trajectory_sampling_weights = np.ones(len(dataset.trajectory_lengths))
            if self.balance_trajectory_weights:
                trajectory_sampling_weights *= dataset.trajectory_lengths

            # Check for zero or negative weights before normalization
            if np.any(trajectory_sampling_weights <= 0):
                print(f"Warning: Dataset {i} has zero or negative trajectory weights")
                trajectory_sampling_weights = np.maximum(trajectory_sampling_weights, 1e-8)

            # Normalize weights
            weights_sum = trajectory_sampling_weights.sum()
            if weights_sum == 0 or np.isnan(weights_sum):
                print(f"Error: Dataset {i} has invalid trajectory weights sum: {weights_sum}")
                # Fallback to equal weights
                trajectory_sampling_weights = np.ones(len(dataset.trajectory_lengths)) / len(dataset.trajectory_lengths)
            else:
                trajectory_sampling_weights /= weights_sum

            self._trajectory_sampling_weights.append(trajectory_sampling_weights)
        # print(f'After trajectory sampling weights: {self._trajectory_sampling_weights}')
        # 4. Primary dataset indices
        self._primary_dataset_indices = np.array(dataset_sampling_weights) == 1.0
        if not np.any(self._primary_dataset_indices):
            print(f"Warning: No dataset with weight 1.0 found. Original weights: {dataset_sampling_weights}")
            # Fallback: use the dataset(s) with maximum weight as primary
            max_weight = max(dataset_sampling_weights)
            self._primary_dataset_indices = np.array(dataset_sampling_weights) == max_weight
            print(f"Using datasets with maximum weight {max_weight} as primary: {self._primary_dataset_indices}")

        if not np.any(self._primary_dataset_indices):
            # This should never happen, but just in case
            print("Error: Still no primary dataset found. Using first dataset as primary.")
            self._primary_dataset_indices = np.zeros(len(self.datasets), dtype=bool)
            self._primary_dataset_indices[0] = True

        # Set the epoch and sample the first epoch
        self.set_epoch(0)

        self.update_metadata(metadata_config)

    @property
    def dataset_lengths(self) -> np.ndarray:
        """The lengths of each dataset."""
        return self._dataset_lengths

    @property
    def dataset_sampling_weights(self) -> np.ndarray:
        """The sampling weights for each dataset."""
        return self._dataset_sampling_weights

    @property
    def trajectory_sampling_weights(self) -> list[np.ndarray]:
        """The sampling weights for each trajectory in each dataset."""
        return self._trajectory_sampling_weights

    @property
    def primary_dataset_indices(self) -> np.ndarray:
        """The indices of the primary datasets."""
        return self._primary_dataset_indices

    def __str__(self) -> str:
        dataset_descriptions = []
        for dataset, weight in zip(self.datasets, self.dataset_sampling_weights):
            dataset_description = {
                "Dataset": str(dataset),
                "Sampling weight": float(weight),
            }
            dataset_descriptions.append(dataset_description)
        return json.dumps({"Mixture dataset": dataset_descriptions}, indent=2)

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset.

        Args:
            epoch (int): The epoch to set.
        """
        self.epoch = epoch
        # self.sampled_steps = self.sample_epoch()

    def sample_step(self, index: int) -> tuple[LeRobotSingleDataset, int, int]:
        """Sample a single step from the dataset."""
        # return self.sampled_steps[index]

        # Set seed
        seed = index if self.mode != "train" else safe_hash((self.epoch, index, self.seed))
        rng = np.random.default_rng(seed)

        # Sample dataset
        dataset_index = rng.choice(len(self.datasets), p=self.dataset_sampling_weights)
        dataset = self.datasets[dataset_index]

        # Sample trajectory
        # trajectory_index = rng.choice(
        #     len(dataset.trajectory_ids), p=self.trajectory_sampling_weights[dataset_index]
        # )
        # trajectory_id = dataset.trajectory_ids[trajectory_index]

        # # Sample step
        # base_index = rng.choice(dataset.trajectory_lengths[trajectory_index])
        # return dataset, trajectory_id, base_index
        single_step_index = rng.choice(len(dataset.all_steps))
        row = dataset.all_steps[single_step_index]
        trajectory_id, base_index = int(row[0]), int(row[1])
        return dataset, trajectory_id, base_index
    
    @staticmethod
    def _discretize_episode_speed(trajectory_length: int, bin_size: int = 500) -> int:
        """Bin episode length to the nearest multiple of bin_size timesteps."""
        return int(round(trajectory_length / bin_size) * bin_size)

    def _get_episode_metadata_dropout_flags(self) -> tuple[bool, bool]:
        """Return whether to include speed and embodiment in the language instruction.

        During training, episode metadata is dropped entirely with 15% probability.
        When not fully dropped, speed and embodiment are each dropped independently
        with 5% probability. Control mode is never dropped.
        """
        include_speed = True
        include_embodiment = True

        if self.mode != "train":
            return include_speed, include_embodiment

        episode_metadata_dropout_prob = 0.15
        speed_dropout_prob = 0.05
        embodiment_dropout_prob = 0.05
        if self.data_cfg is not None:
            episode_metadata_dropout_prob = float(
                self.data_cfg.get("episode_metadata_dropout_prob", episode_metadata_dropout_prob)
            )
            speed_dropout_prob = float(self.data_cfg.get("speed_dropout_prob", speed_dropout_prob))
            embodiment_dropout_prob = float(
                self.data_cfg.get("embodiment_dropout_prob", embodiment_dropout_prob)
            )

        if random.random() < episode_metadata_dropout_prob:
            return False, False

        if random.random() < speed_dropout_prob:
            include_speed = False
        if random.random() < embodiment_dropout_prob:
            include_embodiment = False

        return include_speed, include_embodiment

    def _include_subtask(self, has_task: bool) -> bool:
        """Return whether to retain subtask text in the current prompt."""
        if self.mode != "train" or not has_task:
            return True
        subtask_dropout_prob = 0.0
        if self.data_cfg is not None:
            subtask_dropout_prob = float(
                self.data_cfg.get("subtask_dropout_prob", subtask_dropout_prob)
            )
        if not 0.0 <= subtask_dropout_prob <= 1.0:
            raise ValueError(
                "data_cfg.subtask_dropout_prob must be in [0, 1], got "
                f"{subtask_dropout_prob}."
            )
        return random.random() >= subtask_dropout_prob
    

    def _build_language_instruction_taskandsubtask(self, dataset, data: dict, trajectory_length: int) -> str:
        """Build hierarchical language like: Task: ... Subtask: ... Speed: ... Control Mode: ... Embodiment: ..."""
        task = None
        subtask = None
        speed_bin_size = 500
        if self.data_cfg is not None:
            speed_bin_size = int(self.data_cfg.get("speed_bin_size", 500))

        language_keys = dataset.modality_keys["language"]
        for language_index, language_key in enumerate(language_keys):
            language_values = data.get(language_key)
            if language_values is None or len(language_values) == 0:
                continue

            language_text = str(language_values[0]).strip()
            if not language_text:
                continue

            if language_index == 0:
                task = language_text
            elif language_index == 1:
                subtask = language_text

        language_parts = []
        if task:
            language_parts.append(("Task", task))
        if subtask and self._include_subtask(has_task=bool(task)):
            language_parts.append(("Subtask", subtask))

        # include_speed, include_embodiment = self._get_episode_metadata_dropout_flags()

        # if include_speed:
        #     discretized_speed = self._discretize_episode_speed(trajectory_length, bin_size=speed_bin_size)
        #     language_parts.append(("Speed", f"{discretized_speed}"))

        # if dataset.control_mode is not None:
        #     language_parts.append(("Control Mode", dataset.control_mode))

        # if include_embodiment and dataset.language_embodiment is not None:
        #     language_parts.append(("Embodiment", dataset.language_embodiment))

        return " ".join(
            f"{label}: {text.rstrip('.')}."
            for label, text in language_parts
        )

    def _build_language_instruction(self, dataset, data: dict, trajectory_length: int) -> str:
        """Build hierarchical language like: Task: ... Subtask: ... Speed: ... Control Mode: ... Embodiment: ..."""
        task = None
        subtask = None
        speed_bin_size = 500
        if self.data_cfg is not None:
            speed_bin_size = int(self.data_cfg.get("speed_bin_size", 500))

        language_keys = dataset.modality_keys["language"]
        for language_index, language_key in enumerate(language_keys):
            language_values = data.get(language_key)
            if language_values is None or len(language_values) == 0:
                continue

            language_text = str(language_values[0]).strip()
            if not language_text:
                continue

            if language_index == 0:
                task = language_text
            elif language_index == 1:
                subtask = language_text

        language_parts = []
        if task:
            language_parts.append(("Task", task))
        if subtask and self._include_subtask(has_task=bool(task)):
            language_parts.append(("Subtask", subtask))

        include_speed, include_embodiment = self._get_episode_metadata_dropout_flags()

        if include_speed:
            discretized_speed = self._discretize_episode_speed(trajectory_length, bin_size=speed_bin_size)
            language_parts.append(("Speed", f"{discretized_speed}"))

        if dataset.control_mode is not None:
            language_parts.append(("Control Mode", dataset.control_mode))

        if include_embodiment and dataset.language_embodiment is not None:
            language_parts.append(("Embodiment", dataset.language_embodiment))

        if dataset.eef_frame is not None:
            language_parts.append(("Reference Frame", dataset.eef_frame.replace("_", " ")))

        return " ".join(
            f"{label}: {text.rstrip('.')}."
            for label, text in language_parts
        )
    
    _getitem_count = 0

    @staticmethod
    def _resize_with_pad(image, size=(224, 224)):
        """Resize an image to fit inside size without changing aspect ratio."""
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        if image.size == size:
            return image
        width, height = size
        scale = min(width / image.width, height / image.height)
        resized_size = (
            max(1, int(round(image.width * scale))),
            max(1, int(round(image.height * scale))),
        )
        resized = image.resize(resized_size, Image.BICUBIC)
        canvas = Image.new("RGB", size, 0)
        paste_xy = (
            (width - resized.width) // 2,
            (height - resized.height) // 2,
        )
        canvas.paste(resized, paste_xy)
        return canvas

    @staticmethod
    def _resize_with_crop(image, size=(224, 224)):
        """Resize an image to fill size, then center-crop without padding."""
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        return ImageOps.fit(image, size, method=Image.BICUBIC, centering=(0.5, 0.5))

    @classmethod
    def _resize_image(cls, image, size=(224, 224), mode="pad"):
        """Resize an image using either aspect-preserving padding or center-cropping."""
        mode = str(mode).lower()
        if mode == "pad":
            return cls._resize_with_pad(image, size)
        if mode == "crop":
            return cls._resize_with_crop(image, size)
        raise ValueError(f"image_resize_mode must be 'pad' or 'crop', got {mode!r}")

    @classmethod
    def _resize_raw_video_views(cls, raw_data, video_keys, size, mode):
        """Resize decoded [time, height, width, channel] views before concatenation."""
        resized_data = dict(raw_data)
        for video_key in video_keys:
            if video_key not in resized_data:
                continue
            frames = resized_data[video_key]
            if torch.is_tensor(frames):
                frames = frames.detach().cpu().numpy()
            frames = np.asarray(frames)
            if frames.ndim != 4:
                raise ValueError(
                    f"Raw video {video_key!r} must have shape [time, height, width, channel], "
                    f"got {frames.shape}."
                )
            resized_frames = []
            for frame in frames:
                if frame.ndim != 3 or frame.shape[-1] not in (1, 3, 4):
                    raise ValueError(
                        f"Raw video frame {video_key!r} must be channel-last, got {frame.shape}."
                    )
                if frame.dtype != np.uint8:
                    frame = frame.astype(np.float32)
                    if np.nanmin(frame) >= 0.0 and np.nanmax(frame) <= 1.0:
                        frame = frame * 255.0
                    frame = np.clip(frame, 0.0, 255.0).astype(np.uint8)
                resized_frames.append(
                    np.asarray(cls._resize_image(Image.fromarray(frame), size, mode))
                )
            resized_data[video_key] = np.stack(resized_frames, axis=0)
        return resized_data

    @staticmethod
    def _select_future_video_keys(video_keys: list[str], future_view_mode: str) -> list[str]:
        if future_view_mode != "primary":
            return list(video_keys)
        return [
            video_key
            for video_key in video_keys
            if "wrist" not in video_key and "hand" not in video_key
        ][:1]

    def __getitem__(self, index: int) -> dict:
        """Get the data for a single trajectory and start index.

        Args:
            index (int): The index of the trajectory to get.

        Returns:
            dict: The data for the trajectory and start index.
        """

        LeRobotMixtureDataset._getitem_count += 1
        if LeRobotMixtureDataset._getitem_count % 1000 == 0:
            gc.collect()  # Force garbage collection every 1000 samples to manage memory
        max_retries = 50
        last_exception = None

        for attempt in range(max_retries):
            dataset = None
            trajectory_id = None
            step = None
            video_path = None
            try:
                while True: # @DUG
                    dataset, trajectory_id, step = self.sample_step(index)
                    trajectory_index = dataset.get_trajectory_index(trajectory_id)
                    trajectory_length = int(dataset.trajectory_lengths[trajectory_index])
                    # The final row has no following observation, so it cannot
                    # supervise an action->future transition. Keep all earlier
                    # tail observations and mask only the missing horizon below.
                    if step >= trajectory_length - 1:
                        index = random.randint(0, len(self) - 1)
                        continue
                    key = dataset.modality_keys["video"][0].replace("video.", "")
                    video_path = dataset.get_video_path(trajectory_id, key)
                    if os.path.exists(video_path):
                        break
                    index = random.randint(0, len(self) - 1)
                    print(f"video_path: {video_path}")

                future_view_mode = "all"
                future_video_delta_indices = None
                if self.data_cfg is not None:
                    future_view_mode = str(self.data_cfg.get("future_video_view_mode", "all")).lower()
                    future_video_delta_indices = self.data_cfg.get("future_video_delta_indices", None)
                future_video_keys = self._select_future_video_keys(
                    dataset.modality_keys["video"],
                    future_view_mode,
                )
                prefetched_future_video = None
                if future_video_delta_indices is None:
                    raw_data = dataset.get_step_data(trajectory_id, step)
                else:
                    future_offsets = [int(offset) for offset in future_video_delta_indices]
                    future_offsets_by_key = {
                        video_key: future_offsets
                        for video_key in future_video_keys
                    }
                    raw_data, prefetched_future_video = dataset.get_step_data(
                        trajectory_id,
                        step,
                        future_video_offsets_by_key=future_offsets_by_key,
                    )
                # raw_data keys are always "action.xxx" format; collect and concatenate directly
                raw_action_list = [raw_data[action_key] for action_key in dataset.modality_keys["action"]]
                if isinstance(raw_action_list[0], torch.Tensor):
                    raw_action = (
                        raw_action_list[0] if len(raw_action_list) == 1 else torch.cat(raw_action_list, dim=1)
                    )
                else:
                    raw_action = (
                        raw_action_list[0]
                        if len(raw_action_list) == 1
                        else np.concatenate(raw_action_list, axis=1)
                    )
                # Only check non-padded frames: delta actions at trajectory boundaries are legitimately zero-padded,
                # so filtering on padded frames causes valid end-of-trajectory samples to be incorrectly discarded.
                #
                # Use curr_traj_data length directly — get_step_data already loaded it, so this is O(1)
                # rather than the O(N) np.where scan inside get_trajectory_index.
                trajectory_length = len(dataset.curr_traj_data)
                first_action_key = dataset.modality_keys["action"][0]
                action_delta_indices = dataset.delta_indices[first_action_key]
                valid_frame_mask = (
                    (step + action_delta_indices >= 0) &
                    (step + action_delta_indices < trajectory_length - 1)
                )
                if valid_frame_mask.any():
                    if isinstance(raw_action, torch.Tensor):
                        valid_mask_t = torch.from_numpy(valid_frame_mask)
                        has_zero_action = bool(torch.any(torch.all(raw_action[valid_mask_t] == 0, dim=-1)))
                    else:
                        has_zero_action = bool(np.any(np.all(raw_action[valid_frame_mask] == 0, axis=-1)))
                    if has_zero_action:
                        raise ValueError(
                            f"Found raw action with all dimensions equal to zero in non-padded action chunk "
                            f"for tag {dataset.tag_index}"
                        )
                configured_image_size = (
                    self.data_cfg.get("image_size", [224, 224]) if self.data_cfg is not None else [224, 224]
                )
                if len(configured_image_size) != 2:
                    raise ValueError(
                        f"data_cfg.image_size must be [height, width], got {configured_image_size}"
                    )
                image_height, image_width = (int(value) for value in configured_image_size)
                pil_image_size = (image_width, image_height)
                image_resize_mode = (
                    self.data_cfg.get("image_resize_mode", "pad") if self.data_cfg is not None else "pad"
                )

                if bool(dataset.data_cfg.get("pre_transform_image_resize", False)):
                    raw_data = self._resize_raw_video_views(
                        raw_data,
                        dataset.modality_keys["video"],
                        pil_image_size,
                        image_resize_mode,
                    )

                data = dataset.transforms(raw_data)
                # Process video: check if ConcatTransform has been applied
                prim_images = []
                wrist_views = []

                if "video" in data and not any(k.startswith("video.") for k in data.keys()):
                    # Videos have been concatenated by ConcatTransform
                    # data["video"] shape: [T, V, H, W, C] where V is number of views
                    video_data = data["video"]
                    num_views = video_data.shape[1]  # Number of video views

                    for view_idx, video_key in enumerate(dataset.modality_keys["video"]):
                        # Extract the view at view_idx
                        image = video_data[0, view_idx, :, :, :]  # Get first frame [H, W, C]
                        image = self._resize_image(image, pil_image_size, image_resize_mode)

                        if "wrist" not in video_key and "hand" not in video_key:
                            prim_images.append(image)
                        else:
                            wrist_views.append(image)
                else:
                    # Videos are still individual keys (no ConcatTransform applied)
                    for video_key in dataset.modality_keys["video"]:
                        image = data[video_key][0]  # Get first frame
                        image = self._resize_image(Image.fromarray(image), pil_image_size, image_resize_mode)

                        if "wrist" not in video_key and "hand" not in video_key:
                            prim_images.append(image)
                        else:
                            wrist_views.append(image)

                all_images = prim_images + wrist_views

                # Future visual supervision. By default this is one image after
                # the action chunk; a full future sequence can be requested via
                # data_cfg.future_video_delta_indices. This keeps the same
                # per-view image format as observation images.
                future_images = []
                try:
                    first_action_key = dataset.modality_keys["action"][0]
                    if future_video_delta_indices is None:
                        future_offsets = [int(np.max(dataset.delta_indices[first_action_key])) + 1]
                    else:
                        future_offsets = [int(offset) for offset in future_video_delta_indices]

                    future_prim_images = []
                    future_wrist_views = []

                    for video_key in future_video_keys:
                        if prefetched_future_video is None:
                            future_frames = [
                                dataset.get_video(trajectory_id, video_key, step + future_offset)[-1]
                                for future_offset in future_offsets
                            ]
                        else:
                            future_frames = prefetched_future_video[video_key]
                        for future_frame_array in future_frames:
                            future_frame = Image.fromarray(future_frame_array)
                            future_image = self._resize_image(future_frame, pil_image_size, image_resize_mode)
                            if "wrist" not in video_key and "hand" not in video_key:
                                future_prim_images.append(future_image)
                            else:
                                future_wrist_views.append(future_image)
                    future_images = future_prim_images + future_wrist_views
                except Exception:
                    if future_video_delta_indices is not None:
                        raise
                    future_images = all_images

                # Get language data
                prompt_stype = self.data_cfg.get("prompt_style", "task_and_subtask_with_others")
                if prompt_stype == 'task_or_subtask':
                    if len(dataset.modality_keys["language"]) == 1:
                        language = data[dataset.modality_keys["language"][0]][0]
                    else:
                        # print(f"Language: {data[dataset.modality_keys['language'][-1]]}")
                        language = data[dataset.modality_keys["language"][-1]][0]
                        # print(f"Language: {language}")
                elif prompt_stype == 'task_and_subtask':
                    trajectory_index = dataset.get_trajectory_index(trajectory_id)
                    trajectory_length = dataset.trajectory_lengths[trajectory_index]
                    language = self._build_language_instruction_taskandsubtask(dataset, data, trajectory_length)
                else:
                    trajectory_index = dataset.get_trajectory_index(trajectory_id)
                    trajectory_length = dataset.trajectory_lengths[trajectory_index]
                    language = self._build_language_instruction(dataset, data, trajectory_length)
                # print(f"language2: {language}")
                def to_numpy_float16(x):
                    if isinstance(x, torch.Tensor):
                        return x.cpu().numpy().astype(np.float16)
                    else:
                        return x.astype(np.float16)
                # Get action data: check if ConcatTransform has been applied
                if "action" in data and not any(k.startswith("action.") for k in data.keys()):
                    # Actions have been concatenated by ConcatTransform
                    action = to_numpy_float16(data["action"])
                else:
                    # Individual action keys
                    action = []
                    for action_key in dataset.modality_keys["action"]:
                        action.append(data[action_key])
                    action = np.concatenate(action, axis=1).astype(np.float16)
                # Note: zero-action check is intentionally not repeated here.
                # The raw action has already been validated above (on non-padded frames).
                # Re-checking after float16 conversion risks false positives because small
                # but valid values may round to exactly 0 in float16 precision.

                # Get action_mask if available
                action_mask = data.get("action_mask", None)
                if action_mask is not None:
                    action_mask = to_numpy_float16(action_mask)
                else:
                    action_mask = np.ones_like(action, dtype=np.float16)
                if valid_frame_mask.shape[0] < action.shape[0]:
                    raise ValueError(
                        f"Action temporal mask has {valid_frame_mask.shape[0]} steps, "
                        f"but transformed action has {action.shape[0]} steps."
                    )
                action_mask = action_mask * valid_frame_mask[: action.shape[0], None].astype(np.float16)

                future_video_mask = np.asarray(
                    [
                        0 <= step + future_offset < trajectory_length
                        for future_offset in future_offsets
                    ],
                    dtype=np.float16,
                )

                # Get state data if needed  
                state = None
                if self.data_cfg is not None and self.data_cfg.get("include_state", False) not in ["False", False]:
                    if "state" in data and not any(k.startswith("state.") for k in data.keys()):
                        # States have been concatenated
                        # state = data["state"].astype(np.float16)
                        state = to_numpy_float16(data["state"])
                    else:
                        # Individual state keys
                        state = []
                        for state_key in dataset.modality_keys["state"]:
                            state.append(data[state_key])
                        state = np.concatenate(state, axis=1).astype(np.float16)

                    return dict(
                        action=action,
                        image=all_images,
                        lang=language,
                        state=state,
                        action_mask=action_mask,
                        future_video_mask=future_video_mask,
                        embodiment_tag=dataset.tag_index,
                        future_image=future_images,
                    )

                return dict(
                    action=action,
                    image=all_images,
                    lang=language,
                    action_mask=action_mask,
                    future_video_mask=future_video_mask,
                    embodiment_tag=dataset.tag_index,
                    future_image=future_images,
                )
            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    # Log the error but continue trying
                    dataset_name = (
                        dataset.dataset_name if dataset is not None else "unknown"
                    )
                    print(
                        f"Attempt {attempt + 1}/{max_retries} failed for index {index} "
                        f"(dataset={dataset_name}, trajectory={trajectory_id}, step={step}, "
                        f"video={video_path}): {e}"
                    )
                    print(f"Retrying with new sample...")
                    # For retry, we can use a slightly different index to get a new sample
                    # This helps avoid getting stuck on the same problematic sample
                    index = random.randint(0, len(self) - 1)
                else:
                    # All retries exhausted
                    print(f"All {max_retries} attempts failed for index {index}")
                    print(f"Last error: {last_exception}")
                    # Return a dummy sample or re-raise the exception
                    raise last_exception

    def __len__(self) -> int:
        """Get the length of a single epoch in the mixture.

        Returns:
            int: The length of a single epoch in the mixture.
        """
        # Check for potential issues
        if len(self.datasets) == 0:
            return 0

        # Check if any dataset lengths are 0 or NaN
        if np.any(self.dataset_lengths == 0) or np.any(np.isnan(self.dataset_lengths)):
            print(f"Warning: Found zero or NaN dataset lengths: {self.dataset_lengths}")
            # Filter out zero/NaN length datasets
            valid_indices = (self.dataset_lengths > 0) & (~np.isnan(self.dataset_lengths))
            if not np.any(valid_indices):
                print("Error: All datasets have zero or NaN length")
                return 0
        else:
            valid_indices = np.ones(len(self.datasets), dtype=bool)

        # Check if any sampling weights are 0 or NaN
        if np.any(self.dataset_sampling_weights == 0) or np.any(np.isnan(self.dataset_sampling_weights)):
            print(f"Warning: Found zero or NaN sampling weights: {self.dataset_sampling_weights}")
            # Use only valid weights
            valid_weights = (self.dataset_sampling_weights > 0) & (~np.isnan(self.dataset_sampling_weights))
            valid_indices = valid_indices & valid_weights
            if not np.any(valid_indices):
                print("Error: All sampling weights are zero or NaN")
                return 0

        # Check primary dataset indices
        primary_and_valid = self.primary_dataset_indices & valid_indices
        if not np.any(primary_and_valid):
            print(f"Warning: No valid primary datasets found. Primary indices: {self.primary_dataset_indices}, Valid indices: {valid_indices}")
            # Fallback: use the largest valid dataset
            if np.any(valid_indices):
                max_length = self.dataset_lengths[valid_indices].max()
                print(f"Fallback: Using maximum dataset length: {max_length}")
                return int(max_length)
            else:
                return 0

        # Calculate the ratio and get max
        ratios = (self.dataset_lengths / self.dataset_sampling_weights)[primary_and_valid]

        # Check for NaN or inf in ratios
        if np.any(np.isnan(ratios)) or np.any(np.isinf(ratios)):
            print(f"Warning: Found NaN or inf in ratios: {ratios}")
            print(f"Dataset lengths: {self.dataset_lengths[primary_and_valid]}")
            print(f"Sampling weights: {self.dataset_sampling_weights[primary_and_valid]}")
            # Filter out invalid ratios
            valid_ratios = ratios[~np.isnan(ratios) & ~np.isinf(ratios)]
            if len(valid_ratios) == 0:
                print("Error: All ratios are NaN or inf")
                return 0
            max_ratio = valid_ratios.max()
        else:
            max_ratio = ratios.max()

        result = int(max_ratio)
        if result == 0:
            print(f"Warning: Dataset mixture length is 0")
        return result

    @staticmethod
    def compute_overall_statistics(
        per_task_stats: list[dict[str, dict[str, list[float] | np.ndarray]]],
        dataset_sampling_weights: list[float] | np.ndarray,
        percentile_mixing_method: str = "weighted_average",
    ) -> dict[str, dict[str, list[float]]]:
        """
        Computes overall statistics from per-task statistics using dataset sample weights.

        Args:
            per_task_stats: List of per-task statistics.
            Example format of one element in the per-task statistics list:
                {
                    "state.gripper": {
                        "min": [...],
                        "max": [...],
                        "mean": [...],
                        "std": [...],
                        "q01": [...],
                        "q99": [...],
                    },
                    ...
                }
            dataset_sampling_weights: List of sample weights for each task.
            percentile_mixing_method: The method to mix the percentiles, either "weighted_average" or "weighted_std".

        Returns:
            A dict of overall statistics per modality.
        """
        # Normalize the sample weights to sum to 1
        dataset_sampling_weights = np.array(dataset_sampling_weights)
        assert len(dataset_sampling_weights) == len(per_task_stats), (
            "dataset_sampling_weights must match per_task_stats; pass tag-local "
            "weights when merging tag-local metadata."
        )
        normalized_weights = dataset_sampling_weights / dataset_sampling_weights.sum()

        # Initialize overall statistics dict
        overall_stats: dict[str, dict[str, list[float]]] = {}

        # Get the list of modality keys - use union of all keys from all datasets
        all_modality_keys = set()
        for task_stats in per_task_stats:
            all_modality_keys.update(task_stats.keys())

        # For each modality key, only include datasets that have this key
        for modality in all_modality_keys:
            # Find which datasets have this modality
            datasets_with_modality = []
            weights_for_modality = []

            for task_idx, task_stats in enumerate(per_task_stats):
                if modality in task_stats:
                    datasets_with_modality.append(task_idx)
                    weights_for_modality.append(normalized_weights[task_idx])

            # Skip if no dataset has this modality (shouldn't happen)
            if not datasets_with_modality:
                continue

            # Re-normalize weights for this modality
            weights_for_modality = np.array(weights_for_modality)
            weights_for_modality = weights_for_modality / weights_for_modality.sum()

            # Number of dimensions (from first dataset that has this modality)
            #num_dims = len(per_task_stats[datasets_with_modality[0]][modality]["mean"])

            first_mean = np.array(per_task_stats[datasets_with_modality[0]][modality]["mean"])

            stats_shape = first_mean.shape



            # Initialize accumulators for means and variances
            weighted_means = np.zeros(stats_shape)
            weighted_squares = np.zeros(stats_shape)

            # Collect min, max, q01, q99 from all tasks
            min_list = []
            max_list = []
            q01_list = []
            q99_list = []

            for i, task_idx in enumerate(datasets_with_modality):
                w_i = weights_for_modality[i]
                task_stats = per_task_stats[task_idx]
                stats = task_stats[modality]
                means = np.array(stats["mean"])
                stds = np.array(stats["std"])

                # Update weighted sums for mean and variance
                weighted_means += w_i * means
                weighted_squares += w_i * (stds**2 + means**2)

                # Collect min, max, q01, q99
                min_list.append(stats["min"])
                max_list.append(stats["max"])
                q01_list.append(stats["q01"])
                q99_list.append(stats["q99"])

            # Compute overall mean
            overall_mean = weighted_means.tolist()

            # Compute overall variance and std deviation
            overall_variance = weighted_squares - weighted_means**2
            # Constant dimensions can produce tiny negative variance from
            # floating-point cancellation (for example, merging identical
            # quaternion constants). Clamp only numerical noise; meaningful
            # negatives should still be visible as a warning.
            tiny_negative_mask = (overall_variance < 0) & np.isclose(
                overall_variance,
                0.0,
                rtol=1e-12,
                atol=1e-12,
            )
            if np.any(tiny_negative_mask):
                overall_variance = overall_variance.copy()
                overall_variance[tiny_negative_mask] = 0.0
            if np.any(overall_variance < 0):
                print(
                    f"Warning: negative variance while merging {modality}: "
                    f"min={overall_variance.min()}"
                )
            overall_std = np.sqrt(overall_variance).tolist()

            # Compute overall min and max per dimension
            overall_min = np.min(np.array(min_list), axis=0).tolist()
            overall_max = np.max(np.array(max_list), axis=0).tolist()

            # Compute overall q01 and q99 per dimension
            # Use weighted average of per-task quantiles
            q01_array = np.array(q01_list)
            q99_array = np.array(q99_list)
            if percentile_mixing_method == "weighted_average":
                weighted_q01 = np.average(q01_array, axis=0, weights=weights_for_modality).tolist()
                weighted_q99 = np.average(q99_array, axis=0, weights=weights_for_modality).tolist()
                # std_q01 = np.std(q01_array, axis=0).tolist()
                # std_q99 = np.std(q99_array, axis=0).tolist()
                # print(modality)
                # print(f"{std_q01=}, {std_q99=}")
                # print(f"{weighted_q01=}, {weighted_q99=}")
            elif percentile_mixing_method == "min_max":
                weighted_q01 = np.min(q01_array, axis=0).tolist()
                weighted_q99 = np.max(q99_array, axis=0).tolist()
            else:
                raise ValueError(f"Invalid percentile mixing method: {percentile_mixing_method}")

            # Store the overall statistics for the modality
            overall_stats[modality] = {
                "min": overall_min,
                "max": overall_max,
                "mean": overall_mean,
                "std": overall_std,
                "q01": weighted_q01,
                "q99": weighted_q99,
            }

        return overall_stats

    @staticmethod
    def merge_metadata(
        metadatas: list[DatasetMetadata],
        dataset_sampling_weights: list[float],
        percentile_mixing_method: str,
    ) -> DatasetMetadata:
        """Merge multiple metadata into one."""
        metadata_dicts = [metadata.model_dump(mode="json") for metadata in metadatas]
        merged_metadata = {}

        assert all(
            metadata.embodiment_tag == metadatas[0].embodiment_tag for metadata in metadatas
        ), "All metadata must have the same embodiment tag"
        merged_metadata["embodiment_tag"] = metadatas[0].embodiment_tag

        dataset_statistics = {}
        dataset_statistics["state"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[m["statistics"]["state"] for m in metadata_dicts],
            dataset_sampling_weights=dataset_sampling_weights,
            percentile_mixing_method=percentile_mixing_method,
        )
        dataset_statistics["action"] = LeRobotMixtureDataset.compute_overall_statistics(
            per_task_stats=[m["statistics"]["action"] for m in metadata_dicts],
            dataset_sampling_weights=dataset_sampling_weights,
            percentile_mixing_method=percentile_mixing_method,
        )
        
        # Merge relative_action statistics if available
        relative_action_stats_list = [m["statistics"].get("relative_action", {}) for m in metadata_dicts]
        if any(relative_action_stats_list):  # If at least one dataset has relative_action stats
            # Filter out empty dicts and corresponding weights
            valid_indices = [i for i, stats in enumerate(relative_action_stats_list) if stats]
            valid_relative_action_stats = [relative_action_stats_list[i] for i in valid_indices]
            valid_weights = [dataset_sampling_weights[i] for i in valid_indices]

            #import pdb; pdb.set_trace()
            
            if valid_relative_action_stats:
                dataset_statistics["relative_action"] = LeRobotMixtureDataset.compute_overall_statistics(
                    per_task_stats=valid_relative_action_stats,
                    dataset_sampling_weights=valid_weights,
                    percentile_mixing_method=percentile_mixing_method,
                )
        
        merged_metadata["statistics"] = dataset_statistics

        # ---- Merge modality configs ----
        modality_configs = defaultdict(list)  # store as list of dicts (not set of strings)
        for md in metadata_dicts:
            for modality, configs in md["modalities"].items():
                modality_configs[modality].append(configs)

        merged_metadata["modalities"] = {}

        for modality, cfg_list in modality_configs.items():
            if modality != "video":
                # Strict: all non-video modality configs must match exactly
                cfg_strs = {json.dumps(c, sort_keys=True) for c in cfg_list}
                assert len(cfg_strs) == 1, (
                    f"Multiple modality configs for modality {modality}: {list(cfg_strs)}"
                )
                merged_metadata["modalities"][modality] = json.loads(next(iter(cfg_strs)))
                continue

            # ---- video: allow different resolutions, unify ----
            # 1) ensure the set of video keys is consistent (optional but recommended)
            key_sets = [tuple(sorted(c.keys())) for c in cfg_list]
            key_set_strs = {json.dumps(ks) for ks in key_sets}
            assert len(key_set_strs) == 1, (
                f"Multiple video key sets found: {list(key_set_strs)}"
            )

            # 2) pick canonical config by smallest total pixel area (sum over views)
            def total_pixels(video_cfg: dict) -> int:
                s = 0
                for _, v in video_cfg.items():
                    w, h = v["resolution"]
                    s += int(w) * int(h)
                return s

            canonical = min(cfg_list, key=total_pixels)

            # 3) (optional) normalize fps/channels if you want; here we keep canonical values
            merged_metadata["modalities"]["video"] = canonical

            # helpful warning
            cfg_strs = {json.dumps(c, sort_keys=True) for c in cfg_list}
            if len(cfg_strs) > 1:
                print(
                    f"[WARN] Multiple video modality configs found; "
                    f"unified to canonical (smallest resolution)."
                )

        return DatasetMetadata.model_validate(merged_metadata)


    def update_metadata(self, metadata_config: dict, cached_statistics_path: Path | str | None = None) -> None:
        """
        Merge multiple metadatas into one and set the transforms with the merged metadata.

        Args:
            metadata_config (dict): Configuration for the metadata.
                "percentile_mixing_method": The method to mix the percentiles, either "weighted_average" or "min_max".
                    weighted_average: Use the weighted average of the percentiles using the weight used in sampling the datasets.
                    min_max: Use the min of the 1st percentile and max of the 99th percentile.
        """
        # If cached path is provided, try to load and apply
        if cached_statistics_path is not None:
            try:
                cached_stats = self.load_merged_statistics(cached_statistics_path)
                self.apply_cached_statistics(cached_stats)
                return
            except (FileNotFoundError, KeyError, ValidationError) as e:
                print(f"Failed to load cached statistics: {e}")
                print("Falling back to computing statistics from scratch...")

        self.tag = EmbodimentTag.NEW_EMBODIMENT.value
        self.merged_metadata: dict[str, DatasetMetadata] = {}
        # Group metadata by tag
        all_metadatas: dict[str, list[DatasetMetadata]] = {}
        all_weights: dict[str, list[float]] = {}
        for dataset, weight in zip(self.datasets, self.dataset_sampling_weights.tolist()):
            if dataset.tag not in all_metadatas:
                all_metadatas[dataset.tag] = []
                all_weights[dataset.tag] = []
            all_metadatas[dataset.tag].append(dataset.metadata)
            # merge_metadata receives tag-local metadata; use the matching
            # tag-local sampling weights so mean/std are merged with the same
            # relative dataset probabilities used by this tag.
            all_weights[dataset.tag].append(weight)
        for tag, metadatas in all_metadatas.items():
            self.merged_metadata[tag] = self.merge_metadata(
                metadatas=metadatas,
                dataset_sampling_weights=all_weights[tag],
                percentile_mixing_method=metadata_config["percentile_mixing_method"],
            )
        for dataset in self.datasets:
            dataset.set_transforms_metadata(self.merged_metadata[dataset.tag])

    def save_dataset_statistics(self, save_path: Path | str, format: str = "json") -> None:
        """
        Save merged dataset statistics to specified path in the required format.
        Only includes statistics for keys that are actually used in the datasets.
        Gripper-related keys will be placed at the end.

        Args:
            save_path (Path | str): Path to save the statistics file
            format (str): Save format, currently only supports "json"
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Canonical 80-D mode: stats are laid out by globally-unique slot,
        # not by per-embodiment key. Diverge from the legacy path entirely.
        if is_action_alignment_enabled():
            return self._save_dataset_statistics_canonical(save_path, format=format)

        # Build the data structure to save
        statistics_data = {}

        # Collect actually used keys from all datasets
        all_used_action_keys = []
        all_used_state_keys = []

        for dataset in self.datasets:
            used_action_keys, used_state_keys = get_used_modality_keys(dataset.modality_keys)
            for used_action_key in used_action_keys:
                if used_action_key not in all_used_action_keys:
                    all_used_action_keys.append(used_action_key)
            for used_state_key in used_state_keys:
                if used_state_key not in all_used_state_keys:
                    all_used_state_keys.append(used_state_key)

        # Organize statistics by tag
        for tag, merged_metadata in self.merged_metadata.items():
            tag_stats = {}

            # Process action statistics
            if hasattr(merged_metadata.statistics, 'action') and merged_metadata.statistics.action:
                action_stats = merged_metadata.statistics.action

                # Filter and reorder keys - iterate in all_used_action_keys order
                non_gripper_keys = []
                gripper_keys = []

                for key in all_used_action_keys:
                    if key in action_stats:
                        non_gripper_keys.append(key)

                reordered_keys = non_gripper_keys + gripper_keys

                filtered_action_stats = {}
                for key in reordered_keys:
                    filtered_action_stats[key] = action_stats[key]

                if filtered_action_stats:

                    combined_action_stats = combine_modality_stats(filtered_action_stats)

                    mask = generate_action_mask_for_used_keys(
                        merged_metadata.modalities.action, filtered_action_stats.keys()
                    )
                    combined_action_stats["mask"] = mask

                    tag_stats["action"] = combined_action_stats

                    
                    ### 相对动作加入统计值中（检查各数据集是否启用）
                    # Check if any dataset for this tag has relative action enabled
                    any_dataset_has_relative_action = any(
                        dataset.enable_relative_action 
                        for dataset in self.datasets 
                        if dataset.tag == tag
                    )
                    
                    if any_dataset_has_relative_action:
                        action_config = MODALITY_CONFIGS[tag]["action"]
                        if action_config.action_configs is not None:
                            relative_action_keys = [
                                key
                                for key, action_config in zip(action_config.modality_keys, action_config.action_configs)
                                if action_config.rep == ActionRepresentation.RELATIVE
                            ]
                            # Check if relative_action statistics exist
                            if hasattr(merged_metadata.statistics, 'relative_action') and merged_metadata.statistics.relative_action:
                                relative_action_stats = merged_metadata.statistics.relative_action
                                for key in relative_action_keys:
                                    if key in relative_action_stats:
                                        # Convert DatasetStatisticalValues to dict for JSON serialization
                                        stats_obj = relative_action_stats[key]
                                        stats_dict = {
                                            "mean": stats_obj.mean.tolist() if hasattr(stats_obj.mean, 'tolist') else stats_obj.mean,
                                            "std": stats_obj.std.tolist() if hasattr(stats_obj.std, 'tolist') else stats_obj.std,
                                            "max": stats_obj.max.tolist() if hasattr(stats_obj.max, 'tolist') else stats_obj.max,
                                            "min": stats_obj.min.tolist() if hasattr(stats_obj.min, 'tolist') else stats_obj.min,
                                            "q01": stats_obj.q01.tolist() if hasattr(stats_obj.q01, 'tolist') else stats_obj.q01,
                                            "q99": stats_obj.q99.tolist() if hasattr(stats_obj.q99, 'tolist') else stats_obj.q99,
                                        }
                                        tag_stats[f"relative_action.{key}"] = stats_dict

            # Process state statistics
            if hasattr(merged_metadata.statistics, 'state') and merged_metadata.statistics.state:
                state_stats = merged_metadata.statistics.state

                # Filter and reorder keys - iterate in all_used_state_keys order
                # Filter and reorder keys - iterate in all_used_state_keys order
                non_gripper_keys = []
                gripper_keys = []

                for key in all_used_state_keys:
                    if key in state_stats:
                        non_gripper_keys.append(key)

                reordered_keys = non_gripper_keys + gripper_keys

                filtered_state_stats = {}
                for key in reordered_keys:
                    filtered_state_stats[key] = state_stats[key]

                if filtered_state_stats:
                    combined_state_stats = combine_modality_stats(filtered_state_stats)
                    tag_stats["state"] = combined_state_stats

            # Add dataset counts
            tag_stats.update(self._get_dataset_counts(tag))

            statistics_data[tag] = tag_stats

        # Save file
        if format.lower() == "json":
            if not str(save_path).endswith('.json'):
                save_path = save_path.with_suffix('.json')
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(statistics_data, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported format: {format}. Currently only 'json' is supported.")

        print(f"Merged dataset statistics saved to: {save_path}")
        print(f"Used action keys (reordered): {list(all_used_action_keys)}")
        print(f"Used state keys (reordered): {list(all_used_state_keys)}")


    def _save_dataset_statistics_canonical(
        self, save_path: "Path", *, format: str = "json"
    ) -> None:
        """Canonical 80-D variant of save_dataset_statistics.

        Output JSON shape (per embodiment tag):

            tag_stats = {
              "action": {
                "mean": [80 floats],
                "std":  [80 floats],
                "min":  [80 floats],
                "max":  [80 floats],
                "q01":  [80 floats],
                "q99":  [80 floats],
                "mask": [80 bools],          # True on filled slot dims
                "slot_names": [80 strings],  # canonical slot name per dim
              },
              "state": {...},                # same layout for state
              "num_transitions": int,
              "num_trajectories": int,
            }

        Slot regions not filled by any dataset for this embodiment receive
        placeholder stats (mean=0, std=1, min=-1, max=1, q01=-1, q99=1) and
        mask=False, so downstream normalization never divides by zero and
        gradient masking aligns with what reaches the model.
        """
        statistics_data: dict = {}

        # Per-tag, walk each dataset that belongs to this tag and gather its
        # canonical slot map together with the per-key stats produced by
        # merge_metadata.
        for tag, merged_metadata in self.merged_metadata.items():
            datasets_for_tag = [d for d in self.datasets if d.tag == tag]
            tag_stats: dict = {}

            for modality_name, dim, slot_attr in (
                ("action", CANONICAL_ACTION_DIM, "action_canonical_slots"),
                ("state",  CANONICAL_STATE_DIM,  "state_canonical_slots"),
            ):
                # Initialize 80-D placeholder layout.
                stats_arr = {
                    "mean": np.zeros(dim, dtype=np.float64),
                    "std":  np.ones(dim,  dtype=np.float64),
                    "min":  -np.ones(dim, dtype=np.float64),
                    "max":  np.ones(dim,  dtype=np.float64),
                    "q01":  -np.ones(dim, dtype=np.float64),
                    "q99":  np.ones(dim,  dtype=np.float64),
                }
                mask = np.zeros(dim, dtype=bool)
                slot_names = [""] * dim

                modality_stats = getattr(merged_metadata.statistics, modality_name, None) or {}

                for dataset in datasets_for_tag:
                    concat_tf = self._find_concat_transform(dataset)
                    if concat_tf is None:
                        continue
                    slot_map = getattr(concat_tf, slot_attr, None) or {}
                    for full_key, slot_name in slot_map.items():
                        slot = CanonicalSlot[slot_name] if isinstance(slot_name, str) else slot_name
                        # full_key format: "action.foo" / "state.bar" -> "foo" / "bar"
                        sub_key = full_key.split(".", 1)[1] if "." in full_key else full_key
                        if sub_key not in modality_stats:
                            continue
                        sk_stats = modality_stats[sub_key]
                        # Each stat is shape (d_src,). Pull the first
                        # min(d_src, slot.size) dims into the slot region.
                        for name in ("mean", "std", "min", "max", "q01", "q99"):
                            val = np.asarray(getattr(sk_stats, name), dtype=np.float64).reshape(-1)
                            n_dim = min(val.shape[0], slot.size)
                            stats_arr[name][slot.start : slot.start + n_dim] = val[:n_dim]
                        n_filled = min(slot.size, np.asarray(sk_stats.mean).reshape(-1).shape[0])
                        mask[slot.start : slot.start + n_filled] = True
                        for j in range(n_filled):
                            slot_names[slot.start + j] = slot.spec.name

                tag_stats[modality_name] = {
                    "mean": stats_arr["mean"].tolist(),
                    "std":  stats_arr["std"].tolist(),
                    "min":  stats_arr["min"].tolist(),
                    "max":  stats_arr["max"].tolist(),
                    "q01":  stats_arr["q01"].tolist(),
                    "q99":  stats_arr["q99"].tolist(),
                    "mask": mask.tolist(),
                    "slot_names": slot_names,
                }

                # ---- also persist per-canonical-dim normalization mode ----
                # Look up the DataConfig class for this tag and read its
                # entry in _NORMALIZATION_MODE_MAP. Downstream inference can
                # then reverse-normalize per dim without needing to import
                # the same DataConfig class or trust that the training-side
                # map has not been edited since ckpt save. Slots not owned
                # by any dataset key stay as "" (placeholder).
                norm_modes_by_dim = [""] * dim
                try:
                    from demottt._vendor.starvla.dataloader.gr00t_lerobot.data_config import (
                        ROBOT_TYPE_CONFIG_MAP, _NORMALIZATION_MODE_MAP,
                    )
                    cfg_obj = ROBOT_TYPE_CONFIG_MAP.get(tag)
                    cls_name = type(cfg_obj).__name__ if cfg_obj is not None else None
                    modes_for_class = _NORMALIZATION_MODE_MAP.get(cls_name, {}) if cls_name else {}
                    for dataset in datasets_for_tag:
                        concat_tf = self._find_concat_transform(dataset)
                        if concat_tf is None:
                            continue
                        slot_map = getattr(concat_tf, slot_attr, None) or {}
                        for full_key, slot_name in slot_map.items():
                            slot = CanonicalSlot[slot_name] if isinstance(slot_name, str) else slot_name
                            mode_for_key = modes_for_class.get(full_key)
                            if mode_for_key is None:
                                continue
                            n_fill = slot.size
                            for j in range(n_fill):
                                norm_modes_by_dim[slot.start + j] = str(mode_for_key)
                except Exception as _e:
                    print(f"[save_dataset_statistics] norm_modes capture failed for tag={tag}: {_e}")
                tag_stats[modality_name]["norm_modes"] = norm_modes_by_dim

            # ---- relative_action canonical stats (state-relative EEF) ------
            # If any dataset in this tag has non-empty relative_action stats,
            # scatter them into a canonical CANONICAL_ACTION_DIM vector at the
            # LEFT_EEF_POSE / RIGHT_EEF_POSE slot positions. This mirrors the
            # in-memory canonical scatter that RelativeActionTransform +
            # StateActionTransform(relative_action_keys=...) apply at
            # training time; without this block the saved dataset_statistics
            # json only carries ABSOLUTE action stats, and downstream
            # inference has no way to unnormalize relative actions back to
            # physical units.
            # --- feature switch: keep per-step (H, D) relative stats -------
            # When enabled, relative_action stats are saved to the json as a
            # 2-D (H, CANONICAL_ACTION_DIM) tensor (one row per action-horizon
            # step) instead of the legacy over-horizon-collapsed 1-D
            # (CANONICAL_ACTION_DIM,) vector. Downstream Normalizer._forward_2d /
            # inverse and _slice_relative_stats already handle 2-D. Default
            # False preserves the old 1-D behaviour for backward compatibility.
            _perstep_rel = False
            _rel_H = None
            try:
                for _ds in datasets_for_tag:
                    _cfg = getattr(_ds, "data_cfg", None) or {}
                    if bool(_cfg.get("enable_perstep_relative_stats", False)):
                        _perstep_rel = True
                        break
            except Exception as _e:
                print(f"[save_dataset_statistics] perstep switch read failed: {_e}")
            if _perstep_rel:
                # Infer H from the first available 2-D relative stat.
                _merged_rel_probe = getattr(merged_metadata.statistics, "relative_action", None) or {}
                for _v in _merged_rel_probe.values():
                    _m = np.asarray(getattr(_v, "mean", None))
                    if _m.ndim == 2:
                        _rel_H = int(_m.shape[0])
                        break
                if _rel_H is None:
                    print("[save_dataset_statistics] perstep requested but no 2-D "
                          "relative stats found; falling back to 1-D.")
                    _perstep_rel = False

            if _perstep_rel:
                rel_stats_arr = {
                    "mean": np.zeros((_rel_H, CANONICAL_ACTION_DIM), dtype=np.float64),
                    "std":  np.ones((_rel_H, CANONICAL_ACTION_DIM),  dtype=np.float64),
                    "min":  -np.ones((_rel_H, CANONICAL_ACTION_DIM), dtype=np.float64),
                    "max":  np.ones((_rel_H, CANONICAL_ACTION_DIM),  dtype=np.float64),
                    "q01":  -np.ones((_rel_H, CANONICAL_ACTION_DIM), dtype=np.float64),
                    "q99":  np.ones((_rel_H, CANONICAL_ACTION_DIM),  dtype=np.float64),
                }
            else:
                rel_stats_arr = {
                    "mean": np.zeros(CANONICAL_ACTION_DIM, dtype=np.float64),
                    "std":  np.ones(CANONICAL_ACTION_DIM,  dtype=np.float64),
                    "min":  -np.ones(CANONICAL_ACTION_DIM, dtype=np.float64),
                    "max":  np.ones(CANONICAL_ACTION_DIM,  dtype=np.float64),
                    "q01":  -np.ones(CANONICAL_ACTION_DIM, dtype=np.float64),
                    "q99":  np.ones(CANONICAL_ACTION_DIM,  dtype=np.float64),
                }
            rel_mask = np.zeros(CANONICAL_ACTION_DIM, dtype=bool)
            rel_slot_names = [""] * CANONICAL_ACTION_DIM
            has_rel = False
            merged_rel = getattr(merged_metadata.statistics, "relative_action", None) or {}
            if merged_rel:
                for dataset in datasets_for_tag:
                    concat_tf = self._find_concat_transform(dataset)
                    if concat_tf is None:
                        continue
                    slot_map = getattr(concat_tf, "action_canonical_slots", None) or {}
                    for full_key, slot_name in slot_map.items():
                        # Only EEF slots are state-relative.
                        if slot_name not in ("LEFT_EEF_POSE", "RIGHT_EEF_POSE"):
                            continue
                        slot = CanonicalSlot[slot_name] if isinstance(slot_name, str) else slot_name
                        sub_key = full_key.split(".", 1)[1] if "." in full_key else full_key
                        if sub_key not in merged_rel:
                            continue
                        sk_stats = merged_rel[sub_key]
                        # relative_action stats are stored 2-D over the action
                        # horizon (H, D). Downstream loaders (Normalizer._forward_2d)
                        # handle the 2-D case, so we should NOT collapse them.
                        # For the compact CANONICAL_ACTION_DIM view we store the
                        # over-horizon mean/min/max/q01/q99 so a 1-D-oriented
                        # consumer still gets a usable single-vector view.
                        for name in ("mean", "std", "min", "max", "q01", "q99"):
                            raw = np.asarray(getattr(sk_stats, name), dtype=np.float64)
                            if _perstep_rel:
                                # Preserve per-step: scatter (H, d_src) into
                                # (H, CANONICAL_ACTION_DIM) at the slot columns.
                                raw2d = raw if raw.ndim == 2 else np.broadcast_to(
                                    raw.reshape(1, -1), (_rel_H, raw.reshape(-1).shape[0])
                                )
                                n_dim = min(raw2d.shape[1], slot.size)
                                rel_stats_arr[name][:, slot.start : slot.start + n_dim] = raw2d[:, :n_dim]
                            else:
                                if raw.ndim == 2:
                                    if name in ("min", "q01"):
                                        val = raw.min(axis=0)
                                    elif name in ("max", "q99"):
                                        val = raw.max(axis=0)
                                    else:  # mean / std
                                        val = raw.mean(axis=0)
                                else:
                                    val = raw.reshape(-1)
                                n_dim = min(val.shape[0], slot.size)
                                rel_stats_arr[name][slot.start : slot.start + n_dim] = val[:n_dim]
                        # mask width = min(sub_key dim, slot capacity)
                        n_filled = min(
                            slot.size,
                            np.asarray(sk_stats.mean).reshape(-1).shape[0]
                            if np.asarray(sk_stats.mean).ndim == 1
                            else np.asarray(sk_stats.mean).shape[-1],
                        )
                        rel_mask[slot.start : slot.start + n_filled] = True
                        for j in range(n_filled):
                            rel_slot_names[slot.start + j] = slot_name
                        has_rel = True

            if has_rel:
                tag_stats["relative_action"] = {
                    "mean": rel_stats_arr["mean"].tolist(),
                    "std":  rel_stats_arr["std"].tolist(),
                    "min":  rel_stats_arr["min"].tolist(),
                    "max":  rel_stats_arr["max"].tolist(),
                    "q01":  rel_stats_arr["q01"].tolist(),
                    "q99":  rel_stats_arr["q99"].tolist(),
                    "mask": rel_mask.tolist(),
                    "slot_names": rel_slot_names,
                }

            tag_stats.update(self._get_dataset_counts(tag))
            statistics_data[tag] = tag_stats

        if format.lower() == "json":
            if not str(save_path).endswith(".json"):
                save_path = save_path.with_suffix(".json")
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(statistics_data, f, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported format: {format}. Currently only 'json' is supported.")

        first_tag_stats = next(iter(statistics_data.values()), {})
        canonical_dim = len(first_tag_stats.get("state", {}).get("mean", []))
        print(f"Canonical {canonical_dim}-D dataset statistics saved to: {save_path}")

    @staticmethod
    def _find_concat_transform(dataset) -> "ConcatTransform | None":
        """Locate the ConcatTransform inside this dataset's transform stack."""
        composed = getattr(dataset, "transforms", None)
        if composed is None:
            return None
        for tf in getattr(composed, "transforms", []) or []:
            if tf.__class__.__name__ == "ConcatTransform":
                return tf
        return None

    def _combine_modality_stats(self, modality_stats: dict) -> dict:
        """Backward compatibility wrapper."""
        return combine_modality_stats(modality_stats)

    def _generate_action_mask_for_used_keys(self, action_modalities: dict, used_action_keys_ordered) -> list[bool]:
        """Backward compatibility wrapper."""
        return generate_action_mask_for_used_keys(action_modalities, used_action_keys_ordered)

    def _get_dataset_counts(self, tag: str) -> dict:
        """
        Get dataset count information for specified tag.
        
        Args:
            tag (str): embodiment tag
            
        Returns:
            dict: Dictionary containing num_transitions and num_trajectories
        """
        num_transitions = 0
        num_trajectories = 0

        # Count dataset information belonging to this tag
        for dataset in self.datasets:
            if dataset.tag == tag:
                num_transitions += len(dataset)
                num_trajectories += len(dataset.trajectory_ids)

        return {
            "num_transitions": num_transitions,
            "num_trajectories": num_trajectories
        }

    @classmethod
    def load_merged_statistics(cls, load_path: Path | str) -> dict:
        """
        Load merged dataset statistics from file.
        
        Args:
            load_path (Path | str): Path to the statistics file
            
        Returns:
            dict: Dictionary containing merged statistics
        """
        load_path = Path(load_path)
        if not load_path.exists():
            raise FileNotFoundError(f"Statistics file not found: {load_path}")

        if load_path.suffix.lower() == '.json':
            with open(load_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        elif load_path.suffix.lower() == '.pkl':
            import pickle
            with open(load_path, 'rb') as f:
                return pickle.load(f)
        else:
            raise ValueError(f"Unsupported file format: {load_path.suffix}")

    def apply_cached_statistics(self, cached_statistics: dict) -> None:
        """
        Apply cached statistics to avoid recomputation.
        
        Args:
            cached_statistics (dict): Statistics loaded from file
        """
        # Validate that cached statistics match current datasets
        if "metadata" in cached_statistics:
            cached_dataset_names = set(cached_statistics["metadata"]["dataset_names"])
            current_dataset_names = set(dataset.dataset_name for dataset in self.datasets)

            if cached_dataset_names != current_dataset_names:
                print("Warning: Cached statistics dataset names don't match current datasets.")
                print(f"Cached: {cached_dataset_names}")
                print(f"Current: {current_dataset_names}")
                return

        # Apply cached statistics
        self.merged_metadata = {}
        for tag, stats_data in cached_statistics.items():
            if tag == "metadata":  # Skip metadata field
                continue

            # Convert back to DatasetMetadata format
            metadata_dict = {
                "embodiment_tag": tag,
                "statistics": {
                    "action": {},
                    "state": {}
                },
                "modalities": {}
            }

            # Convert action statistics back
            if "action" in stats_data:
                action_data = stats_data["action"]
                # This is simplified - you may need to split back to sub-keys
                metadata_dict["statistics"]["action"] = action_data

            # Convert state statistics back
            if "state" in stats_data:
                state_data = stats_data["state"]
                metadata_dict["statistics"]["state"] = state_data

            self.merged_metadata[tag] = DatasetMetadata.model_validate(metadata_dict)

        # Update transforms metadata for each dataset
        for dataset in self.datasets:
            if dataset.tag in self.merged_metadata:
                dataset.set_transforms_metadata(self.merged_metadata[dataset.tag])

        print(f"Applied cached statistics for {len(self.merged_metadata)} embodiment tags.")
