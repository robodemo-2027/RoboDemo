#!/usr/bin/env python
"""
Calculate dataset statistics for LeRobot datasets.
Note: Please update the `gr00t/configs/data/embodiment_configs.py` file with the correct modality configurations for the dataset you are using before running this script.

Usage:
    python gr00t/data/stats.py <dataset_path> <embodiment_tag>

Args:
    dataset_path: Path to the dataset.
    embodiment_tag: Embodiment tag to use to load modality configurations from `gr00t/configs/data/embodiment_configs.py`.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_configs import MODALITY_CONFIGS
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.lerobot_episode_loader import LeRobotEpisodeLoader
from demottt._vendor.starvla.dataloader.gr00t_lerobot.state_action.action_chunking import EndEffectorActionChunk, JointActionChunk
from demottt._vendor.starvla.dataloader.gr00t_lerobot.state_action.pose import EndEffectorPose, JointPose
from demottt._vendor.starvla.dataloader.gr00t_lerobot.state_action.batch_ops import (
    compute_relative_xyz_rotvec_chunks,
    to_nvwa_reference_frame_xyz_rotvec,
    to_world_frame_xyz_rotvec,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.rotation_align import unwrap_rotvec_sequence
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.types import ActionFormat, ActionRepresentation, ActionType, ModalityConfig
from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.utils import to_json_serializable
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.camera_quality import (
    CAMERA_FILTER_VERSION,
    CameraFilterConfig,
)


LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_STATS_FILENAME = "meta/stats.json"
# Legacy filename kept for backward-compat migration only. New runs write to
# the versioned filename returned by _versioned_stats_filename() so different
# (action_horizon, reference_index, action_format) configurations coexist
# without silently overwriting each other.
LEGACY_REL_STATS_FILENAME = "meta/relative_stats.json"
LE_ROBOT_REL_STATS_FILENAME = LEGACY_REL_STATS_FILENAME  # exported for backwards compatibility
# v3: relative EEF stats may now be computed in the first-frame (C0) camera
# frame for moving-camera (handpose) datasets. The signature carries a
# camera_corrected flag so uncorrected v2 files are never silently reused.
# v4: fixed the camera-corrected relative math -- the per-window state
# reference is now also mapped to the common frame (previously only the
# actions were, leaving ref in its raw per-window camera frame, which made
# a_rel[ref] != 0 for base != 0). v3 camcorr files are numerically wrong and
# are invalidated by this version bump.
REL_STATS_META_VERSION = 4


def _fmt_slug(action_format: "ActionFormat") -> str:
    """action_format enum -> filename-safe slug."""
    v = action_format.value if hasattr(action_format, "value") else str(action_format)
    return v.replace("+", "-")


def _delta_slug(action_delta_indices: list[int]) -> str:
    if not action_delta_indices:
        return "dempty"
    if len(action_delta_indices) == 1:
        return f"d{action_delta_indices[0]}"
    diffs = np.diff(action_delta_indices)
    if np.all(diffs == diffs[0]):
        return f"d{action_delta_indices[0]}-{action_delta_indices[-1]}s{int(diffs[0])}"
    return "d" + "-".join(str(int(i)) for i in action_delta_indices)


def _versioned_stats_filename(
    action_horizon: int,
    reference_index: int,
    action_format: "ActionFormat",
    action_delta_indices: list[int],
    camera_corrected: bool = False,
    camera_pose_convention: str | None = None,
) -> str:
    """meta/relative_action_stats__H{H}_ref{r}_{fmt}_{deltas}[_camcorr].json"""
    camcorr = "_camcorr" if camera_corrected else ""
    if camera_pose_convention == "nvwa_c0_from_ck_v2":
        camcorr = "_camcorr-nvwa-v2"
    return (
        f"meta/relative_action_stats__H{action_horizon}"
        f"_ref{reference_index}_{_fmt_slug(action_format)}"
        f"_{_delta_slug(action_delta_indices)}{camcorr}.json"
    )


def _build_meta_signature(
    action_horizon,
    reference_index,
    action_format,
    d_per_key,
    action_delta_indices,
    rotvec_continuity,
    camera_corrected=False,
    camera_pose_convention=None,
):
    signature = {
        "version": REL_STATS_META_VERSION,
        "action_horizon": int(action_horizon),
        "action_delta_indices": [int(i) for i in action_delta_indices],
        "reference_index": int(reference_index),
        "action_format": action_format.value if hasattr(action_format, "value") else str(action_format),
        "d_per_key": {k: int(v) for k, v in d_per_key.items()},
        "rotvec_continuity": bool(rotvec_continuity),
        "camera_corrected": bool(camera_corrected),
        "camera_pose_convention": camera_pose_convention,
    }
    if camera_corrected:
        signature["camera_filter_version"] = CAMERA_FILTER_VERSION
        signature["camera_filter"] = CameraFilterConfig().to_dict()
    return signature


def _stats_meta_matches(existing_meta: dict, expected_meta: dict) -> tuple[bool, str]:
    """Return (matches, reason). reason is empty when matches=True."""
    if not existing_meta:
        return False, "existing file has no _meta signature (legacy format)"
    for k in (
        "version",
        "action_horizon",
        "action_delta_indices",
        "reference_index",
        "action_format",
        "rotvec_continuity",
        "camera_corrected",
        "camera_pose_convention",
    ):
        if existing_meta.get(k) != expected_meta.get(k):
            return False, f"{k} mismatch: existing={existing_meta.get(k)!r} expected={expected_meta.get(k)!r}"
    if expected_meta.get("camera_corrected") and existing_meta.get(
        "camera_filter_version"
    ) != expected_meta.get("camera_filter_version"):
        return False, (
            "camera_filter_version mismatch: "
            f"existing={existing_meta.get('camera_filter_version')!r} "
            f"expected={expected_meta.get('camera_filter_version')!r}"
        )
    if expected_meta.get("camera_corrected") and existing_meta.get(
        "camera_filter"
    ) != expected_meta.get("camera_filter"):
        return False, (
            "camera_filter mismatch: "
            f"existing={existing_meta.get('camera_filter')!r} "
            f"expected={expected_meta.get('camera_filter')!r}"
        )
    exp_dpk = expected_meta.get("d_per_key", {})
    got_dpk = existing_meta.get("d_per_key", {})
    for k, v in exp_dpk.items():
        if got_dpk.get(k) != v:
            return False, f"d_per_key[{k}] mismatch: existing={got_dpk.get(k)!r} expected={v!r}"
    return True, ""


def calculate_dataset_statistics(
    parquet_paths: list[Path], features: list[str] | None = None
) -> dict[str, dict[str, float]]:
    """Calculate the dataset statistics of all columns for a list of parquet files.

    Args:
        parquet_paths (list[Path]): List of paths to parquet files to process.
        features (list[str] | None): List of feature names to compute statistics for.
            If None, computes statistics for all columns in the data.

    Returns:
        dict[str, DatasetStatisticalValues]: Dictionary mapping feature names to their
            statistical values (mean, std, min, max, q01, q99).
    """
    # Dataset statistics
    all_low_dim_data_list = []
    # Collect all the data
    for parquet_path in tqdm(
        sorted(list(parquet_paths)),
        desc="Collecting all parquet files...",
    ):
        # Load the parquet file
        parquet_data = pd.read_parquet(parquet_path)
        parquet_data = parquet_data
        all_low_dim_data_list.append(parquet_data)
    all_low_dim_data = pd.concat(all_low_dim_data_list, axis=0)
    # Compute dataset statistics
    dataset_statistics = {}
    if features is None:
        features = list(all_low_dim_data.columns)
    for le_modality in features:
        print(f"Computing statistics for {le_modality}...")
        np_data = np.vstack(
            [np.asarray(x, dtype=np.float32) for x in all_low_dim_data[le_modality]]
        )
        dataset_statistics[le_modality] = dict(
            mean=np.mean(np_data, axis=0).tolist(),
            std=np.std(np_data, axis=0).tolist(),
            min=np.min(np_data, axis=0).tolist(),
            max=np.max(np_data, axis=0).tolist(),
            q01=np.quantile(np_data, 0.01, axis=0).tolist(),
            q99=np.quantile(np_data, 0.99, axis=0).tolist(),
        )
    return dataset_statistics


def check_stats_validity(dataset_path: Path | str, features: list[str]):
    stats_path = Path(dataset_path) / LE_ROBOT_STATS_FILENAME
    if not stats_path.exists():
        return False
    with open(stats_path, "r") as f:
        stats = json.load(f)
    for feature in features:
        if feature not in stats:
            return False
        if not isinstance(stats[feature], dict):
            return False
        for stat in ["mean", "std", "min", "max", "q01", "q99"]:
            if stat not in stats[feature]:
                return False
    return True


def generate_stats(dataset_path: Path | str):
    dataset_path = Path(dataset_path)
    print(f"Generating stats for {str(dataset_path)}")
    lowdim_features = []
    with open(dataset_path / LE_ROBOT_INFO_FILENAME, "r") as f:
        le_features = json.load(f)["features"]
    for feature in le_features:
        if "float" in le_features[feature]["dtype"]:
            lowdim_features.append(feature)
    if check_stats_validity(dataset_path, lowdim_features):
        return

    parquet_files = list(dataset_path.glob(LE_ROBOT_DATA_FILENAME))
    stats = calculate_dataset_statistics(parquet_files, lowdim_features)
    stats_path = dataset_path / LE_ROBOT_STATS_FILENAME
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=4)


def _effective_delta_indices(
    base_delta_indices: list[int],
    temporal_downsample_stride: int = 1,
    action_index_shift: int = 0,
) -> list[int]:
    stride = max(1, int(temporal_downsample_stride))
    shift = max(0, int(action_index_shift))
    return [int(i) * stride + shift for i in base_delta_indices]


def _unwrap_relative_xyz_rotvec_chunks(chunks: np.ndarray) -> np.ndarray:
    out = np.asarray(chunks).copy()
    out[..., 3:6] = unwrap_rotvec_sequence(out[..., 3:6], time_axis=-2)
    return out.astype(np.float32, copy=False)


class RelativeActionLoader:
    def __init__(
        self,
        dataset_path: Path | str,
        embodiment_tag: EmbodimentTag,
        action_key: str,
        action_delta_indices: list[int] | None = None,
    ):
        self.dataset_path = Path(dataset_path)
        self.modality_configs: dict[str, ModalityConfig] = {}
        self.action_key = action_key
        # Check action config
        assert action_key in MODALITY_CONFIGS[embodiment_tag.value]["action"].modality_keys
        idx = MODALITY_CONFIGS[embodiment_tag.value]["action"].modality_keys.index(action_key)
        action_configs = MODALITY_CONFIGS[embodiment_tag.value]["action"].action_configs
        assert action_configs is not None, MODALITY_CONFIGS[embodiment_tag.value]["action"]
        self.action_config = action_configs[idx]
        if action_delta_indices is None:
            action_delta_indices = MODALITY_CONFIGS[embodiment_tag.value]["action"].delta_indices
        # When this action key lives in a per-frame moving camera frame, also
        # load the camera pose column so relative stats are computed in the
        # first-frame (C0) frame -- matching the runtime RelativeActionTransform.
        self.camera_frame_key = getattr(self.action_config, "camera_frame_key", None)
        self.camera_pose_convention = getattr(
            self.action_config, "camera_pose_convention", None
        )
        # Robustness: if the config asks for a camera frame key but THIS dataset
        # does not declare it in modality.json (e.g. an older agibot export
        # without camera_pos), fall back to static -- no correction, plain
        # (non-_camcorr) stats -- instead of failing to load the column. Mirrors
        # the runtime loader/transform "missing camera_pos => static" behavior.
        if self.camera_frame_key is not None:
            modality_json = self.dataset_path / "meta" / "modality.json"
            declared = False
            try:
                with open(modality_json, "r") as f:
                    _mj = json.load(f)
                declared = self.camera_frame_key in _mj.get("action", {})
            except (FileNotFoundError, ValueError):
                declared = False
            if not declared:
                print(
                    f"[RelativeActionLoader] {self.dataset_path.name}: camera_frame_key="
                    f"'{self.camera_frame_key}' not in modality.json action keys; "
                    "treating camera as static (no correction)."
                )
                self.camera_frame_key = None
        action_modality_keys = [action_key]
        if self.camera_frame_key is not None:
            action_modality_keys.append(self.camera_frame_key)
        self.modality_configs["action"] = ModalityConfig(
            delta_indices=[int(i) for i in action_delta_indices],
            modality_keys=action_modality_keys,
        )
        # Check state config
        state_key = self.action_config.state_key or action_key
        assert state_key in MODALITY_CONFIGS[embodiment_tag.value]["state"].modality_keys
        self.modality_configs["state"] = ModalityConfig(
            delta_indices=MODALITY_CONFIGS[embodiment_tag.value]["state"].delta_indices,
            modality_keys=[state_key],
        )
        # Check state-action consistency
        assert self.modality_configs["state"].delta_indices[-1] <= self.modality_configs["action"].delta_indices[0], (
            f"State reference delta {self.modality_configs['state'].delta_indices[-1]} must not be after "
            f"the first action delta {self.modality_configs['action'].delta_indices[0]}"
        )
        self.loader = LeRobotEpisodeLoader(dataset_path, self.modality_configs)

    def load_relative_actions(self, trajectory_id: int) -> list[np.ndarray]:
        df = self.loader[trajectory_id]

        # OPTIMIZATION: Extract columns once and convert to numpy arrays
        # This eliminates repeated DataFrame.__getitem__ and Series.__getitem__ calls
        if self.action_config.state_key is not None:
            state_key = f"state.{self.action_config.state_key}"
        else:
            state_key = f"state.{self.action_key}"
        action_key = f"action.{self.action_key}"

        # Convert to numpy arrays once - this is much faster than repeated pandas access
        state_data = df[state_key].values  # Shape: (episode_length, joint_dim)
        action_data = df[action_key].values  # Shape: (episode_length, joint_dim)

        # Normalise potential object-dtype columns to a proper (T, D) float array.
        # pandas returns dtype=object when the parquet column holds numpy arrays
        # as its elements. Stacking eagerly here means the rest of the function
        # can assume regular 2-D arrays.
        def _densify(x: np.ndarray) -> np.ndarray:
            if x.dtype != object:
                return x
            return np.stack([np.asarray(e) for e in x.flat if isinstance(e, np.ndarray)])
        state_data = _densify(state_data)
        action_data = _densify(action_data)

        usable_length = len(df) - self.modality_configs["action"].delta_indices[-1]
        action_delta_indices = np.array(self.modality_configs["action"].delta_indices, dtype=np.int64)
        state_ref_offset = self.modality_configs["state"].delta_indices[-1]

        # --- FAST PATH: EEF + XYZ_ROTVEC. This is by far the hot case
        # (agibot_genie1_subtask, handpose_nvwa, robocoin_*, ...). One
        # vectorised call over the whole episode replaces T*H Python-level
        # scipy Rotation objects. Numerically identical to the slow path
        # (see tests/test_batch_ops.py: max|diff| = 0 for both xyz and
        # rotvec halves).
        if (
            self.action_config.type == ActionType.EEF
            and self.action_config.format == ActionFormat.XYZ_ROTVEC
        ):
            assert state_data.shape[1] == 6, (
                f"Expected 6D state (xyz+rotvec), got {state_data.shape[1]}D"
            )
            assert action_data.shape[1] == 6, (
                f"Expected 6D action (xyz+rotvec), got {action_data.shape[1]}D"
            )
            # Moving-camera (handpose) correction. The relative pose
            # inv(T_ref) @ T_abs is frame-invariant, so it is correct to express
            # BOTH the action poses and the per-window state reference in one
            # common frame (the episode first frame C0) before the relative
            # computation. The critical requirement -- the bug this fixes -- is
            # that the state reference must be corrected TOO: correcting only the
            # actions left ref in its raw per-window camera frame C_{base+i},
            # which is a different frame from the C0-mapped actions, so
            # a_rel[ref] was not 0 for base != 0. Here both action_data and refs
            # are mapped to C0 (base_camera_pos=None), keeping them frame-
            # consistent for every sliding window. Runtime RelativeActionTransform
            # produces identical relative actions (it maps to C_base instead of
            # C0, but the relative result is the same up to float eps).
            if self.camera_frame_key is not None:
                camera_data = _densify(df[f"action.{self.camera_frame_key}"].values)
                assert camera_data.shape[1] == 7, (
                    f"Expected 7D camera_pos (xyz+quat_xyzw), got {camera_data.shape[1]}D"
                )
                camera_transform = (
                    to_nvwa_reference_frame_xyz_rotvec
                    if self.camera_pose_convention == "nvwa_c0_from_ck_v2"
                    else to_world_frame_xyz_rotvec
                )
                action_data = camera_transform(action_data, camera_data)
                # Correct the reference (state) poses to C0 as well, using the
                # camera pose at each ref frame. refs come from state_data at
                # rows [state_ref_offset : state_ref_offset+usable_length]; the
                # matching camera rows are the same slice of camera_data.
                ref_cam = camera_data[state_ref_offset : state_ref_offset + usable_length]
                refs_raw = state_data[state_ref_offset : state_ref_offset + usable_length]
                refs = camera_transform(refs_raw, ref_cam)  # (M, 6) in C0
            else:
                refs = state_data[state_ref_offset : state_ref_offset + usable_length]  # (M, 6)
            # compute_relative_xyz_rotvec_chunks expects delta_indices to be
            # non-negative offsets into `action_data`. In this loader j-th
            # window uses actions[k + j] for k in delta_indices, matching.
            batched = compute_relative_xyz_rotvec_chunks(
                actions=action_data,
                refs=refs,
                delta_indices=action_delta_indices,
            )  # (M, H, 6) float32
            batched = _unwrap_relative_xyz_rotvec_chunks(batched)
            # Preserve return contract: one (H, 6) ndarray per window.
            return list(batched)

        # --- SLOW PATH: kept intact for EEF+XYZ_ROT6D and NON_EEF (joint).
        trajectories: list[np.ndarray] = []
        for i in range(usable_length):
            state_ind = state_ref_offset + i
            action_inds = action_delta_indices + i
            last_state = state_data[state_ind]
            actions = action_data[action_inds]

            if self.action_config.type == ActionType.EEF:
                # Determine rotation type based on action format
                if self.action_config.format == ActionFormat.XYZ_ROT6D:
                    # 9D: xyz (3) + rot6d (6)
                    assert len(last_state) == 9, f"Expected 9D state (xyz+rot6d), got {len(last_state)}D"
                    assert actions.shape[1] == 9, f"Expected 9D action (xyz+rot6d), got {actions.shape[1]}D"
                    rotation_type = "rot6d"
                    translation_dim = 3
                else:
                    raise ValueError(f"Unsupported action format: {self.action_config.format}")

                reference_frame = EndEffectorPose(
                    translation=last_state[:translation_dim],
                    rotation=last_state[translation_dim:],
                    rotation_type=rotation_type,
                )

                traj = EndEffectorActionChunk(
                    [
                        EndEffectorPose(
                            translation=m[:translation_dim],
                            rotation=m[translation_dim:],
                            rotation_type=rotation_type
                        )
                        for m in actions
                    ]
                ).relative_chunking(reference_frame=reference_frame)

                if self.action_config.format == ActionFormat.XYZ_ROT6D:
                    trajectories.append(np.stack([p.xyz_rot6d for p in traj.poses], dtype=np.float32))
                else:
                    raise ValueError(f"Unsupported action format: {self.action_config.format}")
            elif self.action_config.type == ActionType.NON_EEF:
                reference_frame = JointPose(last_state)
                traj = JointActionChunk([JointPose(m) for m in actions]).relative_chunking(
                    reference_frame=reference_frame
                )
                trajectories.append(np.stack([p.joints for p in traj.poses], dtype=np.float32))
            else:
                raise ValueError(f"Unknown ActionType: {self.action_config.type}")
        return trajectories

    def __len__(self) -> int:
        return len(self.loader)


def calculate_stats_for_key(
    dataset_path: Path | str,
    embodiment_tag: EmbodimentTag,
    group_key: str,
    action_delta_indices: list[int] | None = None,
    max_episodes: int = -1,
) -> dict:
    loader = RelativeActionLoader(
        dataset_path,
        embodiment_tag,
        group_key,
        action_delta_indices=action_delta_indices,
    )
    trajectories = []
    for episode_id in tqdm(range(len(loader)), desc=f"Loading trajectories for key {group_key}"):
        if max_episodes != -1 and episode_id >= max_episodes:
            break
        trajectories.extend(loader.load_relative_actions(episode_id))
    return {
        "max": np.max(trajectories, axis=0),
        "min": np.min(trajectories, axis=0),
        "q01": np.quantile(trajectories, 0.01, axis=0),
        "q99": np.quantile(trajectories, 0.99, axis=0),
        "mean": np.mean(trajectories, axis=0),
        "std": np.std(trajectories, axis=0),
    }


def generate_rel_stats(
    dataset_path: "Path | str",
    embodiment_tag: EmbodimentTag,
    max_episodes: int = -1,
    temporal_downsample_stride: int = 1,
    action_index_shift: int = 0,
) -> dict:
    """Compute (or load cached) chunk-relative action stats for one dataset.

    Storage: <dataset>/meta/relative_action_stats__H{H}_ref{ref}_{fmt}_{deltas}.json
    The filename encodes the (action_horizon, reference_index, action_format,
    effective action delta indices) tuple so different configurations coexist.
    The JSON also carries a top-level _meta signature; on load, if the signature
    does not match the current run's expected signature the file is regenerated
    (never silently reused).

    Legacy file at meta/relative_stats.json (no signature) is renamed to
    <same>.legacy on first migration and stats are recomputed under the new
    versioned name.

    Return value: dict[action_key, {min,max,q01,q99,mean,std}] usable by
    StateActionTransform. Returns {} when the tag has no MODALITY_CONFIGS
    entry (identity normalization will kick in downstream).
    """
    from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_configs import MODALITY_CONFIGS

    dataset_path = Path(dataset_path)
    if embodiment_tag.value not in MODALITY_CONFIGS:
        print(
            f"[relative_stats] embodiment_tag={embodiment_tag.value} has no MODALITY_CONFIGS "
            "entry; skipping relative stats (identity normalization used downstream)."
        )
        return {}

    action_meta = MODALITY_CONFIGS[embodiment_tag.value]["action"]
    if action_meta.action_configs is None:
        return {}

    # Collect the RELATIVE keys and their signatures. All relative keys inside a
    # given tag share the same horizon / reference / format under our convention;
    # the SE(3)-relative pipeline enforces reference_index=0 and action_format
    # matches ActionType.EEF's XYZ_ROTVEC format for now.
    relative_keys, per_key_dim, per_key_fmt = [], {}, None
    uses_rotvec_continuity = False
    camera_corrected = False
    camera_pose_conventions: set[str] = set()
    for key, cfg in zip(action_meta.modality_keys, action_meta.action_configs):
        if cfg.rep != ActionRepresentation.RELATIVE:
            continue
        relative_keys.append(key)
        uses_rotvec_continuity = uses_rotvec_continuity or (
            cfg.type == ActionType.EEF and cfg.format == ActionFormat.XYZ_ROTVEC
        )
        camera_corrected = camera_corrected or (getattr(cfg, "camera_frame_key", None) is not None)
        convention = getattr(cfg, "camera_pose_convention", None)
        if convention is not None:
            camera_pose_conventions.add(convention)
        # Dim depends on format: xyz+rotvec=6, xyz+rot6d=9, DEFAULT for joints=variable.
        if cfg.type.name == "EEF":
            per_key_dim[key] = {"XYZ_ROTVEC": 6, "XYZ_ROT6D": 9}.get(cfg.format.name, -1)
        else:
            per_key_dim[key] = -1  # joints: unknown until we peek at parquet; leave as -1 so signature ignores width
        per_key_fmt = cfg.format  # last one wins; we assume homogeneous inside a tag
    if not relative_keys:
        return {}
    if len(camera_pose_conventions) > 1:
        raise ValueError(f"Relative keys use mixed camera conventions: {camera_pose_conventions}")
    camera_pose_convention = next(iter(camera_pose_conventions), None)

    action_delta_indices = _effective_delta_indices(
        action_meta.delta_indices,
        temporal_downsample_stride=temporal_downsample_stride,
        action_index_shift=action_index_shift,
    )
    action_horizon = len(action_delta_indices)
    reference_index = 0  # matches RelativeActionTransform default in the pipeline

    expected_meta = _build_meta_signature(
        action_horizon=action_horizon,
        action_delta_indices=action_delta_indices,
        reference_index=reference_index,
        action_format=per_key_fmt,
        d_per_key=per_key_dim,
        rotvec_continuity=uses_rotvec_continuity,
        camera_corrected=camera_corrected,
        camera_pose_convention=camera_pose_convention,
    )

    versioned_rel = _versioned_stats_filename(
        action_horizon,
        reference_index,
        per_key_fmt,
        action_delta_indices,
        camera_corrected=camera_corrected,
        camera_pose_convention=camera_pose_convention,
    )
    stats_path = dataset_path / versioned_rel
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Try the versioned file first.
    if stats_path.exists():
        with open(stats_path, "r") as f:
            payload = json.load(f)
        got_meta = payload.get("_meta") if isinstance(payload, dict) else None
        matches, reason = _stats_meta_matches(got_meta or {}, expected_meta)
        if matches:
            print(f"[relative_stats] Loaded {stats_path} (signature OK: {expected_meta})")
            return {k: v for k, v in payload.items() if k != "_meta"}
        if camera_corrected:
            raise RuntimeError(
                f"[relative_stats] {stats_path} is unsafe for moving-camera "
                f"relative training ({reason}). Rebuild it with "
                "relative_action_stats/compute_offline.py; the offline tool "
                "backs up the old file before replacement."
            )
        print(f"[relative_stats] {stats_path} signature mismatch ({reason}); regenerating.")
        stats_path.unlink()

    # 2) Legacy migration: try meta/relative_stats.json without a signature.
    legacy_path = dataset_path / LEGACY_REL_STATS_FILENAME
    if legacy_path.exists():
        backup = legacy_path.with_suffix(legacy_path.suffix + ".legacy")
        try:
            legacy_path.rename(backup)
            print(
                f"[relative_stats] Legacy {legacy_path} has no signature; "
                f"renamed to {backup} and recomputing under {stats_path}."
            )
        except OSError as e:
            print(f"[relative_stats] Failed to backup legacy stats: {e}. Overwriting.")

    # Camera-aware relative statistics must apply the same physical camera
    # trajectory filter as steps_data_index_relative.pkl. The legacy serial
    # implementation below has no such filter, so fail closed instead of
    # silently writing incompatible normalization statistics.
    if camera_corrected:
        raise FileNotFoundError(
            f"Missing camera-filtered relative statistics: {stats_path}. "
            "Generate them with relative_action_stats/compute_offline.py."
        )

    # 3) Compute fresh for static-frame relative datasets.
    stats: dict = {}
    for action_key in sorted(relative_keys):
        print(f"[relative_stats] Generating {dataset_path.name} :: {embodiment_tag.value} :: {action_key}")
        stats[action_key] = calculate_stats_for_key(
            dataset_path,
            embodiment_tag,
            action_key,
            action_delta_indices=action_delta_indices,
            max_episodes=max_episodes,
        )

    payload = {"_meta": {**expected_meta,
                         "generated_at": _iso_now(),
                         "dataset_path": str(dataset_path)},
               **{k: v for k, v in stats.items()}}
    with open(stats_path, "w") as f:
        json.dump(to_json_serializable(payload), f, indent=4)
    print(f"[relative_stats] Wrote {stats_path}")
    return stats


def _iso_now() -> str:
    """Datetime as ISO-8601 with local tz (Date.now-safe alternative)."""
    import time
    lt = time.localtime()
    tz_off = -time.timezone if lt.tm_isdst == 0 else -time.altzone
    sign = "+" if tz_off >= 0 else "-"
    hh, mm = divmod(abs(tz_off) // 60, 60)
    return time.strftime("%Y-%m-%dT%H:%M:%S", lt) + f"{sign}{hh:02d}:{mm:02d}"
    


def main(
    dataset_path: Path | str,
    embodiment_tag: EmbodimentTag,
    temporal_downsample_stride: int = 1,
    action_index_shift: int = 0,
):
    generate_stats(dataset_path)
    generate_rel_stats(
        dataset_path,
        embodiment_tag,
        temporal_downsample_stride=temporal_downsample_stride,
        action_index_shift=action_index_shift,
    )


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
