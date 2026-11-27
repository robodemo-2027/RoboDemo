# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified by [Fangjing Wang/ SUST University] in [2025].
# Modification: [return raw data and suport multi-dataset mixture].
# Modified by [Jinhui YE/ HKUST University] in [2025].
# Modification: [suport topdowm processing, suport param from config].

import copy
from pathlib import Path
from typing import Sequence
from omegaconf import OmegaConf

from demottt._vendor.starvla.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from demottt._vendor.starvla.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from demottt._vendor.starvla.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_tags import ROBOT_TYPE_TO_EMBODIMENT_TAG, EmbodimentTag
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.video import VideoResizePad

def collate_fn(batch):
    return batch


VALID_CONTROL_MODES = {"joint", "ee"}
VALID_EEF_FRAMES = {"camera", "robot_base"}


def _parse_mixture_item(
    item: tuple,
) -> tuple[str, float, str, int, int, str | None, str | None, str | None, int]:
    """Parse a mixture entry tuple by STRICT positional schema.

    Canonical (full) 9-field schema:
       index 0: data_name              (str)
       index 1: weight                 (float)
       index 2: robot_type             (str, key into ROBOT_TYPE_CONFIG_MAP)
       index 3: base_step_stride       (int, >=1)
       index 4: temporal_downsample_stride (int, >=1)
       index 5: control_mode           (str | None)
       index 6: language_embodiment    (str | None)
       index 7: eef_frame              (str | None)
       index 8: action_index_shift     (int >=0)

    Shorter tuples (3..8) are accepted for backwards compatibility; any
    omitted trailing field defaults as follows:
      base_step_stride=1, temporal_downsample_stride=1, control_mode=None,
      language_embodiment=None, eef_frame=None, action_index_shift=0.

    Position is now AUTHORITATIVE. To add a new field, append index 9 to
    every entry that wants to set it, and extend this parser with one more
    branch -- type-sensing sentinels are NOT used. None-valued fields are
    skipped at language-prompt assembly time so they never leak into the
    instruction text.
    """
    # Defaults (filled in by short-tuple fall-through)
    base_step_stride = 1
    temporal_downsample_stride = 1
    control_mode = None
    language_embodiment = None
    eef_frame = None
    action_index_shift = 0

    n = len(item)
    if n < 3 or n > 9:
        raise ValueError(f"Invalid mixture item length {n}: {item}")

    # Strict positional unpack
    d_name = item[0]
    d_weight = item[1]
    robot_type = item[2]
    if n >= 4: base_step_stride = item[3]
    if n >= 5: temporal_downsample_stride = item[4]
    if n >= 6: control_mode = item[5]
    if n >= 7: language_embodiment = item[6]
    if n >= 8: eef_frame = item[7]
    if n >= 9: action_index_shift = item[8]

    if control_mode is not None:
        control_mode = str(control_mode).lower()
        if control_mode not in VALID_CONTROL_MODES:
            raise ValueError(
                f"Invalid control_mode '{control_mode}' in mixture item {item}. "
                f"Expected one of {sorted(VALID_CONTROL_MODES)}."
            )

    if language_embodiment is not None:
        language_embodiment = str(language_embodiment).lower()

    if eef_frame is not None:
        eef_frame = str(eef_frame).lower().replace(" ", "_")
        if eef_frame not in VALID_EEF_FRAMES:
            raise ValueError(
                f"Invalid eef_frame '{eef_frame}' in mixture item {item}. "
                f"Expected one of {sorted(VALID_EEF_FRAMES)}."
            )

    action_index_shift = max(0, int(action_index_shift))

    return (
        d_name,
        float(d_weight),
        str(robot_type),
        max(1, int(temporal_downsample_stride)),
        max(1, int(base_step_stride)),
        control_mode,
        language_embodiment,
        eef_frame,
        action_index_shift,
    )


def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    temporal_downsample_stride: int = 1,
    base_step_stride: int = 1,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
    control_mode: str | None = None,
    language_embodiment: str | None = None,
    eef_frame: str | None = None,
    action_index_shift: int = 0,
) -> LeRobotSingleDataset:
    """
    Make a LeRobotSingleDataset object.

    :param data_root_dir: The root directory of the dataset.
    :param data_name: The name of the dataset.
    :param robot_type: The robot type config to use.
    :param crop_obs_camera: Whether to crop the observation camera images.
    :return: A LeRobotSingleDataset object.
    """

    robot_type_override = data_cfg.get("robot_type_override", None) if data_cfg is not None else None
    if robot_type_override:
        robot_type = str(robot_type_override)

    data_config = copy.deepcopy(ROBOT_TYPE_CONFIG_MAP[robot_type])
    action_horizon = data_cfg.get("action_horizon", None) if data_cfg is not None else None
    if action_horizon is not None:
        action_horizon = int(action_horizon)
        if action_horizon < 1:
            raise ValueError(f"datasets.vla_data.action_horizon must be positive, got {action_horizon}.")
        if not hasattr(data_config, "action_indices"):
            raise ValueError(f"Robot data config {robot_type!r} does not expose action_indices.")
        data_config.action_indices = list(range(action_horizon))
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = data_root_dir / data_name
    if robot_type not in ROBOT_TYPE_TO_EMBODIMENT_TAG:
        print(f"Warning: Robot type {robot_type} not found in ROBOT_TYPE_TO_EMBODIMENT_TAG, using {EmbodimentTag.NEW_EMBODIMENT} as default")
        embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    else:
        embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[robot_type]

    # Build a per-dataset cfg copy so robot-type-specific overrides do not mutate the global cfg.
    if data_cfg is None:
        effective_data_cfg = {}
    elif OmegaConf.is_config(data_cfg):
        effective_data_cfg = OmegaConf.to_container(data_cfg, resolve=False)
    else:
        effective_data_cfg = dict(data_cfg)

    if bool(effective_data_cfg.get("pre_transform_image_resize", False)):
        # The mixture dataset will resize raw decoded frames directly to the
        # configured aspect-preserving canvas before robot-specific transforms.
        # Remove legacy 224x224 resize/pad stages to avoid downsample-upsample
        # blur and to keep all camera views stackable at one final resolution.
        transforms.transforms = [
            transform
            for transform in transforms.transforms
            if not isinstance(transform, VideoResizePad)
        ]

    effective_data_cfg["temporal_downsample_stride"] = max(1, int(temporal_downsample_stride))
    effective_data_cfg["base_step_stride"] = max(1, int(base_step_stride))
    effective_data_cfg["action_index_shift"] = max(0, int(action_index_shift))

    video_backend = effective_data_cfg.get("video_backend", "decord")
    enable_relative_action = effective_data_cfg.get("enable_relative_action", False)

    # Per-dataset sampling knobs come from mixture items:
    # - temporal_downsample_stride: scales per-modality delta indices
    # - base_step_stride: subsamples candidate base indices to shorten an epoch
    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend=video_backend, # decord is more efficiency | torchvision_av for video.av1
        delete_pause_frame=delete_pause_frame,
        data_cfg=effective_data_cfg,
        enable_relative_action=enable_relative_action,
        control_mode=control_mode,
        language_embodiment=language_embodiment,
        eef_frame=eef_frame,
    )

def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = True,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    """
    Get a LeRobotMixtureDataset object.
    """
    data_root_dir = data_cfg.data_root_dir
    data_mix = data_cfg.data_mix
    delete_pause_frame = data_cfg.get("delete_pause_frame", False)
    mixture_spec = DATASET_NAMED_MIXTURES[data_mix]
    included_datasets, filtered_mixture_spec = set(), []
    for item in mixture_spec:
        (
            d_name,
            d_weight,
            robot_type,
            temporal_downsample_stride,
            base_step_stride,
            control_mode,
            language_embodiment,
            eef_frame,
            action_index_shift,
        ) = _parse_mixture_item(item)
        dataset_key = (
            d_name,
            robot_type,
            temporal_downsample_stride,
            base_step_stride,
            control_mode,
            language_embodiment,
            eef_frame,
            action_index_shift,
        )
        if dataset_key in included_datasets:
            print(
                "Skipping Duplicate Dataset: "
                f"`{(d_name, d_weight, robot_type, temporal_downsample_stride, base_step_stride, control_mode, language_embodiment, eef_frame, action_index_shift)}`"
            )
            continue

        included_datasets.add(dataset_key)
        filtered_mixture_spec.append(
            (
                d_name,
                d_weight,
                robot_type,
                temporal_downsample_stride,
                base_step_stride,
                control_mode,
                language_embodiment,
                eef_frame,
                action_index_shift,
            )
        )

    dataset_mixture = []
    for (
        d_name,
        d_weight,
        robot_type,
        temporal_downsample_stride,
        base_step_stride,
        control_mode,
        language_embodiment,
        eef_frame,
        action_index_shift,
    ) in filtered_mixture_spec:
        dataset_mixture.append(
            (
                make_LeRobotSingleDataset(
                    Path(data_root_dir),
                    d_name,
                    robot_type,
                    temporal_downsample_stride=temporal_downsample_stride,
                    base_step_stride=base_step_stride,
                    delete_pause_frame=delete_pause_frame,
                    data_cfg=data_cfg,
                    control_mode=control_mode,
                    language_embodiment=language_embodiment,
                    eef_frame=eef_frame,
                    action_index_shift=action_index_shift,
                ),
                d_weight,
            )
        )

    return LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        data_cfg=data_cfg,
        **kwargs,
    )



if __name__ == "__main__":

    # import debugpy
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml",
                        type=str,
                        default="./examples/Suqian_agibot/train_files/starvla_cotrain_robocasa_gr1.yaml",
                        help="Path to YAML config")
    args, clipargs = parser.parse_known_args()

    # debugpy.listen(("0.0.0.0", 10092))
    # print("🔍 Rank 0 waiting for debugger attach on port 10092...")
    # debugpy.wait_for_client()
    # args.config_yaml = "./examples/Suqian_agibot/train_files/starvla_cotrain_robocasa_gr1.yaml"
    cfg = OmegaConf.load(args.config_yaml)
    cfg.datasets.vla_data.data_mix = "suqian_test_chaji"
    vla_dataset_cfg = cfg.datasets.vla_data
    # cfg.datasets.vla_data.include_state = True
    vla_dataset_cfg.task_id = 1
    for task_id in ["all"]:
        vla_dataset_cfg.task_id = task_id
        print(f"Testing Task ID: {task_id}")
        dataset = get_vla_dataset(data_cfg=vla_dataset_cfg)
        # dataset
    from torch.utils.data import DataLoader
    train_dataloader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=1, # For Debug
        collate_fn=collate_fn,
    )

    cfg.output_dir = "./outputs/debug"
    output_dir = Path(cfg.output_dir)
    dataset.save_dataset_statistics(output_dir / "dataset_statistics.json")

    from tqdm import tqdm
    count = 0
    for batch in tqdm(train_dataloader, desc="Processing Batches"):
        # print(batch[0].keys())
        # action = batch[0]['action']
        # print(action.shape)
        # print(1)
        # if count > 1:
        #     break
        # count += 1
        pass
