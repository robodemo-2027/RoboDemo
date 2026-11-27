from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


MODALITY_CONFIGS = {
    ##### Pre-registered posttrain configurations #####
    "agibot_genie1": {
        # "video": ModalityConfig(
        #     delta_indices=[0],
        #     modality_keys=["ego_view"],
        # ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm",
                "left_hand",
                "right_arm",
                "right_hand",
                "original_state_head_position",
                "original_state_waist_position",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(50)),
            modality_keys=[
                "left_arm",
                "left_hand",
                "right_arm",
                "right_hand",
                "original_action_head_position",
                "original_action_waist_position",
            ],
            action_configs=[
                # left_arm
                ActionConfig(
                    rep=ActionRepresentation.RELATIVE,
                    type=ActionType.EEF,
                    format=ActionFormat.XYZ_ROTVEC,
                ),
                # left_hand
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # right_arm
                ActionConfig(
                    rep=ActionRepresentation.RELATIVE,  
                    type=ActionType.EEF,
                    format=ActionFormat.XYZ_ROTVEC,
                ),
                # right_hand
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE, 
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # original_action_head_position
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # original_action_waist_position
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
            ],
        ),
        # "language": ModalityConfig(
        #     delta_indices=[0],
        #     modality_keys=["annotation.human.coarse_action"],
        # ),
    },

    "gr1": {
        # "video": ModalityConfig(
        #     delta_indices=[0],
        #     modality_keys=["ego_view"],
        # ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "left_arm",
                "right_arm",
                "left_hand",
                "right_hand",
                "waist",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(50)),
            modality_keys=[
                "left_arm",
                "right_arm",
                "left_hand",
                "right_hand",
                "waist",
            ],
            action_configs=[
                # left_arm
                ActionConfig(
                    rep=ActionRepresentation.RELATIVE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # right_arm
                ActionConfig(
                    rep=ActionRepresentation.RELATIVE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # left_hand
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # right_hand
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # waist
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
            ],
        ),
        # "language": ModalityConfig(
        #     delta_indices=[0],
        #     modality_keys=["annotation.human.coarse_action"],
        # ),
    },





    

    "libero_panda": {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["image", "wrist_image"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(0, 16)),
            modality_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "gripper",
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.action.task_description"],
        ),
    },
    "oxe_widowx": {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["image_0"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "pad",
                "gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(0, 8)),
            modality_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "gripper",
            ],
            mean_std_embedding_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.action.task_description"],
        ),
    },
    "oxe_google": {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=["image"],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "x",
                "y",
                "z",
                "rx",
                "ry",
                "rz",
                "rw",
                "gripper",
            ],
        ),
        "action": ModalityConfig(
            delta_indices=list(range(0, 8)),
            modality_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
                "gripper",
            ],
            mean_std_embedding_keys=[
                "x",
                "y",
                "z",
                "roll",
                "pitch",
                "yaw",
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.action.task_description"],
        ),
    },
    "behavior_r1_pro": {
        "video": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "observation.images.rgb.head_256_256",
                "observation.images.rgb.left_wrist_256_256",
                "observation.images.rgb.right_wrist_256_256",
            ],
        ),
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[
                "robot_pos",  # 3
                "robot_ori_cos",  # 3
                "robot_ori_sin",  # 3
                "robot_2d_ori",  # 1
                "robot_2d_ori_cos",  # 1
                "robot_2d_ori_sin",  # 1
                "robot_lin_vel",  # 3
                "robot_ang_vel",  # 3
                "arm_left_qpos",  # 7
                "arm_left_qpos_sin",  # 7
                "arm_left_qpos_cos",  # 7
                "eef_left_pos",  # 3
                "eef_left_quat",  # 4
                "gripper_left_qpos",  # 2
                "arm_right_qpos",  # 7
                "arm_right_qpos_sin",  # 7
                "arm_right_qpos_cos",  # 7
                "eef_right_pos",  # 3
                "eef_right_quat",  # 4
                "gripper_right_qpos",  # 2
                "trunk_qpos",  # 4
            ],
        ),  # dim = 82
        "action": ModalityConfig(
            delta_indices=list(range(0, 32)),
            modality_keys=[
                "base",
                "torso",
                "left_arm",
                "left_gripper",
                "right_arm",
                "right_gripper",
            ],
            action_configs=[
                # base
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # torso
                ActionConfig(
                    rep=ActionRepresentation.RELATIVE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                    state_key="trunk_qpos",
                ),
                # left_arm
                ActionConfig(
                    rep=ActionRepresentation.RELATIVE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                    state_key="arm_left_qpos",
                ),
                # left_gripper
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
                # right_arm
                ActionConfig(
                    rep=ActionRepresentation.RELATIVE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                    state_key="arm_right_qpos",
                ),
                # right_gripper
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                ),
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0],
            modality_keys=["annotation.human.coarse_action"],
        ),
    },
}

# ---------------------------------------------------------------------------
# EE-based subtask embodiments used by the ego_nvwa_4p5kh_agibot_4kh_meta
# mixture. These share the AgibotGenie1DataConfig_NewCam pipeline where
# left_arm/right_arm are 6-D xyz+rotvec EEF pose and grippers are 1-D scalars.
# Registered here so generate_rel_stats can compute per-tag relative_action
# stats when enable_state_relative_eef is turned on.
# ---------------------------------------------------------------------------
_AGIBOT_G1_SUBTASK_CONFIG = {
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "left_arm",
            "left_gripper",
            "right_arm",
            "right_gripper",
            "original_state_head_position",
            "original_state_waist_position",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(32)),
        modality_keys=[
            "left_arm",
            "left_gripper",
            "right_arm",
            "right_gripper",
            "original_action_head_position",
            "original_action_waist_position",
        ],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC),  # left_arm
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),      # left_gripper
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC),  # right_arm
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),      # right_gripper
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),      # head
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),      # waist
        ],
    ),
}
MODALITY_CONFIGS["agibot_genie1_subtask"]  = _AGIBOT_G1_SUBTASK_CONFIG
MODALITY_CONFIGS["agibot_genie1_subtask1"] = _AGIBOT_G1_SUBTASK_CONFIG
# q99 variants: same layout as above, BUT agibot's left_arm/right_arm EEF poses
# are expressed in the per-frame head-camera frame C_k (mobile base -> the head
# camera moves). The parquet carries `camera_pos` = T_{Ck<-C0}, so the EEF
# ActionConfigs set camera_frame_key="camera_pos" to route through the camera-
# aware RelativeActionTransform (map C_k -> chunk[0] C_base before the relative
# math). This is the SAME correction as handpose. Datasets that lack a camera_pos
# column fall back to static (no correction) -- see RelativeActionLoader and the
# runtime transform's presence gate. Only the q99 tags (used by the current
# camera-corrected mixtures) get this; the non-q99 tags above are left untouched
# per the requested scope.
_AGIBOT_G1_SUBTASK_CONFIG_CAMCORR = {
    "state": _AGIBOT_G1_SUBTASK_CONFIG["state"],
    "action": ModalityConfig(
        delta_indices=list(range(30)),
        modality_keys=[
            "left_arm",
            "left_gripper",
            "right_arm",
            "right_gripper",
            "original_action_head_position",
            "original_action_waist_position",
        ],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC, camera_frame_key="camera_pos"),  # left_arm
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),                                     # left_gripper
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC, camera_frame_key="camera_pos"),  # right_arm
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),                                     # right_gripper
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),                                     # head
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),                                     # waist
        ],
    ),
}
# q99 variants share the same action layout (only normalization mode differs;
# see _NORMALIZATION_MODE_MAP in data_config.py). Without these entries
# generate_rel_stats() logs
#   "embodiment_tag=agibot_genie1_subtask_q99 has no MODALITY_CONFIGS entry"
# and silently skips computing relative_action stats -- state-relative EEF
# posttrains would then fall back to identity normalization on the EEF slot.
# No-camera-correction q99 variant: identical action/state layout to the
# CAMCORR config above, but the EEF ActionConfigs DO NOT set camera_frame_key.
# Use this for G1 desk datasets whose parquet has NO camera_pos column (EEF
# poses are already in a static/base frame). This keeps training, open-loop
# eval, and real-robot inference consistent (all skip camera-frame correction),
# avoiding the _check_integrity failure on the missing action.camera_pos key.
_AGIBOT_G1_SUBTASK_CONFIG_Q99_NOCAM = {
    "state": _AGIBOT_G1_SUBTASK_CONFIG["state"],
    "action": ModalityConfig(
        delta_indices=list(range(30)),
        modality_keys=[
            "left_arm",
            "left_gripper",
            "right_arm",
            "right_gripper",
            "original_action_head_position",
            "original_action_waist_position",
        ],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC),  # left_arm
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),      # left_gripper
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC),  # right_arm
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),      # right_gripper
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),      # head
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),      # waist
        ],
    ),
}

MODALITY_CONFIGS["agibot_genie1_subtask_q99"]  = _AGIBOT_G1_SUBTASK_CONFIG_CAMCORR
MODALITY_CONFIGS["agibot_genie1_subtask1_q99"] = _AGIBOT_G1_SUBTASK_CONFIG_CAMCORR
# No-camera-correction tags (separate embodiment): use the NOCAM config.
MODALITY_CONFIGS["agibot_genie1_subtask_q99_nocam"]  = _AGIBOT_G1_SUBTASK_CONFIG_Q99_NOCAM
MODALITY_CONFIGS["agibot_genie1_subtask1_q99_nocam"] = _AGIBOT_G1_SUBTASK_CONFIG_Q99_NOCAM

# headphone_new left-arm-minmax variant: same action/state layout as the plain
# agibot_genie1 embodiment (absolute action, no relative EEF); only the
# normalization mode differs (left_arm min_max vs q99), which lives in
# _NORMALIZATION_MODE_MAP. Reuse the agibot_genie1 modality config so tag->enum
# and stats pipelines resolve correctly.
MODALITY_CONFIGS["agibot_genie1_headphone_lmm"] = MODALITY_CONFIGS["agibot_genie1"]
MODALITY_CONFIGS["agibot_genie1_minmax"] = MODALITY_CONFIGS["agibot_genie1"]


# ---------------------------------------------------------------------------
# EEF-based tags used by ego_nvwa_4p5kh_realrobot_2wh_meta / other 2wh mixes.
# Each entry declares which action keys are RELATIVE + EEF + XYZ_ROTVEC so
# generate_rel_stats() knows what to compute. Tags whose parquet columns don't
# directly correspond to a 6D xyz+rotvec key should not be registered here.
# ---------------------------------------------------------------------------

def _mk_ee_leftright_config(action_delta_indices, left_key, right_key, gripper_left_key="left_gripper", gripper_right_key="right_gripper"):
    """Build a MODALITY_CONFIGS entry for a 2-arm EE embodiment where the
    parquet has 6D left_key / right_key columns already in xyz+rotvec form."""
    return {
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[left_key, gripper_left_key, right_key, gripper_right_key],
        ),
        "action": ModalityConfig(
            delta_indices=action_delta_indices,
            modality_keys=[left_key, gripper_left_key, right_key, gripper_right_key],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
    }


def _mk_ee_singlearm_config(action_delta_indices, ee_key, gripper_key):
    """Single-arm EE embodiment (DreamZero / OXE-style)."""
    return {
        "state": ModalityConfig(
            delta_indices=[0],
            modality_keys=[ee_key, gripper_key],
        ),
        "action": ModalityConfig(
            delta_indices=action_delta_indices,
            modality_keys=[ee_key, gripper_key],
            action_configs=[
                ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC),
                ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ],
        ),
    }


# Chunk length matches the action_horizon these DataConfigs use (typically 30).
_H30 = list(range(30))

# ee_to_robot for intern datasets
MODALITY_CONFIGS["intern_split_aloha"] = _mk_ee_leftright_config(_H30, "left_ee_to_robot",  "right_ee_to_robot")
MODALITY_CONFIGS["intern_genie1"]      = _mk_ee_leftright_config(_H30, "left_ee_to_robot",  "right_ee_to_robot")
MODALITY_CONFIGS["intern_lift2"]       = _mk_ee_leftright_config(_H30, "left_ee_to_robot",  "right_ee_to_robot")
# Raw GenieSim keeps split xyz + quaternion fields and does not use relative
# xyz+rotvec statistics while action alignment is disabled.
MODALITY_CONFIGS["intern_franka"] = {
    "state": ModalityConfig(delta_indices=[0], modality_keys=["left_ee_to_robot", "left_gripper_position"]),
    "action": ModalityConfig(
        delta_indices=_H30,
        modality_keys=["left_ee_to_robot", "left_gripper_position"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
}

# ee_pose for RoboMIND V1 / V2 datasets
MODALITY_CONFIGS["agilex_3rgb_robomind"] = _mk_ee_leftright_config(_H30, "left_ee_pose", "right_ee_pose")
MODALITY_CONFIGS["franka_robomind"]      = _mk_ee_leftright_config(_H30, "left_ee_pose", "right_ee_pose")
MODALITY_CONFIGS["ur5_robomind"]         = _mk_ee_leftright_config(_H30, "left_ee_pose", "right_ee_pose")

# ego_dex left_pose / right_pose already xyz+rotvec 6D
MODALITY_CONFIGS["ego_dex"] = _mk_ee_leftright_config(_H30, "left_pose", "right_pose")

# RoboCOIN converted EE datasets: left_eef / right_eef are 6D xyz+rotvec.
MODALITY_CONFIGS["robocoin_agilexcobot"]     = _mk_ee_leftright_config(_H30, "left_eef", "right_eef")
MODALITY_CONFIGS["robocoin_realmanrmcaidal"] = _mk_ee_leftright_config(_H30, "left_eef", "right_eef")

# DreamZero DROID converted EE dataset: single-arm cartesian_position is 6D xyz+rotvec.
MODALITY_CONFIGS["dreamzero_droid"] = _mk_ee_singlearm_config(_H30, "cartesian_position", "gripper_position")

# Handpose NVWA v2 stores packed 6D xyz+rotvec wrist poses and 15D fingertip
# xyz positions. Only wrist poses are SE(3)-relative; fingertip positions stay
# absolute and use ordinary action stats.
MODALITY_CONFIGS["handpose_nvwa_subtask"] = {
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "left_wrist_pose",
            "right_wrist_pose",
            "left_finger_positions",
            "right_finger_positions",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=_H30,
        modality_keys=[
            "left_wrist_pose",
            "right_wrist_pose",
            "left_finger_positions",
            "right_finger_positions",
        ],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC, camera_frame_key="camera_pos"),
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,     format=ActionFormat.XYZ_ROTVEC, camera_frame_key="camera_pos"),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
}
MODALITY_CONFIGS["handpose_nvwa_mibot_subtask"] = MODALITY_CONFIGS["handpose_nvwa_subtask"]
MODALITY_CONFIGS["retarget_g1_mibot_subtask"] = {
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["left_pose", "left_gripper", "right_pose", "right_gripper"],
    ),
    "action": ModalityConfig(
        delta_indices=_H30,
        modality_keys=["left_pose", "left_gripper", "right_pose", "right_gripper"],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROTVEC,
                camera_frame_key="camera_pos",
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROTVEC,
                camera_frame_key="camera_pos",
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
}
MODALITY_CONFIGS["retarget_g1_mibot_subtask_nocam"] = {
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["left_pose", "left_gripper", "right_pose", "right_gripper"],
    ),
    "action": ModalityConfig(
        delta_indices=_H30,
        modality_keys=["left_pose", "left_gripper", "right_pose", "right_gripper"],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROTVEC,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROTVEC,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
}
MODALITY_CONFIGS["retarget_g1_mibot_subtask_nvwa_v2"] = {
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=["left_pose", "left_gripper", "right_pose", "right_gripper"],
    ),
    "action": ModalityConfig(
        delta_indices=_H30,
        modality_keys=["left_pose", "left_gripper", "right_pose", "right_gripper"],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROTVEC,
                camera_frame_key="camera_pos",
                camera_pose_convention="nvwa_c0_from_ck_v2",
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.EEF,
                format=ActionFormat.XYZ_ROTVEC,
                camera_frame_key="camera_pos",
                camera_pose_convention="nvwa_c0_from_ck_v2",
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
}

# Deliberately NOT registered: none among the enabled converted EE datasets.




def register_modality_config(
    config: dict, embodiment_tag: EmbodimentTag = EmbodimentTag.NEW_EMBODIMENT
):
    assert embodiment_tag.value not in MODALITY_CONFIGS, (
        f"Embodiment tag {embodiment_tag} already registered"
    )
    MODALITY_CONFIGS[embodiment_tag.value] = config
