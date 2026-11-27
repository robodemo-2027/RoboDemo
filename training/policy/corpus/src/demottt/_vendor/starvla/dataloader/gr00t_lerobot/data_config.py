# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#


from abc import ABC, abstractmethod

import numpy as np
import torch

from demottt._vendor.starvla.dataloader.gr00t_lerobot.datasets import ModalityConfig
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform, ModalityTransform
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.concat import ConcatTransform
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.eef_align import EefPoseAlignTransform, EefPoseNormalizeTransform
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.rotvec_continuity import RotvecContinuityTransform
from demottt._vendor.starvla.dataloader.gr00t_lerobot.canonical_action import (
    CANONICAL_ACTION_DIM,
    CANONICAL_STATE_DIM,
    get_canonical_action_dim,
    get_canonical_state_dim,
    is_action_alignment_enabled,
    is_state_relative_eef_enabled,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.state_action import (
    RelativeActionTransform,
    StateActionSinCosTransform,
    StateActionToTensor,
    StateActionTransform,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.video import (
    VideoColorJitter,
    VideoCrop,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
    VideoResizePad,
)
from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.gr00ttransform import GR00TTransform


from demottt._vendor.starvla.dataloader.gr00t_lerobot.embodiment_configs import MODALITY_CONFIGS
from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.types import ActionFormat, ActionRepresentation, ActionType


# Per-DataConfig normalization mode map (auto-generated from stats audit).
# Maps class_name -> {field_key: mode}. Used by _norm_modes_for_class() below.
_NORMALIZATION_MODE_MAP: dict[str, dict[str, str]] = {
    "AgibotGenie1DataConfig": {
        "state.left_arm": "q99",
        "state.left_gripper": "min_max",
        "state.right_arm": "q99",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "action.left_arm": "q99",
        "action.left_gripper": "min_max",
        "action.right_arm": "q99",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
    },
    # Full min_max variant of the base agibot_genie1 config (index 26, no
    # camera correction). Same modality keys as AgibotGenie1DataConfig but
    # every dim uses min_max instead of q99 on the arms.
    "AgibotGenie1DataConfig_MinMax": {
        "state.left_arm": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm": "min_max",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "action.left_arm": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm": "min_max",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
    },
    # headphone_new (single right-arm task): the left arm is held static, so
    # q99's narrow q01/q99 span would blow up its sensor noise. Use min_max for
    # the left arm (wider, stabler on near-constant dims) while keeping q99 on
    # the moving right arm. Everything else mirrors AgibotGenie1DataConfig.
    "AgibotGenie1DataConfig_HeadphoneLeftMinMax": {
        "state.left_arm": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm": "q99",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "action.left_arm": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm": "q99",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
    },
    "AgibotGenie1DataConfig_GenieSim3": {
        "state.left_ee_position": "min_max",
        "state.left_ee_orientation": "min_max",
        "state.left_gripper": "min_max",
        "state.right_ee_position": "min_max",
        "state.right_ee_orientation": "min_max",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "action.left_ee_position": "min_max",
        "action.left_ee_orientation": "min_max",
        "action.left_gripper": "min_max",
        "action.right_ee_position": "min_max",
        "action.right_ee_orientation": "min_max",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
        "action.base_velocity": "min_max",
    },
    "AgibotGenie1DataConfig_GenieSim3G2A": {
        "state.left_ee_position": "min_max",
        "state.left_ee_orientation": "min_max",
        "state.left_gripper": "min_max",
        "state.right_ee_position": "min_max",
        "state.right_ee_orientation": "min_max",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "action.left_ee_position": "min_max",
        "action.left_ee_orientation": "min_max",
        "action.left_gripper": "min_max",
        "action.right_ee_position": "min_max",
        "action.right_ee_orientation": "min_max",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
        "action.base_velocity": "min_max",
    },
    "AgibotGenie1DataConfig_NewCam_q99": {
        "state.left_arm": "q99",
        "state.left_gripper": "min_max",
        "state.right_arm": "q99",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "action.left_arm": "q99",
        "action.left_gripper": "min_max",
        "action.right_arm": "q99",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
    },
    "AgibotGenie1DataConfig_NewCam_q99_NoCam": {
        "state.left_arm": "q99",
        "state.left_gripper": "min_max",
        "state.right_arm": "q99",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "action.left_arm": "q99",
        "action.left_gripper": "min_max",
        "action.right_arm": "q99",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
    },
    "AgibotGenie1DataConfig_NewCam": {
        "state.left_arm": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm": "min_max",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "action.left_arm": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm": "min_max",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
    },
    "AgibotGenie1DataConfig_NewCamMobile": {
        "state.left_arm": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm": "min_max",
        "state.right_gripper": "min_max",
        "state.original_state_head_position": "min_max",
        "state.original_state_waist_position": "min_max",
        "state.base_pose": "q99",
        "action.left_arm": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm": "min_max",
        "action.right_gripper": "min_max",
        "action.original_action_head_position": "min_max",
        "action.original_action_waist_position": "min_max",
        "action.base_velocity": "min_max",
    },
    "Agilex3RGBRoboMINDEEGripperDataConfig": {
        "state.left_ee_pose": "min_max",
        "state.left_gripper": "min_max",
        "state.right_ee_pose": "min_max",
        "state.right_gripper": "min_max",
        "action.left_ee_pose": "min_max",
        "action.left_gripper": "min_max",
        "action.right_ee_pose": "min_max",
        "action.right_gripper": "min_max",
    },
    "BaihuQingloongDataConfig": {
        "state.left_arm_joint": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint": "min_max",
        "state.right_gripper": "q99",
        "action.left_arm_joint": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint": "min_max",
        "action.right_gripper": "q99",
    },
    "DreamZeroDROID_DataConfig": {
        "state.cartesian_position": "q99",
        "state.gripper_position": "q99",
        "action.cartesian_position": "q99",
        "action.gripper_position": "q99",
    },
    "EgoDexDataConfig": {
        "state.left_pose": "q99",
        "state.left_gripper": "q99",
        "state.right_pose": "q99",
        "state.right_gripper": "q99",
        "action.left_pose": "q99",
        "action.left_gripper": "q99",
        "action.right_pose": "q99",
        "action.right_gripper": "q99",
    },
    "Franka1RGBRoboMINDJointDataConfig": {
        "state.arm_joint": "min_max",
        "state.gripper": "min_max",
        "state.ee_pose": "min_max",
        "action.arm_joint": "min_max",
        "action.gripper": "min_max",
    },
    "Franka3RGBRoboMINDJointDataConfig": {
        "state.arm_joint": "min_max",
        "state.gripper": "min_max",
        "state.ee_pose": "min_max",
        "action.arm_joint": "min_max",
        "action.gripper": "min_max",
    },
    "FrankaFR3DualRoboMINDJointDataConfig": {
        "state.left_arm_joint": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint": "min_max",
        "state.right_gripper": "min_max",
        "state.left_ee_pose": "min_max",
        "state.right_ee_pose": "min_max",
        "action.left_arm_joint": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint": "min_max",
        "action.right_gripper": "min_max",
    },
    "FrankaRoboMINDEEDataConfig": {
        "state.left_ee_pose": "min_max",
        "state.left_gripper": "min_max",
        "state.right_ee_pose": "min_max",
        "state.right_gripper": "min_max",
        "action.left_ee_pose": "min_max",
        "action.left_gripper": "min_max",
        "action.right_ee_pose": "min_max",
        "action.right_gripper": "min_max",
    },
    "FrankaRobotiqDataConfig": {
        "state.joint_position": "min_max",
        "state.gripper_position": "q99",
        "state.ee_pose": "min_max",
        "action.joint_position": "min_max",
        "action.gripper_width": "min_max",
    },
    "FrankaSimRoboMINDJointDataConfig": {
        "state.left_arm_joint": "q99",
        "state.left_gripper": "q99",
        "state.right_arm_joint": "q99",
        "state.right_gripper": "q99",
        "state.left_ee_pose": "q99",
        "state.right_ee_pose": "q99",
        "action.left_arm_joint": "q99",
        "action.left_gripper": "q99",
        "action.right_arm_joint": "q99",
        "action.right_gripper": "q99",
    },
    "FourierGr1ArmsWaistDataConfig": {
        "state.left_arm": "min_max",
        "state.right_arm": "min_max",
        "state.left_hand": "min_max",
        "state.right_hand": "min_max",
        "state.waist": "min_max",
        "action.left_arm": "min_max",
        "action.right_arm": "min_max",
        "action.left_hand": "min_max",
        "action.right_hand": "min_max",
        "action.waist": "min_max",
    },
    "FourierGr1ArmsWaistCosmos3DataConfig": {
        "state.left_arm": "min_max",
        "state.right_arm": "min_max",
        "state.left_hand": "min_max",
        "state.right_hand": "min_max",
        "state.waist": "min_max",
        "action.left_arm": "min_max",
        "action.right_arm": "min_max",
        "action.left_hand": "min_max",
        "action.right_hand": "min_max",
        "action.waist": "min_max",
    },
    "GalaxeaR1LiteDataConfig": {
        "state.left_arm": "q99",
        "state.left_gripper": "min_max",
        "state.right_arm": "min_max",
        "state.right_gripper": "min_max",
        "state.left_ee_pose": "q99",
        "state.right_ee_pose": "min_max",
        "state.chassis": "min_max",
        "state.torso": "min_max",
        "action.left_arm": "q99",
        "action.left_gripper": "min_max",
        "action.right_arm": "min_max",
        "action.right_gripper": "min_max",
    },
    "GalaxeaR1LiteMobileBaseDataConfig": {
        "state.left_arm": "q99",
        "state.left_gripper": "min_max",
        "state.right_arm": "min_max",
        "state.right_gripper": "min_max",
        "state.left_ee_pose": "q99",
        "state.right_ee_pose": "min_max",
        "state.base_pose": "min_max",
        "state.base_velocity": "min_max",
        "state.torso": "min_max",
        "action.left_arm": "q99",
        "action.left_gripper": "min_max",
        "action.right_arm": "min_max",
        "action.right_gripper": "min_max",
        "action.base_velocity": "min_max",
    },
    "HandposeNvwaDataConfigSubtask": {
        "state.left_wrist_pose": "q99",
        "state.right_wrist_pose": "q99",
        "state.left_finger_positions": "q99",
        "state.right_finger_positions": "q99",
        "action.left_wrist_pose": "q99",
        "action.right_wrist_pose": "q99",
        "action.left_finger_positions": "q99",
        "action.right_finger_positions": "q99",
    },
    "HandposeNvwaMibotDataConfigSubtask": {
        "state.left_wrist_pose": "q99",
        "state.right_wrist_pose": "q99",
        "state.left_finger_positions": "q99",
        "state.right_finger_positions": "q99",
        "action.left_wrist_pose": "q99",
        "action.right_wrist_pose": "q99",
        "action.left_finger_positions": "q99",
        "action.right_finger_positions": "q99",
    },
    "RetargetG1MibotDataConfigSubtask": {
        "state.left_pose": "q99",
        "state.left_gripper": "min_max",
        "state.right_pose": "q99",
        "state.right_gripper": "min_max",
        "action.left_pose": "q99",
        "action.left_gripper": "min_max",
        "action.right_pose": "q99",
        "action.right_gripper": "min_max",
    },
    "RetargetG1MibotNoCamDataConfigSubtask": {
        "state.left_pose": "q99",
        "state.left_gripper": "min_max",
        "state.right_pose": "q99",
        "state.right_gripper": "min_max",
        "action.left_pose": "q99",
        "action.left_gripper": "min_max",
        "action.right_pose": "q99",
        "action.right_gripper": "min_max",
    },
    "RetargetG1MibotNvwaV2DataConfigSubtask": {
        "state.left_pose": "q99",
        "state.left_gripper": "min_max",
        "state.right_pose": "q99",
        "state.right_gripper": "min_max",
        "action.left_pose": "q99",
        "action.left_gripper": "min_max",
        "action.right_pose": "q99",
        "action.right_gripper": "min_max",
    },
    "InternGenie1DataConfig": {
        "state.left_ee_to_robot": "min_max",
        "state.left_gripper": "q99",
        "state.right_ee_to_robot": "min_max",
        "state.right_gripper": "q99",
        "action.left_ee_to_robot": "min_max",
        "action.left_gripper": "q99",
        "action.right_ee_to_robot": "min_max",
        "action.right_gripper": "q99",
    },
    "InternSplitAlohaDataConfig": {
        "state.left_ee_to_robot": "min_max",
        "state.left_gripper": "min_max",
        "state.right_ee_to_robot": "min_max",
        "state.right_gripper": "min_max",
        "action.left_ee_to_robot": "min_max",
        "action.left_gripper": "min_max",
        "action.right_ee_to_robot": "min_max",
        "action.right_gripper": "min_max",
    },
    "Intern_Franka_DataConfig": {
        "state.left_ee_to_robot": "min_max",
        "state.left_gripper_position": "min_max",
        "action.left_ee_to_robot": "min_max",
        "action.left_gripper_position": "min_max",
    },
    "Intern_Lift2_DataConfig": {
        "state.left_ee_to_robot": "min_max",
        "state.left_gripper": "min_max",
        "state.right_ee_to_robot": "min_max",
        "state.right_gripper": "min_max",
        "action.left_ee_to_robot": "min_max",
        "action.left_gripper": "min_max",
        "action.right_ee_to_robot": "min_max",
        "action.right_gripper": "min_max",
    },
    "LetKuavoClawJointSubtaskDataConfig": {
        "state.left_arm": "min_max",
        "state.left_hand": "min_max",
        "state.right_arm": "min_max",
        "state.right_hand": "min_max",
        "state.original_state_head_position": "min_max",
        "action.left_arm_joint": "min_max",
        "action.left_hand_joint": "min_max",
        "action.right_arm_joint": "min_max",
        "action.right_hand_joint": "min_max",
    },
    "OxeSingleArmRawDataConfig": {
        "state.arm": "q99",
        "state.gripper": "q99",
        "action.arm": "q99",
        "action.gripper": "q99",
    },
    "PandaInterDataDeltaQposDataConfig": {
        "state.left_arm_qpos": "q99",
        "state.left_gripper_qpos_state": "min_max",
        "state.right_arm_qpos": "q99",
        "state.right_gripper_qpos_state": "min_max",
        "action.left_arm_qpos": "min_max",
        "action.right_arm_qpos": "q99",
        "action.left_gripper_close": "min_max",
        "action.right_gripper_close": "min_max",
    },
    "RoboCOIN_AgilexCobot_DataConfig": {
        "state.left_eef": "q99",
        "state.left_gripper": "min_max",
        "state.right_eef": "q99",
        "state.right_gripper": "min_max",
        "action.left_eef": "q99",
        "action.left_gripper": "min_max",
        "action.right_eef": "q99",
        "action.right_gripper": "min_max",
    },
    "RoboCOIN_AgilexCobot_noee_DataConfig": {
        "state.left_arm_joint": "q99",
        "state.left_gripper": "q99",
        "state.right_arm_joint": "q99",
        "state.right_gripper": "q99",
        "action.left_arm_joint": "q99",
        "action.left_gripper": "q99",
        "action.right_arm_joint": "q99",
        "action.right_gripper": "q99",
    },
    "RoboCOIN_Galaxea7djoint_DataConfig": {
        "state.left_arm_joint_7dim": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint_7dim": "min_max",
        "state.right_gripper": "min_max",
        "action.left_arm_joint_7dim": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint_7dim": "min_max",
        "action.right_gripper": "min_max",
    },
    "RoboCOIN_Realman_DataConfig": {
        "state.left_eef": "min_max",
        "state.left_gripper": "min_max",
        "state.right_eef": "min_max",
        "state.right_gripper": "min_max",
        "action.left_eef": "min_max",
        "action.left_gripper": "min_max",
        "action.right_eef": "min_max",
        "action.right_gripper": "min_max",
    },
    "RoboCOIN_Ruantonga2d_DataConfig": {
        "state.left_arm_joint_7dim": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint_7dim": "min_max",
        "state.right_gripper": "min_max",
        "action.left_arm_joint_7dim": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint_7dim": "min_max",
        "action.right_gripper": "min_max",
    },
    "RoboCOIN_SingleView_DataConfig": {
        "state.left_arm_joint_7dim": "min_max",
        "state.left_hand_joint_7dim": "min_max",
        "state.right_arm_joint_7dim": "min_max",
        "state.right_hand_joint_7dim": "min_max",
        "action.left_arm_joint_7dim": "min_max",
        "action.left_hand_joint_7dim": "min_max",
        "action.right_arm_joint_7dim": "min_max",
        "action.right_hand_joint_7dim": "min_max",
    },
    "RoboCOIN_ThreeViews_DataConfig": {
        "state.left_arm_joint": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint": "min_max",
        "state.right_gripper": "min_max",
        "action.left_arm_joint": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint": "min_max",
        "action.right_gripper": "min_max",
    },
    "RoboCOIN_Yinhe_DataConfig": {
        "state.left_arm_joint_7dim": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint_7dim": "min_max",
        "state.right_gripper": "min_max",
        "action.left_arm_joint_7dim": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint_7dim": "min_max",
        "action.right_gripper": "min_max",
    },
    "TienkungGello1RGBRoboMINDJointDataConfig": {
        "state.left_arm_joint": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint": "min_max",
        "state.right_gripper": "min_max",
        "action.left_arm_joint": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint": "min_max",
        "action.right_gripper": "min_max",
    },
    "TienkungRoboMINDJointDataConfig": {
        "state.left_arm_joint": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint": "min_max",
        "state.right_gripper": "min_max",
        "action.left_arm_joint": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint": "min_max",
        "action.right_gripper": "min_max",
    },
    "TienkungXSens1RGBRoboMINDJointHandDataConfig": {
        "state.left_arm_joint": "min_max",
        "state.right_arm_joint": "min_max",
        "state.left_hand": "min_max",
        "state.right_hand": "min_max",
        "action.left_arm_joint": "min_max",
        "action.right_arm_joint": "min_max",
        "action.left_hand": "min_max",
        "action.right_hand": "min_max",
    },
    "TienyiMobileRoboMINDJointDataConfig": {
        "state.left_arm_joint": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint": "min_max",
        "state.right_gripper": "min_max",
        "state.base_velocity": "min_max",
        "action.left_arm_joint": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint": "min_max",
        "action.right_gripper": "min_max",
        "action.base_velocity": "min_max",
    },
    "TienyiRoboMINDJointDataConfig": {
        "state.left_arm_joint": "min_max",
        "state.left_gripper": "min_max",
        "state.right_arm_joint": "min_max",
        "state.right_gripper": "min_max",
        "action.left_arm_joint": "min_max",
        "action.left_gripper": "min_max",
        "action.right_arm_joint": "min_max",
        "action.right_gripper": "min_max",
    },
    "UR1RGBRoboMINDJointDataConfig": {
        "state.arm_joint": "min_max",
        "state.gripper": "min_max",
        "state.ee_pose": "min_max",
        "action.arm_joint": "min_max",
        "action.gripper": "min_max",
    },
    "UR5_ROBOMIND_DataConfig": {
        "state.left_ee_pose": "min_max",
        "state.left_gripper": "min_max",
        "state.right_ee_pose": "min_max",
        "state.right_gripper": "min_max",
        "action.left_ee_pose": "min_max",
        "action.left_gripper": "min_max",
        "action.right_ee_pose": "min_max",
        "action.right_gripper": "min_max",
    },
    "RoboDojoEeposeDataConfig": {
        "state.left_ee_pose": "min_max",
        "state.left_gripper": "min_max",
        "state.right_ee_pose": "min_max",
        "state.right_gripper": "min_max",
        "action.left_ee_pose": "min_max",
        "action.left_gripper": "min_max",
        "action.right_ee_pose": "min_max",
        "action.right_gripper": "min_max",
    },
    "RoboTwinDataConfig": {
        "state.right_arm": "min_max",
        "state.right_gripper": "min_max",
        "state.left_arm": "min_max",
        "state.left_gripper": "min_max",
        "action.right_arm": "min_max",
        "action.right_gripper": "min_max",
        "action.left_arm": "min_max",
        "action.left_gripper": "min_max",
    },
}


def _norm_modes_for_class(class_name: str, keys: list[str]) -> dict[str, str]:
    """Look up per-field normalization mode for a DataConfig class.

    Strict: raises KeyError if ``class_name`` is not in the map or any of
    ``keys`` is not registered under it.
    """
    assert class_name in _NORMALIZATION_MODE_MAP, f"{class_name} not in _NORMALIZATION_MODE_MAP"
    table = _NORMALIZATION_MODE_MAP[class_name]
    return {k: table[k] for k in keys}


class _SliceModalityTransform(ModalityTransform):
    """Slice the last dim of a modality key to ``[start:end]`` in-place.

    Use when a data field is recorded at higher dimension than the canonical
    layout supports (e.g. Robotiq 2F-85 records 6-D gripper_width but the
    gripper is physically 1-DOF; J0 is the only independent variable and the
    other 5 are URDF mimic joints with no extra information). Slicing to
    ``[0:1]`` exposes just the independent DOF for the canonical GRIPPER slot.

    ``slices`` maps each affected key to ``(start, end)``. Keys missing from
    ``data`` at apply time are silently skipped so the same transform can be
    reused across embodiment variants that don't carry every field.
    """

    apply_to: list[str] = []
    slices: dict[str, tuple[int, int]] = {}

    def apply(self, data: dict) -> dict:
        for key, (start, end) in self.slices.items():
            if key not in data:
                continue
            arr = data[key]
            data[key] = arr[..., start:end]
        return data


class _OutlierFlagTransform(ModalityTransform):
    """Detect frames where a position field's xyz magnitude exceeds threshold
    (default 3m, well past human-hand reach 1.2m but far below sentinel magnitudes 1e5+)
    and record their (key, step) coordinates so a later transform can zero the
    corresponding action_mask entries.

    Also replaces the offending step's value with 0 so the normalizer does not
    see the sentinel even on the q99 -> clamp path (defense in depth: clamp
    already bounds the post-normalize output to [-1, 1], zeroing the raw input
    eliminates any residual influence on batch stats elsewhere).

    The list of contaminated (slot_name, step_index) pairs is written to
    data['_outlier_action_steps'] keyed by the *canonical slot name*
    (e.g. 'LEFT_EEF_POSE', 'LEFT_DEX_HAND') so the downstream patch transform
    can find them after ConcatTransform has consumed and removed the source
    sub-keys.
    """

    apply_to: list[str] = []
    threshold: float = 10.0
    # Maps action sub-key -> canonical slot name it will land in
    action_key_to_slot: dict[str, str] = {}

    def apply(self, data: dict) -> dict:
        import numpy as np
        import torch
        outlier_steps: dict[str, set] = {}
        for key, slot_name in self.action_key_to_slot.items():
            if key not in data:
                continue
            arr = data[key]
            if isinstance(arr, torch.Tensor):
                # abs over the last (xyz) dim, then max -> (T,)
                abs_per_step = arr.abs().max(dim=-1).values
                bad_mask = abs_per_step > self.threshold
                if bad_mask.any():
                    bad_steps = torch.nonzero(bad_mask, as_tuple=False).flatten().tolist()
                    outlier_steps.setdefault(slot_name, set()).update(bad_steps)
                    # Zero out the offending steps in-place
                    arr_clone = arr.clone()
                    arr_clone[bad_mask] = 0
                    data[key] = arr_clone
            else:
                abs_per_step = np.abs(np.asarray(arr)).max(axis=-1)
                bad_mask = abs_per_step > self.threshold
                if bad_mask.any():
                    bad_steps = np.nonzero(bad_mask)[0].tolist()
                    outlier_steps.setdefault(slot_name, set()).update(bad_steps)
                    arr_new = np.array(arr, copy=True)
                    arr_new[bad_mask] = 0
                    data[key] = arr_new
        if outlier_steps:
            data['_outlier_action_steps'] = outlier_steps
        return data


class _OutlierMaskPatchTransform(ModalityTransform):
    """Consume data['_outlier_action_steps'] (written by
    _OutlierFlagTransform) and zero the corresponding entries in
    action_mask. Must run AFTER ConcatTransform's canonical scatter
    because before scatter action_mask does not yet exist.

    The canonical slot ranges come from the same SLOT_LAYOUT used by the
    scatter, so this works for both 80-D and 110-D canonical layouts.
    """

    apply_to: list[str] = []

    def apply(self, data: dict) -> dict:
        from demottt._vendor.starvla.dataloader.gr00t_lerobot.transform.concat import _resolve_slot
        steps_by_slot = data.pop('_outlier_action_steps', None)
        if not steps_by_slot:
            return data
        if 'action_mask' not in data:
            return data
        mask = data['action_mask']  # (T, max_action_dim) bool
        import torch
        for slot_name, step_set in steps_by_slot.items():
            try:
                slot = _resolve_slot(slot_name)
            except Exception:
                continue
            steps = sorted(step_set)
            if isinstance(mask, torch.Tensor):
                idx = torch.tensor(steps, dtype=torch.long, device=mask.device)
                mask[idx, slot.start:slot.start + slot.size] = False
            else:
                import numpy as np
                idx = np.asarray(steps, dtype=np.int64)
                mask[idx[:, None], np.arange(slot.start, slot.start + slot.size)[None, :]] = False
        data['action_mask'] = mask
        return data


class _BooleanOutlierSourceTransform(ModalityTransform):
    """Turn precomputed state/action invalid flags into canonical action masks."""

    apply_to: list[str] = []
    state_key: str
    action_key: str
    slot_names: list[str]

    def apply(self, data: dict) -> dict:
        state_bad = data.pop(self.state_key, None)
        action_bad = data.pop(self.action_key, None)
        if state_bad is None and action_bad is None:
            return data
        if action_bad is not None:
            action_array = (
                action_bad.detach().cpu().numpy()
                if isinstance(action_bad, torch.Tensor)
                else np.asarray(action_bad)
            )
            action_mask = action_array.astype(bool).reshape(-1)
        else:
            action_mask = np.zeros(0, dtype=bool)
        if state_bad is not None:
            state_array = (
                state_bad.detach().cpu().numpy()
                if isinstance(state_bad, torch.Tensor)
                else np.asarray(state_bad)
            )
            if np.any(state_array.astype(bool)):
                action_mask[:] = True
        bad_steps = set(np.flatnonzero(action_mask).tolist())
        if bad_steps:
            existing = data.setdefault("_outlier_action_steps", {})
            for slot_name in self.slot_names:
                existing.setdefault(slot_name, set()).update(bad_steps)
        return data


def _maybe_relative_eef_transform(
    action_canonical_slots,
    camera_frame_key=None,
    camera_reference_key=None,
    camera_pose_convention=None,
):
    """Build [RelativeActionTransform, eef_keys] for EEF slots when the
    global state-relative EEF flag is on.

    Parameters
    ----------
    action_canonical_slots : dict[str, str] | None
        Maps action.* key -> canonical slot name.
    camera_frame_key : str | None
        When set (moving-camera / handpose data), the parquet column name of
        the per-frame camera pose (e.g. "camera_pos"). Each EEF key is wired to
        an "action.<camera_frame_key>" data key so RelativeActionTransform maps
        poses into the first-frame (C0) frame before the relative computation.
        None (default) => no camera correction (unchanged for all robot configs).
    camera_reference_key : str | None
        Independently sampled state-camera key used as C_base. Required for a
        moving-camera dataset whose action indices are shifted away from state t.

    Returns
    -------
    (transforms, eef_keys)
        transforms : list  -- [RelativeActionTransform] or [] when off / no EEF slot.
        eef_keys   : list  -- action.* keys whose slot is LEFT/RIGHT_EEF_POSE.
                              Empty when off / no EEF slot. Callers append these
                              to the downstream StateActionTransform's
                              relative_action_keys so normalization uses the
                              precomputed relative_action statistics.
    """
    if not is_state_relative_eef_enabled() or not action_canonical_slots:
        return [], []
    eef_keys = [
        k
        for k, slot in action_canonical_slots.items()
        if slot in ("LEFT_EEF_POSE", "RIGHT_EEF_POSE")
    ]
    if not eef_keys:
        return [], []
    camera_frame_key_map = {}
    if camera_frame_key is not None:
        camera_frame_key_map = {k: f"action.{camera_frame_key}" for k in eef_keys}
    camera_reference_key_map = {}
    if camera_reference_key is not None:
        camera_reference_key_map = {k: f"state.{camera_reference_key}" for k in eef_keys}
    camera_pose_convention_map = {}
    if camera_pose_convention is not None:
        camera_pose_convention_map = {k: camera_pose_convention for k in eef_keys}
    transform = RelativeActionTransform(
        apply_to=eef_keys,
        relative_action_info=[
            {"key": k, "type": ActionType.EEF, "format": ActionFormat.XYZ_ROTVEC}
            for k in eef_keys
        ],
        reference_index=0,
        in_place=True,
        camera_frame_key_map=camera_frame_key_map,
        camera_reference_key_map=camera_reference_key_map,
        camera_pose_convention_map=camera_pose_convention_map,
    )
    return [transform], eef_keys


def _state_action_relative_block(
    *,
    state_keys: list[str],
    action_keys: list[str],
    class_name: str,
    action_horizon: int,
    action_canonical_slots: dict[str, str] | None,
    eef_align_merges: list[tuple[str, str | None, str]] | None = None,
    eef_align_src_rotation: dict[str, str] | None = None,
    camera_frame_key: str | None = None,
    camera_reference_key: str | None = None,
    camera_pose_convention: str | None = None,
) -> list:
    """Unified state/action -> [EefPoseAlign] -> [Relative] -> normalize block.

    Order is critical when the state-relative EEF flag is ON:
      1) StateActionToTensor(state + action)  -- both to tensors
      2) EefPoseAlignTransform (if given)      -- physical-unit merged EE pose
      3) RelativeActionTransform (if flag on)  -- SE(3) T_ref^{-1} @ T_k
      4) RotvecContinuityTransform             -- unwrap relative rotvec chunk
      5) StateActionTransform(state normalize) -- ref pose stays raw above
      6) StateActionTransform(action normalize, relative_action_keys=[...])

    When the flag is OFF or there are no EEF slots, this collapses to the
    legacy behavior: normalize before EEF align (bit-identical to the code
    every EEF DataConfig used before this refactor).
    """
    rel_eef_transforms, rel_eef_keys = _maybe_relative_eef_transform(
        action_canonical_slots,
        camera_frame_key=camera_frame_key,
        camera_reference_key=camera_reference_key,
        camera_pose_convention=camera_pose_convention,
    )
    # eef_align = (
    #     [EefPoseAlignTransform(merges=eef_align_merges, src_rotation=eef_align_src_rotation or {})]
    #     if eef_align_merges and is_action_alignment_enabled()
    #     else []
    # )

    if rel_eef_keys:
        # ON path: align first (physical units), then relative, then
        # rotvec-continuity on the RELATIVE chunk (physical radians, so the
        # quaternion double-cover check works), then normalize.
        #
        # Why continuity must run AFTER relative: RelativeActionTransform's
        # T_ref^{-1} @ T_k computation ends with Rotation.from_matrix(...
        # ).as_rotvec() which re-folds the rotvec magnitude into [0, pi].
        # Any continuity fix upstream is undone here. Fixing AFTER relative
        # is the only placement that survives.
        #
        # Why continuity must run BEFORE normalization: the transform uses
        # scipy.Rotation.from_rotvec on the input; once values are squashed
        # into [-1, 1] the double-cover check would treat every frame as a
        # tiny rotation (< pi shell) and never trigger.
        return [
            StateActionToTensor(apply_to=state_keys + action_keys + (
                [f"action.{camera_frame_key}"] if camera_frame_key is not None else []
            ) + (
                [f"state.{camera_reference_key}"] if camera_reference_key is not None else []
            )),
            #*eef_align,
            *rel_eef_transforms,
            # RelativeActionTransform re-folds rotations into [0, pi]. Unwrap
            # only the resulting action chunks; state is the single reference
            # frame and is intentionally left unchanged.
            RotvecContinuityTransform(
                keys=rel_eef_keys,
                time_axis=-2,
            ),
            StateActionTransform(
                apply_to=state_keys,
                normalization_modes=_norm_modes_for_class(class_name, state_keys),
            ),
            StateActionTransform(
                apply_to=action_keys,
                normalization_modes=_norm_modes_for_class(class_name, action_keys),
                relative_action_keys=rel_eef_keys,
                action_horizon=action_horizon,
            ),
        ]
    # OFF path: RESTORE legacy order  normalize -> align.
    # Rationale:
    #   * EefPoseAlignTransform performs an IN-PLACE quat(7D) -> rotvec(6D)
    #     conversion on state/action keys. dataset_statistics.json stores
    #     min/max/q01/q99 for the ORIGINAL 7D quat. If normalize runs AFTER
    #     align, it broadcasts 7-length stats vectors against 6-length data
    #     and crashes with `mask[7] vs tensor[..., 6]`.
    #   * Normalizing quat(7D) against quat-shaped stats is dimensionally
    #     correct even though the network eventually sees rotvec -- xyz part
    #     is unaffected and the quat 4D range is bounded to [-1,1] anyway.
    #
    # Continuity is intentionally NOT inserted here -- the correct place
    # for the OFF-path pi-shell fix is after canonical scatter (rotvec is
    # unambiguously the last-3-of-6 slot at that point) with an
    # unnorm-aware variant. Follow-up issue.
    # After align (which produced 6D xyz+rotvec keys), normalize those merged
    # keys to [-1, 1] so downstream ConcatTransform receives values in the
    # same range as every other normalized key in the canonical layout.
    # See EefPoseNormalizeTransform docstring for the xyz/rotvec bounds
    # convention. Skipped when there is no align step (no merged keys to
    # normalize).
    # off_eef_bounds = {}
    # if action_canonical_slots and eef_align:
    #     for k, slot in action_canonical_slots.items():
    #         if slot in ("LEFT_EEF_POSE", "RIGHT_EEF_POSE"):
    #             # Default workspace envelope: xyz +/- 2 m covers both
    #             # humanoid dual-arm and single-arm setups.
    #             off_eef_bounds[k] = {"min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 2.0]}
    #             # State-side twin
    #             sk = k.replace("action.", "state.", 1)
    #             off_eef_bounds[sk] = {"min": [-2.0, -2.0, -2.0], "max": [2.0, 2.0, 2.0]}
    # off_eef_normalize = (
    #     [EefPoseNormalizeTransform(apply_to=list(off_eef_bounds.keys()), xyz_bounds=off_eef_bounds)]
    #     if off_eef_bounds
    #     else []
    # )

    return [
        StateActionToTensor(apply_to=state_keys),
        StateActionTransform(
            apply_to=state_keys,
            normalization_modes=_norm_modes_for_class(class_name, state_keys),
        ),
        StateActionToTensor(apply_to=action_keys),
        StateActionTransform(
            apply_to=action_keys,
            normalization_modes=_norm_modes_for_class(class_name, action_keys),
        ),
        #*eef_align,
        #*off_eef_normalize,
    ]


def _standard_video_transforms(video_keys: list[str]) -> list:
    transforms = []
    for key in video_keys:
        transforms.extend([
            VideoToTensor(apply_to=[key]),
            VideoResizePad(apply_to=[key], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[key],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[key]),
        ])
    return transforms


def _rotvec_eef_transform(
    config,
    *,
    state_canonical_slots: dict[str, str],
    action_canonical_slots: dict[str, str],
    state_transform_keys: list[str] | None = None,
    pre_concat_transforms: list[ModalityTransform] | None = None,
    camera_frame_key: str | None = None,
) -> ModalityTransform:
    transforms = _standard_video_transforms(config.video_keys)
    if state_transform_keys is None:
        state_transform_keys = config.state_keys
    transforms.extend(_state_action_relative_block(
        state_keys=state_transform_keys,
        action_keys=config.action_keys,
        class_name=type(config).__name__,
        action_horizon=len(config.action_indices),
        action_canonical_slots=action_canonical_slots,
        camera_frame_key=camera_frame_key,
    ))
    if pre_concat_transforms:
        transforms.extend(pre_concat_transforms)
    transforms.extend(_concat_and_gr00t(
        video_keys=config.video_keys,
        state_keys=config.state_keys,
        action_keys=config.action_keys,
        state_canonical_slots=state_canonical_slots,
        action_canonical_slots=action_canonical_slots,
        state_horizon=len(config.observation_indices),
        action_horizon=len(config.action_indices),
    ))
    return ComposedModalityTransform(transforms=transforms)



def _agibot_mobile_transform(config) -> ModalityTransform:
    action_canonical_slots = {
        "action.left_arm":                       "LEFT_EEF_POSE",
        "action.left_gripper":                   "LEFT_GRIPPER",
        "action.right_arm":                      "RIGHT_EEF_POSE",
        "action.right_gripper":                  "RIGHT_GRIPPER",
        "action.original_action_head_position":  "HEAD_POSE",
        "action.original_action_waist_position": "WAIST_POSE",
        "action.base_velocity":                  "BASE_VELOCITY",
    }
    state_canonical_slots = {
        "state.left_arm":                      "LEFT_EEF_POSE",
        "state.left_gripper":                  "LEFT_GRIPPER",
        "state.right_arm":                     "RIGHT_EEF_POSE",
        "state.right_gripper":                 "RIGHT_GRIPPER",
        "state.original_state_head_position":  "HEAD_POSE",
        "state.original_state_waist_position": "WAIST_POSE",
        "state.base_pose":                     "BASE_POSE",
    }
    # Mobile-base columns are produced offline in canonical form:
    # state.base_pose is 6D xyz+rotvec and action.base_velocity is 6D twist.
    return _rotvec_eef_transform(
        config,
        state_canonical_slots=state_canonical_slots,
        action_canonical_slots=action_canonical_slots,
    )


def _concat_and_gr00t(
    *,
    video_keys: list[str],
    state_keys: list[str],
    action_keys: list[str],
    state_canonical_slots: dict[str, str] | None,
    action_canonical_slots: dict[str, str] | None,
    state_eef_rotation_source: dict[str, str] | None = None,
    action_eef_rotation_source: dict[str, str] | None = None,
    state_horizon: int,
    action_horizon: int,
    legacy_max_state_dim: int = 64,
    legacy_max_action_dim: int = 32,
) -> list:
    """Build the (ConcatTransform, GR00TTransform) tail of a DataConfig pipeline.

    When canonical alignment is enabled (``is_action_alignment_enabled()``),
    routes the modality through the canonical 80-D scatter using the supplied
    slot maps; otherwise falls back to the dataset's legacy concat path with
    the same max_*_dim it had before this feature existed.
    """
    if is_action_alignment_enabled():
        return [
            ConcatTransform(
                video_concat_order=video_keys,
                state_canonical_slots=state_canonical_slots,
                action_canonical_slots=action_canonical_slots,
                state_eef_rotation_source=state_eef_rotation_source or {},
                action_eef_rotation_source=action_eef_rotation_source or {},
            ),
            # NB: pi-shell rotvec continuity for the shared rotvec EE path is
            # handled per-key BEFORE normalization in the state-relative ON
            # path, while values are still in physical radians. Placing it
            # here (after normalize + scatter) was a no-op: from_rotvec on
            # values already squashed into [-1, 1] treats every frame as a
            # tiny (< pi) rotation and the double-cover check never fires.
            GR00TTransform(
                state_horizon=state_horizon,
                action_horizon=action_horizon,
                max_state_dim=get_canonical_state_dim(),
                max_action_dim=get_canonical_action_dim(),
            ),
        ]
    return [
        ConcatTransform(
            video_concat_order=video_keys,
            state_concat_order=state_keys,
            action_concat_order=action_keys,
        ),
        GR00TTransform(
            state_horizon=state_horizon,
            action_horizon=action_horizon,
            max_state_dim=legacy_max_state_dim,
            max_action_dim=legacy_max_action_dim,
        ),
    ]


class BaseDataConfig(ABC):
    @abstractmethod
    def modality_config(self) -> dict[str, ModalityConfig]:
        pass

    @abstractmethod
    def transform(self) -> ModalityTransform:
        pass


###########################################################################################

class OxeDroidDataConfig:
    video_keys = [
        "video.exterior_image_1",
        "video.exterior_image_2",
        "video.wrist_image",
    ]
    state_keys = [
        "state.eef_position",
        "state.eef_rotation",
        "state.gripper_position",
    ]
    action_keys = [
        "action.eef_position_delta",
        "action.eef_rotation_delta",
        "action.gripper_position",
    ]
    language_keys = ["annotation.language.language_instruction"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResizePad(apply_to=self.video_keys, size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
                target_rotations={
                    "state.eef_rotation": "rotation_6d",
                },
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
                target_rotations={"action.eef_rotation_delta": "axis_angle"},
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


class AgilexRoboMINDEEDataConfig(BaseDataConfig):
    """
    Agilex RoboMIND EE-only data config.

    Cameras:
    - camera_front
    - camera_left
    - camera_right

    State dim:
    - left_ee_pose: 7
    - left_gripper: 1
    - right_ee_pose: 7
    - right_gripper: 1
    total = 16

    Action dim:
    - left_ee_pose: 7
    - left_gripper: 1
    - right_ee_pose: 7
    - right_gripper: 1
    total = 16
    """

    video_keys = [
        "video.image_camera_front",
        "video.image_camera_left",
        "video.image_camera_right",
    ]

    state_keys = [
        "state.left_ee_pose",
        "state.left_gripper",
        "state.right_ee_pose",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_pose",
        "action.left_gripper",
        "action.right_ee_pose",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )

        return {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # camera_front
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(
                apply_to=[self.video_keys[0]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # camera_left
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(
                apply_to=[self.video_keys[1]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # camera_right
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(
                apply_to=[self.video_keys[2]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            # RoboMIND EE pose: 7-d xyz+quat(xyzw) -> 6-d xyz+rotvec when alignment is on.
            *(
                [
                    EefPoseAlignTransform(
                        merges=[
                            ("state.left_ee_pose",   None, "state.left_ee_pose"),
                            ("state.right_ee_pose",  None, "state.right_ee_pose"),
                            ("action.left_ee_pose",  None, "action.left_ee_pose"),
                            ("action.right_ee_pose", None, "action.right_ee_pose"),
                        ],
                        src_rotation={
                            "state.left_ee_pose":   "quaternion_xyzw",
                            "state.right_ee_pose":  "quaternion_xyzw",
                            "action.left_ee_pose":  "quaternion_xyzw",
                            "action.right_ee_pose": "quaternion_xyzw",
                        },
                    )
                ]
                if is_action_alignment_enabled()
                else []
            ),

            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_ee_pose": "LEFT_EEF_POSE",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_ee_pose": "RIGHT_EEF_POSE",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_ee_pose": "LEFT_EEF_POSE",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_ee_pose": "RIGHT_EEF_POSE",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


class RoboDojoEeposeDataConfig(AgilexRoboMINDEEDataConfig):
    """RoboDojo dual-arm EEF-pose data; defaults to 32 steps unless overridden per run."""

    video_keys = [
        "video.cam_high",
        "video.cam_left_wrist",
        "video.cam_right_wrist",
    ]
    language_keys = ["annotation.human.action.task_description"]
    action_indices = list(range(32))

    def transform(self) -> ModalityTransform:
        """Disable random image augmentation while retaining multi-view size alignment."""
        parent_transform = super().transform()
        transforms = [
            transform
            for transform in parent_transform.transforms
            if not isinstance(transform, VideoColorJitter)
        ]
        return ComposedModalityTransform(transforms=transforms)


# Backward-compatible class alias for external imports.
RoboDojoEeposeCosmos3DataConfig = RoboDojoEeposeDataConfig

class UR5_ROBOMIND_DataConfig(BaseDataConfig):
    """
    UR5 RoboMIND EE-only data config.

    Cameras:
    - top
    - left wrist
    - right wrist

    State dim:
    - left_ee_pose: 7
    - left_gripper: 1
    - right_ee_pose: 7
    - right_gripper: 1
    total = 16

    Action dim:
    - left_ee_pose: 7
    - left_gripper: 1
    - right_ee_pose: 7
    - right_gripper: 1
    total = 16
    """

    video_keys = [
        "video.image_camera_top",
        "video.image_wrist_left",
        "video.image_wrist_right",
    ]

    state_keys = [
        "state.left_ee_pose",
        "state.left_gripper",
        "state.right_ee_pose",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_pose",
        "action.left_gripper",
        "action.right_ee_pose",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )

        return {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

    def transform(self) -> ModalityTransform:
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_ee_pose": "LEFT_EEF_POSE",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_ee_pose": "RIGHT_EEF_POSE",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_ee_pose": "LEFT_EEF_POSE",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_ee_pose": "RIGHT_EEF_POSE",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
        )

class AgibotGenie1DataConfig(BaseDataConfig):
    video_keys = [
        "video.image_head_color",
        "video.image_hand_left",
        "video.image_hand_right",
    ]
    state_keys = [
        # "state.camera_position",
        "state.left_arm",
        # "state.left_hand",
        "state.left_gripper",
        "state.right_arm",
        # "state.right_hand",
        "state.right_gripper",
        "state.original_state_head_position",
        "state.original_state_waist_position",
    ]
    action_keys = [
        # "action.camera_position",
        "action.left_arm",
        # "action.left_hand",
        "action.left_gripper",
        "action.right_arm",
        # "action.right_hand",
        "action.right_gripper",
        "action.original_action_head_position",
        "action.original_action_waist_position",
    ]
    # language_keys = ["annotation.human.coarse_action"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))
    # action_indices = list(range(16))

    # Per-frame head-camera pose column (7D xyz+quat_xyzw, T_{Ck<-C0}). None on
    # this base class = static-camera behavior (no correction). Subclasses whose
    # datasets store camera-frame EEF poses (e.g. the mobile-base _q99 variants)
    # set this to "camera_pos" to route left_arm/right_arm through the camera-
    # aware RelativeActionTransform. A dataset lacking the column falls back to
    # static automatically (loader skips the absent key; transform's presence
    # gate stays off).
    camera_frame_key: str | None = None

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_keys = self.action_keys
        if self.camera_frame_key is not None:
            action_keys = action_keys + [f"action.{self.camera_frame_key}"]
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        action_canonical_slots = {
            "action.left_arm":                       "LEFT_EEF_POSE",
            "action.left_gripper":                   "LEFT_GRIPPER",
            "action.right_arm":                      "RIGHT_EEF_POSE",
            "action.right_gripper":                  "RIGHT_GRIPPER",
            "action.original_action_head_position":  "HEAD_POSE",
            "action.original_action_waist_position": "WAIST_POSE",
        }
        state_canonical_slots = {
            "state.left_arm":                      "LEFT_EEF_POSE",
            "state.left_gripper":                  "LEFT_GRIPPER",
            "state.right_arm":                     "RIGHT_EEF_POSE",
            "state.right_gripper":                 "RIGHT_GRIPPER",
            "state.original_state_head_position":  "HEAD_POSE",
            "state.original_state_waist_position": "WAIST_POSE",
        }
        return _rotvec_eef_transform(
            self,
            state_canonical_slots=state_canonical_slots,
            action_canonical_slots=action_canonical_slots,
            camera_frame_key=self.camera_frame_key,
        )


class AgibotGenie1DataConfig_HeadphoneLeftMinMax(AgibotGenie1DataConfig):
    """headphone_new variant: identical to AgibotGenie1DataConfig except the
    left arm is normalized with min_max instead of q99 (see the matching
    _NORMALIZATION_MODE_MAP entry). Norm mode is resolved by class name via
    _norm_modes_for_class(type(config).__name__), so this empty subclass is
    enough to switch only the left-arm mode without touching the shared
    agibot_genie1 config used by mouse/cup/etc.
    """
    pass


class AgibotGenie1DataConfig_MinMax(AgibotGenie1DataConfig):
    """Full min_max variant of the base agibot_genie1 config. Identical
    modality keys / transform / camera_frame_key=None as AgibotGenie1DataConfig,
    but every dim is normalized with min_max (see the matching
    _NORMALIZATION_MODE_MAP entry). Norm mode is resolved by class name, so
    this empty subclass switches all dims to min_max without touching the
    shared agibot_genie1 config used by mouse/cup/etc.
    """
    pass


class AgibotGenie1JointDataConfig(AgibotGenie1DataConfig):
    video_keys = [
        "video.image_head_color",
        "video.image_hand_left",
        "video.image_hand_right",
    ]
    state_keys = [
     # "state.camera_position",
        "state.left_arm",
        "state.left_hand",
        "state.right_arm",
        "state.right_hand",
        "state.original_state_head_position",
        "state.original_state_waist_position",
    ]
    action_keys = [
     # "action.camera_position",
        "action.left_arm_joint",
        "action.right_arm_joint",
        "action.left_hand_joint",
        "action.right_hand_joint",
        "action.original_action_waist_position",
    ]
    language_keys = ["annotation.human.coarse_action"]
    observation_indices = [0]
    action_indices = list(range(30))
    # action_indices = list(range(16))


class EgoDexDataConfig(BaseDataConfig):
    video_keys = [
        "video.image"
    ]
    state_keys = [
        "state.left_pose",
        "state.left_gripper",
        "state.right_pose",
        "state.right_gripper",
    ]
    action_keys = ["action.left_pose", "action.left_gripper", "action.right_pose", "action.right_gripper"]

    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    # action_indices = list(range(16))
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_pose": "LEFT_EEF_POSE",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_pose": "RIGHT_EEF_POSE",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_pose": "LEFT_EEF_POSE",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_pose": "RIGHT_EEF_POSE",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
        )

class EgoDexFourierDataConfig(EgoDexDataConfig):
    state_keys = [
        "state.left_pose",
        "state.left_hand",
        "state.right_pose",
        "state.right_hand",
    ]
    action_keys = ["action.left_pose", "action.left_hand", "action.right_pose", "action.right_hand"]


class InternDataA1_Aloha_DataConfig(BaseDataConfig):
    video_keys = [
        "video.image_head_rgb",
        "video.image_hand_left_rgb",
        "video.image_hand_right_rgb"
    ]
    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper"
    ]
    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper"
    ]
    language_keys = ["annotation.human.coarse_action"]
    # language_keys = ["annotation.task_index"]
    # language_keys = ["task_index"]
    observation_indices = [0]
    action_indices = list(range(30))
    # action_indices = list(range(14))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms
            # video transforms - 为每个视角分别应用，避免不同尺寸的 concatenation 错误
            # 第一个视角：image_head_rgb
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),
            
            # 第二个视角：image_hand_left_rgb
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),
            
            # 第三个视角：image_hand_right_rgb
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            # Ensure2D(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            # Ensure2D(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                # max_action_dim=32,
                max_action_dim=14,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################


class OxeBridgeDataConfig:
    video_keys = [
        "video.image_0",
    ]
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.roll",
        "state.pitch",
        "state.yaw",
        "state.pad",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms
            # VideoToTensor(apply_to=self.video_keys),
            # VideoCrop(apply_to=self.video_keys, scale=0.95),
            # VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            # VideoColorJitter(
            #     apply_to=self.video_keys,
            #     brightness=0.3,
            #     contrast=0.4,
            #     saturation=0.5,
            #     hue=0.08,
            # ),
            # VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # concat transforms
            # ConcatTransform(
            #     # video_concat_order=self.video_keys,
            #     state_concat_order=self.state_keys,
            #     action_concat_order=self.action_keys,
            # ),
            # GR00TTransform(
            #     state_horizon=len(self.observation_indices),
            #     action_horizon=len(self.action_indices),
            #     max_state_dim=64,
            #     max_action_dim=32,
            # ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################

class OxeRT1DataConfig:
    video_keys = [
        "video.image",
    ]
    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.rx",
        "state.ry",
        "state.rz",
        "state.rw",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms
            # VideoToTensor(apply_to=self.video_keys),
            # VideoCrop(apply_to=self.video_keys, scale=0.95),
            # VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            # VideoColorJitter(
            #     apply_to=self.video_keys,
            #     brightness=0.3,
            #     contrast=0.4,
            #     saturation=0.5,
            #     hue=0.08,
            # ),
            # VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # concat transforms
            # ConcatTransform(
            #     # video_concat_order=self.video_keys,
            #     state_concat_order=self.state_keys,
            #     action_concat_order=self.action_keys,
            # ),
            # GR00TTransform(
            #     state_horizon=len(self.observation_indices),
            #     action_horizon=len(self.action_indices),
            #     max_state_dim=64,
            #     max_action_dim=32,
            # ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################


class SingleFrankaRobotiqDeltaEefDataConfig:
    video_keys = [
        "video.base_view",
        "video.ego_view",
    ]
    state_keys = [
        "state.eef_position",
        "state.eef_rotation",
    ]
    action_keys = [
        "action.delta_eef_position",
        "action.delta_eef_rotation",
        "action.gripper_close",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################

class Libero4in1DataConfig:
    video_keys = [
        "video.primary_image",
        "video.wrist_image",
    ]

    state_keys = [
        "state.x",
        "state.y",
        "state.z",
        "state.roll",
        "state.pitch",
        "state.yaw",
        "state.pad",
        "state.gripper",
    ]
    action_keys = [
        "action.x",
        "action.y",
        "action.z",
        "action.roll",
        "action.pitch",
        "action.yaw",
        "action.gripper",
    ]

    language_keys = ["annotation.human.action.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))


    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
            apply_to=self.action_keys,
            normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
        ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################


class SingleFrankaRobotiqDeltaJointsDataConfig:
    video_keys = [
        "video.base_view",
        "video.ego_view",
    ]
    state_keys = [
        "state.joints",
    ]
    action_keys = [
        "action.delta_joints",
        "action.gripper_close",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


###########################################################################################

class FourierGr1ArmsWaistDataConfig:
    video_keys = ["video.ego_view"]
    state_keys = [
        "state.left_arm",
        "state.right_arm",
        "state.left_hand",
        "state.right_hand",
        "state.waist",
    ]
    action_keys = [
        "action.left_arm",
        "action.right_arm",
        "action.left_hand",
        "action.right_hand",
        "action.waist",
    ]
    language_keys = ["annotation.human.coarse_action"]
    observation_indices = [0]
    action_indices = list(range(30))

    def __init__(self):
        # self.set_relative_action_keys()
        super().__init__()


    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs
    
    # def set_relative_action_keys(self):
    #     action_config = MODALITY_CONFIGS["gr1"]["action"]
    #     if action_config.action_configs is None:
    #         raise ValueError("Action configs are not set")
    #     relative_action_info = [
    #         {
    #             "key": f"action.{key}",  # 添加 "action." 前缀以匹配 apply_to 格式
    #             "type": cfg.type,
    #             "format": cfg.format,
    #         }
    #         for key, cfg in zip(action_config.modality_keys, action_config.action_configs)
    #         if cfg.rep == ActionRepresentation.RELATIVE
    #     ]
    #     self.relative_action_keys = [info["key"] for info in relative_action_info]
    #     self.relative_action_info = relative_action_info
        # self.relative_action_keys = []
        # self.relative_action_info = []

    def transform(self) -> ModalityTransform:
        state_canonical_slots = {
            "state.left_arm": "LEFT_EEF_POSE",
            "state.right_arm": "RIGHT_EEF_POSE",
            "state.left_hand": "LEFT_DEX_JOINT",
            "state.right_hand": "RIGHT_DEX_JOINT",
            "state.waist": "WAIST_POSE",
        }
        action_canonical_slots = {
            "action.left_arm": "LEFT_EEF_POSE",
            "action.right_arm": "RIGHT_EEF_POSE",
            "action.left_hand": "LEFT_DEX_JOINT",
            "action.right_hand": "RIGHT_DEX_JOINT",
            "action.waist": "WAIST_POSE",
        }
        transforms = [
            *_state_action_relative_block(
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                class_name=type(self).__name__,
                action_horizon=len(self.action_indices),
                action_canonical_slots=action_canonical_slots,
            ),
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots=state_canonical_slots,
                action_canonical_slots=action_canonical_slots,
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

###########################################################################################


class FourierGr1ArmsWaistCosmos3DataConfig(FourierGr1ArmsWaistDataConfig):
    """Robocasa GR1 data with the 32-step action sequence used by Cosmos3 policy training."""

    action_indices = list(range(32))


###########################################################################################

class SO101Config:
    #input
    video_keys = [
        "video.primary_image",
        "video.wrist_image",
    ]

    state_keys = [
        "state.shoulder_pan.pos",
        "state.shoulder_lift.pos",
        "state.elbow_flex.pos",
        "state.wrist_flex.pos",
        "state.wrist_roll.pos",
        "state.gripper.pos",
    ]
    language_keys = ["annotation.human.action.task_description"]

    # output
    action_keys = [
        "action.shoulder_pan.pos",
        "action.shoulder_lift.pos",
        "action.elbow_flex.pos",
        "action.wrist_flex.pos",
        "action.wrist_roll.pos",
        "action.gripper.pos",
    ]


    observation_indices = [0]
    action_indices = list(range(30))


    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class GalaxeaR1LiteDataConfig:
    """
    Galaxea R1Lite 机器人数据配置
    
    State 维度总计: 33维
    - left_arm (6)
    - right_arm (6)
    - chassis (3)
    - torso (4)
    - left_gripper (1) + right_gripper (1)
    - left_ee_pose (6) + right_ee_pose (6), offline xyz+rotvec
    
    Action 维度总计: 14维
    - left_arm (6) + right_arm (6)
    - left_gripper (1) + right_gripper (1)
    """

    video_keys = [
        "video.head_rgb",
        "video.left_wrist_rgb",
        "video.right_wrist_rgb",
    ]

    state_keys = [
        "state.left_arm",
        "state.left_gripper",
        "state.right_arm",
        "state.right_gripper",
        "state.left_ee_pose",
        "state.right_ee_pose",
        "state.chassis",
        "state.torso",
    ]

    action_keys = [
        "action.left_arm",
        "action.left_gripper",
        "action.right_arm",
        "action.right_gripper",
    ]

    language_keys = ["annotation.task_index"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms - 分别处理每个视角
            # 头部RGB相机
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # 左手腕RGB相机
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # 右手腕RGB相机
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)
            ),

            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys)
            ),
            # concat transforms
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                    # Action is joint-controlled, so state carries joint as the
                    # control-aligned representation. EE pose (forward-kinematics
                    # derived) is ALSO scattered as auxiliary observation -- the
                    # model can use it freely; loss is computed on action only.
                    "state.left_arm":       "LEFT_ARM_JOINT",
                    "state.left_gripper":   "LEFT_GRIPPER",
                    "state.right_arm":      "RIGHT_ARM_JOINT",
                    "state.right_gripper":  "RIGHT_GRIPPER",
                    "state.left_ee_pose":   "LEFT_EEF_POSE",
                    "state.right_ee_pose":  "RIGHT_EEF_POSE",
                    "state.chassis":        "BASE_VELOCITY",
                    "state.torso":          "WAIST_POSE",
                },
                action_canonical_slots={
                    "action.left_arm":      "LEFT_ARM_JOINT",
                    "action.left_gripper":  "LEFT_GRIPPER",
                    "action.right_arm":     "RIGHT_ARM_JOINT",
                    "action.right_gripper": "RIGHT_GRIPPER",
                },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)


class GalaxeaR1LiteMobileBaseDataConfig(GalaxeaR1LiteDataConfig):
    """Galaxea R1Lite rotvec dataset with explicit mobile-base action.

    Use this only after preprocessing has added offline canonical base keys:
    state.base_pose (6D xyz+rotvec), state.base_velocity, action.base_velocity.
    """

    state_keys = [
        "state.left_arm",
        "state.left_gripper",
        "state.right_arm",
        "state.right_gripper",
        "state.left_ee_pose",
        "state.right_ee_pose",
        "state.base_pose",
        "state.base_velocity",
        "state.torso",
    ]
    action_keys = GalaxeaR1LiteDataConfig.action_keys + [
        "action.base_velocity",
    ]

    def transform(self):
        transforms = [
            # video transforms - 分别处理每个视角
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            StateActionToTensor(apply_to=self.state_keys + self.action_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # Offline base keys are already in canonical form; concat scatters
            # them directly into the current canonical layout.
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                    "state.left_arm":       "LEFT_ARM_JOINT",
                    "state.left_gripper":   "LEFT_GRIPPER",
                    "state.right_arm":      "RIGHT_ARM_JOINT",
                    "state.right_gripper":  "RIGHT_GRIPPER",
                    "state.left_ee_pose":   "LEFT_EEF_POSE",
                    "state.right_ee_pose":  "RIGHT_EEF_POSE",
                    "state.base_pose":      "BASE_POSE",
                    "state.base_velocity":  "BASE_VELOCITY",
                    "state.torso":          "WAIST_POSE",
                },
                action_canonical_slots={
                    "action.left_arm":      "LEFT_ARM_JOINT",
                    "action.left_gripper":  "LEFT_GRIPPER",
                    "action.right_arm":     "RIGHT_ARM_JOINT",
                    "action.right_gripper": "RIGHT_GRIPPER",
                    "action.base_velocity": "BASE_VELOCITY",
                },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

class ArxX5DataConfig:
    video_keys = [
        "video.cam_high",
        "video.cam_left_wrist",
        "video.cam_right_wrist",
    ]
    state_keys = [
        "state.left_joints",
        "state.right_joints",
        "state.left_gripper",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_joints",
        "action.right_joints",
        "action.left_gripper",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

###########################################################################################


class AgilexDataConfig:
    video_keys = [
        "video.image_high",
        "video.image_left_wrist",
        "video.image_right_wrist",
    ]
    state_keys = [
        "state.left_arm",
        "state.left_gripper",
        "state.right_arm",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_arm",
        "action.left_gripper",
        "action.right_arm",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.coarse_action"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            # VideoCrop(apply_to=self.video_keys, scale=0.95),
            # VideoResize(apply_to=self.video_keys, height=224, width=224, interpolation="linear"),
            VideoResizePad(apply_to=self.video_keys, size=224, interpolation="linear", fill_value=0.0), 
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
             # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,  
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class RoboTwinEgoDataConfig(BaseDataConfig):
    video_keys = ["video.image"]
    state_keys = [
        "state.right_pose",
        "state.right_gripper",
        "state.left_pose",
        "state.left_gripper",
    ]
    action_keys = [
        "action.right_pose",
        "action.right_gripper",
        "action.left_pose",
        "action.left_gripper",
    ]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )

        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )

        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )

        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )

        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

        return modality_configs

    def transform(self) -> ModalityTransform:
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            # VideoCrop(apply_to=self.video_keys, scale=0.95),
            VideoResizePad(apply_to=self.video_keys, size=224, interpolation="linear", fill_value=0.0),
            # VideoColorJitter(
            #     apply_to=self.video_keys,
            #     brightness=0.3,
            #     contrast=0.4,
            #     saturation=0.5,
            #     hue=0.08,
            # ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # StateActionSinCosTransform(apply_to=self.state_keys),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # concat transforms
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

class RoboTwinDataConfig(BaseDataConfig):
    video_keys = ["video.image_high", "video.image_left_wrist", "video.image_right_wrist"]
    state_keys = [
        "state.right_arm",
        "state.right_gripper",
        "state.left_arm",
        "state.left_gripper",
    ]
    action_keys = [
        "action.right_arm",
        "action.right_gripper",
        "action.left_arm",
        "action.left_gripper",
    ]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(50))

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )

        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )

        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )

        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )

        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }

        return modality_configs

    def transform(self) -> ModalityTransform:
        state_canonical_slots = {
            "state.right_arm": "RIGHT_EEF_POSE",
            "state.right_gripper": "RIGHT_GRIPPER",
            "state.left_arm": "LEFT_EEF_POSE",
            "state.left_gripper": "LEFT_GRIPPER",
        }
        action_canonical_slots = {
            "action.right_arm": "RIGHT_EEF_POSE",
            "action.right_gripper": "RIGHT_GRIPPER",
            "action.left_arm": "LEFT_EEF_POSE",
            "action.left_gripper": "LEFT_GRIPPER",
        }
        transforms = [
            *_state_action_relative_block(
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                class_name=type(self).__name__,
                action_horizon=len(self.action_indices),
                action_canonical_slots=action_canonical_slots,
            ),
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots=state_canonical_slots,
                action_canonical_slots=action_canonical_slots,
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

class RoboTwinDataConfigReversed(RoboTwinDataConfig):
    state_keys = [
        "state.left_arm",
        "state.left_gripper",
        "state.right_arm",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_arm",
        "action.left_gripper",
        "action.right_arm",
        "action.right_gripper",
    ]
    action_indices = list(range(30))

###########################################################################################


class RoboTwinNvwaDataConfig(BaseDataConfig):
    video_keys = ["video.image"]
    state_keys = [
        "state.left_pose",
        "state.left_gripper",
        "state.right_pose",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_pose",
        "action.left_gripper",
        "action.right_pose",
        "action.right_gripper",
    ]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self) -> ModalityTransform:
        transforms = [
            # video transforms
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(apply_to=self.video_keys, size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            # StateActionTransform(
            #     apply_to=self.state_keys,
            #     normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            # ),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # StateActionTransform(
            #     apply_to=self.action_keys,
            #     normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            # ),
            # concat transforms
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                    "state.left_pose":    "LEFT_EEF_POSE",
                    "state.left_gripper": "LEFT_GRIPPER",
                    "state.right_pose":   "RIGHT_EEF_POSE",
                    "state.right_gripper":"RIGHT_GRIPPER",
                },
                action_canonical_slots={
                    "action.left_pose":    "LEFT_EEF_POSE",
                    "action.left_gripper": "LEFT_GRIPPER",
                    "action.right_pose":   "RIGHT_EEF_POSE",
                    "action.right_gripper":"RIGHT_GRIPPER",
                },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

class RoboTwinNvwaDataConfigSubtask(RoboTwinNvwaDataConfig):
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]

class AgibotGenie1DataConfig_NewCam(AgibotGenie1DataConfig):
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]
    action_indices = list(range(32))

    def transform(self) -> ModalityTransform:
        """Disable random image augmentation while retaining multi-view size alignment."""
        parent_transform = super().transform()
        transforms = [
            transform
            for transform in parent_transform.transforms
            if not isinstance(transform, VideoColorJitter)
        ]
        return ComposedModalityTransform(transforms=transforms)



class AgibotGenie1DataConfig_NewCam_q99(AgibotGenie1DataConfig):
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]
    # Mobile-base agibot: left_arm/right_arm EEF poses are in the per-frame head-
    # camera frame; enable the camera-frame correction (maps C_k -> chunk[0]
    # C_base before the relative math). Matches _AGIBOT_G1_SUBTASK_CONFIG_CAMCORR.
    camera_frame_key = "camera_pos"


class AgibotGenie1DataConfig_NewCam_q99_NoCam(AgibotGenie1DataConfig_NewCam_q99):
    # No-camera-correction variant: identical to NewCam_q99 (q99 normalization,
    # relative EEF, same state/action keys) but WITHOUT the camera-frame
    # correction. Use for G1 desk datasets whose parquet has NO camera_pos
    # column. Setting camera_frame_key=None drops the injected action.camera_pos
    # modality key, so _check_integrity no longer fails on the missing column,
    # and RelativeActionTransform runs in the static (no-correction) frame --
    # keeping training / open-loop eval / real-robot inference consistent.
    camera_frame_key: str | None = None


class AgibotGenie1DataConfig_NewCamMobile(AgibotGenie1DataConfig_NewCam_q99):
    # Out of scope for the camera-frame correction: the *_mobile tags have no
    # camera-corrected MODALITY_CONFIGS entry and _agibot_mobile_transform does
    # not thread the camera key. Explicitly opt out so the inherited q99 flag
    # does not add an unhandled action.camera_pos key here.
    camera_frame_key: str | None = None
    state_keys = AgibotGenie1DataConfig_NewCam_q99.state_keys + [
        "state.base_pose",
    ]
    action_keys = AgibotGenie1DataConfig_NewCam_q99.action_keys + [
        "action.base_velocity",
    ]

    def transform(self) -> ModalityTransform:
        return _agibot_mobile_transform(self)


GripperNvwaDataConfigSubtask = RoboTwinNvwaDataConfigSubtask

GripperNvwaDataConfig = RoboTwinNvwaDataConfig


class RetargetG1MibotDataConfigSubtask(RoboTwinNvwaDataConfigSubtask):
    """G1-retargeted bimanual EEF poses expressed in verified MiBot axes."""

    def modality_config(self) -> dict[str, ModalityConfig]:
        config = super().modality_config()
        config["state"].modality_keys.extend(
            ["state.camera_pos", "state.mibot_invalid"]
        )
        config["action"].modality_keys.extend(
            ["action.camera_pos", "action.mibot_invalid"]
        )
        return config

    def transform(self) -> ModalityTransform:
        state_canonical_slots = {
            "state.left_pose": "LEFT_EEF_POSE",
            "state.left_gripper": "LEFT_GRIPPER",
            "state.right_pose": "RIGHT_EEF_POSE",
            "state.right_gripper": "RIGHT_GRIPPER",
        }
        action_canonical_slots = {
            "action.left_pose": "LEFT_EEF_POSE",
            "action.left_gripper": "LEFT_GRIPPER",
            "action.right_pose": "RIGHT_EEF_POSE",
            "action.right_gripper": "RIGHT_GRIPPER",
        }
        state_invalid_key = "state.mibot_invalid"
        action_invalid_key = "action.mibot_invalid"
        transforms = [
            *_standard_video_transforms(self.video_keys),
            StateActionToTensor(apply_to=[state_invalid_key, action_invalid_key]),
            _BooleanOutlierSourceTransform(
                state_key=state_invalid_key,
                action_key=action_invalid_key,
                slot_names=["LEFT_EEF_POSE", "LEFT_GRIPPER", "RIGHT_EEF_POSE", "RIGHT_GRIPPER"],
            ),
            *_state_action_relative_block(
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                class_name=type(self).__name__,
                action_horizon=len(self.action_indices),
                action_canonical_slots=action_canonical_slots,
                camera_frame_key="camera_pos",
                camera_reference_key="camera_pos",
            ),
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots=state_canonical_slots,
                action_canonical_slots=action_canonical_slots,
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
            _OutlierMaskPatchTransform(),
        ]
        return ComposedModalityTransform(transforms=transforms)


class RetargetG1MibotNoCamDataConfigSubtask(RetargetG1MibotDataConfigSubtask):
    """MiBot-relative human actions without moving head-camera compensation."""

    def modality_config(self) -> dict[str, ModalityConfig]:
        config = RoboTwinNvwaDataConfigSubtask.modality_config(self)
        config["state"].modality_keys.append("state.mibot_invalid")
        config["action"].modality_keys.append("action.mibot_invalid")
        return config

    def transform(self) -> ModalityTransform:
        state_canonical_slots = {
            "state.left_pose": "LEFT_EEF_POSE",
            "state.left_gripper": "LEFT_GRIPPER",
            "state.right_pose": "RIGHT_EEF_POSE",
            "state.right_gripper": "RIGHT_GRIPPER",
        }
        action_canonical_slots = {
            "action.left_pose": "LEFT_EEF_POSE",
            "action.left_gripper": "LEFT_GRIPPER",
            "action.right_pose": "RIGHT_EEF_POSE",
            "action.right_gripper": "RIGHT_GRIPPER",
        }
        state_invalid_key = "state.mibot_invalid"
        action_invalid_key = "action.mibot_invalid"
        transforms = [
            *_standard_video_transforms(self.video_keys),
            StateActionToTensor(apply_to=[state_invalid_key, action_invalid_key]),
            _BooleanOutlierSourceTransform(
                state_key=state_invalid_key,
                action_key=action_invalid_key,
                slot_names=[
                    "LEFT_EEF_POSE",
                    "LEFT_GRIPPER",
                    "RIGHT_EEF_POSE",
                    "RIGHT_GRIPPER",
                ],
            ),
            *_state_action_relative_block(
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                class_name=type(self).__name__,
                action_horizon=len(self.action_indices),
                action_canonical_slots=action_canonical_slots,
                camera_frame_key=None,
                camera_reference_key=None,
            ),
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots=state_canonical_slots,
                action_canonical_slots=action_canonical_slots,
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
            _OutlierMaskPatchTransform(),
        ]
        return ComposedModalityTransform(transforms=transforms)


class RetargetG1MibotNvwaV2DataConfigSubtask(RetargetG1MibotDataConfigSubtask):
    """Correct NVWA camera convention: camera_pos is T_{C0<-Ck}."""

    def transform(self) -> ModalityTransform:
        state_canonical_slots = {
            "state.left_pose": "LEFT_EEF_POSE",
            "state.left_gripper": "LEFT_GRIPPER",
            "state.right_pose": "RIGHT_EEF_POSE",
            "state.right_gripper": "RIGHT_GRIPPER",
        }
        action_canonical_slots = {
            "action.left_pose": "LEFT_EEF_POSE",
            "action.left_gripper": "LEFT_GRIPPER",
            "action.right_pose": "RIGHT_EEF_POSE",
            "action.right_gripper": "RIGHT_GRIPPER",
        }
        state_invalid_key = "state.mibot_invalid"
        action_invalid_key = "action.mibot_invalid"
        transforms = [
            *_standard_video_transforms(self.video_keys),
            StateActionToTensor(apply_to=[state_invalid_key, action_invalid_key]),
            _BooleanOutlierSourceTransform(
                state_key=state_invalid_key,
                action_key=action_invalid_key,
                slot_names=["LEFT_EEF_POSE", "LEFT_GRIPPER", "RIGHT_EEF_POSE", "RIGHT_GRIPPER"],
            ),
            *_state_action_relative_block(
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                class_name=type(self).__name__,
                action_horizon=len(self.action_indices),
                action_canonical_slots=action_canonical_slots,
                camera_frame_key="camera_pos",
                camera_reference_key="camera_pos",
                camera_pose_convention="nvwa_c0_from_ck_v2",
            ),
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots=state_canonical_slots,
                action_canonical_slots=action_canonical_slots,
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
            _OutlierMaskPatchTransform(),
        ]
        return ComposedModalityTransform(transforms=transforms)

class HandNvwaDataConfigSubtask(EgoDexFourierDataConfig):
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]


class _FingerPositionsNormalizeTransform(ModalityTransform):
    """Normalize a packed fingertip-positions key (n_fingers x 3 = 15D xyz)
    to [-1, 1] by dividing each element by ``xyz_bound`` and clipping."""
    apply_to: list[str] = []
    xyz_bound: float = 1.0
    def apply(self, data: dict) -> dict:
        for key in self.apply_to:
            if key not in data:
                continue
            val = data[key]
            arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
            arr = np.clip(arr / float(self.xyz_bound), -1.0, 1.0).astype(np.float32, copy=False)
            if isinstance(val, torch.Tensor):
                data[key] = torch.from_numpy(arr).to(device=val.device, dtype=val.dtype)
            else:
                data[key] = arr
        return data


class HandposeNvwaDataConfig(BaseDataConfig):
    """NVWA human-hand pose data, v2 schema (0605_4p5kr_clean_handpose_v2).

    Consumes 4 pre-packed state / action columns produced offline by
    scripts/dafeng_scripts/dev_tests/preprocess_handpose_nvwa_axisangle.py:
      - {observation.state, action}.left_wrist_pose       (6D: xyz + rotvec)
      - {observation.state, action}.right_wrist_pose      (6D: xyz + rotvec)
      - {observation.state, action}.left_finger_positions (15D: 5 x xyz)
      - {observation.state, action}.right_finger_positions(15D)

    The preprocess step already handled everything the old runtime pipeline
    used to do inline: rot6d -> rotvec merge, per-finger xyz packing, IK-
    failure outlier zeroing (frames with |xyz| > 3 m), and per-episode
    rotvec unwrap along the time axis. Outlier frames are flagged in a
    separate `is_outlier` parquet column and have their wrist_pose /
    finger_positions already zeroed in place.

    Canonical layout:
      wrist_pose (6D)          -> LEFT/RIGHT_EEF_POSE
      finger_positions (15D)   -> LEFT/RIGHT_DEX_HAND (cartesian fingertip xyz)
    """

    video_keys = ["video.cam_left"]

    state_keys = [
        "state.left_wrist_pose",
        "state.right_wrist_pose",
        "state.left_finger_positions",
        "state.right_finger_positions",
    ]
    action_keys = [k.replace("state.", "action.") for k in state_keys]

    language_keys = ["annotation.human.coarse_action"]
    observation_indices = [0]
    action_indices = list(range(30))

    # Per-frame head-camera pose column (7D xyz+quat_xyzw, T_{Ck<-C0}). Loaded
    # at the action delta indices and consumed by RelativeActionTransform to map
    # wrist poses into the first-frame (C0) frame. Not a model output: excluded
    # from canonical slots, normalization, and the final action concat.
    camera_frame_key = "camera_pos"
    # New versioned datasets may expose the same physical camera_pos column
    # independently at state indices. Existing v2 datasets keep this disabled.
    camera_reference_frame_key: str | None = None
    state_outlier_key: str | None = None
    action_outlier_key: str | None = None

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices, modality_keys=self.video_keys
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys
                + (
                    [f"state.{self.camera_reference_frame_key}"]
                    if self.camera_reference_frame_key is not None
                    else []
                )
                + ([f"state.{self.state_outlier_key}"] if self.state_outlier_key is not None else []),
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys
                + [f"action.{self.camera_frame_key}"]
                + ([f"action.{self.action_outlier_key}"] if self.action_outlier_key is not None else []),
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices, modality_keys=self.language_keys
            ),
        }

    def transform(self) -> ModalityTransform:
        # v2 pipeline (Align/Pack/OutlierFlag/RotvecContinuity all done offline):
        #   video ...
        #   StateActionToTensor(state + action)
        #   [RelativeActionTransform  if state-relative EEF is ON]
        #   [RotvecContinuityTransform if relative is ON]      # unwrap chunk-relative rotvec
        #   StateActionTransform(state + action, min_max via stats.json)
        #   _concat_and_gr00t

        state_canonical_slots = {
            "state.left_wrist_pose":         "LEFT_EEF_POSE",
            "state.right_wrist_pose":        "RIGHT_EEF_POSE",
            "state.left_finger_positions":   "LEFT_DEX_HAND",
            "state.right_finger_positions":  "RIGHT_DEX_HAND",
        }
        action_canonical_slots = {
            "action.left_wrist_pose":        "LEFT_EEF_POSE",
            "action.right_wrist_pose":       "RIGHT_EEF_POSE",
            "action.left_finger_positions":  "LEFT_DEX_HAND",
            "action.right_finger_positions": "RIGHT_DEX_HAND",
        }
        rel_eef_transforms, rel_eef_keys = _maybe_relative_eef_transform(
            action_canonical_slots,
            camera_frame_key=self.camera_frame_key,
            camera_reference_key=self.camera_reference_frame_key,
        )

        camera_data_key = f"action.{self.camera_frame_key}"
        state_camera_data_keys = (
            [f"state.{self.camera_reference_frame_key}"]
            if self.camera_reference_frame_key is not None
            else []
        )
        outlier_data_keys = []
        if self.state_outlier_key is not None:
            outlier_data_keys.append(f"state.{self.state_outlier_key}")
        if self.action_outlier_key is not None:
            outlier_data_keys.append(f"action.{self.action_outlier_key}")
        transforms: list = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(apply_to=self.video_keys, size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            # Include the camera pose key so it is tensorized before
            # RelativeActionTransform reads it; it is NOT normalized or concatenated.
            StateActionToTensor(
                apply_to=(
                    self.state_keys
                    + self.action_keys
                    + [camera_data_key]
                    + state_camera_data_keys
                    + outlier_data_keys
                )
            ),
        ]

        if self.state_outlier_key is not None and self.action_outlier_key is not None:
            transforms.append(
                _BooleanOutlierSourceTransform(
                    state_key=f"state.{self.state_outlier_key}",
                    action_key=f"action.{self.action_outlier_key}",
                    slot_names=["LEFT_EEF_POSE", "RIGHT_EEF_POSE", "LEFT_DEX_HAND", "RIGHT_DEX_HAND"],
                )
            )

        if rel_eef_keys:
            # SE(3) chunk-relative on wrist_pose (T_ref^{-1} @ T_k). Uses raw
            # state.wrist_pose as reference (state chunk length 1).
            transforms.extend(rel_eef_transforms)
            # pi-shell unwrap of the RELATIVE rotvec chunk. Only ON action side;
            # state chunk length is 1 which unwrap_rotvec_sequence early-returns
            # as a no-op. Absolute rotvec is already unwrapped by preprocess.
            transforms.append(
                RotvecContinuityTransform(keys=rel_eef_keys, time_axis=-2)
            )

        transforms.extend([
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
                relative_action_keys=rel_eef_keys,
                action_horizon=len(self.action_indices),
            ),
        ])

        transforms.extend(
            _concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots=state_canonical_slots,
                action_canonical_slots=action_canonical_slots,
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            )
        )
        if self.state_outlier_key is not None and self.action_outlier_key is not None:
            transforms.append(_OutlierMaskPatchTransform())
        return ComposedModalityTransform(transforms=transforms)


class HandposeNvwaDataConfigSubtask(HandposeNvwaDataConfig):
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]


class HandposeNvwaMibotDataConfigSubtask(HandposeNvwaDataConfigSubtask):
    """Versioned MCP/MiBot contract with an unshifted state-camera reference."""

    camera_reference_frame_key = "camera_pos"
    state_outlier_key = "mibot_invalid"
    action_outlier_key = "mibot_invalid"


class GripperNvwaDataConfigSubtask_Left(RoboTwinNvwaDataConfig):
    video_keys = ["video.cam_left"]
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]

###########################################################################################


class InternSplitAlohaDataConfig:

    video_keys = [
        "video.image_head_rgb",
        "video.image_hand_left_rgb",
        "video.image_hand_right_rgb",
    ]

    state_keys = [
        "state.left_ee_to_robot",
        "state.left_gripper",
        "state.right_ee_to_robot",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_to_robot",
        "action.left_gripper",
        "action.right_ee_to_robot",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.coarse_action"]

    observation_indices = [0]
    # action_indices = list(range(30))
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_ee_to_robot":  "LEFT_EEF_POSE",
                "state.left_gripper":      "LEFT_GRIPPER",
                "state.right_ee_to_robot": "RIGHT_EEF_POSE",
                "state.right_gripper":     "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_ee_to_robot":  "LEFT_EEF_POSE",
                "action.left_gripper":      "LEFT_GRIPPER",
                "action.right_ee_to_robot": "RIGHT_EEF_POSE",
                "action.right_gripper":     "RIGHT_GRIPPER",
            },
        )

class InternGenie1DataConfig:

    video_keys = [
        "video.image_head_rgb",
        "video.image_hand_left_rgb",
        "video.image_hand_right_rgb",
    ]

    state_keys = [
        "state.left_ee_to_robot",
        "state.left_gripper",
        "state.right_ee_to_robot",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_to_robot",
        "action.left_gripper",
        "action.right_ee_to_robot",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.coarse_action"]

    observation_indices = [0]
    # action_indices = list(range(30))
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_ee_to_robot":  "LEFT_EEF_POSE",
                "state.left_gripper":      "LEFT_GRIPPER",
                "state.right_ee_to_robot": "RIGHT_EEF_POSE",
                "state.right_gripper":     "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_ee_to_robot":  "LEFT_EEF_POSE",
                "action.left_gripper":      "LEFT_GRIPPER",
                "action.right_ee_to_robot": "RIGHT_EEF_POSE",
                "action.right_gripper":     "RIGHT_GRIPPER",
            },
        )


class DreamZeroDROID_DataConfig(BaseDataConfig):
    video_keys = [
        "video.exterior_image_1_left",
        "video.exterior_image_2_left",
        "video.wrist_image_left",
    ]
    state_keys = [
        "state.cartesian_position",
        "state.gripper_position",
    ]
    action_keys = [
        "action.cartesian_position",
        "action.gripper_position",
    ]
    language_keys = ["annotation.language.language_instruction"]
    # language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))
    # action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.cartesian_position": "RIGHT_EEF_POSE",
                "state.gripper_position": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.cartesian_position": "RIGHT_EEF_POSE",
                "action.gripper_position": "RIGHT_GRIPPER",
            },
        )

class AgibotGenie1DataConfig_GenieSim3(AgibotGenie1DataConfig):
    """GenieSim A2D quaternion EEF + head + waist + mobile-base interface."""

    video_keys = [
        "video.image_top_head_rgb",
        "video.image_hand_left_rgb",
        "video.image_hand_right_rgb",
    ]
    state_keys = [
        "state.left_ee_position",
        "state.left_ee_orientation",
        "state.left_gripper",
        "state.right_ee_position",
        "state.right_ee_orientation",
        "state.right_gripper",
        "state.original_state_head_position",
        "state.original_state_waist_position",
    ]
    action_keys = [
        "action.left_ee_position",
        "action.left_ee_orientation",
        "action.left_gripper",
        "action.right_ee_position",
        "action.right_ee_orientation",
        "action.right_gripper",
        "action.original_action_head_position",
        "action.original_action_waist_position",
        "action.base_velocity",
    ]
    language_keys = ["annotation.human.coarse_action"]

    def transform(self):
        if is_action_alignment_enabled():
            raise ValueError(
                "AgibotGenie1DataConfig_GenieSim3 keeps the raw quaternion "
                "EEF action and requires enable_action_alignment=false."
            )
        return _rotvec_eef_transform(
            self,
            state_canonical_slots=None,
            action_canonical_slots=None,
        )


class AgibotGenie1DataConfig_GenieSim3G2A(AgibotGenie1DataConfig_GenieSim3):
    """GenieSim G2A interface with its native 3-D head and 5-D waist."""


class OxeSingleArmRawDataConfig:
    video_keys = [
        "video.image",
    ]
    state_keys = [
        "state.arm",
        "state.gripper",
    ]
    action_keys = [
        "action.arm",
        "action.gripper",
    ]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(apply_to=self.video_keys, size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.arm": "RIGHT_ARM_JOINT",
                        "state.gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.arm": "RIGHT_ARM_JOINT",
                        "action.gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class LetKuavoClawJointSubtaskDataConfig(AgibotGenie1JointDataConfig):
    """LET Kuavo claw joint subtask data: bimanual 7-D arm joints + 1-D claw
    (parallel-gripper) + 2-D head. Inherits modality_config layout from
    AgibotGenie1JointDataConfig but provides its own transform() because the
    canonical slot mapping is JOINT-based, not EE-based like the parent.

    Slot mapping (all joint control, no EE pose):
      state.left_arm  (7) -> LEFT_ARM_JOINT
      state.left_hand (1) -> LEFT_GRIPPER     (claw = simple 1-DOF gripper)
      state.right_arm (7) -> RIGHT_ARM_JOINT
      state.right_hand(1) -> RIGHT_GRIPPER
      state.original_state_head_position (2) -> HEAD_POSE
      action.left_arm_joint  (7) -> LEFT_ARM_JOINT
      action.left_hand_joint (1) -> LEFT_GRIPPER
      action.right_arm_joint (7) -> RIGHT_ARM_JOINT
      action.right_hand_joint(1) -> RIGHT_GRIPPER
    """
    video_keys = [
        "video.image_head_color",
        "video.image_hand_left",
        "video.image_hand_right",
    ]
    state_keys = [
        "state.left_arm",
        "state.left_hand",
        "state.right_arm",
        "state.right_hand",
        "state.original_state_head_position",
    ]
    action_keys = [
        "action.left_arm_joint",
        "action.left_hand_joint",
        "action.right_arm_joint",
        "action.right_hand_joint",
    ]
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=[self.video_keys[0]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=[self.video_keys[1]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=[self.video_keys[2]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                    "state.left_arm":  "LEFT_ARM_JOINT",
                    "state.left_hand": "LEFT_GRIPPER",
                    "state.right_arm": "RIGHT_ARM_JOINT",
                    "state.right_hand": "RIGHT_GRIPPER",
                    "state.original_state_head_position": "HEAD_POSE",
                },
                action_canonical_slots={
                    "action.left_arm_joint":  "LEFT_ARM_JOINT",
                    "action.left_hand_joint": "LEFT_GRIPPER",
                    "action.right_arm_joint": "RIGHT_ARM_JOINT",
                    "action.right_hand_joint": "RIGHT_GRIPPER",
                },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)

class LetKuavoDexhandJointSubtaskDataConfig(AgibotGenie1JointDataConfig):
    video_keys = [
        "video.image_head_color",
        "video.image_hand_left",
        "video.image_hand_right",
    ]
    state_keys = [
        "state.left_arm",
        "state.left_hand",
        "state.right_arm",
        "state.right_hand",
        "state.original_state_head_position",
    ]
    action_keys = [
        "action.left_arm_joint",
        "action.left_hand_joint",
        "action.right_arm_joint",
        "action.right_hand_joint",
    ]
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]
    observation_indices = [0]
    action_indices = list(range(30))



class FrankaRoboMINDEEDataConfig(BaseDataConfig):
    """
    Franka RoboMIND EE-only data config.

    Cameras:
    - camera_top
    - camera_wrist_left
    - camera_wrist_right

    The active training row points at the `_rotvec` dataset, whose
    modality.json reads 6D xyz+rotvec EE pose fields produced offline:
    - left_ee_pose:  observation.states.end_effector_left_pose_align_rotvec[0:6]
    - right_ee_pose: observation.states.end_effector_right_pose_align_rotvec[0:6]
    - grippers:      end_effector_left/right_position_align[0:1]

    Action mirrors state and is treated as an absolute EE target before the
    optional state-relative EEF transform.
    """

    video_keys = [
        "video.image_camera_top",
        "video.image_wrist_left",
        "video.image_wrist_right",
    ]

    state_keys = [
        "state.left_ee_pose",
        "state.left_gripper",
        "state.right_ee_pose",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_pose",
        "action.left_gripper",
        "action.right_ee_pose",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_ee_pose": "LEFT_EEF_POSE",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_ee_pose": "RIGHT_EEF_POSE",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_ee_pose": "LEFT_EEF_POSE",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_ee_pose": "RIGHT_EEF_POSE",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
        )

class ArkRoboMINDEEDataConfig(BaseDataConfig):
    """
    Ark RoboMIND EE-only data config.

    Cameras:
    - camera_top
    - camera_left
    - camera_right

    State dim = 16:
    - left_ee_pose: 7
    - left_gripper: 1
    - right_ee_pose: 7
    - right_gripper: 1

    Action dim = 16:
    - left_ee_pose: 7
    - left_gripper: 1
    - right_ee_pose: 7
    - right_gripper: 1
    """

    video_keys = [
        "video.image_camera_top",
        "video.image_camera_left",
        "video.image_camera_right",
    ]

    state_keys = [
        "state.left_ee_pose",
        "state.left_gripper",
        "state.right_ee_pose",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_pose",
        "action.left_gripper",
        "action.right_ee_pose",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # camera_top
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # camera_left
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # camera_right
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            # action
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            # RoboMIND EE pose: 7-d xyz+quat(xyzw) -> 6-d xyz+rotvec when alignment is on.
            *(
                [
                    EefPoseAlignTransform(
                        merges=[
                            ("state.left_ee_pose",   None, "state.left_ee_pose"),
                            ("state.right_ee_pose",  None, "state.right_ee_pose"),
                            ("action.left_ee_pose",  None, "action.left_ee_pose"),
                            ("action.right_ee_pose", None, "action.right_ee_pose"),
                        ],
                        src_rotation={
                            "state.left_ee_pose":   "quaternion_xyzw",
                            "state.right_ee_pose":  "quaternion_xyzw",
                            "action.left_ee_pose":  "quaternion_xyzw",
                            "action.right_ee_pose": "quaternion_xyzw",
                        },
                    )
                ]
                if is_action_alignment_enabled()
                else []
            ),

            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_ee_pose": "LEFT_EEF_POSE",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_ee_pose": "RIGHT_EEF_POSE",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_ee_pose": "LEFT_EEF_POSE",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_ee_pose": "RIGHT_EEF_POSE",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class TienyiRoboMINDJointDataConfig(BaseDataConfig):
    video_keys = [
        "video.image_camera_top",
    ]

    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(
                apply_to=self.video_keys,
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint": "LEFT_ARM_JOINT",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class FrankaSimRoboMINDJointDataConfig(BaseDataConfig):
    """
    Franka-Sim RoboMIND joint-action data config.

    Use joint + gripper for action, plus EE pose for state observation only.

    Cameras:
    - camera_top
    - camera_wrist_left
    - camera_wrist_right

    State dim = 28:
    - left_arm_joint:  7
    - left_gripper:    1
    - right_arm_joint: 7
    - right_gripper:   1
    - left_ee_pose:    6  (xyz + rotvec; offline converted; obs-only)
    - right_ee_pose:   6

    Action dim = 16:
    - left_arm_joint:  7
    - left_gripper:    1
    - right_arm_joint: 7
    - right_gripper:   1
    """

    video_keys = [
        "video.image_camera_top",
        "video.image_wrist_left",
        "video.image_wrist_right",
    ]

    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper",
        "state.left_ee_pose",
        "state.right_ee_pose",
    ]

    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # camera_top
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # camera_wrist_left
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # camera_wrist_right
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            # action
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        # Action is joint; state carries joint as control-aligned
                        # representation, plus left/right EE pose (FK-derived,
                        # offline-converted xyz+rotvec) as auxiliary observation.
                        "state.left_arm_joint":  "LEFT_ARM_JOINT",
                        "state.left_gripper":    "LEFT_GRIPPER",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.right_gripper":   "RIGHT_GRIPPER",
                        "state.left_ee_pose":    "LEFT_EEF_POSE",
                        "state.right_ee_pose":   "RIGHT_EEF_POSE",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class TienkungSimRoboMINDJointDataConfig(BaseDataConfig):
    """
    Tienkung-Sim RoboMIND dex-hand data config.

    Cameras:
    - camera_head

    NOTE: tienkung_sim is structurally DIFFERENT from real-robot
    tienkung_robomind despite sharing the platform name. Real-robot
    tienkung uses a simple 1-D gripper. Sim tienkung uses a 12-DOF
    dexterous hand observed as 12 finger joints with a 6-D motor-cmd
    action interface. This DataConfig handles the sim variant; do NOT
    apply it to real-robot tienkung (use TienkungRoboMINDJointDataConfig).

    Source data:
      observation.states.arm_*_position_align:        [7]  arm joints
      observation.states.end_effector_*_position_align: [12] dex-hand finger joints (f1..f12)
      observation.states.end_effector_*_pose_align:   [7]  EE pose xyz + quaternion_xyzw
      actions.arm_*_position_align:                   [7]  arm joints
      actions.end_effector_*_position_align:          [6]  dex-hand motor cmd (m1..m6)

    State dim = 50:
    - left_arm_joint:  7
    - right_arm_joint: 7
    - left_dex_joint:  12  (finger joints)
    - right_dex_joint: 12
    - left_ee_pose:    7   (xyz + quat_xyzw; converted to 6-D xyz+rotvec by
                              EefPoseAlignTransform for the canonical scatter)
    - right_ee_pose:   7

    Action dim = 26:
    - left_arm_joint:  7
    - right_arm_joint: 7
    - left_dex_joint:  6   (6 dex motor commands)
    - right_dex_joint: 6

    Canonical 110-D scatter:
      state:  LEFT/RIGHT_ARM_JOINT + LEFT/RIGHT_DEX_JOINT + LEFT/RIGHT_EEF_POSE
      action: LEFT/RIGHT_ARM_JOINT + LEFT/RIGHT_DEX_JOINT
      EE pose in state only (joint-controlled embodiment, b1218fa convention).

    History: this DataConfig used to slice
      state.gripper = end_effector_left_position_align[11:12]   (1-D)
      action.gripper = end_effector_left_position_align[0:1]    (1-D)
    treating a 12-D dex-hand observation and 6-D motor-cmd action as if they
    were a 1-D gripper. That mirrored the real-robot tienkung schema but was
    incorrect for sim: 11/12 of the state dex info and 5/6 of the action
    dex info were silently dropped. The fix is to scatter the full dex
    fields to LEFT/RIGHT_DEX_JOINT (15-D canonical slot, source 12/6) and
    add EE pose as auxiliary state observation.
    """

    video_keys = [
        "video.image_camera_head",
    ]

    state_keys = [
        "state.left_arm_joint",
        "state.right_arm_joint",
        "state.left_dex_joint",
        "state.right_dex_joint",
        "state.left_ee_pose",
        "state.right_ee_pose",
    ]

    action_keys = [
        "action.left_arm_joint",
        "action.right_arm_joint",
        "action.left_dex_joint",
        "action.right_dex_joint",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(
                apply_to=self.video_keys,
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            # EE pose is 7-D xyz+quaternion_xyzw on the state side; convert to
            # canonical 6-D xyz+rotvec. Action does not carry EE pose.
            *(
                [
                    EefPoseAlignTransform(
                        merges=[
                            ("state.left_ee_pose",  None, "state.left_ee_pose"),
                            ("state.right_ee_pose", None, "state.right_ee_pose"),
                        ],
                        src_rotation={
                            "state.left_ee_pose":  "quaternion_xyzw",
                            "state.right_ee_pose": "quaternion_xyzw",
                        },
                    )
                ]
                if is_action_alignment_enabled()
                else []
            ),

            # concat + gr00t (canonical 110-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint":  "LEFT_ARM_JOINT",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.left_dex_joint":  "LEFT_DEX_JOINT",
                        "state.right_dex_joint": "RIGHT_DEX_JOINT",
                        "state.left_ee_pose":    "LEFT_EEF_POSE",
                        "state.right_ee_pose":   "RIGHT_EEF_POSE",
                    },
                action_canonical_slots={
                        "action.left_arm_joint":  "LEFT_ARM_JOINT",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.left_dex_joint":  "LEFT_DEX_JOINT",
                        "action.right_dex_joint": "RIGHT_DEX_JOINT",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class ArkMobileRoboMINDEEChassisDataConfig(BaseDataConfig):
    """
    Ark-Mobile RoboMIND EE + chassis data config.

    Cameras:
    - camera_top
    - camera_left
    - camera_right

    State dim = 16:
    - left_ee_pose: 7
    - left_gripper: 1
    - right_ee_pose: 7
    - right_gripper: 1

    Action dim = 16:
    - left_ee_pose: 7
    - left_gripper: 1
    - right_ee_pose: 7
    - right_gripper: 1
    """

    video_keys = [
        "video.image_camera_top",
        "video.image_camera_left",
        "video.image_camera_right",
    ]

    state_keys = [
        "state.left_ee_pose",
        "state.left_gripper",
        "state.right_ee_pose",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_pose",
        "action.left_gripper",
        "action.right_ee_pose",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # camera_top
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # camera_left
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # camera_right
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            # action
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            # RoboMIND EE pose: 7-d xyz+quat(xyzw) -> 6-d xyz+rotvec when alignment is on.
            *(
                [
                    EefPoseAlignTransform(
                        merges=[
                            ("state.left_ee_pose",   None, "state.left_ee_pose"),
                            ("state.right_ee_pose",  None, "state.right_ee_pose"),
                            ("action.left_ee_pose",  None, "action.left_ee_pose"),
                            ("action.right_ee_pose", None, "action.right_ee_pose"),
                        ],
                        src_rotation={
                            "state.left_ee_pose":   "quaternion_xyzw",
                            "state.right_ee_pose":  "quaternion_xyzw",
                            "action.left_ee_pose":  "quaternion_xyzw",
                            "action.right_ee_pose": "quaternion_xyzw",
                        },
                    )
                ]
                if is_action_alignment_enabled()
                else []
            ),

            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_ee_pose": "LEFT_EEF_POSE",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_ee_pose": "RIGHT_EEF_POSE",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_ee_pose": "LEFT_EEF_POSE",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_ee_pose": "RIGHT_EEF_POSE",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class TienkungRoboMINDJointDataConfig(BaseDataConfig):
    """
    Tienkung RoboMIND joint-action data config.

    Cameras:
    - camera_top

    State dim = 16:
    - left_arm_joint: 7
    - left_gripper: 1
    - right_arm_joint: 7
    - right_gripper: 1

    Action dim = 16:
    - left_arm_joint: 7
    - left_gripper: 1
    - right_arm_joint: 7
    - right_gripper: 1
    """

    video_keys = [
        "video.image_camera_top",
    ]

    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(
                apply_to=self.video_keys,
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint": "LEFT_ARM_JOINT",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class TienyiMobileRoboMINDJointDataConfig(BaseDataConfig):
    video_keys = [
        "video.image_camera_top",
    ]

    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper",
        "state.base_velocity",
    ]

    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper",
        "action.base_velocity",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(
                apply_to=self.video_keys,
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys + self.action_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # Offline base_velocity is already a canonical 6D twist; concat
            # scatters it directly into the current canonical layout.
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint": "LEFT_ARM_JOINT",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.right_gripper": "RIGHT_GRIPPER",
                        "state.base_velocity": "BASE_VELOCITY",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                        "action.base_velocity": "BASE_VELOCITY",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class URDexRoboMINDEEHandDataConfig(BaseDataConfig):
    """
    UR-Dex RoboMIND EE + dexterous hand data config.

    Cameras:
    - camera_top
    - camera_wrist_left
    - camera_wrist_right

    State dim = 38:
    - left_ee_pose: 7
    - left_hand: 12
    - right_ee_pose: 7
    - right_hand: 12

    Action dim = 38:
    - left_ee_pose: 7
    - left_hand: 12
    - right_ee_pose: 7
    - right_hand: 12
    """

    video_keys = [
        "video.image_camera_top",
        "video.image_wrist_left",
        "video.image_wrist_right",
    ]

    state_keys = [
        "state.left_ee_pose",
        "state.left_hand",
        "state.right_ee_pose",
        "state.right_hand",
    ]

    action_keys = [
        "action.left_ee_pose",
        "action.left_hand",
        "action.right_ee_pose",
        "action.right_hand",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # camera_top
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # camera_wrist_left
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # camera_wrist_right
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            # action
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            # concat
            ConcatTransform(
                video_concat_order=self.video_keys,
                state_concat_order=self.state_keys,
                action_concat_order=self.action_keys,
            ),

            # action dim = 38, so max_action_dim must be > 38.
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=64,
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class UR1RGBRoboMINDJointDataConfig(BaseDataConfig):
    """
    UR-1RGB RoboMIND joint-action data config.

    Cameras:
    - camera_top

    State dim = 13:
    - arm_joint: 6
    - gripper:   1
    - ee_pose:   6  (xyz + rotvec; observation-only, from end_effector[0:6])

    Action dim = 7:
    - arm_joint: 6
    - gripper:   1
    """

    video_keys = [
        "video.image_camera_top",
    ]

    state_keys = [
        "state.arm_joint",
        "state.gripper",
        "state.ee_pose",
    ]

    action_keys = [
        "action.arm_joint",
        "action.gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(
                apply_to=self.video_keys,
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        # Action is joint; state carries joint as the control-
                        # aligned representation, plus EE pose (FK-derived,
                        # already xyz+rotvec per modality slice) as auxiliary
                        # observation.
                        "state.arm_joint": "RIGHT_ARM_JOINT",
                        "state.gripper":   "RIGHT_GRIPPER",
                        "state.ee_pose":   "RIGHT_EEF_POSE",
                    },
                action_canonical_slots={
                        "action.arm_joint": "RIGHT_ARM_JOINT",
                        "action.gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class TienkungXSens1RGBRoboMINDJointHandDataConfig(BaseDataConfig):
    """
    Tienkung-XSens-1RGB RoboMIND joint + hand data config.

    Cameras:
    - camera_top

    State dim = 26:
    - left_arm_joint: 7
    - right_arm_joint: 7
    - left_hand: 6
    - right_hand: 6

    Action dim = 26:
    - left_arm_joint: 7
    - right_arm_joint: 7
    - left_hand: 6
    - right_hand: 6
    """

    video_keys = [
        "video.image_camera_top",
    ]

    state_keys = [
        "state.left_arm_joint",
        "state.right_arm_joint",
        "state.left_hand",
        "state.right_hand",
    ]

    action_keys = [
        "action.left_arm_joint",
        "action.right_arm_joint",
        "action.left_hand",
        "action.right_hand",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(
                apply_to=self.video_keys,
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint": "LEFT_ARM_JOINT",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.left_hand": "LEFT_DEX_JOINT",
                        "state.right_hand": "RIGHT_DEX_JOINT",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.left_hand": "LEFT_DEX_JOINT",
                        "action.right_hand": "RIGHT_DEX_JOINT",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class TienkungGello1RGBRoboMINDJointDataConfig(BaseDataConfig):
    """
    Tienkung-Gello-1RGB RoboMIND joint-action data config.

    Cameras:
    - camera_top

    State dim = 16:
    - left_arm_joint: 7
    - left_gripper: 1
    - right_arm_joint: 7
    - right_gripper: 1

    Action dim = 16:
    - left_arm_joint: 7
    - left_gripper: 1
    - right_arm_joint: 7
    - right_gripper: 1
    """

    video_keys = [
        "video.image_camera_top",
    ]

    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(
                apply_to=self.video_keys,
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint": "LEFT_ARM_JOINT",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class FrankaFR3DualRoboMINDJointDataConfig(BaseDataConfig):
    """
    Franka-FR3-Dual RoboMIND joint-action data config.

    Cameras:
    - camera_top
    - camera_left
    - camera_right

    State dim = 28:
    - left_arm_joint: 7
    - left_gripper:   1
    - right_arm_joint:7
    - right_gripper:  1
    - left_ee_pose:   6  (xyz + rotvec, observation-only, from end_effector[0:6])
    - right_ee_pose:  6  (xyz + rotvec, observation-only, from end_effector[6:12])

    Action dim = 16:
    - left_arm_joint: 7
    - left_gripper:   1
    - right_arm_joint:7
    - right_gripper:  1
    """

    video_keys = [
        "video.image_camera_top",
        "video.image_camera_left",
        "video.image_camera_right",
    ]

    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper",
        "state.left_ee_pose",
        "state.right_ee_pose",
    ]

    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # camera_top
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # camera_left
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # camera_right
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        # Action is joint; state carries joint as control-aligned
                        # representation, plus left/right EE pose (FK-derived,
                        # offline-converted xyz+rotvec) as auxiliary observation.
                        "state.left_arm_joint":  "LEFT_ARM_JOINT",
                        "state.left_gripper":    "LEFT_GRIPPER",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.right_gripper":   "RIGHT_GRIPPER",
                        "state.left_ee_pose":    "LEFT_EEF_POSE",
                        "state.right_ee_pose":   "RIGHT_EEF_POSE",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class Franka3RGBRoboMINDJointDataConfig(BaseDataConfig):
    """
    Franka-3RGB RoboMIND joint-action data config.

    Cameras:
    - camera_top
    - camera_left
    - camera_right

    State dim = 14:
    - arm_joint: 7
    - gripper:   1
    - ee_pose:   6  (xyz + rotvec; observation-only, from end_effector[0:6])

    Action dim = 8:
    - arm_joint: 7
    - gripper:   1
    """

    video_keys = [
        "video.image_camera_top",
        "video.image_camera_left",
        "video.image_camera_right",
    ]

    state_keys = [
        "state.arm_joint",
        "state.gripper",
        "state.ee_pose",
    ]

    action_keys = [
        "action.arm_joint",
        "action.gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # camera_top
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # camera_left
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # camera_right
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        # Action is joint; state carries joint as the control-
                        # aligned representation, plus EE pose (FK-derived,
                        # offline-converted xyz+rotvec) as auxiliary observation.
                        "state.arm_joint": "RIGHT_ARM_JOINT",
                        "state.gripper":   "RIGHT_GRIPPER",
                        "state.ee_pose":   "RIGHT_EEF_POSE",
                    },
                action_canonical_slots={
                        "action.arm_joint": "RIGHT_ARM_JOINT",
                        "action.gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class Franka1RGBRoboMINDJointDataConfig(BaseDataConfig):
    """
    Franka-1RGB RoboMIND joint-action data config.

    Cameras:
    - camera_top

    State dim = 14:
    - arm_joint: 7
    - gripper: 1
    - ee_pose: 6  (xyz + axis-angle rotvec; observation-only, taken from
                   observation.states.end_effector[0:6])

    Action dim = 8:
    - arm_joint: 7
    - gripper: 1
    """

    video_keys = [
        "video.image_camera_top",
    ]

    state_keys = [
        "state.arm_joint",
        "state.gripper",
        "state.ee_pose",
    ]

    action_keys = [
        "action.arm_joint",
        "action.gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(
                apply_to=self.video_keys,
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=self.video_keys,
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=self.video_keys),

            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),


            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        # Action is joint; state carries joint as the control-
                        # aligned representation, plus EE pose (FK-derived) as
                        # auxiliary observation. ee_pose is offline-converted
                        # xyz+rotvec.
                        "state.arm_joint": "RIGHT_ARM_JOINT",
                        "state.gripper":   "RIGHT_GRIPPER",
                        "state.ee_pose":   "RIGHT_EEF_POSE",
                    },
                action_canonical_slots={
                        "action.arm_joint": "RIGHT_ARM_JOINT",
                        "action.gripper":   "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class Agilex3RGBRoboMINDEEGripperDataConfig(BaseDataConfig):
    """
    Agilex-3RGB RoboMIND (RobomindV1) EE + gripper data config.

    Cameras:
    - camera_front
    - camera_left_wrist
    - camera_right_wrist

    The active training row points at the `_rotvec` dataset, whose
    modality.json reads 6D xyz+rotvec EE pose fields produced offline:
    - left_ee_pose:  observation.states.end_effector_left_rotvec[0:6]
    - right_ee_pose: observation.states.end_effector_right_rotvec[0:6]
    - grippers:      joint_position_left/right[6:7]

    Action mirrors state and is treated as an absolute EE target before the
    optional state-relative EEF transform.
    """

    video_keys = [
        "video.image_camera_front",
        "video.image_wrist_left",
        "video.image_wrist_right",
    ]

    state_keys = [
        "state.left_ee_pose",
        "state.left_gripper",
        "state.right_ee_pose",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_pose",
        "action.left_gripper",
        "action.right_ee_pose",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_ee_pose": "LEFT_EEF_POSE",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_ee_pose": "RIGHT_EEF_POSE",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_ee_pose": "LEFT_EEF_POSE",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_ee_pose": "RIGHT_EEF_POSE",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
        )


class PandaInterDataDeltaQposDataConfig(BaseDataConfig):
    """
    Panda InterData config based on the provided modality.json.

    State dim = 16:
    - left_arm_qpos: 6
    - left_gripper_qpos_state: 2
    - right_arm_qpos: 6
    - right_gripper_qpos_state: 2

    Action dim = 14:
    - left_arm_delta_qpos: 6
    - right_arm_delta_qpos: 6
    - left_gripper_close: 1
    - right_gripper_close: 1
    """

    video_keys = [
        "video.top_view",
        "video.left_view",
        "video.right_view",
    ]

    state_keys = [
        "state.left_arm_qpos",
        "state.left_gripper_qpos_state",
        "state.right_arm_qpos",
        "state.right_gripper_qpos_state",
    ]

    action_keys = [
        "action.left_arm_qpos",
        "action.right_arm_qpos",
        "action.left_gripper_close",
        "action.right_gripper_close",
    ]

    language_keys = [
        "annotation.human.action.task_description",
    ]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # left_view
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(
                apply_to=[self.video_keys[0]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # right_view
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(
                apply_to=[self.video_keys[1]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # top_view
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(
                apply_to=[self.video_keys[2]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            # action
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            # state gripper_qpos_state is 2-D (open/close + velocity etc.).
            # Slice to [0:1] so it lines up with the 1-D canonical GRIPPER slot
            # and matches the action side's 1-D gripper_close.
            _SliceModalityTransform(
                slices={
                    "state.left_gripper_qpos_state": (0, 1),
                    "state.right_gripper_qpos_state": (0, 1),
                }
            ),

            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_qpos": "LEFT_ARM_JOINT",
                        "state.right_arm_qpos": "RIGHT_ARM_JOINT",
                        "state.left_gripper_qpos_state": "LEFT_GRIPPER",
                        "state.right_gripper_qpos_state": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_arm_qpos": "LEFT_ARM_JOINT",
                        "action.right_arm_qpos": "RIGHT_ARM_JOINT",
                        "action.left_gripper_close": "LEFT_GRIPPER",
                        "action.right_gripper_close": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class FrankaRobotiqDataConfig(BaseDataConfig):
    """
    Franka + Robotiq 2F-85 (sim) data config -- InternData-M1.

    Two dataset paths use this config:
      - /InternData-M1_h264/franka            (uses 'actions.gripper.position')
      - /InternData-M1_h264/robotiq/1-1_random (uses 'action.gripper_close')

    Cameras (3 views):
      rgb_base_view, rgb_base_view_2, rgb_ego_view

    State dim:
      joint_position:   7  -- absolute arm joint angles (rad), range ~[-2.8, 1.9]
      gripper_position: 6 -> sliced to 1 via _SliceModalityTransform.
                        Despite the name, this is the J0 mimic-joint ANGLE (rad),
                        not a Cartesian gripper position. The 6-D source is
                        states.gripper.width (sim Robotiq encodes the gripper
                        as 6 mimic joints; J1..J5 are URDF-coupled to J0).
                        The angle indirectly reflects gripper openness.
                        Field name is kept for backwards compat with existing
                        normalizer stats; do NOT rename without re-baking stats.
      ee_pose:          6  -- TCP xyz + rotvec, observation-only.  The converted
                        datasets synthesize this offline from the original
                        ee_position + ee_orientation euler_xyz columns, so the
                        loader must not run another euler->rotvec merge.

    Action dim:
      joint_position:   7  -- ABSOLUTE arm joint angles (rad), NOT delta.
                        The dataset also records action.delta_joints (range
                        ~[-0.02, 0.02]); we deliberately use the absolute
                        target convention. The class docstring previously said
                        "delta_joint_position" -- that was wrong; corrected
                        here. If you ever want delta-style training, patch
                        modality.json action.joint_position -> action.delta_joints
                        and re-bake normalizer stats.
      gripper_width:    1  -- BINARY {-1, +1} open/close command.
                        modality.json was patched in commit e6f50d0 to source
                        this from actions.gripper.position (path 1) /
                        action.gripper_close (path 2). Both fields take exactly
                        two values {-1, +1}. The 6-D actions.gripper.width
                        field that the modality used to point at had only 3
                        unique values {-pi/4, 0, +pi/4} -- effectively binary
                        but smeared across a continuous regression head, which
                        hurt training.

    Canonical 110-D scatter:
      state:  RIGHT_ARM_JOINT (7) + RIGHT_GRIPPER (1) + RIGHT_EEF_POSE (6)
      action: RIGHT_ARM_JOINT (7) + RIGHT_GRIPPER (1)
      Single-arm embodiment occupies the RIGHT_* slots (matches the mix-wide
      "single-arm-uses-right" convention shared with oxe_singlearm_raw_*,
      franka_1rgb_robomind, etc.).

    Design note -- asymmetric state vs action slots:
      state fills RIGHT_EEF_POSE; action does NOT. This is per the b1218fa
      convention: when action is joint-controlled, state additionally fills
      EE_POSE for richer visual grounding (the FK-derived EE pose is free
      auxiliary information that helps the model anchor its joint predictions
      to spatial structure).

    Normalization: min_max for every key (mix-wide convention). For the binary
      action.gripper_width this maps [-1, +1] -> [-1, +1] (identity).

    State-action correspondence (physical-quantity caveats):
      - states.joint.position <-> actions.joint.position: same quantity (abs
        joint angle); state is current, action is target.
      - state.gripper_position (continuous mimic-joint angle observation) <->
        action.gripper_width (binary open/close command): DIFFERENT physical
        quantities, but coupled. state is "where the gripper joint currently
        is", action is "what command to send the controller". Sending +1
        drives the joint angle to grow over time; the model learns the
        observation->command mapping.
      - state.ee_pose: auxiliary observation only; no action counterpart.
    """

    video_keys = [
        "video.rgb_base_view",
        "video.rgb_base_view_2",
        "video.rgb_ego_view",
    ]

    state_keys = [
        "state.joint_position",
        "state.gripper_position",
        "state.ee_pose",
    ]

    action_keys = [
        "action.joint_position",
        "action.gripper_width",
    ]

    # 如果你的 modality.json 没有 annotation，可以先不加 language。
    # 如果 dataloader 强制需要 language，就在 modality.json 里补 annotation.human.task_description -> task_index。
    language_keys = ["annotation.human.task_description"]

    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self) -> dict[str, ModalityConfig]:
        return {
            "video": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.video_keys,
            ),
            "state": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.state_keys,
            ),
            "action": ModalityConfig(
                delta_indices=self.action_indices,
                modality_keys=self.action_keys,
            ),
            "language": ModalityConfig(
                delta_indices=self.observation_indices,
                modality_keys=self.language_keys,
            ),
        }

    def transform(self) -> ModalityTransform:
        transforms = [
            # rgb_base_view
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(
                apply_to=[self.video_keys[0]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # rgb_base_view_2
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(
                apply_to=[self.video_keys[1]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # rgb_ego_view
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(
                apply_to=[self.video_keys[2]],
                size=224,
                interpolation="linear",
                fill_value=0.0,
            ),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),

            # action
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),

            # Robotiq 2F-85 records gripper as 6 mimic-joint angles in sim (J0 is
            # the only independent DOF; J1..J5 are URDF mimic-coupled to J0).
            # Slice state to [0:1] so we expose just the independent DOF to the
            # canonical 1-D GRIPPER slot.
            #
            # action side: modality.json was patched to route action.gripper_width
            # from the 1-D binary actions.gripper.position field (values in
            # {-1, +1}) instead of the 6-D mimic-joint actions.gripper.width
            # (which had only 3 unique values {-pi/4, 0, +pi/4} -- effectively
            # binary but smeared across a continuous regression head). No slice
            # needed for action now -- the modality already produces 1-D.
            _SliceModalityTransform(
                slices={
                    "state.gripper_position": (0, 1),
                }
            ),

            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        # Action is joint; state carries joint as control-aligned
                        # representation, plus offline-synthesized EE pose
                        # (xyz+rotvec) as auxiliary observation.
                        "state.joint_position":   "RIGHT_ARM_JOINT",
                        "state.gripper_position": "RIGHT_GRIPPER",
                        "state.ee_pose":          "RIGHT_EEF_POSE",
                    },
                action_canonical_slots={
                        "action.joint_position": "RIGHT_ARM_JOINT",
                        "action.gripper_width": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class EgoDexLatentDataConfig(EgoDexFourierDataConfig):
    action_keys = ["action.latent_action"]

class RoboTwinNvwaLatentActionDataConfig(RoboTwinNvwaDataConfig):
    action_keys = ["action.latent_action"]
    language_keys = ["annotation.human.subtask_description"]


class RoboCOIN_SingleView_DataConfig(BaseDataConfig):
    video_keys = [
        "video.cam_high_rgb",
    ]
    state_keys = [
        "state.left_arm_joint_7dim",
        "state.left_hand_joint_7dim",
        "state.right_arm_joint_7dim",
        "state.right_hand_joint_7dim",
    ]
    action_keys = [
        "action.left_arm_joint_7dim",
        "action.left_hand_joint_7dim",
        "action.right_arm_joint_7dim",
        "action.right_hand_joint_7dim",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]
    observation_indices = [0]
    action_indices = list(range(30))
    # action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                        "state.left_hand_joint_7dim": "LEFT_DEX_JOINT",
                        "state.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                        "state.right_hand_joint_7dim": "RIGHT_DEX_JOINT",
                    },
                action_canonical_slots={
                        "action.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                        "action.left_hand_joint_7dim": "LEFT_DEX_JOINT",
                        "action.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                        "action.right_hand_joint_7dim": "RIGHT_DEX_JOINT",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class RoboCOIN_ThreeViews_DataConfig(BaseDataConfig):
    video_keys = [
        "video.cam_high_rgb",
        "video.cam_left_wrist_rgb",
        "video.cam_right_wrist_rgb",
    ]
    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]
    observation_indices = [0]
    action_indices = list(range(30))
    # action_indices = list(range(16))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            # video transforms - 为每个视角分别应用，避免不同尺寸的 concatenation 错误
            # 第一个视角："video.cam_high_rgb"
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[0]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[0]]),

            # 第二个视角："video.cam_left_wrist_rgb",
            VideoToTensor(apply_to=[self.video_keys[1]]),
            VideoResizePad(apply_to=[self.video_keys[1]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[1]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[1]]),

            # 第三个视角："video.cam_right_wrist_rgb",
            VideoToTensor(apply_to=[self.video_keys[2]]),
            VideoResizePad(apply_to=[self.video_keys[2]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(
                apply_to=[self.video_keys[2]],
                brightness=0.3,
                contrast=0.4,
                saturation=0.5,
                hue=0.08,
            ),
            VideoToNumpy(apply_to=[self.video_keys[2]]),

            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint": "LEFT_ARM_JOINT",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class RoboCOIN_Galaxea7djoint_DataConfig(RoboCOIN_ThreeViews_DataConfig):
    video_keys = [
        "video.cam_high_rgb",
        "video.cam_left_wrist_rgb",
        "video.cam_right_wrist_rgb",
    ]
    state_keys = [
        "state.left_arm_joint_7dim",
        "state.left_gripper",
        "state.right_arm_joint_7dim",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_arm_joint_7dim",
        "action.left_gripper",
        "action.right_arm_joint_7dim",
        "action.right_gripper",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]

    def transform(self):
        transforms = [
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=[self.video_keys[0]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=[self.video_keys[0]]),
        ]
        for i in range(1, len(self.video_keys)):
            transforms.extend([
                VideoToTensor(apply_to=[self.video_keys[i]]),
                VideoResizePad(apply_to=[self.video_keys[i]], size=224, interpolation="linear", fill_value=0.0),
                VideoColorJitter(apply_to=[self.video_keys[i]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
                VideoToNumpy(apply_to=[self.video_keys[i]]),
            ])
        transforms.extend([
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys)),
        ])
        transforms.extend(_concat_and_gr00t(
            video_keys=self.video_keys,
            state_keys=self.state_keys,
            action_keys=self.action_keys,
            state_canonical_slots={
                "state.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
            state_horizon=len(self.observation_indices),
            action_horizon=len(self.action_indices),
        ))
        return ComposedModalityTransform(transforms=transforms)


class RoboCOIN_UnitreeG13views_DataConfig(RoboCOIN_SingleView_DataConfig):
    video_keys = [
        "video.cam_high",
        "video.cam_left_wrist",
        "video.cam_right_wrist",
    ]
    state_keys = [
        "state.left_arm_joint_7dim",
        "state.left_hand_joint_7dim",
        "state.right_arm_joint_7dim",
        "state.right_hand_joint_7dim",
    ]
    action_keys = [
        "action.left_arm_joint_7dim",
        "action.left_hand_joint_7dim",
        "action.right_arm_joint_7dim",
        "action.right_hand_joint_7dim",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]
    

    def transform(self):
        transforms = [
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=[self.video_keys[0]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=[self.video_keys[0]]),
        ]
        for i in range(1, len(self.video_keys)):
            transforms.extend([
                VideoToTensor(apply_to=[self.video_keys[i]]),
                VideoResizePad(apply_to=[self.video_keys[i]], size=224, interpolation="linear", fill_value=0.0),
                VideoColorJitter(apply_to=[self.video_keys[i]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
                VideoToNumpy(apply_to=[self.video_keys[i]]),
            ])
        transforms.extend([
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys)),
        ])
        transforms.extend(_concat_and_gr00t(
            video_keys=self.video_keys,
            state_keys=self.state_keys,
            action_keys=self.action_keys,
            state_canonical_slots={
                "state.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                "state.left_hand_joint_7dim": "LEFT_DEX_JOINT",
                "state.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                "state.right_hand_joint_7dim": "RIGHT_DEX_JOINT",
            },
            action_canonical_slots={
                "action.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                "action.left_hand_joint_7dim": "LEFT_DEX_JOINT",
                "action.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                "action.right_hand_joint_7dim": "RIGHT_DEX_JOINT",
            },
            state_horizon=len(self.observation_indices),
            action_horizon=len(self.action_indices),
        ))
        return ComposedModalityTransform(transforms=transforms)


class RoboCOIN_Unknown_DataConfig(RoboCOIN_ThreeViews_DataConfig):
    video_keys = [
        "video.ego_view",
    ]
    state_keys = [
        "state.left_arm_joint_7dim",
        "state.left_hand_joint_7dim",
        "state.right_arm_joint_7dim",
        "state.right_hand_joint_7dim",
    ]
    action_keys = [
        "action.left_arm_joint_7dim",
        "action.left_hand_joint_7dim",
        "action.right_arm_joint_7dim",
        "action.right_hand_joint_7dim",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]


class RoboCOIN_AgilexCobot_DataConfig(RoboCOIN_ThreeViews_DataConfig):
    video_keys = [
        "video.cam_high_rgb",
        "video.cam_left_wrist_rgb",
        "video.cam_right_wrist_rgb",
    ]
    state_keys = [
        "state.left_eef",
        "state.left_gripper",
        "state.right_eef",
        "state.right_gripper",
        # "state.left_arm_joint",
        # "state.right_arm_joint",
    ]
    action_keys = [
        "action.left_eef",
        "action.left_gripper",
        "action.right_eef",
        "action.right_gripper",
        # "action.left_arm_joint",
        # "action.right_arm_joint",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]

    def transform(self):
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_eef": "LEFT_EEF_POSE",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_eef": "RIGHT_EEF_POSE",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_eef": "LEFT_EEF_POSE",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_eef": "RIGHT_EEF_POSE",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
        )


class RoboCOIN_Ruantonga2d_DataConfig(RoboCOIN_ThreeViews_DataConfig):
    video_keys = [
        "video.cam_high_rgb",
        "video.cam_left_wrist_rgb",
        "video.cam_right_wrist_rgb",
    ]
    state_keys = [
        # "state.robot_joint",
        "state.left_arm_joint_7dim",
        "state.left_gripper",
        "state.right_arm_joint_7dim",
        "state.right_gripper",
    ]
    action_keys = [
        # "action.robot_joint",
        "action.left_arm_joint_7dim",
        "action.left_gripper",
        "action.right_arm_joint_7dim",
        "action.right_gripper",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]

    def transform(self):
        transforms = [
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=[self.video_keys[0]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=[self.video_keys[0]]),
        ]
        for i in range(1, len(self.video_keys)):
            transforms.extend([
                VideoToTensor(apply_to=[self.video_keys[i]]),
                VideoResizePad(apply_to=[self.video_keys[i]], size=224, interpolation="linear", fill_value=0.0),
                VideoColorJitter(apply_to=[self.video_keys[i]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
                VideoToNumpy(apply_to=[self.video_keys[i]]),
            ])
        transforms.extend([
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys)),
        ])
        transforms.extend(_concat_and_gr00t(
            video_keys=self.video_keys,
            state_keys=self.state_keys,
            action_keys=self.action_keys,
            state_canonical_slots={
                "state.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
            state_horizon=len(self.observation_indices),
            action_horizon=len(self.action_indices),
        ))
        return ComposedModalityTransform(transforms=transforms)


class RoboCOIN_AgilexCobot_noee_DataConfig(RoboCOIN_ThreeViews_DataConfig):
    video_keys = [
        "video.cam_high_rgb",
        "video.cam_left_wrist_rgb",
        "video.cam_right_wrist_rgb",
    ]
    state_keys = [
        "state.left_arm_joint",
        "state.left_gripper",
        "state.right_arm_joint",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_arm_joint",
        "action.left_gripper",
        "action.right_arm_joint",
        "action.right_gripper",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]

    def transform(self):
        """Wraps parent transform with outlier mask for noee variant (right_arm_joint
        has +2068 rad sentinel, right_gripper has +11.85 m sentinel)."""
        base = super().transform()
        sub_list = list(base.transforms)
        # Insert _OutlierFlagTransform after the action-side StateActionToTensor
        for i, sub in enumerate(sub_list):
            if isinstance(sub, StateActionToTensor) and set(sub.apply_to) == set(self.action_keys):
                sub_list.insert(i + 1, _OutlierFlagTransform(
                    threshold=10.0,
                    action_key_to_slot={
                    "action.left_arm_joint":  "LEFT_ARM_JOINT",
                    "action.right_arm_joint": "RIGHT_ARM_JOINT",
                    "action.left_gripper":    "LEFT_GRIPPER",
                    "action.right_gripper":   "RIGHT_GRIPPER",
                    },
                ))
                break
        # Append _OutlierMaskPatchTransform at the very end
        sub_list.append(_OutlierMaskPatchTransform())
        return ComposedModalityTransform(transforms=sub_list)


class RoboCOIN_Realman_DataConfig(RoboCOIN_ThreeViews_DataConfig):
    video_keys = [
        "video.cam_high_rgb",
        "video.cam_left_wrist_rgb",
        "video.cam_right_wrist_rgb",
    ]
    state_keys = [
        "state.left_eef",
        "state.left_gripper",
        "state.right_eef",
        "state.right_gripper",
        # "state.left_arm_joint_7dim",
        # "state.right_arm_joint_7dim",
    ]
    action_keys = [
        "action.left_eef",
        "action.left_gripper",
        "action.right_eef",
        "action.right_gripper",
        # "action.left_arm_joint_7dim",
        # "action.right_arm_joint_7dim",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]

    def transform(self):
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_eef": "LEFT_EEF_POSE",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_eef": "RIGHT_EEF_POSE",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_eef": "LEFT_EEF_POSE",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_eef": "RIGHT_EEF_POSE",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
        )


class RoboCOIN_Yinhe_DataConfig(RoboCOIN_ThreeViews_DataConfig):
    video_keys = [
        "video.cam_high_rgb",
        "video.cam_left_wrist_rgb",
        "video.cam_right_wrist_rgb",
    ]
    state_keys = [
        # "state.body_joint",
        # "state.head_joint",
        "state.left_arm_joint_7dim",
        "state.left_gripper",
        "state.right_arm_joint_7dim",
        "state.right_gripper",
        # "state.left_arm_joint_vel",
        # "state.left_arm_joint_eff",
        # "state.right_arm_joint_vel",
        # "state.right_arm_joint_eff",
    ]
    action_keys = [
        "action.left_arm_joint_7dim",
        "action.left_gripper",
        "action.right_arm_joint_7dim",
        "action.right_gripper",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]

    def transform(self):
        transforms = [
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=[self.video_keys[0]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=[self.video_keys[0]]),
        ]
        for i in range(1, len(self.video_keys)):
            transforms.extend([
                VideoToTensor(apply_to=[self.video_keys[i]]),
                VideoResizePad(apply_to=[self.video_keys[i]], size=224, interpolation="linear", fill_value=0.0),
                VideoColorJitter(apply_to=[self.video_keys[i]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
                VideoToNumpy(apply_to=[self.video_keys[i]]),
            ])
        transforms.extend([
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys)),
        ])
        transforms.extend(_concat_and_gr00t(
            video_keys=self.video_keys,
            state_keys=self.state_keys,
            action_keys=self.action_keys,
            state_canonical_slots={
                "state.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_arm_joint_7dim": "LEFT_ARM_JOINT",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_arm_joint_7dim": "RIGHT_ARM_JOINT",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
            state_horizon=len(self.observation_indices),
            action_horizon=len(self.action_indices),
        ))
        return ComposedModalityTransform(transforms=transforms)


class RoboCOIN_Alphabot_DataConfig(RoboCOIN_ThreeViews_DataConfig):
    video_keys = [
        "video.cam_head_rgb",
        "video.cam_left_wrist_rgb",
        "video.cam_right_wrist_rgb",
    ]
    state_keys = [
        # "state.left_arm_joint",
        # "state.right_arm_joint",
        "state.left_eef",
        "state.left_gripper",
        "state.right_eef",
        "state.right_gripper",
    ]
    action_keys = [
        # "action.left_arm_joint",
        # "action.right_arm_joint",
        "action.left_eef",
        "action.left_gripper",
        "action.right_eef",
        "action.right_gripper",
    ]
    language_keys = [
        "annotation.human.task_description"
    ]

    def transform(self):
        transforms = [
            VideoToTensor(apply_to=[self.video_keys[0]]),
            VideoResizePad(apply_to=[self.video_keys[0]], size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=[self.video_keys[0]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=[self.video_keys[0]]),
        ]
        for i in range(1, len(self.video_keys)):
            transforms.extend([
                VideoToTensor(apply_to=[self.video_keys[i]]),
                VideoResizePad(apply_to=[self.video_keys[i]], size=224, interpolation="linear", fill_value=0.0),
                VideoColorJitter(apply_to=[self.video_keys[i]], brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
                VideoToNumpy(apply_to=[self.video_keys[i]]),
            ])
        transforms.extend([
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys)),
        ])
        transforms.extend(
            [
                EefPoseAlignTransform(
                merges=[
                ("state.left_eef",   None, "state.left_eef"),
                ("state.right_eef",  None, "state.right_eef"),
                ("action.left_eef",  None, "action.left_eef"),
                ("action.right_eef", None, "action.right_eef"),
                ],
                src_rotation={
                "state.left_eef":   "euler_xyz",
                "state.right_eef":  "euler_xyz",
                "action.left_eef":  "euler_xyz",
                "action.right_eef": "euler_xyz",
                },
                )
            ]
            if is_action_alignment_enabled()
            else []
        )
        transforms.extend(_concat_and_gr00t(
            video_keys=self.video_keys,
            state_keys=self.state_keys,
            action_keys=self.action_keys,
            state_canonical_slots={
                "state.left_eef": "LEFT_EEF_POSE",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_eef": "RIGHT_EEF_POSE",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_eef": "LEFT_EEF_POSE",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_eef": "RIGHT_EEF_POSE",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
            state_horizon=len(self.observation_indices),
            action_horizon=len(self.action_indices),
        ))
        return ComposedModalityTransform(transforms=transforms)


class Intern_Franka_DataConfig(BaseDataConfig):
    """InternData-A1 Franka single-arm config.

    Naming caveat: state_keys/action_keys are prefixed with ``left_*``
    (e.g. ``state.left_ee_to_robot``, ``action.left_gripper_position``)
    because the upstream modality.json declared them that way for a
    single-arm Franka. Despite the ``left_`` lexeme they represent the
    ONLY arm of a single-arm embodiment, so the canonical scatter routes
    them to ``RIGHT_EEF_POSE`` / ``RIGHT_GRIPPER`` (the canonical "single-
    arm-uses-right" convention shared with oxe_singlearm_raw_*,
    franka_1rgb_robomind, etc.). Do NOT change the slot mapping to LEFT_*
    without also renaming the source fields in modality.json.
    """

    video_keys = [
        "video.image_head_rgb",
        "video.image_hand_rgb",
    ]

    state_keys = [
        "state.left_ee_to_robot",
        "state.left_gripper_position",
    ]

    action_keys = [
        "action.left_ee_to_robot",
        "action.left_gripper_position",
    ]

    language_keys = ["annotation.human.coarse_action"]

    observation_indices = [0]
    # action_indices = list(range(30))
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_ee_to_robot": "RIGHT_EEF_POSE",
                "state.left_gripper_position": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_ee_to_robot": "RIGHT_EEF_POSE",
                "action.left_gripper_position": "RIGHT_GRIPPER",
            },
        )

class Intern_Lift2_DataConfig(BaseDataConfig):

    video_keys = [
        "video.image_head_rgb",
        "video.image_hand_left_rgb",
        "video.image_hand_right_rgb",
    ]

    state_keys = [
        "state.left_ee_to_robot",
        "state.left_gripper",
        "state.right_ee_to_robot",
        "state.right_gripper",
    ]

    action_keys = [
        "action.left_ee_to_robot",
        "action.left_gripper",
        "action.right_ee_to_robot",
        "action.right_gripper",
    ]

    language_keys = ["annotation.human.coarse_action"]

    observation_indices = [0]
    # action_indices = list(range(30))
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        return _rotvec_eef_transform(
            self,
            state_canonical_slots={
                "state.left_ee_to_robot": "LEFT_EEF_POSE",
                "state.left_gripper": "LEFT_GRIPPER",
                "state.right_ee_to_robot": "RIGHT_EEF_POSE",
                "state.right_gripper": "RIGHT_GRIPPER",
            },
            action_canonical_slots={
                "action.left_ee_to_robot": "LEFT_EEF_POSE",
                "action.left_gripper": "LEFT_GRIPPER",
                "action.right_ee_to_robot": "RIGHT_EEF_POSE",
                "action.right_gripper": "RIGHT_GRIPPER",
            },
        )

class BaihuGR2DataConfig(BaseDataConfig):
    """Baihu FOURIER-GR2: 30-d state/action with ee-pose, 2 cameras (head_left, head_right).

    GR2 有 12 维灵巧手(被压缩为1维mean存在 left_gripper/right_gripper)，
    这个均值无实际训练意义，所以不读取 gripper。
    使用:
      - left_arm(6d): 末端位姿 ee-pose (obs.state[16:22])
      - right_arm(6d): 末端位姿 ee-pose (obs.state[23:29])
      - original_state_head_position(2d): 头部偏航/俯仰
      - original_state_waist_position(1d): 腰部
    在 GR00TTransform unified schema 中:
      left_arm(6d) -> slot left_arm(6d) ✓
      right_arm(6d) -> slot right_arm(6d) ✓
      head(2d) -> slot head(2d) ✓
      waist(1d) -> slot waist(3d), 只填1维其余为0
    """
    video_keys = [
        "video.image_head_left",
        "video.image_head_right",
    ]
    state_keys = [
        "state.left_arm",                        # [16:22] ee-pose 6d
        "state.right_arm",                       # [23:29] ee-pose 6d
        "state.original_state_head_position",    # [14:16] in original_state, head 2d
        "state.original_state_waist_position",   # [32:33] in original_state, waist 1d
    ]
    action_keys = [
        "action.left_arm",                       # [16:22] ee-pose 6d
        "action.right_arm",                      # [23:29] ee-pose 6d
        "action.original_action_head_position",  # [14:16] in original_action, head 2d
        "action.original_action_waist_position", # [32:33] in original_action, waist 1d
    ]
    language_keys = ["annotation.human.task_description", "annotation.human.subtask_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.video_keys,
        )
        state_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.state_keys,
        )
        action_modality = ModalityConfig(
            delta_indices=self.action_indices,
            modality_keys=self.action_keys,
        )
        language_modality = ModalityConfig(
            delta_indices=self.observation_indices,
            modality_keys=self.language_keys,
        )
        modality_configs = {
            "video": video_modality,
            "state": state_modality,
            "action": action_modality,
            "language": language_modality,
        }
        return modality_configs

    def transform(self):
        transforms = [
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(
                apply_to=self.state_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys),
            ),
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(
                apply_to=self.action_keys,
                normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys),
            ),
            GR00TTransform(
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
                max_state_dim=64,
                max_action_dim=32,
            ),
        ]
        return ComposedModalityTransform(transforms=transforms)



class BaihuQingloongDataConfig(BaseDataConfig):
    """Baihu QINGLOONG: 16-d state/action, 3 cameras (hand_left, hand_right, head).
    QINGLOONG 有真实夹爪 (编码器值 ~100-600)。
    使用: left_arm_joint(7d) + left_gripper(1d) + right_arm_joint(7d) + right_gripper(1d)
    注意: 旧版GR00TTransform不支持extra_suffix_to_canonical，arm_joint 7d直接concat为16d。
    """
    video_keys = [
        "video.image_head",
        "video.image_hand_left",
        "video.image_hand_right",
    ]
    state_keys = [
        "state.left_arm_joint",     # [0:7] 7d joint
        "state.left_gripper",       # [7:8] 1d gripper
        "state.right_arm_joint",    # [8:15] 7d joint
        "state.right_gripper",      # [15:16] 1d gripper
    ]
    action_keys = [
        "action.left_arm_joint",    # [0:7]
        "action.left_gripper",      # [7:8]
        "action.right_arm_joint",   # [8:15]
        "action.right_gripper",     # [15:16]
    ]
    language_keys = ["annotation.human.task_description"] # 这里直接不读subtask index，subtask index有问题
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys)
        state_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys)
        action_modality = ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys)
        language_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys)
        return {"video": video_modality, "state": state_modality, "action": action_modality, "language": language_modality}

    def transform(self):
        transforms = [
            # video transforms (Qingloong所有camera分辨率一致480x640)
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(apply_to=self.video_keys, size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=self.video_keys, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys)),
            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm_joint": "LEFT_ARM_JOINT",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_arm_joint": "RIGHT_ARM_JOINT",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_arm_joint": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm_joint": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)

class BaihuZYA2DDataConfig(BaihuQingloongDataConfig):
    """Baihu ZY-A2D: 16-d state/action, 3 cameras (hand_left, hand_right, head).

    Same obs/action schema as QINGLOONG (arm_joint 7d + gripper 1d per side).
    ZY-A2D has real camera calibration data (intrinsic/extrinsic).
    """
    pass

class BimanualYAMDataConfig(BaseDataConfig):
    """MolmoAct2 BimanualYAM: 14-d state/action, 3 cameras (left, right, top).
    Dual-arm 6-DOF + gripper: left_arm(6d)+left_gripper(1d)+right_arm(6d)+right_gripper(1d)=14d
    视频为AV1编码，需要torchvision_av后端读取。
    """
    video_backend = "torchvision_av"  # AV1 encoded, decord不支持
    video_keys = ["video.image_top", "video.image_left", "video.image_right"]
    state_keys = ["state.left_arm", "state.left_gripper", "state.right_arm", "state.right_gripper"]
    action_keys = ["action.left_arm", "action.left_gripper", "action.right_arm", "action.right_gripper"]
    language_keys = ["annotation.human.task_description"]
    observation_indices = [0]
    action_indices = list(range(30))

    def modality_config(self):
        video_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys)
        state_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys)
        action_modality = ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys)
        language_modality = ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys)
        return {"video": video_modality, "state": state_modality, "action": action_modality, "language": language_modality}

    def transform(self):
        transforms = [
            # video transforms (YAM所有camera分辨率一致360x640)
            VideoToTensor(apply_to=self.video_keys),
            VideoResizePad(apply_to=self.video_keys, size=224, interpolation="linear", fill_value=0.0),
            VideoColorJitter(apply_to=self.video_keys, brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08),
            VideoToNumpy(apply_to=self.video_keys),
            # state transforms
            StateActionToTensor(apply_to=self.state_keys),
            StateActionTransform(apply_to=self.state_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.state_keys)),
            # action transforms
            StateActionToTensor(apply_to=self.action_keys),
            StateActionTransform(apply_to=self.action_keys, normalization_modes=_norm_modes_for_class(type(self).__name__, self.action_keys)),
            # concat + gr00t (canonical 80-D when alignment is on)
            *_concat_and_gr00t(
                video_keys=self.video_keys,
                state_keys=self.state_keys,
                action_keys=self.action_keys,
                state_canonical_slots={
                        "state.left_arm": "LEFT_ARM_JOINT",
                        "state.left_gripper": "LEFT_GRIPPER",
                        "state.right_arm": "RIGHT_ARM_JOINT",
                        "state.right_gripper": "RIGHT_GRIPPER",
                    },
                action_canonical_slots={
                        "action.left_arm": "LEFT_ARM_JOINT",
                        "action.left_gripper": "LEFT_GRIPPER",
                        "action.right_arm": "RIGHT_ARM_JOINT",
                        "action.right_gripper": "RIGHT_GRIPPER",
                    },
                state_horizon=len(self.observation_indices),
                action_horizon=len(self.action_indices),
            ),
        ]

        return ComposedModalityTransform(transforms=transforms)
ROBOT_TYPE_CONFIG_MAP = {
    "ego_dex_latent": EgoDexLatentDataConfig(),
    "robotwin_nvwa_1000h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_143h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_128h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_890h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_658h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_344h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_889h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_306h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_605h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "robotwin_nvwa_608h_6_1_latentaction": RoboTwinNvwaLatentActionDataConfig(),
    "libero_franka": Libero4in1DataConfig(),
    "ego_dex": EgoDexDataConfig(),
    "ego_dex_fourier": EgoDexFourierDataConfig(),
    "interndata_a1_aloha": InternDataA1_Aloha_DataConfig(),
    "oxe_droid": OxeDroidDataConfig(),
    "oxe_bridge": OxeBridgeDataConfig(),
    "oxe_rt1": OxeRT1DataConfig(),
    "SO101": SO101Config(),
    "demo_sim_franka_delta_joints": SingleFrankaRobotiqDeltaJointsDataConfig(),
    "arx_x5": ArxX5DataConfig(),
    "fourier_gr1_arms_waist": FourierGr1ArmsWaistDataConfig(),
    "fourier_gr1_arms_waist_cosmos3": FourierGr1ArmsWaistCosmos3DataConfig(),
    "agibot_genie1": AgibotGenie1DataConfig(),
    "agibot_genie1_minmax": AgibotGenie1DataConfig_MinMax(),
    "agibot_genie1_headphone_lmm": AgibotGenie1DataConfig_HeadphoneLeftMinMax(),
    "agibot_genie1_subtask": AgibotGenie1DataConfig_NewCam(),
    "agibot_genie1_subtask1": AgibotGenie1DataConfig_NewCam(),
    "agibot_genie1_subtask_q99": AgibotGenie1DataConfig_NewCam_q99(),
    "agibot_genie1_subtask1_q99": AgibotGenie1DataConfig_NewCam_q99(),
    "agibot_genie1_subtask_q99_nocam": AgibotGenie1DataConfig_NewCam_q99_NoCam(),
    "agibot_genie1_subtask1_q99_nocam": AgibotGenie1DataConfig_NewCam_q99_NoCam(),
    "agibot_genie1_subtask_mobile": AgibotGenie1DataConfig_NewCamMobile(),
    "agibot_genie1_subtask1_mobile": AgibotGenie1DataConfig_NewCamMobile(),
    "robotwin_ego": RoboTwinEgoDataConfig(),
    "robotwin": RoboTwinDataConfig(),
    "my_robotwin_reversed": RoboTwinDataConfigReversed(),
    "agibot_genie1_joint": AgibotGenie1JointDataConfig(),
    "custom_robot_config": SingleFrankaRobotiqDeltaEefDataConfig(),
    "galaxea_r1lite": GalaxeaR1LiteDataConfig(),
    "galaxea_r1lite_mobile": GalaxeaR1LiteMobileBaseDataConfig(),
    "robotwin_nvwa": RoboTwinNvwaDataConfig(),
    "gripper_nvwa_subtask": GripperNvwaDataConfigSubtask(),
    "handpose_nvwa_subtask": HandposeNvwaDataConfigSubtask(),
    "handpose_nvwa_mibot_subtask": HandposeNvwaMibotDataConfigSubtask(),
    "retarget_g1_mibot_subtask": RetargetG1MibotDataConfigSubtask(),
    "retarget_g1_mibot_subtask_nocam": RetargetG1MibotNoCamDataConfigSubtask(),
    "retarget_g1_mibot_subtask_nvwa_v2": RetargetG1MibotNvwaV2DataConfigSubtask(),
    "gripper_nvwa_subtask_left": GripperNvwaDataConfigSubtask_Left(),
    "hand_nvwa_subtask": HandNvwaDataConfigSubtask(),
    "gripper_nvwa": GripperNvwaDataConfig(),
    "agibot_genie1_open": AgibotGenie1DataConfig(),
    "intern_split_aloha": InternSplitAlohaDataConfig(),
    "intern_genie1": InternGenie1DataConfig(),
    "agibot_genie1_geniesim3": AgibotGenie1DataConfig_GenieSim3(),
    "agibot_genie1_geniesim3_g2a": AgibotGenie1DataConfig_GenieSim3G2A(),
    "dreamzero_droid": DreamZeroDROID_DataConfig(),
    "ur5_robomind": UR5_ROBOMIND_DataConfig(),
    "agilex_robomind": AgilexRoboMINDEEDataConfig(),
    "robodojo_eepose": RoboDojoEeposeDataConfig(),
    # Backward compatibility for existing configs and saved metadata.
    "robodojo_eepose_cosmos3": RoboDojoEeposeDataConfig(),
    "franka_robomind": FrankaRoboMINDEEDataConfig(),
    "tienyi_robomind": TienyiRoboMINDJointDataConfig(),
    "franka_sim_robomind": FrankaSimRoboMINDJointDataConfig(),
    "tienkung_sim_robomind": TienkungSimRoboMINDJointDataConfig(),
    "ark_robomind": ArkRoboMINDEEDataConfig(),
    "ark_mobile_robomind": ArkMobileRoboMINDEEChassisDataConfig(),
    "tienkung_robomind": TienkungRoboMINDJointDataConfig(),
    "tienyi_mobile_robomind": TienyiMobileRoboMINDJointDataConfig(),
    "ur_dex_robomind": URDexRoboMINDEEHandDataConfig(),
    "ur_1rgb_robomind": UR1RGBRoboMINDJointDataConfig(),
    "tienkung_xsens_1rgb_robomind": TienkungXSens1RGBRoboMINDJointHandDataConfig(),
    "tienkung_gello_1rgb_robomind": TienkungGello1RGBRoboMINDJointDataConfig(),
    "franka_fr3_dual_robomind": FrankaFR3DualRoboMINDJointDataConfig(),
    "franka_3rgb_robomind": Franka3RGBRoboMINDJointDataConfig(),
    "franka_1rgb_robomind": Franka1RGBRoboMINDJointDataConfig(),
    "agilex_3rgb_robomind": Agilex3RGBRoboMINDEEGripperDataConfig(),
    "panda_interdata": PandaInterDataDeltaQposDataConfig(),
    "franka_robotiq": FrankaRobotiqDataConfig(),

    "robocoin_unitree_g1": RoboCOIN_SingleView_DataConfig(),
    "robocoin_unitree_g1_3views": RoboCOIN_UnitreeG13views_DataConfig(),
    "robocoin_realmanrmcaidal": RoboCOIN_Realman_DataConfig(),
    "robocoin_agilexcobot": RoboCOIN_AgilexCobot_DataConfig(),
    "robocoin_agilexcobot_noee": RoboCOIN_AgilexCobot_noee_DataConfig(),
    "robocoin_ruantonga2d": RoboCOIN_Ruantonga2d_DataConfig(),
    "robocoin_alphabot": RoboCOIN_Alphabot_DataConfig(),
    "robocoin_yinhe": RoboCOIN_Yinhe_DataConfig(),
    "robocoin_galaxea_r1lite": RoboCOIN_ThreeViews_DataConfig(),
    "robocoin_galaxea_7djoint": RoboCOIN_Galaxea7djoint_DataConfig(),
    "intern_franka": Intern_Franka_DataConfig(),
    "intern_lift2": Intern_Lift2_DataConfig(),
    "oxe_singlearm_raw_6261": OxeSingleArmRawDataConfig(),
    "oxe_singlearm_raw_7161": OxeSingleArmRawDataConfig(),
    "oxe_singlearm_raw_7171": OxeSingleArmRawDataConfig(),
    "let_kuavo_claw_joint_subtask": LetKuavoClawJointSubtaskDataConfig(),
    "let_kuavo_dexhand_joint_subtask": LetKuavoDexhandJointSubtaskDataConfig(),

    "baihu_gr2": BaihuGR2DataConfig(),
    "baihu_qingloong": BaihuQingloongDataConfig(),
    "baihu_zy_a2d": BaihuZYA2DDataConfig(),
    "bimanual_yam": BimanualYAMDataConfig(),
}
