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

from enum import Enum


class EmbodimentTag(Enum):
    GR1 = "gr1"
    """
    The GR1 dataset.
    """

    OXE_DROID = "oxe_droid"
    """
    The OxE Droid dataset.
    """

    OXE_BRIDGE = "oxe_bridge"
    """
    The OxE Bridge dataset.
    """

    OXE_RT1 = "oxe_rt1"
    """
    The OxE RT-1 dataset.
    """

    AGIBOT_GENIE1 = "agibot_genie1"
    AGIBOT_GENIE1_MINMAX = "agibot_genie1_minmax"
    """
    The AgiBot Genie-1 with gripper dataset.
    """

    NEW_EMBODIMENT = "new_embodiment"
    """
    Any new embodiment for finetuning.
    """
    GALAXEA_R1LITE = "galaxea_r1lite"

    FRANKA = 'franka'
    """
    The Franka Emika Panda robot.
    """

    ROBOTWIN = 'robotwin'
    """
    The Robotwin dataset.
    """

    ROBODOJO = "robodojo"
    """
    The RoboDojo dual-arm EEF-pose dataset.
    """

    GRIPPER_NVWA_SUBTASK = 'gripper_nvwa_subtask'
    GRIPPER_NVWA_SUBTASK_LEFT = 'gripper_nvwa_subtask_left'
    """
    The Gripper NVWA dataset.
    """

    AGIBOT_GENIE1_OPEN = 'agibot_genie1_open'
    AGIBOT_GENIE1_SUBTASK = 'agibot_genie1_subtask'
    AGIBOT_GENIE1_SUBTASK1 = 'agibot_genie1_subtask1'
    AGIBOT_GENIE1_SUBTASK_Q99 = 'agibot_genie1_subtask_q99'
    AGIBOT_GENIE1_SUBTASK1_Q99 = 'agibot_genie1_subtask1_q99'
    AGIBOT_GENIE1_SUBTASK_Q99_NOCAM = 'agibot_genie1_subtask_q99_nocam'
    AGIBOT_GENIE1_SUBTASK1_Q99_NOCAM = 'agibot_genie1_subtask1_q99_nocam'
    AGIBOT_GENIE1_HEADPHONE_LMM = 'agibot_genie1_headphone_lmm'
    AGIBOT_GENIE1_GENIESIM3 = 'agibot_genie1_geniesim3'
    AGIBOT_GENIE1_GENIESIM3_G2A = 'agibot_genie1_geniesim3_g2a'
    INTERN_SPLIT_ALOHA = "intern_split_aloha"
    INTERN_GENIE1 = "intern_genie1"
    DREAMZERO_DROID = "dreamzero_droid"
    EGO_DEX = "ego_dex"
    EGO_DEX_LATENT = "ego_dex_latent"
    ROBOTWIN_NVWA_1000H_6_1_LATENTACTION = "robotwin_nvwa_1000h_6_1_latentaction"
    ROBOTWIN_NVWA_143H_6_1_LATENTACTION = "robotwin_nvwa_143h_6_1_latentaction"
    ROBOTWIN_NVWA_128H_6_1_LATENTACTION = "robotwin_nvwa_128h_6_1_latentaction"
    ROBOTWIN_NVWA_890H_6_1_LATENTACTION = "robotwin_nvwa_890h_6_1_latentaction"
    ROBOTWIN_NVWA_658H_6_1_LATENTACTION = "robotwin_nvwa_658h_6_1_latentaction"
    ROBOTWIN_NVWA_344H_6_1_LATENTACTION = "robotwin_nvwa_344h_6_1_latentaction"
    ROBOTWIN_NVWA_889H_6_1_LATENTACTION = "robotwin_nvwa_889h_6_1_latentaction"
    ROBOTWIN_NVWA_306H_6_1_LATENTACTION = "robotwin_nvwa_306h_6_1_latentaction"
    ROBOTWIN_NVWA_605H_6_1_LATENTACTION = "robotwin_nvwa_605h_6_1_latentaction"
    ROBOTWIN_NVWA_608H_6_1_LATENTACTION = "robotwin_nvwa_608h_6_1_latentaction"
    UR5_ROBOMIND = "ur5_robomind"
    UR_DEX_ROBOMIND = "ur_dex_robomind"
    AGILEX_ROBOMIND = "agilex_robomind"
    FRANKA_ROBOMIND = "franka_robomind"
    ARK_ROBOMIND = "ark_robomind"
    TIENYI_ROBOMIND = "tienyi_robomind"
    FRANKA_SIM_ROBOMIND = "franka_sim_robomind"
    TIENKUNG_SIM_ROBOMIND = "tienkung_sim_robomind"
    ARK_MOBILE_ROBOMIND = "ark_mobile_robomind"
    TIENKUNG_ROBOMIND = "tienkung_robomind"
    TIENYI_MOBILE_ROBOMIND = "tienyi_mobile_robomind"
    UR_1RGB_ROBOMIND = "ur_1rgb_robomind"
    TIENKUNG_XSENS_1RGB_ROBOMIND = "tienkung_xsens_1rgb_robomind"
    TIENKUNG_GELLO_1RGB_ROBOMIND = "tienkung_gello_1rgb_robomind"
    FRANKA_FR3_DUAL_ROBOMIND = "franka_fr3_dual_robomind"
    FRANKA_3RGB_ROBOMIND = "franka_3rgb_robomind"
    FRANKA_1RGB_ROBOMIND = "franka_1rgb_robomind"
    AGILEX_3RGB_ROBOMIND = "agilex_3rgb_robomind"
    PANDA_INTERDATA = "panda_interdata"
    FRANKA_ROBOTIQ = "franka_robotiq"

    RoboCOIN_UnitreeG1 = "robocoin_unitree_g1"
    RoboCOIN_UnitreeG1_3views = "robocoin_unitree_g1_3views"
    RoboCOIN_Realmanrmcaidal = "robocoin_realmanrmcaidal"
    RoboCOIN_Agilexcobot = "robocoin_agilexcobot"
    RoboCOIN_Agilexcobot_noee = "robocoin_agilexcobot_noee"
    RoboCOIN_Ruantonga2d = "robocoin_ruantonga2d"
    RoboCOIN_alphabot = "robocoin_alphabot"
    RoboCOIN_Yinhe = "robocoin_yinhe"
    RoboCOIN_GalaxeaR1Lite = "robocoin_galaxea_r1lite"
    RoboCOIN_Galaxea7djoint = "robocoin_galaxea_7djoint"
    Intern_Franka = "intern_franka"
    Intern_Lift2 = "intern_lift2"

    OXE_6261 = "oxe_singlearm_raw_6261"
    OXE_7161 = "oxe_singlearm_raw_7161"
    OXE_7171 = "oxe_singlearm_raw_7171"
    KUAVO_CLAW = "let_kuavo_claw_joint_subtask"
    KUAVO_Dex = "let_kuavo_dexhand_joint_subtask"

    BAIHU_GR2 = "baihu_gr2"
    """
    Baihu dataset - FOURIER-GR2 robot (30-d state/action with ee-pose).
    """

    BAIHU_QINGLOONG = "baihu_qingloong"
    """
    Baihu dataset - QINGLOONG robot (16-d state/action).
    """

    BAIHU_ZY_A2D = "baihu_zy_a2d"
    """
    Baihu dataset - ZY-A2D robot (16-d state/action).
    """

    BIMANUAL_YAM = "bimanual_yam"
    """
    MolmoAct2 BimanualYAM - dual-arm 6-DOF + gripper (14-d state/action).
    """

    HANDPOSE_NVWA_SUBTASK = "handpose_nvwa_subtask"
    """
    NVWA human-hand pose dataset (78-D state/action: bimanual wrist
    xyz+rot6d + 5 fingers x (xyz position + 3D direction) per hand).
    """
    HANDPOSE_NVWA_MIBOT_SUBTASK = "handpose_nvwa_mibot_subtask"
    RETARGET_G1_MIBOT_SUBTASK = "retarget_g1_mibot_subtask"
    RETARGET_G1_MIBOT_SUBTASK_NOCAM = "retarget_g1_mibot_subtask_nocam"
    RETARGET_G1_MIBOT_SUBTASK_NVWA_V2 = "retarget_g1_mibot_subtask_nvwa_v2"

# Embodiment tag string: to projector index in the Action Expert Module
EMBODIMENT_TAG_MAPPING = {
    EmbodimentTag.NEW_EMBODIMENT.value: 31,
    EmbodimentTag.OXE_DROID.value: 17,
    EmbodimentTag.OXE_BRIDGE.value: 18,
    EmbodimentTag.OXE_RT1.value: 19,
    EmbodimentTag.AGIBOT_GENIE1.value: 26,
    EmbodimentTag.AGIBOT_GENIE1_MINMAX.value: 26,
    EmbodimentTag.GR1.value: 24,
    EmbodimentTag.FRANKA.value: 25,
    EmbodimentTag.ROBOTWIN.value: 21,
    EmbodimentTag.ROBODOJO.value: 22,
    EmbodimentTag.GALAXEA_R1LITE.value: 12,
    EmbodimentTag.GRIPPER_NVWA_SUBTASK.value: 30,
    EmbodimentTag.GRIPPER_NVWA_SUBTASK_LEFT.value: 33,
    EmbodimentTag.AGIBOT_GENIE1_OPEN.value: 23,
    EmbodimentTag.AGIBOT_GENIE1_SUBTASK.value: 20,
    EmbodimentTag.AGIBOT_GENIE1_SUBTASK1.value: 27,
    EmbodimentTag.AGIBOT_GENIE1_SUBTASK_Q99.value: 32,
    EmbodimentTag.AGIBOT_GENIE1_SUBTASK1_Q99.value: 34,
    EmbodimentTag.AGIBOT_GENIE1_SUBTASK_Q99_NOCAM.value: 32,
    EmbodimentTag.AGIBOT_GENIE1_SUBTASK1_Q99_NOCAM.value: 34,
    EmbodimentTag.AGIBOT_GENIE1_HEADPHONE_LMM.value: 26,
    EmbodimentTag.AGIBOT_GENIE1_GENIESIM3.value: 38,
    # Keep G2A distinct from A2D: its native head/waist interface is 26-D
    # rather than A2D's 22-D interface. Cosmos3 maps this raw tag to domain 26.
    EmbodimentTag.AGIBOT_GENIE1_GENIESIM3_G2A.value: 72,
    EmbodimentTag.INTERN_SPLIT_ALOHA.value: 36,
    EmbodimentTag.INTERN_GENIE1.value: 37,
    EmbodimentTag.DREAMZERO_DROID.value: 39,
    # Keep the historical ego_dex projector row while avoiding the fallback tag.
    EmbodimentTag.EGO_DEX.value: 31,
    EmbodimentTag.EGO_DEX_LATENT.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_1000H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_143H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_128H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_890H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_658H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_344H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_889H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_306H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_605H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.ROBOTWIN_NVWA_608H_6_1_LATENTACTION.value: 31,
    EmbodimentTag.UR5_ROBOMIND.value: 40,
    EmbodimentTag.UR_DEX_ROBOMIND.value: 41,
    EmbodimentTag.AGILEX_ROBOMIND.value: 42,
    EmbodimentTag.FRANKA_ROBOMIND.value: 43,
    EmbodimentTag.ARK_ROBOMIND.value: 44,
    EmbodimentTag.TIENYI_ROBOMIND.value: 45,
    EmbodimentTag.FRANKA_SIM_ROBOMIND.value: 46,
    EmbodimentTag.TIENKUNG_SIM_ROBOMIND.value: 47,
    EmbodimentTag.ARK_MOBILE_ROBOMIND.value: 48,
    EmbodimentTag.TIENKUNG_ROBOMIND.value: 49,
    EmbodimentTag.TIENYI_MOBILE_ROBOMIND.value: 50,
    EmbodimentTag.UR_1RGB_ROBOMIND.value: 51,
    EmbodimentTag.TIENKUNG_XSENS_1RGB_ROBOMIND.value: 52,
    EmbodimentTag.TIENKUNG_GELLO_1RGB_ROBOMIND.value: 53,
    EmbodimentTag.FRANKA_FR3_DUAL_ROBOMIND.value: 54,
    EmbodimentTag.FRANKA_3RGB_ROBOMIND.value: 55,
    EmbodimentTag.FRANKA_1RGB_ROBOMIND.value: 56,
    EmbodimentTag.AGILEX_3RGB_ROBOMIND.value: 57,
    EmbodimentTag.PANDA_INTERDATA.value: 58,
    EmbodimentTag.FRANKA_ROBOTIQ.value: 59,

    EmbodimentTag.RoboCOIN_UnitreeG1.value: 101,
    EmbodimentTag.RoboCOIN_UnitreeG1_3views.value: 102,
    EmbodimentTag.RoboCOIN_Realmanrmcaidal.value: 103,
    EmbodimentTag.RoboCOIN_Agilexcobot.value: 104,
    EmbodimentTag.RoboCOIN_Agilexcobot_noee.value: 105,
    EmbodimentTag.RoboCOIN_Ruantonga2d.value: 106,
    EmbodimentTag.RoboCOIN_alphabot.value: 107,
    EmbodimentTag.RoboCOIN_Yinhe.value: 108,
    EmbodimentTag.RoboCOIN_GalaxeaR1Lite.value: 109,
    EmbodimentTag.RoboCOIN_Galaxea7djoint.value: 110,
    EmbodimentTag.Intern_Franka.value: 60,
    EmbodimentTag.Intern_Lift2.value: 61,

    EmbodimentTag.OXE_6261.value: 62,
    EmbodimentTag.OXE_7161.value: 63,
    EmbodimentTag.OXE_7171.value: 64,
    EmbodimentTag.KUAVO_CLAW.value: 65,
    EmbodimentTag.KUAVO_Dex.value: 66,

    EmbodimentTag.BAIHU_GR2.value: 67,
    EmbodimentTag.BAIHU_QINGLOONG.value: 68,
    EmbodimentTag.BAIHU_ZY_A2D.value: 69,
    EmbodimentTag.BIMANUAL_YAM.value: 70,
    EmbodimentTag.HANDPOSE_NVWA_SUBTASK.value: 71,
    EmbodimentTag.HANDPOSE_NVWA_MIBOT_SUBTASK.value: 71,
    EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK.value: 30,
    EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NOCAM.value: 30,
    EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NVWA_V2.value: 30,
}

# Robot type to embodiment tag mapping
ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    "ego_dex_latent": EmbodimentTag.EGO_DEX_LATENT,
    "robotwin_nvwa_1000h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_1000H_6_1_LATENTACTION,
    "robotwin_nvwa_143h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_143H_6_1_LATENTACTION,
    "robotwin_nvwa_128h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_128H_6_1_LATENTACTION,
    "robotwin_nvwa_890h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_890H_6_1_LATENTACTION,
    "robotwin_nvwa_658h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_658H_6_1_LATENTACTION,
    "robotwin_nvwa_344h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_344H_6_1_LATENTACTION,
    "robotwin_nvwa_889h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_889H_6_1_LATENTACTION,
    "robotwin_nvwa_306h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_306H_6_1_LATENTACTION,
    "robotwin_nvwa_605h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_605H_6_1_LATENTACTION,
    "robotwin_nvwa_608h_6_1_latentaction": EmbodimentTag.ROBOTWIN_NVWA_608H_6_1_LATENTACTION,
    "libero_franka": EmbodimentTag.FRANKA,
    "oxe_droid": EmbodimentTag.OXE_DROID,
    "oxe_bridge": EmbodimentTag.OXE_BRIDGE,
    "oxe_rt1": EmbodimentTag.OXE_RT1,
    "demo_sim_franka_delta_joints": EmbodimentTag.FRANKA,
    "custom_robot_config": EmbodimentTag.NEW_EMBODIMENT,
    "ego_dex": EmbodimentTag.EGO_DEX,
    "fourier_gr1_arms_waist": EmbodimentTag.GR1,
    "fourier_gr1_arms_waist_cosmos3": EmbodimentTag.GR1,
    "agibot_genie1": EmbodimentTag.AGIBOT_GENIE1,
    "agibot_genie1_minmax": EmbodimentTag.AGIBOT_GENIE1_MINMAX,
    "robotwin": EmbodimentTag.ROBOTWIN,
    "robodojo_eepose": EmbodimentTag.ROBODOJO,
    # Backward compatibility for existing configs and saved metadata.
    "robodojo_eepose_cosmos3": EmbodimentTag.ROBODOJO,
    "galaxea_r1lite": EmbodimentTag.GALAXEA_R1LITE,
    "galaxea_r1lite_mobile": EmbodimentTag.GALAXEA_R1LITE,
    "gripper_nvwa_subtask": EmbodimentTag.GRIPPER_NVWA_SUBTASK,
    "gripper_nvwa_subtask_left": EmbodimentTag.GRIPPER_NVWA_SUBTASK_LEFT,
    "agibot_genie1_open": EmbodimentTag.AGIBOT_GENIE1_OPEN,
    "agibot_genie1_subtask": EmbodimentTag.AGIBOT_GENIE1_SUBTASK,
    "agibot_genie1_subtask1": EmbodimentTag.AGIBOT_GENIE1_SUBTASK1,
    "agibot_genie1_subtask_q99": EmbodimentTag.AGIBOT_GENIE1_SUBTASK_Q99,
    "agibot_genie1_subtask1_q99": EmbodimentTag.AGIBOT_GENIE1_SUBTASK1_Q99,
    "agibot_genie1_subtask_q99_nocam": EmbodimentTag.AGIBOT_GENIE1_SUBTASK_Q99_NOCAM,
    "agibot_genie1_subtask1_q99_nocam": EmbodimentTag.AGIBOT_GENIE1_SUBTASK1_Q99_NOCAM,
    "agibot_genie1_headphone_lmm": EmbodimentTag.AGIBOT_GENIE1_HEADPHONE_LMM,
    "agibot_genie1_subtask_mobile": EmbodimentTag.AGIBOT_GENIE1_SUBTASK,
    "agibot_genie1_subtask1_mobile": EmbodimentTag.AGIBOT_GENIE1_SUBTASK1,
    "agibot_genie1_geniesim3": EmbodimentTag.AGIBOT_GENIE1_GENIESIM3,
    "agibot_genie1_geniesim3_g2a": EmbodimentTag.AGIBOT_GENIE1_GENIESIM3_G2A,
    "intern_genie1": EmbodimentTag.INTERN_GENIE1,
    "intern_split_aloha": EmbodimentTag.INTERN_SPLIT_ALOHA,
    "dreamzero_droid": EmbodimentTag.DREAMZERO_DROID,
    "ur5_robomind": EmbodimentTag.UR5_ROBOMIND,
    "ur_dex_robomind": EmbodimentTag.UR_DEX_ROBOMIND,
    "agilex_robomind": EmbodimentTag.AGILEX_ROBOMIND,
    "franka_robomind": EmbodimentTag.FRANKA_ROBOMIND,
    "ark_robomind": EmbodimentTag.ARK_ROBOMIND,
    "tienyi_robomind": EmbodimentTag.TIENYI_ROBOMIND,
    "franka_sim_robomind": EmbodimentTag.FRANKA_SIM_ROBOMIND,
    "tienkung_sim_robomind": EmbodimentTag.TIENKUNG_SIM_ROBOMIND,
    "ark_mobile_robomind": EmbodimentTag.ARK_MOBILE_ROBOMIND,
    "tienkung_robomind": EmbodimentTag.TIENKUNG_ROBOMIND,
    "tienyi_mobile_robomind": EmbodimentTag.TIENYI_MOBILE_ROBOMIND,
    "ur_1rgb_robomind": EmbodimentTag.UR_1RGB_ROBOMIND,
    "tienkung_xsens_1rgb_robomind": EmbodimentTag.TIENKUNG_XSENS_1RGB_ROBOMIND,
    "tienkung_gello_1rgb_robomind": EmbodimentTag.TIENKUNG_GELLO_1RGB_ROBOMIND,
    "franka_fr3_dual_robomind": EmbodimentTag.FRANKA_FR3_DUAL_ROBOMIND,
    "franka_3rgb_robomind": EmbodimentTag.FRANKA_3RGB_ROBOMIND,
    "franka_1rgb_robomind": EmbodimentTag.FRANKA_1RGB_ROBOMIND,
    "agilex_3rgb_robomind": EmbodimentTag.AGILEX_3RGB_ROBOMIND,
    "panda_interdata": EmbodimentTag.PANDA_INTERDATA,
    "franka_robotiq": EmbodimentTag.FRANKA_ROBOTIQ,

    "robocoin_unitree_g1": EmbodimentTag.RoboCOIN_UnitreeG1,
    "robocoin_unitree_g1_3views": EmbodimentTag.RoboCOIN_UnitreeG1_3views,
    "robocoin_realmanrmcaidal": EmbodimentTag.RoboCOIN_Realmanrmcaidal,
    "robocoin_agilexcobot": EmbodimentTag.RoboCOIN_Agilexcobot,
    "robocoin_agilexcobot_noee": EmbodimentTag.RoboCOIN_Agilexcobot_noee,
    "robocoin_ruantonga2d": EmbodimentTag.RoboCOIN_Ruantonga2d,
    "robocoin_alphabot": EmbodimentTag.RoboCOIN_alphabot,
    "robocoin_yinhe": EmbodimentTag.RoboCOIN_Yinhe,
    "robocoin_galaxea_r1lite": EmbodimentTag.RoboCOIN_GalaxeaR1Lite,
    "robocoin_galaxea_7djoint": EmbodimentTag.RoboCOIN_Galaxea7djoint,
    "intern_franka": EmbodimentTag.Intern_Franka,
    "intern_lift2": EmbodimentTag.Intern_Lift2,

    "oxe_singlearm_raw_6261": EmbodimentTag.OXE_6261,
    "oxe_singlearm_raw_7161": EmbodimentTag.OXE_7161,
    "oxe_singlearm_raw_7171": EmbodimentTag.OXE_7171,
    "let_kuavo_claw_joint_subtask": EmbodimentTag.KUAVO_CLAW,
    "let_kuavo_dexhand_joint_subtask": EmbodimentTag.KUAVO_Dex,

    "baihu_gr2": EmbodimentTag.BAIHU_GR2,
    "baihu_qingloong": EmbodimentTag.BAIHU_QINGLOONG,
    "baihu_zy_a2d": EmbodimentTag.BAIHU_ZY_A2D,
    "bimanual_yam": EmbodimentTag.BIMANUAL_YAM,
    "handpose_nvwa_subtask": EmbodimentTag.HANDPOSE_NVWA_SUBTASK,
    "handpose_nvwa_mibot_subtask": EmbodimentTag.HANDPOSE_NVWA_MIBOT_SUBTASK,
    "retarget_g1_mibot_subtask": EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK,
    "retarget_g1_mibot_subtask_nocam": EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NOCAM,
    "retarget_g1_mibot_subtask_nvwa_v2": EmbodimentTag.RETARGET_G1_MIBOT_SUBTASK_NVWA_V2,
}
