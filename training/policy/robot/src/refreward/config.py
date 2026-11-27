"""Portable configuration validation without internal host assignments."""

from pathlib import Path

import yaml

from .teacher_policy import TeacherPolicy


def load_config(path, *, extraction=False):
    value = yaml.safe_load(Path(path).read_text())
    qwen, dino = value["encoders"]["qwen"], value["encoders"]["dino"]
    if (qwen["model_id"] != "Qwen/Qwen3-VL-Embedding-2B" or not qwen["frozen"]
            or dino["model_id"] != "facebook/dinov3-vith16plus-pretrain-lvd1689m"
            or not dino["frozen"] or dino["feature_dim"] != 1280):
        raise ValueError("public H+ release requires the exact frozen encoder architectures")
    if (value["recall"]["use_task_ids"] or value["recall"]["external_similarity_reward_mixture"]
            or value["recall"]["instruction_top_m"] != 256 or value["recall"]["joint_top_k"] != 100):
        raise ValueError("retrieval contract mismatch")
    TeacherPolicy.model_validate(value["teacher"]["transport"])
    return value
