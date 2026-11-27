"""Rebuild all five policy manifests from the benchmark and bundled metadata."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from common import ROOT, write_json, use_source


def robot_manifest(baseline, episodes, reference_map):
    """Apply the released Top-1 map without invoking a scorer or a labeling API."""
    result = deepcopy(baseline)
    by_id = {row["id"]: row for row in episodes}
    by_uid = {row["uid"]: row for row in episodes}
    selections = {row["query_uid"]: row for row in reference_map["records"]}
    members = {row["uid"] for row in baseline["robots"]}
    refs = {}
    for robot in result["robots"]:
        uid = robot["uid"]
        query, selected = by_uid[uid], selections[uid]
        reference = by_id[selected["reference_id"]]
        if reference["uid"] not in members or reference["task"] != query["task"]:
            raise ValueError(f"Reference is outside the selected task corpus: {uid}")
        if query["id"] == reference["id"] or query["replay_group"] == reference["replay_group"]:
            raise ValueError(f"Self/replay-group retrieval: {uid}")
        for key in ("episode", "length", "fps", "video_start_frame"):
            if robot[key] != query[key]:
                raise ValueError(f"Episode metadata differs: {uid}, {key}")
        refs[uid] = {
            **selected, "query_initial_frame": 0,
            "query_replay_group": query["replay_group"],
            "reference_replay_group": reference["replay_group"],
            "ig_original_split": "train", "policy_role": "train",
        }
        robot.pop("reference_index")
    result.pop("humans")
    result.pop("human_count")
    # This is the original consumer contract for the released selected mapping.
    import importlib.util
    path = ROOT / "training/policy/robot/src/demottt/data/robot_reference.py"
    spec = importlib.util.spec_from_file_location("robot_reference_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result.update(schema=module.SCHEMA, reference_source=module.SOURCE_CONTRACT,
                  frozen_reference_map=refs,
                  reference_selection=module.SOURCE_CONTRACT["selection"])
    result["source_hashes"] = {k: v for k, v in result["source_hashes"].items()
                               if "/imitator_sim_v1_zed2i/" in k}
    module.validate_wo_manifest(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('Set CUDA_VISIBLE_DEVICES="" for CPU-only preparation')
    use_source("c15")
    from omegaconf import OmegaConf
    from demottt.data.imitationgame import prepare_manifest, prepare_task_subset
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    full = prepare_manifest(
        args.data_root, ROOT / "training/splits/task_mapping.json",
        ROOT / "training/splits/human_desc.json",
        output / "full50.json", seed=42)
    report = {"full50": {"tasks": full["task_count"], "robot_episodes": full["robot_count"]}}
    for model in ("c15", "c30", "c45"):
        cfg = OmegaConf.load(ROOT / "training/configs" / f"{model}.yaml")
        tasks = list(cfg.datasets.vla_data.selected_tasks)
        subset = prepare_task_subset(output / "full50.json", output / f"{model}.json", tasks)
        report[model] = {"tasks": subset["task_count"], "robot_episodes": subset["robot_count"]}
        if model == "c15":
            c15 = subset
    episodes = [json.loads(row) for row in
                (ROOT / "resources/refreward/data/episodes.jsonl").read_text().splitlines()]
    selections = json.loads((ROOT / "configs/robot_training_reference_map.json").read_text())
    wo = robot_manifest(c15, episodes, selections)
    write_json(output / "c15-wo.json", wo)
    report["c15-wo"] = {"tasks": wo["task_count"], "robot_episodes": wo["robot_count"],
                        "mapped_references": len(wo["frozen_reference_map"])}
    write_json(output / "preparation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
