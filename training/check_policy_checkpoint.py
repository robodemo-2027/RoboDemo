"""Reload a development checkpoint using public inference and recorded inputs."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=ROOT,
                        help="Public evaluator checkout; defaults to this complete-code package")
    parser.add_argument("--model", choices=("full50", "c15", "c30", "c45", "c15-wo"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.code_root.resolve()
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or args.step < 1:
        parser.error("Set an allocated CUDA_VISIBLE_DEVICES and the actual positive training step")
    robot = args.model == "c15-wo"
    sys.path.insert(0, str(ROOT / "models" / ("robot" if robot else "human")))
    sys.path.insert(0, str(ROOT / "evaluation"))
    import torch
    from adapter import load_model, predict, action_template
    from demottt.data.imitationgame import normalize_slots, STATE_KEY, ACTION_KEY
    from demottt.runtime.session import PolicySession
    from planning import select_trials
    from references import RecordedReferences

    _, trials = select_trials(args.model, task_level="L0_TwoRobotFoldTowel-v1", max_episodes=1)
    trial = trials[0]
    normalization = json.loads(args.manifest.read_text())["normalization"]
    episode = np.load(ROOT / "examples/assets/robot-episode.npz", allow_pickle=False)
    args.output.mkdir(parents=True, exist_ok=False)
    model, record = load_model(
        {"step": args.step, "weight_path": str(args.checkpoint.resolve())},
        ROOT / "configs" / f"{args.model}.yaml",
    )
    random.seed(trial["policy_seed"])
    np.random.seed(trial["policy_seed"])
    torch.manual_seed(trial["policy_seed"])
    torch.cuda.manual_seed_all(trial["policy_seed"])
    bank = json.loads((ROOT / "configs/robot_candidate_bank.json").read_text()) if robot else None
    selections = json.loads((ROOT / "configs/robot_reference_selections.json").read_text()) if robot else None
    references = RecordedReferences(
        {"normalization": normalization, "trials": [trial]},
        args.data_root, robot=robot, bank=bank, selections=selections,
    )
    reference_uid, reference = references.prepare(model, trial, episode["rgb"][0], args.output)
    chunks, ages = [], []
    with PolicySession(model, trial["trial_id"]) as session:
        for step in range(2):
            actions, mask = action_template()
            example = {
                "image": [episode["rgb"][step]], "lang": trial["language"],
                "state": normalize_slots(episode["qpos"][step:step + 1], normalization[STATE_KEY], 18),
                "action": actions, "action_mask": mask, "valid_action_steps": 30,
                "frame_index": step, "context_fps": 30.0, "relative_timestamp_s": step / 30.0,
                "task_id": trial["task_id"], "semantic_id": trial["task_id"],
                "constraint_id": "unconstrained", "motion_ttt_writer_valid": True,
                **(reference if step == 0 else {}),
            }
            if step:
                example["previous_executed_action"] = normalize_slots(
                    episode["applied_actions"][step - 1:step], normalization[ACTION_KEY], 16)[0]
            chunk, response = predict(
                session, example, trial["trial_id"], reference_uid, step, trial["policy_seed"])
            chunks.append(chunk[:, :16])
            ages.append(int(response["execution_memory_age"]))
    assert ages == [0, 1]
    chunks = np.asarray(chunks)
    assert chunks.shape == (2, 30, 16) and np.isfinite(chunks).all()
    np.savez_compressed(args.output / "actions.npz", normalized_chunks=chunks)
    report = {
        "purpose": "development training-to-inference integration",
        "model": args.model, "actual_training_step": args.step,
        "strict_load": record["strict"], "missing_keys": record["missing_keys"],
        "unexpected_keys": record["unexpected_keys"],
        "reference_kind": "robot" if robot else "human",
        "reference_uid": reference_uid, "input": "two recorded simulator transitions",
        "execution_memory_ages": ages, "action_shape": list(chunks.shape),
        "finite_actions": True, "control_success_measured": False,
        "physical_robot_control": False,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
