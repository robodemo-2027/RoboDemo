"""Compare a CPU development scorer with the public inference implementation."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--training-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.code_root / "models/robot"))
    import torch
    from safetensors.torch import load_file
    from refreward.features import CandidateFeatures, stack_features
    from refreward.revision import RefRewardRevision

    torch.set_num_threads(4)
    report = json.loads((args.training_output / "report.json").read_text())
    def feature(index):
        return CandidateFeatures(**load_file(str(args.features / f"{index}.safetensors"))).validate()
    query = feature(report["query"]).initial().to("cpu", torch.float32)
    candidates = stack_features([feature(index) for index in report["candidates"]]).to("cpu", torch.float32)
    model = RefRewardRevision(balanced=True, joint_prior=True, dino_dim=1280).float().freeze()
    loaded = model.load_state_dict(load_file(str(args.training_output / "model.safetensors")), strict=True)
    with torch.inference_mode():
        scores = model(query, candidates).reward
    torch.testing.assert_close(scores, torch.tensor(report["checkpoint_rewards"]), rtol=0, atol=0)
    result = {
        "purpose": "CPU training-to-public-inference compatibility",
        "query": report["query"], "candidates": report["candidates"],
        "strict_load": True, "missing_keys": loaded.missing_keys,
        "unexpected_keys": loaded.unexpected_keys, "exact_reward_match": True,
        "finite_rewards": bool(torch.isfinite(scores).all()),
        "control_success_measured": False, "gpu_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
