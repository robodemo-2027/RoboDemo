"""Selected Refreward recipe: 4,000 cosine updates, then 2,000 at constant LR."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

from data import ROOT, load_groups
from kernel import ENGINE, NUMERICS, build_kernel, feature_loader, load_module, setup


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.device != "cpu" and not args.device.startswith("cuda:"):
        p.error("Use cpu or an explicit cuda:N device")
    if args.device.startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES to allocated GPUs before CUDA use")
    setup()
    groups = load_groups()
    required = sorted({i for q, g in groups.items() for i in (q, *g["candidates"])})
    missing = [i for i in required if not (args.features / f"{i}.safetensors").is_file()]
    feature_manifest = args.features / "manifest.json"
    if missing or not feature_manifest.is_file():
        raise FileNotFoundError(f"Missing feature manifest or {len(missing)} required episodes")
    bindings = {
        "feature_provenance_sha256": digest(feature_manifest),
        "labels_sha256": digest(ROOT / "resources/refreward/data/annotations.jsonl.gz"),
        "queries_sha256": digest(ROOT / "resources/refreward/data/queries.json"),
    }
    print(json.dumps({"queries": len(groups), "conditions": 15093, "missing_conditions": 7,
                      "required_feature_episodes": len(required), "steps": [4000, 6000],
                      "new_teacher_calls": 0, "training_started": args.execute}), flush=True)
    if not args.execute:
        return
    import torch
    torch.set_num_threads(4)
    kernel = build_kernel(feature_loader(args.features))
    original = load_module("training_loop", ENGINE / "training_loop.py")
    adaptive = load_module("portable_refreward_adaptive", ENGINE / "retriever_adaptive/training.py")
    stores = load_module("portable_artifacts", NUMERICS / "run_artifacts.py")

    class Artifacts(stores.RunArtifacts):
        def load_state(self, ref):
            # Optimizer tensors are moved by load_state_dict; RNG tensors stay CPU.
            raw = self.read_bytes(ref["path"], ref["sha256"])
            return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    stage1, stage2 = output / "step4000", output / "step6000"
    stage1.mkdir(exist_ok=True)

    def observe(record):
        if record.get("completed_steps", 0) % 50 == 0:
            print(json.dumps(record), flush=True)

    with Artifacts(str(stage1)) as store:
        original.fit(kernel, groups, torch=torch, artifacts=store,
                     bindings=bindings, total_steps=4000, device=args.device, observe=observe)
        reference = store.read_json("latest.json")
        state = store.load_state(reference)
    stage2.mkdir(exist_ok=False)
    with Artifacts(str(stage2)) as store:
        result = adaptive.train_segment(
            kernel, groups, torch=torch, artifacts=store, initial_state=state,
            initial_state_ref=reference, bindings=bindings, start_step=4000,
            device=args.device, observe=observe)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
