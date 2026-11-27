"""CPU-only real-feature training/save/reload check, not a benchmark experiment."""
import argparse
import json
from pathlib import Path

from data import load_groups
from kernel import build_kernel, feature_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--query", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from safetensors.torch import save_file, load_file
    torch.set_num_threads(4)
    torch.manual_seed(0)
    group = load_groups()[args.query]
    kernel = build_kernel(feature_loader(args.features))
    model = kernel.model_type(balanced=True, joint_prior=True, dino_dim=1280).float()
    optimizer, scheduler = kernel.optimizer(model, 4000)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        _, parts = kernel.forward_group(model, group, "cpu")
        loss = parts["total"]
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite real-data training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        losses.append({"loss": float(loss.detach()), "gradient_norm": float(norm)})
    changed = sum(not torch.equal(before[key], value) for key, value in model.state_dict().items())
    if not changed:
        raise ValueError("Training did not update any model tensors")
    args.output.mkdir(parents=True, exist_ok=False)
    state = args.output / "state.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "rng": torch.get_rng_state()}, state)
    save_file({key: value.detach().contiguous() for key, value in model.state_dict().items()},
              str(args.output / "model.safetensors"))
    model.eval()
    with torch.no_grad():
        expected, _ = kernel.forward_group(model, group, "cpu")
    reloaded = kernel.model_type(balanced=True, joint_prior=True, dino_dim=1280).float().eval()
    reloaded.load_state_dict(load_file(str(args.output / "model.safetensors")), strict=True)
    with torch.no_grad():
        actual, _ = kernel.forward_group(reloaded, group, "cpu")
    torch.testing.assert_close(actual.reward, expected.reward, rtol=0, atol=0)
    saved = torch.load(state, map_location="cpu", weights_only=True)
    new_optimizer, new_scheduler = kernel.optimizer(reloaded, 4000)
    new_optimizer.load_state_dict(saved["optimizer"])
    new_scheduler.load_state_dict(saved["scheduler"])
    torch.set_rng_state(saved["rng"])
    reloaded.train()
    new_optimizer.zero_grad(set_to_none=True)
    _, parts = kernel.forward_group(reloaded, group, "cpu")
    parts["total"].backward()
    torch.nn.utils.clip_grad_norm_(reloaded.parameters(), 1.0, error_if_nonfinite=True)
    new_optimizer.step()
    new_scheduler.step()
    if not torch.isfinite(parts["total"]):
        raise ValueError("Nonfinite loss after optimizer restoration")
    report = {
        "purpose": "real-feature CPU integration, not retriever performance",
        "query": args.query, "candidates": group["candidates"],
        "retained_conditions": len(group["retained_condition_ids"]),
        "initial_updates": 2, "resumed_updates": 1, "changed_tensors": changed,
        "losses": losses, "reload_reward_equal": True,
        "checkpoint_rewards": expected.reward.tolist(),
        "resumed_loss": float(parts["total"].detach()),
        "control_success_measured": False, "gpu_used": False,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
