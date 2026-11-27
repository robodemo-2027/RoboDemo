"""One independent RoboDojo-style query-ranking model, without extra ablations."""

from functools import lru_cache
import math
import os
from pathlib import Path
import random
import shutil
import time

from safetensors.torch import load_file, save_file
import torch

from demottt_wo.common import ROOT, digest, exclusive, gpu_preflight, read_json, sha, write_json
from demottt_wo.features import load_features
from demottt_wo.supervision import load_groups, pointwise_targets, require_audit
from refreward.features import stack_features
from refreward.metrics import ndcg, summarize_pairwise
from refreward.revision import RefRewardRevision, query_losses
from refreward.training import optimizer


@lru_cache(maxsize=512)
def cached_features(index, initial=False):
    return load_features(index, initial=initial)


def forward_group(model, group, device):
    query = cached_features(group["query"], True).to(device, torch.float32)
    candidates = stack_features([cached_features(i) for i in group["candidates"]]).to(device, torch.float32)
    out = model(query, candidates)
    target = pointwise_targets(group, device)
    similarity = (torch.nn.functional.normalize(query.g, dim=-1)
                  * torch.nn.functional.normalize(candidates.g, dim=-1)).sum(-1)
    parts = query_losses(model, out, target, group["pairs"], similarity)
    return out, parts


@torch.inference_mode()
def evaluate(model, groups, device):
    model.eval()
    losses, rankings, pairs, bces = [], [], [], []
    known_ratings, unknown_ratings = 0, 0
    for group in groups.values():
        out, parts = forward_group(model, group, device)
        scores = out.reward.float().tolist()
        if not all(math.isfinite(x) for x in scores):
            raise ValueError("Nonfinite validation reward")
        if group["usable"]:
            losses.append(float(parts["total"]))
        ratings = [group["pointwise"][i]["ordinal"] for i in group["candidates"]]
        known = [i for i, r in enumerate(ratings) if r is not None]
        known_ratings += len(known)
        unknown_ratings += len(ratings) - len(known)
        if known:
            score = ndcg([ratings[i] for i in known], [scores[i] for i in known],
                         [group["candidates"][i] for i in known])
            if score is not None:
                rankings.append(score)
        for a, b, y in group["pairs"]:
            margin = scores[a] - scores[b]
            pairs.append({"target": y, "margin": margin})
            if y != .5:
                bces.append(float(torch.nn.functional.binary_cross_entropy_with_logits(
                    torch.tensor(margin), torch.tensor(y))))
    return {
        "loss": sum(losses) / len(losses) if losses else None,
        "query_mean_ndcg_at_5": sum(rankings) / len(rankings) if rankings else None,
        "non_tie_pair_bce": sum(bces) / len(bces) if bces else None,
        **summarize_pairwise(pairs), "ndcg_queries": len(rankings),
        "known_ratings": known_ratings, "unknown_ratings": unknown_ratings,
        "scope": "fixed twelve-candidate pool; known-rating subset, not exhaustive bank retrieval",
        "query_count": len(groups), "control_success_measured": False,
    }


def selection_key(metrics):
    n, bce = metrics["query_mean_ndcg_at_5"], metrics["non_tie_pair_bce"]
    if n is None or bce is None:
        raise ValueError("Validation cannot select a model without known ranking and pair targets")
    return n, -bce


def save_model(model, path):
    temp = path.with_suffix(".partial.safetensors")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(temp))
    os.replace(temp, path)


def finish_heldout_reports(model, directory):
    frozen_hash = sha(directory / "frozen.json")
    reports = {}
    for role in ("calibration", "test"):
        path = directory / f"{role}-report.json"
        if path.exists():
            if read_json(path)["frozen_sha256"] != frozen_hash:
                raise ValueError("Held-out report refers to another frozen checkpoint")
        else:
            report = evaluate(model, load_groups(role), "cuda:0")
            write_json(path, {"frozen_sha256": frozen_hash, "metrics": report}, immutable=True)
        reports[role] = sha(path)
    write_json(directory / "complete.json", {"frozen_sha256": frozen_hash, "reports": reports}, immutable=True)


def main():
    launch = gpu_preflight(["6"], minimum_free_mib=18000)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.20, 0)
    config = read_json(ROOT / "config.json")
    audit = require_audit()
    if read_json(ROOT / "artifacts/annotation-plan.json")["feature_provenance_sha256"] != sha(
            ROOT / "artifacts/feature-provenance.json"):
        raise ValueError("Frozen encoder provenance differs from the annotated candidate plan")
    for part in ("initial", "candidate"):
        ids = []
        for rank in (0, 1):
            receipt = read_json(ROOT / f"artifacts/features-{part}-{rank}-complete.json")
            ids.extend(receipt["ids"])
        if len(ids) != 10000 or set(ids) != set(range(10000)):
            raise ValueError("Complete frozen robot features required")
    directory = ROOT / "artifacts/retriever"
    directory.mkdir(parents=True, exist_ok=True)
    with exclusive(ROOT / "runs/retriever.lock"):
        training, validation = load_groups("train"), load_groups("validation")
        usable = [q for q, g in training.items() if g["usable"]]
        if not usable:
            raise ValueError("No usable training supervision")
        seed, epochs, patience = config["retriever_seed"], config["retriever_epochs"], config["retriever_patience"]
        contract = {
            "schema": "demottt-wo-retriever-contract-v1", "architecture": {"balanced": True, "joint_prior": True},
            "dino_dim": 1280, "seed": seed, "epochs": epochs, "patience": patience,
            "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": .01,
            "batch": "one query and its twelve fixed candidates", "gradient_clip": 1.,
            "selection": "maximum validation query-mean NDCG@5, then minimum non-tie pair BCE",
            "initial_checkpoint_eligible": True, "calibration_read_for_selection": False,
            "test_read_for_selection": False, "encoders_frozen": True,
            "supervision_audit_sha256": sha(ROOT / "artifacts/supervision-audit.json"),
            "feature_provenance_sha256": sha(ROOT / "artifacts/feature-provenance.json"),
            "source_sha256": sha(__file__), "training_queries": len(usable),
            "skipped_unknown_only_training_queries": len(training) - len(usable),
        }
        write_json(directory / "contract.json", contract, immutable=True)
        if (directory / "frozen.json").exists():
            frozen = read_json(directory / "frozen.json")
            if frozen["checkpoint_sha256"] != sha(directory / "best.safetensors"):
                raise ValueError("Frozen retriever checkpoint changed")
            model = RefRewardRevision(balanced=True, joint_prior=True, dino_dim=1280).cuda()
            model.load_state_dict(load_file(str(directory / "best.safetensors")))
            model.freeze()
            finish_heldout_reports(model, directory)
            print({"already_complete": True, "frozen": frozen}, flush=True)
            return
        write_json(ROOT / "runs/retriever-launch.json", launch)
        torch.manual_seed(seed)
        model = RefRewardRevision(balanced=True, joint_prior=True, dino_dim=1280).cuda()
        opt, schedule = optimizer(model, len(usable) * epochs)
        best, history, stale, epoch_start, offset, updates = None, [], 0, 0, 0, 0
        best_reference = None
        latest = directory / "latest.json"
        if latest.exists():
            ref = read_json(latest)
            state_path = directory / ref["path"]
            if sha(state_path) != ref["sha256"]:
                raise ValueError("Retriever resume state checksum mismatch")
            state = torch.load(state_path, map_location="cuda:0", weights_only=True)
            if state["contract_sha256"] != digest(contract):
                raise ValueError("Retriever resume contract changed")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["cpu_rng"].cpu())
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
            best, history, stale = state["best"], state["history"], state["stale"]
            best_reference = state["best_reference"]
            if sha(directory / best_reference["path"]) != best_reference["sha256"]:
                raise ValueError("Resume-selected best checkpoint changed")
            epoch_start, offset, updates = state["epoch"], state["offset"], state["updates"]
        else:
            initial = evaluate(model, validation, "cuda:0")
            best = selection_key(initial)
            history.append({"epoch": -1, "updates": 0, "validation": initial, "best": True})
            path = directory / "best-at-000000000.safetensors"
            save_model(model, path)
            best_reference = {"path": path.name, "sha256": sha(path)}
        started = time.monotonic()

        def checkpoint(epoch, offset):
            path = directory / f"state-{updates:09d}-{time.time_ns()}.pt"
            temporary = path.with_suffix(".partial")
            torch.save({
                "contract_sha256": digest(contract), "epoch": epoch, "offset": offset, "updates": updates,
                "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": schedule.state_dict(),
                "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "best": best, "history": history, "stale": stale, "best_reference": best_reference,
            }, temporary)
            os.replace(temporary, path)
            previous = read_json(latest) if latest.exists() else None
            write_json(latest, {"path": path.name, "sha256": sha(path)})
            if previous and previous["path"] != path.name:
                old = directory / previous["path"]
                if old.parent == directory and old.name.startswith("state-") and sha(old) == previous["sha256"]:
                    old.unlink()

        for epoch in range(epoch_start, epochs):
            if stale >= patience:
                break
            order = usable.copy()
            random.Random(seed + epoch).shuffle(order)
            model.train()
            for position in range(offset if epoch == epoch_start else 0, len(order)):
                group = training[order[position]]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, parts = forward_group(model, group, "cuda:0")
                if not torch.isfinite(parts["total"]):
                    raise ValueError("Nonfinite retriever loss")
                parts["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                schedule.step()
                updates += 1
                if updates % 50 == 0:
                    status = {"epoch": epoch, "position": position + 1, "updates": updates,
                              "loss": float(parts["total"].detach()), "elapsed_seconds": time.monotonic() - started}
                    write_json(ROOT / "runs/retriever-status.json", status)
                    print(status, flush=True)
                if updates % 250 == 0:
                    checkpoint(epoch, position + 1)
            metrics = evaluate(model, validation, "cuda:0")
            improved = selection_key(metrics) > tuple(best)
            if improved:
                best, stale = selection_key(metrics), 0
                path = directory / f"best-at-{updates:09d}.safetensors"
                save_model(model, path)
                best_reference = {"path": path.name, "sha256": sha(path)}
            else:
                stale += 1
            history.append({"epoch": epoch, "updates": updates, "validation": metrics, "best": improved})
            checkpoint(epoch + 1, 0)
            print(history[-1], flush=True)
        chosen = [row for row in history if row["best"]][-1]
        selected_path = directory / best_reference["path"]
        if sha(selected_path) != best_reference["sha256"]:
            raise ValueError("Selected validation checkpoint changed before freeze")
        temporary = directory / "best-freeze.partial"
        shutil.copyfile(selected_path, temporary)
        os.replace(temporary, directory / "best.safetensors")
        model.load_state_dict(load_file(str(directory / "best.safetensors")))
        model.freeze()
        frozen = {
            "schema": "demottt-wo-frozen-retriever-v1", "contract_sha256": sha(directory / "contract.json"),
            "checkpoint_sha256": sha(directory / "best.safetensors"),
            "parameter_count": model.parameter_count(), "optimizer_updates": updates,
            "selected_epoch": chosen["epoch"], "selected_checkpoint_received_updates": chosen["updates"] > 0,
            "history": history, "human_media_used": False, "control_success_measured": False,
        }
        write_json(directory / "frozen.json", frozen, immutable=True)
        # Held-out targets are opened only after the checkpoint has been frozen.
        finish_heldout_reports(model, directory)
        print(frozen, flush=True)


if __name__ == "__main__":
    main()
