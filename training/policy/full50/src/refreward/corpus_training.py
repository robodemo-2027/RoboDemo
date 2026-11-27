"""Real-label training with frozen archive features and independently held-out roles."""

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from safetensors.torch import load_file, save_file

from .corpus import validate_protocol, verify_condition
from .corpus_supervision import TARGET_VERSION, known_supervision
from .features import stack_features
from .frozen_bank import commit_json
from .model import RefReward
from .schema import digest, file_hash
from .training import Targets, losses, optimizer


def load_partition(path, role, protocol):
    value = json.loads(Path(path).read_text())
    if (value["role"] != role or value["protocol_sha256"] != protocol["sha256"]
            or value["schema"] != TARGET_VERSION):
        raise ValueError("partition scope/provenance mismatch")
    seen = set()
    for row in value["rows"]:
        verify_condition(row, protocol["assignments"])
        if (row["role"] != role or row["id"] in seen
                or row["plan_sha256"] != value["plan_sha256"]
                or row["protocol_sha256"] != protocol["sha256"]
                or len(set(row["annotation_hashes"])) != 3 or row["human_audited"] is not False):
            raise ValueError("row role/annotation provenance mismatch")
        if row["has_supervision"] != known_supervision(row["targets"]):
            raise ValueError("incorrect supervision mask")
        seen.add(row["id"])
    return value["rows"]


def grouped_batches(rows, *, seed, budget=8):
    if budget < 2:
        raise ValueError("candidate evaluation budget must be at least two")
    grouped = defaultdict(list)
    for row in rows:
        if row["has_supervision"]:
            grouped[row["query"]].append(row)
    rng = random.Random(seed)
    queries = sorted(grouped)
    rng.shuffle(queries)
    batch, cost = [], 0
    for q in queries:
        group = grouped[q].copy()
        rng.shuffle(group)
        for row in group:
            n = len(row["candidates"])
            if cost + n > budget:
                yield batch
                batch, cost = [], 0
            batch.append(row)
            cost += n
    if batch:
        yield batch


def target_batch(rows, device):
    number = lambda x: float("nan") if x is None else float(x)
    scalar = lambda name: torch.tensor([number(r["targets"][name]) for r in rows], device=device)
    vector = lambda name: torch.tensor([[number(v) for v in r["targets"][name]] for r in rows], device=device)
    return Targets(scalar("ordinal"), vector("gates"), vector("factors"),
                   vector("evidence"), scalar("preference"))


def batch_forward(model, archive, rows, device, *, bf16):
    query = stack_features([archive.features(r["query"]).initial() for r in rows]).to(device, torch.float32)
    candidate = stack_features([archive.features(r["candidates"][0]) for r in rows]).to(device, torch.float32)
    target = target_batch(rows, device)
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
        out = model(query, candidate)
        pair = [i for i, r in enumerate(rows) if len(r["candidates"]) == 2]
        other = out.reward.new_zeros(len(rows))
        if pair:
            oq = stack_features([archive.features(rows[i]["query"]).initial() for i in pair]).to(device, torch.float32)
            oc = stack_features([archive.features(rows[i]["candidates"][1]) for i in pair]).to(device, torch.float32)
            other = other.index_copy(0, torch.tensor(pair, device=device), model(oq, oc).reward)
        parts = losses(model, out, target, other)
    return out, other, target, parts


@torch.inference_mode()
def validation_metrics(model, archive, rows, device):
    model.eval()
    errors, preference_correct, bces = [], [], []
    total, weight = 0., 0
    for batch in grouped_batches(rows, seed=0):
        out, other, target, parts = batch_forward(model, archive, batch, device, bf16=False)
        total += float(parts["total"]) * len(batch)
        weight += len(batch)
        known = torch.isfinite(target.ordinal)
        prediction = 1 + (out.reward[:, None] > model.thresholds()).sum(-1)
        errors.extend((prediction[known] - target.ordinal[known]).abs().tolist())
        for i, row in enumerate(batch):
            y = row["targets"]["preference"]
            if y is not None:
                margin = float(out.reward[i] - other[i])
                bces.append(float(torch.nn.functional.binary_cross_entropy_with_logits(
                    torch.tensor(margin), torch.tensor(y))))
                if y != .5:
                    preference_correct.append(float((margin > 0) == (y == 1.)))
    if not weight:
        raise ValueError("no usable validation supervision")
    return {"loss": total / weight, "ordinal_mae": sum(errors) / len(errors) if errors else None,
            "non_tie_preference_accuracy": (sum(preference_correct) / len(preference_correct)
                                             if preference_correct else None),
            "preference_bce": sum(bces) / len(bces) if bces else None,
            "ordinal_count": len(errors), "non_tie_pair_count": len(preference_correct)}


def train_corpus(archive, supervision, protocol, output, *, device, seed=0,
                 epochs=20, patience=5, budget=8):
    output, supervision = Path(output), Path(supervision)
    output.mkdir(parents=True, exist_ok=True)
    validate_protocol(protocol, archive.entries, archive.index_key)
    if not 1 <= epochs <= 20 or patience < 1:
        raise ValueError("bounded epoch/patience required")
    train_path, val_path = supervision / "train.json", supervision / "validation.json"
    manifest = json.loads((supervision / "manifest.json").read_text())
    if (manifest["protocol_sha256"] != protocol["sha256"]
            or any(file_hash(supervision / (role + ".json")) != manifest["partitions"][role]["sha256"]
                   for role in ("train", "validation"))):
        raise ValueError("audited supervision export checksum mismatch")
    training = load_partition(train_path, "train", protocol)
    validation = load_partition(val_path, "validation", protocol)
    if not training or not validation:
        raise ValueError("real nonempty training and validation partitions required")
    batches_per_epoch = len(list(grouped_batches(training, seed=seed, budget=budget)))
    if not batches_per_epoch:
        raise ValueError("no real training targets")
    contract = {"schema": "refreward-real-training-v1", "archive_index": archive.index_key,
                "protocol_sha256": protocol["sha256"], "train_sha256": file_hash(train_path),
                "validation_sha256": file_hash(val_path), "seed": seed, "epochs": epochs,
                "patience": patience, "budget": budget, "dino_dim": 1280,
                "optimizer": "AdamW", "lr": 1e-4, "weight_decay": .01,
                "checkpoint_selection": "minimum validation masked loss, no gate calibration",
                "calibration_read": False, "test_read": False,
                "encoder_training": False, "latent_scene_seed_verified": False,
                "training_module_sha256": file_hash(__file__)}
    commit_json(output / "contract.json", contract)
    if (output / "training-report.json").exists():
        completed = json.loads((output / "training-report.json").read_text())
        if (completed["contract"] != contract
                or completed["checkpoint_sha256"] != file_hash(output / "best.safetensors")):
            raise ValueError("completed training artifact changed")
        return completed
    torch.manual_seed(seed)
    model = RefReward(dino_dim=1280).to(device)
    opt, schedule = optimizer(model, batches_per_epoch * epochs)
    history, best, stale, start_epoch, updates = [], math.inf, 0, 0, 0
    latest = output / "latest.json"
    if latest.exists():
        state_ref = json.loads(latest.read_text())
        state_path = output / state_ref["path"]
        if file_hash(state_path) != state_ref["sha256"]:
            raise ValueError("resume state checksum mismatch")
        state = torch.load(state_path, map_location=device, weights_only=True)
        if state["contract_sha256"] != digest(contract):
            raise ValueError("resume contract mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"].cpu())
        if str(device).startswith("cuda"):
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
        history, best, stale = state["history"], state["best"], state["stale"]
        start_epoch, updates = state["epoch"] + 1, state["updates"]
    started = time.monotonic()
    for epoch in range(start_epoch, epochs):
        if stale >= patience:
            break
        model.train().requires_grad_(True)
        loss_sum, steps = 0., 0
        for batch in grouped_batches(training, seed=seed + epoch, budget=budget):
            opt.zero_grad(set_to_none=True)
            _, _, _, parts = batch_forward(model, archive, batch, device, bf16=str(device).startswith("cuda"))
            if not torch.isfinite(parts["total"]):
                raise ValueError("nonfinite supervised loss")
            parts["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            updates += 1
            steps += 1
            loss_sum += float(parts["total"].detach())
        metrics = validation_metrics(model, archive, validation, device)
        improved = metrics["loss"] < best
        if improved:
            best, stale = metrics["loss"], 0
            temporary = output / "best.partial.safetensors"
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, temporary)
            os.replace(temporary, output / "best.safetensors")
        else:
            stale += 1
        row = {"epoch": epoch, "updates": updates, "train_loss": loss_sum / max(1, steps),
               "validation": metrics, "best": improved, "elapsed_seconds": time.monotonic() - started}
        history.append(row)
        state = {"contract_sha256": digest(contract), "epoch": epoch, "updates": updates,
                 "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": schedule.state_dict(),
                 "cpu_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else [],
                 "history": history, "best": best, "stale": stale}
        state_path = output / f"epoch-{epoch:03d}.pt"
        temp = state_path.with_suffix(".partial")
        torch.save(state, temp)
        os.replace(temp, state_path)
        ref = {"path": state_path.name, "sha256": file_hash(state_path)}
        temp_ref = output / "latest.partial"
        temp_ref.write_text(json.dumps(ref))
        os.replace(temp_ref, latest)
        print(json.dumps(row), flush=True)
    report = {"schema": "refreward-real-training-report-v1", "contract": contract,
              "checkpoint_sha256": file_hash(output / "best.safetensors"),
              "trainable_parameters": sum(p.numel() for p in model.parameters()),
              "training_conditions": len(training), "training_queries": len({r["query"] for r in training}),
              "validation_conditions": len(validation), "history": history, "optimizer_updates": updates,
              "calibrated": False, "control_success_measured": False,
              "elapsed_seconds_this_invocation": time.monotonic() - started,
              "peak_allocated_bytes": (torch.cuda.max_memory_allocated()
                                       if str(device).startswith("cuda") else None)}
    commit_json(output / "training-report.json", report)
    return report
