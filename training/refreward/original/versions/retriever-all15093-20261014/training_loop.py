"""Fixed-budget, dependency-injected retriever fit; not a launcher or audit.

Main supplies the authenticated frozen kernel and ordered, audited groups.
The kernel owns feature loading/frozen encoders and unchanged masked losses.
This module never imports Torch, a native model, a loader, or an evaluator.
Production uses 350 queries, 15093 retained conditions, seven missing conditions,
and total_steps=4000. Smaller synthetic scopes/budgets are allowed, but cannot
produce coverage["all15093_visited"] == True.

Artifacts implement read_json (FileNotFoundError when absent), write_json with
immutable=False, save_model/load_model and save_state/load_state, as in the old
RunArtifacts. All writes return exactly {"path": basename, "sha256": hex}.
Callbacks must atomically persist independent snapshots, enforce immutable
writes, authenticate referenced bytes before decoding, and load state with
weights_only=True onto the requested device. Main owns locks, resource checks,
failure receipts, input authentication, and the no-network guard.

observe(snapshot) runs after each successful optimizer AND scheduler call,
after counters and any 50-step receipt, but before checkpoint/final publication.
It receives copied JSON metadata, not live tensors, including learning_rates_used
(param_groups before opt.step), learning_rates_next (after scheduler.step),
precision="bfloat16" and grad_scaler=False. Main may print this snapshot directly.
Raising aborts
immediately; there are no retries, skipped optimizer steps, or abort snapshots.
Resume therefore replays from the last published 5000-step/final checkpoint.
Attempt IDs distinguish receipts from abandoned/replayed trajectories.

Unknown-only queries remain in every shuffled order and coverage denominator,
but never update or receive condition-visit credit. A condition visit means its
containing full query completed an optimizer call, NOT that an unknown label
became known or contributed a nonzero loss term. The audited kernel retains
pointwise unknown masks and omits unknown pairs without invented targets.
Final weights always come from exactly total_steps, never metric selection.
Main must check all15093_visited before claiming the full production scope.

Only latest.json and status.json are mutable pointers. Immutable contracts,
step receipts, snapshots, coverage.json, final.safetensors and frozen.json are
preserved. Existing frozen results are authenticated and loaded, not retrained.
"""

from copy import deepcopy
import hashlib
import json
import math
import random
import re
import time


SEED = 0
CHECKPOINT_INTERVAL = 5000
LOG_INTERVAL = 50
ORDER_POLICY = "insertion-order query IDs; random.Random(seed + pass).shuffle"
NUMERICAL_SHA256 = {
    "trainer": "856f36731afb75a4fc8b1a6448cab214ee8371613e0f4173221d7c5ac2ce6e05",
    "supervision": "35717de14d995b657392c2edb56887ed79a4259b4f8d21bd624a73cd2f42da17",
}
_METRICS = {
    "loss", "loss_mean", "loss_min", "loss_max", "gradient_l2",
    "gradient_max_abs", "clipped_gradient_l2", "max_gradient_l2",
    "max_gradient_max_abs", "max_clipped_gradient_l2",
}
_STATE_KEYS = {
    "schema", "contract_sha256", "contract_content_sha256", "binding_contract",
    "completed_steps", "pass_index", "position", "order", "order_policy",
    "query_completion_counts", "condition_visit_counts", "metrics",
    "model", "optimizer", "scheduler", "cpu_rng", "cuda_rng", "python_rng",
}
_MISSING = object()


class TrainingError(ValueError):
    """Invalid input, numerics, provenance, or completion accounting."""


def _require(ok, message):
    if not ok:
        raise TrainingError(message)


def _digest(value):
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as error:
        raise TrainingError("Contract data must be finite JSON") from error
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _reference(ref, *, name=None, state=False):
    _require(type(ref) is dict and set(ref) == {"path", "sha256"},
             "Malformed artifact reference")
    path = ref["path"]
    _require(type(path) is str and _sha(ref["sha256"]),
             "Invalid artifact path/checksum")
    if state:
        _require(re.fullmatch(r"state-[0-9]{9,}-[0-9]+\.pt", path) is not None,
                 "Invalid resume state basename")
    else:
        _require(name is not None and path == name, "Artifact receipt filename changed")
    _require(name is None or path == name, "Artifact receipt filename changed")
    return dict(ref)


def _optional_json(artifacts, name):
    try:
        return artifacts.read_json(name)
    except FileNotFoundError:
        return _MISSING


def _write(artifacts, name, value, *, immutable=False):
    return _reference(artifacts.write_json(name, value, immutable=immutable), name=name)


def _prepare(groups):
    _require(type(groups) is dict and bool(groups), "Require nonempty ordered query groups")
    retained, missing = set(), set()
    for query, group in groups.items():
        _require(type(query) is int and 0 <= query < 10000 and type(group) is dict
                 and type(group.get("query")) is int and group["query"] == query,
                 "Invalid query identity")
        _require(group.get("original_role") in ("train", "validation", "calibration", "test")
                 and group.get("optimization_role") == "train_all15093",
                 "Original/optimization role contract changed")
        candidates = group.get("candidates")
        width = 12 if group["original_role"] in ("train", "validation") else 100
        _require(type(candidates) is list and len(candidates) == width
                 and all(type(c) is int and 0 <= c < 10000 and c != query for c in candidates)
                 and len(set(candidates)) == width, "Full 12/100 candidate pool required")
        _require(type(group.get("pointwise")) is dict
                 and set(group["pointwise"]) == set(candidates)
                 and type(group.get("pairs")) is list and len(group["pairs"]) <= 6,
                 "Candidate slots or pair supervision changed")
        for pair in group["pairs"]:
            _require(type(pair) in (list, tuple) and len(pair) == 3
                     and all(type(i) is int and 0 <= i < width for i in pair[:2])
                     and pair[0] != pair[1] and type(pair[2]) in (int, float)
                     and pair[2] in (0, .5, 1), "Invalid known pair target")
        for field, seen in (("retained_condition_ids", retained),
                            ("missing_condition_ids", missing)):
            ids = group.get(field)
            _require(type(ids) is list and all(type(cid) is str and bool(cid) for cid in ids)
                     and len(set(ids)) == len(ids) and not seen.intersection(ids),
                     "Condition IDs must be unique and explicit")
            seen.update(ids)
        _require(len(group["retained_condition_ids"]) + len(group["missing_condition_ids"])
                 == width + 6, "Condition accounting must retain every candidate and six pairs")
        # Target validity/authenticity is the caller's audit, not repeated here.
        usable = bool(group["pairs"]) or any(
            target["ordinal"] is not None
            or any(v is not None for v in target["gates"] + target["factors"])
            or any(v is not None and v > 0 for v in target["evidence"])
            for target in group["pointwise"].values()
        )
        _require(type(group.get("usable")) is bool and group["usable"] == usable,
                 "Usable flag disagrees with masked supervision")
        _require(not usable or bool(group["retained_condition_ids"]),
                 "Usable supervision has no retained conditions")
    _require(not retained.intersection(missing), "Missing conditions cannot count as retained")
    _require(any(g["usable"] for g in groups.values()), "No usable query groups")
    return _digest(list(groups.items()))


def _contract(kernel, groups, bindings, total_steps, device):
    _require(type(total_steps) is int and total_steps > 0, "total_steps must be a positive integer")
    _require(type(device) is str and re.fullmatch(r"cpu|cuda:[0-9]+", device) is not None,
             "device must be cpu or an explicit CUDA index")
    group_sha = _prepare(groups)
    _require(kernel.source_sha256 == NUMERICAL_SHA256, "Frozen numerical source changed")
    _require(type(bindings) is dict and bool(bindings) and all(
        type(key) is str and bool(key.strip()) and _sha(value) for key, value in bindings.items()
    ), "bindings must contain caller-verified named SHA256s")
    _require("feature_provenance_sha256" in bindings, "Missing feature_provenance_sha256")
    return {
        "schema": "demottt-wo-all15093-contract-v1",
        "architecture": {"balanced": True, "joint_prior": True, "dino_dim": 1280},
        "seed": SEED, "device": device, "total_steps": total_steps,
        "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": .01,
        "schedule": "frozen 5-percent warmup then cosine", "schedule_steps": total_steps,
        "gradient_clip": 1., "forward_autocast": "bfloat16", "encoders_frozen": True,
        "batch": "one query; original full 12/100 candidates",
        "optimization_role": "train_all15093", "order_policy": ORDER_POLICY,
        "unknown_only_policy": "retain query/order; zero optimizer calls and visit credit",
        "condition_visit_policy": "containing full query completed optimizer call; not known label",
        "validation": False, "selection": False, "early_stopping": False,
        "initial_checkpoint_eligible": False,
        "checkpoint_interval": CHECKPOINT_INTERVAL, "log_interval": LOG_INTERVAL,
        "source_sha256": dict(kernel.source_sha256), "caller_bindings": dict(bindings),
        "feature_provenance_sha256": bindings["feature_provenance_sha256"],
        "groups_sha256": group_sha, "query_count": len(groups),
        "usable_query_count": sum(g["usable"] for g in groups.values()),
        "retained_condition_count": sum(len(g["retained_condition_ids"]) for g in groups.values()),
        "missing_condition_count": sum(len(g["missing_condition_ids"]) for g in groups.values()),
        "production_scope": {"queries": 350, "retained": 15093, "missing": 7, "steps": 4000},
    }


def _order(groups, pass_index):
    order = list(groups)
    random.Random(SEED + pass_index).shuffle(order)
    return order


def _accounting(groups, steps):
    """Reconstruct exact next position/counts without trusting saved counters."""
    usable = sum(group["usable"] for group in groups.values())
    pass_index = (steps - 1) // usable if steps else 0
    remainder = (steps - 1) % usable + 1 if steps else 0
    order, position = _order(groups, pass_index), 0
    while remainder:
        remainder -= groups[order[position]]["usable"]
        position += 1
    visited = set(order[:position])
    queries = {
        str(q): pass_index + int(q in visited) if g["usable"] else 0
        for q, g in groups.items()
    }
    conditions = {cid: queries[str(q)] for q, g in groups.items()
                  for cid in g["retained_condition_ids"]}
    return pass_index, position, order, queries, conditions


def _coverage(groups, queries, conditions):
    retained = len(conditions)
    visited = sum(value > 0 for value in conditions.values())
    missing = sum(len(g["missing_condition_ids"]) for g in groups.values())
    all_visited = visited == retained and retained > 0
    return {
        "query_count": len(groups), "usable_query_count": sum(g["usable"] for g in groups.values()),
        "unknown_only_query_count": sum(not g["usable"] for g in groups.values()),
        "updated_query_count": sum(value > 0 for value in queries.values()),
        "retained_condition_count": retained, "missing_condition_count": missing,
        "visited_retained_conditions": visited, "unvisited_retained_conditions": retained - visited,
        "completed_condition_visits": sum(conditions.values()),
        "all_retained_visited": all_visited,
        "all15093_visited": len(groups) == 350 and retained == 15093 and missing == 7 and all_visited,
        "missing_counted_as_visited": 0,
    }


def _coverage_record(groups, steps, queries, conditions, content_sha):
    return {
        "schema": "demottt-wo-all15093-coverage-v1", "contract_content_sha256": content_sha,
        "completed_steps": steps, **_coverage(groups, queries, conditions),
        "query_completion_counts": queries, "condition_visit_counts": conditions,
        "unknown_only_query_ids": [q for q, g in groups.items() if not g["usable"]],
        "missing_condition_ids": [cid for g in groups.values() for cid in g["missing_condition_ids"]],
        "visit_is_known_label_or_success": False,
    }


def _finite_scalar(value, message):
    result = float(value.detach()) if hasattr(value, "detach") else float(value)
    _require(math.isfinite(result), message)
    return result


def _learning_rates(optimizer):
    rates = [_finite_scalar(group["lr"], "Nonfinite optimizer learning rate")
             for group in optimizer.param_groups]
    _require(bool(rates) and all(rate >= 0 for rate in rates), "Invalid optimizer learning rates")
    return rates


def _gradient_norms(parameters, torch):
    total, maximum, count = 0., 0., 0
    for parameter in parameters:
        gradient = parameter.grad
        if gradient is None:
            continue
        value = gradient.detach()
        _require(not value.is_sparse, "Sparse gradients are outside the frozen model contract")
        _require(bool(torch.isfinite(value).all()), "Nonfinite gradient element before optimizer")
        if value.numel() == 0:
            continue
        count += 1
        scale = _finite_scalar(value.abs().max(), "Nonfinite gradient maximum")
        maximum = max(maximum, scale)
        if scale:
            # Scale before reduction: neither fp32 squares nor large fp64 squares overflow.
            norm = _finite_scalar(torch.linalg.vector_norm(value.double() / scale),
                                  "Nonfinite scaled gradient norm") * scale
            total = math.hypot(total, norm)
    _require(count > 0, "No gradients; refusing an empty optimizer update")
    _require(math.isfinite(total), "Nonfinite stable gradient norm")
    return total, maximum


def _update_metrics(metrics, steps, loss, norm, maximum, clipped):
    previous_mean = metrics.get("loss_mean", 0.)
    return {
        "loss": loss, "loss_mean": previous_mean * ((steps - 1) / steps) + loss / steps,
        "loss_min": min(metrics.get("loss_min", loss), loss),
        "loss_max": max(metrics.get("loss_max", loss), loss),
        "gradient_l2": norm, "gradient_max_abs": maximum, "clipped_gradient_l2": clipped,
        "max_gradient_l2": max(metrics.get("max_gradient_l2", 0.), norm),
        "max_gradient_max_abs": max(metrics.get("max_gradient_max_abs", 0.), maximum),
        "max_clipped_gradient_l2": max(metrics.get("max_clipped_gradient_l2", 0.), clipped),
    }


def _validate_metrics(metrics):
    _require(type(metrics) is dict and set(metrics) == _METRICS and all(
        type(value) in (int, float) and math.isfinite(value) for value in metrics.values()
    ), "Invalid finite loss/norm metrics")
    low, high, mean = (metrics[key] for key in ("loss_min", "loss_max", "loss_mean"))
    _require(low <= metrics["loss"] <= high
             and (low <= mean or math.isclose(low, mean, rel_tol=1e-12, abs_tol=1e-12))
             and (mean <= high or math.isclose(high, mean, rel_tol=1e-12, abs_tol=1e-12)),
             "Loss statistics disagree")
    for name in ("gradient_l2", "gradient_max_abs", "clipped_gradient_l2"):
        _require(0 <= metrics[name] <= metrics["max_" + name], "Norm statistics disagree")
    _require(metrics["max_clipped_gradient_l2"] <= 1.00001, "Clipped norm exceeds limit")


def _validate_state(state, reference, contract, raw_sha, content_sha, groups):
    _require(type(state) is dict and set(state) == _STATE_KEYS
             and state["schema"] == "demottt-wo-all15093-state-v1",
             "Malformed resume state")
    _require(state["contract_sha256"] == raw_sha
             and state["contract_content_sha256"] == content_sha
             and _digest(state["binding_contract"]) == content_sha,
             "Resume binding contract changed")
    steps = state["completed_steps"]
    _require(type(steps) is int and 0 < steps <= contract["total_steps"]
             and (steps % CHECKPOINT_INTERVAL == 0 or steps == contract["total_steps"]),
             "Resume completed steps are not a checkpoint boundary")
    _require(reference["path"].startswith(f"state-{steps:09d}-"),
             "Resume filename/completed steps differ")
    p, pos, order, queries, conditions = _accounting(groups, steps)
    _require(type(state["pass_index"]) is int and state["pass_index"] == p
             and type(state["position"]) is int and state["position"] == pos
             and type(state["order"]) is list and all(type(q) is int for q in state["order"])
             and state["order"] == order and state["order_policy"] == ORDER_POLICY,
             "Resume pass/position/order changed")
    for key, expected in (("query_completion_counts", queries), ("condition_visit_counts", conditions)):
        counts = state[key]
        _require(type(counts) is dict and counts == expected
                 and all(type(v) is int for v in counts.values()), "Resume visit accounting changed")
    _validate_metrics(state["metrics"])
    _require((state["cuda_rng"] is None) == (contract["device"] == "cpu"), "Resume RNG device changed")
    return steps, p, pos, order, queries, conditions, dict(state["metrics"])


def fit(kernel, groups, *, torch, artifacts, bindings, total_steps=4000,
        device="cuda:0", observe=None):
    """Train exactly the bound budget, or propagate the original failure."""
    _require(observe is None or callable(observe), "observe must be callable or None")
    contract = _contract(kernel, groups, bindings, total_steps, device)
    content_sha = _digest(contract)
    existing = _optional_json(artifacts, "contract.json")
    _require(existing is _MISSING or _digest(existing) == content_sha, "Existing training contract changed")
    raw_sha = _write(artifacts, "contract.json", contract, immutable=True)["sha256"]
    latest = _optional_json(artifacts, "latest.json")
    frozen = _optional_json(artifacts, "frozen.json")
    if frozen is not _MISSING:
        _require(type(frozen) is dict and frozen.get("schema") == "demottt-wo-all15093-frozen-v1"
                 and frozen.get("contract_sha256") == raw_sha
                 and frozen.get("contract_content_sha256") == content_sha
                 and type(frozen.get("completed_steps")) is int
                 and frozen.get("completed_steps") == total_steps
                 and frozen.get("human_media_used") is False
                 and frozen.get("control_success_measured") is False,
                 "Frozen result contract changed")
        _require(latest == frozen.get("state"), "Frozen/latest state references disagree")
    state_ref = _reference(latest, state=True) if latest is not _MISSING else None
    state = artifacts.load_state(state_ref) if state_ref is not None else None
    if state_ref is not None:
        steps, pass_index, position, order, queries, conditions, metrics = _validate_state(
            state, state_ref, contract, raw_sha, content_sha, groups)
    else:
        steps = 0
        pass_index, position, order, queries, conditions = _accounting(groups, 0)
        metrics = {}
    _require(frozen is _MISSING or steps == total_steps, "Frozen result has incomplete state")

    random.seed(SEED)
    torch.manual_seed(SEED)
    model = kernel.model_type(balanced=True, joint_prior=True, dino_dim=1280).to(device)
    if frozen is not _MISSING:
        reference = _reference(frozen.get("ref"), name="final.safetensors")
        coverage = _coverage(groups, queries, conditions)
        _require(_digest(frozen.get("coverage")) == _digest(coverage)
                 and _digest(frozen.get("metrics")) == _digest(metrics),
                 "Frozen coverage/metrics changed")
        _require(_digest(artifacts.read_json("coverage.json")) == _digest(
            _coverage_record(groups, steps, queries, conditions, content_sha)),
            "Frozen per-query/condition coverage changed")
        artifacts.load_model(reference, model)
        model.freeze()
        _require(type(frozen.get("parameter_count")) is int
                 and frozen["parameter_count"] == model.parameter_count() > 0,
                 "Frozen parameter count changed")
        return {"ref": reference, "steps": steps, "parameter_count": frozen["parameter_count"],
                "coverage": coverage, **metrics}

    opt, schedule = kernel.optimizer(model, total_steps)
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"].cpu())
        if device != "cpu":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device=device)
        random.setstate(state["python_rng"])
    # Do not retain a duplicate loaded model/optimizer snapshot throughout fit.
    state = None
    parameters = list(model.parameters())
    _require(bool(parameters), "Model has no parameters")
    model.train()
    attempt = time.time_ns()
    started = time.monotonic()

    def checkpoint():
        name = f"state-{steps:09d}-{time.time_ns()}.pt"
        saved = _reference(artifacts.save_state(name, {
            "schema": "demottt-wo-all15093-state-v1",
            "contract_sha256": raw_sha, "contract_content_sha256": content_sha,
            "binding_contract": deepcopy(contract), "completed_steps": steps,
            "pass_index": pass_index, "position": position, "order": order.copy(),
            "order_policy": ORDER_POLICY, "query_completion_counts": dict(queries),
            "condition_visit_counts": dict(conditions), "metrics": dict(metrics),
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scheduler": schedule.state_dict(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device=device) if device != "cpu" else None,
            "python_rng": random.getstate(),
        }), name=name, state=True)
        _write(artifacts, "latest.json", saved)
        return saved

    while steps < total_steps:
        if position == len(order):
            pass_index += 1
            position, order = 0, _order(groups, pass_index)
        query = order[position]
        group = groups[query]
        position += 1
        if not group["usable"]:
            continue
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16):
            output, parts = kernel.forward_group(model, group, device)
        loss = _finite_scalar(parts["total"], "Nonfinite retriever loss")
        parts["total"].backward()
        # Drop the graph before norm checks, observer sampling and serialization.
        del output, parts
        norm, maximum = _gradient_norms(parameters, torch)
        clip_norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        _finite_scalar(clip_norm, "Nonfinite clipping norm")
        clipped, _ = _gradient_norms(parameters, torch)
        _require(clipped <= 1.00001, "Clipping failed to bound gradient norm")
        learning_rates_used = _learning_rates(opt)
        opt.step()
        steps += 1
        queries[str(query)] += 1
        for cid in group["retained_condition_ids"]:
            conditions[cid] += 1
        schedule.step()
        learning_rates_next = _learning_rates(opt)
        metrics = _update_metrics(metrics, steps, loss, norm, maximum, clipped)
        _validate_metrics(metrics)
        snapshot = {
            "attempt_id": attempt, "resume_state": state_ref, "completed_steps": steps,
            "contract_sha256": raw_sha, "contract_content_sha256": content_sha,
            "query": query, "original_role": group["original_role"],
            "optimization_role": "train_all15093",
            "learning_rates_used": learning_rates_used, "learning_rates_next": learning_rates_next,
            "precision": "bfloat16", "grad_scaler": False,
            "pass_index": pass_index, "position": position,
            "query_completed_steps": queries[str(query)], **metrics,
            "elapsed_seconds": time.monotonic() - started,
        }
        if steps % LOG_INTERVAL == 0 or steps == total_steps:
            receipt = _write(artifacts, f"step-{steps:09d}-{attempt}.json", snapshot, immutable=True)
            _write(artifacts, "status.json", {**snapshot, "receipt": receipt})
        if observe is not None:
            observe(deepcopy(snapshot))
        if steps % CHECKPOINT_INTERVAL == 0 or steps == total_steps:
            state_ref = checkpoint()

    coverage = _coverage(groups, queries, conditions)
    _require((pass_index, position, order, queries, conditions) == _accounting(groups, steps),
             "Final completion accounting differs")
    _write(artifacts, "coverage.json",
           _coverage_record(groups, steps, queries, conditions, content_sha), immutable=True)
    model.freeze()
    reference = _reference(artifacts.save_model("final.safetensors", model), name="final.safetensors")
    parameter_count = model.parameter_count()
    _require(type(parameter_count) is int and parameter_count > 0, "Invalid parameter count")
    _write(artifacts, "frozen.json", {
        "schema": "demottt-wo-all15093-frozen-v1",
        "contract_sha256": raw_sha, "contract_content_sha256": content_sha,
        "completed_steps": steps, "ref": reference, "state": state_ref,
        "parameter_count": parameter_count, "coverage": coverage, "metrics": metrics,
        "human_media_used": False, "control_success_measured": False,
    }, immutable=True)
    return {"ref": reference, "steps": steps, "parameter_count": parameter_count,
            "coverage": coverage, **metrics}
