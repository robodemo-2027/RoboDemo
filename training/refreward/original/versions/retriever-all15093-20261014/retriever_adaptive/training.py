"""Bounded continuation of the immutable all15093 fit, not a launcher.

Main supplies the authenticated, decoded initial_state and its exact byte
reference; this module NEVER loads a checkpoint or authenticates tensor bytes.
Use the original RunArtifacts write_json/save_state/save_model interface with
its immutable, atomic snapshots and writer lock. Main owns source authentication,
resource admission, input decoding/device placement, evaluation and selection.
bindings are stable caller-verified continuation source/data SHA256s (including
feature_provenance_sha256), not per-segment state references. Original caller
bindings remain in source_parent; adaptive bindings must not change mid-chain.

Every successful call performs exactly 2000 NEW optimizer calls from the supplied
evaluation boundary. There is no global horizon, implicit latest-state lookup,
automatic restart, evaluator, or best/final model publication. A repeated segment
in the same artifact namespace is rejected, including after a failed attempt.
Main must explicitly authorize any subsequent invocation and its parent.

The original optimizer factory's 4000 argument reconstructs the historical
AdamW recipe, NOT a continuation horizon. Its scheduler is loaded for validation
and retired without a step. Original moments are retained; LR switches from
terminal cosine zero to constant 1e-5. This is not an identical old-schedule
resume. The adaptive scheduler record retains the retired scheduler verbatim.

Only immutable flat artifacts are written: segment-START-END.json, 50-step
receipts, and state/model/coverage/candidate snapshots at END. The return value
contains state/ref/candidate references. A candidate is pending evaluation and
never independently qualified or final-best. The observer gets copied metadata
after each successful update and receipt, before checkpoint publication; any
exception propagates, with no retry or success receipt for the failed operation.
Small synthetic groups are supported, but never claim all15093 coverage.
"""

from copy import deepcopy
import random
import time

import training_loop as original


TrainingError = original.TrainingError
ORIGINAL_STEPS = 4000
SEGMENT_STEPS = 2000
LEARNING_RATE = 1e-5
STATE_SCHEMA = "demottt-wo-adaptive-retriever-state-v1"
CONTRACT_SCHEMA = "demottt-wo-adaptive-retriever-contract-v1"
SCHEDULER_SCHEMA = "demottt-wo-adaptive-constant-lr-v1"
_STATE_KEYS = original._STATE_KEYS | {"source_parent", "parent_state", "segment_start_step"}
_SOURCE_KEYS = {
    "state", "completed_steps", "contract_sha256", "contract_content_sha256",
    "binding_contract", "scheduler_sha256",
}
_require = original._require


def _boundary(step):
    return (type(step) is int and step >= ORIGINAL_STEPS
            and (step - ORIGINAL_STEPS) % SEGMENT_STEPS == 0)


def _state_reference(reference, step):
    result = original._reference(reference, state=True)
    _require(result["path"].startswith(f"state-{step:09d}-"),
             "State filename/completed steps differ")
    return result


def _source_contract(kernel, groups, source, device):
    _require(type(source) is dict and set(source) == _SOURCE_KEYS,
             "Malformed original source parent provenance")
    _require(type(source["completed_steps"]) is int
             and source["completed_steps"] == ORIGINAL_STEPS,
             "Source parent must be the original step4000")
    _state_reference(source["state"], ORIGINAL_STEPS)
    _require(all(original._sha(source[key]) for key in (
        "contract_sha256", "contract_content_sha256", "scheduler_sha256")),
        "Malformed original source hashes")
    saved = source["binding_contract"]
    _require(type(saved) is dict, "Missing original binding contract")
    expected = original._contract(
        kernel, groups, saved.get("caller_bindings"), ORIGINAL_STEPS, device)
    _require(original._digest(saved) == original._digest(expected)
             == source["contract_content_sha256"],
             "Original model/data/feature/order contract changed")
    return expected


def _contract(kernel, groups, bindings, device, source, parent, start):
    _require(_boundary(start), "Segment start must be an evaluation boundary")
    parent = _state_reference(parent, start)
    source_contract = _source_contract(kernel, groups, source, device)
    contract = original._contract(kernel, groups, bindings, ORIGINAL_STEPS, device)
    _require(contract["feature_provenance_sha256"]
             == source_contract["feature_provenance_sha256"],
             "Continuation feature provenance changed")
    # Source-code bindings may change at the explicit protocol transition,
    # but a shared named data binding cannot silently change with them.
    for name, value in source_contract["caller_bindings"].items():
        if name != "source_sha256" and name in bindings:
            _require(bindings[name] == value, "Original caller data binding changed: " + name)
    if start == ORIGINAL_STEPS:
        _require(parent == source["state"], "First segment parent differs from original source")
    del contract["total_steps"], contract["schedule_steps"]
    del contract["production_scope"]["steps"]
    contract.update({
        "schema": CONTRACT_SCHEMA, "learning_rate": LEARNING_RATE,
        "schedule": "constant", "global_step_ceiling": None,
        "segment_steps": SEGMENT_STEPS, "evaluation_interval": SEGMENT_STEPS,
        "checkpoint_interval": SEGMENT_STEPS, "start_step": start,
        "end_step": start + SEGMENT_STEPS, "source_parent": deepcopy(source),
        "parent_state": parent, "checkpoint_role": "evaluation_candidate",
        "scheduler_transition": {
            "at_completed_step": ORIGINAL_STEPS,
            "from_schedule": source_contract["schedule"],
            "from_peak_learning_rate": source_contract["learning_rate"],
            "from_terminal_learning_rate": 0., "to_schedule": "constant",
            "to_learning_rate": LEARNING_RATE, "optimizer_moments_retained": True,
            "identical_old_schedule_resume": False,
        },
    })
    return contract


def _scheduler(steps, retired):
    return {
        "schema": SCHEDULER_SCHEMA, "learning_rate": LEARNING_RATE,
        "transition_step": ORIGINAL_STEPS, "completed_steps": steps,
        "continuation_steps": steps - ORIGINAL_STEPS,
        "retired_scheduler": deepcopy(retired),
    }


def _validate_payloads(state, expected_lr):
    """Reject empty/reset AdamW state; native loaders validate tensor shapes."""
    _require(isinstance(state["model"], dict) and bool(state["model"]),
             "Missing model state")
    optimizer = state["optimizer"]
    _require(type(optimizer) is dict and set(optimizer) == {"state", "param_groups"}
             and type(optimizer["state"]) is dict and bool(optimizer["state"])
             and type(optimizer["param_groups"]) is list and bool(optimizer["param_groups"]),
             "Missing complete AdamW optimizer state")
    parameter_ids = []
    for group in optimizer["param_groups"]:
        _require(type(group) is dict and type(group.get("params")) is list
                 and bool(group["params"])
                 and all(type(p) is int for p in group["params"]),
                 "Invalid AdamW parameter group")
        parameter_ids.extend(group["params"])
        _require(group.get("lr") == expected_lr and group.get("weight_decay") == .01
                 and tuple(group.get("betas", ())) == (.9, .999)
                 and group.get("eps") == 1e-8 and group.get("amsgrad") is False,
                 "AdamW recipe or parent learning rate changed")
    _require(len(set(parameter_ids)) == len(parameter_ids)
             and all(type(p) is int for p in optimizer["state"])
             and set(optimizer["state"]).issubset(parameter_ids),
             "AdamW state parameter identities changed")
    for moments in optimizer["state"].values():
        _require(type(moments) is dict and {"step", "exp_avg", "exp_avg_sq"} <= set(moments)
                 and moments["exp_avg"] is not None and moments["exp_avg_sq"] is not None,
                 "Missing retained AdamW moments")
        _require(type(moments["step"]) is not bool, "Invalid AdamW moment step")
        step = original._finite_scalar(moments["step"], "Invalid AdamW moment step")
        _require(0 < step <= state["completed_steps"] and step.is_integer(),
                 "AdamW moment step outside completed updates")
    _require(state["cpu_rng"] is not None and type(state["python_rng"]) is tuple,
             "Missing RNG state")
    random.Random(original.SEED).setstate(state["python_rng"])


def _initial(kernel, groups, bindings, device, state, reference, start):
    _require(type(state) is dict and _boundary(start),
             "Require complete initial state and an evaluation-boundary start_step")
    reference = _state_reference(reference, start)
    _require(type(state.get("completed_steps")) is int and state["completed_steps"] == start,
             "initial_state completed_steps differs from start_step")
    if state.get("schema") == "demottt-wo-all15093-state-v1":
        _require(set(state) == original._STATE_KEYS and start == ORIGINAL_STEPS,
                 "Only the complete original step4000 state can be imported")
        _require(type(state["scheduler"]) is dict and bool(state["scheduler"]),
                 "Missing original scheduler state")
        source = {
            "state": reference, "completed_steps": ORIGINAL_STEPS,
            "contract_sha256": state["contract_sha256"],
            "contract_content_sha256": state["contract_content_sha256"],
            "binding_contract": deepcopy(state["binding_contract"]),
            "scheduler_sha256": original._digest(state["scheduler"]),
        }
        source_contract = _source_contract(kernel, groups, source, device)
        counters = original._validate_state(
            state, reference, source_contract, source["contract_sha256"],
            source["contract_content_sha256"], groups)
        retired = state["scheduler"]
        _validate_payloads(state, 0.)
    else:
        _require(set(state) == _STATE_KEYS and state.get("schema") == STATE_SCHEMA
                 and start > ORIGINAL_STEPS, "Malformed adaptive resume state")
        previous_start = state["segment_start_step"]
        _require(_boundary(previous_start) and start == previous_start + SEGMENT_STEPS,
                 "Adaptive state is not a completed 2000-update segment")
        source = state["source_parent"]
        expected = _contract(
            kernel, groups, bindings, device, source, state["parent_state"], previous_start)
        _require(original._sha(state["contract_sha256"])
                 and state["contract_content_sha256"] == original._digest(expected)
                 and original._digest(state["binding_contract"]) == original._digest(expected),
                 "Adaptive binding contract changed")
        p, pos, order, queries, conditions = original._accounting(groups, start)
        _require(type(state["pass_index"]) is int and state["pass_index"] == p
                 and type(state["position"]) is int and state["position"] == pos
                 and type(state["order"]) is list and all(type(q) is int for q in state["order"])
                 and state["order"] == order and state["order_policy"] == original.ORDER_POLICY,
                 "Adaptive pass/position/order changed")
        for key, expected_counts in (
                ("query_completion_counts", queries), ("condition_visit_counts", conditions)):
            counts = state[key]
            _require(type(counts) is dict and counts == expected_counts
                     and all(type(v) is int for v in counts.values()),
                     "Adaptive visit accounting changed")
        original._validate_metrics(state["metrics"])
        _require((state["cuda_rng"] is None) == (device == "cpu"), "Adaptive RNG device changed")
        schedule = state["scheduler"]
        _require(type(schedule) is dict
                 and type(schedule.get("retired_scheduler")) is dict,
                 "Malformed adaptive scheduler")
        retired = schedule["retired_scheduler"]
        _require(original._digest(schedule) == original._digest(_scheduler(start, retired))
                 and original._digest(retired) == source["scheduler_sha256"],
                 "Adaptive constant scheduler or retired source changed")
        _validate_payloads(state, LEARNING_RATE)
        counters = start, p, pos, order, queries, conditions, dict(state["metrics"])
    contract = _contract(kernel, groups, bindings, device, source, reference, start)
    return contract, counters, deepcopy(retired)


def train_segment(kernel, groups, *, torch, artifacts, initial_state,
                  initial_state_ref, bindings, start_step, device="cuda:0", observe=None):
    """Perform exactly 2000 new updates; return immutable unqualified candidate refs."""
    _require(observe is None or callable(observe), "observe must be callable or None")
    contract, counters, retired = _initial(
        kernel, groups, bindings, device, initial_state, initial_state_ref, start_step)
    steps, pass_index, position, order, queries, conditions, metrics = counters
    parent = dict(contract["parent_state"])
    end_step = start_step + SEGMENT_STEPS
    contract_name = f"segment-{start_step:09d}-{end_step:09d}.json"
    _require(original._optional_json(artifacts, contract_name) is original._MISSING,
             "Segment already attempted; no automatic restart or overwrite")
    raw_sha = original._write(artifacts, contract_name, contract, immutable=True)["sha256"]
    content_sha = original._digest(contract)

    random.seed(original.SEED)
    torch.manual_seed(original.SEED)
    model = kernel.model_type(balanced=True, joint_prior=True, dino_dim=1280).to(device)
    opt, old_schedule = kernel.optimizer(model, ORIGINAL_STEPS)
    model.load_state_dict(initial_state["model"])
    opt.load_state_dict(initial_state["optimizer"])
    old_schedule.load_state_dict(retired)
    expected_lr = 0. if start_step == ORIGINAL_STEPS else LEARNING_RATE
    _require(all(lr == expected_lr for lr in original._learning_rates(opt)),
             "Loaded parent learning rate changed")
    # Only LR changes. Do not reset moments, per-parameter steps or other groups.
    for group in opt.param_groups:
        group["lr"] = LEARNING_RATE
    del old_schedule
    torch.set_rng_state(initial_state["cpu_rng"].cpu())
    if device != "cpu":
        torch.cuda.set_rng_state(initial_state["cuda_rng"].cpu(), device=device)
    random.setstate(initial_state["python_rng"])
    initial_state = None
    parameters = list(model.parameters())
    _require(bool(parameters), "Model has no parameters")
    model.train()
    attempt = time.time_ns()
    started = time.monotonic()

    while steps < end_step:
        if position == len(order):
            pass_index += 1
            position, order = 0, original._order(groups, pass_index)
        query = order[position]
        group = groups[query]
        position += 1
        if not group["usable"]:
            continue
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16):
            output, parts = kernel.forward_group(model, group, device)
        loss = original._finite_scalar(parts["total"], "Nonfinite retriever loss")
        parts["total"].backward()
        del output, parts
        norm, maximum = original._gradient_norms(parameters, torch)
        clip_norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        original._finite_scalar(clip_norm, "Nonfinite clipping norm")
        clipped, _ = original._gradient_norms(parameters, torch)
        _require(clipped <= 1.00001, "Clipping failed to bound gradient norm")
        rates_used = original._learning_rates(opt)
        _require(all(lr == LEARNING_RATE for lr in rates_used), "Constant learning rate changed")
        opt.step()
        steps += 1
        queries[str(query)] += 1
        for cid in group["retained_condition_ids"]:
            conditions[cid] += 1
        rates_next = original._learning_rates(opt)
        _require(rates_next == rates_used, "Optimizer changed the constant learning rate")
        metrics = original._update_metrics(metrics, steps, loss, norm, maximum, clipped)
        original._validate_metrics(metrics)
        snapshot = {
            "attempt_id": attempt, "resume_state": parent, "completed_steps": steps,
            "start_step": start_step, "end_step": end_step,
            "new_optimizer_steps": steps - start_step,
            "contract_sha256": raw_sha, "contract_content_sha256": content_sha,
            "query": query, "original_role": group["original_role"],
            "optimization_role": "train_all15093", "schedule": "constant",
            "learning_rates_used": rates_used, "learning_rates_next": rates_next,
            "precision": "bfloat16", "grad_scaler": False,
            "pass_index": pass_index, "position": position,
            "query_completed_steps": queries[str(query)], **metrics,
            "elapsed_seconds": time.monotonic() - started,
        }
        if steps % original.LOG_INTERVAL == 0:
            original._write(
                artifacts, f"step-{steps:09d}-{attempt}.json", snapshot, immutable=True)
        if observe is not None:
            observe(deepcopy(snapshot))

    _require((pass_index, position, order, queries, conditions) == original._accounting(groups, steps),
             "Final completion accounting differs")
    parameter_count = model.parameter_count()
    _require(type(parameter_count) is int and parameter_count > 0, "Invalid parameter count")
    name = f"state-{steps:09d}-{attempt}.pt"
    state_ref = original._reference(artifacts.save_state(name, {
        "schema": STATE_SCHEMA, "contract_sha256": raw_sha,
        "contract_content_sha256": content_sha, "binding_contract": deepcopy(contract),
        "source_parent": deepcopy(contract["source_parent"]), "parent_state": dict(parent),
        "segment_start_step": start_step, "completed_steps": steps,
        "pass_index": pass_index, "position": position, "order": order.copy(),
        "order_policy": original.ORDER_POLICY, "query_completion_counts": dict(queries),
        "condition_visit_counts": dict(conditions), "metrics": dict(metrics),
        "model": model.state_dict(), "optimizer": opt.state_dict(),
        "scheduler": _scheduler(steps, retired), "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device=device) if device != "cpu" else None,
        "python_rng": random.getstate(),
    }), name=name, state=True)
    model.freeze()
    name = f"model-{steps:09d}-{attempt}.safetensors"
    model_ref = original._reference(artifacts.save_model(name, model), name=name)
    coverage = original._coverage(groups, queries, conditions)
    coverage_ref = original._write(
        artifacts, f"coverage-{steps:09d}-{attempt}.json",
        original._coverage_record(groups, steps, queries, conditions, content_sha), immutable=True)
    result = {
        "schema": "demottt-wo-adaptive-retriever-candidate-v1",
        "ref": model_ref, "state": state_ref, "steps": steps, "completed_steps": steps,
        "start_step": start_step, "end_step": end_step, "new_optimizer_steps": steps - start_step,
        "contract_sha256": raw_sha, "contract_content_sha256": content_sha,
        "source_parent": deepcopy(contract["source_parent"]), "parent_state": parent,
        "parameter_count": parameter_count, "coverage": coverage, "coverage_ref": coverage_ref,
        "checkpoint_role": "evaluation_candidate", "evaluation_required": True,
        "retrieval_quality_qualified": False, "independently_qualified": False, "final_best": False,
        "human_media_used": False, "control_success_measured": False, **metrics,
    }
    candidate_ref = original._write(
        artifacts, f"candidate-{steps:09d}-{attempt}.json", result, immutable=True)
    return {**result, "candidate": candidate_ref}
