"""CPU-only package tests; synthetic tensors do not represent experiment results."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "training/refreward"))
from common import MODELS, configure
from data import load_groups
from kernel import build_kernel, setup


def test_annotation_groups():
    groups = load_groups()
    assert len(groups) == 350
    assert sum(len(g["retained_condition_ids"]) for g in groups.values()) == 15093
    assert sum(len(g["missing_condition_ids"]) for g in groups.values()) == 7
    assert all(q not in g["candidates"] for q, g in groups.items())
    assert all(g["usable"] for g in groups.values())
    for group in groups.values():
        width = 12 if group["original_role"] in ("train", "validation") else 100
        assert len(group["candidates"]) == width
        assert set(group["pointwise"]) == set(group["candidates"])


def test_original_group_numerical_equivalence():
    path = ROOT / "validation/source-groups.json.gz"
    if not path.exists():
        pytest.skip("Historical comparison fixture is kept in the local archive")
    with gzip.open(path, "rt") as stream:
        original = json.load(stream)
    reconstructed = load_groups()
    assert list(reconstructed) == [g["query"] for g in original]
    for source in original:
        group = reconstructed[source["query"]]
        assert group["candidates"] == source["candidates"]
        assert group["original_role"] == source["original_role"]
        assert group["usable"] == source["usable"]
        assert group["pairs"] == [tuple(p) for p in source["pairs"]]
        assert group["pointwise"] == {int(k): v for k, v in source["pointwise"].items()}
        for field in ("retained_condition_ids", "missing_condition_ids"):
            assert len(group[field]) == len(source[field])


def test_real_reference_map_scope():
    rows = [json.loads(line) for line in
            (ROOT / "resources/refreward/data/episodes.jsonl").read_text().splitlines()]
    by_uid = {r["uid"]: r for r in rows}
    mapping = json.loads((ROOT / "configs/robot_training_reference_map.json").read_text())
    assert len(mapping["records"]) == 10000
    for selection in mapping["records"]:
        query = by_uid[selection["query_uid"]]
        reference = by_uid[selection["reference_uid"]]
        assert query["task"] == reference["task"]
        assert query["id"] != reference["id"]
        assert query["replay_group"] != reference["replay_group"]


@pytest.mark.parametrize("model", MODELS)
def test_all_evaluation_plans(model):
    plan = json.loads((ROOT / "configs" / f"{model}_trials.json").read_text())
    rows = plan if isinstance(plan, list) else plan["trials"]
    assert len(rows) == (2000 if model == "full50" else 400)


def test_refreward_cpu_forward_backward():
    import torch
    setup()
    from refreward.features import InitialFeatures, CandidateFeatures
    torch.set_num_threads(2)
    torch.manual_seed(17)
    initial = {
        "g": torch.randn(1, 2048), "z": torch.randn(1, 2048),
        "T": torch.randn(1, 32, 2048), "F": torch.randn(1, 256, 1280),
        "C": torch.rand(1, 256, 24), "P": torch.rand(1, 256, 4),
        "text_mask": torch.ones(1, 32, dtype=torch.bool),
        "spatial_mask": torch.ones(1, 256, dtype=torch.bool),
        "global_mask": torch.ones(1, 2, dtype=torch.bool),
        "text_position": torch.linspace(0, 1, 32).reshape(1, 32),
    }
    query = InitialFeatures(**initial).validate()
    candidate = CandidateFeatures(
        **initial, U=torch.randn(1, 32, 2048),
        process_mask=torch.ones(1, 32, dtype=torch.bool),
        process_time=torch.linspace(0, 1, 32).reshape(1, 32)).validate()
    kernel = build_kernel(lambda index, initial=False: query if initial else candidate)
    model = kernel.model_type(balanced=True, joint_prior=True, dino_dim=1280)
    assert model.parameter_count() == 7359877
    group = {
        "query": 0, "candidates": [1, 2], "pairs": [(0, 1, 1.0)],
        "pointwise": {
            i: {"ordinal": 5 if i == 1 else 2, "gates": [1, 1], "factors": [3] * 6,
                "evidence": [1 / 32] * 32, "preference": None}
            for i in (1, 2)
        },
    }
    opt, _ = kernel.optimizer(model, 4000)
    _, losses = kernel.forward_group(model, group, "cpu")
    loss = losses["total"]
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(g.abs().sum() > 0 for g in gradients)
    opt.step()
    kernel.clear_feature_cache()


def test_resume_preserves_source_checkpoint(tmp_path):
    manifest = tmp_path / "synthetic-manifest.json"
    manifest.write_text(json.dumps({"dataset_root": "/synthetic/data"}))
    cfg = configure("c15", manifest, tmp_path / "new-run", resume=tmp_path / "source")
    assert cfg.trainer.checkpoint_keep_last == 0
    assert cfg.trainer.checkpoint_keep_every == 0
    assert cfg.trainer.resume_from == str(tmp_path / "source")


def test_development_stop_preserves_schedule(tmp_path):
    manifest = tmp_path / "synthetic-manifest.json"
    manifest.write_text(json.dumps({"dataset_root": "/synthetic/data"}))
    cfg = configure("c15", manifest, tmp_path / "development", max_steps=100000,
                    stop_after_steps=2, save_every=1, batch_size=1, memory_gib=55)
    assert cfg.trainer.max_train_steps == 100000
    assert cfg.trainer.stop_after_steps == 2
    assert cfg.trainer.save_interval == 1
    assert cfg.trainer.checkpoint_keep_last == 0
    assert cfg.trainer.checkpoint_keep_every == 0
    assert cfg.datasets.vla_data.per_device_batch_size == 1
    assert cfg.trainer.cuda_memory_budget_gib == 55


def test_hf_asset_inventory():
    assets = json.loads((ROOT / "training/assets.json").read_text())["assets"]
    assert len(assets) == len({a["id"] for a in assets}) == 13
    assert set(MODELS) <= {a["id"] for a in assets}
    assert all(len(a["revision"]) == 40 and a["required"] for a in assets)
    assert all(not Path(a["directory"]).is_absolute() for a in assets)


def test_selected_full50_checkpoint_is_retained():
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(ROOT / "training/configs/full50.yaml")
    assert cfg.trainer.max_train_steps == 300000
    assert 240000 in cfg.trainer.save_at_steps
    assert cfg.trainer.checkpoint_keep_last == 0
