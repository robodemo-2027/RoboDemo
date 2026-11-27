"""Synthetic CPU fixtures shared across isolated training/evaluation processes."""
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    sys.path.insert(0, str(ROOT / "tests"))
    spec = importlib.util.spec_from_file_location("contract_dit", ROOT / "tests/test_dit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configuration(name, directory):
    sys.path.insert(0, str(ROOT / "training"))
    from common import configure
    manifest = Path(directory) / "synthetic.json"
    manifest.write_text(json.dumps({"dataset_root": "/synthetic/data"}))
    return configure(name, manifest, Path(directory) / "unused-output")


def check_configuration(name, directory):
    from omegaconf import OmegaConf
    cfg = configuration(name, directory)
    from demottt.config import validate_config
    validate_config(cfg, for_training=True)
    training = OmegaConf.to_container(cfg.framework, resolve=True)
    evaluation = OmegaConf.to_container(
        OmegaConf.load(ROOT / "configs" / f"{name}.yaml").framework, resolve=True)
    assert training["backbone"].pop("load_pretrained") is True
    assert training["backbone"].pop("pretrained") == "/synthetic/backbone"
    assert training == evaluation
    expected = OmegaConf.load(ROOT / "configs" / f"{name}.yaml").datasets.vla_data
    for key, value in expected.items():
        if name == "full50" and key == "data_mix":
            # Historical run labels differ; IG loading uses the manifest, not this label.
            assert value == "ig_10k_fullshot_150k"
            assert cfg.datasets.vla_data[key] == "ig_10k_fullshot_300k"
            continue
        assert cfg.datasets.vla_data[key] == value, key
    assert cfg.datasets.vla_data.retrieval_temporal_cache_path == ""
    assert cfg.datasets.vla_data.vision_token_cache_path == ""


class SyntheticPolicy(nn.Module):
    """Real Dual-TTT layers and optimizer grouping; no pretrained backbone."""
    def __init__(self, memory):
        super().__init__()
        from demottt.models.dit import DemoTTTDiT
        self.motion_config = memory
        self.backbone = nn.Module()
        self.backbone.dit = DemoTTTDiT(fixture()._DiT(16), memory)
        self.backbone.frozen = nn.Linear(16, 16).requires_grad_(False)

    def get_optimizer_param_groups(self, base_lr):
        from demottt.models.policy import DemoTTTPolicy
        return DemoTTTPolicy.get_optimizer_param_groups(self, base_lr)


def inference_outputs(model, inputs):
    from demottt.models.dit import DemoTTTContext
    dit = model.backbone.dit
    dit.reset_runtime_state()
    dit.preload_retrieval(inputs["retrieval"])
    outputs = []
    with torch.no_grad():
        for step in range(3):
            if step:
                dit.commit_execution(inputs["transitions"][:, step - 1])
            context = DemoTTTContext(sequence_length=1, batch_size=2, repeats=1,
                                     inference=True, retrieval_confidence=torch.ones(2))
            outputs.append(fixture()._forward(dit, context, inputs["hidden"][:2]))
    assert not torch.equal(outputs[0], outputs[1])
    return torch.stack(outputs)


def policy_update(name, directory):
    from omegaconf import OmegaConf
    torch.set_num_threads(1)
    torch.manual_seed(703)
    cfg = configuration(name, directory)
    from demottt.training.trainer import setup_optimizer_and_scheduler
    from demottt.training.checkpoint import save_weights_atomic
    memory = OmegaConf.to_container(cfg.framework.demottt, resolve=True)
    memory.update(hidden_size=16, num_heads=2, expansion=2,
                  checkpoint_chunk_size=1, scan_backend="loop")
    model = SyntheticPolicy(memory)
    # Preserve the released LR schedule; only disable the CUDA optimizer kernel.
    cfg.trainer.optimizer.fused = False
    optimizer, scheduler = setup_optimizer_and_scheduler(model, cfg)
    members = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(members) == len(set(members))
    assert set(members) == {id(p) for p in model.parameters() if p.requires_grad}
    assert all(not name.startswith("backbone.frozen") for name, p in model.named_parameters()
               if id(p) in members)
    assert any(g["name"].startswith("ttt_slow") for g in optimizer.param_groups)
    assert any(g["name"].startswith("merge_gate") for g in optimizer.param_groups)
    inputs = {"retrieval": torch.randn(2, 4, 3, 16),
              "transitions": torch.randn(2, 2, 3, 16),
              "hidden": torch.randn(12, 5, 16)}
    before = {key: value.clone() for key, value in model.state_dict().items()}
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        retrieval = inputs["retrieval"].clone().requires_grad_()
        transitions = inputs["transitions"].clone().requires_grad_()
        context = fixture()._context(retrieval, transitions)
        context.retrieval_phase_membership = context.retrieval_phase_weights = None
        output = fixture()._forward(model.backbone.dit, context, inputs["hidden"])
        loss = output.square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        for gradient in (retrieval.grad, transitions.grad):
            assert gradient is not None and torch.isfinite(gradient).all()
            assert gradient.abs().sum() > 0
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.trainer.gradient_clipping,
                                      error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    changed = {key for key, value in model.state_dict().items()
               if not torch.equal(value, before[key])}
    assert any(".memory_core.memory." in key for key in changed)
    assert any(".memory_core.retrieval_gate" in key for key in changed)
    assert any(".memory_core.execution_gate" in key for key in changed)
    assert not any(key.startswith("backbone.frozen") for key in changed)
    assert scheduler.last_epoch == 2
    model.eval()
    directory = Path(directory)
    save_weights_atomic(model.state_dict(), directory / "policy.pt")
    torch.save({"memory": memory, "inputs": inputs,
                "outputs": inference_outputs(model, inputs)}, directory / "policy-fixture.pt")


def policy_reload(directory):
    sys.path.insert(0, str(ROOT / "evaluation"))
    from checkpoint import load_policy_state
    torch.set_num_threads(1)
    directory = Path(directory)
    payload = torch.load(directory / "policy-fixture.pt", map_location="cpu", weights_only=True)
    model = SyntheticPolicy(payload["memory"]).eval()
    state = torch.load(directory / "policy.pt", map_location="cpu", weights_only=True)
    result = load_policy_state(model, state)
    assert result.missing_keys == result.unexpected_keys == []
    outputs = inference_outputs(model, payload["inputs"])
    assert torch.isfinite(outputs).all()
    torch.testing.assert_close(outputs, payload["outputs"], rtol=0, atol=0)


def packed_training_inputs(destination):
    """Exercise both packed collators with identical, synthetic token IDs."""
    from demottt._vendor.starvla.model.framework.BackbonePolicy import (
        IM_START_ID, STATE_ID, SCORE_ID, _BackbonePackedCollator,
    )

    class Processor:
        def apply_chat_template(self, *args, **kwargs):
            return {"input_ids": torch.tensor([[
                IM_START_ID, 100, IM_START_ID, 101, IM_START_ID, STATE_ID,
                IM_START_ID, STATE_ID + 1, STATE_ID + 2, SCORE_ID]])}

    collator = _BackbonePackedCollator.__new__(_BackbonePackedCollator)
    collator.processor, collator.max_length = Processor(), 128
    samples = [{
        "messages": [{"role": "user", "content": [{"type": "text", "text": "synthetic"}]}],
        "state": torch.zeros(1, 60), "action": torch.full((30, 60), float(index)),
        "action_mask": torch.ones(30, 60, dtype=torch.int32),
        "vlm_action_target": torch.full((2,), index, dtype=torch.long),
        "vlm_action_mask": torch.ones(2, dtype=torch.bool),
    } for index in range(2)]
    result = collator(samples, training=True)
    assert collator.last_selected_indices == [0, 1]
    assert result["action_vlm_condition_segments"].tolist() == [[0, 4], [10, 14]]
    torch.save(result, destination)


def backbone_initialization(directory):
    """Load tiny local tensors through the real training initialization path."""
    from unittest.mock import patch
    import pytest
    from omegaconf import OmegaConf
    from demottt.models.imitationgame import ImitationGamePolicy
    from demottt._vendor.starvla.model.third_party import backbone

    class LanguageStub(nn.Linear):
        def tie_weights(self):
            self.tied = True

    class BackboneStub(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.vlm = LanguageStub(3, 4)
            self.action = nn.Linear(4, 2)

    torch.manual_seed(719)
    original = BackboneStub()
    checkpoint = Path(directory) / "synthetic-backbone.pt"
    state = original.state_dict()
    torch.save({"module": state}, checkpoint)
    spec = OmegaConf.create({"pretrained": str(checkpoint), "load_pretrained": True,
                             "processor_path": "/synthetic/unused"})
    with patch.object(backbone, "PolicyBackbone", BackboneStub):
        loaded = ImitationGamePolicy._build_backbone(spec)
        assert loaded.vlm.tied
        for key, value in state.items():
            torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)
        for bad in ({k: v for k, v in state.items() if k != "action.bias"},
                    {**state, "unexpected": torch.zeros(1)}):
            torch.save({"module": bad}, checkpoint)
            with pytest.raises(RuntimeError):
                ImitationGamePolicy._build_backbone(spec)
        spec.load_pretrained = False
        with pytest.raises(ValueError, match="complete pretrained backbone"):
            ImitationGamePolicy._build_backbone(spec)


def refreward_update(directory):
    sys.path.insert(0, str(ROOT / "training/refreward"))
    from kernel import build_kernel, setup
    setup()
    from refreward.features import CandidateFeatures, stack_features
    torch.set_num_threads(1)
    torch.manual_seed(709)

    def feature():
        return CandidateFeatures(
            g=torch.randn(1, 2048), z=torch.randn(1, 2048),
            T=torch.randn(1, 32, 2048), F=torch.randn(1, 256, 1280),
            C=torch.rand(1, 256, 24), P=torch.rand(1, 256, 4),
            U=torch.randn(1, 32, 2048),
            text_mask=torch.ones(1, 32, dtype=torch.bool),
            spatial_mask=torch.ones(1, 256, dtype=torch.bool),
            global_mask=torch.ones(1, 2, dtype=torch.bool),
            process_mask=torch.ones(1, 32, dtype=torch.bool),
            text_position=torch.linspace(0, 1, 32).reshape(1, 32),
            process_time=torch.linspace(0, 1, 32).reshape(1, 32)).validate()

    features = {index: feature() for index in range(3)}
    kernel = build_kernel(lambda index, initial=False:
                          features[index].initial() if initial else features[index])
    model = kernel.model_type(balanced=True, joint_prior=True, dino_dim=1280).float()
    group = {
        "query": 0, "candidates": [1, 2], "pairs": [(0, 1, 1.0)],
        "pointwise": {
            i: {"ordinal": 5 if i == 1 else 2, "gates": [1, 1], "factors": [3] * 6,
                "evidence": [1 / 32] * 32, "preference": None}
            for i in (1, 2)},
    }
    before = {key: value.clone() for key, value in model.state_dict().items()}
    optimizer, scheduler = kernel.optimizer(model, 4000)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        _, losses = kernel.forward_group(model, group, "cpu")
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    assert any(not torch.equal(value, before[key]) for key, value in model.state_dict().items())
    model.eval()
    query = features[0].initial()
    candidates = stack_features([features[1], features[2]])
    with torch.no_grad():
        expected = model(query, candidates).reward
    torch.save({"state": model.state_dict(), "query": query.tensors(),
                "candidates": candidates.tensors(), "expected": expected},
               Path(directory) / "refreward-fixture.pt")
    kernel.clear_feature_cache()


def refreward_reload(directory):
    from refreward.features import InitialFeatures, CandidateFeatures
    from refreward.revision import RefRewardRevision
    torch.set_num_threads(1)
    payload = torch.load(Path(directory) / "refreward-fixture.pt",
                         map_location="cpu", weights_only=True)
    model = RefRewardRevision(balanced=True, joint_prior=True, dino_dim=1280).float().freeze()
    result = model.load_state_dict(payload["state"], strict=True)
    assert result.missing_keys == result.unexpected_keys == []
    with torch.no_grad():
        actual = model(InitialFeatures(**payload["query"]).validate(),
                       CandidateFeatures(**payload["candidates"]).validate()).reward
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, payload["expected"], rtol=0, atol=0)
