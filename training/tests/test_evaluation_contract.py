"""Offline training-to-evaluation contracts; no GPU, simulator or model download."""
import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = {"full50": ("full50", "human"), "corpus": ("c15", "human"),
            "robot": ("c15-wo", "robot")}
MODELS = {"full50": "full50", "c15": "corpus", "c30": "corpus",
          "c45": "corpus", "c15-wo": "robot"}


class WithoutDocstrings(ast.NodeTransformer):
    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return self.generic_visit(node)


def syntax(node):
    return ast.dump(WithoutDocstrings().visit(node), include_attributes=False)


def definitions(path):
    tree = ast.parse(path.read_text())
    return {node.name: node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


@pytest.mark.parametrize("family", FAMILIES)
def test_numerical_sources_and_reference_preprocessing_match(family):
    _, variant = FAMILIES[family]
    train = ROOT / "training/policy" / family / "src/demottt"
    evaluate = ROOT / "models" / variant / "demottt"
    exceptions = {"data/imitationgame.py", "models/imitationgame.py"}
    if family == "robot":
        exceptions.add("encoders/temporal.py")
    checked = 0
    for folder in ("models", "memory", "encoders", "data", "runtime",
                   "_vendor/starvla/model/third_party"):
        for path in (evaluate / folder).rglob("*.py"):
            relative = path.relative_to(evaluate)
            if str(relative) in exceptions:
                continue
            assert (train / relative).is_file(), relative
            assert syntax(ast.parse(path.read_text())) == syntax(
                ast.parse((train / relative).read_text())), relative
            checked += 1
    assert checked >= 20
    # The evaluator intentionally omits the training dataset and initialization.
    for filename in ("data/imitationgame.py", "models/imitationgame.py"):
        expected, actual = definitions(evaluate / filename), definitions(train / filename)
        for name, node in expected.items():
            if isinstance(node, ast.ClassDef):
                methods = {item.name: item for item in actual[name].body
                           if isinstance(item, ast.FunctionDef)}
                for method in node.body:
                    if isinstance(method, ast.FunctionDef):
                        assert syntax(method) == syntax(methods[method.name]), (filename, method.name)
            else:
                assert syntax(node) == syntax(actual[name]), (filename, name)


def isolated(source, function, *args):
    env = dict(os.environ, PYTHONPATH=str(source), CUDA_VISIBLE_DEVICES="",
               ACCELERATE_USE_CPU="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", NO_ALBUMENTATIONS_UPDATE="1",
               STARVLA_DISTRIBUTED_BACKEND="ddp", OMP_NUM_THREADS="1",
               ROBODEMO_QWEN="/synthetic/qwen", ROBODEMO_BACKBONE="/synthetic/backbone",
               ROBODEMO_VJEPA2_SOURCE="/synthetic/vjepa-source",
               ROBODEMO_VJEPA2_WEIGHTS="/synthetic/vjepa.pt")
    code = (
        "import sys; from training.tests import compatibility_support as support; "
        f"support.{function}(*sys.argv[1:])"
    )
    result = subprocess.run([sys.executable, "-c", code, *map(str, args)], cwd=ROOT,
                            env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", MODELS)
def test_resolved_architecture_and_data_contract(name, tmp_path):
    isolated(ROOT / "training/policy" / MODELS[name] / "src",
             "check_configuration", name, tmp_path)


@pytest.mark.parametrize("family", FAMILIES)
def test_optimizer_save_public_reload_and_stateful_reads(family, tmp_path):
    name, variant = FAMILIES[family]
    isolated(ROOT / "training/policy" / family / "src", "policy_update", name, tmp_path)
    isolated(ROOT / "models" / variant, "policy_reload", tmp_path)


@pytest.mark.parametrize("family", FAMILIES)
def test_training_token_boundaries_match_evaluation_source(family, tmp_path):
    _, variant = FAMILIES[family]
    paths = [tmp_path / f"{side}.pt" for side in ("training", "evaluation")]
    isolated(ROOT / "training/policy" / family / "src", "packed_training_inputs", paths[0])
    isolated(ROOT / "models" / variant, "packed_training_inputs", paths[1])
    batches = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    assert batches[0].keys() == batches[1].keys()
    for key in batches[0]:
        if torch.is_tensor(batches[0][key]):
            torch.testing.assert_close(batches[0][key], batches[1][key], rtol=0, atol=0)
        else:
            assert batches[0][key] == batches[1][key], key


@pytest.mark.parametrize("family", FAMILIES)
def test_training_initialization_loads_complete_weights(family, tmp_path):
    isolated(ROOT / "training/policy" / family / "src", "backbone_initialization", tmp_path)


def test_updated_refreward_loads_in_public_scorer(tmp_path):
    isolated(ROOT / "training/refreward", "refreward_update", tmp_path)
    isolated(ROOT / "models/robot", "refreward_reload", tmp_path)
