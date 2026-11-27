"""Offline source-release tests; subprocesses use only synthetic local inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"full50": (50, 300000, "full50"), "c15": (15, 100000, "corpus"),
          "c30": (30, 200000, "corpus"), "c45": (45, 300000, "corpus"),
          "c15-wo": (15, 100000, "robot")}


def run_code(code, family, *args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               STARVLA_DISTRIBUTED_BACKEND="ddp",
               PYTHONPATH=str(ROOT / "training/policy" / family / "src"))
    return subprocess.run([sys.executable, "-c", code, *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=90, check=True)


@pytest.mark.parametrize("name", MODELS)
def test_five_training_entrypoints(name, tmp_path):
    tasks, horizon, family = MODELS[name]
    manifest = tmp_path / "synthetic.json"
    manifest.write_text(json.dumps({"dataset_root": "/synthetic/not-a-real-dataset"}))
    code = (
        "import runpy,sys; sys.path.insert(0,'training'); "
        "sys.argv=['training/train_policy.py',*sys.argv[1:]]; "
        "runpy.run_path('training/train_policy.py',run_name='__main__')"
    )
    result = run_code(code, family, "--model", name, "--manifest", str(manifest),
                      "--output", str(tmp_path / "new-run"))
    value = json.loads(result.stdout)
    assert value["tasks"] == tasks
    assert value["optimizer_schedule_steps"] == horizon
    assert value["training_started"] is False
    assert "backbone" in value["config"]["framework"]
    assert not (tmp_path / "new-run").exists()


@pytest.mark.parametrize("family", ("full50", "corpus", "robot"))
def test_public_backbone_and_training_imports(family):
    run_code(
        "from demottt._vendor.starvla.model.third_party.backbone import PolicyBackbone; "
        "from demottt.models.imitationgame import ImitationGamePolicy; "
        "from demottt.training.trainer import main; "
        "assert callable(PolicyBackbone) and callable(ImitationGamePolicy) and callable(main)",
        family,
    )


def test_data_preparation_has_bundled_language():
    source = (ROOT / "training/prepare_data.py").read_text()
    assert 'ROOT / "training/splits/human_desc.json"' in source
    descriptions = json.loads((ROOT / "training/splits/human_desc.json").read_text())
    assert descriptions
    assert "vendor/ImitationGame" not in source


def test_public_policy_weights_use_evaluator_namespace():
    for family in ("full50", "corpus", "robot"):
        source = ROOT / "training/policy" / family / "src/demottt"
        text = (source / "_vendor/starvla/model/framework/BackbonePolicy.py").read_text()
        assert "self.backbone =" in text
        assert "import backbone as" not in text
        assert "import PolicyBackbone" in text


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("nodes", ("1", "2"))
def test_launchers_forward_arguments_without_training(name, nodes, tmp_path):
    executable = tmp_path / "torchrun"
    executable.write_text(
        f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    executable.chmod(0o700)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
               NNODES=nodes, NPROC_PER_NODE="2", NODE_RANK="1",
               MASTER_ADDR="synthetic-rank-zero", MASTER_PORT="29502")
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/train" / f"{name}.sh"), "--manifest",
         "/synthetic/manifest.json", "--output", "/synthetic/output", "--execute"],
        env=env, capture_output=True, text=True, check=True,
    )
    args = json.loads(result.stdout)
    assert args[args.index("--model") + 1] == name
    assert "--nproc_per_node=2" in args
    assert "--execute" in args
    assert args[args.index("--manifest") + 1] == "/synthetic/manifest.json"
    if nodes == "1":
        assert "--standalone" in args
    else:
        assert "--master_addr=synthetic-rank-zero" in args
        assert "--master_port=29502" in args
        assert "--node_rank=1" in args
