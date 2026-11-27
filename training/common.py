"""Portable paths and experiment registry for the training package."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "full50": {"source": "full50", "tasks": 50, "selected_step": 240000},
    "c15": {"source": "corpus", "tasks": 15, "selected_step": 90000},
    "c30": {"source": "corpus", "tasks": 30, "selected_step": 160000},
    "c45": {"source": "corpus", "tasks": 45, "selected_step": 260000},
    "c15-wo": {"source": "robot", "tasks": 15, "selected_step": 100000},
}


def source_path(model):
    return ROOT / "training/policy" / MODELS[model]["source"]


def use_source(model):
    path = source_path(model) / "src"
    loaded = sys.modules.get("demottt")
    if loaded and not Path(loaded.__file__).resolve().is_relative_to(path):
        raise RuntimeError("Use a fresh Python process when switching policy source variants")
    sys.path.insert(0, str(path))
    return path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def configure(model, manifest, output, *, batch_size=None, max_steps=None,
              memory_gib=None, resume=None, stop_after_steps=None, save_every=None):
    from omegaconf import OmegaConf
    use_source(model)
    from demottt.data.imitationgame import SAMPLER_HASH
    manifest = Path(manifest).resolve()
    data = json.loads(manifest.read_text())
    cfg = OmegaConf.load(ROOT / "training/configs" / f"{model}.yaml")
    out = Path(output).resolve()
    cfg.run_id, cfg.run_root_dir = out.name, str(out.parent)
    cfg.datasets.vla_data.data_root_dir = data["dataset_root"]
    cfg.datasets.vla_data.imitationgame_manifest = str(manifest)
    cfg.datasets.vla_data.imitationgame_manifest_sha256 = file_hash(manifest)
    # Frozen features can be computed online; no private cache is required.
    cfg.datasets.vla_data.retrieval_temporal_cache_path = ""
    cfg.datasets.vla_data.vision_token_cache_path = ""
    cfg.framework.demottt.retrieval_phase_sampling.sampler_manifest_hash = SAMPLER_HASH
    cfg.framework.qwenvl.base_vlm = os.environ.get("ROBODEMO_QWEN", "/models/Qwen3-VL-4B-Instruct")
    cfg.framework.backbone.processor_path = cfg.framework.qwenvl.base_vlm
    cfg.framework.backbone.pretrained = os.environ.get("ROBODEMO_BACKBONE", "/models/policy-backbone")
    temporal = cfg.framework.demottt.retrieval_temporal_encoder
    temporal.repository = os.environ.get("ROBODEMO_VJEPA2_SOURCE", str(ROOT / "vendor/vjepa2"))
    temporal.checkpoint = os.environ.get("ROBODEMO_VJEPA2_WEIGHTS", "/models/vjepa2-ac-vitg.pt")
    if batch_size is not None:
        cfg.datasets.vla_data.per_device_batch_size = batch_size
    if max_steps is not None:
        cfg.trainer.max_train_steps = max_steps
    if memory_gib is not None:
        cfg.trainer.cuda_memory_budget_gib = memory_gib
    if stop_after_steps is not None:
        if model == "full50":
            raise ValueError("Use --max-steps for a bounded Full50 development run")
        cfg.trainer.stop_after_steps = stop_after_steps
    if save_every is not None:
        cfg.trainer.save_interval = save_every
        cfg.trainer.checkpoint_keep_last = 0
        cfg.trainer.checkpoint_keep_every = 0
    if resume:
        if model == "full50":
            raise ValueError("The archived Full50 trainer saves weights only, not full-state resume")
        cfg.trainer.resume_from = str(Path(resume).resolve())
        # The archived retention manager includes its loaded source in pruning.
        # A portable continuation must not delete the user's source checkpoint.
        cfg.trainer.checkpoint_keep_last = 0
        cfg.trainer.checkpoint_keep_every = 0
    OmegaConf.resolve(cfg)
    return cfg
