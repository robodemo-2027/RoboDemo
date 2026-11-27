"""Use the selected trainer's unchanged numerical definitions with portable I/O."""
from functools import lru_cache
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent
VERSIONS = BASE / "original/versions"
SOURCE = VERSIONS / "robot-language-v2/code/src"
ENGINE = VERSIONS / "retriever-all15093-20261014"
NUMERICS = VERSIONS / "representative-v3/continuation-14h-20261010"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def setup():
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, str(ENGINE))


def build_kernel(load_feature):
    setup()
    bridge = load_module("portable_source_numerics", NUMERICS / "relocated_numerics.py")
    bridge.SOURCE = SOURCE
    trainer_code, target_code = bridge.source_bindings()
    bridge.verify_numerical_sources()
    import torch
    from refreward.features import stack_features, InitialFeatures, CandidateFeatures
    from refreward.metrics import ndcg, summarize_pairwise
    from refreward.revision import RefRewardRevision, query_losses
    from refreward.training import Targets, optimizer

    def checked_feature(index, initial=False):
        feature = load_feature(index, initial=initial)
        if type(feature) is not (InitialFeatures if initial else CandidateFeatures):
            raise TypeError("Query input must be initial features, never candidate future features")
        feature.validate()
        return feature

    namespace = {
        "torch": torch, "Targets": Targets, "lru_cache": lru_cache, "math": math,
        "load_features": checked_feature, "stack_features": stack_features,
        "ndcg": ndcg, "summarize_pairwise": summarize_pairwise, "query_losses": query_losses,
    }
    exec(target_code, namespace)
    exec(trainer_code, namespace)
    return SimpleNamespace(
        **{name: namespace[name] for name in bridge.TRAINER_FUNCTIONS + bridge.SUPERVISION_FUNCTIONS},
        model_type=RefRewardRevision, optimizer=optimizer,
        clear_feature_cache=namespace["cached_features"].cache_clear,
        source_sha256={"trainer": bridge.TRAINER_SHA, "supervision": bridge.SUPERVISION_SHA})


def feature_loader(directory):
    setup()
    from safetensors.torch import load_file
    from refreward.features import CandidateFeatures
    directory = Path(directory)

    def load(index, initial=False):
        feature = CandidateFeatures(**load_file(str(directory / f"{index}.safetensors")))
        return feature.initial() if initial else feature
    return load
