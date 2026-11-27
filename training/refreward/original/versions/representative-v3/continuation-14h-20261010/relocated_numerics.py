"""Source-bound numerical bridge, without the old launch or annotation imports.

Only the listed numerical definitions are compiled from exact frozen bytes.
The old main(), host guard, file readers and held-out reporting are not loaded.
This preserves arithmetic, validation selection and the 512-entry CPU cache
while making feature access an explicit dependency. No training/launch/data
authorization is established here; the caller must validate the actual bundle,
source deployment and fresh resource allocation before using any CUDA device.
"""

import ast
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace


SOURCE = Path(__file__).resolve().parents[2] / "robot-language-v2/code/src"
TRAINER_SHA = "856f36731afb75a4fc8b1a6448cab214ee8371613e0f4173221d7c5ac2ce6e05"
SUPERVISION_SHA = "35717de14d995b657392c2edb56887ed79a4259b4f8d21bd624a73cd2f42da17"
TRAINER_FUNCTIONS = ("cached_features", "forward_group", "evaluate", "selection_key")
SUPERVISION_FUNCTIONS = ("pointwise_targets",)
NUMERICAL_SOURCES = {
    "__init__.py": "35c6e25d6fb6bd0690781c8d720766ebc768fe0add63c0bad5a6e8f7d4a06295",
    "features.py": "7f6d1a296942f88e96dd1b987ffc00c1020f67a2dca15ab6d6a6aed94700122f",
    "model.py": "9d15a789a39c31b84237caa8ec0ad6ccacd953e778f41f86083cbe25107a2d1a",
    "metrics.py": "160bfff4b1b31936426a6c000195f8dc0cdb5c19174e2cdd77cb1d79b3a90add",
    "revision.py": "416c62bb132d1ff7763a24d7f1024258d4636b1adcb43ba92d1ea450f42b09cd",
    "training.py": "e6e2298d8b3160c7ea7b45a81873399885c649daed2f6860e655f2e1b74ef4db",
    "retrieval.py": "ca854ce29f7e15c48320c05105513855729ea9eafd5843beceacdf776e9709d1",
    "schema.py": "d198c9e115006688c4addaa3f06da81e2880a3d4dad4e49aac0bff512eac9855",
}


class NumericsError(ValueError):
    pass


def selected_definitions(path, expected_sha, names):
    """Return only named top-level functions from the exact approved source."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise NumericsError("Frozen numerical source checksum differs: " + str(path))
    tree = ast.parse(raw, filename=str(path))
    nodes = [node for node in tree.body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if tuple(node.name for node in nodes) != tuple(names):
        raise NumericsError("Frozen numerical definition set/order differs")
    return compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec")


def source_bindings():
    """Check selected source before importing Torch or any model package."""
    trainer = SOURCE / "demottt_wo/train_retriever.py"
    supervision = SOURCE / "demottt_wo/supervision.py"
    return (
        selected_definitions(trainer, TRAINER_SHA, TRAINER_FUNCTIONS),
        selected_definitions(supervision, SUPERVISION_SHA, SUPERVISION_FUNCTIONS),
    )


def verify_numerical_sources():
    for name, checksum in NUMERICAL_SOURCES.items():
        path = SOURCE / "refreward" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise NumericsError("Frozen numerical dependency differs: " + name)


def build_kernel(load_feature):
    """Create an isolated numerical namespace with explicit CPU feature access.

    ``load_feature(index, initial=bool)`` must return the canonical frozen
    InitialFeatures/CandidateFeatures. The production caller supplies
    RelocatedFeatures.load only after the full real-data checks. This function
    intentionally cannot read labels, choose a GPU, write a checkpoint or fit.
    """
    if not callable(load_feature):
        raise NumericsError("An explicit feature-loader callable is required")
    trainer_code, supervision_code = source_bindings()
    verify_numerical_sources()
    from relocated_features import _import_feature_types

    initial_type, candidate_type = _import_feature_types()
    import torch
    from refreward.features import stack_features
    from refreward.metrics import ndcg, summarize_pairwise
    from refreward.revision import RefRewardRevision, query_losses
    from refreward.training import Targets, optimizer

    # All imports must remain in this independent project's frozen copy.
    for name, module in tuple(sys.modules.items()):
        if name == "refreward" or name.startswith("refreward."):
            path = getattr(module, "__file__", None)
            if not isinstance(path, str) or not Path(path).resolve().is_relative_to(SOURCE):
                raise NumericsError("Foreign numerical module source: " + name)
    verify_numerical_sources()

    def checked_features(index, *, initial=False):
        if type(index) is not int or not 0 <= index < 10000 or type(initial) is not bool:
            raise NumericsError("Expected integer robot ID and boolean feature role")
        value = load_feature(index, initial=initial)
        expected = initial_type if initial else candidate_type
        if type(value) is not expected:
            raise NumericsError("Feature role/class differs; query futures are forbidden")
        value.validate()
        if value.g.shape[0] != 1 or any(
                tensor.device.type != "cpu" for tensor in value.tensors().values()):
            raise NumericsError("Expected one CPU feature example before device transfer")
        return value

    namespace = {
        "__name__": "_ig_relocated_numerics",
        "__builtins__": __builtins__,
        "torch": torch, "Targets": Targets, "lru_cache": lru_cache, "math": math,
        "load_features": checked_features, "stack_features": stack_features,
        "ndcg": ndcg, "summarize_pairwise": summarize_pairwise,
        "query_losses": query_losses,
    }
    exec(supervision_code, namespace)
    exec(trainer_code, namespace)
    return SimpleNamespace(
        **{name: namespace[name] for name in TRAINER_FUNCTIONS + SUPERVISION_FUNCTIONS},
        model_type=RefRewardRevision, optimizer=optimizer,
        clear_feature_cache=namespace["cached_features"].cache_clear,
        source_sha256={"trainer": TRAINER_SHA, "supervision": SUPERVISION_SHA},
    )
