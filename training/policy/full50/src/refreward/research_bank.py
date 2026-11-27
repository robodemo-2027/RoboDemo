"""Checkpoint-bound in-memory candidate K/V for observed-group research ranking."""

import math
from pathlib import Path

import torch

from .cache import AtomicStore, checkpoint_hash
from .corpus import validate_protocol
from .features import InitialFeatures
from .model import KV
from .schema import digest, file_hash


def train_members(archive, protocol):
    assignments = validate_protocol(protocol, archive.entries, archive.index_key)
    seen, members = set(), []
    for i in sorted(archive.entries, key=lambda j: archive.entries[j]["evidence_sha256"]):
        row = assignments[str(i)]
        if row["role"] == "train" and row["group"] not in seen:
            members.append(i)
            seen.add(row["group"])
    if not members:
        raise ValueError("nonempty train-only reference bank required")
    return members


def bank_contract(model, archive, protocol, *, kv_dtype="float32"):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("freeze a fixed checkpoint before candidate caching")
    if kv_dtype not in ("float16", "float32"):
        raise ValueError("candidate K/V dtype must be float16 or float32")
    members = train_members(archive, protocol)
    contract = {
        "schema": "refreward-observed-research-kv-v2",
        "archive_index": archive.index_key, "protocol_sha256": protocol["sha256"],
        "checkpoint_state_sha256": checkpoint_hash(model),
        "model_module_sha256": file_hash(Path(__file__).with_name("model.py")),
        "feature_module_sha256": file_hash(Path(__file__).with_name("features.py")),
        "bank_module_sha256": file_hash(__file__),
        "candidate_episodes": members, "kv_dtype": kv_dtype,
        "encoder_forwards": 0, "execution_authorized": False,
        "latent_scene_seed_verified": False,
    }
    return contract


@torch.inference_mode()
def build_research_bank(model, archive, protocol, output, *, kv_dtype="float32"):
    contract = bank_contract(model, archive, protocol, kv_dtype=kv_dtype)
    dtype = getattr(torch, kv_dtype)
    key = digest(contract)
    store = AtomicStore(output)
    if (Path(output) / key).exists():
        _, manifest = store.get(key, dependencies=contract)
        return key, {"resumed": True, "candidate_forwards": 0, "manifest": manifest}
    device = next(model.parameters()).device
    keys, values, masks = [], [], []
    for i in contract["candidate_episodes"]:
        kv = model.encode(archive.features(i).to(device, torch.float32), candidate=True)
        keys.append(kv.k.cpu().to(dtype))
        values.append(kv.v.cpu().to(dtype))
        masks.append(kv.mask.cpu())
    rows = [archive.rows[i] for i in contract["candidate_episodes"]]
    tensors = {"k": torch.cat(keys), "v": torch.cat(values), "mask": torch.cat(masks),
               "g": archive.g[rows].cpu().float(), "z": archive.z[rows].cpu().float()}
    store.put(key, tensors, contract)
    _, manifest = store.get(key, dependencies=contract)
    return key, {"resumed": False, "candidate_forwards": len(rows), "manifest": manifest}


class ResearchRetriever:
    """Scores references, not a calibrated instruction to execute a robot."""

    def __init__(self, model, archive, protocol, cache_root, cache_key, *,
                 chunk_size=8, kv_dtype="float32"):
        if chunk_size < 1:
            raise ValueError("positive chunk size required")
        contract = bank_contract(model, archive, protocol, kv_dtype=kv_dtype)
        if digest(contract) != cache_key:
            raise ValueError("candidate cache checkpoint/protocol mismatch")
        self.tensors, _ = AtomicStore(cache_root).get(cache_key, dependencies=contract)
        self.model, self.protocol, self.archive = model, protocol, archive
        self.members = contract["candidate_episodes"]
        self.chunk_size = chunk_size
        self.kv_dtype = kv_dtype
        self.device = next(model.parameters()).device
        self.state_versions = {name: value._version for name, value in model.state_dict(keep_vars=True).items()}
        n = len(self.members)
        shapes = {"k": (n, 322, 256), "v": (n, 322, 256),
                  "mask": (n, 322), "g": (n, 2048), "z": (n, 2048)}
        if set(self.tensors) != set(shapes) or any(
                tuple(self.tensors[name].shape) != shape for name, shape in shapes.items()):
            raise ValueError("candidate cache tensor layout mismatch")
        if (self.tensors["mask"].dtype != torch.bool
                or any(self.tensors[k].dtype != getattr(torch, kv_dtype) for k in ("k", "v"))
                or any(self.tensors[k].dtype != torch.float32 for k in ("g", "z"))
                or any(not torch.isfinite(self.tensors[k]).all() for k in ("k", "v", "g", "z"))):
            raise ValueError("candidate cache validity mismatch")

    @torch.inference_mode()
    def rank(self, query, *, query_episode=None, m=256, k=100):
        if type(query) is not InitialFeatures or len(query.g) != 1:
            raise ValueError("one initial-only query is required")
        if (self.model.training or any(p.requires_grad for p in self.model.parameters())
                or any(value._version != self.state_versions[name]
                       for name, value in self.model.state_dict(keep_vars=True).items())):
            raise ValueError("fixed model changed after candidate cache validation")
        if m < 1 or not 1 <= k <= m:
            raise ValueError("budgets must satisfy 1 <= K <= M")
        query.validate()
        excluded_group = None
        if query_episode is not None:
            assignments = self.protocol["assignments"]
            if str(query_episode) not in assignments:
                raise ValueError("unknown source query identity")
            excluded_group = assignments[str(query_episode)]["group"]
            original = self.archive.features(query_episode).initial()
            if any(not torch.equal(v.cpu().float(), original.tensors()[name].cpu().float())
                   for name, v in query.tensors().items()):
                raise ValueError("query identity must bind the actual initial features")
        allowed = [r for r, i in enumerate(self.members)
                   if self.protocol["assignments"][str(i)]["group"] != excluded_group]
        norm = lambda x: torch.nn.functional.normalize(x.float(), dim=-1)
        text_scores = (self.tensors["g"] @ norm(query.g.cpu())[0]).tolist()
        first = sorted(allowed, key=lambda r: (-text_scores[r], r))[:m]
        joint_scores = dict(zip(first, (self.tensors["z"][first] * norm(query.z.cpu())[0]).sum(-1).tolist()))
        recalled = sorted(first, key=lambda r: (-joint_scores[r], r))[:k]
        qkv = self.model.encode(query.to(self.device, torch.float32))
        ranking = []
        for start in range(0, len(recalled), self.chunk_size):
            rows = recalled[start:start + self.chunk_size]
            candidate = KV(*(self.tensors[name][rows].to(self.device, torch.float32) for name in ("k", "v")),
                           self.tensors["mask"][rows].to(self.device))
            scores = self.model.score_kv(qkv, candidate)
            for row, reward, gates, valid in zip(rows, scores.reward.tolist(),
                                                scores.gate_logits.sigmoid().tolist(),
                                                scores.required_evidence_valid.tolist()):
                ranking.append({"episode": self.members[row], "reward": reward,
                                "gate_probabilities": gates, "required_evidence_valid": valid})
        ranking.sort(key=lambda r: (-r["reward"], self.archive.entries[r["episode"]]["evidence_sha256"]))
        eligible = [r for r in ranking if r["required_evidence_valid"] and math.isfinite(r["reward"])]
        return {"text_pool": [self.members[r] for r in first],
                "joint_pool": [self.members[r] for r in recalled], "ranking": ranking,
                "research_top1": eligible[0]["episode"] if eligible else None,
                "execution_authorized": False, "calibrated": False,
                "query_duplicate_exclusion_verified": query_episode is not None,
                "selection_rule": "reward only after instruction and image-text recall"}
