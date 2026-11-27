"""Revision-specific candidate cache; never reuse an original-model cache key."""

from pathlib import Path
import hashlib

import torch

from .cache import AtomicStore
from .features import InitialFeatures
from .research_bank import train_members
from .revision import RefRewardRevision, RevisionKV
from .schema import digest, file_hash


def revision_state_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        x = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(x.shape), x.dtype)).encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def revision_contract(model, archive, protocol):
    if not isinstance(model, RefRewardRevision) or model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("a frozen revision model is required")
    return {
        "schema": "refreward-revision-candidate-kv-v1",
        "archive_index": archive.index_key, "protocol_sha256": protocol["sha256"],
        "checkpoint_state_sha256": revision_state_hash(model),
        "balanced": model.balanced, "joint_prior": model.joint_prior,
        "candidate_episodes": train_members(archive, protocol), "dtype": "float32",
        "source_sha256": {name: file_hash(Path(__file__).with_name(name + ".py"))
                          for name in ("model", "revision", "revision_bank", "features")},
        "execution_authorized": False,
    }


@torch.inference_mode()
def build_revision_bank(model, archive, protocol, root):
    contract = revision_contract(model, archive, protocol)
    key = digest(contract)
    store = AtomicStore(root)
    if (Path(root) / key).exists():
        store.get(key, dependencies=contract)
        return key
    device = next(model.parameters()).device
    values = {name: [] for name in ("k", "v", "mask")}
    for i in contract["candidate_episodes"]:
        kv = model.encode(archive.features(i).to(device, torch.float32), candidate=True)
        for name in values:
            values[name].append(getattr(kv, name).cpu())
    rows = [archive.rows[i] for i in contract["candidate_episodes"]]
    tensors = {name: torch.cat(parts) for name, parts in values.items()}
    # CPU-normalized globals exactly preserve the existing recall computation.
    tensors.update(g=archive.g[rows].cpu().float(), z=archive.z[rows].cpu().float())
    store.put(key, tensors, contract)
    return key


class RevisionRetriever:
    def __init__(self, model, archive, protocol, root, key, *, chunk_size=8):
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("positive integer chunk size required")
        contract = revision_contract(model, archive, protocol)
        if digest(contract) != key:
            raise ValueError("revision cache/model identity mismatch")
        self.tensors, _ = AtomicStore(root).get(key, dependencies=contract)
        self.model, self.archive, self.protocol = model, archive, protocol
        self.members = contract["candidate_episodes"]
        self.chunk_size, self.device = chunk_size, next(model.parameters()).device
        self.state_versions = {k: v._version for k, v in model.state_dict(keep_vars=True).items()}
        n = len(self.members)
        shapes = {"k": (n, 322, 256), "v": (n, 322, 256), "mask": (n, 322),
                  "g": (n, 2048), "z": (n, 2048)}
        if set(self.tensors) != set(shapes) or any(self.tensors[k].shape != shape for k, shape in shapes.items()):
            raise ValueError("revision cache tensor shape mismatch")
        for name, tensor in self.tensors.items():
            if tensor.dtype != (torch.bool if name == "mask" else torch.float32):
                raise ValueError("revision cache dtype mismatch")
            if name != "mask" and not torch.isfinite(tensor).all():
                raise ValueError("nonfinite revision cache")

    @torch.inference_mode()
    def rank(self, query, *, query_episode=None, m=256, k=100):
        if type(query) is not InitialFeatures or len(query.g) != 1:
            raise ValueError("one initial-only query required")
        if not (type(m) is type(k) is int and 1 <= k <= m):
            raise ValueError("integer 1 <= K <= M required")
        if (self.model.training or any(p.requires_grad for p in self.model.parameters())
                or any(v._version != self.state_versions[name]
                       for name, v in self.model.state_dict(keep_vars=True).items())):
            raise ValueError("revision model changed after caching")
        query.validate()
        excluded = None
        if query_episode is not None:
            original = self.archive.features(query_episode).initial()
            if any(not torch.equal(v.cpu().float(), original.tensors()[name].cpu().float())
                   for name, v in query.tensors().items()):
                raise ValueError("query episode identity does not bind these initial features")
            excluded = self.protocol["assignments"][str(query_episode)]["group"]
        allowed = [r for r, i in enumerate(self.members)
                   if self.protocol["assignments"][str(i)]["group"] != excluded]
        normalize = lambda x: torch.nn.functional.normalize(x.cpu().float(), dim=-1)[0]
        text = (self.tensors["g"] @ normalize(query.g)).tolist()
        first = sorted(allowed, key=lambda r: (-text[r], r))[:m]
        joint = dict(zip(first, (self.tensors["z"][first] * normalize(query.z)).sum(-1).tolist()))
        recalled = sorted(first, key=lambda r: (-joint[r], r))[:k]
        qkv = self.model.encode(query.to(self.device, torch.float32))
        result = []
        for start in range(0, len(recalled), self.chunk_size):
            rows = recalled[start:start + self.chunk_size]
            ckv = RevisionKV(**{
                name: tensor[rows].to(self.device) for name, tensor in self.tensors.items()
            })
            scores = self.model.score_kv(qkv, ckv)
            if not torch.isfinite(scores.reward).all() or not torch.isfinite(scores.gate_logits).all():
                raise ValueError("nonfinite revision scores")
            for j, row in enumerate(rows):
                result.append({
                    "episode": self.members[row], "reward": float(scores.reward[j]),
                    "gate_probabilities": scores.gate_logits[j].sigmoid().tolist(),
                    "required_evidence_valid": bool(scores.required_evidence_valid[j]),
                })
        result.sort(key=lambda r: (-r["reward"], self.archive.entries[r["episode"]]["evidence_sha256"]))
        eligible = [r for r in result if r["required_evidence_valid"]]
        return {
            "text_pool": [self.members[r] for r in first],
            "joint_pool": [self.members[r] for r in recalled], "ranking": result,
            "research_top1": eligible[0]["episode"] if eligible else None,
            "execution_authorized": False, "calibrated": False,
            "selection_rule": "learned revision reward, including its internal trained prior; no post-hoc mixing",
        }
