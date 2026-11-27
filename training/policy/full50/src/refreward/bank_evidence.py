"""Atomic production RGB evidence from the audited inventory, without duplicate mask files."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .preprocessing import letterbox, sample_indices
from .schema import CandidateEvidence, Frame, digest, file_hash

EVIDENCE_VERSION = "refreward-bank-rgb-v1-png1-reconstructed-masks"


def source_stat(path):
    stat = Path(path).stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def audit_record(audit_root, grouping, index, data):
    sha = grouping["records"][str(index)]
    record = json.loads((Path(audit_root) / "objects" / f"{sha}.json").read_text())
    if digest(record) != sha or record["episode_index"] != index:
        raise ValueError("audited episode record changed")
    video, parquet = data.paths(index)
    if record["fingerprint"] != {"video": source_stat(video), "parquet": source_stat(parquet)}:
        raise ValueError("source stat changed since full-content audit; do not reuse its hashes")
    return record


def prepare_evidence(data, index, record, root, *, reusable=None):
    row = data.by_index[index]
    if len(row["tasks"]) != 1:
        raise ValueError("ambiguous instruction")
    if reusable is not None:
        evidence = reusable
        if (evidence.video_sha256 != record["video_sha256"] or evidence.instruction != row["tasks"][0]
                or evidence.camera_group != f"robodojo-cam-high-v1:{data.dataset_hash[:16]}"
                or [f.source_index for f in evidence.process] != sample_indices(row["length"])):
            raise ValueError("historical RGB evidence does not match audited source")
        import pyarrow.parquet as pq
        _, parquet = data.paths(index)
        times = np.asarray(pq.read_table(parquet, columns=["timestamp"], use_threads=False)["timestamp"].to_numpy(),
                           dtype=np.float64)
        if len(times) != row["length"] or np.any(np.diff(times) <= 0):
            raise ValueError("reused evidence source timeline changed")
        for frame in evidence.process:
            tau = float((times[frame.source_index] - times[0]) / max(1e-12, times[-1] - times[0]))
            if frame.timestamp != float(times[frame.source_index]) or frame.normalized_time != tau:
                raise ValueError("reused evidence sampled/normalized times differ from source")
        return evidence, {"reused_existing_rgb": True, "generated_bytes": 0}
    root = Path(root)
    target = root / f"episode-{index:06d}"
    binding = {"version": EVIDENCE_VERSION, "audit_record_sha256": digest(record),
               "instruction": row["tasks"][0], "dataset_sha256": data.dataset_hash}
    if target.exists():
        saved = json.loads((target / "evidence.json").read_text())
        if saved["binding"] != binding:
            raise ValueError("committed RGB evidence dependencies changed")
        return CandidateEvidence.model_validate(saved["evidence"]), {
            "reused_existing_rgb": True, "generated_bytes": 0}
    import av
    import pyarrow.parquet as pq
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".partial-{index}-", dir=root))
    try:
        video, parquet = data.paths(index)
        table = pq.read_table(parquet, columns=["timestamp", "frame_index", "episode_index"], use_threads=False)
        timestamps = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
        if (len(timestamps) != row["length"]
                or not np.array_equal(table["frame_index"].to_numpy(), np.arange(len(timestamps)))
                or not np.all(table["episode_index"].to_numpy() == index)
                or np.any(np.diff(timestamps) <= 0)):
            raise ValueError("source trajectory frame/time/identity mismatch")
        selected = sample_indices(len(timestamps))
        frames, count = [], 0
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "NONE"
            for count, decoded in enumerate(container.decode(stream), start=1):
                source_index = count - 1
                if source_index not in selected:
                    continue
                if decoded.time is None or abs(float(decoded.time) - timestamps[source_index]) > .51 / data.info["fps"]:
                    raise ValueError("sampled video/trajectory time mismatch")
                original = decoded.to_image().convert("RGB")
                if original.size != (640, 480):
                    raise ValueError("audited camera resolution changed")
                canonical, _, transform = letterbox(original, 448)
                source_name, canonical_name = f"source-{source_index:06d}.png", f"qwen-{source_index:06d}.png"
                original.save(temporary / source_name, compress_level=1)
                canonical.save(temporary / canonical_name, compress_level=1)
                tau = float((timestamps[source_index] - timestamps[0]) / max(1e-12, timestamps[-1] - timestamps[0]))
                frames.append(Frame(
                    frame_id=f"frame-{source_index:06d}", source_index=source_index,
                    timestamp=float(timestamps[source_index]), normalized_time=tau,
                    image_path=str(target / canonical_name), image_sha256=file_hash(temporary / canonical_name),
                    original_image_path=str(target / source_name),
                    original_image_sha256=file_hash(temporary / source_name),
                    width=448, height=448, source_width=640, source_height=480, letterbox=transform.to_dict()))
        if count != row["length"] or len(frames) != len(selected):
            raise ValueError("full decode length differs from audited inventory")
        if record["fingerprint"] != {"video": source_stat(video), "parquet": source_stat(parquet)}:
            raise ValueError("source changed during evidence preparation")
        instruction = row["tasks"][0]
        evidence = CandidateEvidence(
            instruction=instruction, instruction_sha256=hashlib.sha256(instruction.encode()).hexdigest(),
            camera_group=f"robodojo-cam-high-v1:{data.dataset_hash[:16]}",
            initial=frames[0], process=frames, video_sha256=record["video_sha256"])
        generated_bytes = sum(p.stat().st_size for p in temporary.iterdir())
        saved = {"binding": binding, "evidence": evidence.model_dump(),
                 "decoded_frames": count, "sampled_frames": len(frames),
                 "masks": "reconstruct from exact Frame.letterbox; no per-frame .npy",
                 "source_hash_reuse": "prior full-content audit + unchanged size/mtime_ns/inode",
                 "generated_rgb_bytes": generated_bytes}
        (temporary / "evidence.json").write_text(json.dumps(saved, sort_keys=True, indent=2))
        for path in temporary.iterdir():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
        os.rename(temporary, target)
        fd = os.open(root, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return evidence, {"reused_existing_rgb": False, "generated_bytes": generated_bytes}
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
