"""Rank one initial RGB observation with the unchanged frozen selected model."""

import argparse
import json
from pathlib import Path
import time

from PIL import Image
import torch

from .frozen_bank import commit_json
from .portable_archive import PortableArchive
from .portable_encoders import load_release_extractors
from .portable_observation import prepare_observation
from .release_integrity import contained_file
from .revision_bank import RevisionRetriever, build_revision_bank
from .revision_public import load_revision_release
from .runtime import device_setup, remote_only
from .schema import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--query-output", required=True)
    parser.add_argument("--instruction-file", required=True, help="UTF-8 text, preserved verbatim")
    parser.add_argument("--image", required=True, help="one upright RGB initial camera observation")
    parser.add_argument("--camera-group", required=True)
    parser.add_argument("--query-episode", type=int, help="only for exact cached-feature evaluation parity")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    device = device_setup(args.device)
    model_root = Path(args.model).resolve()
    runtime, query_output = remote_only(args.runtime), remote_only(args.query_output)
    dataset = Path(args.dataset).resolve()
    if any(query_output.is_relative_to(root) or runtime.is_relative_to(root) for root in (model_root, dataset)):
        raise ValueError("runtime/query artifacts must not modify immutable release trees")
    if query_output.exists():
        raise ValueError("query output already exists")
    instruction = Path(args.instruction_file).read_text(encoding="utf-8")
    with Image.open(args.image) as original:
        original.load()
        evidence = prepare_observation(instruction, original, args.camera_group, query_output)
    archive = PortableArchive(args.features)
    protocol = json.loads(contained_file(dataset, "data/protocol.json").read_text())
    model = load_revision_release(model_root, device=device)
    started = time.perf_counter()
    cache = runtime / "candidate-kv"
    key = build_revision_bank(model, archive, protocol, cache)
    retriever = RevisionRetriever(model, archive, protocol, cache, key)
    cache_seconds = time.perf_counter() - started
    started = time.perf_counter()
    encoder = load_release_extractors(model_root, runtime / "encoder-snapshots",
                                      device=device, dtype=torch.bfloat16)
    if evidence.camera_group != encoder.provenance.camera_group:
        raise ValueError("initial camera differs from the frozen feature-bank provenance")
    if device.type == "cuda":
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    query = encoder.initial(evidence).to("cpu", torch.float16)
    if device.type == "cuda":
        torch.cuda.synchronize()
    encoded = time.perf_counter()
    result = retriever.rank(query, query_episode=args.query_episode, m=args.m, k=args.k)
    if device.type == "cuda":
        torch.cuda.synchronize()
    finished = time.perf_counter()
    result.update(
        schema="refreward-initial-rgb-research-ranking-v1",
        checkpoint_sha256=file_hash(model_root / "model/best.safetensors"),
        query_evidence_record_sha256=file_hash(query_output / "initial-evidence.json"),
        cache_key=key, input_frames=1, query_future_used=False, teacher_calls=0,
        encoder_weights_frozen=True, reward_weights_frozen=True, training_performed=False,
        execution_authorized=False, control_success_measured=False,
        query_encoder_ms=1000 * (encoded - started),
        retrieval_ms=1000 * (finished - encoded),
        query_encode_and_rank_ms=1000 * (finished - started),
        one_time_cache_build_or_verify_seconds=cache_seconds, one_time_encoder_load_seconds=load_seconds,
        timing_scope="one cold query, excluding input PNG materialization, loading and cache construction",
        ranking_entry_source="original instruction and one initial RGB image")
    commit_json(query_output / "ranking.json", result)
    print(json.dumps({key: result[key] for key in (
        "research_top1", "execution_authorized", "teacher_calls",
        "query_encode_and_rank_ms", "one_time_encoder_load_seconds")}), flush=True)


if __name__ == "__main__":
    main()
