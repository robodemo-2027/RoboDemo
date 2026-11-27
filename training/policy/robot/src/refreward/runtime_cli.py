"""Local JSONL request stream for a long-lived RefReward process; no HTTP service."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

from .runtime_loader import load_runtime


def parse_request(line, *, cached_allowed=False):
    if len(line.encode("utf-8")) > 65536:
        raise ValueError("request exceeds 64 KiB")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise ValueError("one JSON request object required")
    kind = value.get("kind")
    common = {"kind", "request_id", "m", "k", "method"}
    required = {"kind", "request_id"}
    if kind == "initial_rgb":
        required |= {"instruction", "image", "camera_group"}
    elif kind == "cached_initial" and cached_allowed:
        required |= {"query_episode"}
    else:
        raise ValueError("initial_rgb request required; cached inputs need explicit audit mode")
    if not required <= value.keys() or set(value) - (common | required):
        raise ValueError("missing fields or forbidden extra/future query input")
    if kind == "initial_rgb" and any(not isinstance(value[k], str)
                                      for k in ("instruction", "image", "camera_group")):
        raise ValueError("instruction, image path and camera identity must be strings")
    if kind == "cached_initial" and (type(value["query_episode"]) is not int or value["query_episode"] < 0):
        raise ValueError("cached query episode must be a nonnegative integer")
    return value


def dispatch(session, request):
    options = {k: request[k] for k in ("request_id", "m", "k", "method") if k in request}
    if request["kind"] == "initial_rgb":
        with Image.open(Path(request["image"])) as image:
            image.load()
            return session.select_rgb(
                request["instruction"], image, camera_group=request["camera_group"], **options)
    episode = request["query_episode"]
    if episode not in session.retriever.archive.entries:
        raise ValueError("unknown cached audit query episode")
    query = session.retriever.archive.features(episode).initial()
    return session.select_features(query, query_episode=episode, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "dataset", "features", "runtime", "requests",
                 "expected-model-manifest", "expected-dataset-manifest"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--catalog")
    parser.add_argument("--expected-catalog")
    parser.add_argument("--joint-root")
    parser.add_argument("--eef-root")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--cached-audit-only", action="store_true",
                        help="do not load encoders; only for clearly identified cached-input QA")
    parser.add_argument("--input", help="JSONL file, otherwise stdin; one request per line")
    args = parser.parse_args()
    source_roots = {label: root for label, root in (("joint", args.joint_root), ("eef", args.eef_root))
                    if root is not None}
    session, setup = load_runtime(
        model=args.model, dataset=args.dataset, features=args.features,
        runtime=args.runtime, requests=args.requests,
        expected_model_manifest=args.expected_model_manifest,
        expected_dataset_manifest=args.expected_dataset_manifest,
        catalog=args.catalog, expected_catalog=args.expected_catalog,
        dataset_roots=source_roots or None, device=args.device,
        with_encoders=not args.cached_audit_only, chunk_size=args.chunk_size)
    print(json.dumps({"event": "ready", "initialization": setup}), file=sys.stderr, flush=True)
    stream = open(args.input, encoding="utf-8") if args.input is not None else sys.stdin
    line_number = 0
    while True:
        line = stream.readline(65537)
        if not line:
            break
        line_number += 1
        if not line.strip():
            continue
        request = parse_request(line, cached_allowed=args.cached_audit_only)
        if args.cached_audit_only and request["kind"] != "cached_initial":
            raise ValueError("cached audit process does not have initial encoders")
        result = dispatch(session, request)
        print(json.dumps({"line": line_number, "result": result}, allow_nan=False), flush=True)
    if stream is not sys.stdin:
        stream.close()


if __name__ == "__main__":
    main()
