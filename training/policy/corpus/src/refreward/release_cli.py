"""Offline portable release checks, extraction and cached-feature retrieval."""

import argparse
import json
from pathlib import Path
import shutil

from .frozen_bank import commit_json
from .release_integrity import audit_tar, contained_file, relative_name, verify_tree
from .schema import digest, file_hash


def shard_inventory(dataset):
    dataset = Path(dataset).resolve()
    shards = json.loads(contained_file(dataset, "shards.json").read_text())
    archive = json.loads(contained_file(dataset, "features/portable-archive.json").read_text())
    if (digest({k: v for k, v in archive.items() if k != "sha256"}) != archive["sha256"]
            or shards["source_archive_index"] != archive["source_archive_index"]):
        raise ValueError("shard and portable feature identities disagree")
    features = {relative_name(e["tensor_file"]): e["tensor_sha256"] for e in archive["entries"]}
    if len(features) != len(archive["entries"]):
        raise ValueError("duplicate feature path")
    media, initials, episodes = {}, {}, set()
    with contained_file(dataset, "episodes.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            episode = row["source_episode"]
            if episode in episodes or digest(row["portable_evidence"]) != row["portable_evidence_sha256"]:
                raise ValueError("duplicate episode or evidence identity mismatch")
            episodes.add(episode)
            value = row["portable_evidence"]
            initials[episode] = {value["initial"][k] for k in ("image_path", "original_image_path")}
            for frame in value["process"]:
                for key in ("image", "original_image"):
                    name, sha = relative_name(frame[key + "_path"]), frame[key + "_sha256"]
                    if not name.startswith(f"evidence/episode-{episode:06d}/") or name in media:
                        raise ValueError("media path collision or episode mismatch")
                    media[name] = sha
    if (len(media) != shards["rgb_files"] or len(episodes) != shards["episodes"]
            or episodes != {e["episode_index"] for e in archive["entries"]}
            or any(not names <= media.keys() for names in initials.values())):
        raise ValueError("shard episode/media coverage mismatch")
    return shards, features, media, initials


def unpack_or_audit(dataset, *, output=None, media_episodes=None, all_media=False):
    dataset = Path(dataset).resolve()
    output = Path(output).resolve() if output is not None else None
    if output is not None:
        if output.is_relative_to(dataset) or dataset.is_relative_to(output):
            raise ValueError("extraction output must be outside the immutable dataset")
        output.mkdir(parents=True, exist_ok=False)
    shards, features, media, initials = shard_inventory(dataset)
    selected = set()
    for episode in media_episodes or []:
        if episode not in initials:
            raise ValueError("requested initial evidence episode is absent")
        selected.update(initials[episode])
    report = {}
    for group, parent, expected in (("feature_shards", "features/shards", features),
                                    ("media_shards", "media", media)):
        seen, rows = set(), []
        for row in shards[group]:
            path = contained_file(dataset, parent + "/" + relative_name(row["file"]))
            if file_hash(path) != row["sha256"] or path.stat().st_size != row["bytes"]:
                raise ValueError("shard container checksum mismatch")
            destination = output / "features" if output is not None and group == "feature_shards" else output
            select = None if group == "feature_shards" or all_media else selected
            result = audit_tar(path, expected, seen=seen, output=destination, select=select)
            if result["members"] != row["members"] or result["payload_bytes"] != row["payload_bytes"]:
                raise ValueError("shard member count/size mismatch")
            rows.append(result)
            print(json.dumps({"checked_shard": row["file"], **result}), flush=True)
        if seen != set(expected):
            raise ValueError("sharded members do not cover the exact expected inventory")
        report[group] = {k: sum(r[k] for r in rows) for k in ("members", "payload_bytes", "extracted")}
    if output is not None:
        shutil.copyfile(dataset / "features/portable-archive.json", output / "features/portable-archive.json")
        commit_json(output / "extraction-receipt.json", {
            "schema": "refreward-portable-shard-extraction-v1",
            "source_upload_manifest_sha256": file_hash(dataset / "upload-manifest.json"),
            "initial_episodes": sorted(media_episodes or []), "all_media": all_media,
            "groups": report, "complete": True,
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="verify complete immutable dataset/model file inventories")
    verify.add_argument("--dataset", required=True)
    verify.add_argument("--model", required=True)
    verify.add_argument("--deep", action="store_true", help="also hash every decoded tar member")
    unpack = commands.add_parser("unpack", help="verify all shards; extract features and chosen initial images")
    unpack.add_argument("--dataset", required=True)
    unpack.add_argument("--output", required=True)
    unpack.add_argument("--episode", type=int, action="append", default=[])
    unpack.add_argument("--all-media", action="store_true")
    rank = commands.add_parser("rank", help="offline initial-feature demo, not a robot rollout")
    rank.add_argument("--dataset", required=True)
    rank.add_argument("--features", required=True)
    rank.add_argument("--model", required=True)
    rank.add_argument("--runtime", required=True)
    rank.add_argument("--query-episode", type=int, required=True)
    rank.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    rank.add_argument("--m", type=int, default=256)
    rank.add_argument("--k", type=int, default=100)
    args = parser.parse_args()
    if args.command == "verify":
        result = {}
        for kind in ("dataset", "model"):
            manifest = verify_tree(getattr(args, kind), kind=kind)
            result[kind] = {k: manifest[k] for k in ("sha256", "file_count", "payload_bytes")}
        if args.deep:
            result["shards"] = unpack_or_audit(args.dataset)
    elif args.command == "unpack":
        verify_tree(args.dataset, kind="dataset")
        result = unpack_or_audit(args.dataset, output=args.output,
                                media_episodes=args.episode, all_media=args.all_media)
    else:
        from .portable_archive import PortableArchive
        from .revision_bank import RevisionRetriever, build_revision_bank
        from .revision_public import load_revision_release
        from .runtime import device_setup, remote_only
        device = device_setup(args.device)
        runtime = remote_only(args.runtime)
        archive = PortableArchive(args.features)
        protocol = json.loads(contained_file(args.dataset, "data/protocol.json").read_text())
        model = load_revision_release(args.model, device=device)
        cache = runtime / "candidate-kv"
        key = build_revision_bank(model, archive, protocol, cache)
        selector = RevisionRetriever(model, archive, protocol, cache, key)
        result = selector.rank(archive.features(args.query_episode).initial(),
                               query_episode=args.query_episode, m=args.m, k=args.k)
        result.update(cache_key=key, query_source="offline cached initial-only features",
                      candidate_future_allowed=True, query_future_used=False, teacher_calls=0)
        commit_json(runtime / f"query-{args.query_episode:06d}-m{args.m}-k{args.k}.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
