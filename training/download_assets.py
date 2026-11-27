"""Download pinned HF assets directly to a research server, never via the Mac."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--only", nargs="+", help="Asset IDs; omit to obtain every listed asset")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    assets = json.loads((ROOT / "training/assets.json").read_text())["assets"]
    if args.only:
        unknown = set(args.only) - {a["id"] for a in assets}
        if unknown:
            parser.error(f"Unknown asset IDs: {sorted(unknown)}")
        assets = [a for a in assets if a["id"] in args.only]
    if args.list:
        print(json.dumps(assets, indent=2))
        return
    from huggingface_hub import snapshot_download
    for asset in assets:
        destination = args.root.resolve() / asset["directory"]
        print(f"Downloading {asset['id']} to {destination}", flush=True)
        snapshot_download(repo_id=asset["repo_id"], repo_type=asset["repo_type"],
                          revision=asset["revision"], local_dir=destination,
                          allow_patterns=asset.get("allow_patterns"),
                          max_workers=2)


if __name__ == "__main__":
    main()
