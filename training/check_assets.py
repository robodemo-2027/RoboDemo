"""Read-only local asset closure check; does not download or start models."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect(root):
    assets = json.loads((ROOT / "training/assets.json").read_text())["assets"]
    results = []
    for asset in assets:
        base = root / asset["directory"]
        missing = [member for member in asset["required"] if not (base / member).exists()]
        results.append({"id": asset["id"], "present": not missing, "missing": missing})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    rows = inspect(args.root)
    print(json.dumps(rows, indent=2))
    raise SystemExit(0 if all(r["present"] for r in rows) else 1)


if __name__ == "__main__":
    main()
