"""Strict integrity boundaries for portable, immutable dataset/model trees."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from .schema import digest, file_hash


def relative_name(name):
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        raise ValueError("invalid portable path")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != name or name == ".":
        raise ValueError("noncanonical portable path")
    return name


def contained_file(root, name):
    root = Path(root).resolve()
    path = root / relative_name(name)
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("portable file absent or outside root")
    current = path
    while current != root:
        if current.is_symlink():
            raise ValueError("portable trees must not contain symlinks")
        current = current.parent
    return path


def verify_tree(root, *, kind=None):
    root = Path(root).resolve()
    manifest = json.loads(contained_file(root, "upload-manifest.json").read_text())
    body = {k: v for k, v in manifest.items() if k != "sha256"}
    if (digest(body) != manifest["sha256"]
            or manifest["schema"] != "refreward-hub-upload-manifest-v1"
            or manifest["private_required"] is not True
            or (kind is not None and manifest["kind"] != kind)):
        raise ValueError("release upload manifest identity mismatch")
    rows = manifest["files"]
    names = [relative_name(r["path"]) for r in rows]
    if len(names) != len(set(names)) or "upload-manifest.json" in names:
        raise ValueError("release manifest contains duplicate or recursive members")
    paths = list(root.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("release contains a symlink")
    actual = {p.relative_to(root).as_posix() for p in paths if p.is_file()}
    if actual != set(names) | {"upload-manifest.json"}:
        raise ValueError("release file inventory differs from manifest")
    for row in rows:
        path = contained_file(root, row["path"])
        if path.stat().st_size != row["bytes"] or file_hash(path) != row["sha256"]:
            raise ValueError("release file checksum or size mismatch")
    if len(rows) != manifest["file_count"] or sum(r["bytes"] for r in rows) != manifest["payload_bytes"]:
        raise ValueError("release aggregate size/count mismatch")
    return manifest


def audit_tar(path, expected, *, seen=None, output=None, select=None):
    """Stream regular members, verify source hashes, and optionally extract a subset."""
    seen = set() if seen is None else seen
    root = Path(output).resolve() if output is not None else None
    selected = None if select is None else set(select)
    count, payload, extracted = 0, 0, 0
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            name = relative_name(member.name)
            if not member.isfile() or member.linkname or name in seen or name not in expected:
                raise ValueError("unexpected, duplicate or nonregular tar member")
            seen.add(name)
            target = None
            stream = None
            if root is not None and (selected is None or name in selected):
                target = root / name
                if not target.resolve().is_relative_to(root):
                    raise ValueError("tar extraction outside output root")
                current = target.parent
                while current != root:
                    if current.is_symlink():
                        raise ValueError("tar extraction parent is a symlink")
                    current = current.parent
                target.parent.mkdir(parents=True, exist_ok=True)
                stream = target.open("xb")
            sha, size = hashlib.sha256(), 0
            try:
                source = archive.extractfile(member)
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    sha.update(block)
                    size += len(block)
                    if stream is not None:
                        stream.write(block)
            finally:
                if stream is not None:
                    stream.close()
            if size != member.size or sha.hexdigest() != expected[name]:
                raise ValueError("tar member source checksum mismatch; output is incomplete")
            count += 1
            payload += size
            extracted += target is not None
    return {"members": count, "payload_bytes": payload, "extracted": extracted}
