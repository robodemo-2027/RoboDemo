"""Descriptor-bound artifacts for one explicitly owned, independent run.

This storage helper does not authorize a host, run path, dataset or GPU.
The coordinator must create a new run beneath its exact deployment root and
bind request/source/data metadata before opening a model subdirectory here.
All artifact names are flat. A nonblocking writer lock prevents two processes
from managing the same directory. Existing unrelated files are not removed.
"""

from contextlib import contextmanager
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat


class ArtifactError(ValueError):
    pass


def _require(ok, message):
    if not ok:
        raise ArtifactError(message)


def _identity(info):
    return info.st_dev, info.st_ino, info.st_mode


def _stamp(info):
    return _identity(info) + (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _name(name):
    _require(type(name) is str and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name)),
             "Artifact names must be single, canonical relative filenames")
    return name


def _json(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            _require(key not in value, "Duplicate artifact JSON key")
            value[key] = item
        return value

    def bad(value):
        raise ArtifactError("Nonfinite artifact JSON value")

    def number(value):
        result = float(value)
        _require(math.isfinite(result), "Nonfinite artifact JSON number")
        return result

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad, parse_float=number)


class RunArtifacts:
    def __init__(self, directory):
        raw = os.fspath(directory)
        _require(type(raw) is str and raw.startswith("/") and raw != "/" and str(Path(raw)) == raw
                 and ".." not in Path(raw).parts, "Run directory must be canonical and absolute")
        self.root = Path(raw)
        self._bindings, self._descriptors = [], []
        self._fd = self._lock = None
        try:
            parent = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            self._descriptors.append(parent)
            for component in self.root.parts[1:]:
                fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                             dir_fd=parent)
                self._descriptors.append(fd)
                self._bindings.append((parent, component, fd, _identity(os.fstat(fd))))
                parent = fd
            self._fd = parent
            self._lock = os.open(".writer.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC,
                                 0o600, dir_fd=self._fd)
            lock_info = os.fstat(self._lock)
            _require(stat.S_ISREG(lock_info.st_mode) and lock_info.st_nlink == 1,
                     "Writer lock must be a regular file without external hard links")
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._verify_directory()
        except BaseException:
            self.close()
            raise

    def _verify_directory(self):
        _require(self._fd is not None and self._lock is not None, "Artifact directory is closed")
        for parent, name, fd, identity in self._bindings:
            _require(_identity(os.stat(name, dir_fd=parent, follow_symlinks=False))
                     == _identity(os.fstat(fd)) == identity,
                     "Owned artifact directory binding changed")
        lock_name = os.stat(".writer.lock", dir_fd=self._fd, follow_symlinks=False)
        _require(_identity(lock_name) == _identity(os.fstat(self._lock)),
                 "Owned writer-lock binding changed")

    def close(self):
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None
        for fd in reversed(self._descriptors):
            os.close(fd)
        self._descriptors = []
        self._fd = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def exists(self, name):
        _name(name)
        self._verify_directory()
        try:
            info = os.stat(name, dir_fd=self._fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        _require(stat.S_ISREG(info.st_mode), "Artifact must be a regular, nonsymlink file")
        self._verify_directory()
        return True

    @contextmanager
    def _opened(self, name):
        _name(name)
        self._verify_directory()
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                     dir_fd=self._fd)
        try:
            before = os.fstat(fd)
            _require(stat.S_ISREG(before.st_mode), "Artifact must be a regular file")
            yield fd, before
            self._verify_directory()
            _require(_stamp(os.fstat(fd)) == _stamp(before)
                     == _stamp(os.stat(name, dir_fd=self._fd, follow_symlinks=False)),
                     "Artifact changed during reading")
        finally:
            os.close(fd)

    def read_bytes(self, name, expected=None):
        if expected is not None:
            _require(type(expected) is str and bool(re.fullmatch(r"[0-9a-f]{64}", expected)),
                     "Expected artifact hash must be canonical SHA256")
        with self._opened(name) as (fd, before):
            remaining, chunks = before.st_size, []
            while remaining:
                block = os.read(fd, min(remaining, 1024 * 1024))
                _require(bool(block), "Artifact was truncated during reading")
                chunks.append(block)
                remaining -= len(block)
            _require(not os.read(fd, 1), "Artifact grew during reading")
            raw = b"".join(chunks)
            _require(expected is None or _sha(raw) == expected, "Artifact checksum differs")
            return raw

    def read_json(self, name):
        return _json(self.read_bytes(name))

    def _publish(self, name, raw, *, immutable):
        _name(name)
        _require(type(raw) is bytes and type(immutable) is bool, "Explicit bytes/write mode required")
        self._verify_directory()
        temporary = ".partial-" + secrets.token_hex(16)
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=self._fd)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            self._verify_directory()
            if immutable:
                try:
                    os.link(temporary, name, src_dir_fd=self._fd, dst_dir_fd=self._fd,
                            follow_symlinks=False)
                except FileExistsError:
                    _require(self.read_bytes(name) == raw, "Immutable artifact already differs")
            else:
                if self.exists(name):
                    _require(os.stat(name, dir_fd=self._fd, follow_symlinks=False).st_nlink == 1,
                             "Mutable artifact must not have external hard links")
                os.replace(temporary, name, src_dir_fd=self._fd, dst_dir_fd=self._fd)
            self._verify_directory()
            os.fsync(self._fd)
            return {"path": name, "sha256": _sha(raw)}
        finally:
            try:
                os.unlink(temporary, dir_fd=self._fd)
            except FileNotFoundError:
                pass

    def write_json(self, name, value, *, immutable=False):
        _require(_name(name).endswith(".json"), "JSON artifact requires a .json filename")
        raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        return self._publish(name, raw, immutable=immutable)

    def _reference(self, ref, suffix):
        _require(type(ref) is dict and set(ref) == {"path", "sha256"},
                 "Checkpoint reference requires exactly path and sha256")
        _name(ref["path"])
        _require(ref["path"].endswith(suffix), "Wrong checkpoint format")
        _require(type(ref["sha256"]) is str and bool(re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])),
                 "Checkpoint reference requires a canonical SHA256")
        return self.read_bytes(ref["path"], ref["sha256"])

    def save_model(self, name, model):
        _require(_name(name).endswith(".safetensors"), "Model requires safetensors format")
        from safetensors.torch import save
        raw = save({key: value.detach().cpu().contiguous()
                    for key, value in model.state_dict().items()})
        return self._publish(name, raw, immutable=True)

    def save_state(self, name, state):
        _require(_name(name).endswith(".pt"), "Resume state requires .pt format")
        import torch
        buffer = io.BytesIO()
        torch.save(state, buffer)
        return self._publish(name, buffer.getvalue(), immutable=True)

    def load_state(self, ref):
        raw = self._reference(ref, ".pt")
        import torch
        return torch.load(io.BytesIO(raw), map_location="cuda:0", weights_only=True)

    def load_model(self, ref, model):
        raw = self._reference(ref, ".safetensors")
        from safetensors.torch import load
        model.load_state_dict(load(raw))

    def finalize_model(self, ref):
        raw = self._reference(ref, ".safetensors")
        return self._publish("best.safetensors", raw, immutable=True)
