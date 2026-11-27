#!/usr/bin/env python3
"""Build ``steps_data_index_relative.pkl`` from the ordinary steps cache.

The ordinary ``steps_data_index.pkl`` remains untouched and remains the cache
used when relative actions are disabled. Its already-filtered steps are the
candidate set here, so language, subtask, pause-frame, and pose-outlier policy
are inherited exactly. This tool only removes candidates whose camera window
is unsafe for moving-camera relative EEF conversion.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from functools import lru_cache

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

if __package__ in (None, ""):
    repo_root = Path(__file__).resolve().parents[4]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

from demottt._vendor.starvla.dataloader.gr00t_lerobot.relative_action_stats.camera_quality import (
    CAMERA_FILTER_VERSION,
    CameraFilterConfig,
    evaluate_camera_trajectory,
    invalid_camera_windows,
)


@dataclass(frozen=True)
class EpisodeSlice:
    ordinal: int
    episode_index: int
    source_offset: int
    candidate_count: int
    parquet_path: str


@dataclass(frozen=True)
class WriteSlice:
    episode: EpisodeSlice
    output_offset: int
    expected_count: int


def _dense_column(table: Any, column: str) -> np.ndarray:
    values = table[column].combine_chunks().to_numpy(zero_copy_only=False)
    if values.dtype == object and len(values):
        first = values[0]
        if isinstance(first, (np.ndarray, list, tuple)):
            return np.stack([np.asarray(value) for value in values])
    return np.asarray(values)


def _camera_spec(dataset_root: Path) -> tuple[str, int, int]:
    with (dataset_root / "meta" / "modality.json").open() as stream:
        modality = json.load(stream)
    raw = modality.get("action", {}).get("camera_pos")
    if raw is None:
        raise KeyError(
            f"{dataset_root}: meta/modality.json has no action.camera_pos"
        )
    start, end = int(raw.get("start", 0)), int(raw["end"])
    if end - start != 7:
        raise ValueError(
            f"action.camera_pos must be 7D xyz+quat_xyzw, got [{start}:{end}]"
        )
    return raw.get("original_key", "camera_pos"), start, end


@lru_cache(maxsize=8)
def _dataset_layout(dataset_root: Path) -> tuple[int, str]:
    with (dataset_root / "meta" / "info.json").open() as stream:
        info = json.load(stream)
    chunk_size = int(info.get("chunks_size", 1000))
    pattern = info.get(
        "data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    )
    return chunk_size, pattern


def _parquet_path(dataset_root: Path, episode_index: int) -> Path:
    chunk_size, pattern = _dataset_layout(dataset_root)
    return dataset_root / pattern.format(
        episode_chunk=episode_index // chunk_size,
        episode_index=episode_index,
    )


def _episode_slices(
    source_steps: np.ndarray,
    dataset_root: Path,
) -> list[EpisodeSlice]:
    if source_steps.ndim != 2 or source_steps.shape[1] != 2:
        raise ValueError(f"steps must have shape (N, 2), got {source_steps.shape}")
    if source_steps.dtype.kind not in "iu":
        raise TypeError(f"steps must be integral, got {source_steps.dtype}")
    if len(source_steps) == 0:
        return []
    # Find episode boundaries in bounded-memory chunks. A full np.diff over a
    # multi-billion-row cache would temporarily allocate several extra GiB.
    boundary_parts: list[np.ndarray] = [np.array([0], dtype=np.int64)]
    chunk_size = 10_000_000
    for begin in range(0, len(source_steps), chunk_size):
        end = min(len(source_steps), begin + chunk_size)
        block = source_steps[begin:end]
        if (block < 0).any():
            raise ValueError("steps contain negative episode/base indices")
        if len(block) > 1 and (np.diff(block[:, 0]) < 0).any():
            raise ValueError("source steps must be ordered by episode_index")
        if begin and int(source_steps[begin, 0]) < int(source_steps[begin - 1, 0]):
            raise ValueError("source steps must be ordered by episode_index")
    for begin in range(1, len(source_steps), chunk_size):
        end = min(len(source_steps), begin + chunk_size)
        changes = np.flatnonzero(
            source_steps[begin:end, 0] != source_steps[begin - 1 : end - 1, 0]
        )
        if len(changes):
            boundary_parts.append(changes.astype(np.int64) + begin)
    boundary_parts.append(np.array([len(source_steps)], dtype=np.int64))
    boundaries = np.concatenate(boundary_parts)
    episodes: list[EpisodeSlice] = []
    for ordinal, (begin, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        episode_index = int(source_steps[begin, 0])
        bases = source_steps[begin:end, 1]
        if len(bases) > 1 and (np.diff(bases) <= 0).any():
            raise ValueError(
                f"episode {episode_index}: source base indices are not strictly increasing"
            )
        path = _parquet_path(dataset_root, episode_index)
        if not path.is_file():
            raise FileNotFoundError(path)
        episodes.append(
            EpisodeSlice(
                ordinal=ordinal,
                episode_index=episode_index,
                source_offset=int(begin),
                candidate_count=int(end - begin),
                parquet_path=str(path),
            )
        )
    return episodes


def _read_camera_quality(
    episode: EpisodeSlice,
    camera_column: str,
    camera_start: int,
    camera_end: int,
    config: CameraFilterConfig,
):
    schema = set(pq.ParquetFile(episode.parquet_path).schema_arrow.names)
    if camera_column not in schema:
        raise KeyError(f"{episode.parquet_path}: missing {camera_column!r}")
    columns = [camera_column]
    if "timestamp" in schema:
        columns.append("timestamp")
    table = pq.read_table(episode.parquet_path, columns=columns, use_threads=False)
    camera_raw = _dense_column(table, camera_column)
    if camera_raw.ndim == 1:
        camera_raw = camera_raw.reshape(-1, 1)
    if camera_end > camera_raw.shape[1]:
        raise ValueError(
            f"{episode.parquet_path}: {camera_column} width={camera_raw.shape[1]}, "
            f"cannot slice [{camera_start}:{camera_end}]"
        )
    camera = np.asarray(camera_raw[:, camera_start:camera_end], dtype=np.float64)
    timestamps = (
        np.asarray(_dense_column(table, "timestamp"), dtype=np.float64).reshape(-1)
        if "timestamp" in columns
        else None
    )
    quality = evaluate_camera_trajectory(camera, timestamps, config)
    return quality, table.num_rows


def _filter_episode(
    source_raw_path: str,
    total_candidates: int,
    episode: EpisodeSlice,
    action_offsets: np.ndarray,
    reference_offset: int,
    camera_column: str,
    camera_start: int,
    camera_end: int,
    config: CameraFilterConfig,
) -> tuple[np.ndarray, dict[str, int]]:
    source = np.memmap(
        source_raw_path,
        mode="r",
        dtype=np.int64,
        shape=(total_candidates, 2),
    )
    begin = episode.source_offset
    end = begin + episode.candidate_count
    rows = source[begin:end]
    starts = np.asarray(rows[:, 1], dtype=np.int64)
    quality, episode_length = _read_camera_quality(
        episode, camera_column, camera_start, camera_end, config
    )
    if len(starts) and int(starts[-1]) >= episode_length:
        raise IndexError(
            f"episode {episode.episode_index}: base={int(starts[-1])} >= "
            f"length={episode_length}"
        )
    bad, window_counts = invalid_camera_windows(
        quality,
        starts,
        reference_offset,
        action_offsets,
        config,
        clip_to_episode=True,
    )
    counts = {
        "episodes": 1,
        "candidate_steps": len(starts),
        "kept_steps": int((~bad).sum()),
        **quality.counts(),
        **window_counts,
    }
    return ~bad, counts


def _merge_counts(target: dict[str, int], source: dict[str, int]) -> None:
    for key, value in source.items():
        target[key] = target.get(key, 0) + int(value)


def _count_batch(args: tuple[Any, ...]) -> list[tuple[int, int, dict[str, int]]]:
    (
        source_raw_path,
        total_candidates,
        episodes,
        action_offsets,
        reference_offset,
        camera_column,
        camera_start,
        camera_end,
        config,
    ) = args
    results = []
    for episode in episodes:
        keep, counts = _filter_episode(
            source_raw_path,
            total_candidates,
            episode,
            action_offsets,
            reference_offset,
            camera_column,
            camera_start,
            camera_end,
            config,
        )
        results.append((episode.ordinal, int(keep.sum()), counts))
    return results


def _write_batch(args: tuple[Any, ...]) -> tuple[int, int]:
    (
        source_raw_path,
        output_raw_path,
        total_candidates,
        total_output,
        items,
        action_offsets,
        reference_offset,
        camera_column,
        camera_start,
        camera_end,
        config,
    ) = args
    source = np.memmap(
        source_raw_path,
        mode="r",
        dtype=np.int64,
        shape=(total_candidates, 2),
    )
    output = np.memmap(
        output_raw_path,
        mode="r+",
        dtype=np.int64,
        shape=(total_output, 2),
    )
    written = 0
    for item in items:
        episode = item.episode
        keep, _ = _filter_episode(
            source_raw_path,
            total_candidates,
            episode,
            action_offsets,
            reference_offset,
            camera_column,
            camera_start,
            camera_end,
            config,
        )
        if int(keep.sum()) != item.expected_count:
            raise RuntimeError(
                f"episode {episode.episode_index}: camera selection changed "
                f"between passes ({int(keep.sum())} != {item.expected_count})"
            )
        begin = episode.source_offset
        rows = source[begin : begin + episode.candidate_count][keep]
        end = item.output_offset + len(rows)
        output[item.output_offset:end] = rows
        written += len(rows)
    output.flush()
    return len(items), written


def _batches(values: list[Any], batch_size: int) -> list[list[Any]]:
    return [values[index : index + batch_size] for index in range(0, len(values), batch_size)]


def _backup(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}.pre_camera_filter.{stamp}{path.suffix}")
    counter = 1
    while backup.exists():
        backup = path.with_name(
            f"{path.stem}.pre_camera_filter.{stamp}.{counter}{path.suffix}"
        )
        counter += 1
    shutil.copy2(path, backup)
    return backup


def _write_pickle_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_relative_cache(args: argparse.Namespace) -> Path:
    root = args.dataset_root.resolve()
    source_path = (
        args.source_cache.resolve()
        if args.source_cache
        else root / "meta" / "steps_data_index.pkl"
    )
    output_path = (
        args.output_path.resolve()
        if args.output_path
        else root / "meta" / "steps_data_index_relative.pkl"
    )
    if source_path == output_path:
        raise ValueError("source and relative output cache paths must differ")
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"{output_path} exists; pass --overwrite")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = CameraFilterConfig(
        quaternion_norm_tolerance=args.quaternion_norm_tolerance,
        minimum_quaternion_norm=args.minimum_quaternion_norm,
        maximum_translation_per_step_m=args.maximum_translation_per_step_m,
        maximum_rotation_per_step_deg=args.maximum_rotation_per_step_deg,
        maximum_linear_speed_mps=args.maximum_linear_speed_mps,
        maximum_angular_speed_deg_s=args.maximum_angular_speed_deg_s,
        maximum_window_translation_m=args.maximum_window_translation_m,
    )
    action_offsets = (
        np.arange(args.action_horizon, dtype=np.int64)
        * args.temporal_downsample_stride
        + args.action_index_shift
    )
    camera_column, camera_start, camera_end = _camera_spec(root)
    temporary_root = args.tmp_dir.resolve() if args.tmp_dir else output_path.parent
    temporary_root.mkdir(parents=True, exist_ok=True)
    source_raw = temporary_root / f".{root.name}.relative-source.{os.getpid()}.raw"
    output_raw = temporary_root / f".{root.name}.relative-output.{os.getpid()}.raw"
    lock_path = output_path.with_name(f".{output_path.name}.lock")
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"another builder appears active: {lock_path}") from exc
    os.close(lock_fd)

    backup_path = None
    try:
        with source_path.open("rb") as stream:
            source_payload = pickle.load(stream)
        if not isinstance(source_payload, dict) or "steps" not in source_payload:
            raise ValueError(f"{source_path}: not a JoyRA steps cache")
        source_steps = np.asarray(source_payload.pop("steps"), dtype=np.int64)
        source_total_steps = len(source_steps)
        source_steps.tofile(source_raw)
        del source_steps
        gc.collect()
        source_map = np.memmap(
            source_raw,
            mode="r",
            dtype=np.int64,
            shape=(source_total_steps, 2),
        )
        episodes = _episode_slices(source_map, root)
        if args.max_episodes is not None:
            if args.output_path is None:
                raise ValueError("--max-episodes requires --output-path")
            episodes = episodes[: args.max_episodes]
        total_candidates = sum(item.candidate_count for item in episodes)
        del source_map
        if not episodes:
            raise ValueError("source cache has no selected episode steps")

        workers = max(1, min(args.workers, len(episodes)))
        batches = _batches(episodes, args.batch_size)
        worker_args = [
            (
                str(source_raw),
                total_candidates,
                batch,
                action_offsets,
                args.reference_offset,
                camera_column,
                camera_start,
                camera_end,
                config,
            )
            for batch in batches
        ]
        counts = np.zeros(len(episodes), dtype=np.int64)
        totals: dict[str, int] = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_count_batch, item) for item in worker_args]
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="camera cache count"
            ):
                for ordinal, kept, episode_counts in future.result():
                    counts[ordinal] = kept
                    _merge_counts(totals, episode_counts)
        total_output = int(counts.sum())
        if totals.get("candidate_steps") != total_candidates:
            raise RuntimeError(
                f"counted {totals.get('candidate_steps')} candidates, "
                f"expected {total_candidates}"
            )

        offsets = np.zeros(len(episodes), dtype=np.int64)
        if len(offsets) > 1:
            np.cumsum(counts[:-1], out=offsets[1:])
        write_items = [
            WriteSlice(episode, int(offsets[i]), int(counts[i]))
            for i, episode in enumerate(episodes)
        ]
        with output_raw.open("wb") as stream:
            stream.truncate(total_output * 2 * np.dtype(np.int64).itemsize)
        written = 0
        if total_output:
            write_batches = _batches(write_items, args.batch_size)
            write_args = [
                (
                    str(source_raw),
                    str(output_raw),
                    total_candidates,
                    total_output,
                    batch,
                    action_offsets,
                    args.reference_offset,
                    camera_column,
                    camera_start,
                    camera_end,
                    config,
                )
                for batch in write_batches
            ]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_write_batch, item) for item in write_args]
                for future in tqdm(
                    as_completed(futures), total=len(futures), desc="camera cache write"
                ):
                    _, batch_written = future.result()
                    written += batch_written
        if written != total_output:
            raise RuntimeError(f"write pass produced {written}/{total_output} rows")

        output_steps = (
            np.memmap(
                output_raw,
                mode="r",
                dtype=np.int64,
                shape=(total_output, 2),
            )
            if total_output
            else np.empty((0, 2), dtype=np.int64)
        )
        output_payload = {
            **source_payload,
            "steps": np.asarray(output_steps),
            "total_steps": total_output,
            "computed_timestamp": datetime.now().isoformat(),
            "relative_camera_filter": {
                **config.to_dict(),
                "source_cache": str(source_path),
                "source_total_steps": total_candidates,
                "reference_offset": args.reference_offset,
                "action_offsets": action_offsets.tolist(),
                "temporal_downsample_stride": args.temporal_downsample_stride,
                "action_index_shift": args.action_index_shift,
                "camera_column": camera_column,
                "totals": totals,
            },
        }
        if output_path.exists():
            backup_path = _backup(output_path)
        _write_pickle_atomic(output_path, output_payload)
        del output_steps

        manifest = output_path.with_suffix(".json")
        manifest_payload = {
            "dataset_root": str(root),
            "source_cache": str(source_path),
            "output_cache": str(output_path),
            "backup": str(backup_path) if backup_path else None,
            "camera_filter": config.to_dict(),
            "reference_offset": args.reference_offset,
            "action_offsets": action_offsets.tolist(),
            "workers": workers,
            "totals": totals,
            "kept_fraction": total_output / max(total_candidates, 1),
            "ordinary_steps_cache_modified": False,
        }
        temporary_manifest = manifest.with_name(
            f".{manifest.name}.tmp.{os.getpid()}"
        )
        temporary_manifest.write_text(json.dumps(manifest_payload, indent=2) + "\n")
        os.replace(temporary_manifest, manifest)
        print(
            f"[done] {output_path} kept={total_output}/{total_candidates} "
            f"ordinary_cache_unchanged={source_path}",
            flush=True,
        )
        return output_path
    finally:
        source_raw.unlink(missing_ok=True)
        output_raw.unlink(missing_ok=True)
        lock_path.unlink(missing_ok=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--tmp-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--action-horizon", type=int, default=30)
    parser.add_argument("--action-index-shift", type=int, default=0)
    parser.add_argument("--temporal-downsample-stride", type=int, default=1)
    parser.add_argument("--reference-offset", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quaternion-norm-tolerance", type=float, default=0.05)
    parser.add_argument("--minimum-quaternion-norm", type=float, default=1.0e-6)
    parser.add_argument("--maximum-translation-per-step-m", type=float, default=1.0)
    parser.add_argument("--maximum-rotation-per-step-deg", type=float, default=90.0)
    parser.add_argument("--maximum-linear-speed-mps", type=float, default=3.0)
    parser.add_argument("--maximum-angular-speed-deg-s", type=float, default=1080.0)
    parser.add_argument("--maximum-window-translation-m", type=float, default=5.0)
    args = parser.parse_args()
    if args.workers <= 0 or args.batch_size <= 0:
        parser.error("--workers and --batch-size must be positive")
    if args.action_horizon <= 0 or args.action_index_shift < 0:
        parser.error("invalid action horizon/shift")
    if args.temporal_downsample_stride <= 0 or args.reference_offset < 0:
        parser.error("invalid temporal stride/reference offset")
    if args.max_episodes is not None and args.max_episodes <= 0:
        parser.error("--max-episodes must be positive")
    return args


if __name__ == "__main__":
    build_relative_cache(_parse_args())
