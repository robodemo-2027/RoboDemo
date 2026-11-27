"""CPU-only accounting of real episode-preserving full-release batches."""

import math

from demottt.data.imitationgame import FullShotEpisodeSampler


def count_schedule(sequences, *, batch_size, world_size=8, steps=300000, seed=42):
    if steps < 1:
        raise ValueError("Optimizer steps must be positive")
    sampler = FullShotEpisodeSampler(
        sequences, per_device_batch_size=batch_size, world_size=world_size,
        seed=seed, pad_lanes=True,
    )
    rank_lanes, waves = sampler._rank_lanes()
    original = {index for sequence in sequences for index in sequence}
    covered = {index for rank in rank_lanes for lane in rank for index in lane}
    if original != covered:
        raise ValueError("Padded sampler omitted real training windows")
    # Sorting by episode length fixes lane loads; epoch shuffling changes only
    # equal-length episode identities and within-lane ordering, not wave counts.
    sampler.set_epoch(1)
    if len(sampler) != waves * world_size:
        raise ValueError("Sampler epoch length changed")
    global_batch = batch_size * world_size
    windows = sum(map(len, sequences))
    if len(original) != windows:
        raise ValueError("Training window indices must be unique")
    complete, remainder = divmod(steps, waves)
    return {
        "per_device_batch_size": batch_size, "world_size": world_size,
        "gradient_accumulation_steps": 1, "global_batch_windows": global_batch,
        "optimizer_steps": steps, "unique_windows": windows,
        "optimizer_steps_per_epoch": waves,
        "no_padding_lower_bound_steps_per_epoch": math.ceil(windows / global_batch),
        "padded_windows_per_epoch": waves * global_batch - windows,
        "coverage_verified": True,
        "dataloader_epochs": steps / waves,
        "complete_epochs": complete, "steps_into_next_epoch": remainder,
        "sample_equivalent_epochs_including_replays": steps * global_batch / windows,
    }
