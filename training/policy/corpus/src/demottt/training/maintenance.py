"""Coordinate rank-zero maintenance without leaving an NCCL barrier pending."""

from datetime import timedelta
import traceback

import torch.distributed as dist


class RankZeroMaintenance:
    def __init__(self, timeout_seconds=1800):
        self.group = None
        if dist.is_initialized() and dist.get_world_size() > 1:
            self.group = dist.new_group(
                backend="gloo", timeout=timedelta(seconds=timeout_seconds),
            )

    def run(self, label, action):
        if self.group is None:
            return action()
        dist.monitored_barrier(group=self.group, wait_all_ranks=True)
        outcome = [None]
        result = None
        if dist.get_rank() == 0:
            try:
                result = action()
            except Exception:
                outcome[0] = traceback.format_exc()
        dist.broadcast_object_list(outcome, src=0, group=self.group)
        if outcome[0] is not None:
            raise RuntimeError(f"Rank-zero maintenance failed ({label}):\n{outcome[0]}")
        return result

    def close(self):
        if self.group is not None:
            dist.destroy_process_group(self.group)
            self.group = None
