"""Frozen reference selection, separate from trainable DemoTTT memory."""

from .selector import FrozenRefReward, load_selector

__all__ = ["FrozenRefReward", "load_selector"]
