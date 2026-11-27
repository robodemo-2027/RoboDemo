"""Reuse the existing worker-packed training path with the actual IG view."""

from demottt._vendor.starvla.dataloader.motion_ttt_robodojo import MotionTTTWorkerEgoCollator
from demottt._vendor.starvla.model.framework.BackbonePolicy import _BackbonePolicyBase


class ImitationGameWorkerCollator(MotionTTTWorkerEgoCollator):
    @staticmethod
    def _main_messages(step, actual_length):
        if len(step["image"]) != 1:
            raise ValueError("ImitationGame worker requires exactly one actual camera")
        return _BackbonePolicyBase._messages(
            None, step["image"], str(step["lang"]), actual_length, training=True,
        )
