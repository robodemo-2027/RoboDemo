"""Batched frozen forwards with the existing single-example classes as reference."""

import torch

from .extractors import FrozenExtractors, _verified_image
from .features import CandidateFeatures


class BatchedFrozenExtractors(FrozenExtractors):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.snapshot["files"] != self.provenance.qwen_files
                or self.dino_snapshot["files"] != self.provenance.dino_files):
            raise ValueError("loaded weight/processor manifests differ from production provenance")

    @torch.inference_mode()
    def joint_batch(self, instructions, images):
        if not images or len(instructions) != len(images):
            raise ValueError("nonempty aligned joint batch required")
        # Multi-example BF16 was sensitive to batch shape. Keep the original single path.
        return torch.cat([self.joint(instruction, image) for instruction, image in zip(instructions, images)])

    @torch.inference_mode()
    def visual_batch(self, images):
        if not images:
            raise ValueError("empty DINO batch")
        # Multi-image BF16 H+ did not meet parity. Preserve the unchanged single baseline.
        rows = [self.visual(image) for image in images]
        return tuple(torch.cat([row[k] for row in rows]) for k in range(4))

    @torch.inference_mode()
    def candidates_batch(self, evidence, text_get, *, joint_batch_size=8):
        if not evidence or joint_batch_size < 1:
            raise ValueError("nonempty bounded candidate batch required")
        if any(e.camera_group != self.provenance.camera_group for e in evidence):
            raise ValueError("camera provenance mismatch")
        originals = [[_verified_image(f) for f in e.process] for e in evidence]
        f, c, p, spatial_mask = self.visual_batch([images[0] for images in originals])
        results = []
        for index, (item, images) in enumerate(zip(evidence, originals)):
            g, t, text_mask, position = (x.to(self.device) for x in text_get(item.instruction))
            u = torch.zeros((1, 32, 2048), device=self.device)
            mask = torch.zeros((1, 32), device=self.device, dtype=torch.bool)
            times = torch.zeros((1, 32), device=self.device)
            for offset in range(0, len(images), joint_batch_size):
                chunk = images[offset:offset + joint_batch_size]
                u[0, offset:offset + len(chunk)] = self.joint_batch([item.instruction] * len(chunk), chunk)
            mask[0, :len(images)] = True
            times[0, :len(images)] = torch.tensor([frame.normalized_time for frame in item.process], device=self.device)
            results.append(CandidateFeatures(
                g=g, z=u[:, 0].clone(), T=t, F=f[index:index + 1], C=c[index:index + 1],
                P=p[index:index + 1], text_mask=text_mask, spatial_mask=spatial_mask[index:index + 1],
                global_mask=torch.ones((1, 2), device=self.device, dtype=torch.bool), text_position=position,
                U=u, process_mask=mask, process_time=times).validate())
        return results
