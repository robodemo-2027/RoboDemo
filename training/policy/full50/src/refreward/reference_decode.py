"""Explicit lifetime for sampled reference RGB images and decoder-cycle collection."""

from contextlib import contextmanager
import gc


@contextmanager
def decoded_reference(catalog, handle, indices, *, cameras=None):
    """Use returned PIL images inside the context; copy explicitly if retaining them."""
    owned = ()
    try:
        frames = catalog.frames(handle, indices, cameras=cameras)
        owned = tuple(image for images in frames.values() for image in images)
        yield frames
    finally:
        try:
            for image in owned:
                image.close()
        finally:
            # Decoder containers can leave unreachable native-backed reference cycles.
            gc.collect()
