"""Image bytes to ComfyUI IMAGE tensors, numpy-first so it tests without torch.

ComfyUI's ``IMAGE`` is ``torch.Tensor[B, H, W, C]`` float32 in 0..1, RGB, and
a batch has exactly one height and width. A reference board does not: it is
a pile of aspect ratios. ComfyUI's own loader silently drops any frame whose
size differs from the first, which is not an option when the ordered set is
the product (losing slot 3 changes what the model is told), so every frame is
brought onto one canvas instead. The canvas is taken from the leading
reference, the slot the model weights hardest, and the policy is the caller's
choice rather than a silent default:

``fit``    the whole frame, letterboxed onto black. Nothing is cropped.
``cover``  fills the canvas, centre-cropping the overflow. Nothing is padded.
``pad``    every frame at its native scale, centred on mid-grey, on a canvas
           the size of the largest reference.
``none``   native pixels; refuses a mixed set rather than guessing.

``max_edge`` only ever shrinks the canvas. Upscaling a reference invents
detail the board never had, and the models this feeds resize on their own
side anyway.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np

MODES = ("fit", "cover", "pad", "none")
DEFAULT_MAX_EDGE = 1024


def pil_to_array(im: Any) -> np.ndarray:
    """PIL image to ``[1, H, W, 3]`` float32 in 0..1.

    EXIF orientation is applied here: a phone-shot reference that arrives
    rotated would otherwise be handed to the model sideways, and nothing
    downstream can tell that from an intentional composition.
    """
    from PIL import ImageOps

    im = ImageOps.exif_transpose(im)
    if im.mode == "I":
        im = im.point(lambda v: v * (1 / 255))
    arr = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
    return arr[None, ...]


def bytes_to_array(data: bytes, label: str = "") -> np.ndarray:
    """Decode downloaded bytes into ``[1, H, W, 3]``.

    Raises ``ValueError`` with a sentence a user can act on when the bytes are
    empty or not an image; ``label`` names the slot in that sentence.
    """
    from PIL import Image

    who = f"{label}: " if label else ""
    if not data:
        raise ValueError(
            f"{who}the reference downloaded as zero bytes. Some image hosts answer an "
            f"empty body instead of an error. Re-index the board and queue again."
        )
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return pil_to_array(im)
    except Exception as exc:  # Pillow raises a family of unrelated types here
        raise ValueError(
            f"{who}the reference could not be decoded as an image ({exc}). It may have "
            f"downloaded partially. Queue this node again."
        ) from exc


def array_to_pil(arr: np.ndarray) -> Any:
    """``[H, W, 3]`` (or ``[1, H, W, 3]``) float to PIL RGB."""
    from PIL import Image

    a = arr[0] if arr.ndim == 4 else arr
    return Image.fromarray(np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB")


def _resize(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """LANCZOS resample of one frame to ``(width, height)``."""
    from PIL import Image

    if tuple(array_to_pil(arr).size) == size:
        return arr
    im = array_to_pil(arr).resize(size, Image.Resampling.LANCZOS)
    return pil_to_array(im)


def canvas_for(width: int, height: int, max_edge: int = DEFAULT_MAX_EDGE) -> tuple[int, int]:
    """The batch canvas ``(width, height)`` derived from one frame's shape.

    Only ever shrinks: ``max_edge`` caps the longest edge and ``0`` means no
    cap. A frame already inside the cap keeps its size.
    """
    if width <= 0 or height <= 0:
        raise ValueError("A reference image reported a zero dimension.")
    longest = max(width, height)
    if max_edge <= 0 or longest <= max_edge:
        return width, height
    scale = max_edge / longest
    return max(1, round(width * scale)), max(1, round(height * scale))


def _fit(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Letterbox one frame onto a black ``size`` canvas; nothing is cropped."""
    tw, th = size
    h, w = arr.shape[1:3]
    if (w, h) == (tw, th):
        return arr
    scale = min(tw / w, th / h)
    sw, sh = min(tw, max(1, round(w * scale))), min(th, max(1, round(h * scale)))
    scaled = _resize(arr, (sw, sh))
    out = np.zeros((1, th, tw, 3), dtype=np.float32)
    y, x = (th - sh) // 2, (tw - sw) // 2
    out[0, y:y + sh, x:x + sw, :] = scaled[0]
    return out


def _cover(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Fill ``size`` with one frame, centre-cropping the overflow; nothing is padded."""
    tw, th = size
    h, w = arr.shape[1:3]
    if (w, h) == (tw, th):
        return arr
    scale = max(tw / w, th / h)
    sw, sh = max(tw, round(w * scale)), max(th, round(h * scale))
    scaled = _resize(arr, (sw, sh))
    y, x = (sh - th) // 2, (sw - tw) // 2
    return np.ascontiguousarray(scaled[:, y:y + th, x:x + tw, :])


def _pad(arrays: list[np.ndarray], max_edge: int) -> np.ndarray:
    """Every frame at native scale, centred on mid-grey, on the largest canvas.

    When the largest canvas exceeds ``max_edge`` every frame shrinks by the
    same factor, so the relative scale the policy exists to keep survives.
    """
    h = max(a.shape[1] for a in arrays)
    w = max(a.shape[2] for a in arrays)
    cw, ch = canvas_for(w, h, max_edge)
    if (cw, ch) != (w, h):
        scale = cw / w
        arrays = [
            _resize(a, (min(cw, max(1, round(a.shape[2] * scale))),
                        min(ch, max(1, round(a.shape[1] * scale)))))
            for a in arrays
        ]
    out = np.full((len(arrays), ch, cw, 3), 0.5, dtype=np.float32)
    for i, a in enumerate(arrays):
        ah, aw = a.shape[1:3]
        y, x = (ch - ah) // 2, (cw - aw) // 2
        out[i, y:y + ah, x:x + aw, :] = a[0]
    return out


def stack(arrays: list[np.ndarray]) -> np.ndarray:
    """Stack per-frame arrays into the batch ComfyUI expects.

    This is the whole tensor contract in one testable place: ``[N, H, W, 3]``,
    float32, clipped to 0..1, in the order given (slot order, which is the
    instruction the model reads). Accepts ``[H, W, 3]`` or ``[1, H, W, 3]``
    frames of any float dtype.
    """
    if not arrays:
        raise ValueError("No images to batch.")
    frames = [np.asarray(a, dtype=np.float32) for a in arrays]
    frames = [f[0] if f.ndim == 4 and f.shape[0] == 1 else f for f in frames]
    shapes = {f.shape for f in frames}
    if len(shapes) != 1:
        listed = ", ".join(str(s) for s in sorted(shapes, key=str))
        raise ValueError(
            f"Reference frames disagree about shape ({listed}); a ComfyUI IMAGE batch "
            f"has exactly one. Use resize=fit to letterbox or cover to crop."
        )
    shape = next(iter(shapes))
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError(f"Reference frames must be height x width x 3 RGB, got {shape}.")
    batch = np.stack(frames, axis=0)
    return np.clip(batch, 0.0, 1.0, out=batch)


def fit_batch(arrays: list[np.ndarray], mode: str = "fit",
              max_edge: int = DEFAULT_MAX_EDGE) -> np.ndarray:
    """Bring ``[1, H, W, 3]`` arrays onto one canvas and stack them ``[N, H, W, 3]``.

    The canvas is the first (rank 1) frame's size under ``fit`` and ``cover``,
    the largest frame's under ``pad``, each shrunk to ``max_edge`` (``0`` = no
    cap). ``none`` leaves the pixels alone and refuses a mixed set.
    """
    if not arrays:
        raise ValueError("No images to batch.")
    if mode not in MODES:
        raise ValueError(f"Unknown batch mode {mode!r}; one of {MODES}.")
    if mode == "none":
        shapes = {a.shape[1:3] for a in arrays}
        if len(shapes) != 1:
            listed = ", ".join(f"{w}x{h}" for h, w in sorted(shapes))
            raise ValueError(
                f"resize=none needs every reference to share one size, but this set "
                f"mixes {listed}. Use 'fit' to letterbox, 'cover' to crop or 'pad' to "
                f"centre them on the largest."
            )
        return stack(arrays)
    if mode == "pad":
        return stack(list(_pad(arrays, max_edge)))
    h, w = arrays[0].shape[1:3]
    canvas = canvas_for(w, h, max_edge)
    place = _fit if mode == "fit" else _cover
    return stack([place(a, canvas) for a in arrays])


def to_torch(arr: np.ndarray) -> Any:
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32)))


def from_torch(t: Any) -> np.ndarray:
    return np.asarray(t.detach().cpu().numpy(), dtype=np.float32)
