"""Decode RGB instance-ID segmentation images into masks and COCO annotations."""
from __future__ import annotations
import numpy as np


def decode_instance_ids(rgb_image: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb_image, dtype=np.uint32)
    return rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16)


def mask_for_instance(id_map: np.ndarray, instance_id: int) -> np.ndarray:
    return np.asarray(id_map) == int(instance_id)


def mask_to_rle(binary_mask: np.ndarray) -> dict:
    """Encode binary mask to uncompressed COCO RLE format (column-major)."""
    mask = np.asarray(binary_mask, dtype=np.uint8)
    pixels = mask.T.flatten()
    if len(pixels) == 0:
        return {"counts": [], "size": list(mask.shape)}
    changes = np.diff(pixels) != 0
    change_indices = np.where(changes)[0] + 1
    boundaries = np.concatenate(([0], change_indices, [len(pixels)]))
    counts = np.diff(boundaries).tolist()
    if pixels[0] == 1:
        counts = [0] + counts
    return {"counts": counts, "size": [int(mask.shape[0]), int(mask.shape[1])]}


def mask_to_polygons(binary_mask: np.ndarray) -> list[list[float]]:
    """Extract outer boundary polygon(s) in COCO format [x1, y1, x2, y2, ...] using pure NumPy."""
    mask = np.asarray(binary_mask, dtype=bool)
    if not np.any(mask):
        return []
    ys, xs = np.where(mask)
    if len(xs) < 3:
        return []

    # Trace top and bottom scanline envelope for each row containing the object
    unique_ys = np.unique(ys)
    left_pts = []
    right_pts = []
    for y in unique_ys:
        row_xs = xs[ys == y]
        left_pts.append((float(np.min(row_xs)), float(y)))
        right_pts.append((float(np.max(row_xs)), float(y)))

    ring = right_pts + left_pts[::-1]
    # Remove consecutive duplicates
    dedup = []
    for pt in ring:
        if not dedup or dedup[-1] != pt:
            dedup.append(pt)
    if len(dedup) < 3:
        x0, x1 = float(np.min(xs)), float(np.max(xs))
        y0, y1 = float(np.min(ys)), float(np.max(ys))
        dedup = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    flat = []
    for x, y in dedup:
        flat.extend([x, y])
    return [flat]


def colorize_instance_ids(id_map: np.ndarray) -> np.ndarray:
    """Create a high-contrast RGB visualization for instance segmentation masks."""
    palette = np.array([
        [0, 0, 0],        # 0: background
        [230, 25, 75],    # 1: red
        [60, 180, 75],    # 2: green
        [255, 225, 25],   # 3: yellow
        [0, 130, 200],    # 4: blue
        [245, 130, 48],   # 5: orange
        [145, 30, 180],   # 6: purple
        [70, 240, 240],   # 7: cyan
        [240, 50, 230],   # 8: magenta
        [210, 245, 60],   # 9: lime
        [250, 190, 212],  # 10: pink
        [0, 128, 128],    # 11: teal
    ], dtype=np.uint8)
    ids = np.asarray(id_map, dtype=np.int64)
    vis = np.zeros((*ids.shape, 3), dtype=np.uint8)
    non_zero = ids > 0
    mapped_indices = ((ids[non_zero] - 1) % (len(palette) - 1)) + 1
    vis[non_zero] = palette[mapped_indices]
    return vis
