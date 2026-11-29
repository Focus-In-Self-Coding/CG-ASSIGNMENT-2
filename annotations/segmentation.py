"""Decode RGB instance-ID segmentation images into masks and COCO annotations."""
from __future__ import annotations
from collections import deque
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


def _connected_components(mask: np.ndarray) -> list[tuple[np.ndarray, int, int]]:
    """Return 8-connected components as (cropped_bool_mask, x_offset, y_offset)."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return []
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    sub = mask[y0:y1, x0:x1]
    h, w = sub.shape
    visited = np.zeros((h, w), dtype=bool)
    components = []

    for r in range(h):
        for c in range(w):
            if sub[r, c] and not visited[r, c]:
                comp_pts = []
                q = deque([(r, c)])
                visited[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    comp_pts.append((cr, cc))
                    for dr in (-1, 0, 1):
                        nr = cr + dr
                        if nr < 0 or nr >= h:
                            continue
                        for dc in (-1, 0, 1):
                            nc = cc + dc
                            if 0 <= nc < w and sub[nr, nc] and not visited[nr, nc]:
                                visited[nr, nc] = True
                                q.append((nr, nc))
                if len(comp_pts) >= 4:
                    comp_mask = np.zeros((h, w), dtype=bool)
                    rr, cc_arr = zip(*comp_pts)
                    comp_mask[rr, cc_arr] = True
                    components.append((comp_mask, x0, y0))
    return components


def _trace_boundary(comp_mask: np.ndarray, x_offset: int, y_offset: int) -> list[float]:
    """Moore-Neighbor 8-connected boundary tracer returning simplified COCO polygon."""
    padded = np.pad(comp_mask, 1, mode="constant", constant_values=False)
    ys, xs = np.where(padded)
    if len(xs) < 4:
        return []
    start = (int(ys[0]), int(xs[0]))
    # Clockwise directions starting from North
    dirs = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    dir_to_idx = {d: i for i, d in enumerate(dirs)}

    curr = start
    backtrack_idx = 6  # West of top-left pixel is guaranteed False
    contour = [start]
    max_steps = padded.size * 4

    for _ in range(max_steps):
        found = False
        for k in range(8):
            idx = (backtrack_idx + k) % 8
            nr = curr[0] + dirs[idx][0]
            nc = curr[1] + dirs[idx][1]
            if padded[nr, nc]:
                prev_idx = (idx - 1) % 8
                prev_empty = (curr[0] + dirs[prev_idx][0], curr[1] + dirs[prev_idx][1])
                next_pt = (nr, nc)
                new_backtrack = dir_to_idx[(prev_empty[0] - next_pt[0], prev_empty[1] - next_pt[1])]
                curr = next_pt
                backtrack_idx = new_backtrack
                if curr == start and backtrack_idx == 6:
                    found = False
                    break
                contour.append(curr)
                found = True
                break
        if not found:
            break

    # Convert to image coordinates (x, y) and drop collinear points
    pts = [(float(c - 1 + x_offset), float(r - 1 + y_offset)) for r, c in contour]
    simplified = []
    n = len(pts)
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        cross = (p_curr[0] - p_prev[0]) * (p_next[1] - p_curr[1]) - (p_curr[1] - p_prev[1]) * (p_next[0] - p_curr[0])
        if abs(cross) > 1e-6:
            simplified.append(p_curr)

    if len(simplified) < 3:
        return []

    flat = []
    for x, y in simplified:
        flat.extend([x, y])
    return flat


def mask_to_polygons(binary_mask: np.ndarray) -> list[list[float]]:
    """Extract outer boundary polygon(s) in COCO format [x1, y1, x2, y2, ...] using pure NumPy."""
    mask = np.asarray(binary_mask, dtype=bool)
    if not np.any(mask):
        return []

    polygons = []
    for comp_mask, x0, y0 in _connected_components(mask):
        poly = _trace_boundary(comp_mask, x0, y0)
        if len(poly) >= 6:
            polygons.append(poly)

    if not polygons:
        ys, xs = np.where(mask)
        if len(xs) >= 3:
            x0, x1 = float(np.min(xs)), float(np.max(xs))
            y0, y1 = float(np.min(ys)), float(np.max(ys))
            polygons.append([x0, y0, x1, y0, x1, y1, x0, y1])
    return polygons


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