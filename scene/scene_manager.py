"""Container, manual editor, and randomizer for objects in a synthetic scene."""
from __future__ import annotations
import math
import random


LIGHTING_PRESETS = [
    ((3.5, 6.0, 4.0), (1.0, 1.0, 1.0)),       # Neutral studio key
    ((-4.0, 5.5, 3.5), (1.0, 0.90, 0.78)),    # Warm afternoon
    ((0.0, 7.0, 2.5), (0.82, 0.90, 1.0)),     # Cool overhead
    ((4.5, 3.2, -1.5), (1.0, 0.85, 0.85)),    # Side rim light
]

BACKGROUND_PRESETS = [
    ((0.055, 0.065, 0.085, 1.0), "checkerboard", (0.85, 0.85, 0.88), "grid", (0.75, 0.80, 0.86)),
    ((0.12, 0.14, 0.18, 1.0), "grid", (0.78, 0.76, 0.72), "stripes", (0.86, 0.82, 0.76)),
    ((0.04, 0.08, 0.09, 1.0), "stripes", (0.70, 0.78, 0.75), "checkerboard", (0.68, 0.76, 0.80)),
    ((0.16, 0.13, 0.11, 1.0), None, (0.62, 0.56, 0.50), None, (0.82, 0.79, 0.74)),
]


class SceneManager:
    def __init__(
        self,
        objects=None,
        light_pos=(3.5, 6.0, 4.0),
        light_color=(1.0, 1.0, 1.0),
        background_color=(0.055, 0.065, 0.085, 1.0),
    ):
        self.objects = list(objects or [])
        ids = [obj.instance_id for obj in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("Every object must have a unique instance_id")
        self.light_pos = tuple(map(float, light_pos))
        self.light_color = tuple(map(float, light_color))
        self.background_color = tuple(map(float, background_color))
        self.selected_index = 0
        self._light_preset_idx = 0
        self._bg_preset_idx = 0

    def add(self, obj):
        if any(existing.instance_id == obj.instance_id for existing in self.objects):
            raise ValueError(f"Duplicate instance_id: {obj.instance_id}")
        self.objects.append(obj)

    def foreground_objects(self):
        return [obj for obj in self.objects if not getattr(obj, "is_background", False)]

    def selected_object(self):
        fg = self.foreground_objects()
        if not fg:
            return None
        self.selected_index %= len(fg)
        return fg[self.selected_index]

    def select_next(self):
        fg = self.foreground_objects()
        if not fg:
            return None
        self.selected_index = (self.selected_index + 1) % len(fg)
        return fg[self.selected_index]

    def move_selected(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0):
        obj = self.selected_object()
        if obj is not None:
            x, y, z = obj.position
            obj.position = (x + dx, y + dy, z + dz)

    def rotate_selected(self, dy_deg: float = 15.0):
        obj = self.selected_object()
        if obj is not None:
            rx, ry, rz = obj.rotation
            obj.rotation = (rx, (ry + dy_deg) % 360.0, rz)

    def scale_selected(self, factor: float = 1.1):
        obj = self.selected_object()
        if obj is not None:
            sx, sy, sz = obj.scale
            new_scale = tuple(max(0.15, min(5.0, s * factor)) for s in (sx, sy, sz))
            min_y = getattr(obj.mesh, "min_y", 0.0)
            if min_y < -1e-4:
                x, _, z = obj.position
                obj.position = (x, -min_y * new_scale[1], z)
            obj.scale = new_scale

    def cycle_lighting(self):
        self._light_preset_idx = (self._light_preset_idx + 1) % len(LIGHTING_PRESETS)
        self.light_pos, self.light_color = LIGHTING_PRESETS[self._light_preset_idx]

    def cycle_background(self):
        self._bg_preset_idx = (self._bg_preset_idx + 1) % len(BACKGROUND_PRESETS)
        bg_col, floor_tex, floor_col, wall_tex, wall_col = BACKGROUND_PRESETS[self._bg_preset_idx]
        self.background_color = bg_col
        for obj in self.objects:
            if not getattr(obj, "is_background", False):
                continue
            if "floor" in obj.name:
                obj.texture_path = floor_tex
                obj.color = floor_col
            elif "wall" in obj.name:
                obj.texture_path = wall_tex
                obj.color = wall_col

    def randomize(self, camera=None, rng: random.Random | None = None):
        """Randomize object poses, textures/colors, lighting, background, and camera viewpoint."""
        rng = rng or random
        placed_positions: list[tuple[float, float]] = []
        textures = [None, "checkerboard", "grid", "stripes"]

        for obj in self.objects:
            if getattr(obj, "is_background", False):
                obj.texture_path = rng.choice(textures)
                obj.color = (
                    rng.uniform(0.55, 0.92),
                    rng.uniform(0.55, 0.92),
                    rng.uniform(0.55, 0.92),
                )
                continue

            px, pz = 0.0, 0.0
            for _ in range(40):
                cand_x = rng.uniform(-2.6, 2.6)
                cand_z = rng.uniform(-2.6, 1.4)
                if all(math.hypot(cand_x - ox, cand_z - oz) >= 1.15 for ox, oz in placed_positions):
                    px, pz = cand_x, cand_z
                    break
            placed_positions.append((px, pz))

            s = rng.uniform(0.75, 1.25)
            sy = rng.uniform(0.8, 1.35)
            min_y = getattr(obj.mesh, "min_y", 0.0)
            base_y = -min_y * sy if min_y < -1e-4 else 0.0
            obj.position = (px, base_y, pz)
            obj.rotation = (0.0, rng.uniform(0.0, 360.0), 0.0)
            obj.scale = (s, sy, s)
            obj.color = (
                rng.uniform(0.25, 0.95),
                rng.uniform(0.25, 0.95),
                rng.uniform(0.25, 0.95),
            )
            obj.texture_path = rng.choice(textures)

        self.light_pos = (
            rng.uniform(-4.5, 4.5),
            rng.uniform(4.0, 8.0),
            rng.uniform(2.0, 6.0),
        )
        self.light_color = (
            rng.uniform(0.85, 1.0),
            rng.uniform(0.85, 1.0),
            rng.uniform(0.85, 1.0),
        )
        self.background_color = (
            rng.uniform(0.04, 0.18),
            rng.uniform(0.05, 0.18),
            rng.uniform(0.07, 0.22),
            1.0,
        )

        if camera is not None and hasattr(camera, "look_at"):
            radius = rng.uniform(4.2, 6.8)
            azimuth = rng.uniform(math.radians(35.0), math.radians(145.0))
            elevation = rng.uniform(1.2, 3.6)
            cam_x = radius * math.cos(azimuth)
            cam_z = radius * math.sin(azimuth)
            target = (
                rng.uniform(-0.4, 0.4),
                rng.uniform(0.2, 0.7),
                rng.uniform(-0.8, 0.2),
            )
            camera.look_at((cam_x, elevation, cam_z), target)

    def metadata(self):
        return [obj.metadata() for obj in self.objects]