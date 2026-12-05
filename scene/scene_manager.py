"""Container, manual editor, and randomizer for objects in a synthetic scene."""
from __future__ import annotations
import math
import random


LIGHTING_PRESETS = [
    ((3.5, 6.0, 4.0), (1.0, 0.98, 0.95)),       # Warm studio key
    ((-4.2, 5.5, 3.5), (1.0, 0.88, 0.74)),      # Golden afternoon
    ((0.0, 7.2, 2.8), (0.84, 0.91, 1.0)),       # Cool daylight
    ((4.5, 3.6, -1.2), (1.0, 0.84, 0.82)),      # Side accent light
]

BACKGROUND_PRESETS = [
    ((0.12, 0.15, 0.20, 1.0), "tile", (0.88, 0.87, 0.84), "grid", (0.82, 0.85, 0.89)),
    ((0.15, 0.14, 0.13, 1.0), "wood", (0.76, 0.62, 0.48), "marble", (0.86, 0.84, 0.80)),
    ((0.08, 0.12, 0.14, 1.0), "checkerboard", (0.82, 0.83, 0.86), "stripes", (0.74, 0.80, 0.85)),
    ((0.17, 0.15, 0.13, 1.0), "marble", (0.84, 0.82, 0.79), None, (0.85, 0.82, 0.78)),
]


class SceneManager:
    def __init__(
        self,
        objects=None,
        light_pos=(3.5, 6.0, 4.0),
        light_color=(1.0, 0.98, 0.95),
        background_color=(0.12, 0.15, 0.20, 1.0),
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
        """Randomize object poses (floor + tabletop), materials, lighting, and camera."""
        rng = rng or random
        placed_floor: list[tuple[float, float]] = []
        placed_table: list[tuple[float, float]] = []
        textures = [None, "wood", "fabric", "marble", "tile", "checkerboard", "grid", "stripes"]

        # Place large furniture first so small items can spawn on top of the table
        ordered_fg = sorted(
            self.foreground_objects(),
            key=lambda o: 0 if o.category_name in ("table", "chair") else 1,
        )
        table_obj = None

        for obj in self.objects:
            if getattr(obj, "is_background", False):
                obj.texture_path = rng.choice(["tile", "wood", "marble", "checkerboard", "grid"])
                obj.color = (
                    rng.uniform(0.65, 0.92),
                    rng.uniform(0.65, 0.92),
                    rng.uniform(0.65, 0.92),
                )

        for obj in ordered_fg:
            if obj.category_name == "table":
                px = rng.uniform(-0.8, 0.8)
                pz = rng.uniform(-1.6, -0.5)
                s = rng.uniform(2.0, 2.5)
                obj.position = (px, 0.0, pz)
                obj.rotation = (0.0, rng.uniform(-25.0, 25.0), 0.0)
                obj.scale = (s, s, s)
                obj.color = (rng.uniform(0.60, 0.88), rng.uniform(0.42, 0.65), rng.uniform(0.26, 0.45))
                obj.texture_path = rng.choice(["wood", "marble", "stripes"])
                placed_floor.append((px, pz))
                table_obj = obj
                continue

            # Small props have a 65% chance to spawn on top of the table if available
            put_on_table = (
                table_obj is not None
                and obj.category_name in ("mug", "bunny", "tetrahedron")
                and rng.random() < 0.65
            )
            if put_on_table:
                tx, _, tz = table_obj.position
                top_y = table_obj.position[1] + getattr(table_obj.mesh, "max_y", 0.4) * table_obj.scale[1]
                ox, oz = 0.0, 0.0
                for _ in range(30):
                    cand_ox = rng.uniform(-0.55, 0.55)
                    cand_oz = rng.uniform(-0.28, 0.28)
                    if all(math.hypot(cand_ox - x, cand_oz - z) >= 0.32 for x, z in placed_table):
                        ox, oz = cand_ox, cand_oz
                        break
                placed_table.append((ox, oz))
                yaw_rad = math.radians(table_obj.rotation[1])
                wx = tx + ox * math.cos(yaw_rad) + oz * math.sin(yaw_rad)
                wz = tz - ox * math.sin(yaw_rad) + oz * math.cos(yaw_rad)
                s = rng.uniform(0.32, 0.50)
                obj.position = (wx, top_y, wz)
                obj.rotation = (0.0, rng.uniform(0.0, 360.0), 0.0)
                obj.scale = (s, s, s)
                obj.color = (rng.uniform(0.30, 0.96), rng.uniform(0.30, 0.96), rng.uniform(0.30, 0.96))
                obj.texture_path = rng.choice([None, "marble", "fabric", "grid"])
                continue

            px, pz = 0.0, 0.0
            for _ in range(45):
                cand_x = rng.uniform(-2.7, 2.7)
                cand_z = rng.uniform(-2.7, 1.5)
                if all(math.hypot(cand_x - ox, cand_z - oz) >= 1.25 for ox, oz in placed_floor):
                    px, pz = cand_x, cand_z
                    break
            placed_floor.append((px, pz))

            s = rng.uniform(0.80, 1.25)
            sy = s if obj.category_name == "chair" else rng.uniform(0.80, 1.30)
            min_y = getattr(obj.mesh, "min_y", 0.0)
            base_y = -min_y * sy if min_y < -1e-4 else 0.0
            obj.position = (px, base_y, pz)
            obj.rotation = (0.0, rng.uniform(0.0, 360.0), 0.0)
            obj.scale = (s, sy, s)
            obj.color = (
                rng.uniform(0.28, 0.95),
                rng.uniform(0.28, 0.95),
                rng.uniform(0.28, 0.95),
            )
            obj.texture_path = rng.choice(textures)

        self.light_pos = (
            rng.uniform(-4.5, 4.5),
            rng.uniform(4.2, 8.0),
            rng.uniform(2.0, 6.0),
        )
        self.light_color = (
            rng.uniform(0.88, 1.0),
            rng.uniform(0.88, 1.0),
            rng.uniform(0.88, 1.0),
        )
        self.background_color = (
            rng.uniform(0.08, 0.18),
            rng.uniform(0.10, 0.20),
            rng.uniform(0.13, 0.24),
            1.0,
        )

        if camera is not None and hasattr(camera, "look_at"):
            radius = rng.uniform(4.2, 6.5)
            azimuth = rng.uniform(math.radians(38.0), math.radians(142.0))
            elevation = rng.uniform(1.35, 3.5)
            cam_x = radius * math.cos(azimuth)
            cam_z = radius * math.sin(azimuth)
            target = (
                rng.uniform(-0.35, 0.35),
                rng.uniform(0.35, 0.85),
                rng.uniform(-0.9, -0.1),
            )
            camera.look_at((cam_x, elevation, cam_z), target)

    def metadata(self):
        return [obj.metadata() for obj in self.objects]