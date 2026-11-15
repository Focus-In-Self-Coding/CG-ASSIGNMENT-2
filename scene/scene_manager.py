"""Container and randomizer for the objects in one synthetic scene."""
from __future__ import annotations
import math
import random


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

    def add(self, obj):
        if any(existing.instance_id == obj.instance_id for existing in self.objects):
            raise ValueError(f"Duplicate instance_id: {obj.instance_id}")
        self.objects.append(obj)

    def randomize(self, camera=None, rng: random.Random | None = None):
        """Randomize object poses, textures/colors, lighting, and camera viewpoint."""
        rng = rng or random
        placed_positions: list[tuple[float, float]] = []
        textures = [None, "checkerboard", "grid", "stripes"]

        for obj in self.objects:
            if getattr(obj, "is_background", False):
                continue

            # Sample non-overlapping (x, z) on the floor
            px, pz = 0.0, 0.0
            for _ in range(40):
                cand_x = rng.uniform(-2.6, 2.6)
                cand_z = rng.uniform(-2.6, 1.4)
                if all(math.hypot(cand_x - ox, cand_z - oz) >= 1.15 for ox, oz in placed_positions):
                    px, pz = cand_x, cand_z
                    break
            placed_positions.append((px, pz))

            s = rng.uniform(0.75, 1.25)
            # cube.obj has vertices in [-0.5, 0.5], so lift its center by 0.5 * s to rest on y=0
            base_y = 0.5 * s if obj.mesh.name == "cube" else 0.0
            obj.position = (px, base_y, pz)
            obj.rotation = (0.0, rng.uniform(0.0, 360.0), 0.0)
            obj.scale = (s, rng.uniform(0.8, 1.35), s)
            obj.color = (
                rng.uniform(0.25, 0.95),
                rng.uniform(0.25, 0.95),
                rng.uniform(0.25, 0.95),
            )
            obj.texture_path = rng.choice(textures)

        # Randomize lighting position and warm/cool tint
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

        # Randomize camera orbit looking towards the scene center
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
