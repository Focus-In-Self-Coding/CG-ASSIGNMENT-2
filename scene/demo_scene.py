"""Build a realistic multi-object studio scene with surface-aware tabletop placement."""
from __future__ import annotations
from pathlib import Path
from scene.model_loader import load_mesh
from scene.scene_object import SceneObject
from scene.scene_manager import SceneManager


ROOT = Path(__file__).resolve().parents[1]

CUSTOM_MODEL_CONFIGS = {
    "Office_Table": {
        "position": (0.0, 0.0, -0.85),
        "rotation": (0.0, 0.0, 0.0),
        "scale": (2.3, 2.3, 2.3),
        "color": (0.80, 0.56, 0.36),
        "category_name": "table",
        "texture_path": "wood",
        "on_table": False,
    },
    "roundish_chair": {
        "position": (-0.05, 0.0, 0.25),
        "rotation": (0.0, 165.0, 0.0),
        "scale": (1.15, 1.15, 1.15),
        "color": (0.36, 0.46, 0.62),
        "category_name": "chair",
        "texture_path": "fabric",
        "on_table": False,
    },
    "roundish chair": {
        "position": (-0.05, 0.0, 0.25),
        "rotation": (0.0, 165.0, 0.0),
        "scale": (1.15, 1.15, 1.15),
        "color": (0.36, 0.46, 0.62),
        "category_name": "chair",
        "texture_path": "fabric",
        "on_table": False,
    },
    "bunny": {
        "position": (0.48, 0.0, -0.82),
        "rotation": (0.0, -28.0, 0.0),
        "scale": (0.48, 0.48, 0.48),
        "color": (0.96, 0.80, 0.85),
        "category_name": "bunny",
        "texture_path": "marble",
        "on_table": True,
    },
    "bunny_obj": {
        "position": (0.48, 0.0, -0.82),
        "rotation": (0.0, -28.0, 0.0),
        "scale": (0.48, 0.48, 0.48),
        "color": (0.96, 0.80, 0.85),
        "category_name": "bunny",
        "texture_path": "marble",
        "on_table": True,
    },
    "Mug": {
        "position": (-0.42, 0.0, -0.78),
        "rotation": (0.0, 35.0, 0.0),
        "scale": (0.34, 0.34, 0.34),
        "color": (0.22, 0.74, 0.86),
        "category_name": "mug",
        "texture_path": None,
        "on_table": True,
    },
}

FALLBACK_SLOTS = [
    {"position": (-1.55, 0.0, -0.45), "rotation": (0.0, 20.0, 0.0), "scale": (0.85, 0.85, 0.85), "color": (0.30, 0.82, 0.65), "texture_path": "marble"},
    {"position": (1.65, 0.0, -1.25),  "rotation": (0.0, -35.0, 0.0), "scale": (0.90, 0.90, 0.90), "color": (0.85, 0.55, 0.90), "texture_path": "fabric"},
    {"position": (-1.65, 0.0, -1.45), "rotation": (0.0, 40.0, 0.0),  "scale": (0.90, 0.90, 0.90), "color": (0.90, 0.75, 0.30), "texture_path": "wood"},
]


def create_demo_scene():
    models_dir = ROOT / "assets" / "models"
    cube = load_mesh(models_dir / "cube.obj")
    pyramid = load_mesh(models_dir / "pyramid.obj")
    ply_example = load_mesh(models_dir / "example_ascii.ply")

    objects = [
        SceneObject(
            "room_floor",
            cube,
            position=(0.0, -0.06, -0.5),
            scale=(18.0, 0.1, 18.0),
            class_id=99,
            color=(0.88, 0.87, 0.84),
            instance_id=1000,
            category_name="background",
            texture_path="tile",
            is_background=True,
        ),
        SceneObject(
            "back_wall",
            cube,
            position=(0.0, 3.0, -5.5),
            scale=(18.0, 6.2, 0.12),
            class_id=99,
            color=(0.82, 0.85, 0.89),
            instance_id=1001,
            category_name="background",
            texture_path="grid",
            is_background=True,
        ),
        SceneObject(
            "blue_cube",
            cube,
            position=(-2.1, 0.42, 0.25),
            rotation=(0.0, 18.0, 0.0),
            scale=(0.84, 0.84, 0.84),
            class_id=0,
            color=(0.26, 0.58, 0.94),
            instance_id=1,
            category_name="cube",
            texture_path="marble",
        ),
        SceneObject(
            "orange_pyramid",
            pyramid,
            position=(2.05, 0.0, 0.15),
            rotation=(0.0, -24.0, 0.0),
            scale=(0.88, 1.12, 0.88),
            class_id=1,
            color=(0.94, 0.50, 0.20),
            instance_id=2,
            category_name="pyramid",
            texture_path="wood",
        ),
        SceneObject(
            "green_ply_model",
            ply_example,
            position=(1.75, 0.0, -1.85),
            rotation=(0.0, 15.0, 0.0),
            scale=(0.82, 0.82, 0.82),
            class_id=2,
            color=(0.26, 0.78, 0.48),
            instance_id=3,
            category_name="tetrahedron",
            texture_path="fabric",
        ),
    ]

    default_files = {"cube.obj", "pyramid.obj", "example_ascii.ply"}
    extra_files = sorted(
        p for p in models_dir.iterdir()
        if p.suffix.lower() in (".obj", ".ply") and p.name not in default_files
    )

    next_instance_id = 4
    next_class_id = 3
    fallback_idx = 0
    table_obj = None
    tabletop_props: list[tuple[SceneObject, tuple[float, float, float]]] = []

    for model_path in extra_files:
        try:
            mesh = load_mesh(model_path)
            stem = model_path.stem
            cfg = CUSTOM_MODEL_CONFIGS.get(stem)

            if cfg is not None:
                pos = cfg["position"]
                rot = cfg["rotation"]
                scl = cfg["scale"]
                col = cfg["color"]
                cat = cfg["category_name"]
                tex = cfg["texture_path"]
                on_table = cfg.get("on_table", False)
            else:
                slot = FALLBACK_SLOTS[fallback_idx % len(FALLBACK_SLOTS)]
                fallback_idx += 1
                pos = slot["position"]
                rot = slot["rotation"]
                scl = slot["scale"]
                col = slot["color"]
                cat = stem
                tex = slot["texture_path"]
                on_table = False

            obj = SceneObject(
                stem,
                mesh,
                position=pos,
                rotation=rot,
                scale=scl,
                class_id=next_class_id,
                color=col,
                instance_id=next_instance_id,
                category_name=cat,
                texture_path=tex,
            )
            objects.append(obj)
            if cat == "table":
                table_obj = obj
            elif on_table:
                tabletop_props.append((obj, pos))

            print(f"[Loaded] {model_path.name} -> class_id={next_class_id}, instance_id={next_instance_id}")
            next_instance_id += 1
            next_class_id += 1
        except Exception as exc:
            print(f"[Warning] Could not load extra model {model_path.name}: {exc}")

    # Place tabletop props cleanly onto the desk's top surface
    if table_obj is not None:
        table_top_y = table_obj.position[1] + table_obj.mesh.max_y * table_obj.scale[1]
        for prop, orig_pos in tabletop_props:
            prop.position = (orig_pos[0], table_top_y, orig_pos[2])

    return SceneManager(objects, background_color=(0.12, 0.15, 0.20, 1.0))