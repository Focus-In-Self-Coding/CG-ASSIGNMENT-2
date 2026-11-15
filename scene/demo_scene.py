"""Build a rich multi-object scene with floor/wall background and external OBJ/PLY assets."""
from __future__ import annotations
from pathlib import Path
from scene.model_loader import load_mesh
from scene.scene_object import SceneObject
from scene.scene_manager import SceneManager


ROOT = Path(__file__).resolve().parents[1]

# Cấu hình thẩm mỹ (vị trí, góc xoay, tỷ lệ, màu, texture) cho các model .obj/.ply thêm vào
# Bạn có thể đổi key bên dưới cho khớp với tên file .obj thứ 4 của bạn (không gồm đuôi .obj)
CUSTOM_MODEL_CONFIGS = {
    "Office_Table": {
        "position": (0.0, 0.0, -0.8),
        "rotation": (0.0, 0.0, 0.0),
        "scale": (2.2, 2.2, 2.2),
        "color": (0.62, 0.42, 0.25),
        "category_name": "table",
        "texture_path": "stripes",
    },
    "roundish_chair": {
        "position": (0.0, 0.0, 0.5),
        "rotation": (0.0, 180.0, 0.0),
        "scale": (1.1, 1.1, 1.1),
        "color": (0.28, 0.35, 0.48),
        "category_name": "chair",
        "texture_path": "grid",
    },
    "roundish chair": {  # Dự phòng nếu bạn giữ nguyên tên file có dấu cách "roundish chair.obj"
        "position": (0.0, 0.0, 0.5),
        "rotation": (0.0, 180.0, 0.0),
        "scale": (1.1, 1.1, 1.1),
        "color": (0.28, 0.35, 0.48),
        "category_name": "chair",
        "texture_path": "grid",
    },
    "bunny": {
        "position": (0.55, 0.0, -0.2),
        "rotation": (0.0, -25.0, 0.0),
        "scale": (0.75, 0.75, 0.75),
        "color": (0.95, 0.80, 0.85),
        "category_name": "bunny",
        "texture_path": None,
    },
}

# Bảng màu và vị trí mặc định đẹp mắt cho file .obj thứ 4 (hoặc các file khác bạn bỏ thêm vào)
FALLBACK_SLOTS = [
    {"position": (-0.65, 0.0, -0.2), "rotation": (0.0, 20.0, 0.0), "scale": (0.9, 0.9, 0.9), "color": (0.30, 0.82, 0.65), "texture_path": "checkerboard"},
    {"position": (1.6, 0.0, -1.2),   "rotation": (0.0, -35.0, 0.0), "scale": (1.0, 1.0, 1.0), "color": (0.85, 0.55, 0.90), "texture_path": "grid"},
    {"position": (-1.6, 0.0, -1.2),  "rotation": (0.0, 40.0, 0.0),  "scale": (1.0, 1.0, 1.0), "color": (0.90, 0.75, 0.30), "texture_path": "stripes"},
]


def create_demo_scene():
    models_dir = ROOT / "assets" / "models"
    cube = load_mesh(models_dir / "cube.obj")
    pyramid = load_mesh(models_dir / "pyramid.obj")
    ply_example = load_mesh(models_dir / "example_ascii.ply")

    objects = [
        # Background room geometry (is_background=True -> rendered in RGB & Depth, excluded from bboxes)
        SceneObject(
            "room_floor",
            cube,
            position=(0.0, -0.06, -0.5),
            scale=(10.0, 0.1, 10.0),
            class_id=99,
            color=(0.85, 0.85, 0.88),
            instance_id=1000,
            category_name="background",
            texture_path="checkerboard",
            is_background=True,
        ),
        SceneObject(
            "back_wall",
            cube,
            position=(0.0, 2.4, -4.5),
            scale=(10.0, 5.0, 0.12),
            class_id=99,
            color=(0.75, 0.80, 0.86),
            instance_id=1001,
            category_name="background",
            texture_path="grid",
            is_background=True,
        ),
        # Foreground basic objects (dạt nhẹ sang 2 bên để nhường trung tâm cho 4 model .obj mới)
        SceneObject(
            "blue_cube",
            cube,
            position=(-2.2, 0.5, 0.4),
            scale=(0.9, 0.9, 0.9),
            class_id=0,
            color=(0.25, 0.58, 0.95),
            instance_id=1,
            category_name="cube",
            texture_path="grid",
        ),
        SceneObject(
            "orange_pyramid",
            pyramid,
            position=(2.1, 0.0, 0.2),
            rotation=(0.0, 25.0, 0.0),
            scale=(0.9, 1.15, 0.9),
            class_id=1,
            color=(0.95, 0.48, 0.15),
            instance_id=2,
            category_name="pyramid",
            texture_path="stripes",
        ),
        SceneObject(
            "green_ply_model",
            ply_example,
            position=(1.8, 0.0, -2.0),
            rotation=(0.0, 15.0, 0.0),
            scale=(0.85, 0.85, 0.85),
            class_id=2,
            color=(0.25, 0.80, 0.45),
            instance_id=3,
            category_name="tetrahedron",
        ),
    ]

    # Tự động nạp toàn bộ các file .obj / .ply bạn bỏ thêm vào thư mục assets/models/
    default_files = {"cube.obj", "pyramid.obj", "example_ascii.ply"}
    extra_files = sorted(
        p for p in models_dir.iterdir()
        if p.suffix.lower() in (".obj", ".ply") and p.name not in default_files
    )

    next_instance_id = 4
    next_class_id = 3
    fallback_idx = 0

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
            else:
                slot = FALLBACK_SLOTS[fallback_idx % len(FALLBACK_SLOTS)]
                fallback_idx += 1
                pos = slot["position"]
                rot = slot["rotation"]
                scl = slot["scale"]
                col = slot["color"]
                cat = stem
                tex = slot["texture_path"]

            objects.append(
                SceneObject(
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
            )
            print(f"[Loaded] {model_path.name} -> class_id={next_class_id}, instance_id={next_instance_id}")
            next_instance_id += 1
            next_class_id += 1
        except Exception as exc:
            print(f"[Warning] Could not load extra model {model_path.name}: {exc}")

    return SceneManager(objects)