"""Write synchronized RGB, depth, masks, YOLO labels, COCO JSON and metadata."""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from PIL import Image

from annotations.bounding_box import bbox_from_mask, bbox_to_yolo
from annotations.segmentation import (
    decode_instance_ids,
    mask_for_instance,
    mask_to_polygons,
    mask_to_rle,
    colorize_instance_ids,
)
from annotations.depth_map import depth_preview_u16


class DatasetExporter:
    def __init__(self, output_dir: str | Path):
        self.root = Path(output_dir)
        self.images_dir = self.root / "images"
        self.depth_dir = self.root / "depth"
        self.mask_color_dir = self.root / "masks" / "instance_color"
        self.mask_vis_dir = self.root / "masks" / "instance_vis"
        self.instance_masks_dir = self.root / "masks" / "instances"
        self.labels_dir = self.root / "labels"
        self.metadata_dir = self.root / "metadata"
        self.coco_path = self.root / "annotations_coco.json"
        self.classes_path = self.root / "classes.txt"
        for directory in (
            self.images_dir,
            self.depth_dir,
            self.mask_color_dir,
            self.mask_vis_dir,
            self.instance_masks_dir,
            self.labels_dir,
            self.metadata_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _next_sample_id(self):
        existing = [int(p.stem) for p in self.images_dir.glob("*.png") if p.stem.isdigit()]
        return f"{max(existing, default=0) + 1:06d}"

    def _load_or_init_coco(self) -> dict:
        if self.coco_path.exists():
            try:
                return json.loads(self.coco_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {
            "info": {
                "description": "HCMUT CG Assignment 2 Synthetic Dataset",
                "version": "1.0",
                "year": 2026,
            },
            "images": [],
            "annotations": [],
            "categories": [],
        }

    def save_sample(self, sample: dict, scene, camera):
        sample_id = self._next_sample_id()
        image_int_id = int(sample_id)
        rgb = np.asarray(sample["rgb"], dtype=np.uint8)
        depth = np.asarray(sample["depth_meters"], dtype=np.float32)
        seg = np.asarray(sample["segmentation"], dtype=np.uint8)
        unoccluded_map = sample.get("unoccluded_pixels", {})
        height, width = rgb.shape[:2]
        if depth.shape != (height, width) or seg.shape[:2] != (height, width):
            raise ValueError("RGB, depth and segmentation dimensions must match")

        Image.fromarray(rgb).save(self.images_dir / f"{sample_id}.png")
        np.save(self.depth_dir / f"{sample_id}.npy", depth)
        Image.fromarray(depth_preview_u16(depth)).save(
            self.depth_dir / f"{sample_id}.png"
        )
        Image.fromarray(seg).save(self.mask_color_dir / f"{sample_id}.png")

        id_map = decode_instance_ids(seg)
        Image.fromarray(colorize_instance_ids(id_map)).save(
            self.mask_vis_dir / f"{sample_id}.png"
        )

        coco_data = self._load_or_init_coco()
        existing_cat_ids = {c["id"]: c for c in coco_data["categories"]}
        next_ann_id = max((a["id"] for a in coco_data["annotations"]), default=0) + 1

        coco_data["images"] = [
            img for img in coco_data["images"] if img["id"] != image_int_id
        ]
        coco_data["images"].append({
            "id": image_int_id,
            "file_name": f"images/{sample_id}.png",
            "width": width,
            "height": height,
        })
        coco_data["annotations"] = [
            ann for ann in coco_data["annotations"] if ann["image_id"] != image_int_id
        ]

        yolo_lines = []
        annotation_records = []
        for obj in scene.objects:
            if getattr(obj, "is_background", False):
                continue

            cat_name = getattr(obj, "category_name", obj.name)
            if obj.class_id not in existing_cat_ids:
                cat_entry = {"id": int(obj.class_id), "name": str(cat_name), "supercategory": "object"}
                coco_data["categories"].append(cat_entry)
                existing_cat_ids[obj.class_id] = cat_entry

            mask = mask_for_instance(id_map, obj.instance_id)
            bbox = bbox_from_mask(mask)
            visible = bbox is not None
            pixel_count = int(np.count_nonzero(mask))
            unoccluded_count = int(unoccluded_map.get(int(obj.instance_id), pixel_count))
            if unoccluded_count > 0:
                occlusion_ratio = round(max(0.0, min(1.0, 1.0 - (pixel_count / unoccluded_count))), 4)
            else:
                occlusion_ratio = 0.0

            if visible:
                mask_name = f"{sample_id}_{obj.instance_id:06d}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(
                    self.instance_masks_dir / mask_name
                )
                yolo = bbox_to_yolo(bbox, width, height)
                yolo_lines.append(f"{obj.class_id} " + " ".join(f"{v:.6f}" for v in yolo))

                polygons = mask_to_polygons(mask)
                coco_bbox = [
                    int(bbox["x_min"]),
                    int(bbox["y_min"]),
                    int(bbox["width"]),
                    int(bbox["height"]),
                ]
                coco_data["annotations"].append({
                    "id": next_ann_id,
                    "image_id": image_int_id,
                    "category_id": int(obj.class_id),
                    "instance_id": int(obj.instance_id),
                    "bbox": coco_bbox,
                    "area": float(pixel_count),
                    "segmentation": polygons,
                    "rle": mask_to_rle(mask),
                    "iscrowd": 0,
                })
                next_ann_id += 1
            else:
                mask_name = None

            annotation_records.append({
                "name": obj.name,
                "category_name": cat_name,
                "instance_id": obj.instance_id,
                "class_id": obj.class_id,
                "visible": visible,
                "is_occluded": bool(visible and occlusion_ratio > 0.01),
                "occlusion_ratio": occlusion_ratio,
                "pixel_count": pixel_count,
                "unoccluded_pixel_count": unoccluded_count,
                "bbox_pixels": bbox,
                "instance_mask": mask_name,
            })

        (self.labels_dir / f"{sample_id}.txt").write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
        )
        sorted_cats = sorted(coco_data["categories"], key=lambda c: c["id"])
        self.classes_path.write_text(
            "\n".join(f"{c['id']}: {c['name']}" for c in sorted_cats) + ("\n" if sorted_cats else ""),
            encoding="utf-8",
        )
        self.coco_path.write_text(json.dumps(coco_data, indent=2), encoding="utf-8")

        metadata = {
            "sample_id": sample_id,
            "image": f"images/{sample_id}.png",
            "depth_npy": f"depth/{sample_id}.npy",
            "depth_preview": f"depth/{sample_id}.png",
            "instance_color_mask": f"masks/instance_color/{sample_id}.png",
            "instance_vis_mask": f"masks/instance_vis/{sample_id}.png",
            "yolo_labels": f"labels/{sample_id}.txt",
            "coco_annotations": "annotations_coco.json",
            "image_width": width,
            "image_height": height,
            "rendering_config": {
                "light_position": list(getattr(scene, "light_pos", (3.5, 6.0, 4.0))),
                "light_color": list(getattr(scene, "light_color", (1.0, 1.0, 1.0))),
                "background_color": list(getattr(scene, "background_color", (0.055, 0.065, 0.085, 1.0))),
            },
            "camera": camera.metadata(),
            "objects": scene.metadata(),
            "annotations": annotation_records,
            "depth_convention": "positive camera-space distance in scene units; background=0",
        }
        (self.metadata_dir / f"{sample_id}.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return sample_id