"""Entry point for the Assignment 2 synthetic image generator."""
from __future__ import annotations

import argparse
from pathlib import Path

import glfw

from app.window import Window
from app.renderer import Renderer
from app.camera import Camera
from dataset.exporter import DatasetExporter
from scene.demo_scene import create_demo_scene


VIEW_MODES = ["rgb", "segmentation", "depth"]


def parse_args():
    parser = argparse.ArgumentParser(description="Synthetic image generator")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Number of samples exported when pressing B")
    parser.add_argument("--num-samples", type=int, default=0,
                        help="If > 0, automatically generate N randomized samples and exit")
    return parser.parse_args()


def build_hud_lines(scene, batch_size: int, show_hud: bool, view_mode: str) -> list[str]:
    sel = scene.selected_object()
    mode_label = view_mode.upper()
    if not show_hud:
        if sel is None:
            return [f"View: {mode_label} | Press [H] to show controls"]
        return [f"View: {mode_label} | Selected: {sel.name} ({sel.category_name}) | [H] Help"]

    if sel is not None:
        px, py, pz = sel.position
        header = f"VIEW: {mode_label} | SELECTED: {sel.name} [{sel.category_name}, id={sel.instance_id}] ({px:.2f}, {py:.2f}, {pz:.2f})"
    else:
        header = f"VIEW: {mode_label} | SELECTED: None"

    return [
        header,
        "Camera : Left-Drag Orbit | Right-Drag Look | Wheel Zoom | WASD/QE Move",
        "Object : [TAB] Next Obj | [Arrows/PgUp/PgDn] Move | [ [ / ] ] Rotate | [-/=] Scale",
        f"Scene  : [V] View Mode | [L] Light | [G] Background | [R] Randomize | [X] Save | [B] Batch ({batch_size})",
        "UI     : [H] Hide/Show Help | [ESC] Quit",
    ]


def main():
    args = parse_args()
    window = Window(args.width, args.height, "CG Assignment 2 - Synthetic Image Generator")
    camera = Camera(aspect=args.width / args.height)
    scene = create_demo_scene()
    renderer = Renderer(args.width, args.height, Path(__file__).parent / "shaders")
    exporter = DatasetExporter(args.output)
    state = {"capture": False, "randomize": False, "batch": 0, "show_hud": True, "view_idx": 0}

    def on_key(handle, key, _scancode, action, _mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            if window.mouse_captured:
                window.set_mouse_capture(False)
            else:
                glfw.set_window_should_close(handle, True)
        elif key == glfw.KEY_H and action == glfw.PRESS:
            state["show_hud"] = not state["show_hud"]
        elif key == glfw.KEY_V and action == glfw.PRESS:
            state["view_idx"] = (state["view_idx"] + 1) % len(VIEW_MODES)
            print(f"Preview view mode: {VIEW_MODES[state['view_idx']].upper()}")
        elif key == glfw.KEY_X and action == glfw.PRESS:
            state["capture"] = True
        elif key == glfw.KEY_R and action == glfw.PRESS:
            state["randomize"] = True
        elif key == glfw.KEY_B and action == glfw.PRESS:
            state["batch"] = args.batch_size
        elif key == glfw.KEY_ENTER and action == glfw.PRESS:
            window.set_mouse_capture(True)
        elif key == glfw.KEY_TAB and action == glfw.PRESS:
            sel = scene.select_next()
            if sel is not None:
                print(f"Selected object: {sel.name} (class={sel.category_name}, instance_id={sel.instance_id})")
        elif key == glfw.KEY_LEFT:
            scene.move_selected(dx=-0.15)
        elif key == glfw.KEY_RIGHT:
            scene.move_selected(dx=0.15)
        elif key == glfw.KEY_UP:
            scene.move_selected(dz=-0.15)
        elif key == glfw.KEY_DOWN:
            scene.move_selected(dz=0.15)
        elif key == glfw.KEY_PAGE_UP:
            scene.move_selected(dy=0.15)
        elif key == glfw.KEY_PAGE_DOWN:
            scene.move_selected(dy=-0.15)
        elif key == glfw.KEY_LEFT_BRACKET:
            scene.rotate_selected(dy_deg=-15.0)
        elif key == glfw.KEY_RIGHT_BRACKET:
            scene.rotate_selected(dy_deg=15.0)
        elif key == glfw.KEY_MINUS:
            scene.scale_selected(factor=0.9)
        elif key == glfw.KEY_EQUAL:
            scene.scale_selected(factor=1.1)
        elif key == glfw.KEY_L and action == glfw.PRESS:
            scene.cycle_lighting()
            print(f"Lighting updated: pos={scene.light_pos}, color={scene.light_color}")
        elif key == glfw.KEY_G and action == glfw.PRESS:
            scene.cycle_background()
            print("Background & room surface preset updated.")

    window.set_key_callback(on_key)
    window.set_mouse_button_callback(camera.on_mouse_button)
    window.set_scroll_callback(camera.on_scroll)
    window.set_cursor_callback(lambda h, x, y: camera.on_mouse_move(h, x, y, window.mouse_captured))

    try:
        if args.num_samples > 0:
            for i in range(args.num_samples):
                scene.randomize(camera=camera)
                sample = renderer.capture(scene, camera)
                sample_id = exporter.save_sample(sample, scene, camera)
                print(f"[{i + 1}/{args.num_samples}] Saved sample {sample_id}")
            print(f"Finished generating {args.num_samples} samples in {args.output.resolve()}")
            return

        last_title = ""
        while not window.should_close():
            dt = window.tick()
            camera.process_keyboard(window.handle, dt)

            if state["randomize"]:
                state["randomize"] = False
                scene.randomize(camera=camera)
                print("Scene randomized (objects, lighting, background, textures, camera).")

            if state["capture"]:
                state["capture"] = False
                sample = renderer.capture(scene, camera)
                sample_id = exporter.save_sample(sample, scene, camera)
                print(f"Saved dataset sample: {sample_id} -> {args.output.resolve()}")

            if state["batch"] > 0:
                total = state["batch"]
                state["batch"] = 0
                print(f"Starting batch generation of {total} samples...")
                for i in range(total):
                    scene.randomize(camera=camera)
                    renderer.render_to_window(scene, camera, window.width, window.height)
                    window.swap_buffers()
                    sample = renderer.capture(scene, camera)
                    sample_id = exporter.save_sample(sample, scene, camera)
                    print(f"  [{i + 1}/{total}] Saved sample {sample_id}")
                print(f"Batch export complete! Check {args.output.resolve()}")

            sel = scene.selected_object()
            view_mode = VIEW_MODES[state["view_idx"]]
            title = (
                f"CG Assignment 2 | View: {view_mode.upper()} | Active: {sel.name} ({sel.category_name}) | [H] Help"
                if sel else f"CG Assignment 2 | View: {view_mode.upper()}"
            )
            if title != last_title:
                window.set_title(title)
                last_title = title

            hud_lines = build_hud_lines(scene, args.batch_size, state["show_hud"], view_mode)
            renderer.render_to_window(
                scene,
                camera,
                window.width,
                window.height,
                selected_obj=sel,
                hud_lines=hud_lines,
                view_mode=view_mode,
            )
            window.swap_buffers()
    finally:
        renderer.close()
        window.close()


if __name__ == "__main__":
    main()