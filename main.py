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


def main():
    args = parse_args()
    window = Window(args.width, args.height, "CG Assignment 2 - Synthetic Image Generator")
    camera = Camera(aspect=args.width / args.height)
    scene = create_demo_scene()
    renderer = Renderer(args.width, args.height, Path(__file__).parent / "shaders")
    exporter = DatasetExporter(args.output)
    state = {"capture": False, "randomize": False, "batch": 0}

    def on_key(handle, key, _scancode, action, _mods):
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            if window.mouse_captured:
                window.set_mouse_capture(False)
            else:
                glfw.set_window_should_close(handle, True)
        elif key == glfw.KEY_X and action == glfw.PRESS:
            state["capture"] = True
        elif key == glfw.KEY_R and action == glfw.PRESS:
            state["randomize"] = True
        elif key == glfw.KEY_B and action == glfw.PRESS:
            state["batch"] = args.batch_size
        elif key == glfw.KEY_ENTER and action == glfw.PRESS:
            window.set_mouse_capture(True)

    window.set_key_callback(on_key)

    def on_cursor_move(handle, x, y):
        if window.mouse_captured:
            camera.on_mouse_move(handle, x, y)
        else:
            camera._first_mouse = True

    window.set_cursor_callback(on_cursor_move)

    print("\n=== Controls ===")
    print("  WASD / Q,E : Move camera       | ENTER : Capture mouse")
    print("  R          : Randomize scene   | X     : Export 1 sample")
    print(f"  B          : Batch export ({args.batch_size} randomized samples)")
    print("  ESC        : Release mouse / Close window\n")

    try:
        # Non-interactive CLI batch mode if --num-samples > 0
        if args.num_samples > 0:
            for i in range(args.num_samples):
                scene.randomize(camera=camera)
                sample = renderer.capture(scene, camera)
                sample_id = exporter.save_sample(sample, scene, camera)
                print(f"[{i + 1}/{args.num_samples}] Saved sample {sample_id}")
            print(f"Finished generating {args.num_samples} samples in {args.output.resolve()}")
            return

        while not window.should_close():
            dt = window.tick()
            camera.process_keyboard(window.handle, dt)

            if state["randomize"]:
                state["randomize"] = False
                scene.randomize(camera=camera)
                print("Scene randomized (objects, lighting, textures, camera).")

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

            renderer.render_to_window(scene, camera, window.width, window.height)
            window.swap_buffers()
    finally:
        renderer.close()
        window.close()


if __name__ == "__main__":
    main()