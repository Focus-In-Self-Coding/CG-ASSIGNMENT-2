"""OpenGL renderer with RGB, live Segmentation/Depth preview modes, and dataset capture."""
from __future__ import annotations
import ctypes
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from OpenGL.GL import *
import glm

from annotations.depth_map import depth_buffer_to_meters, depth_preview_u16
from annotations.segmentation import decode_instance_ids, colorize_instance_ids


_HUD_VS = """#version 330 core
layout (location = 0) in vec2 a_pos;
layout (location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

_HUD_FS = """#version 330 core
in vec2 v_uv;
out vec4 FragColor;
uniform sampler2D u_hud_tex;
void main() {
    FragColor = texture(u_hud_tex, v_uv);
}
"""


class Renderer:
    def __init__(self, width: int, height: int, shader_dir: Path):
        self.width, self.height = width, height
        self.shader_dir = Path(shader_dir)
        self.rgb_program = self._create_program("vertex.glsl", "fragment.glsl")
        self.seg_program = self._create_program("vertex.glsl", "segmentation.glsl")
        self.hud_program = self._create_program_from_sources(_HUD_VS, _HUD_FS)
        self.texture_cache: dict[str, int] = {}
        self._mesh_bounds_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._hud_text_cache: str = ""
        self._hud_tex = 0
        self._hud_vao = 0
        self._hud_vbo = 0
        self._box_vao = 0
        self._box_vbo = 0
        self._preview_tex = 0
        self._create_framebuffer()
        self._init_preview_overlays()
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LESS)
        glDisable(GL_CULL_FACE)

    def _read_shader(self, name):
        return (self.shader_dir / name).read_text(encoding="utf-8")

    def _compile_shader(self, source, kind):
        shader = glCreateShader(kind)
        glShaderSource(shader, source)
        glCompileShader(shader)
        if not glGetShaderiv(shader, GL_COMPILE_STATUS):
            message = glGetShaderInfoLog(shader).decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader compilation failed ({kind}):\n{message}")
        return shader

    def _create_program_from_sources(self, vs_src: str, fs_src: str):
        vs = self._compile_shader(vs_src, GL_VERTEX_SHADER)
        fs = self._compile_shader(fs_src, GL_FRAGMENT_SHADER)
        program = glCreateProgram()
        glAttachShader(program, vs)
        glAttachShader(program, fs)
        glLinkProgram(program)
        glDeleteShader(vs)
        glDeleteShader(fs)
        if not glGetProgramiv(program, GL_LINK_STATUS):
            message = glGetProgramInfoLog(program).decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader link failed:\n{message}")
        return program

    def _create_program(self, vertex_name, fragment_name):
        return self._create_program_from_sources(
            self._read_shader(vertex_name),
            self._read_shader(fragment_name),
        )

    def _init_preview_overlays(self):
        edges = np.array([
            [0,0,0],[1,0,0], [1,0,0],[1,0,1], [1,0,1],[0,0,1], [0,0,1],[0,0,0],
            [0,1,0],[1,1,0], [1,1,0],[1,1,1], [1,1,1],[0,1,1], [0,1,1],[0,1,0],
            [0,0,0],[0,1,0], [1,0,0],[1,1,0], [1,0,1],[1,1,1], [0,0,1],[0,1,1],
        ], dtype=np.float32)
        self._box_vao = glGenVertexArrays(1)
        self._box_vbo = glGenBuffers(1)
        glBindVertexArray(self._box_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._box_vbo)
        glBufferData(GL_ARRAY_BUFFER, edges.nbytes, edges, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * edges.itemsize, ctypes.c_void_p(0))
        glBindVertexArray(0)

        self._hud_vao = glGenVertexArrays(1)
        self._hud_vbo = glGenBuffers(1)
        glBindVertexArray(self._hud_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._hud_vbo)
        glBufferData(GL_ARRAY_BUFFER, 6 * 4 * 4, None, GL_DYNAMIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(8))
        glBindVertexArray(0)

        self._hud_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self._hud_tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

        self._preview_tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self._preview_tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindTexture(GL_TEXTURE_2D, 0)

    def _create_framebuffer(self):
        self.fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)

        self.color_texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.color_texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, self.width, self.height, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                GL_TEXTURE_2D, self.color_texture, 0)

        self.depth_texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.depth_texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, self.width,
                     self.height, 0, GL_DEPTH_COMPONENT, GL_FLOAT, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                GL_TEXTURE_2D, self.depth_texture, 0)

        glDrawBuffers(1, [GL_COLOR_ATTACHMENT0])
        status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        if status != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"Framebuffer is incomplete: 0x{status:x}")

    def _get_or_load_texture(self, tex_key: str | Path) -> int:
        key = str(tex_key)
        if key in self.texture_cache:
            return self.texture_cache[key]

        size = 256
        y, x = np.ogrid[:size, :size]
        if key == "checkerboard":
            mask = ((x // 32) + (y // 32)) % 2 == 0
            img = np.where(mask[..., None], [228, 228, 232], [85, 90, 102]).astype(np.uint8)
        elif key == "grid":
            img = np.full((size, size, 3), 215, dtype=np.uint8)
            img[::32, :] = [125, 132, 142]
            img[:, ::32] = [125, 132, 142]
        elif key == "stripes":
            mask = ((x + y) // 24) % 2 == 0
            img = np.where(mask[..., None], [240, 240, 240], [165, 165, 165]).astype(np.uint8)
        elif key == "wood":
            xf = x / float(size)
            yf = y / float(size)
            rings = np.sin((xf * 10.0 + np.sin(yf * 6.0) * 0.45) * np.pi)
            grain = np.sin(yf * 90.0 + xf * 12.0) * 0.12
            tone = np.clip(0.76 + 0.16 * rings + grain, 0.45, 1.0)
            img = np.stack([tone * 245, tone * 215, tone * 185], axis=-1).astype(np.uint8)
        elif key == "fabric":
            warp = ((x // 2) % 2 == 0).astype(np.float32)
            weft = ((y // 2) % 2 == 0).astype(np.float32)
            weave = 0.78 + 0.14 * (warp * 0.6 + weft * 0.4)
            img = np.repeat((weave[..., None] * 245).astype(np.uint8), 3, axis=-1)
        elif key == "tile":
            img = np.full((size, size, 3), 225, dtype=np.uint8)
            tile_id = ((x // 64) + (y // 64) * 3) % 3
            img[tile_id == 1] = [212, 212, 216]
            img[tile_id == 2] = [234, 233, 229]
            grout = (x % 64 < 2) | (y % 64 < 2)
            img[grout] = [140, 142, 148]
        elif key == "marble":
            xf = x / float(size)
            yf = y / float(size)
            vein = np.abs(np.sin((xf * 3.2 + yf * 2.4 + np.sin(xf * 9.0) * 0.25) * np.pi))
            val = np.clip(215 + 38 * (vein ** 0.45), 175, 252).astype(np.uint8)
            img = np.stack([val, val, np.clip(val + 3, 0, 255)], axis=-1).astype(np.uint8)
        else:
            pil_img = Image.open(key).convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
            img = np.asarray(pil_img, dtype=np.uint8)

        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, img.shape[1], img.shape[0], 0,
                     GL_RGB, GL_UNSIGNED_BYTE, img)
        glGenerateMipmap(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, 0)

        self.texture_cache[key] = tex_id
        return tex_id

    @staticmethod
    def _uniform(program, name):
        return glGetUniformLocation(program, name)

    def _mat4(self, program, name, matrix):
        glUniformMatrix4fv(self._uniform(program, name), 1, GL_FALSE,
                           glm.value_ptr(matrix))

    def _render_scene(self, scene, camera, program, segmentation=False, target_objects=None):
        glUseProgram(program)
        view = camera.view_matrix()
        projection = camera.projection_matrix(self.width / self.height)
        self._mat4(program, "u_view", view)
        self._mat4(program, "u_projection", projection)
        if not segmentation:
            light_pos = getattr(scene, "light_pos", (3.5, 6.0, 4.0))
            light_color = getattr(scene, "light_color", (1.0, 1.0, 1.0))
            glUniform3f(self._uniform(program, "u_light_pos"), *light_pos)
            glUniform3f(self._uniform(program, "u_view_pos"),
                        camera.position.x, camera.position.y, camera.position.z)
            glUniform3f(self._uniform(program, "u_light_color"), *light_color)

        objects = scene.objects if target_objects is None else target_objects
        for obj in objects:
            model = obj.model_matrix()
            self._mat4(program, "u_model", model)
            if segmentation:
                if getattr(obj, "is_background", False):
                    glUniform3f(self._uniform(program, "u_object_color"), 0.0, 0.0, 0.0)
                else:
                    r, g, b = obj.instance_color()
                    glUniform3f(self._uniform(program, "u_object_color"), r, g, b)
            else:
                glUniform3f(self._uniform(program, "u_color"), *obj.color)
                tex_path = getattr(obj, "texture_path", None)
                use_tex_loc = self._uniform(program, "u_use_texture")
                if tex_path and use_tex_loc != -1:
                    tex_id = self._get_or_load_texture(tex_path)
                    glActiveTexture(GL_TEXTURE0)
                    glBindTexture(GL_TEXTURE_2D, tex_id)
                    glUniform1i(self._uniform(program, "u_texture"), 0)
                    glUniform1i(use_tex_loc, 1)
                elif use_tex_loc != -1:
                    glUniform1i(use_tex_loc, 0)

            obj.mesh.draw()
        glBindTexture(GL_TEXTURE_2D, 0)
        glUseProgram(0)

    def _draw_fullscreen_rgb(self, rgb_top_down: np.ndarray, window_width: int, window_height: int):
        flipped = np.ascontiguousarray(np.flipud(rgb_top_down), dtype=np.uint8)
        h, w = flipped.shape[:2]
        glBindTexture(GL_TEXTURE_2D, self._preview_tex)
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, flipped)

        quad = np.array([
            -1.0, -1.0, 0.0, 0.0,
             1.0, -1.0, 1.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0, -1.0, 0.0, 0.0,
             1.0,  1.0, 1.0, 1.0,
            -1.0,  1.0, 0.0, 1.0,
        ], dtype=np.float32)

        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, window_width, window_height)
        glDisable(GL_DEPTH_TEST)
        glUseProgram(self.hud_program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self._preview_tex)
        glUniform1i(self._uniform(self.hud_program, "u_hud_tex"), 0)
        glBindVertexArray(self._hud_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._hud_vbo)
        glBufferSubData(GL_ARRAY_BUFFER, 0, quad.nbytes, quad)
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glUseProgram(0)
        glEnable(GL_DEPTH_TEST)

    def _draw_selection_box(self, obj, camera, aspect: float):
        if obj is None:
            return
        mesh_key = id(obj.mesh)
        if mesh_key not in self._mesh_bounds_cache:
            pts = obj.mesh.vertices[:, :3]
            self._mesh_bounds_cache[mesh_key] = (pts.min(axis=0), pts.max(axis=0))
        bmin, bmax = self._mesh_bounds_cache[mesh_key]
        pad = 0.015
        bmin_p = bmin - pad
        size = np.maximum((bmax + pad) - bmin_p, 1e-4)

        box_model = obj.model_matrix()
        box_model = glm.translate(box_model, glm.vec3(float(bmin_p[0]), float(bmin_p[1]), float(bmin_p[2])))
        box_model = glm.scale(box_model, glm.vec3(float(size[0]), float(size[1]), float(size[2])))

        glUseProgram(self.seg_program)
        self._mat4(self.seg_program, "u_model", box_model)
        self._mat4(self.seg_program, "u_view", camera.view_matrix())
        self._mat4(self.seg_program, "u_projection", camera.projection_matrix(aspect))
        glUniform3f(self._uniform(self.seg_program, "u_object_color"), 1.0, 0.92, 0.15)
        glBindVertexArray(self._box_vao)
        glDrawArrays(GL_LINES, 0, 24)
        glBindVertexArray(0)
        glUseProgram(0)

    def _draw_hud_overlay(self, lines: list[str], window_width: int, window_height: int):
        if not lines:
            return
        joined = "\n".join(lines)
        if joined != self._hud_text_cache:
            self._hud_text_cache = joined
            font = ImageFont.load_default()
            pad_x, pad_y = 10, 8
            line_h = 15
            max_chars = max(len(line) for line in lines)
            tex_w = max(260, max_chars * 6 + pad_x * 2)
            tex_h = len(lines) * line_h + pad_y * 2

            img = Image.new("RGBA", (tex_w, tex_h), (12, 16, 24, 195))
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, tex_w - 1, tex_h - 1], outline=(90, 175, 255, 220), width=1)
            for idx, line in enumerate(lines):
                color = (255, 235, 110, 255) if idx == 0 else (235, 242, 250, 255)
                draw.text((pad_x, pad_y + idx * line_h), line, fill=color, font=font)

            rgba = np.asarray(img.transpose(Image.FLIP_TOP_BOTTOM), dtype=np.uint8)
            self._hud_size = (tex_w, tex_h)
            glBindTexture(GL_TEXTURE_2D, self._hud_tex)
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, tex_w, tex_h, 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, rgba)
            glBindTexture(GL_TEXTURE_2D, 0)

        tex_w, tex_h = self._hud_size
        scale_ui = 1.35
        disp_w = tex_w * scale_ui
        disp_h = tex_h * scale_ui
        x0 = -1.0 + (24.0 / max(window_width, 1))
        y1 = 1.0 - (24.0 / max(window_height, 1))
        x1 = x0 + (2.0 * disp_w / max(window_width, 1))
        y0 = y1 - (2.0 * disp_h / max(window_height, 1))

        quad = np.array([
            x0, y0, 0.0, 0.0,
            x1, y0, 1.0, 0.0,
            x1, y1, 1.0, 1.0,
            x0, y0, 0.0, 0.0,
            x1, y1, 1.0, 1.0,
            x0, y1, 0.0, 1.0,
        ], dtype=np.float32)

        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glUseProgram(self.hud_program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self._hud_tex)
        glUniform1i(self._uniform(self.hud_program, "u_hud_tex"), 0)

        glBindVertexArray(self._hud_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self._hud_vbo)
        glBufferSubData(GL_ARRAY_BUFFER, 0, quad.nbytes, quad)
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glUseProgram(0)
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)

    def _begin_offscreen(self, clear_color=(0.055, 0.065, 0.085, 1.0)):
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glViewport(0, 0, self.width, self.height)
        glClearColor(*clear_color)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    def _blit_to_screen(self, window_width=None, window_height=None):
        ww = window_width or self.width
        wh = window_height or self.height
        glBindFramebuffer(GL_READ_FRAMEBUFFER, self.fbo)
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0)
        glBlitFramebuffer(0, 0, self.width, self.height, 0, 0, ww, wh,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def render_to_window(self, scene, camera, window_width=None, window_height=None,
                         selected_obj=None, hud_lines: list[str] | None = None,
                         view_mode: str = "rgb"):
        ww = window_width or self.width
        wh = window_height or self.height
        bg = getattr(scene, "background_color", (0.12, 0.15, 0.20, 1.0))

        if view_mode == "segmentation":
            glDisable(GL_DITHER)
            self._begin_offscreen(clear_color=(0.0, 0.0, 0.0, 1.0))
            self._render_scene(scene, camera, self.seg_program, segmentation=True)
            glFinish()
            seg_rgb = self._read_color()
            glEnable(GL_DITHER)
            vis = colorize_instance_ids(decode_instance_ids(seg_rgb))
            self._draw_fullscreen_rgb(vis, ww, wh)
        elif view_mode == "depth":
            self._begin_offscreen(clear_color=bg)
            self._render_scene(scene, camera, self.rgb_program, segmentation=False)
            glFinish()
            depth_m = depth_buffer_to_meters(self._read_depth(), camera.near, camera.far)
            d16 = depth_preview_u16(depth_m)
            d8 = (d16 >> 8).astype(np.uint8)
            depth_vis = np.stack([d8 // 3, d8, np.minimum(255, d8.astype(np.uint16) * 2).astype(np.uint8)], axis=-1)
            self._draw_fullscreen_rgb(depth_vis, ww, wh)
        else:
            self._begin_offscreen(clear_color=bg)
            self._render_scene(scene, camera, self.rgb_program, segmentation=False)
            self._blit_to_screen(ww, wh)

        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glViewport(0, 0, ww, wh)
        if selected_obj is not None:
            self._draw_selection_box(selected_obj, camera, ww / max(wh, 1))
        if hud_lines:
            self._draw_hud_overlay(hud_lines, ww, wh)

    def _read_color(self):
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        raw = glReadPixels(0, 0, self.width, self.height, GL_RGBA, GL_UNSIGNED_BYTE)
        image = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 4)
        return np.flipud(image[:, :, :3]).copy()

    def _read_depth(self):
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        raw = glReadPixels(0, 0, self.width, self.height, GL_DEPTH_COMPONENT, GL_FLOAT)
        depth = np.frombuffer(raw, dtype=np.float32).reshape(self.height, self.width)
        return np.flipud(depth).copy()

    def _measure_unoccluded_pixels(self, scene, camera) -> dict[int, int]:
        """Render each foreground object in isolation to compute exact occlusion ratios."""
        unoccluded: dict[int, int] = {}
        for obj in scene.objects:
            if getattr(obj, "is_background", False):
                continue
            self._begin_offscreen(clear_color=(0.0, 0.0, 0.0, 1.0))
            self._render_scene(scene, camera, self.seg_program, segmentation=True, target_objects=[obj])
            glFinish()
            solo = self._read_color()
            unoccluded[int(obj.instance_id)] = int(np.count_nonzero(np.any(solo > 0, axis=-1)))
        return unoccluded

    def capture(self, scene, camera):
        """Render clean dataset arrays (no HUD/wireframes) with top-left image origin."""
        bg = getattr(scene, "background_color", (0.12, 0.15, 0.20, 1.0))
        self._begin_offscreen(clear_color=bg)
        self._render_scene(scene, camera, self.rgb_program, segmentation=False)
        glFinish()
        rgb = self._read_color()
        depth_buffer = self._read_depth()
        depth_meters = depth_buffer_to_meters(depth_buffer, camera.near, camera.far)

        glDisable(GL_DITHER)
        glDisable(GL_BLEND)
        self._begin_offscreen(clear_color=(0.0, 0.0, 0.0, 1.0))
        self._render_scene(scene, camera, self.seg_program, segmentation=True)
        glFinish()
        segmentation = self._read_color()

        unoccluded_pixels = self._measure_unoccluded_pixels(scene, camera)

        glEnable(GL_DITHER)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        return {
            "rgb": rgb,
            "depth_meters": depth_meters,
            "depth_buffer": depth_buffer,
            "segmentation": segmentation,
            "unoccluded_pixels": unoccluded_pixels,
        }

    def close(self):
        for program in (
            getattr(self, "rgb_program", 0),
            getattr(self, "seg_program", 0),
            getattr(self, "hud_program", 0),
        ):
            if program:
                glDeleteProgram(program)
        for name in ("color_texture", "depth_texture", "_hud_tex", "_preview_tex"):
            value = getattr(self, name, 0)
            if value:
                glDeleteTextures([value])
        if getattr(self, "texture_cache", None):
            glDeleteTextures(list(self.texture_cache.values()))
            self.texture_cache.clear()
        for vbo in (getattr(self, "_hud_vbo", 0), getattr(self, "_box_vbo", 0)):
            if vbo:
                glDeleteBuffers(1, [vbo])
        for vao in (getattr(self, "_hud_vao", 0), getattr(self, "_box_vao", 0)):
            if vao:
                glDeleteVertexArrays(1, [vao])
        if getattr(self, "fbo", 0):
            glDeleteFramebuffers(1, [self.fbo])