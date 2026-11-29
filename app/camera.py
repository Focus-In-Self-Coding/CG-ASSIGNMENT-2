"""3D Orbit + Free-Look camera used for both preview and annotation rendering."""
from __future__ import annotations
import math
import glfw
import glm


class Camera:
    def __init__(self, position=(0.0, 1.8, 5.8), target=(0.0, 0.4, -0.5),
                 aspect=16 / 9, fov_degrees=50.0, near=0.1, far=100.0):
        self.world_up = glm.vec3(0.0, 1.0, 0.0)
        self.speed = 3.5
        self.sensitivity = 0.22
        self.fov = fov_degrees
        self.aspect = aspect
        self.near = near
        self.far = far
        self.front = glm.vec3(0.0, 0.0, -1.0)
        self.right = glm.vec3(1.0, 0.0, 0.0)
        self.up = glm.vec3(0.0, 1.0, 0.0)
        self._first_mouse = True
        self._last_x = 0.0
        self._last_y = 0.0
        self._drag_mode: str | None = None  # "orbit" or "look"
        self.look_at(position, target)

    def _update_vectors(self):
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        front = glm.vec3(
            math.cos(yaw) * math.cos(pitch),
            math.sin(pitch),
            math.sin(yaw) * math.cos(pitch),
        )
        self.front = glm.normalize(front)
        self.right = glm.normalize(glm.cross(self.front, self.world_up))
        self.up = glm.normalize(glm.cross(self.right, self.front))

    def look_at(self, position, target=(0.0, 0.4, -0.5)):
        """Place the camera at `position` and orient it towards `target`."""
        self.position = glm.vec3(*position)
        self.target = glm.vec3(*target)
        offset = self.target - self.position
        dist = float(glm.length(offset))
        direction = offset / dist if dist > 1e-6 else glm.vec3(0.0, 0.0, -1.0)
        self.pitch = max(-89.0, min(89.0, math.degrees(math.asin(float(direction.y)))))
        self.yaw = math.degrees(math.atan2(float(direction.z), float(direction.x)))
        self._update_vectors()

    def on_mouse_button(self, handle, button, action, _mods):
        if action == glfw.PRESS:
            self._last_x, self._last_y = glfw.get_cursor_pos(handle)
            self._first_mouse = False
            if button == glfw.MOUSE_BUTTON_LEFT:
                self._drag_mode = "orbit"
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                self._drag_mode = "look"
        elif action == glfw.RELEASE:
            if (button == glfw.MOUSE_BUTTON_LEFT and self._drag_mode == "orbit") or (
                button == glfw.MOUSE_BUTTON_RIGHT and self._drag_mode == "look"
            ):
                self._drag_mode = None

    def on_scroll(self, _handle, _xoffset, yoffset):
        dist = float(glm.length(self.target - self.position))
        step = max(0.25, dist * 0.12) * float(yoffset)
        new_dist = max(0.8, min(25.0, dist - step))
        self.position = self.target - self.front * new_dist

    def on_mouse_move(self, _window, x, y, captured: bool = False):
        if not captured and self._drag_mode is None:
            self._first_mouse = True
            return
        if self._first_mouse:
            self._last_x, self._last_y = x, y
            self._first_mouse = False
            return

        dx = (x - self._last_x) * self.sensitivity
        dy = (self._last_y - y) * self.sensitivity
        self._last_x, self._last_y = x, y

        dist = max(0.8, float(glm.length(self.target - self.position)))
        self.yaw += dx
        self.pitch = max(-89.0, min(89.0, self.pitch + dy))
        self._update_vectors()

        if self._drag_mode == "orbit" and not captured:
            self.position = self.target - self.front * dist
        else:
            self.target = self.position + self.front * dist

    def process_keyboard(self, handle, dt):
        velocity = self.speed * dt
        delta = glm.vec3(0.0)
        if glfw.get_key(handle, glfw.KEY_W) == glfw.PRESS:
            delta += self.front * velocity
        if glfw.get_key(handle, glfw.KEY_S) == glfw.PRESS:
            delta -= self.front * velocity
        if glfw.get_key(handle, glfw.KEY_A) == glfw.PRESS:
            delta -= self.right * velocity
        if glfw.get_key(handle, glfw.KEY_D) == glfw.PRESS:
            delta += self.right * velocity
        if glfw.get_key(handle, glfw.KEY_E) == glfw.PRESS:
            delta += self.world_up * velocity
        if glfw.get_key(handle, glfw.KEY_Q) == glfw.PRESS:
            delta -= self.world_up * velocity
        if glm.length(delta) > 0.0:
            self.position += delta
            self.target += delta

    def view_matrix(self):
        return glm.lookAt(self.position, self.position + self.front, self.up)

    def projection_matrix(self, aspect=None):
        return glm.perspective(glm.radians(self.fov), aspect or self.aspect,
                               self.near, self.far)

    def metadata(self):
        return {
            "position": [float(v) for v in self.position],
            "target": [float(v) for v in self.target],
            "yaw_degrees": float(self.yaw),
            "pitch_degrees": float(self.pitch),
            "fov_degrees": float(self.fov),
            "near": float(self.near),
            "far": float(self.far),
            "aspect": float(self.aspect),
        }