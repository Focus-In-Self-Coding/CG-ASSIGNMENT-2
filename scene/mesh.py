"""CPU mesh data and lazy OpenGL upload with position, normal, and UV support."""
from __future__ import annotations
import ctypes
import numpy as np
from OpenGL.GL import *


class Mesh:
    def __init__(self, vertices: np.ndarray, name="mesh"):
        vertices = np.asarray(vertices, dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[1] not in (6, 8):
            raise ValueError("Mesh vertices must be an Nx6 (pos+normal) or Nx8 (pos+normal+uv) array")
        if len(vertices) == 0:
            raise ValueError("Mesh has no triangle vertices")
        if vertices.shape[1] == 6:
            uvs = np.zeros((len(vertices), 2), dtype=np.float32)
            vertices = np.hstack((vertices, uvs))
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float32)
        self.name = name
        self.bounds_min = self.vertices[:, :3].min(axis=0)
        self.bounds_max = self.vertices[:, :3].max(axis=0)
        self.min_y = float(self.bounds_min[1])
        self.max_y = float(self.bounds_max[1])
        self.vao = 0
        self.vbo = 0

    def upload(self):
        if self.vao:
            return
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, self.vertices.nbytes, self.vertices, GL_STATIC_DRAW)
        stride = 8 * self.vertices.itemsize
        # location 0: position (vec3)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        # location 1: normal (vec3)
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                              ctypes.c_void_p(3 * self.vertices.itemsize))
        # location 2: texcoord (vec2)
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride,
                              ctypes.c_void_p(6 * self.vertices.itemsize))
        glBindVertexArray(0)

    def draw(self):
        self.upload()
        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLES, 0, len(self.vertices))
        glBindVertexArray(0)

    def close(self):
        if self.vbo:
            glDeleteBuffers(1, [self.vbo])
            self.vbo = 0
        if self.vao:
            glDeleteVertexArrays(1, [self.vao])
            self.vao = 0