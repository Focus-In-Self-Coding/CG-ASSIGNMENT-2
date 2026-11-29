"""OBJ and PLY (ASCII + Binary) triangle-mesh loaders with UV support."""
from __future__ import annotations
from pathlib import Path
import struct
import numpy as np
from scene.mesh import Mesh


_PLY_TYPE_MAP = {
    "char": "b", "int8": "b",
    "uchar": "B", "uint8": "B",
    "short": "h", "int16": "h",
    "ushort": "H", "uint16": "H",
    "int": "i", "int32": "i",
    "uint": "I", "uint32": "I",
    "float": "f", "float32": "f",
    "double": "d", "float64": "d",
}


def _triangle_normal(a, b, c):
    n = np.cross(b - a, c - a)
    length = np.linalg.norm(n)
    return n / length if length > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float32)


def _make_mesh(triangles, name, preserve_uv: bool = False):
    packed = []
    for tri in triangles:
        a, b, c = [np.asarray(v, dtype=np.float32) for v in tri]
        face_normal = _triangle_normal(a[:3], b[:3], c[:3])
        for vertex in (a, b, c):
            pos = vertex[:3]
            normal = (
                vertex[3:6]
                if len(vertex) >= 6 and np.linalg.norm(vertex[3:6]) > 1e-8
                else face_normal
            )
            if len(vertex) >= 8:
                uv = vertex[6:8]
            else:
                uv = np.array([pos[0] * 0.5 + 0.5, pos[1] * 0.5 + 0.5], dtype=np.float32)
            packed.append(np.concatenate((pos, normal, uv)))

    data = np.asarray(packed, dtype=np.float32)

    if name not in ("cube", "pyramid", "example_ascii") and len(data) > 0:
        positions = data[:, :3]
        min_pt = positions.min(axis=0)
        max_pt = positions.max(axis=0)

        # Center X/Z at 0 and place bottom Y at 0
        pivot = np.array([
            (min_pt[0] + max_pt[0]) * 0.5,
            min_pt[1],
            (min_pt[2] + max_pt[2]) * 0.5,
        ], dtype=np.float32)
        positions -= pivot

        max_extent = float((max_pt - min_pt).max())
        if max_extent > 1e-6:
            positions /= max_extent

        data[:, :3] = positions
        if not preserve_uv:
            data[:, 6] = np.clip(positions[:, 0] + 0.5, 0.0, 1.0)
            data[:, 7] = np.clip(positions[:, 1] + positions[:, 2] * 0.5, 0.0, 1.0)

    return Mesh(data, name=name)


def load_obj(path: str | Path) -> Mesh:
    path = Path(path)
    positions, normals, texcoords, triangles = [], [], [], []
    has_any_uv = False
    for line_no, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            positions.append(np.array(list(map(float, parts[1:4])), dtype=np.float32))
        elif parts[0] == "vt" and len(parts) >= 3:
            texcoords.append(np.array(list(map(float, parts[1:3])), dtype=np.float32))
        elif parts[0] == "vn" and len(parts) >= 4:
            normals.append(np.array(list(map(float, parts[1:4])), dtype=np.float32))
        elif parts[0] == "f" and len(parts) >= 4:
            face = []
            for token in parts[1:]:
                values = token.split("/")
                vi = int(values[0])
                vi = vi - 1 if vi > 0 else len(positions) + vi
                ti = None
                if len(values) >= 2 and values[1]:
                    ti = int(values[1])
                    ti = ti - 1 if ti > 0 else len(texcoords) + ti
                ni = None
                if len(values) >= 3 and values[2]:
                    ni = int(values[2])
                    ni = ni - 1 if ni > 0 else len(normals) + ni
                if vi < 0 or vi >= len(positions):
                    raise ValueError(f"Invalid vertex index at {path}:{line_no}")
                point = positions[vi]
                normal = normals[ni] if ni is not None and 0 <= ni < len(normals) else np.zeros(3, dtype=np.float32)
                if ti is not None and 0 <= ti < len(texcoords):
                    uv = texcoords[ti]
                    has_any_uv = True
                else:
                    uv = np.array([point[0] * 0.5 + 0.5, (point[1] + point[2]) * 0.5 + 0.5], dtype=np.float32)
                face.append(np.concatenate((point, normal, uv)))
            for i in range(1, len(face) - 1):
                triangles.append((face[0], face[i], face[i + 1]))
    if not triangles:
        raise ValueError(f"No faces found in OBJ file: {path}")
    return _make_mesh(triangles, path.stem, preserve_uv=has_any_uv)


def load_ply(path: str | Path) -> Mesh:
    path = Path(path)
    with path.open("rb") as f:
        first_line = f.readline().decode("ascii", errors="replace").strip()
        if first_line != "ply":
            raise ValueError(f"Not a PLY file: {path}")
        vertex_count = face_count = 0
        vertex_properties = []
        face_count_type = "uchar"
        face_index_type = "int"
        current_element = None
        fmt = None

        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF in PLY header: {path}")
            line = raw_line.decode("ascii", errors="replace").strip()
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                current_element = parts[1]
                if current_element == "vertex":
                    vertex_count = int(parts[2])
                elif current_element == "face":
                    face_count = int(parts[2])
            elif parts[0] == "property":
                if current_element == "vertex" and parts[1] != "list":
                    vertex_properties.append((parts[1], parts[-1]))
                elif current_element == "face" and parts[1] == "list":
                    face_count_type = parts[2]
                    face_index_type = parts[3]
            elif parts[0] == "end_header":
                break

        prop_names = [name for _, name in vertex_properties]
        if not all(k in prop_names for k in ("x", "y", "z")):
            raise ValueError("PLY vertex properties must include x, y, z")
        index = {name: i for i, name in enumerate(prop_names)}
        has_normals = all(k in index for k in ("nx", "ny", "nz"))
        has_uv = all(k in index for k in ("s", "t")) or all(k in index for k in ("u", "v"))
        u_key, v_key = ("s", "t") if all(k in index for k in ("s", "t")) else ("u", "v")

        vertices = []
        triangles = []

        if fmt == "ascii":
            for _ in range(vertex_count):
                values = list(map(float, f.readline().decode("utf-8", errors="replace").split()))
                xyz = [values[index[k]] for k in ("x", "y", "z")]
                nrm = [values[index[k]] for k in ("nx", "ny", "nz")] if has_normals else [0.0, 0.0, 0.0]
                uv = [values[index[u_key]], values[index[v_key]]] if has_uv else [xyz[0] * 0.5 + 0.5, xyz[1] * 0.5 + 0.5]
                vertices.append(np.array(xyz + nrm + uv, dtype=np.float32))
            for _ in range(face_count):
                values = list(map(int, f.readline().decode("utf-8", errors="replace").split()))
                if not values:
                    continue
                count, face = values[0], values[1:1 + values[0]]
                if count < 3:
                    continue
                if min(face) < 0 or max(face) >= len(vertices):
                    raise ValueError("PLY face references an invalid vertex")
                for i in range(1, count - 1):
                    triangles.append((vertices[face[0]], vertices[face[i]], vertices[face[i + 1]]))

        elif fmt in ("binary_little_endian", "binary_big_endian"):
            endian = "<" if fmt == "binary_little_endian" else ">"
            v_fmt = endian + "".join(_PLY_TYPE_MAP[t] for t, _ in vertex_properties)
            v_size = struct.calcsize(v_fmt)
            for _ in range(vertex_count):
                buf = f.read(v_size)
                values = struct.unpack(v_fmt, buf)
                xyz = [float(values[index[k]]) for k in ("x", "y", "z")]
                nrm = [float(values[index[k]]) for k in ("nx", "ny", "nz")] if has_normals else [0.0, 0.0, 0.0]
                uv = [float(values[index[u_key]]), float(values[index[v_key]])] if has_uv else [xyz[0] * 0.5 + 0.5, xyz[1] * 0.5 + 0.5]
                vertices.append(np.array(xyz + nrm + uv, dtype=np.float32))

            c_fmt = endian + _PLY_TYPE_MAP[face_count_type]
            c_size = struct.calcsize(c_fmt)
            i_code = _PLY_TYPE_MAP[face_index_type]
            for _ in range(face_count):
                count = struct.unpack(c_fmt, f.read(c_size))[0]
                idx_fmt = endian + (i_code * count)
                face = struct.unpack(idx_fmt, f.read(struct.calcsize(idx_fmt)))
                if count < 3:
                    continue
                for i in range(1, count - 1):
                    triangles.append((vertices[face[0]], vertices[face[i]], vertices[face[i + 1]]))
        else:
            raise ValueError(f"Unsupported PLY format: {fmt}")

    if not triangles:
        raise ValueError(f"No faces found in PLY file: {path}")
    return _make_mesh(triangles, path.stem, preserve_uv=has_uv)


load_ascii_ply = load_ply


def load_mesh(path: str | Path) -> Mesh:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".obj":
        return load_obj(path)
    if suffix == ".ply":
        return load_ply(path)
    raise ValueError(f"Unsupported model format '{suffix}'. Expected .obj or .ply")