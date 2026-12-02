"""numpy-only STL export of the 2U chassis + radiator plate (cadquery skipped on purpose)."""
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def box_tris(x0, x1, y0, y1, z0, z1):
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
         (2, 3, 7), (2, 7, 6), (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7)]
    return [v[list(t)] for t in f]


def write_stl(path, tris, name="solid"):
    with open(path, "w") as fh:
        fh.write(f"solid {name}\n")
        for t in tris:
            n = np.cross(t[1] - t[0], t[2] - t[0]); n = n / (np.linalg.norm(n) or 1)
            fh.write(f" facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n  outer loop\n")
            for p in t:
                fh.write(f"   vertex {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")
            fh.write("  endloop\n endfacet\n")
        fh.write(f"endsolid {name}\n")


def export():
    out = ROOT / "cad"; out.mkdir(exist_ok=True)
    tris = box_tris(0, 100, 0, 100, 0, 227) + box_tris(100, 103, 5, 95, 10, 217)  # mm
    write_stl(out / "chassis_2U.stl", tris, "chassis_2U")
    return out / "chassis_2U.stl"
