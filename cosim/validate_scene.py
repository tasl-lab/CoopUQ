#!/usr/bin/env python
"""Validate exported Sionna scenes against the Unity geometry they were made from.

    python -m cosim.validate_scene                       # every scene in cosim/scenes
    python -m cosim.validate_scene iid_2 ood_rooms       # some of them
    COOPUQ_SIONNA_PY=.../sionna-env/bin/python python -m cosim.validate_scene --sionna iid_2

Checks
 1. export     every PLY re-read: bounding box == manifest, manifest Sionna box == frames.unity_to_rh(Unity
               box) (catches an axis or winding mix-up), XML shape count == manifest.
 2. source     the build (UnityPy) is re-read and its geometry hash compared with the manifest.
 3. config     released builds vs. the SceneConfig JSON that describes them (simulator/configs): one-to-one
               box matching (centre / footprint corners / height) when the object counts agree, and the
               footprint IoU on a 2 cm raster in all cases.
 4. layouts    footprint IoU vs. onpolicy/scripts/layouts.json (the outlines render_2d.py draws).
 5. sionna     (--sionna) the XML is loaded by Sionna RT and line-of-sight is computed for random robot
               pairs at the LiDAR height (1 m); it must agree with an independent segment/triangle test
               done in the Unity frame on the UnityPy geometry. This validates the frame transform
               end-to-end inside the ray tracer.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosim import frames

REPO = Path(__file__).resolve().parents[1]
SCENES = REPO / "cosim" / "scenes"


# ---------------------------------------------------------------------------------------------- 1
def check_export(scene_dir):
    from cosim.export_scene import read_ply
    m = json.load(open(scene_dir / "manifest.json"))
    xml = (scene_dir / f"{m['layout']}.xml").read_text()
    errs, worst = [], 0.0
    if xml.count("<shape ") != m["num_objects"]:
        errs.append(f"XML has {xml.count('<shape ')} shapes, manifest {m['num_objects']}")
    for o in m["objects"]:
        v, f = read_ply(scene_dir / o["file"])
        lo, hi = v.min(0), v.max(0)
        d1 = max(np.abs(lo - o["aabb_sionna"][0]).max(), np.abs(hi - o["aabb_sionna"][1]).max())
        u_lo, u_hi = np.array(o["aabb_unity"][0]), np.array(o["aabb_unity"][1])
        d2 = max(np.abs(frames.unity_to_rh(u_lo) - o["aabb_sionna"][0]).max(),
                 np.abs(frames.unity_to_rh(u_hi) - o["aabb_sionna"][1]).max())
        worst = max(worst, d1, d2)
        if f.max() >= len(v):
            errs.append(f"{o['file']}: face index out of range")
    if worst > 1e-3:
        errs.append(f"bounding boxes differ by {worst:.2e} m")
    return errs, worst


# ---------------------------------------------------------------------------------------------- 3/4
def footprint(solid):
    """xz outline of a solid (Unity frame) as a convex polygon."""
    if solid.obb is not None:
        c, ax, h = solid.obb["center"], solid.obb["axes"], solid.obb["half"]
        # the two horizontal-ish axes
        hz = [i for i in np.argsort(-np.abs(ax[1, :]))[1:]]
        corners = [c + s1 * h[hz[0]] * ax[:, hz[0]] + s2 * h[hz[1]] * ax[:, hz[1]] for s1, s2 in
                   [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        return np.array(corners)[:, [0, 2]]
    from scipy.spatial import ConvexHull
    p = solid.vertices[:, [0, 2]]
    try:
        return p[ConvexHull(p).vertices]
    except Exception:
        return p


def raster(polys, lo, hi, res=0.02):
    xs = np.arange(lo[0], hi[0], res) + res / 2
    zs = np.arange(lo[1], hi[1], res) + res / 2
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    occ = np.zeros(X.shape, bool)
    for p in polys:
        p = np.asarray(p, float)
        if len(p) < 3:
            continue
        bl, bh = p.min(0), p.max(0)
        sel = (X >= bl[0]) & (X <= bh[0]) & (Z >= bl[1]) & (Z <= bh[1])
        if not sel.any():
            continue
        x, z = X[sel], Z[sel]
        inside = np.zeros(x.shape, bool)
        j = len(p) - 1
        for i in range(len(p)):
            xi, zi, xj, zj = p[i, 0], p[i, 1], p[j, 0], p[j, 1]
            cond = ((zi > z) != (zj > z)) & (x < (xj - xi) * (z - zi) / (zj - zi + 1e-300) + xi)
            inside ^= cond
            j = i
        occ[sel] |= inside
    return occ


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def obstacle_polys(geom, band=None):
    out = []
    for s in geom.solids:
        if s.role in ("floor", "ceiling"):
            continue
        lo, hi = s.aabb
        if band is not None and (hi[1] < band[0] or lo[1] > band[1]):
            continue
        out.append(footprint(s))
    return out


def match_boxes(a, b):
    """One-to-one matching of wall/obstacle boxes of two geometries by footprint corners."""
    from scipy.optimize import linear_sum_assignment
    A = [s for s in a.solids if s.role in ("wall", "obstacle")]
    B = [s for s in b.solids if s.role in ("wall", "obstacle")]
    fa = [footprint(s) for s in A]
    fb = [footprint(s) for s in B]

    def corner_dist(p, q):   # symmetric Hausdorff distance between corner sets
        d = np.linalg.norm(p[:, None] - q[None], axis=-1)
        return max(d.min(0).max(), d.min(1).max())
    C = np.array([[corner_dist(p, q) for q in fb] for p in fa])
    r, c = linear_sum_assignment(C)
    res = []
    for i, j in zip(r, c):
        ca, cb = A[i].vertices.mean(0), B[j].vertices.mean(0)
        res.append({"a": A[i].name, "b": B[j].name, "corner_err": float(C[i, j]),
                    "centre_err_xz": float(np.linalg.norm((ca - cb)[[0, 2]])),
                    "height_a": float(A[i].aabb[1][1]), "height_b": float(B[j].aabb[1][1])})
    return res, len(A), len(B)


# ---------------------------------------------------------------------------------------------- 5
def segment_hits(p0, p1, solids, eps=1e-9):
    """True if the segment p0-p1 (Unity frame) crosses any triangle of the solids (Moller-Trumbore)."""
    d = p1 - p0
    for s in solids:
        lo, hi = s.aabb
        if (np.minimum(p0, p1) > hi + 1e-6).any() or (np.maximum(p0, p1) < lo - 1e-6).any():
            continue
        v0, v1, v2 = s.vertices[s.faces[:, 0]], s.vertices[s.faces[:, 1]], s.vertices[s.faces[:, 2]]
        e1, e2 = v1 - v0, v2 - v0
        h = np.cross(d, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > eps
        f = np.where(ok, 1.0 / np.where(ok, a, 1), 0)
        sv = p0 - v0
        u = f * np.einsum("ij,ij->i", sv, h)
        q = np.cross(sv, e1)
        v = f * (q @ d)
        t = f * np.einsum("ij,ij->i", e2, q)
        if (ok & (u >= 0) & (u <= 1) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 1 - 1e-6)).any():
            return True
    return False


def los_pairs(geom, n=40, height=1.0, seed=0):
    rng = np.random.default_rng(seed)
    sx, sz = geom.room_size
    obst = [s for s in geom.solids if s.role != "floor"]
    pts = []
    while len(pts) < 2 * n:
        p = np.array([rng.uniform(-sx / 2 + 0.3, sx / 2 - 0.3), height, rng.uniform(-sz / 2 + 0.3, sz / 2 - 0.3)])
        if not any((p >= s.aabb[0] - 0.05).all() and (p <= s.aabb[1] + 0.05).all() for s in obst):
            pts.append(p)
    pairs = [(pts[2 * i], pts[2 * i + 1]) for i in range(n)]
    return [{"a": a.tolist(), "b": b.tolist(), "blocked": bool(segment_hits(a, b, obst))} for a, b in pairs]


SIONNA_LOS = r"""
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[3])
from cosim import frames
import sionna.rt as rt
xml, pairs = sys.argv[1], json.load(open(sys.argv[2]))
scene = rt.load_scene(xml, merge_shapes=False)
n_obj = len(scene.objects)
scene.frequency = 3.5e9
scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
for i, p in enumerate(pairs):
    scene.add(rt.Transmitter(name=f"tx{i}", position=frames.unity_to_rh(p["a"]).tolist()))
    scene.add(rt.Receiver(name=f"rx{i}", position=frames.unity_to_rh(p["b"]).tolist()))
paths = rt.PathSolver()(scene, max_depth=0, los=True, specular_reflection=False,
                        diffuse_reflection=False, refraction=False, synthetic_array=True)
a, tau = paths.cir(out_type="numpy")
a = np.abs(np.asarray(a))           # [num_rx, rx_ant, num_tx, tx_ant, paths, time]
los = [bool(a[i, :, i].max() > 0) for i in range(len(pairs))]
print(json.dumps({"objects": n_obj, "los": los}))
"""


def check_sionna(scene_dir, geom, n=40, py=None):
    import tempfile
    py = py or os.environ.get("COOPUQ_SIONNA_PY")
    if not py:
        return ["COOPUQ_SIONNA_PY not set (python of the Sionna RT environment)"], None
    pairs = los_pairs(geom, n)
    m = json.load(open(scene_dir / "manifest.json"))
    with tempfile.TemporaryDirectory() as td:
        pj = Path(td) / "pairs.json"
        pj.write_text(json.dumps(pairs))
        sj = Path(td) / "los.py"
        sj.write_text(SIONNA_LOS)
        out = subprocess.run([py, str(sj), str(scene_dir / f"{m['layout']}.xml"), str(pj), str(REPO)],
                             capture_output=True, text=True)
    if out.returncode:
        return [f"Sionna failed: {out.stderr[-2000:]}"], None
    r = json.loads(out.stdout.strip().splitlines()[-1])
    errs = []
    if r["objects"] != m["num_objects"]:
        errs.append(f"Sionna loaded {r['objects']} objects, manifest has {m['num_objects']}")
    agree = [p["blocked"] != los for p, los in zip(pairs, r["los"])]
    n_blocked = sum(p["blocked"] for p in pairs)
    stats = {"pairs": n, "blocked_unity": n_blocked, "agreement": float(np.mean(agree))}
    if np.mean(agree) < 0.95:
        errs.append(f"LOS agreement {np.mean(agree):.2f} < 0.95")
    return errs, stats


def main(argv=None):
    from cosim.geometry import (RELEASED_CONFIG, RELEASED_LAYOUT, load_build_geometry,
                                load_config_geometry)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layouts", nargs="*")
    ap.add_argument("--sionna", action="store_true", help="also ray-trace LOS with Sionna RT")
    ap.add_argument("--pairs", type=int, default=40)
    a = ap.parse_args(argv)
    names = a.layouts or sorted(p.name for p in SCENES.iterdir() if (p / "manifest.json").exists())
    layouts = json.load(open(REPO / "onpolicy" / "scripts" / "layouts.json"))
    failed = False
    for name in names:
        d = SCENES / name
        m = json.load(open(d / "manifest.json"))
        print(f"== {name}  ({m['num_objects']} objects, source {m['source']})")
        errs, worst = check_export(d)
        print(f"   export : PLY/manifest/frame max deviation {worst:.1e} m  {'OK' if not errs else errs}")
        failed |= bool(errs)
        src = m["source"]
        src_path = src.partition(":")[2]
        if not os.path.isabs(src_path):
            src_path = str(REPO / src_path)
        if src.startswith("build:"):
            geom = load_build_geometry(src_path, min_extent=0.03)
        else:
            geom = load_config_geometry(src_path, name=name)
        h = geom.geometry_hash()
        ok = h == m["geometry_hash"]
        print(f"   source : geometry hash {h} {'== manifest' if ok else '!= manifest ' + m['geometry_hash'] + '  -> re-export'}")
        failed |= not ok
        if src.startswith("build:") and name in RELEASED_CONFIG:
            cfg = load_config_geometry(REPO / "simulator" / "configs" / f"{RELEASED_CONFIG[name]}.json")
            lo = np.minimum(np.min([s.aabb[0] for s in geom.solids], 0), np.min([s.aabb[0] for s in cfg.solids], 0))[[0, 2]]
            hi = np.maximum(np.max([s.aabb[1] for s in geom.solids], 0), np.max([s.aabb[1] for s in cfg.solids], 0))[[0, 2]]
            iou_cfg = iou(raster(obstacle_polys(geom), lo, hi), raster(obstacle_polys(cfg), lo, hi))
            res, na, nb = match_boxes(geom, cfg)
            line = f"   config : {RELEASED_CONFIG[name]}.json footprint IoU {iou_cfg:.3f}; boxes build {na} / config {nb}"
            if na == nb:
                ce = max(r["corner_err"] for r in res)
                hb = sorted({round(r["height_a"], 2) for r in res})
                hc = sorted({round(r["height_b"], 2) for r in res})
                line += f"; max corner error {ce:.3f} m; heights build {hb} vs config {hc}"
            print(line)
            lay = layouts.get(RELEASED_LAYOUT[name])
            if lay:
                polys = [np.array(p) for p in lay["obstacles"]]
                i_all = iou(raster(obstacle_polys(geom), lo, hi), raster(polys, lo, hi))
                i_lidar = iou(raster(obstacle_polys(geom, band=(0.95, 1.05)), lo, hi), raster(polys, lo, hi))
                print(f"   layouts: layouts.json[{RELEASED_LAYOUT[name]}] footprint IoU {i_all:.3f} (all objects), "
                      f"{i_lidar:.3f} (objects at the 1 m LiDAR plane)")
        if a.sionna:
            errs, st = check_sionna(d, geom, a.pairs)
            print(f"   sionna : {st} {'OK' if not errs else errs}")
            failed |= bool(errs)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
