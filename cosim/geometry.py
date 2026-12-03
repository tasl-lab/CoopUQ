"""Static scene geometry of a CoopUQ Unity environment, in the Unity frame (metres, left-handed, y up).

Two sources, so that the radio scene is always derived from what Unity actually simulates:

``load_build_geometry(build)``
    Reads the scene of a compiled Unity player (``<name>.x86_64`` / ``<name>_Data/level0``) with UnityPy
    and returns every enabled, non-trigger collider of an active GameObject (box, capsule/cylinder and
    mesh colliders, with the full parent hierarchy applied). This is the authoritative source for the
    released builds in ``unity_envs/``: their obstacles are 2.0 m tall, while the JSON descriptions in
    ``simulator/configs`` say 1.4 m, and ``iid_1`` (also used by ``ood_1_faster`` / ``ood_1_denser``) is a
    furnished office whose JSON is only a box approximation.

``load_config_geometry(config)``
    Rebuilds the scene from a SceneConfig JSON exactly as ``simulator/Assets/Editor/SceneBuilder.cs``
    does (floor plane, four 0.1 m boundary walls, box/cylinder obstacles). Used for builds made with
    ``simulator/build.sh``, which writes ``<name>.json`` next to the executable.

Robots (layer 6) and pedestrians (layer 3) are dynamic and are not part of the static scene.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

ROBOT_LAYER, NPC_LAYER, OBSTACLE_LAYER = 6, 3, 12


@dataclass
class Solid:
    name: str
    kind: str                       # 'box' | 'cylinder' | 'mesh' | 'plane'
    vertices: np.ndarray            # (N, 3) world coordinates, Unity frame
    faces: np.ndarray               # (M, 3) triangle indices (Unity winding for 'mesh')
    role: str = "obstacle"          # 'floor' | 'ceiling' | 'wall' | 'obstacle'
    unity_materials: List[str] = field(default_factory=list)
    layer: int = 0
    convex: bool = True             # boxes / cylinders / planes: faces are re-oriented outwards on export
    path: str = ""                  # hierarchy path in the Unity scene
    obb: Optional[dict] = None      # boxes: {'center','axes'(3x3, columns),'half'} in the Unity frame

    @property
    def aabb(self):
        return self.vertices.min(0), self.vertices.max(0)

    @property
    def min_extent(self):
        """Smallest thickness of a box (used as the slab thickness of its radio material)."""
        if self.obb is not None:
            return float(2 * np.min(self.obb["half"]))
        lo, hi = self.aabb
        return float(np.min(hi - lo))


@dataclass
class SceneGeometry:
    name: str
    source: str                     # 'build:<path>' or 'config:<path>'
    room_size: tuple                # (x extent, z extent) of the floor in metres
    solids: List[Solid]

    def geometry_hash(self) -> str:
        """Hash of the rounded geometry (1 mm), independent of object order and names."""
        items = []
        for s in self.solids:
            lo, hi = s.aabb
            items.append(f"{s.role}|{s.kind}|{np.round(lo, 3).tolist()}|{np.round(hi, 3).tolist()}|{len(s.faces)}")
        return hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------------------------
# primitives (Unity local space, as Unity's built-in primitives)

def unit_cube():
    v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    # index = 4*ix + 2*iy + iz
    quads = [(0, 1, 3, 2), (4, 6, 7, 5),  # -x, +x
             (0, 4, 5, 1), (2, 3, 7, 6),  # -y, +y
             (0, 2, 6, 4), (1, 5, 7, 3)]  # -z, +z
    f = []
    for a, b, c, d in quads:
        f += [(a, b, c), (a, c, d)]
    return v, np.array(f)


def unit_cylinder(n=24):
    """Unity's cylinder primitive: radius 0.5, height 2 (y from -1 to 1)."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([0.5 * np.cos(ang), np.zeros(n), 0.5 * np.sin(ang)], -1)
    v = np.concatenate([ring + [0, -1, 0], ring + [0, 1, 0], [[0, -1, 0], [0, 1, 0]]])
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    return v, np.array(f)


def unit_plane():
    """Unity's plane primitive: 10 x 10 m in x/z, facing +y."""
    v = np.array([[-5, 0, -5], [5, 0, -5], [5, 0, 5], [-5, 0, 5]], float)
    return v, np.array([(0, 2, 1), (0, 3, 2)])


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def trs(position, quaternion, scale):
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(quaternion) @ np.diag(scale)
    m[:3, 3] = position
    return m


def euler_y(deg):
    """Quaternion.Euler(0, deg, 0) as (x, y, z, w)."""
    h = np.deg2rad(deg) / 2
    return (0.0, np.sin(h), 0.0, np.cos(h))


def apply(m, v):
    return v @ m[:3, :3].T + m[:3, 3]


def _box_solid(name, world, center, size, **kw):
    v, f = unit_cube()
    local = trs(center, (0, 0, 0, 1), size)
    m = world @ local
    obb = {"center": m[:3, 3].copy(), "axes": m[:3, :3] / np.linalg.norm(m[:3, :3], axis=0),
           "half": np.linalg.norm(m[:3, :3], axis=0) / 2}
    return Solid(name, "box", apply(m, v), f, obb=obb, **kw)


# ----------------------------------------------------------------------------------------------
# SceneConfig JSON (mirror of SceneBuilder.cs)

def load_config_geometry(config, name=None) -> SceneGeometry:
    path = None
    if not isinstance(config, dict):
        path = str(config)
        config = json.load(open(path))
    sx, sz = config.get("room_size", [12, 12])
    wh = config.get("wall_height", 2.0)
    solids = []
    v, f = unit_plane()
    solids.append(Solid("Floor", "plane", apply(trs((0, 0, 0), (0, 0, 0, 1), (sx / 10, 1, sz / 10)), v), f,
                        role="floor", unity_materials=["Floor"], layer=0))
    t = 0.1
    for wname, pos, size in [("Wall_East", (sx / 2, 0, 0), (t, wh, sz)), ("Wall_West", (-sx / 2, 0, 0), (t, wh, sz)),
                             ("Wall_North", (0, 0, sz / 2), (sx, wh, t)), ("Wall_South", (0, 0, -sz / 2), (sx, wh, t))]:
        world = trs(np.add(pos, (0, size[1] / 2, 0)), (0, 0, 0, 1), size)
        solids.append(_box_solid(wname, world, (0, 0, 0), (1, 1, 1), role="wall", unity_materials=["Wall"],
                                 layer=OBSTACLE_LAYER))
    for i, o in enumerate(config.get("obstacles", [])):
        h = o.get("height", 2.0)
        x, z = o["position"]
        if o.get("type", "box") == "cylinder":
            d = o["size"][0]
            v, f = unit_cylinder()
            m = trs((x, h / 2, z), (0, 0, 0, 1), (d, h / 2, d))
            solids.append(Solid(f"Obstacle_{i}", "cylinder", apply(m, v), f, role="obstacle",
                                unity_materials=["Obstacle"], layer=OBSTACLE_LAYER))
        else:
            world = trs((x, h / 2, z), euler_y(o.get("rotation", 0.0)), (o["size"][0], h, o["size"][1]))
            solids.append(_box_solid(f"Obstacle_{i}", world, (0, 0, 0), (1, 1, 1), role="obstacle",
                                     unity_materials=["Obstacle"], layer=OBSTACLE_LAYER))
    return SceneGeometry(name or (Path(path).stem if path else "config"), f"config:{path}", (sx, sz), solids)


# ----------------------------------------------------------------------------------------------
# compiled Unity player (UnityPy)

def build_data_dir(build) -> Path:
    p = Path(build)
    if p.suffix == ".x86_64":
        return p.with_name(p.stem + "_Data")
    if p.name == "level0":
        return p.parent
    return p


def build_stem(build) -> str:
    """'unity_envs/ood_2_faster_n5.x86_64' -> 'ood_2_faster' (released builds end in _n<robots>)."""
    stem = build_data_dir(build).name
    stem = re.sub(r"_Data$", "", stem)
    return re.sub(r"_n\d+$", "", stem)


def load_build_geometry(build, level="level0", min_extent=0.0) -> SceneGeometry:
    import UnityPy
    from UnityPy.helpers.MeshHelper import MeshHandler

    data = build_data_dir(build)
    env = UnityPy.load(str(data / level))
    objs = {o.path_id: o for o in env.objects}
    transforms, gameobjects = {}, {}
    for o in env.objects:
        if o.type.name == "Transform":
            transforms[o.path_id] = o.read()
        elif o.type.name == "GameObject":
            gameobjects[o.path_id] = o.read()

    go_transform = {}
    for pid, tr in transforms.items():
        go_transform[tr.m_GameObject.path_id] = pid

    world_cache = {}

    def world(pid):
        if pid in world_cache:
            return world_cache[pid]
        tr = transforms[pid]
        p, q, s = tr.m_LocalPosition, tr.m_LocalRotation, tr.m_LocalScale
        m = trs((p.x, p.y, p.z), (q.x, q.y, q.z, q.w), (s.x, s.y, s.z))
        father = tr.m_Father.path_id
        if father and father in transforms:
            m = world(father) @ m
        world_cache[pid] = m
        return m

    def active(pid):
        tr = transforms[pid]
        go = gameobjects.get(tr.m_GameObject.path_id)
        if go is None or not go.m_IsActive:
            return False
        father = tr.m_Father.path_id
        return active(father) if father and father in transforms else True

    def hier_name(pid):
        tr = transforms[pid]
        go = gameobjects.get(tr.m_GameObject.path_id)
        n = go.m_Name if go else "?"
        father = tr.m_Father.path_id
        return (hier_name(father) + "/" + n) if father and father in transforms else n

    solids = []
    mesh_cache = {}
    for gid, go in gameobjects.items():
        if go.m_Layer in (ROBOT_LAYER, NPC_LAYER):
            continue
        tpid = go_transform.get(gid)
        if tpid is None or not active(tpid):
            continue
        comps = {}
        for c in go.m_Component:
            ptr = c.component if hasattr(c, "component") else c[1]
            o = objs.get(ptr.path_id)
            if o is not None:
                comps.setdefault(o.type.name, []).append(o)
        mats = []
        for r in comps.get("MeshRenderer", []):
            for mp in r.read().m_Materials:
                try:
                    mats.append(mp.read().m_Name)
                except Exception:
                    pass
        W = world(tpid)
        path = hier_name(tpid)
        for ctype in ("BoxCollider", "CapsuleCollider", "MeshCollider", "SphereCollider"):
            for co in comps.get(ctype, []):
                c = co.read()
                if getattr(c, "m_IsTrigger", False) or not getattr(c, "m_Enabled", True):
                    continue
                kw = dict(unity_materials=mats, layer=go.m_Layer, path=path)
                if ctype == "BoxCollider":
                    ce, sz = c.m_Center, c.m_Size
                    s = _box_solid(go.m_Name, W, (ce.x, ce.y, ce.z), (sz.x, sz.y, sz.z), **kw)
                elif ctype == "CapsuleCollider":
                    # Unity's Cylinder primitive comes with a capsule collider; model it as the cylinder.
                    ce, r, h, d = c.m_Center, c.m_Radius, c.m_Height, c.m_Direction
                    v, f = unit_cylinder()
                    v = v * [2 * r, max(h, 2 * r) / 2, 2 * r]
                    if d == 0:
                        v = v[:, [1, 0, 2]]
                    elif d == 2:
                        v = v[:, [0, 2, 1]]
                    v = v + [ce.x, ce.y, ce.z]
                    s = Solid(go.m_Name, "cylinder", apply(W, v), f, **kw)
                elif ctype == "SphereCollider":
                    ce, r = c.m_Center, c.m_Radius
                    s = _box_solid(go.m_Name, W, (ce.x, ce.y, ce.z), (2 * r,) * 3, **kw)
                else:
                    mid = c.m_Mesh.path_id
                    if not mid:
                        continue
                    if mid not in mesh_cache:
                        try:
                            mesh = c.m_Mesh.read()
                            h = MeshHandler(mesh)
                            h.process()
                            tris = [t for sub in h.get_triangles() for t in sub]
                            mesh_cache[mid] = (np.asarray(h.m_Vertices, float)[:, :3], np.asarray(tris, int))
                        except Exception as e:  # unreadable mesh: fall back to its bounds
                            mesh_cache[mid] = None
                            print(f"warning: mesh of {path} not readable ({e}); using its bounding box")
                    if mesh_cache[mid] is None:
                        b = c.m_Mesh.read().m_LocalAABB
                        s = _box_solid(go.m_Name, W, (b.m_Center.x, b.m_Center.y, b.m_Center.z),
                                       (2 * b.m_Extent.x, 2 * b.m_Extent.y, 2 * b.m_Extent.z), **kw)
                    else:
                        v, f = mesh_cache[mid]
                        s = Solid(go.m_Name, "mesh", apply(W, v), f, convex=bool(getattr(c, "m_Convex", False)), **kw)
                        if np.linalg.det(W[:3, :3]) < 0:     # mirrored transform flips the winding
                            s.faces = s.faces[:, [0, 2, 1]]
                lo, hi = s.aabb
                if np.max(hi - lo) < min_extent:
                    continue
                solids.append(s)

    _classify(solids)
    if not any(s.role == "floor" for s in solids):
        solids.append(_synth_floor(solids))
    room = _room_size(solids)
    return SceneGeometry(build_stem(build), f"build:{data}", room, solids)


def _room_size(solids):
    walls = [s for s in solids if s.role == "wall"] or solids
    lo = np.min([s.aabb[0] for s in walls], 0)
    hi = np.max([s.aabb[1] for s in walls], 0)
    return (round(float(hi[0] - lo[0]), 3), round(float(hi[2] - lo[2]), 3))


def _synth_floor(solids):
    lo = np.min([s.aabb[0] for s in solids], 0)
    hi = np.max([s.aabb[1] for s in solids], 0)
    v, f = unit_plane()
    m = trs(((lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2), (0, 0, 0, 1), ((hi[0] - lo[0]) / 10, 1, (hi[2] - lo[2]) / 10))
    return Solid("Floor(synthesised)", "plane", apply(m, v), f, role="floor", unity_materials=["Floor"])


def _classify(solids):
    """floor / ceiling / boundary wall / obstacle, from shape and position."""
    if not solids:
        return
    lo = np.min([s.aabb[0] for s in solids], 0)
    hi = np.max([s.aabb[1] for s in solids], 0)
    span_x, span_z = hi[0] - lo[0], hi[2] - lo[2]
    for s in solids:
        a, b = s.aabb
        ext = b - a
        n = s.name.lower()
        flat = ext[1] < 0.3
        big = ext[0] > 0.6 * span_x and ext[2] > 0.6 * span_z
        if flat and big and b[1] < 0.3:
            s.role = "floor"
        elif flat and big and a[1] > 1.5 or n.startswith("ceiling") and big:
            s.role = "ceiling"
        else:
            long_x = ext[0] > 0.8 * span_x and ext[2] < 0.5
            long_z = ext[2] > 0.8 * span_z and ext[0] < 0.5
            at_x = min(abs(a[0] - lo[0]), abs(b[0] - hi[0])) < 0.3
            at_z = min(abs(a[2] - lo[2]), abs(b[2] - hi[2])) < 0.3
            if (long_z and at_x) or (long_x and at_z):
                s.role = "wall"


def load_geometry_for_build(build, prefer="build", **kw) -> SceneGeometry:
    """Geometry of the Unity player that will be simulated.

    A build made with simulator/build.sh has its SceneConfig next to it (<name>.json); the released
    builds do not, and are read with UnityPy. ``prefer='build'`` always reads the player itself when
    UnityPy can open it (the config is then only used for validation)."""
    exe = Path(build)
    cfg = exe.with_suffix(".json")
    if prefer == "config" and cfg.exists():
        return load_config_geometry(cfg, name=build_stem(build))
    try:
        return load_build_geometry(build, **kw)
    except Exception:
        if cfg.exists():
            return load_config_geometry(cfg, name=build_stem(build))
        raise


# which SceneConfig describes which released build (for validation only)
RELEASED_CONFIG = {
    "iid_1": "id_1", "iid_2": "id_2", "iid_3": "id_3",
    "ood_1": "ood_1", "ood_2": "ood_2", "ood_3": "ood_3", "ood_rooms": "rooms",
    "ood_1_faster": "id_1", "ood_1_denser": "id_1", "ood_2_faster": "id_2", "ood_2_denser": "id_2",
    "ood_3_faster": "id_3", "ood_3_denser": "id_3",
}
# which layouts.json entry (used by render_2d.py) describes which released build
RELEASED_LAYOUT = {k: (("iid_" + k.split("_")[1]) if k.endswith(("faster", "denser")) else k)
                   for k in RELEASED_CONFIG}
