#!/usr/bin/env python
"""Export the Sionna RT scene (Mitsuba 3 XML + binary PLY meshes) of CoopUQ Unity layouts.

    # every released build in unity_envs/ (one scene per layout; _n3/_n5/_n10 share it)
    python -m cosim.export_scene --all-released
    # one build (released, or made with simulator/build.sh)
    python -m cosim.export_scene --build unity_envs/iid_2_n3.x86_64
    # a SceneConfig JSON (as SceneBuilder.cs would build it)
    python -m cosim.export_scene --config simulator/configs/rooms.json

Output: cosim/scenes/<layout>/<layout>.xml, meshes/*.ply and manifest.json (source, geometry hash,
per-object bounding boxes in both frames, ITU material, frame convention). The ns-3 scenario loads the
XML through ns3::SionnaRtChannelModel::Scenario; the bridge checks the geometry hash of the build it
drives against the manifest before a run, so the radio scene cannot silently drift from Unity.

Coordinates are converted with cosim.frames: (X, Y, Z)_sionna = (x, z, y)_unity.
"""
import argparse
import glob
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cosim import frames
from cosim.geometry import (RELEASED_CONFIG, build_stem, load_build_geometry, load_config_geometry)
from cosim.materials import MaterialMap, check_frequency

REPO = Path(__file__).resolve().parents[1]
SCENES = REPO / "cosim" / "scenes"


def write_ply(path, v, f):
    with open(path, "wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        fh.write(np.asarray(v, "<f4").tobytes())
        rec = np.zeros(len(f), dtype=[("n", "u1"), ("i", "<i4", (3,))])
        rec["n"] = 3
        rec["i"] = f
        fh.write(rec.tobytes())


def read_ply(path):
    with open(path, "rb") as fh:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += fh.readline()
        h = header.decode().split("\n")
        nv = int([l for l in h if l.startswith("element vertex")][0].split()[-1])
        nf = int([l for l in h if l.startswith("element face")][0].split()[-1])
        v = np.frombuffer(fh.read(12 * nv), "<f4").reshape(nv, 3)
        rec = np.frombuffer(fh.read(13 * nf), dtype=[("n", "u1"), ("i", "<i4", (3,))])
        return v.astype(float), rec["i"].astype(int)


def orient_outwards(v, f):
    """For convex solids: make every face normal point away from the centroid (right-handed)."""
    c = v.mean(0)
    a, b, cc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, cc - a)
    flip = np.einsum("ij,ij->i", n, (a + b + cc) / 3 - c) < 0
    f = f.copy()
    f[flip] = f[flip][:, [0, 2, 1]]
    return f


def export(geom, out_dir=None, material_map=None, frequency=3.5e9, thickness_cap=0.3):
    mm = material_map or MaterialMap()
    out = Path(out_dir or SCENES / geom.name)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    for old in (out / "meshes").glob("*.ply"):
        old.unlink()
    bsdfs, shapes, objects = {}, [], []
    for i, s in enumerate(geom.solids):
        itu = mm(s)
        # slab thickness used by Sionna RT for transmission through a face
        thick = round(min(max(s.min_extent, 0.01), thickness_cap), 2) if s.role != "floor" else 0.2
        mat_id = f"mat-itu_{itu}-{int(thick * 1000)}mm"
        bsdfs[mat_id] = (itu, thick)
        v_rh = frames.unity_to_rh(s.vertices)
        f_rh = orient_outwards(v_rh, s.faces) if s.convex else frames.unity_faces_to_rh(s.faces)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s.name)
        fname = f"meshes/{i:04d}_{s.role}_{safe}.ply"
        write_ply(out / fname, v_rh, f_rh)
        shapes.append(f'    <shape type="ply" id="obj-{i:04d}">\n'
                      f'        <string name="filename" value="{fname}"/>\n'
                      f'        <boolean name="face_normals" value="true"/>\n'
                      f'        <ref id="{mat_id}" name="bsdf"/>\n    </shape>')
        lo_u, hi_u = s.aabb
        lo_r, hi_r = v_rh.min(0), v_rh.max(0)
        objects.append({"id": f"obj-{i:04d}", "file": fname, "name": s.name, "path": s.path, "kind": s.kind,
                        "role": s.role, "unity_materials": s.unity_materials, "itu_material": itu,
                        "thickness": thick, "layer": s.layer,
                        "aabb_unity": [lo_u.round(4).tolist(), hi_u.round(4).tolist()],
                        "aabb_sionna": [lo_r.round(4).tolist(), hi_r.round(4).tolist()],
                        "obb_unity": None if s.obb is None else {
                            "center": np.round(s.obb["center"], 4).tolist(),
                            "axes": np.round(s.obb["axes"], 6).tolist(),
                            "half": np.round(s.obb["half"], 4).tolist()}})
    check_frequency([m for m, _ in bsdfs.values()], frequency)
    src_kind, _, src_path = geom.source.partition(":")
    try:
        src_path = str(Path(src_path).resolve().relative_to(Path(__file__).resolve().parents[1]))
    except ValueError:
        pass
    source = f"{src_kind}:{src_path}"  # repo-relative where possible
    xml = ['<scene version="2.1.0">',
           f"<!-- CoopUQ layout '{geom.name}' from {source}. Frame: right-handed, z up; "
           "(X, Y, Z) = (x, z, y) of Unity. Units: metres. Generated by cosim/export_scene.py -->"]
    for mid, (itu, thick) in sorted(bsdfs.items()):
        xml.append(f'    <bsdf type="itu-radio-material" id="{mid}">\n'
                   f'        <string name="type" value="{itu}"/>\n'
                   f'        <float name="thickness" value="{thick}"/>\n    </bsdf>')
    xml += shapes + ["</scene>", ""]
    xml_path = out / f"{geom.name}.xml"
    xml_path.write_text("\n".join(xml))
    manifest = {"layout": geom.name, "source": source, "geometry_hash": geom.geometry_hash(),
                "room_size_unity_xz": list(geom.room_size), "frame": "sionna(X,Y,Z) = unity(x,z,y); metres",
                "materials": {m: {"itu": a, "thickness": b} for m, (a, b) in bsdfs.items()},
                "num_objects": len(objects), "objects": objects}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return xml_path


def released_builds(env_dir=REPO / "unity_envs"):
    """One build per layout stem (the _n3/_n5/_n10 builds of a layout share its geometry)."""
    by_stem = {}
    for exe in sorted(glob.glob(str(Path(env_dir) / "*.x86_64"))):
        by_stem.setdefault(build_stem(exe), exe)
    return by_stem


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="append", default=[], help="Unity player (.x86_64) to export")
    ap.add_argument("--config", action="append", default=[], help="SceneConfig JSON to export")
    ap.add_argument("--all-released", action="store_true", help="every layout in unity_envs/")
    ap.add_argument("--all-configs", action="store_true", help="every simulator/configs/*.json")
    ap.add_argument("--out", default=str(SCENES), help="output root (default cosim/scenes)")
    ap.add_argument("--material-map", default=None, help="JSON with extra material rules")
    ap.add_argument("--frequency", type=float, default=3.5e9, help="carrier (Hz), checks ITU validity")
    ap.add_argument("--min-extent", type=float, default=0.03,
                    help="skip build objects smaller than this in every direction (m)")
    a = ap.parse_args(argv)
    mm = MaterialMap(a.material_map)
    builds = list(a.build)
    if a.all_released:
        builds += list(released_builds().values())
    configs = list(a.config)
    if a.all_configs:
        configs += sorted(glob.glob(str(REPO / "simulator" / "configs" / "*.json")))
    if not builds and not configs:
        ap.error("nothing to export")
    for b in builds:
        g = load_build_geometry(b, min_extent=a.min_extent)
        p = export(g, Path(a.out) / g.name, mm, a.frequency)
        print(f"{g.name:16s} {len(g.solids):4d} objects  room {g.room_size}  hash {g.geometry_hash()}  -> {p}")
    for c in configs:
        g = load_config_geometry(c, name="config_" + Path(c).stem)
        p = export(g, Path(a.out) / g.name, mm, a.frequency)
        print(f"{g.name:16s} {len(g.solids):4d} objects  room {g.room_size}  hash {g.geometry_hash()}  -> {p}")


if __name__ == "__main__":
    main()
