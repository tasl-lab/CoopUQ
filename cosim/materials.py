"""Unity material / object -> ITU-R P.2040 radio material of Sionna RT.

Sionna RT 1.2 ITU materials and their validity ranges (sionna/rt/radio_materials/itu.py):
    concrete 1-100 GHz, brick 1-40, plasterboard 1-100, wood 0.001-100, glass 0.1-100,
    ceiling_board 1-100, chipboard 1-100, plywood 1-40, marble 1-60, floorboard 50-100,
    metal 1-100, very_dry_ground / medium_dry_ground / wet_ground 1-10.
The carrier therefore has to lie in 1-40 GHz for the mapping below (default 3.5 GHz).

The Unity scenes use only a handful of render materials: the generated scenes (SceneBuilder.cs) use
"Wall" for the four boundary walls, "Obstacle" for every obstacle and "Floor"; the released simple
layouts use URP "Lit" everywhere; the office layout (iid_1) has named materials (Brick, wood*, glass,
metallic, Ceiling, ...). Rules are applied in order to "<material names> <object name>" (lower case);
the first match wins. Unmatched objects fall back on their role:
    floor -> concrete, ceiling -> ceiling_board, boundary wall -> concrete,
    obstacle thinner than 0.15 m (a partition panel) -> plasterboard, other obstacle -> wood.
Override or extend with a JSON file: {"rules": [["regex", "itu_name"], ...], "roles": {"wall": "brick"}}.
"""
import json
import re

ITU_RANGES_GHZ = {
    "concrete": (1, 100), "brick": (1, 40), "plasterboard": (1, 100), "wood": (0.001, 100),
    "glass": (0.1, 100), "ceiling_board": (1, 100), "chipboard": (1, 100), "plywood": (1, 40),
    "marble": (1, 60), "floorboard": (50, 100), "metal": (1, 100),
    "very_dry_ground": (1, 10), "medium_dry_ground": (1, 10), "wet_ground": (1, 10),
}

DEFAULT_RULES = [
    (r"glass|window", "glass"),
    (r"metal|grating|computer|monitor|display|switcher|lamp|column|radiator", "metal"),
    (r"brick", "brick"),
    (r"marble", "marble"),
    (r"ceiling", "ceiling_board"),
    (r"\bfloor\b|^floor", "concrete"),
    (r"wood|table|desk|door|cabinet|shelf|bench|book|files|chair", "wood"),
    (r"plant|leaf|water|bottle|plastic|fabric|poster|picture|pencil|fireexit|bin|box", "chipboard"),
]
DEFAULT_ROLES = {"floor": "concrete", "ceiling": "ceiling_board", "wall": "concrete"}
PARTITION_THICKNESS = 0.15     # m


class MaterialMap:
    def __init__(self, path=None):
        self.rules = list(DEFAULT_RULES)
        self.roles = dict(DEFAULT_ROLES)
        if path:
            cfg = json.load(open(path))
            self.rules = [tuple(r) for r in cfg.get("rules", [])] + self.rules
            self.roles.update(cfg.get("roles", {}))
        self._compiled = [(re.compile(p), m) for p, m in self.rules]

    def __call__(self, solid):
        if solid.role in ("floor", "ceiling", "wall") and solid.role in self.roles:
            # role first for the big surfaces: their render material ("Lit", "Wall") says little
            key = " ".join(solid.unity_materials).lower()
            for rx, m in self._compiled:
                if rx.search(key) and m not in ("chipboard", "wood"):
                    return m
            return self.roles[solid.role]
        key = (" ".join(solid.unity_materials) + " " + solid.name).lower()
        for rx, m in self._compiled:
            if rx.search(key):
                return m
        return "plasterboard" if solid.min_extent < PARTITION_THICKNESS else "wood"


def check_frequency(materials, freq_hz):
    f = freq_hz / 1e9
    bad = [m for m in set(materials) if not (ITU_RANGES_GHZ[m][0] <= f <= ITU_RANGES_GHZ[m][1])]
    if bad:
        raise ValueError(f"ITU materials {bad} are not defined at {f:g} GHz")
