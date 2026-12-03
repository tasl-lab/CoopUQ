"""Coordinate frames. Everything that crosses from Unity to Sionna RT or ns-3 goes through this module.

Unity (left-handed, y up)            Sionna RT / Mitsuba and ns-3 (right-handed, z up)
    x  -> right (east)                   X = Unity x
    y  -> up                             Y = Unity z
    z  -> forward (north)                Z = Unity y

    (X, Y, Z) = (x_u, z_u, y_u)

Swapping the y and z axes is a reflection (det = -1). Applied to *coordinates* it converts a
left-handed description of the world into a right-handed one without mirroring the world: a point
1 m east, 2 m north and 0.5 m up stays exactly there. Two consequences:

* triangle winding flips. A triangle (a, b, c) that faces outwards in Unity faces inwards after the
  swap, so mesh faces are re-ordered to (a, c, b) (see :func:`unity_faces_to_rh`).
* yaw flips sign. Unity's yaw (Quaternion.Euler(0, psi, 0)) turns clockwise seen from above, from
  +z towards +x; in the right-handed frame the same heading is the azimuth measured
  counter-clockwise from +X: phi = 90 deg - psi (see :func:`unity_yaw_to_azimuth`).

Units: metres and seconds on both sides. Unity's scene origin is the room centre; the ns-3 and Sionna
origin is the same point, so no translation is applied. Heights: Unity y = 0 is the floor.

The robot observation vector of this repository lists positions as Unity (x, y, z); the runner
names Unity z "ax" and Unity x "ay" (unity_runner_cost.py), which is a naming convention of the
forecaster's image axes, not a different world frame.
"""
import numpy as np

# matrix P with p_rh = P @ p_unity (its own inverse)
UNITY_TO_RH = np.array([[1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 1.0, 0.0]])


def unity_to_rh(p):
    """Unity (x, y, z) -> right-handed z-up (X, Y, Z). Works on (..., 3) arrays."""
    p = np.asarray(p, dtype=np.float64)
    return p[..., [0, 2, 1]]


def rh_to_unity(p):
    p = np.asarray(p, dtype=np.float64)
    return p[..., [0, 2, 1]]


def unity_faces_to_rh(faces):
    """Re-order triangle indices so that the facing is kept after :func:`unity_to_rh`."""
    faces = np.asarray(faces)
    return faces[:, [0, 2, 1]]


def unity_yaw_to_azimuth(yaw_deg):
    """Unity yaw (deg, clockwise from +z seen from above) -> azimuth (rad, counter-clockwise from +X)."""
    return np.deg2rad(90.0 - np.asarray(yaw_deg, dtype=np.float64))


def unity_planar_to_rh(x_u, z_u, height):
    """A robot position given as Unity (x, z) plus an antenna height above the floor -> (X, Y, Z)."""
    return np.stack(np.broadcast_arrays(np.asarray(x_u, float), np.asarray(z_u, float),
                                        np.asarray(height, float)), axis=-1)
