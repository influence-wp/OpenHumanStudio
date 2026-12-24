"""SMAL jaw transform in the registered coordinate frame."""
import numpy as np


def rotate_jaw(v, pivot, weights, angle):
    """Rotation about the transverse mandibular hinge, weighted per vertex."""
    y, z = (v[:, 1:] - pivot[1:]).T
    c, s = np.cos(angle * weights), np.sin(angle * weights)
    out = v.copy()
    out[:, 1] = pivot[1] + c*y - s*z
    out[:, 2] = pivot[2] + s*y + c*z
    return out
