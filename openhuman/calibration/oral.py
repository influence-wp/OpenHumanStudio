"""Classify triangle intersections on the registered HM08 dental arches and head."""
from collections import Counter

import numpy as np

from .geometry import crossings
from ..core.teeth import oral_asset


class MouthContacts:
    """Keep one hierarchy for neutral and animated tests, with CPU fallback."""

    def __init__(self, arch):
        from types import SimpleNamespace
        a = oral_asset()
        self.count = len(a["vertices"])
        faces = a["faces"].astype(int)
        jaw, _, gum, index = a["tags"][faces[:, 0]].T
        label = np.where(gum > .5, -1, index+16*(jaw > .5)).astype(int)
        cavity, tongue = a["cavity"].astype(int), a["tongue"].astype(int)
        inner = {tuple(f) for f in np.vstack([cavity, tongue])}
        skin = np.array([f for f in arch.faces if tuple(f) not in inner])
        self.labels = np.r_[label, np.full(len(cavity), -2), np.full(len(tongue), -3), np.full(len(skin), -4)]
        self.jaw = jaw
        self.tris = np.vstack([faces, np.vstack([cavity, tongue, skin])+self.count])
        try:
            from openhuman.calibration.warp_crossings import Counter as Intersections
        except ImportError:
            self.pairs = lambda v: np.asarray(crossings(v, self.tris), dtype=int).reshape(-1, 2)
        else:
            points = np.vstack([a["vertices"], arch.vertices])
            self.pairs = Intersections(SimpleNamespace(vertices=points, faces=self.tris), np.zeros(len(self.tris))).pairs

    def __call__(self, body, teeth):
        hits = self.pairs(np.vstack([teeth, body]))
        a, b = hits.T
        i, j = self.labels[a], self.labels[b]
        # Embedded roots on the same arch are intentional. Retain opposing gum contacts.
        crown = (i == -1) & (j >= 0)
        other = (i >= 0) & (j == -1)
        same = np.zeros(len(hits), bool)
        for mask in (crown, other):
            same[mask] = np.abs(self.jaw[a[mask]] - self.jaw[b[mask]]) < .5
        count = Counter()
        for i, j in np.sort(self.labels[hits[~same]], axis=1):
            if i == -4:
                if j != -4:
                    count["exterior"] += 1
            elif i == -3:
                count["tongue"] += 1
            elif i == -2:
                count["cavity"] += 1
            elif i == j:
                count["self"] += 1
            elif i == -1:
                count["opposing_gum"] += 1
            else:
                count["bite" if i < 16 <= j else "adjacent"] += 1
        return dict(count)
