"""Proper intersection and point contact at a mirror plane."""
from types import SimpleNamespace

import numpy as np
import pytest


def test_mirrored_crossing_with_both_endpoints_on_edges():
    from openhuman.calibration.geometry import crossings

    a = np.array([[-1., 0., -1.], [1., 0., 1.], [1., 2., 1.]])
    b = a * [-1., 1., 1.]
    faces = np.arange(6).reshape(2, 3)
    # The two plane sections coincide along y in [0, 1]. A single point is contact.
    assert len(crossings(np.vstack((a, b)), faces)) == 1
    assert not crossings(np.vstack((a, b + [0., 1., 0.])), faces)
    assert not crossings(np.vstack((a, a)), faces)


def test_warp_mirrored_crossing_matches_cpu():
    pytest.importorskip("warp")
    from openhuman.calibration.warp_crossings import Counter
    a = np.array([[-1., 0., -1.], [1., 0., 1.], [1., 2., 1.]])
    b = a * [-1., 1., 1.]
    faces = np.arange(6).reshape(2, 3)
    counter = Counter(SimpleNamespace(vertices=np.vstack((a, b)), faces=faces), np.zeros(2), device="cpu")
    for offset, expected in ((0., 1), (.9, 1), (1., 0), (1.1, 0)):
        points = np.vstack((a, b + [0., offset, 0.]))
        assert counter(points) == expected
        assert counter.pairs(points).tolist() == ([[0, 1]] if expected else [])
