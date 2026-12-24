"""Vertex layout of the registered orbital cap."""
import numpy as np

HALF = 16
ROWS = 8


def eye_rows():
    n = 2*HALF
    ids = 2*n + np.arange(HALF + 1)
    rows = np.empty((ROWS + 1, HALF + 1), dtype=np.int32)
    rows[0] = ids
    rows[-1] = 2*n + (-ids) % n
    rows[1:-1, 0] = ids[0]
    rows[1:-1, -1] = ids[-1]
    rows[1:-1, 1:-1] = np.arange((HALF - 1)*(ROWS - 1)).reshape(ROWS-1, HALF-1) + 3*n
    return rows
