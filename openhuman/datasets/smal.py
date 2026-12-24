"""Read SMAL v1.0 in rest space. The optional photo fits are evaluation data only."""
from __future__ import annotations

import pickle
import tarfile
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

from ..core.specs import ArchetypeSpec, SkeletonSpec
from .base import BodyDataset, BodySample

FAMILIES = ("big_cats", "dogs", "horses", "cows", "hippos")
JOINTS = (
    "pelvis", "spine_base", "lumbar", "belly", "spine", "chest", "withers",
    "shoulder_l", "elbow_l", "carpus_l", "front_paw_l",
    "shoulder_r", "elbow_r", "carpus_r", "front_paw_r", "neck", "head",
    "hip_l", "stifle_l", "hock_l", "hind_paw_l",
    "hip_r", "stifle_r", "hock_r", "hind_paw_r",
    "tail_1", "tail_2", "tail_3", "tail_4", "tail_5", "tail_6", "tail_7", "jaw",
)


class _Array:
    """Legacy chumpy.Ch data holder. Only the stored x array is used."""


class _SMALReader(pickle.Unpickler):
    def find_class(self, module, name):
        # Only the numeric objects used by the Python 2 SMAL archives.
        if module == "numpy.core.multiarray" and name in ("_reconstruct", "scalar"):
            return getattr(np._core.multiarray if hasattr(np, "_core") else np.core.multiarray, name)
        allowed = {
            ("chumpy.ch", "Ch"): _Array,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("scipy.sparse.csc", "csc_matrix"): csc_matrix,
            ("__builtin__", "set"): set,
            ("__builtin__", "object"): object,
            ("copy_reg", "_reconstructor"): _restore_array,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported SMAL value {module}.{name}")
        return allowed[module, name]


def _restore_array(cls, base, state):
    if cls is not _Array or base is not object or state is not None:
        raise pickle.UnpicklingError(f"Unexpected legacy object {cls}")
    return _Array()


def _records(path):
    with tarfile.open(path, "r:gz") as archive:
        for entry in archive:
            name = Path(entry.name)
            if entry.isfile() and name.suffix == ".pkl" and not name.name.startswith("._"):
                with archive.extractfile(entry) as stream:
                    yield name.stem, _SMALReader(stream, encoding="latin1").load()


def load_smal(directory):
    """Return aligned templates and identities, plus separate unposed photo fits."""
    directory = Path(directory)
    data = dict(_records(directory / "smalV1.0.tgz"))
    model = data["smal_CVPR2017"]
    clusters = data["smal_CVPR2017_data"]
    directions = model["shapedirs"].x
    regressor = model["J_regressor"]
    faces = model["f"].astype(np.int32)
    skin = model["weights"].astype(np.float32)
    tree = model["kintree_table"]
    if (directions.shape != (3889, 3, 41) or skin.shape != (3889, len(JOINTS))
            or not np.array_equal(tree[1], np.arange(len(JOINTS)))):
        raise ValueError("Expected the SMAL v1.0 topology and joint order")
    parents = [-1] + tree[0, 1:].astype(int).tolist()

    def sample(label, beta):
        # Cyclic axis permutation, +Y up, +Z forward and +X animal left.
        v = (model["v_template"] + directions[..., :len(beta)] @ beta)[:, [1, 2, 0]]
        v[:, 0] -= v[:, 0].mean()
        v[:, 1] -= v[:, 1].min()
        return BodySample(label, v.astype(np.float32), (regressor @ v).astype(np.float32))

    rest = sample("smal", np.zeros(41))
    t = rest.world_joints.copy()
    t[1:] -= rest.world_joints[parents[1:]]
    sk = SkeletonSpec(list(JOINTS), parents, t, np.zeros_like(t), list(range(len(t))))
    arch = ArchetypeSpec("SMAL v1.0", "body", "Y", rest.neutral_vertices, faces,
                         skeleton=sk, default_skin_weights=skin, character_type="creature")
    samples = [sample(f"toy_{i:02d}", b) for i, b in enumerate(clusters["toys_betas"])]
    samples += [sample(name, b) for name, b in zip(FAMILIES, clusters["cluster_means"])]
    evaluation = []
    for family in FAMILIES:
        path = directory / (family + "_results.tgz")
        if path.exists():
            for i, (_, row) in enumerate(_records(path)):
                evaluation.append(sample(f"{family}_{i:02d}", row["beta"].x))
    return BodyDataset(arch, samples), evaluation, regressor
