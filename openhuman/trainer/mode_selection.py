"""Regional PCA retention before global coupling and model serialization."""
import numpy as np

from ..core.skinning import joint_shifts


def energy_rank(energy, ratio):
    # energy is the squared singular spectrum of the full, unwhitened local matrix.
    total = np.sum(energy, dtype=np.float64)
    if total <= 1e-12:
        return 0
    return min(len(energy), int(np.searchsorted(np.cumsum(energy, dtype=np.float64), ratio*total)) + 1)


def joint_peaks(basis, rest_rotations, parents, skin):
    shifts = joint_shifts(basis, rest_rotations, parents)
    vertices = skin @ shifts.reshape(len(parents), -1)
    return np.linalg.norm(vertices.reshape(len(skin), 3, -1), axis=1).max(0)


def visible_axes(regions, spectra, peaks, threshold, report):
    """Keep original singular-vector indices aligned on both sides of a pair."""
    result = {}
    for region in regions:
        name, peer = region.name, region.symmetric_partner
        if name not in peaks or name in result:
            continue
        group = [name, peer] if peer in peaks and peer != name else [name]
        count = min(len(peaks[g]) for g in group)
        limits = {g: threshold[g] if isinstance(threshold, dict) else threshold for g in group}
        indices = np.flatnonzero(np.logical_and.reduce([
            (peaks[g][:count] > 0) & (peaks[g][:count] >= limits[g]) for g in group
        ]))
        for key in group:
            result[key] = indices
            spectrum = spectra[key]
            total = float(spectrum.sum())
            report[key] = dict(count=len(indices), candidates=len(peaks[key]), source_indices=indices.tolist(),
                               min_peak_mm=float(limits[key]*1000), variance_mm2=total*1e6,
                               retained=float(spectrum[indices].sum()/total) if total else 1.,
                               peak_mm=(peaks[key][indices]*1000).tolist())
    return result
