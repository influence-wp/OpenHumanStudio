"""Backward-compatible entry point for the optional SMAL data adapter."""


def load_smal(directory):
    from ..calibration import component
    return component("datasets.smal").load_smal(directory)
