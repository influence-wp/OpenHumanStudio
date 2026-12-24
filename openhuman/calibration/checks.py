"""Structural invariants and content-addressed calibration inputs."""
from dataclasses import fields, is_dataclass
from hashlib import sha256
import json

import numpy as np
import torch

from ..core.skinning import forward_kinematics


def fingerprint(*items):
    h = sha256()

    def add(x):
        if is_dataclass(x):
            add({f.name: getattr(x, f.name) for f in fields(x)})
        elif isinstance(x, np.ndarray):
            add([str(x.dtype), x.shape])
            h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, dict):
            h.update(b"{")
            for k in sorted(x):
                add(k)
                add(x[k])
            h.update(b"}")
        elif isinstance(x, (tuple, list)):
            h.update(b"[")
            for v in x:
                add(v)
            h.update(b"]")
        else:
            h.update(json.dumps(x.item() if isinstance(x, np.generic) else x).encode() + b";")
    add(items)
    return h.hexdigest()


def rest_positions(s):
    return forward_kinematics(torch.as_tensor(s.rest_local_translations),
                              torch.as_tensor(s.rest_local_rotations_xyz),
                              s.parent_indices).numpy()[:, :3, 3]


def validate_plan(arch):
    plan = arch.joint_plan
    if plan is None:
        return
    s = arch.skeleton
    if s is None or not s.num_joints or len(set(s.joint_names)) != s.num_joints:
        raise ValueError("Missing skeleton or duplicate joint names")
    if len(s.parent_indices) != s.num_joints or s.parent_indices[0] != -1 or any(
        not 0 <= p < j for j, p in enumerate(s.parent_indices) if j
    ):
        raise ValueError("Expected a parent-first skeleton with a single root")
    if any(a.shape != (s.num_joints, 3) or not np.isfinite(a).all()
           for a in (s.rest_local_rotations_xyz, s.rest_local_translations)):
        raise ValueError("Invalid rest transforms")
    classes = s.core_joint_indices + s.dependent_joint_indices + list(s.surface_joint_vertex_map)
    if sorted(classes) != list(range(s.num_joints)) or 0 not in s.core_joint_indices:
        raise ValueError("Core, dependent and surface must partition the skeleton")
    if any(not 0 <= v < arch.num_vertices for v in s.surface_joint_vertex_map.values()):
        raise ValueError("Invalid surface anchor")
    names = s.joint_names
    endpoints = {names[j] for j in s.core_joint_indices if j}
    if set(plan.owners) & set(plan.fixed) or set(plan.owners) | set(plan.fixed) != endpoints:
        raise ValueError("Each non-root core endpoint needs one owner or a fixed declaration")
    regions = {r.name for r in arch.regions}
    if not regions or len(regions) != len(arch.regions) or not set(plan.owners.values()) <= regions:
        raise ValueError("Missing or duplicate joint region")
    if not set(plan.limits) <= regions or any(type(k) is not int or k < 1 for k in plan.limits.values()):
        raise ValueError("Invalid local mode limits")
    dep = {names[j] for j in s.dependent_joint_indices}
    if not set(plan.followers) <= dep or not set(plan.followers.values()) <= endpoints or not set(plan.correctives) <= set(names):
        raise ValueError("Invalid follower or corrective")
    if len(set(plan.carriers.values())) != len(plan.carriers):
        raise ValueError("Multiple core endpoints assigned to a carrier")
    for end, carrier in plan.carriers.items():
        if end not in plan.owners or carrier not in dep or names[s.parent_indices[names.index(end)]] != carrier:
            raise ValueError(f"Invalid translation carrier for {end}")
    for name, peer in plan.mirrors.items():
        if name not in names or plan.mirrors.get(peer) != name:
            raise ValueError(f"Invalid joint symmetry for {name}")
    for r in arch.regions:
        if (not len(r.weights) or len(r.weights) != len(r.vertex_indices)
                or not np.isfinite(r.weights).all() or r.weights.max() <= 0 or r.weights.min() < 0 or r.weights.max() > 1.00001
                or r.vertex_indices.min() < 0 or r.vertex_indices.max() >= arch.num_vertices
                or len(np.unique(r.vertex_indices)) != len(r.vertex_indices)):
            raise ValueError(f"Invalid mask {r.name}")
        if r.symmetric_partner and r.symmetric_partner not in regions:
            raise ValueError(f"Missing mirror for {r.name}")


def region_weights(arch):
    weights = np.zeros((arch.num_vertices, len(arch.regions)), dtype=np.float32)
    for i, r in enumerate(arch.regions):
        weights[r.vertex_indices, i] = r.weights
    return weights / np.maximum(weights.sum(1, keepdims=True), 1e-8)
