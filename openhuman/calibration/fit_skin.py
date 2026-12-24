"""Fit a single static, sparse skin to a set of primary-joint poses."""
import torch

from ..core.skinning import compute_bind_matrices, forward_kinematics
from .pose_sweep import samples


def refine(arch):
    # Fit common postures. Leave cones, rolls and extreme joint angles for validation.
    selected = []
    for group, _, label, pose in samples(arch):
        if ((group.startswith("shoulder") and label.endswith("roll0") and "a-40" not in label)
                or (group.startswith("hip") and label.endswith("roll0") and label.split()[0] in
                    ("sit", "lift", "abduct", "diagonal", "extend", "kick_back"))
                or (group.startswith(("calf_", "lowerarm_")) and label in ("65 deg", "75 deg", "90 deg", "115 deg", "120 deg"))
                or group.startswith("twist")):
            selected.append(pose)
    s = arch.skeleton
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.from_numpy(s.rest_local_translations)
    r = torch.from_numpy(s.rest_local_rotations_xyz)
    _, inverse = compute_bind_matrices(t, r, s.parent_indices)
    count = len(selected)
    world = forward_kinematics(t.expand(count, -1, -1), r.expand(count, -1, -1),
                               s.parent_indices, pose_rotations_xyz=torch.stack(selected))
    mats = (world@inverse).to(device)
    v = torch.as_tensor(arch.vertices, device=device)
    w = torch.as_tensor(arch.default_skin_weights, device=device)
    weights, indices = torch.topk(w, 8, dim=1)
    # Per-influence displacement basis. Auxiliary joints only inherit their parent.
    positions = torch.cat([v, torch.ones_like(v[:, :1])], dim=1)
    delta = torch.einsum("pijab,ib->pija", mats[:, indices, :3], positions)-v[None, :, None]
    delta *= (weights > 0)[None, :, :, None]
    mobile = (delta-delta[:, :, :1]).norm(dim=-1)*(weights > 0)
    movable = mobile.amax(dim=(0, 2)) > torch.max(v.amax(0)-v.amin(0))*1e-5
    f = torch.as_tensor(arch.faces, dtype=torch.long, device=device)
    f = f[movable[f].any(1)]
    if not len(f):
        return
    def edges(q):
        a, b, c = q[..., f, :].unbind(-2)
        return b-a, c-a

    u, z = edges(v)
    n = torch.linalg.cross(u, z)
    area = n.norm(dim=-1).clamp_min(1e-12)
    # Transport rest normals by the current skin rotations.
    lengths = torch.stack([edge.norm(dim=-1) for edge in (u, z, u-z)]).clamp_min(1e-9)
    logits = weights.log()
    change = torch.zeros_like(weights, requires_grad=True)
    opt = torch.optim.Adam([change], lr=.033)
    for step in range(160):
        if step == 115:
            opt.param_groups[0]["lr"] = .008
        opt.zero_grad()
        current = (logits+change).softmax(1)
        if step % 8 == 0:
            with torch.no_grad():
                avg = torch.zeros_like(w).scatter_(1, indices, current)[f].mean(1)
                expected = torch.einsum("fj,pjab,fb->pfa", avg, mats[:, :, :3, :3], n)
                expected = torch.nn.functional.normalize(expected, dim=-1)/area[None, :, None]
        posed = v + (delta*current[None, :, :, None]).sum(2)
        a, b = edges(posed)
        signed = (torch.linalg.cross(a, b)*expected).sum(-1)
        ratio = torch.stack([edge.norm(dim=-1) for edge in (a, b, a-b)], dim=1)/lengths
        loss = (torch.relu(.45-signed)**2 + 4*torch.relu(.22-signed)**2 + .15*torch.relu(signed-2)**2).sum()
        loss = loss + .08*(torch.relu(.65-ratio)**2+torch.relu(ratio-1.55)**2).sum()
        loss = loss + .6*((current-weights)**2).sum()
        # Shared triangle vertices produce repeated gradient indices. Use a
        # fixed accumulation order instead of racing CUDA atomic additions.
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            loss.backward()
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        opt.step()
    with torch.no_grad():
        result = (logits+change).softmax(1)
        result = torch.zeros_like(w).scatter_(1, indices, result)
        arch.default_skin_weights = result.cpu().numpy()
