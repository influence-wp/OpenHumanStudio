"""Semantic declarations for the metacha adapter only."""
from ..core.specs import JointPlan


# Nominal local degrees of freedom of this rig only.
_METACHA_JOINT_LIMITS = dict(shoulders=3, pelvis=3, spine_03=1, neck_01=1,
                         bicep=1, forearm=1, thigh=1, calf=1, hand=11, foot=6)


def _metacha_joint_region(name: str) -> str | None:
    # Each entry owns the translation of the distal endpoint.
    midline = {"root": "pelvis", "c_spine0": "pelvis", "c_spine1": "pelvis",
               "c_spine2": "pelvis", "c_spine3": "spine_03",
               "c_neck": "shoulders", "c_head": "neck_01"}
    if name in midline:
        return midline[name]
    if not name.startswith(("l_", "r_")):
        return None
    side, bone = name.split("_", 1)
    if bone in ("clavicle", "uparm"):
        return "shoulders"
    if bone == "upleg":
        return "pelvis"
    if bone.startswith(("thumb", "index", "middle", "ring", "pinky")):
        return "hand_" + side
    for region, bones in (("bicep", ("lowarm",)), ("forearm", ("wrist",)),
                          ("thigh", ("lowleg",)), ("calf", ("foot",)),
                          ("foot", ("talocrural", "subtalar", "transversetarsal", "ball"))):
        if bone in bones:
            return region + "_" + side
    return None


def metacha_plan(skeleton):
    plan = JointPlan()
    names = skeleton.joint_names
    for i in skeleton.core_joint_indices:
        name = names[i]
        if skeleton.parent_indices[i] < 0:
            continue
        region = _metacha_joint_region(name)
        if not region:
            plan.fixed.append(name)
            continue
        plan.owners[name] = region
        key = region[:-2] if region.endswith(("_l", "_r")) else region
        plan.limits[region] = _METACHA_JOINT_LIMITS[key]
        if name in ("l_wrist", "r_wrist"):
            plan.carriers[name] = names[skeleton.parent_indices[i]]
    distal = {"uparm": "lowarm", "lowarm": "wrist", "upleg": "lowleg",
              "lowleg": "foot", "neck": "head"}
    for j in skeleton.dependent_joint_indices:
        parent = names[skeleton.parent_indices[j]]
        if "twist" in names[j] and parent[2:] in distal:
            plan.followers[names[j]] = parent[:2] + distal[parent[2:]]
    return plan
