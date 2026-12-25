"""Neutral material and dental controls. Stored separately from PCA and measurement targets."""
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from ..core.teeth import (TeethProperties, articulated_mouth, deform_teeth_vertices, fit_mouth,
                          mouth_transform, oral_asset, oral_lattice, registered_mouth)


def scalar(label, default=0., lo=0., hi=1.):
    return dict(label=label, default=default, min=lo, max=hi, unit="fraction")


def tint(label, default, *swatches):
    return dict(label=label, default=default, palette=(default, *swatches), unit="color")


def appearance_controls(model):
    human = getattr(model.body.archetype, "character_type", "") == "humanoid"
    look = {"skin": {
        "base": tint("基础肤色", "#d7a589", "#f5d3bd", "#e7b495", "#bf8865", "#935d45", "#663e30", "#442b25")
        if human else tint("被毛颜色", "#9a8066", "#e1c38e", "#b5793a", "#945b3e", "#55463a", "#302f32", "#171616"),
        "roughness": scalar("粗糙度", .48 if human else .68, .12, 1.),
        "grain": scalar("微表面细节" if human else "毛发纹理", .58),
        "specular": scalar("镜面反射", .42 if human else .25),
        "scatter": scalar("皮下散射" if human else "漫反射柔化", .58 if human else .26),
        "fuzz": scalar("绒毛反光" if human else "被毛光泽", .24 if human else .62),
    }}
    result = {"look": look}
    if registered_mouth(model.body.archetype):
        look["skin"]["complexion"] = scalar("肤质混合", .18)
        look["hair"] = {
            "style": dict(label="发型", default=0, min=0, max=2, unit="choice", options=["无", "短发", "齐耳发"]),
            "color": tint("发色", "#37251c", "#1c191a", "#58362c", "#975b38", "#c8a05d", "#adaba0"),
            "roughness": scalar("发丝粗糙度", .52, .2),
        }
    if not hasattr(model, "markers"):
        return result
    points = model.markers.indices
    if "cheek_l.apple" in points and "cheek_r.apple" in points:
        look["cheeks"] = {
            "color": tint("腮红颜色" if human else "面颊颜色", "#cf6361", "#b43d54", "#dc8366", "#9f5054", "#c08e65", "#695040"),
            "opacity": scalar("浓度"), "radius": scalar("覆盖范围", .55, .1),
            "lift": scalar("高度", 0., -1.),
        }
    if "eye_l.upper" in points and "eye_r.upper" in points:
        look["shadow"] = {
            "color": tint("眼影颜色", "#855469", "#754c3d", "#cc9161", "#603f45", "#343650", "#28302f"),
            "opacity": scalar("眼影浓度"), "spread": scalar("晕染范围", .45),
            "liner": scalar("眼线浓度"), "width": scalar("眼线宽度", .35),
        }
        if "brow_l.arch" in points and "brow_r.arch" in points:
            look["brows"] = {
                "color": tint("眉色", "#49332b", "#271e1a", "#735342", "#a17754", "#a19990", "#282631"),
                "opacity": scalar("眉毛浓度", .77 if human else 0.), "thickness": scalar("粗细", .5),
                "lift": scalar("眉峰高度", 0., -1.),
            }
        iris = {
            "iris": tint("虹膜颜色", "#75513a", "#4c3023", "#bc8748", "#5d805d", "#68a3b0", "#6583a8", "#87918f"),
            "inner": tint("虹膜内圈", "#b88244", "#6b452c", "#bdb568", "#587365", "#4f8f9f", "#8478a0"),
            "mix": scalar("内圈比例", .38),
            "radius": scalar("虹膜大小", .48 if human else .7, .25, .9),
            "pupil": scalar("瞳孔大小", .39, .12, .8),
            "ring": scalar("外缘深度", .55),
            "fibers": scalar("虹膜纹理", .62),
            "sclera": tint("巩膜颜色", "#e7dfd7" if human else "#675346", "#f5efea", "#d6cbc2", "#baa898", "#5f4a3c", "#332624"),
            "gloss": scalar("湿润度", .78),
            "veins": scalar("巩膜血丝", .36),
        }
        if not human:
            iris["slit"] = scalar("竖瞳程度")
        result["eyes"] = {"eye_l": iris, "eye_r": iris}
    if human and "mouth_upper.center" in points and "mouth_lower.center" in points:
        look["lips"] = {
            "color": tint("唇色", "#aa524f", "#bd2943", "#923445", "#df756d", "#a66552", "#6f273e"),
            "opacity": scalar("唇妆浓度", .18), "gloss": scalar("唇部光泽", .3),
            "feather": scalar("边缘晕染", .25),
        }
    if not human:
        look["coat"] = {
            "color": tint("斑纹颜色", "#493024", "#211e1c", "#704b37", "#be8d54", "#e2d1b8", "#fff4e4"),
            "opacity": scalar("斑纹浓度"), "size": scalar("斑纹大小", .45),
            "stripe": scalar("条纹比例"), "belly": scalar("腹部提亮"),
        }
    if registered_mouth(model.body.archetype):
        result["teeth"] = {
            "crown": {"tooth_length": scalar("牙冠长度", 0., -1.), "tooth_spacing": scalar("牙间距"),
                      "polycanine": scalar("犬齿突出"), "worn_down": scalar("磨耗"),
                      "receding_gums": scalar("牙龈退缩"), "variation": scalar("自然差异")},
            "bite": {"narrowness": scalar("牙弓收窄"), "overbite": scalar("垂直覆合", 0., -1.),
                     "overjet": scalar("前后覆盖", 0., -1.), "upper_shift": scalar("上牙弓高度", 0., -1.),
                     "lower_shift": scalar("下牙弓高度", 0., -1.)},
            "enamel": {
                "color": tint("牙釉质", "#eee4d3", "#fffffa", "#f2ecdf", "#ded2b8", "#cbb596", "#aa9476"),
                "gum": tint("牙龈颜色", "#b46568", "#d98d8b", "#c77a72", "#91484d", "#784449", "#523635"),
                "gloss": scalar("牙釉质光泽", .58),
            },
        }
    return result


def appearance_fields(model):
    for section, groups in appearance_controls(model).items():
        for group, fields in groups.items():
            for key, spec in fields.items():
                yield section, f"{group}/{key}", spec


def validate_appearance(model, values):
    if not values:
        return
    fields = {key: s for _, key, s in appearance_fields(model)}
    for key, value in values.items():
        field = fields.get(key)
        if field is None:
            raise ValueError(f"未知外观参数 {key}")
        if field["unit"] == "color":
            if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
                raise ValueError(f"{key} 需要六位十六进制颜色")
        elif field["unit"] == "choice" and value not in range(len(field["options"])):
            raise ValueError(f"{key} 不是可用选项")
        elif not isinstance(value, (float, int)) or not field["min"] <= value <= field["max"]:
            raise ValueError(f"{key} 超出外观参数范围")


def dental_state(values):
    params = {k.split("/")[1]: x for k, x in values.items() if k.startswith(("crown/", "bite/"))}
    if not params:
        return oral_asset()["vertices"], 0.
    return articulated_mouth(TeethProperties(**params))


def mouth_frame(model, vertices, values):
    if registered_mouth(model.body.archetype):
        return dict(**mouth_transform(vertices), clearance=dental_state(values)[1])


@lru_cache(maxsize=1)
def surface_maps(encode):
    with np.load(Path(__file__).with_name("hm08-surface.npz")) as data:
        if data["topology"].item() != oral_asset()["topology"].item():
            raise ValueError("口腔与材质贴图的拓扑不匹配")
        return {key: encode(data[key], data[key].dtype) for key in data if key != "topology"}


@lru_cache(maxsize=1)
def dental_basis(encode):
    asset = oral_asset()
    base, tags = asset["vertices"], asset["tags"]
    delta = {k: deform_teeth_vertices(base, tags, TeethProperties(**{k: 1.})) - base
             for k in TeethProperties.__dataclass_fields__}
    both = TeethProperties(tooth_spacing=1., narrowness=1.)
    delta["product"] = deform_teeth_vertices(base, tags, both) - base - delta["tooth_spacing"] - delta["narrowness"]
    tongue, local_faces = np.unique(asset["tongue"], return_inverse=True)
    return dict(grid=oral_lattice()[0], vertices=encode(base, "<f4"), faces=encode(asset["faces"], "<u2"),
                cavity=encode(np.unique(asset["cavity"]), "<u2"),
                tongue=encode(tongue, "<u2"), tongueFaces=encode(local_faces, "<u2"),
                uv=encode(asset["uv"], "<f4"), tags=encode(tags, "<f4"),
                deltas={k: encode(v, "<f4") for k, v in delta.items()})


def dental_meshes(model, vertices, values):
    if registered_mouth(model.body.archetype):
        frame = mouth_transform(vertices)
        v, _ = dental_state(values)
        yield "oral", fit_mouth(v, vertices, frame), oral_asset()["faces"].astype(np.uint32)
