"""Local stdio MCP adapter. Studio owns the session, assets, solver and validation."""
from collections import Counter
from typing import Annotated, Literal

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field, FiniteFloat


mcp = FastMCP("MetaCha", log_level="WARNING", instructions=(
    "复用 127.0.0.1:8080。先读 studio_status 或 calibration_state。两端的 revision 独立，冲突时先回读。"
    "按需查控件，批量提交。视觉判断仍需在浏览器复核。"))
client = httpx.Client(base_url="http://127.0.0.1:8080/api/", trust_env=False, timeout=100)
read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
Profile = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")]
Offset = Annotated[int, Field(ge=0)]
Limit = Annotated[int, Field(ge=1, le=50)]


def api(path, body=None, **params):
    try:
        response = client.request("GET" if body is None else "POST", path, json=body, params=params)
    except httpx.RequestError as exc:
        raise ValueError("无法连接 Studio 127.0.0.1:8080 或请求超时。先检查服务并回读状态，勿重放写请求。") from exc
    if not response.is_success:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = "请检查 Studio 版本与对应模块是否可用"
        raise ValueError(f"{response.status_code} {detail}")
    return response.json()


@mcp.tool(annotations=read_only)
def studio_status() -> dict[str, object]:
    """读取当前角色、身体 Raw 与面部 PCA 维数、已改值、实测值、质量、revision 和进程。available 是磁盘候选，profiles 是已注册模型。"""
    return api("metacha/live", scan=True)


@mcp.tool(annotations=read_only)
def studio_expression(revision: str, frames: list[dict[str, FiniteFloat]] | None = None,
                      probe: bool = False) -> dict[str, object]:
    """只读。留空查询当前绑定和通道，传 1 到 48 帧通道值（0 到 1，省略为零），或 probe=true 复测眨眼、笑、闭唇与伸舌。返回穿插、牙冠刚性与下唇拉伸。"""
    return api("metacha/live/expression", dict(frames=frames or [], probe=probe), revision=revision)


@mcp.tool(annotations=read_only)
def studio_controls(query: str = "", profile: Profile | None = None, preset: str | None = None,
                    offset: Offset = 0, limit: Limit = 12) -> dict[str, object]:
    """按键名片段查范围和当前值，如 measure/、joint/、shape/、sculpt/、face/eye、landmark/eye_l。m 为米，fraction 为比例，degree 为度，sigma 为标准差。"""
    profile = profile or api("metacha/live")["profile"]
    if not profile:
        raise ValueError("先通过 studio_reload 加载模型")
    data = api(f"metacha/{profile}/controls", **({"preset": preset} if preset else {}))
    items = [row for row in data.pop("controls") if query.casefold() in row["key"].casefold()]
    return dict(**data, total=len(items), controls=items[offset:offset+limit])


@mcp.tool(annotations=read_only)
def studio_joints(revision: str, query: str = "", offset: Offset = 0, limit: Limit = 12) -> dict[str, object]:
    """查当前骨骼的父子关系、分区、预设校准、体表跟随、坐标和相对预设的骨长变化。按名称、分区、角色或 follow_shape 筛选。"""
    data = api("metacha/live/joints", revision=revision)
    items = [r for r in data.pop("joints") if query.casefold() in
             "/".join([r["name"], r["owner"] or "", r["role"], "follow_shape" if r["follow_shape"] else ""]).casefold()]
    return dict(**data, total=len(items), joints=items[offset:offset+limit])


@mcp.tool(annotations=read_only)
def studio_landmarks(revision: str, query: str = "", offset: Offset = 0, limit: Limit = 12) -> dict[str, object]:
    """按关键词回读当前区域手柄和细点的体表顶点、世界坐标（米）与镜像关系。控制键为 kind/name/x、y、z。"""
    data = api("metacha/live/landmarks", revision=revision)
    items = [row for row in data.pop("points") if query.casefold() in (row["kind"]+"/"+row["name"]).casefold()]
    return dict(**data, total=len(items), points=items[offset:offset+limit])


@mcp.tool(annotations=read_only)
def studio_appearance(query: str = "", profile: Profile | None = None, offset: Offset = 0,
                      limit: Limit = 12) -> dict[str, object]:
    """查外观键、范围、默认值和颜色。可按 eyes、teeth、look、skin/、eye_l/ 或中文名筛选。"""
    profile = profile or api("metacha/live")["profile"]
    if not profile:
        raise ValueError("请先加载模型")
    data = api(f"metacha/{profile}/appearance")
    items = [row for row in data.pop("controls") if query.casefold() in
             "/".join((row["section"], row["key"], row["label"])).casefold()]
    return dict(**data, total=len(items), controls=items[offset:offset+limit])


@mcp.tool()
def studio_edit(revision: str, values: dict[str, FiniteFloat | None] | None = None,
                profile: Profile | None = None, preset: str | None = None, symmetric: bool | None = None,
                reset: bool = False, preview: bool = False, fit: bool = False,
                appearance: dict[str, str | FiniteFloat | None] | None = None) -> dict[str, object]:
    """按 revision 批量修改，值为 null 清除此项。切模型、换预设或 reset 会清空旧参数。形状镜像只传左侧。appearance 按外观键独立写入，颜色用 #RRGGBB，双眼需分别传入。preview 仅试算。fit 在当前版本沿新增或改动的方向缩至可行值，默认严格校验。"""
    state = api("metacha/live")
    if revision != state["revision"]:
        raise ValueError("409 编辑版本已更新，请先回读 studio_status")
    key = profile or state["profile"]
    if not key:
        raise ValueError("先通过 studio_reload 加载模型")
    same = key == state["profile"]
    preset = preset or (state["preset"] if same else "mean")
    edits = state["values"] if same and preset == state["preset"] and not reset else {}
    if symmetric is None:
        symmetric = state["symmetric"] if same else True
    if edits and symmetric != state["symmetric"]:
        # Mirror the same unilateral values as the page when toggling symmetry.
        rows = api(f"metacha/{key}/controls", preset=preset)["controls"]
        for row in rows:
            name, other = row["key"], row["peer"]
            if name not in edits:
                continue
            if not other:
                if symmetric and name.endswith(("/x", "/yaw", "/roll")):
                    del edits[name]
            elif not symmetric or row.get("secondary", name.split("/")[1].endswith("_r") or name.endswith("_r")):
                edits.setdefault(other, edits[name] * (-1 if name.endswith(("/x", "/yaw", "/roll")) else 1))
                if symmetric:
                    del edits[name]
    for name, value in (values or {}).items():
        if value is None:
            edits.pop(name, None)
        else:
            edits[name] = value
    look = state.get("appearance", {}) if same and preset == state["preset"] and not reset else {}
    for name, value in (appearance or {}).items():
        if value is None:
            look.pop(name, None)
        else:
            look[name] = value
    body = dict(preset=preset, symmetric=symmetric, values=edits, appearance=look)
    path = f"metacha/{key}/edit"
    if preview:
        info = api(path, body, revision=revision, summary=True, preview=True, fit=fit)
        if "applied" in info:
            body["values"] = edits = info["applied"]
        measured = {k[8:]: info["measures"][k[8:]] for k in edits if k.startswith("measure/")}
        return dict(preview=True, profile=key, revision=revision, **body, measured=measured, quality=info["quality"],
                    **{k: info[k] for k in ("limit", "fraction") if k in info})
    return api(path, body, revision=revision, summary=True, fit=fit)


@mcp.tool()
def studio_reload(profile: Profile, revision: str) -> dict[str, object]:
    """从配置的训练目录加载一个新模型或更新已有模型。保留当前角色和有效参数，切换另用 studio_edit。"""
    return api(f"metacha/{profile}/reload", {}, revision=revision)


@mcp.tool()
def studio_export(revision: str) -> dict[str, object]:
    """把当前验证通过的网格和可重用参数导出为新 OBJ 和 JSON，返回本机路径。"""
    return api("metacha/live/export", {}, revision=revision)


@mcp.tool()
def studio_restore(snapshot: str, revision: str) -> dict[str, object]:
    """用 studio_export 返回的 snapshot 标识恢复角色。用当前已注册的模型重新求解并验证。"""
    return api("metacha/live/restore", {}, snapshot=snapshot, revision=revision)


@mcp.tool(annotations=read_only)
def calibration_assets(query: str = "", offset: Offset = 0, limit: Limit = 12) -> dict[str, object]:
    """在标定原型目录中按路径片段筛选，如 metacha/smal/dataset。"""
    items = [k for k in api("calibration/assets")["assets"] if query.casefold() in k.casefold()]
    return dict(total=len(items), assets=items[offset:offset+limit])


def calibration_summary(data):
    return dict(asset=data["asset"], revision=data["revision"], saved=data["saved"],
                undo=data["undo"], redo=data["redo"], regions=[r["name"] for r in data["regions"]],
                roles=dict(Counter(j["role"] for j in data["joints"])))


@mcp.tool(annotations=read_only)
def calibration_state(query: str | None = None, offset: Offset = 0, limit: Limit = 10) -> dict[str, object]:
    """读取标定资产、版本、分区和骨骼分类计数。传 query 按骨名、所属区或分类查骨骼与标志点，空串查全部。"""
    data = api("calibration/state")
    result = calibration_summary(data)
    if query is not None:
        text = query.casefold()
        joints = [dict(j, index=i, parent_name=data["joints"][j["parent"]]["name"] if j["parent"] >= 0 else None)
                  for i, j in enumerate(data["joints"])
                  if any(text in (j[k] or "").casefold() for k in ("name", "owner", "role"))]
        points = [(k, v) for k, v in data["landmarks"].items() if text in k.casefold()]
        result.update(joint_count=len(joints), joints=joints[offset:offset+limit],
                      landmark_count=len(points), landmarks=dict(points[offset:offset+limit]))
    return result


@mcp.tool()
def calibration_command(revision: int, op: Literal["open", "validate", "save", "undo", "redo", "joint",
                        "create", "rename", "delete", "mirror", "landmark", "brush", "erase", "polygon", "smooth"],
                        fields: dict | None = None) -> dict[str, object]:
    """标定操作。open 用 asset，joint 用 joint/role/owner 或 anchor，笔刷用 region/view/points 等。save 另存候选，validate 不签发 PASS。"""
    fields = fields or {}
    allowed = {"asset", "joint", "role", "owner", "anchor", "name", "region", "target", "points", "strength", "radius", "view"}
    if fields.keys() - allowed:
        raise ValueError("不允许覆盖命令、版本或丢弃未保存编辑。请检查 fields")
    data = api("calibration/command", dict(op=op, revision=revision, **fields))
    if op == "validate":
        report = data["report"]
        return dict(revision=data["revision"], uncovered=report["uncovered"], crossings=len(report["crossings"]),
                    degenerate=len(report["degenerate_faces"]), max_surface_drift=max(report["surface_drift"].values(), default=0),
                    components={k: r["components"] for k, r in report["regions"].items() if r["components"] != 1},
                    reversed_probes={k: v for k, v in report["reversed_normals"].items() if any(v)})
    return calibration_summary(data)


if __name__ == "__main__":
    mcp.run(transport="stdio")
