"""Offline visual report for inspecting calibration evidence."""
from html import escape

from .views import VIEWS, BONE_LAYERS


def export_html(out, report):
    geometry = report["geometry"]
    views = ""
    for name in VIEWS:
        layers = ""
        for key, (label, color) in BONE_LAYERS.items():
            path = f"views/{name}_{key}.png"
            if (out / path).exists():
                layers += (f'<a href="{path}" style="color:{color}">{label} · {key.title()}'
                           f'<img src="{path}" alt="{name} {label}"></a>')
        for kind, points in report.get("markers", {}).items():
            title = "区域手柄" if kind == "handle" else "精细标志点"
            path = f"views/{name}_{kind}.png"
            layers += (f'<a href="{path}">{title} · {len(points)}'
                       f'<img src="{path}" alt="{name} {title}"></a>')
        opened = " open" if name == "front" else ""
        views += (f'<details{opened}><summary>{name}</summary><div class="bones">{layers}</div>'
                  f'<a href="views/{name}.png"><img src="views/{name}.png"></a></details>')
    tapes = ""
    if (out / "views/front_measurements.png").exists():
        paths = [f"views/{name}_measurements.png" for name in ("front", "left", "oblique")]
        tapes = ('<h2>测量线</h2><p>青色为截面围度，橙色为长度或宽度，粉色为轴向高度。'
                 '显示包含背面的完整采样路径。围度沿三角网格切面闭合。</p><div class="bones">' +
                 "".join(f'<a href="{path}"><img src="{path}" alt="测量线"></a>' for path in paths) + '</div>')
    regions = "".join(
        f'<tr><td>{escape(k)}</td><td>{r["components"]}</td><td>{r["coverage"]:.1%}</td>'
        f'<td>{r["tail_mass"]:.2%}</td><td>{r["peak_jump"]:.3f}</td><td>{r["edge"]}</td></tr>'
        for k, r in geometry["regions"].items()
    )
    probes = "".join(
        f'<tr><td>{escape(k)}</td><td>{v[0]}</td><td>{v[1]}</td></tr>'
        for k, v in geometry["reversed_normals"].items() if max(v)
    )
    samples = "".join(
        f'<tr><td>{escape(str(s["id"]))}</td><td>{len(s["crossings"])}</td>'
        f'<td>{s.get("eye_contacts",0)}</td><td>{s["crossings"][:3]}</td></tr>'
        for s in sorted(report["samples"], key=lambda s: -len(s["crossings"]))
    )
    status = {"REVIEW": "待复核", "PASS": "已通过", "FAIL": "未通过"}[report["status"]]
    evidence = escape(report.get("evidence", "尚未记录视觉结论"))
    doc = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>metacha 生物标定</title>
<style>
body{{font:16px/1.65 system-ui;color:#dce5ef;background:#101824;margin:32px auto;padding:0 4%;max-width:1080px}}
h2,summary{{color:#70e0c6}}summary{{cursor:pointer}}img,table{{width:100%}}
.bones{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;text-align:center}}
.bones a{{text-decoration:none}}.bones img{{display:block}}
@media(max-width:650px){{.bones{{grid-template-columns:1fr}}}}
td,th{{text-align:left;border-bottom:1px solid #324358;padding:6px}}td:first-child{{font-family:monospace}}
a{{color:#86bdfc}}p{{overflow-wrap:anywhere}}th{{background:#17283b}}
</style>
<h1>metacha 生物标定 · {status}</h1><p>{evidence}</p>
<p>{len(report['samples'])} 个身份 · {len(geometry['regions'])} 个分区 · {geometry['uncovered']} 个未覆盖顶点 ·
{len(geometry['degenerate_faces'])} 个退化面 · {len(geometry['crossings'])} 对原型穿插</p>
<a href="report.json">完整数据</a> · <a href="archetype/archetype_meta.json">骨架与分区定义</a>
<h2>视角与标记</h2><img src="views/overview.png">
<p>三类骨骼分别绘制，连线按子关节分类。下方依次为灰模、分区、蒙皮和分区梯度。点击图片查看原图。</p>
{views}
{tapes}
<h2>区域权重</h2><p>连通块统计半峰值以上的区域。覆盖率为权重达到 0.05 的顶点占比，弱权重占比为低于 0.05 的权重之和占本区总权重的比例。两项仅供诊断。</p>
<table><tr><th>区域</th><th>连通块</th><th>覆盖率</th><th>弱权重占比</th><th>最大权重差</th><th>边端点</th></tr>{regions}</table>
<h2>虚拟伸缩</h2><p>仅列出法线方向偏转超过 90° 的骨段。该项不能直接判定穿插。</p>
<table><tr><th>远端关节</th><th>缩短 10%</th><th>伸长 10%</th></tr>{probes}</table>
<h2>样本穿插</h2><p>检测非相邻三角形的非共面穿越。独立眼球与其余网格的相交单独列出，需核对接触位置和眼睑外观。原型眼球接触 {geometry.get('eye_contacts',0)} 对。</p>
<table><tr><th>身份</th><th>穿插对数</th><th>眼球接触</th><th>前三对面编号</th></tr>{samples}</table></html>"""
    (out / "report.html").write_text(doc, encoding="utf-8")
