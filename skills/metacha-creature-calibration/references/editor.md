# 三维编辑器与无界面命令

执行 `cal studio --workspace 工作区`。可选 `--reference 文件路径` 只用于参考对比。Three.js 优先从工作区 `node_modules/three` 加载，缺少时浏览器使用 CDN。离线编辑可提前在工作区安装 `three@0.181.2`。交互入口为 http://127.0.0.1:8080/calibration 。浏览器和本地 API 共享一个编辑会话。先 GET /api/calibration/state，确认 asset、revision、saved、regions、joints。用户正编辑时不要切换、丢弃或回退其修改。向 /api/calibration/command POST 单条 JSON，额外带上刚读取的 revision。遇到 409 时重新读取并核对，不能盲目重放。GET /api/calibration/assets 列出 outputs 下可用原型，open 使用其中的相对路径。区域 ids 与 w 分别为小端 uint32 和 float32 的 Base64 数组。

批处理在独立会话执行 `python -m metacha_creature_calibration edit 原型目录 新版本父目录 命令.json --views`，读取 JSON 命令数组。成功后输出独立候选路径，带 --views 时再生成八视角图。批处理不带 revision，不发送 open、save 或 validate。命令示例仅供格式参考，实际坐标必须通过观察目标取得。

```json
[
  {"op":"create","name":"wing_base"},
  {"op":"polygon","view":"front","region":"wing_base","strength":0.65,"points":[[135,100],[165,100],[145,125]]},
  {"op":"brush","view":"back","region":"wing_base","strength":0.35,"radius":8,"points":[[303,112],[292,115]]},
  {"op":"smooth","region":"wing_base","strength":0.25}
]
```

- 使用原型对应的 448×448 单栏视图像素，原点在左上。polygon 在最后一点自动闭合。brush、erase 和局部 smooth 使用 points 与 radius。smooth 省略 points 会作用于整个分区。多次编辑按顺序累积，先大范围再局部过渡。笔刷修改 Shape 分区，原有蒙皮保持不变。
- rename 需要 region 和新 name，delete 需要 region。mirror 需要源 region 和目标 target，优先使用对称顶点映射，仅双侧角色可以回退至 X 镜像近邻。镜像前确认身体中线和朝向。
- landmark 需要 name、view 和单点 points。joint 需要 joint 骨名和 role（core、dependent、surface），结构骨按需附 owner 区名，贴表骨须附 anchor 顶点编号。参与轴向传递的骨骼需在原型配置里同步修改。
- 在头部裁片上，选中已有标记后用 `landmark` 同名重定位。例如 `handle.nose_tip` 表示整个鼻尖区，`detail.nose_tip.tip` 表示鼻尖上的单点。新建标记时按目标的实际区域命名，在非切口、附着权重大于零的位置选点。保留原有解剖标记和骨骼锚点。
- 有精确镜像映射时，新点需补齐对侧或落在中线上。重定位已有点时同步其镜像，中线点须在含中线顶点的三角面上选择。另存前检查两侧区域匹配、同层顶点唯一，并在正面、侧面和斜视图复核遮挡。预置点只适用于已复核过的 ANny 和 SMAL 头部拓扑与区域配置。
- undo 和 redo 各回退或前进一步。在线 validate 仅检查原型，不签发训练许可。在线 save 在 outputs/calibration/versions 新建候选，已有原型保持不变。将候选交给独立的 prepare 流程进行样本验收，不能沿用之前的 PASS。
