# MetaCha 的 MCP 与浏览器协作

应用常驻 [127.0.0.1:8080](http://127.0.0.1:8080/)。MCP 通过标准输入输出接入，使用应用的求解、质量检查和标定接口，不启动或终止 Studio，不额外监听端口。多个客户端共享一个捏形会话和一个独立的[标定会话](http://127.0.0.1:8080/calibration)。适用于本机单人工作区。

| 任务 | 首选入口 | 回读依据 |
| --- | --- | --- |
| 切角色、试参数、捏体与捏脸 | MCP | 角色、参数、实测值、几何指标和版本 |
| 注册或重载训练结果、导出与恢复 | MCP | 进程号、资产版本、快照标识与文件路径 |
| 标定原型、分区、骨骼和候选版本 | MCP | 标定版本、骨骼分类、未保存状态和几何报告 |
| 复核腋下过渡、轮廓、遮挡、镜头、选取与拖动 | 浏览器 | 实际画面和交互表现 |

## 接入

在仓库根目录使用 Python 3.10 或更新版本。已有 `.venv` 时跳过创建。桥接器可以与训练环境分开安装。下面的命令只安装桥接器依赖。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install "mcp>=1.25,<2"
codex mcp get metacha --json
.venv\Scripts\python.exe -m scripts.check_studio_mcp
```

[项目配置](../.codex/config.toml) 只在受信任的项目中使用。它通过 Git 定位仓库根目录，选择该目录下的虚拟环境。其他客户端以仓库根目录作为工作目录，使用这个环境执行 `python -m openhuman.studio_app.mcp_server`。已打开的客户端如果尚未发现工具，重新载入其 MCP 配置。桥接器断开或重连不清空应用状态。

应用已运行时直接复用。仅在尚未运行时，从已安装项目依赖的环境执行 `python -m openhuman.studio_app.server`。显式传入旧版模型参数会启动经典工作区。捏形工具针对默认 MetaCha 工作区。标定工具要求已挂载独立 Skill。只有服务代码或环境更新确需重启时，才先导出角色快照、保存未提交的标定，再在原端口启动更新后的应用。内存会话不跨进程持久化。

## 捏形与资产

先调用 `studio_status`。用返回的字符串 `revision` 写入，每次成功后使用新版本。页面会在空闲时同步已求解的网格。网页拖动也会产生新版本。遇到 409、超时或断线时先回读，核对差异，避免重放写请求。

| 工具 | 最小调用参数 | 行为 |
| --- | --- | --- |
| `studio_status` | `{}` | 读取进程号、当前角色、参数、质量与模型列表。`available` 来自训练目录，`profiles` 已在应用注册 |
| `studio_controls` | `{"query":"face/nose_tip"}` | 按键名片段查范围、单位、默认值和当前值。可选 `profile`、`preset`、`offset`、`limit` |
| `studio_edit` | `{"revision":"<当前版本>","values":{"shape/chest/0":0.12,"face/nose_tip/scale":0.02},"preview":true}` | 同时试算，未写入。去掉 `preview` 后提交整批。置单项为 `null` 可清除，`reset:true` 清空全部 |
| `studio_edit` | `{"revision":"<当前版本>","profile":"smal","preset":"dogs"}` | 切换模型或预设会清空旧参数。有需要保留的编辑时先导出 |
| `studio_reload` | `{"revision":"<当前版本>","profile":"smal"}` | 在 `--metacha-dir` 下按名称加载已完成的训练结果。重载当前模型时重放已调参数，其他模型只注册。加载和复算成功且版本未改变时才替换 |
| `studio_export` | `{"revision":"<当前版本>"}` | 在应用导出目录另存 `mesh.obj` 和 `edit.json`，返回路径和 `snapshot` 标识 |
| `studio_restore` | `{"revision":"<当前版本>","snapshot":"<导出返回的标识>"}` | 恢复参数并用当前注册的模型重新求解。模型变化后结果可能不同。无效快照保留当前编辑 |

参数使用求解器单位。`m` 表示米，`fraction` 表示比例，局部缩放 `0.02` 表示增大 2%，`sigma` 表示标准差。测量值按当前体型回读，范围会随整体尺寸变化。镜像时一对分区只传左侧，面部中线横移须设置 `symmetric:false`。数值检查通过后仍需检查实际轮廓。

## 标定

1. 用 `calibration_assets({"query":"metacha/smal/dataset"})` 筛选原型，用 `calibration_state({})` 读取当前资产和整数版本。传入 `{"query":"surface"}` 可查贴表骨和锚点。列表支持 `offset` 与 `limit`。
2. 用 `calibration_command({"op":"open","revision":0,"fields":{"asset":"metacha/smal/dataset/face/archetype"}})` 打开原型。这里的 0 仅为示例。必须使用刚读到的标定版本。未保存时拒绝切换，不允许传入 `discard`。
3. 其余命令使用同一工具。操作名放入 `op`，附加参数放入 `fields`，遵循[标定编辑器命令格式](../skills/metacha-creature-calibration/references/editor.md)。`validate` 返回覆盖、穿插、锚点漂移和骨段试探结果。它不签发训练许可。`save` 另存候选版本。候选必须重新审查后才能进入训练。

## 验证

默认检查只读取运行中服务的状态。完整交互对比需本机 ANny 和 SMAL 模型、空闲的平均形态以及 Playwright。Windows 使用已安装的 Edge，其他系统需安装 Playwright Chromium。下列第二条命令会临时切换模型、调节参数并重载两套训练产物。仅在空闲应用上执行。

```powershell
.venv\Scripts\python.exe -m pip install playwright
.venv\Scripts\python.exe -m scripts.check_studio_mcp --exercise --screenshots outputs/studio_checks
```

对比脚本检查页面逐项提交与一次 MCP 批量提交得到的顶点和关节字节是否一致，验证试算不写入、重载保留参数、页面回读及进程号。它会模拟一个未提交的网页输入，确认旧版本写入收到 409 后回读新值。结束后按版本恢复原模型的平均形态。并发编辑触发冲突时停止覆盖。独立测试可用 `python -m pytest -q tests/test_studio_live.py tests/test_calibration_editor.py`，需要项目测试依赖和可选的 `mcp` 依赖。
