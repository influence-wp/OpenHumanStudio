# OpenHumanStudio

**拓扑无关、骨架无关、完全脱离 UE 的参数化人体/人脸训练、Conform 对齐、捏人、Rig 重生成与 OpenRigLogic 动画驱动框架。**

架构与数学算法全面参考 UE 5.9 MetaHuman CoreTechLib（`BodyShapeEditor`、`BodyJointEstimator`、`SparseMatrixPCA`、`RBFLogic`、`TwistSwingLogic`、`PatchBlendModel`、`RigCalibrationCore/GeneCode`、`RigMorphModule`、`RigLogic`），但所有拓扑、骨架、区域权重、测量轮廓和控制曲线图均通过 `ArchetypeSpec` 外部声明，可任意替换为你的私有数据。

## MetaCha 标定与训练

[MetaCha MCP 使用与验证](docs/metacha-mcp.md) 支持在运行中的 Studio 内查询、批量捏形、重载训练结果、导出与恢复角色、编辑标定资产。浏览器共享当前角色，负责三维视觉复核和交互测试。

[`/metacha-creature-calibration`](skills/metacha-creature-calibration/SKILL.md) 位于同一个 Git 仓库，拥有独立的 Python 包、命令行、标定编辑器和测试。可以单独复制整个 [Skill 目录](skills/metacha-creature-calibration) 并安装。它负责区域与骨骼标定、蒙皮检查及身脸配准审查。已有绑定直接使用，局部缺骨时只补对应部位，例如 SMAL 头部的 20 根带权重贴表骨。裸网格初始绑定是可选步骤。MetaCha 负责训练、测量和捏形。

从源码运行时，准备步骤优先使用仓库内的 Skill。已安装的训练器也可以只接收 [文件包](skills/metacha-creature-calibration/references/handoff.md)，训练和捏形都无需安装 Skill。以下命令在项目根目录执行。

```shell
python -m pip install -e ".[datasets,dev]"
python -m scripts.train_metacha prepare --profile anny
python -m scripts.train_metacha prepare --profile smal --smal-dir data/SMAL
```

分别打开 `outputs/metacha/<profile>/calibration/{body,face}/report.html`，按 [审查步骤](skills/metacha-creature-calibration/SKILL.md) 记录身体和头部的实际证据。源码工作区可用 `python -m openhuman.calibration review 报告目录 "实际审查证据" PASS`。修改过的身份或原型用 `python -m scripts.train_metacha calibrate --profile 名称` 重建报告并重新复核。

两份审查通过后，训练器检查 `metacha.pair/1` 清单及输入指纹。在单独训练机上可将整个标定目录放到 `outputs/metacha/<profile>/` 后从这一步开始。

```shell
python -m scripts.train_metacha train --profile anny
python -m scripts.train_metacha train --profile smal
python -m openhuman.studio_app.server
```

训练后分别执行 `python -m scripts.validate_metacha outputs/metacha/anny` 和 `python -m scripts.validate_metacha outputs/metacha/smal`。`qa/identities.json` 记录各身份的逐坐标重建均方根误差（毫米），`qa/endpoints.json` 记录单项边界、镜像与单侧编辑的几何质量、贴表漂移和面部区域外位移。[区域 PCA 筛选与组合验证](docs/metacha-validation.md) 说明能量、可见位移、骨位误差与局部形变图的计算和复查方法。

打开 [MetaCha](http://127.0.0.1:8080/) 可切换已训练的模型，默认选择人体。进入“捏脸”可切换“区域手柄”和“精细点”。拖动修改平面位置，按住 Alt 调深度，Shift 微调。新版四足模型打开“骨架”，可查看头部核心骨、贴表定位的下颌和面部辅助骨。存在 Skill 时可在同一端口打开 [标定编辑器](http://127.0.0.1:8080/calibration)。独立运行标定页时执行 `metacha-creature-calibration studio --workspace .`。

[口腔、妆造与表情验证](docs/metacha-materials.md) 说明 ANny 牙列配准、独立头部标定、表情编译和走跑回放。加载匹配的头部绑定后，在“捏脸”视口点“表情测试”预览当前角色。批量检查可用 MCP 工具 `studio_expression`。

## 目录结构

- `openhuman/core/` — 通用可微 Rig 内核（`OpenRigLogic`、`BodyModel`、`PatchBlendModel`、`JointEstimator`、`SparseMatrixPCA`、`GeneCodeCalibrator`、`VolumetricGridMorpher`、`deformation_transfer`）
- `openhuman/datasets/` — 统一数据集协议、`CustomFolderLoader`（私有数据目录接入）、内置合成基准数据集、`ICTFaceKitAdapter`（USC ICT-FaceKit）、`AnnyBodyAdapter`（Naver Apache-2.0 MakeHuman）
- `openhuman/trainer/` — `BodyTrainer`、`ReverseRigCompiler`（逆向 RigLogic 编译器：1-way/2-way/3-way PSD + Inverse-LBS 残差 Blendshape + 可选 ML 层）、`FaceTrainer`
- `openhuman/conformer/` — 任意输入 Mesh 粗到细可微配准（`BodyConformer`、`FaceConformer`）
- `openhuman/rigger/` — `CharacterEditor`（捏体/围度反解/捏脸 Gizmo）、`RigRegenerator`（一键重生成 BindPose + 自适应蒙皮 + 自适应 RBF + GeneCode 标定表情 Rig + 附属件 3D 体素迁移）、`exporters`（`.openrig` + 标准带骨骼/蒙皮/MorphTarget 的 `.glb`）
- `openhuman/anim_driver/` — `CurvePlayer`（控制曲线实时驱动）、`RigLogicFitter`（可微逆向曲线求解）、`CurveRetargeter`（跨 Rig 控制曲线实时 MLP 重定向）
- `openhuman/studio_app/` — 独立于 UE 的 FastAPI + Three.js 3D 捏体/捏脸/表情播放与导出工具

## 快速开始

```bash
# 1. 安装（推荐使用带 CUDA 的 ml conda 环境）
pip install -e . --no-deps

# 2. 运行自动化单元测试 + 全链路测试
pytest -v

# 3. 一键跑通完整流程（训练 -> Conform -> 捏人 -> 重生成 Rig -> 动画驱动 -> 逆向拟合 -> 导出 .glb/.openrig）
python scripts/run_full_pipeline.py

# 4. 启动独立 3D 捏体/捏脸 Web Studio（无需 UE）
python -m openhuman.studio_app.server --body-model outputs/demo_run/models/body_model --face-model outputs/demo_run/models/face_package
```

## 切换到开源真实数据集 / 自定义私有数据集

### 开源数据集一键拉取
```bash
# 人脸 + 53 FACS 表情（USC-ICT/ICT-FaceKit）
python scripts/fetch_open_datasets.py --dataset ict-facekit
python scripts/run_full_pipeline.py --face-source ict-facekit

# 人体 + 骨骼（Naver Anny / MakeHuman Apache-2.0）
python scripts/fetch_open_datasets.py --dataset anny
python scripts/run_full_pipeline.py --body-source anny
```

### 替换为你的私有自定义拓扑与骨架
按 `CustomFolderLoader` 目录规范准备：
1. `archetype/`（保存自定义 `ArchetypeSpec`：任意顶点数/面数、自定义 `SkeletonSpec`、自定义 `regions`、`measurements`、`RigSchema` 控制曲线图）；
2. `manifest.json` + 对应中性网格、可选多姿态 ROM 帧 / 表情网格；
3. 运行 `python scripts/run_full_pipeline.py --body-source custom --custom-body-dir <你的目录> --face-source custom --custom-face-dir <你的目录>`。
