# 身体与头部数据交接

## 生成或导入

在工作区运行一条相应的命令。每个输出根目录独立，包含数据、两份审查及配对清单。

```shell
metacha-creature-calibration paired outputs/anny --profile anny
metacha-creature-calibration paired outputs/smal --profile smal --smal-dir data/SMAL
metacha-creature-calibration paired outputs/custom --dataset registered
```

- 默认 ANny 采样 216 个中性身份，192 个用于训练，24 个留出。要求安装 ANny 及其所需数据。
- SMAL 读取用户提供的 `smalV1.0.tgz`。玩具拟合参数和五类均值构成训练输入。同目录可选的各类 `*_results.tgz` 只用于留出复测。照片拟合参数无法提供精细表情真值。
- 自定义数据应先完成同拓扑配准，`registered/` 下含 `body/` 和 `face/`。每个目录有 `manifest.json`、`archetype/archetype_meta.json`、`archetype/archetype_geo.npz` 与清单引用的样本数组。格式见 [读写接口](../metacha_creature_calibration/datasets/base.py) 和 [原型结构](../metacha_creature_calibration/core/specs.py)。身体和头部各自的骨序要与其样本关节一致。可另带 `registration.json` 和独立的 `validation/`。样本长度单位为米。
- 双方身份 ID 和顺序完全一致，头部用 `body_vertex_indices` 指向身体顶点。按映射取出的三角形须相同，每个身份的头部仅允许相对身体有常量平移。所有 `attachment_weights` 在 [0, 1] 内，切口权重为零。分区、关节和标记应来自目标结构。
- 重新检查现有副本时，明确传入 `cal paired outputs/custom --dataset outputs/custom/dataset`。其他已有数据目录不自动覆盖。修订原型后要重新核对全部样本与头部映射。

## 局部补骨

SMAL v1.0 保留原始 33 个关节，包括 `head` 和 `jaw`。在头部裁片上补 8 对左右贴表骨（眉、上下眼睑、眼表、耳、颊、吻垫、嘴角）以及鼻尖、上下唇和颏部 4 根中线骨。下唇和颏部跟随 `jaw`，其余跟随 `head`。眼表是连续网格上的锚点，不能当成独立转动的眼球。

- 新增骨使用 `bd_` 前缀。沿网格边计算距离，在原父骨的影响范围内分配真实蒙皮权重。身体和裁片使用相同的局部权重。身份形变使用独立的 `identity_weights`，贴表骨不参与结构模式估计。
- 身体和头部各自记录 `surface_joint_vertex_map`。同名贴表骨的父骨名和锚点必须匹配，头部顶点通过 `body_vertex_indices` 映射。训练及留出样本的关节位置取对应样本的锚点坐标。
- 对照三层骨架及侧面口鼻视图，检查眼睑、唇部、口角和耳部。复核权重的局部性、左右匹配、归一化及编辑后的锚点漂移。此步骤不生成表情曲线或动态修型。

## 审查和交付

分别检查 `calibration/body/report.html` 和 `calibration/face/report.html`。使用主流程规定的证据和结论分别执行 `cal review`。两份结论都有效才可以一起训练。记录运动风险和需要下游复测的部位。

保留以下相对位置交给训练器，整个目录可以移动。格式版本为 `metacha.pair/1`。

```text
<profile>/
  dataset/
    body/
    face/
    registration.json    可选
    validation/          可选，只供验证
  calibration/
    pair.json
    body/                原型快照、视图、report.json、report.html、review.json
    face/                同上
```

配对清单绑定身体、头部和配准元数据的内容指纹。两份报告里的 `bundle` 指向同一份清单，审查记录绑定各自的报告。指纹用于发现混用和过期数据，不提供审查者身份认证。训练器只需读取文件。验证命令 `python -m pytest -q tests` 可在已安装测试依赖的独立目录执行。
