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
- 头部原型的 `landmarks` 用裁片顶点下标。可选的 `handle.<分区>` 为区域手柄，`detail.<分区>.<标签>` 为精细点。两层可共用一个顶点，同层不能重复。检查 [标记规则](editor.md) 和 `report.json` 的 `markers`。旧包没有这些键时仍可使用原有分区。修改标记后须重建报告、清单和审查记录。
- 重新检查现有副本时，明确传入 `cal paired outputs/custom --dataset outputs/custom/dataset`。其他已有数据目录不自动覆盖。修订原型后要重新核对全部样本与头部映射。

## 可选的头部绑定

安装 `.[anny]`。调用方提供已配准的 HM08 口腔资产，坐标为 Y 向上、米制。只适用于顶点映射和面序与 ANny 完全一致的输入。其他物种须使用自己的口腔配准。

```shell
cal bind-head 口腔资产.npz 新目录
```

输入 NPZ 含 `topology`（有序三角面转小端 uint32 后的 SHA-256）、`vertices`、`faces`、`tags`（下牙弓权重、沿牙冠的归一化高度、牙龈标志、牙位）、`tongue` 和 `cavity` 的身体三角面索引、`field_ids` 和对应中性点 `field_rest`。输入内容整体参与指纹。身体、口腔各自从 0 编号。

交付格式为 `metacha.head-binding/1`，与身体及面部身份数据包分开存放。输出 `head_binding.npz` 中 `names`、`parents`、`joints` 记录头、双眼、下颌和带权重的 `bd_` 辅助骨。坐标为中性世界位置，首骨父级为 −1。身体顶点沿用 `retained` 映射，`skin` 仅分配已有头部影响。牙列权重 `teeth` 的两列分别对应头骨、下颌。牙冠刚性跟随各自牙弓，连续牙床和腭部允许平滑过渡。`reference`、`helpers` 用于下游配准及拟合，`mouth` 为源资产指纹。

打开 `binding.png`，复核正侧骨点、分色牙弓、上下牙列及口腔剖面。对照 `report.json` 的 32 颗牙冠、舌部覆盖、权重归一化和牙列与口腔壁的交叉检查。用 `cal review 新目录 "具体几何指标和视图观察" REVIEW` 记录结论。审查通过才可改用 `PASS`。下游核对 `review.json`、报告、视图、绑定及输入口腔的指纹。此结论只适用于中性绑定，动画须另行验证。

## 局部补骨

SMAL v1.0 保留原始 33 个关节，包括 `head` 和 `jaw`。源数据的 `jaw` 固定在身体顶点 1771，按贴表骨交接，在裁片内重新索引。保留已有骨名、层级与权重。在头部裁片上补 8 对左右贴表骨（眉、上下眼睑、眼表、耳、颊、吻垫、嘴角）以及鼻尖、上下唇和颏部 4 根中线骨。下唇和颏部跟随 `jaw`，其余跟随 `head`。眼表是连续网格上的锚点，不能当成独立转动的眼球。

- 新增骨使用 `bd_` 前缀。沿网格边计算距离，在原父骨的影响范围内分配真实蒙皮权重。身体和裁片使用相同的局部权重。身份形变使用独立的 `identity_weights`，贴表骨不参与结构模式估计。
- 身体和头部各自记录 `surface_joint_vertex_map`。同名贴表骨的父骨名和锚点必须匹配，头部顶点通过 `body_vertex_indices` 映射。训练及留出样本的关节位置取对应样本的锚点坐标。
- 对照三层骨架及侧面口鼻视图，检查眼睑、唇部、口角和耳部。复核权重的局部性、左右匹配、归一化及编辑后的锚点漂移。此步骤不生成表情曲线或动态修型。

## 测量与骨架复核

在正面、侧面和斜侧面核对测量位置。青色闭环表示截面围度，橙色表示长度和宽度，粉色标尺只取指定轴向分量。边采样 `[i,j,w]` 对应 $w v_i+(1-w)v_j$。折线长度按实际采样点累加，描边抗锯齿不修改采样点。截面经过四肢内侧时可能出现凹口。

`registration.json` 可用 `conform_roots` 声明拟合新身份时允许优先评估的骨链根名。ANny 声明左右腕和足，范围含各自后代。省略时没有指定分支。必须使用目标骨架中的关节名。下游在训练集上比较位置误差，独立判断哪些关节需要校准。训练前核对这些分支、`joint_plan.followers` 指定的两端关节，以及辅助骨在绑定姿态下偏离两端连线的距离。

## 分区维数

已核对的 ANny 人体在 `registration.json` 中交接可选的 `body_pca`。其中 `global_modes` 为全局模式上限，`shape_limits` 按原型的全部体表区名给出上限。各值为正整数，镜像区域必须配对且等额。骨骼模式上限仍在身体原型的 `joint_plan.limits`，与末端关节归属一起审查。改动任一项都要重新标定和复核。

- 参考的身体 Raw 共 429 维。体表 27 区有 379 维，头部 1 维，颈、背、臀和腹股沟各 12 维，其余 22 区各 15 维。身体头部方向独立于面部裁片。
- 骨骼 16 区有 50 维。肩与骨盆各 3 维，颈和腹腰各 1 维。左右上臂、前臂、大腿和小腿各 1 维，每手 11 维，每足 6 维。全局 15 维映射到上述 Raw 空间。
- 这些数值只适用于此次解剖区和骨序对应的 ANny 模板。SMAL 及没有此字段的自定义数据保留自己的结构标定，体表维数由训练谱与可见度决定。模式数受有效秩限制，不能用常量补齐。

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
