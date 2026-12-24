# 未知角色的视觉标定

1. 运行 `cal views mesh.obj work --up Y`。支持 Y、Z 向上。观察 overview.png 的两行视图，顺序为 front、back、left、right、top、bottom、oblique、below。名称表示相机位置，先辨认真实朝向。每张原图每栏 448×448，左上角为原点。概览缩放过，不直接取点。
2. 根据视图列出主体、支撑链、重复结构、刚性附属和软组织。六足保留六条腿，翼膜与翼骨分开，连续尾巴按曲率与动作需求划段。用至少两个相对方向在同一截面的两侧取点，避免都落在近侧表面。遮挡时换视角。用 `cal pick mesh.obj work front 224 224` 核实面、顶点和世界坐标。不要假定两个视角的像素相同。
3. 自行写出父节点在前的标注 JSON。以下仅表示格式，像素必须从当前图片测量。

```json
{"symmetry":"asymmetric","joints":[
  {"name":"base","region":"trunk","points":[["front",220,220],["back",228,220]]},
  {"name":"tip","parent":"base","region":"tip","owner":"trunk","points":[["front",224,100],["back",224,100]]}
]}
```

4. 运行 `cal generate mesh.obj work landmarks.json`。候选在 work/candidate。关节中心取同截面采样点均值。按网格边最短路分配软权重，以相同 region 合并体表区。owner 指定平移归属，默认取父节点所在区。默认生成 Core 候选，不凭静态外观编造辅助骨。每个网格连通分量都需要种子。若网格逐面拆点，应先确认哪些点应焊接并保持各训练样本拓扑一致。
5. 复核 candidate/views。多图出现结构矛盾时修订标记后重跑，保留版本。检查候选是否确实位于关节中心，分区是否跨越相邻附肢。仅确认 X 镜像时使用 bilateral，同时声明双向 mirror 和 region_mirrors。其他重复结构可保留独立通道。
6. 通过候选检查后，把原型的两个 archetype 文件复制到新数据集的 archetype/ 下。不可从单一静态网格复制身份凑训练集。真实动作和绑定数据可用于修正主轴、依赖骨和蒙皮。
