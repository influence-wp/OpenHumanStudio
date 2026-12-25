# MetaCha 区域模式与形变验收

## 区域筛选

令 $X_r$ 为区域 $r$ 的中心化训练矩阵，每行对应一个身份。骨骼使用核心骨局部平移，体表使用扣除骨架影响后乘分区权重的顶点位移，面部使用去区域质心、按分区权重平方根加权的局部坐标。令 $X_r=U\Sigma V^\top$，$\sigma_i$ 为非增排列的奇异值。第 $n$ 个身份在第 $i$ 个方向的系数是 $U_{ni}\sigma_i$。该列系数的平方和为 $\sigma_i^2$。

默认筛选适用于自适应体表和面部。先求候选阶数，再按峰值筛选。

$$
k_r=\min\left\{k : \frac{\sum_{i=1}^k\sigma_i^2}{\sum_i\sigma_i^2}\ge 0.995\right\},\qquad
I_r=\{i\le k_r : \max_v\|b_{r,i,v}\|_2\ge L/1200\}.
$$

- 先在白化前的完整谱上求最小阶数。零方差区域不生成模式。骨架受标定的结构自由度约束，指定单轴骨长时仅在轴向子空间计量。全局耦合另有独立预算。
- $b_{r,i,v}$ 是模式改变一个标准差时顶点 $v$ 的位移。骨骼按静止旋转累积层级平移后乘身份蒙皮权重，体表按白化后的解码列计算，面部包含归一化分区权重与头颈附着衰减。$L$ 取原型身体或裁片的最大轴向跨度。
- 按身体或头部跨度 800 像素估算，3σ 对应的三维峰值门槛为 2 像素。实际可见度还取决于视角、遮挡、局部密度及安全行程。左右配对区域取可用列的交集。筛选、结构上限和镜像约束都可能使实际能量低于目标。
- `models/mode_selection.json` 记录筛选前的候选数、保留数、原始列号、能量占比和 1σ 位移。保留比例为 $\sum_{i\in I_r}\sigma_i^2 / \sum_i\sigma_i^2$。模型文件只存入选的解码列。界面模式编号从 1 开始，编辑键从 0 开始。

### 已审查的人体配置

若目标资产的 `registration.json` 声明 `body_pca`，体表按目标分区上限 $c_r$ 与非退化秩截断。令 $w_{rv}$ 为归一化分区权重，$L_r$ 是满足 $w_{rv}\ge \tfrac12\max_v w_{rv}$ 的顶点在三个坐标轴上跨度的最大值。骨骼和体表按区域尺度复核，面部沿用默认筛选。

$$
k_r=\min\{c_r,\#\{i:\sigma_i^2>10^{-12}\sigma_1^2\}\},\qquad
\max_v\|b_{r,i,v}\|_2 \ge \frac{L_r}{6\cdot1600}.
$$

上式中 $k_r$ 是体表候选数。峰值条件对应分区占屏 1600 像素时，线性模式从 $-3\sigma$ 到 $+3\sigma$ 至少约 1 像素的三维位移。骨骼秩由标定的核心骨、轴向自由度及非零方差决定。真实滑杆范围与可见性另测。

| 输入 | 身体骨骼 | 身体体表 | 身体 Raw | 全局 | 面部 PCA |
| --- | ---: | ---: | ---: | ---: | ---: |
| 人体参考资产 | 50 | 379 | 429 | 15 | 单独统计 |
| ANny 候选 | 50 | 379 | 429 | 15 | 117 |
| SMAL 候选 | 63 | 189 | 252 | 38 | 126 |

参考统计来自本地 Humanoit 角色包的身体形态资产。ANny 在标定阶段按自身 27 个体表区及 16 个骨骼区声明容量，训练器不读取参考包。SMAL 按自己的 22 个体表区、17 个骨骼区自适应选择。表格不包含测量、区域手柄或精细点。

## 中性体骨架与网格

在列向量约定下，$J$ 为骨数，$V$ 为顶点数，$p$ 为骨骼列数，$q$ 为体表列数。$r=(r_j^\top,r_s^\top)^\top=A g+u$，其中 $r_j\in\mathbb R^p$、$r_s\in\mathbb R^q$，$g$ 为全局系数，$A$ 将其展开为 Raw，$u$ 为局部调节量。全局系数不重复计入 Raw。仅核心骨局部平移参与骨骼 PCA，依赖骨按标定规则编译到已有列，贴表骨不增加列。

令 $T_{ik}\in\mathbb R^3$ 为第 $k$ 个单位骨骼系数引起骨 $i$ 的静止局部平移变化。$\pi(i)$ 为父骨，$R_{\pi(i)}$ 为父骨的静止世界旋转。展开前向运动学，静止旋转不随身份改变，故

$$
\Delta j_i=\Delta j_{\pi(i)}+R_{\pi(i)}\sum_{k=1}^p T_{ik}r_{j,k},
\qquad
K_{ik}=K_{\pi(i),k}+R_{\pi(i)}T_{ik}.
$$

根的虚拟父骨取 $K=0,R=I$。按骨、坐标依次堆叠得 $K\in\mathbb R^{3J\times p}$。对顶点 $v$，固定旋转下骨 $i$ 的新旧绑定变换之积仅含平移 $\Delta j_i$。身份蒙皮权重 $w_{vi}$ 满足 $\sum_i w_{vi}=1$，线性混合蒙皮因此化为

$$
\sum_i w_{vi}(\bar x_v+\Delta j_i)
=\bar x_v+\sum_k\underbrace{\left(\sum_iw_{vi}K_{ik}\right)}_{(B_j)_{vk}}r_{j,k}.
$$

记 $B_s$ 为剥离骨架影响后训练的体表基，$d_f$ 为已乘头颈附着权重的面部增量，$d_c$ 为核心骨位置校准量。静止体表与核心骨共用同一组骨骼系数，

$$
x=\bar x+B_j r_j+B_s r_s+d_f,\qquad
j_c=\bar j_c+K_c r_j+d_c.
$$

$\bar x,\bar j$ 为训练均值。$d_c$ 描述绑定点的偏移，不再施加一次蒙皮。依赖骨同批从当前驱动关节读取，贴表骨最后读取对应顶点。全部点统一减去脚底高度、乘整体尺度。这样一个单独的骨骼命令在去掉整体平移和缩放后，核心骨位移应为 $K_c\Delta r_j$。

### 与参考流程的差异

本地 UE 5.9 的 `BodyShapeEditor.cpp` 在普通中性体求值中用骨骼列更新核心骨。手足体积拟合属于目标拟合路径。Humanoit 的 `shape.js` 与 `bind.js` 也将骨骼列与体表列分开，并一次性计算依赖骨。可核对的是推理流程和参考资产维数，无法从资产确定原厂训练集、损失函数或筛选阈值。

1. **校准与体表跟随**。令 $H_i$ 为由训练集拟合的邻近顶点非负权重，和为 1。先在训练身份上比较 $H_i x$ 与结构解的关节三维均方根误差。去除无改善的关节及不合格分支的祖先。仅保留标定指定分支或误差至少减半的候选。校准身份时固定 $d_i^0=H_i x^0-j_{i,\mathrm{FK}}^0$，平均形态取零。只有在训练预设的体表与面部端点测试中减少越界次数的候选才令 $f_i=1$，其余为零。对未缩放、未贴地的坐标，

$$
d_i=d_i^0+f_i H_i[B_s(r_s-r_s^0)+d_f-d_f^0].
$$

   差分不含 $B_j$，因而不会用表面回归覆盖骨骼命令。未入选的核心骨取 $d_i=0$。`models/bind_fit.json` 记录各候选的训练误差和越界计数。
2. **偏轴辅助骨**。参考按 $P'=M_{jj}^{\top}P$ 组合绝对位置。对标定明确指定跟随关系的辅助骨 $h$，令 $m_h$ 为对应权重列，$P_0,P$ 表示按行存储的平均与当前关节坐标。保持原始偏轴量 $b_h=P_{0,h}-m_h^\top P_0$，得到

$$
P'_h=P_{0,h}+m_h^\top(P-P_0)=m_h^\top P+b_h .
$$

   当 $b_h=0$ 时退化为原式。该项只修正静止位置，联动比例不变。没有跟随声明的既有矩阵沿用原式。校准偏移与上述跟随均用于中性体编辑，不涉及姿态驱动。

## 身份拟合与交互

令 $B=[B_j,B_s]$，$E$ 为左右对称编辑量到完整界面参数的展开矩阵，$T=[A,I]E$。$X$ 为目标顶点相对均值的位移，$J$ 为目标核心骨位移，二者均扣除沿竖轴的顶点平均移量。对解码矩阵每列做相同处理。$W$ 在头部取 $1-\alpha_v$，其余为 1，$\alpha_v$ 为附着权重。记 $T_j$ 为 $T$ 的骨骼行。

全局耦合矩阵的保留方差小于 99.5% 时求解

$$
D=\begin{bmatrix}WBT\\ K_c T_j\end{bmatrix},\qquad
y=\begin{bmatrix}WX\\J\end{bmatrix},\qquad
z^*=(D^\top D+10^{-4}I)^{-1}D^\top y .
$$

该式由 $\nabla_z(\|Dz-y\|_2^2+10^{-4}\|z\|_2^2)=0$ 得到。没有骨骼观测时省略下块。全局保留率达到阈值时只拟合全局系数，改用 $D=BA$、$y=X$ 与 $10^{-6}$ 的正则系数。该保留率按标准化局部系数计算，与顶点能量不同。

若独立面部分区投影在接触面产生穿插，离线拟合在已保留的分区平移和 PCA 系数内求联合增量。$D$ 为分区拼接后的顶点解码矩阵，$e$ 为目标与当前顶点之差，下标 $C$ 选出穿插涉及的顶点坐标，$\lambda$ 为其附加权重。

$$
\begin{aligned}
\delta^* &= \arg\min_\delta \|D\delta-e\|^2 + \|\delta\|^2 + \lambda\|D_C\delta-e_C\|^2,\\
(D^\top D+I+\lambda D_C^\top D_C)\delta^* &= D^\top e+\lambda D_C^\top e_C.
\end{aligned}
$$

依次尝试 $\lambda=10,100,1000$，只有消除检测到的穿插才接受，最后在身脸合并后的网格上独立验收。留出身份只做投影与检查，不参加训练。

区域手柄移动分区。精细点以标定顶点为中心，用 $w(t)=(1-t)^4(4t+1)$，$t=\min(1,d/R)$，按三维距离 $d$ 和影响半径 $R$ 分配位移。令 $L$ 为头部跨度，$s$ 为到最近精细点的距离，$R_0=\operatorname{clip}(3s,0.095L,0.24L)$。用第 18 个邻近顶点距离 $d_{18}$ 估算两圈网格的半峰范围，$R=\max(R_0,\min(d_{18}/0.31,0.55L))$。网格点数不足时取最远邻点。调节行程仍按 $0.22R_0$ 计算。镜像编辑校正两侧影响重叠。浏览器拖动时根据局部方向预览，松手后由服务端求解并校验。组合超限时可沿本次改动回缩，已有锁定项保持不变。预览和端点抽样均不能证明任意连续路径安全。

## 验收与旧目标回放

对不共享顶点、相互跨过对方平面的三角形，将各自的平面截线投影至交线绝对分量最大的轴，得到区间 $[a_i,b_i]$。令 $\ell=\min(b_1,b_2)-\max(a_1,a_2)$。当 $\ell>10^{-6}\max_i(b_i-a_i)$ 时记录穿插。这包含两个镜像三角形的截线端点均落在边上的情形。纯点接触、共面重叠、共用顶点不计入此指标。

单项标定按 25%、50%、75%、100% 采样，再对第一个不通过的区间二分，保留余量。复查分两步。

1. 固定旧版 `qa/endpoints.json`，按原预设、镜像状态和数值重放有效测量、手柄与精细点。缺失、拒绝、回缩不能计作原值通过。重新训练后编号对应的 PCA 方向可能变化，另做分区对照。
2. 按候选范围复查每个控制及组合。新端点通过不能推出旧目标仍可达。组合测试将原值通过、回缩后通过与最终失败分列。任一模型出现明确退步时，保留原版与可重放的失败输入。

### 向已训练模型增加编辑点

当且仅当面部拓扑、附着、分区和对称映射一致时，可在不改 PCA 列的情况下接入审查过的手柄、精细点和新增控件范围。先保存旧版 `qa/endpoints.json`。以下命令的 `--reviewed` 指向同时包含 `dataset/` 和 `calibration/` 的目标标定目录。

```powershell
python -m scripts.prepare_studio_controls outputs/metacha/anny --reviewed reviewed/anny --baseline regression/anny/endpoints.json
```

输出 `models/studio_controls.json` 绑定当前训练文件的指纹，`qa/added-intervals.json` 记录新增范围。用 `studio_reload` 重载后复查端点。如更换拓扑，重新标定。口腔附着及动画使用[单独的绑定验证](metacha-materials.md)。

## 复查命令

在仓库根目录执行。将 `anny` 替换为 `smal` 可检查四足模型。

```powershell
$root = "outputs/metacha/anny"
python -m scripts.compare_metacha_pca $root --energy .98 .99 .995 .999
python -m scripts.validate_metacha $root
python -m scripts.compare_metacha_binding $root --levels .5 1
python -m scripts.validate_metacha_edits $root --suite singles --matrices-every 83
python -m scripts.validate_metacha_edits $root --suite pairs --levels .5 --fit --matrices-every 500
python -m scripts.validate_metacha_edits $root --suite sampled --levels 1 --fit
python -m scripts.validate_metacha_edits $root --suite mixed --levels .5 1 --fit
python -m scripts.validate_metacha_edits $root --suite replay --source "$root/qa/mixed.jsonl" --failures-only --matrices-every 1
python -m pip install moderngl
python -m scripts.render_metacha_controls $root --query face/nose_tip/ --out "$root/qa/nose"
```

对照旧版需事先保留其端点文件。在本例中，`$baseline` 指向旧版导出的固定人体目标，`$root` 指向候选人体模型。可单独运行第一条做严格求解检查，第二条在此基础上增加绑定、网格和关节检查。

```powershell
$baseline = "regression/targets/anny.json"
python -m scripts.check_metacha_regression $root --source $baseline --out "$root/qa/compatibility.json"
python -m scripts.validate_metacha_edits $root --suite regression --source $baseline --matrices-every 29
```

- 比较工具只用已审查的数据，分档训练到临时目录，在 `pca_comparison.json` 比较保留量、训练与留出样本几何失败数及留出重建误差。正式训练还需做关节拟合与区间标定。
- `qa/identities.json` 区分原始关节位置误差、原始辅助骨偏离跟随规则的距离、解码后的跟随误差与贴表漂移。前两项描述数据拟合，后两项检查绑定。关节误差统计三维距离，顶点重建误差按坐标计算。
- `singles` 覆盖所有预设的非零端点、内部采样、双侧与单侧。`pairs` 在平均预设、镜像关闭时枚举每对不同控件，每个强度按固定种子选一组方向。`mixed` 在各预设交叉使用测量、骨骼、体表、面部和精细点。记录中 `requested_flags` 是原始请求的失败原因，`fraction` 是实际接受比例，`flags` 是最终问题。按需用 `--presets mean` 限定预设。旧模型编号不保证对应同一方向，回放前核对控制键。
- 渲染工具需要 OpenGL 3.3，默认离线输出平均形态全部单侧控制的对照图和 `list.json`。每行从左到右为下限、基准、上限和两端之间的位移热图。除整体尺度外，对照图先对齐根关节高度，消除脚底贴地导致的整身平移。热图逐行归一化，跨行比较应读毫米数。
- `list.json` 的 `visible` 对 PCA 的实际两端做投影复核。以原型对应的预设身体或头部跨度为 800 像素，在俯仰角 0°、±45° 各采样 8 个方位。对基准网格做深度测试，至少一个邻接三角形可见的顶点参与统计。`peak_px` 是所有视角中最大的屏幕位移，`views_above_px` 是含至少 1 像素位移的视角数，`vertices_above_px` 是单个视角中达到该位移的最大顶点数。`regional` 按半峰权重区域的跨度对应 1600 像素复测身体局部模式。统计不含光照、材质和变形后的二次遮挡。
