# ANny 口腔、材质与表情验证

## 验证入口

在 [MetaCha](http://127.0.0.1:8080/) 选择“人体 · ANny → 捏脸”。“眼睛”控制虹膜、瞳孔和眼白，“牙齿”控制牙冠、牙弓、咬合和釉质。牙列视角的开合量与显示舌头开关只改变检查视图。妆造面板提供皮肤、眉毛、眼妆、唇妆和头发等选项。

右上角“表情测试”在当前中性形态上播放 73 个采样点，首尾均为中性，24 帧/秒。顺序为眨眼、微笑、张口、下颌保持张开时闭唇、伸舌、复位。Esc 中断。主页面保留中性参数、版本和撤销记录。批量验证用 [MCP 接口](metacha-mcp.md#表情与中性形态)。全身动作通过文末的离线工具播放。

仅向有匹配表情资产的拓扑提供此入口。SMAL 继续使用自身的面部标记与贴表骨。人类下颌、牙位、固定顶点索引和 52 个通道均不自动套到四足模型。

## 身份训练与表情绑定

当前 [ANny](https://github.com/naver/anny) 配置的紧凑拓扑有 13,718 个顶点，包含眼球、口腔内壁和舌。完整拓扑中的上、下牙辅助点用于配准。实际牙列取自 [MakeHuman CC0 系统资产](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) 的 `teeth_base.obj` 和 `teeth_base.mhclo`。按原有三点权重、偏移与尺度配准，细分一次，调整牙弓与原生舌的间隙。成品含 32 颗独立牙冠及连续牙床和腭部，14,824 个顶点、28,480 个三角面。该资源为美术模型，无医学扫描精度。

当前样本没有逐身份配准的牙列真值。保留已审查的中性身脸 PCA。单独重做头部绑定标定，重新拟合 [Faceunits 01](https://static.makehumancommunity.org/assets/assetpacks/faceunits01.html) 通道。牙齿作为头部的附着网格参与求值。若新样本改变原始身脸拓扑、身份目标或区域权重，须重新标定相应的身份包和模型。单独变更口腔网格、配准或权重时重做头部绑定审查与表情编译。

### 中性配准

令 $p_i,q_i\in\mathbb R^3$ 为参考和已编辑的 418 个内壁点。对第 $k$ 轴，最小化 $\sum_i(q_{ik}-s_kp_{ik}-o_k)^2$。先对 $o_k$ 求导得到 $o_k=\bar q_k-s_k\bar p_k$，再代回对 $s_k$ 求导得到

$$
s_k=\frac{\sum_i(p_{ik}-\bar p_k)(q_{ik}-\bar q_k)}
           {\sum_i(p_{ik}-\bar p_k)^2},\qquad S=\operatorname{diag}(s_1,s_2,s_3).
$$

加上 226 个中性舌点后，令 $P_i=(1,p_i^\top)$，$d_i=S^{-1}(q_i-o)-p_i$，矩阵 $D$ 的第 $i$ 行为 $d_i^\top$。取一次径向基函数 $\phi(r)=-r$，$K_{ij}=\phi(\|p_i-p_j\|_2)$。插值条件和仿射矩约束给出

$$
\begin{bmatrix}K&P\\P^\top&0\end{bmatrix}
\begin{bmatrix}W\\A\end{bmatrix}=
\begin{bmatrix}D\\0\end{bmatrix},\qquad
f(x)^\top=\sum_i\phi(\|x-p_i\|_2)W_{i,:}+(1,x^\top)A .
$$

牙列点 $x$ 在当前身份的位置为 $S(x+f(x))+o$。实现预计算间距至多 6 mm 的格点权重，格内三线性插值。每次接受新捏形后重建中性附着。播放时固定附着，运动的舌头不再改变牙齿位置。

### 表情与蒙皮

以 ANny 完整骨架为源，跳过无权重的构造节点，保留有权重的后代及其最近有效祖先。头部绑定 32 骨包括原有头和双眼、下颌与 28 根 `bd_` 辅助骨。与 104 骨中性骨架合并后为 $104+32-3=133$ 骨。中心关节、局部参考位置、蒙皮权重和表情余量随当前角色重新绑定。

设 $p_i$ 为下牙辅助点相对下颌枢轴的坐标，$q_i$ 为动作后对应点。求 $\min_{R\in SO(3),t}\sum_i\|Rp_i+t-q_i\|^2$。消去 $t=\bar q-R\bar p$ 后最大化 $\operatorname{tr}(RH)$。对 $H=\sum_i(p_i-\bar p)(q_i-\bar q)^\top=U\Sigma V^\top$ 做奇异值分解，有

$$
R=V\operatorname{diag}(1,1,\det(VU^\top))U^\top.
$$

上牙冠刚性跟随头骨，下牙冠刚性跟随下颌。仅连续软组织在上下颌之间平滑分权。眼球方向用同样的刚体拟合，眨眼依据当前睑裂宽度和高度计算。

沿用项目的 OpenRigLogic，按 GUI、Raw、乘积通道（PSD）、骨骼和形态增量、蒙皮的顺序求值。参考 [Epic 的 Rig 定义与运行说明](https://dev.epicgames.com/documentation/metahuman/metahuman-dna-rig-definition-and-rig-operation)。不依赖 UE 二进制或角色 DNA。下式为此资产的通道映射和拟合参数。

- 令 $a,l,r,t,c$ 分别为张口、左移、右移、伸舌、闭唇的输入幅度。使用 $a'=\max(a,0.06|l-r|,0.8t)$ 为侧移和伸舌留出开口。闭唇独立输入按可用开口归一化，$c'=\min(1,c/\max(a',10^{-6}))$，实际闭唇乘积为 $a'c'$。舌尖的额外抬升项正比于 $t-t^2$，两个端点均为零。
- 令 $B$ 为顶点对辅助骨的权重矩阵，$D$ 为扣除下颌刚性运动后的目标位移。以 $\|BX-D\|_F^2+0.05\|X\|_F^2$ 拟合辅助骨平移，梯度为零得到 $(B^\top B+0.05I)X=B^\top D$。按父子关系将世界平移转为局部平移。保留残差 $D-BX$，不能将其再完整施加一遍。
- 令 $m_v$ 为顶点 $v$ 在下颌子树的总权重。张口量 $a'$ 对蒙皮前增量的旋转作用为 $L_v=(1-m_v)I+m_vR(a')$。扣除已随下颌旋转的辅助骨贡献后，对剩余位移应用 $L_v^{-1}$。用接近零、半开、全开三点拟合二次项，混合项通过 PSD 表达。牙列不使用表情形态增量。
- 最终对身脸、眼球、舌和牙列统一执行一次线性混合蒙皮。CMU 步行与跑步首帧用于校准，按目标肢段长度分配旋转，按实际手腿间距给整个片段一个固定肩部偏角。手指根部及拇指轨迹按指节分摊，无法恢复每根手指的独立细节。此处理仅用于动作重定向，不写入身份模型或标定 Skill。

## 复现与检查

在仓库根目录执行。运行已编译的绑定无需 ANny、标定 Skill 或视频编码依赖。准备资产需要 ANny。录制 MP4 需要 Playwright 和可用的 Chromium 浏览器，Windows 默认 Edge。可选的 `geometry` 加速三角形检测。

```powershell
python -m pip install -e ".[datasets,motion,geometry]"
python -m pip install "./skills/metacha-creature-calibration[anny]"
```

仓库随附已配准的口腔、UV 和材质。只有从解包后的 MakeHuman 系统资产重新制作时才运行 `python -m scripts.prepare_anny_materials <系统资产目录> --dest <新输出目录>`，输出的 `core/assets` 与 `studio_app` 应成套使用。材质包含 MakeHuman 皮肤、眉毛、虹膜、睫毛、牙列及短发/齐耳发片，口腔、眼睑、唇和散射遮罩取自 ANny 所含的 MPFB 数据。WebGL 采用区域材质、粗糙度、散射近似和发片。与 [MetaHuman 材质](https://dev.epicgames.com/documentation/metahuman/materials-and-textures) 的实际着色器、毛发与动态细节仍有差异。

**生成绑定。** 将 `$review` 设为新目录，用 [Skill 交接规范](../skills/metacha-creature-calibration/references/handoff.md#可选的头部绑定) 核对图像和数据。先完成独立审查再编译。下游只读取交付文件。

```powershell
$review = "outputs/qa/anny-head"
python -m metacha_creature_calibration bind-head openhuman/core/assets/hm08-mouth.npz $review
```

**编译与中性检查。** 以下命令假定该报告已有人工作出的有效审查结论。建议先在验证目录生成候选，确认后再将 `head_rig.npz` 放到匹配的 `anny/models/`，调用 `studio_reload`。编辑器依据绑定文件与角色版本刷新表情。

```powershell
$root = "outputs/metacha"
$qa = "outputs/qa/anny-motion"
$rig = "$qa/head_rig.npz"
python -m scripts.compile_metacha_face --reviewed $review --out $rig
python -m scripts.check_metacha_mouth "$root/anny/models" --endpoints --mixed 64 --facial --output "$qa/neutral.json"
python -m scripts.check_metacha_motion "$root/anny/models" --rig $rig --stress --probe --output "$qa/curves.json"
python -m scripts.render_metacha_motion $root --rig $rig --probe --stills 5 19 42 58 --output "$qa/probe.mp4"
```

**实录复测。** `$clips` 指向本地动作目录。每个 `--body` 按出现顺序与一个 `--face` 配对。脚本从校准帧后的第一帧开始，按身体时间线线性采样表情，超出表情时长保持末值。身体与面部来自独立录制。可传 `--edit 角色目录/edit.json` 验证导出的中性角色。使用 `--preset female` 等选项时仅测试相应预设。默认逐个检查所有预设。

```powershell
$clips = "data/motion"
$faces = @("--face", "$clips/Take 001 Human.anim", "--face", "$clips/hello.arkit.csv")
$body = @("--body", "$clips/35_01.bvh", "--body", "$clips/35_17.bvh")
python -m scripts.check_metacha_motion "$root/anny/models" --rig $rig @faces --stress --probe --output "$qa/face.json"
python -m scripts.check_metacha_motion "$root/anny/models" --rig $rig @faces @body --output "$qa/body.json"
python -m scripts.render_metacha_motion $root --rig $rig @faces --title "表情捕捉" --title "语音口型" --output "$qa/face.mp4"
python -m scripts.render_metacha_motion $root --rig $rig @faces @body --fps 30 --title "步行" --title "跑步" --output "$qa/body.mp4"
```

| 原始数据 | 本次使用的输入 | 采样 |
| --- | --- | --- |
| [AR-FaceTracking-Reference](https://github.com/egilpaulsen/AR-FaceTracking-Reference/tree/c585aeb5b3a32bc5cc845e8f89b45b5a0fd5ec3f/Assets/Animation) | `Take 001 Human.anim` 的表情数值曲线 | 24 Hz，80 帧 |
| [OpenFaceFX 口型样例](https://github.com/OpenFaceFX/OpenFaceFX/tree/7333dc2ffa844e8b3efdecdcfdc813162aea673a/integrations/unity/com.openfacefx.runtime/Samples%7E/RocketboxARKit) | `hello.arkit.csv` | 60 Hz，133 帧 |
| [CMU 动作库](https://mocap.cs.cmu.edu/) 的 [BVH 版本](https://github.com/una-dinosauria/cmu-mocap/tree/09a07f54f3bbb58797325f009282d0b2048a2871/data/035) | `35_01.bvh`、`35_17.bvh` | 约 120 Hz，去校准帧后分别为 358、167 帧 |

仅使用动作通道。原始录制、场景与源角色不打包。离线渲染经隔离 Studio 的实际 WebGL 页面输出静音视频，不改常驻应用状态。导出视频按目标帧率抽样，验收基于原始采样。复用第三方资产前核对各自来源与使用条件。

## 如何读报告

- `controls` 包括中性和 52 个满幅单通道。`stress` 加入每个通道 10% 至 90% 的中间值及 104 个联动姿态。`probe` 与页面测试一致。同步报告也包含独立表情，合计时只额外计入名称中带 `.bvh+` 的条目。
- `mouth` 统计牙冠、连续牙床、腔壁、舌和外表面之间非相邻三角形的有效交叉。同弓牙根嵌入牙床属于设计连接。`skin` 使用中性求解器的网格检查，排除预期的眼球接触。两类可能重叠。共面贴合和采样帧之间的短时接触没有被排除。
- 对牙冠顶点 $x_v$，绑定骨 $j$ 的世界矩阵为 $G_j(t)$。误差为 $\max_v\|x_v(t)-G_j(t)G_j(0)^{-1}x_v(0)\|_2$，矩阵乘法使用齐次坐标。`rigid` 阈值为 0.002 mm。该指标衡量牙冠相对绑定骨的漂移。
- `closed_midline_gap_mm` 是闭唇姿态中上下唇指定点沿 Y 轴的有符号距离。`max_lower_lip_edge_ratio` 是下唇中线 6 段边长相对中性值的最大比。二者为诊断量。复核时还需看侧面口型、唇缘、唇颏沟、眼睑和舌尖。单次通过只覆盖被测姿态。
