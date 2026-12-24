# MetaCha 与标定 Skill 的工作边界

本仓库同时维护 MetaCha 和 `/metacha-creature-calibration`。两者共用 Git 版本历史，各自可以独立运行。以下规则适用于代码、文档、测试和后续任务。

- **标定 Skill** 的唯一源码目录是 `skills/metacha-creature-calibration/`。初始骨架、带权重的辅助骨、基础蒙皮检查、分区、标记、视觉与几何审查、标定编辑器和案例库归这里。整个目录复制出去即可安装、运行和测试。不得导入 `openhuman`、调用项目脚本、查找仓库父目录或依赖项目私有资产。外部数据与可选参考由调用方提供。保留辅助骨权重，摆姿只驱动主骨，不实现动态修型。
- **MetaCha** 负责读取并验证已审查的数据包、训练、捏体捏脸和运行时验证。不安装 Skill 也必须能完成这些操作。训练器和运行时不得导入 Skill、执行标定步骤或根据参考角色重建分区。新物种的骨骼分类、分区和局部模式配置来自目标资产。
- **交接** 使用 [版本化数据格式](skills/metacha-creature-calibration/references/handoff.md)。准备命令和标定页可通过可选适配器调用 Skill。不得靠共享内存对象、机器绝对路径或修改 `sys.path` 传递训练输入。不得为绕过审查而自动签发 PASS。修改交接格式时同步更新两端、文档和兼容性测试。
- **变更范围** 先判断问题属于标定、训练还是接口。单侧任务只改所属部分，涉及两端时说明原因并分别验证。`Character-Rig-Calibration` 仅供参考，不作为依赖、同步目标或第二个维护仓库。

## 验证

- 修改 Skill 时，在找不到 `openhuman` 的环境里单独安装 `.[test]` 并运行 `python -m pytest -q tests`。
- 修改交接或依赖时，在仓库根目录运行 `python -m pytest -q tests/test_calibration_boundary.py tests/test_calibration.py`。验证独立运行、已审查数据的接收，以及过期或混用数据被拒绝。
- 涉及实际绑定、分区或训练效果时，保留对应模型的几何指标和多视角复核结论。区分初始绑定、训练前标定和训练后捏形的验收结果。
