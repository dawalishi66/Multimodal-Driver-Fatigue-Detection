# Multimodal Driver State Detection

面向本科生大创项目的多模态驾驶员状态检测工程。仓库同时支持两个相互独立的任务：

- **疲劳检测**：UL-DD，视频 + CAN，KSS 三分类。
- **分心检测**：DCPT，视频 + 音频，六分类（原任务01/03/04/05/07/08映射0–5）。

两个任务已各完成四种模型、三个随机种子的训练与验证，共 24 组。两项任务的共同测试集均已冻结。截至 2026 年 12 月 3 日归档，疲劳 CAN 单模态的三组正式测试已核验，其余 21 组待验收。轻量化是下一阶段工作。

仓库保存代码、配置、测试、实验规则和脱敏结果摘要。原始数据、完整特征、权重和逐样本预测存放在团队私有归档。

## 固定实验口径

| 项目 | 疲劳任务 | 分心任务 |
| --- | --- | --- |
| 数据集 | UL-DD | DCPT |
| 模态 | 视频 + CAN | 视频 + 音频 |
| 标签 | `low=0`：KSS < 4；`medium=1`：4 ≤ KSS < 7；`high=2`：KSS ≥ 7 | 固定六类，编号 0–5；`dcpt_video_6c_v1` |
| 公共样本 | 30 秒窗口，30 秒步长 | 一个原始名义 10 秒片段 |
| 内部时间结构 | 视频保留 6 个连续 5 秒子窗口 | 音视频保留真实时间支持区间 |
| 主评测 | 240 秒父区间 Macro-F1，同时报告 30 秒指标 | 原始片段 Macro-F1 |

详细约束见 [实验核心规则](docs/EXPERIMENT_RULES.md)；数据和特征格式见 [公共接口](docs/INTERFACES.md)。完整实验规范由项目负责人另行维护，仓库摘要不能覆盖其决定。

[阶段成果与结果](results/README.md)汇总了两项任务的模型对照、高疲劳漏判和已核验的 CAN 测试成绩。[R3 评测与验收](docs/R3_EVALUATION.md)说明评测入口、版本冻结和授权方式。

## 五人分工

| 成员 | 主要责任 |
| --- | --- |
| 邓金祥 | 疲劳视频预处理、既有成果适配、疲劳视频单模态基线 |
| 胡煦轩 | 分心音频预处理、分心音频单模态基线 |
| 陈星宇 | 分心视频预处理、分心视频单模态基线 |
| 饶棋涛 | 双模态 MulT 修改、简单融合对照与模型接口测试 |
| 李坤洋 | 疲劳 CAN、公共接口与评测、完整实验、仓库管理；项目总负责人 |

模块边界、交付物和 AI 协作方式见 [团队与 AI 指南](docs/TEAM_AND_AI.md)。
五人首次配置、Issue、分支、提交、PR、审核、实验版本和 AI 提示词见
[GitHub 仓库协作与 AI 开发总规范](docs/GITHUB_WORKFLOW.md)。

## 快速开始

要求 Python 3.10 或更高版本。在已激活的独立虚拟环境中执行；以下命令只安装轻量公共依赖并运行合成测试，不会下载数据或训练模型。

```bash
python -m pip install -e ".[dev]"
python scripts/check_repository.py
python -m pytest
```

CAN 基线开发需要 PyTorch 和训练辅助依赖。在已经安装适合本机的 PyTorch
之后执行 `python -m pip install -e ".[dev,train]"`；不要仅根据
`nvidia-smi` 显示的 CUDA 上限盲目替换已经验证可用的 PyTorch 构建。

验证 metadata 的单行命令（路径需替换为实际位置）：

```bash
python -m driver_state.validation.metadata --task fatigue --metadata path/to/metadata.csv --feature-root path/to/features --report path/to/validation_report.json
```

验证通过返回退出码 0，否则返回 1，并输出 JSON 报告。此工具只验证已实现的结构与特征检查，不能代替真实时间同步、数据来源及 test 使用审计。

UL-DD CAN 的数据范围、时钟异常策略、特征顺序和运行命令见
[CAN 预处理 v1](docs/CAN_PREPROCESSING_V1.md)，本次只读审计结果见
[CAN 数据审计 v1](docs/can_data_audit_v1.md)。

CAN 基线的数据加载、train-only 标准化、单层 GRU、评测契约和真实数据
非评分预检见 [CAN 基线前置准备 v1](docs/baselines/fatigue_can/README.md)。
预检默认锁定 test，只验证 complete-8 train/val 的接口、前反向和权重重载，
不会产生可汇报的模型成绩。

UL-DD 视频＋CAN 共同清单、时间转换、公共 Dataset 和全量 train/val 验收见
[视频与 CAN 配对 v1](docs/FATIGUE_VIDEO_CAN_PAIRING_V1.md)。模型训练前应通过
`make_fusion_model_inputs` 从完整 batch 生成严格的三字段模型输入。

## 仓库结构

```text
configs/           # 任务规则和本机路径示例
docs/              # 实验摘要、接口与协作规范
src/driver_state/  # 公共常量、schema 和验证逻辑
src/driver_state/baselines/ # 与MulT/融合模型隔离的单模态基线
src/driver_state/r3/ # 独立、默认锁定test的冻结评测与三种子汇总
distraction_video/ # 陈星宇R2已验收的视频基线源码快照
scripts/           # 仓库级检查入口
tools/             # 模态预处理、验证及独立基线命令行入口
tests/             # 不依赖真实数据的合成测试
manifests/         # 可共享的样本/划分清单说明
artifact_index/    # 大文件版本与校验值索引，不存大文件本体
results/           # 可公开的小型、已核验汇总结果
```

原始视频、音频、CAN、完整特征、模型权重和完整运行包不得提交到 GitHub。路径、账号、令牌和网盘密码也不得写入仓库。详见 [贡献指南](CONTRIBUTING.md)。

## MulT 接入边界

当前 `SimpleFusion` 和 `DualModalMulT` 已用于两任务的开发实验，模型消费 `x、valid_mask、time_s` 三字段；Dataset仍保留完整五数组。按各模型原有权重与标准化状态评测，不拼接不同种子的输出、不只挑选最好种子。第三方来源与许可仍按既有引入记录维护；本轮不改变仓库许可。
