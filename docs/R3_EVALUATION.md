# R3 最终评测与验收

## 当前事实与完成条件

2026-11-29的本地集成分支保留R2已验收的训练结果：UL-DD和DCPT分别有视频单模态、另一单模态、SimpleFusion、DualModalMulT四模型，每模型种子11/22/33。不重新训练、不重新拟合标准化、不换划分、不用test挑模型。

DCPT沿用R1的片段级配对：train411、val145、test候选136，六类原任务01/03/04/05/07/08依次映射0–5。136对test特征的完整性核验不包含模型预测；不宣称事件级同步。历史单模态test使用按已有记录披露。

疲劳共同train/val为1272/328窗口、159/41父区间。CAN的C/H/P test候选为304窗口/38完整父区间；对应的视频特征已在2026-11-30收到并通过负责人输入完整性检查，技术清单为304窗口/38父区间；这不等于成员版本确认、公共代码独立审核或模型test授权已经完成。视频test必须使用原96维冻结提取器，不能换成分心任务的512维特征或重新训练提取器。

R3完成需要：输入与模型版本冻结 → 成员确认各自范围 → 李坤洋明确书面解锁 → 按列出的命令评测 → 保存预测并重算 → 非作者审核 → PR当前CI通过 → 依既有规范合并 → 新目录重现。代码运行通过或R2通过均不自动等于R3通过。

## 代码来源与入口

- 音频基线来自已验收提交`e7a328f`，融合正式配置与训练修订来自`9085938`。集成保留正式配置，不用早期微型冒烟参数替换R2配置。
- `distraction_video/`保留陈星宇交付的R2视频基线源码快照；原入口、模型源码、配置和测试的字节哈希见`artifact_index/r3_preparation_20261129.json`。不为目录统一重写已验收模型。
- 疲劳视频训练仍使用已有`tools/fusion/fatigue_video_can/train.py`的`video_gru_v1`分支，不重复实现训练器。
- 原训练Dataset继续在读取test清单前拒绝test。最终评测使用独立的`driver_state.r3.evaluate`入口。

从仓库根目录安装已有项目依赖并检查：

```text
python -m pip install -e ".[dev,train]"
python scripts/check_repository.py
python -m pytest
```

命令不下载真实数据、不训练模型。PyTorch构建沿用本机已验证版本。

## 两类授权

**特征生产许可**只允许邓金祥使用原提取器生成C/H/P的五数组视频特征并验证。请求CSV不能含KSS、类别、预测或指标。`tools/baselines/fatigue_video/test_features.py`只做封装、时间转换与验证，不能替代原提取器。它要求`scope=test_feature_generation_and_validation_only`、`allow_model_evaluation=false`、`allow_threshold_or_model_changes=false`。原文件保持不变。

**模型评测许可**使用`R3_TEST_UNLOCKED`。它绑定最后一份冻结计划的SHA-256、干净代码提交、五人各自版本范围、每个任务/模型/种子的权重、原训练配置、test清单、执行人及完整参数。不能用特征生产许可运行分类器。

成员只确认自己的`scope_sha256`：邓金祥为疲劳视频及其test特征；胡煦轩为DCPT音频；陈星宇为DCPT视频；饶棋涛为融合模型；李坤洋为CAN、公共清单与评测集成。各scope清单列出实际文件的相对路径、版本和SHA。其他人补齐自己范围的文件，不要求已确认成员无理由重复确认。若公共评测代码或相关模型/数据范围改变，受影响确认必须更新。

版本确认格式：

```json
{
  "person": "<成员姓名>",
  "status": "R3_VERSION_CONFIRMED",
  "scope_sha256": "<收到并核实的本人范围清单SHA-256>",
  "review_method": "AI",
  "manual_review_performed": false,
  "evidence": "<本次实际检查的报告相对路径>"
}
```

AI可以代做技术核查；记录必须反映实际执行，不能代签其他成员、把未执行事项写为PASS。李坤洋自己的公共代码和CAN结果由非作者审核。

## 私有冻结计划

计划保存在私有实验目录，不提交NPZ、权重或逐样本清单。顶层格式为`schema_version=driver_state_r3_evaluation_v1`，包括`status`、`code_commit`、`version_scopes`和`runs`。正式test要求`status=R3_FROZEN`。

正式test还要求顶层`execution_roots`包含`data_root`、`artifact_root`、`output_root`三个相对冻结计划所在目录的路径。授权必须原样绑定这三个根目录，并为每条run指定该输出根内的`output_path`。相对命令路径一律相对冻结计划解析，改变工作目录不能改变实际数据或输出位置。

每条run至少包含：

| 字段 | 内容 |
| --- | --- |
| run_id、task、model、split、seed | 唯一ID，任务，模型，val/test，11/22/33 |
| adapter、modalities、num_classes | 八个明确适配器之一、实际模态、疲劳3类/分心6类 |
| constructor、batch_size | 与已验收权重匹配的构造参数和固定推理批量 |
| checkpoint | 相对artifact-root的路径及SHA-256 |
| normalizers | 每模态原训练统计量路径、SHA、格式、原拟合清单SHA |
| training_config_sha256 | 原R2训练配置的哈希；不得重写配置冒充原版本 |
| manifest、expected_samples | 相对data-root的评测清单路径、SHA、明确样本数 |
| train_majority_label_id | 从原train集合确定；不能从val/test重新选择 |

八个adapter为`fatigue_can`、`fatigue_video`、`fatigue_simple`、`fatigue_mult`、`distraction_video`、`distraction_audio`、`distraction_simple`、`distraction_mult`。只构造显式支持的模型，不从清单执行任意动态导入。

评测清单为`driver_state_r3_samples_v1`，保存任务、split和samples。每条含sample/subject/session、split、label_id、各模态特征路径及SHA；疲劳另有parent_id、window_index（父区间内0–7）、30秒起止及240秒标签边界。每组必须同身份、同split、同标签及同一标签区间，完整覆盖这一个240秒区间；仅有8个连续起点不足以通过检查。特征保持五数组，`time_offset_s`明确来源时间转换。疲劳视频原session时间减窗口起点；CAN和DCPT保持原样本相对时间。不得对数组重采样、补造观察或重新提特征。

标准化只加载原train统计量。旧CAN normalizer的原训练清单哈希与后来共同清单哈希不同，沿用已验收的同集合等价证据和原统计量来源，不把它改写成test清单。视频专用mean/std同样只复用原train统计量。

## 执行与输出

先在val运行，证明集成入口重载后与R2逐ID预测、主指标、混淆矩阵一致；数值比较采用原交付精度和冻结容差。原疲劳视频运行使用CPU，原其他运行使用CUDA，重载检查保留各自设备。跨设备浮点差异要单独记录，不得掩盖为字节完全一致。

```text
python -m driver_state.r3.evaluate --freeze <val-plan.json> --run-id <declared-val-run> --data-root <private-data-root> --artifact-root <private-artifact-root> --output <new-output-directory> --device <cpu-or-cuda>
```

test在读取manifest、NPZ或checkpoint前验证授权；完整命令必须与授权run记录逐参数一致：

```text
python -m driver_state.r3.evaluate --freeze <frozen-plan.json> --run-id <declared-test-run> --data-root <private-data-root> --artifact-root <private-artifact-root> --authorization <R3_TEST_UNLOCKED.json> --operator <declared-person> --output <new-output-directory> --device <declared-device>
```

入口使用strict权重重载和受限反序列化；仅允许已知checkpoint包含的`TorchVersion`元数据类型，不回退为任意pickle加载。加载五数组、使用原标准化、按三字段送模型，导出logits与固定类别概率。疲劳先逐30秒预测，再按同身份同标签的8个连续窗口平均概率，计算父区间主指标。

每run输出`access_record.json`、`predictions.csv`、`metrics.json`、`artifact_hashes.json`；疲劳另存`parent_predictions.json`。记录实际设备、代码、哈希、访问状态和异常。输出目录不可覆盖；冻结计划所在目录的`.r3_ledger/`按“冻结SHA＋run_id”原子创建一次性启动记录；换工作目录、移动结果或更换授权文件均不能自动重跑。test另存`execution_attempt.json`。只有上一尝试为FAILED时，新授权才能以`retry_after_attempt_sha256`关联上一份失败记录，并填写`retry_reason`和新的明确输出位置；所有尝试保留，STARTED或PASS不允许重跑。出现失败先保留现场、说明原因，不能自动重试或根据test成绩更换模型。全部实际特征先通过完整性检查，之后才构造分类器或前向。

全部run完成后运行：

```text
python -m driver_state.r3.summarize --freeze <same-plan.json> --runs-root <evaluation-parent-directory> --data-root <private-data-root> --output <new-summary-directory>
```

汇总器独立读取并核验冻结manifest，逐行比较预测的ID顺序、身份、标签和时间字段，要求必需输出的完整哈希清单；不接受空清单或只在报告中声称同集合。它核对logits与固定类别概率，保留float32概率做8窗口平均，重算窗口、父区间、逐驾驶员和majority全部指标，并检查保存的父区间概率。要求每模型11/22/33齐全且四模型用同一实际清单，输出均值与`ddof=1`样本标准差。不选最好种子，不把三个种子默认集成。test汇总状态为`EVALUATIONS_COMPLETE_AWAITING_INDEPENDENT_ACCEPTANCE`，不能自动签发R3_PASS。

逐驾驶员、混淆矩阵、每类precision/recall/F1/support、train-only majority均随run记录。模型参数量仅含当前分类/融合网络，不含冻结的视频/音频编码器。原交付计时方法不同，不能用它们推断模型速度排名；需要性能比较时另行用同设备、批量、预热和计时范围执行统一基准，明确是否含特征提取。

## Git与最终验收

本轮代码在独立本地分支整理；保留来源提交和原交付哈希。公共结果只保存小型不含身份的摘要，完整运行包在私有实验目录。未有可用登录、当前CI和非作者审核前，不声称PR已创建或远程main已更新。

最终发布前补齐两任务test、失败分析、资源口径及作者/非作者的证据；按`docs/GITHUB_WORKFLOW.md`处理PR。合并后在新目录检出main重跑安装和公共测试，并凭冻结权重与统计量重载验证。新目录不以重新训练替代权重重现。所有条件齐备后由项目负责人签发最终验收。
