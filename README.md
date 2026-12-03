# CIFAR-10图像分类实验

比较自建CNN与残差网络，研究数据增强、教师目标对齐和损失设计。固定训练/验证划分为45000/5000张，测试使用官方10000张。主成绩为96.71%（三种子均值，样本标准差0.12个百分点），来自原KL宽48模型完整240轮的验证BEST权重，以及原图与水平翻转图的概率平均。损失与解释研究分别评价，不叠加到该成绩。

既有结果可从下表“主要结果”进入。源码核对使用`python download_checkpoints.py --verify-sources`，无需训练或下载权重。验证、测试重放及从头训练的命令见下文。

| 内容 | 入口 |
|---|---|
| 基础模型、训练循环与数据 | [models.py](models.py)、[train.py](train.py)、[data.py](data.py) |
| 主方案训练与评估 | [horizon_study/train.py](horizon_study/train.py)、[evaluate_release.py](evaluate_release.py) |
| 教师目标与实际输入对齐 | [宽32、160轮](contributions/alignment/README.md) · [宽48、240轮](contributions/alignment240/README.md) · [结果](results_completion/alignment240/summary.json) · [图](results_completion/alignment240/figures/01_paired_validation.png) |
| 双来源损失比较 | [运行说明](contributions/weighted_loss/README.md) · [结果](results_completion/mass/summary.json) · [图](results_completion/mass/figures/04_per_class_and_paired_intervals.png) |
| 两视图解释与遮挡 | [随机窗对照](contributions/full_explanation/README.md) · [解释方法对照](contributions/joint_explanation/README.md) · [结果](results_completion/joint_explanation/summary.json) · [图](results_completion/joint_explanation/figures/joint_explanation_fixed_comparison.png) |
| 增强与架构比较 | [训练配置](contributions/controlled_training.json) · [结果](results_completion/controlled/summary.json) |
| MobileNet调度对照 | [运行说明](contributions/mobile_scheduler/README.md) |
| 早停离线回放 | [规则](results_early_stopping/plan.json) · [结果](results_early_stopping/replay.json) |
| 第二划分对照 | [运行说明](contributions/crosssplit/README.md) |
| 固定外部确认 | [运行说明](contributions/external_confirmation/README.md) |
| 主要结果 | [预测结果](results_horizon_prediction/results.json)、[预算比较](results_budget_kd_interaction/results.json) |
| 实验结果 | [结果](results_completion/README.md) |

`configs*/`保存独立配置，`results*/`保存指标及来源，`runs/`保存逐轮记录，`data/`保存固定划分与归一化统计，`provenance/`保存历史源码字节副本，`tests/`保存评估计算测试。

## 报告图表

下列展示图与当前报告一致，原始指标保留在对应结果文件中。

| 图表 | 原始数据 |
|---|---|
| [图1 增强策略对照](report_work/assets/01_augmentation.png) | [三种子BEST结果](results_completion/controlled/summary.json) |
| [图2 原图训练与验证曲线](report_work/assets/02_training_curves.png) | [种子42完整240轮记录](results_completion/clean/clean_curve_metrics.csv) |
| [图3 测试混淆矩阵与固定错例](report_work/assets/03_confusion_errors.png) | [种子42两视图测试结果](results_horizon_prediction/results.json) |
| [图4 两视图解释与遮挡样例](report_work/assets/04_explanation.png) | [固定样例数据](results_two_view_extension/interpretability.json)、[样例选择规则](results_completion/explanation/summary.json) |

## 运行

参考环境为Python3.12、PyTorch2.9.1+cu128和torchvision0.24.1。依赖见[requirements.txt](requirements.txt)。

```powershell
git clone https://github.com/ctasr/ai-experiment3-image-classification.git
cd ai-experiment3-image-classification
python -m pip install -r requirements.txt
python prepare_data.py
python download_checkpoints.py
python evaluate_release.py --seed 42 --split validation --device cuda --precision bfloat16 --output outputs/seed42_validation.json
```

默认下载原v1.0.0的三个最佳学生和两个教师权重，逐个校验大小与SHA。CUDA/BF16与CPU/FP32属于不同数值口径。

以下官方测试使用批量128，各次输出的`two_view.accuracy`按三个种子求均值与样本标准差：

```powershell
foreach ($seed in 42,17,73) {
    python evaluate_release.py --seed $seed --split test --device cuda --precision bfloat16 --batch-size 128 --output "outputs/seed${seed}_test.json"
}
```

需要对照端点时按组获取，默认命令不会下载所有历史权重：

```powershell
python download_checkpoints.py --group alignment-best
python download_checkpoints.py --references-only --data-dir data
```

可选组：`alignment-best`、`alignment240-best`、`kl-last`、`weighted-last`、`budget-best`、`confidence-mass`、`references`。组名、种子、BEST/LAST端点和来源见`release_checkpoints.json`。种子42解释参考由无像素资产和本地训练数据重建，完整SHA必须等于原缓存。

历史来源副本只用于字节核对。旧Source10/15/16权重不能混入当前源码续训；其他历史方案仍按对应配置从头训练。

从头训练主模型：

```powershell
python download_pretrained.py
python -m horizon_study.train --config configs_horizon/horizon240_seed42.json --run-id reader_horizon240_seed42
```
