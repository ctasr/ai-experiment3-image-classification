# CIFAR-10图像分类实验

比较自建CNN、残差网络与预训练模型，研究数据增强、教师目标对齐和损失设计。固定训练/验证划分为45000/5000张，测试使用官方10000张。最终分类采用原KL宽48模型训练240轮后按验证集选出的BEST权重，对原图与水平翻转图的预测概率取平均，三种子测试准确率均值为96.71%，样本标准差为0.12个百分点。

| 内容 | 入口 |
|---|---|
| 分类成绩与误分类 | [三种子测试结果](results_horizon_prediction/results.json)、[混淆矩阵与固定错例](report_work/assets/03_confusion_errors.png) |
| 模型、数据与训练实现 | [模型](models.py)、[数据](data.py)、[基础训练](train.py)、[主方案训练](horizon_study/train.py)、[权重评估](evaluate_release.py) |
| 架构、增强与训练优化 | [架构与增强对照](results_completion/controlled/summary.json)、[蒸馏与预算比较](results_budget_kd_interaction/results.json)、[学习率调度](contributions/mobile_scheduler/README.md)、[早停离线回放](results_early_stopping/replay.json) |
| 教师目标与实际输入对齐 | [宽48、240轮运行说明](contributions/alignment240/README.md)、[对照结果](results_completion/alignment240/summary.json) |
| 双来源损失设计 | [方法与运行](contributions/weighted_loss/README.md)、[固定LAST240对照结果](results_completion/mass/summary.json) |
| 两视图可解释性分析 | [联合解释方法与运行](contributions/joint_explanation/README.md)、[全验证集遮挡结果](results_completion/explanation/summary.json)、[解释方法对照结果](results_completion/joint_explanation/summary.json) |

[完整结果与逐轮记录](results_completion/README.md)保留各组配置、指标定义和来源。源码身份可用`python download_checkpoints.py --verify-sources`核对，此命令无需训练或下载权重。

## 报告图表

| 图表 | 原始数据 |
|---|---|
| [图1 增强策略对照](report_work/assets/01_augmentation.png) | [三种子BEST结果](results_completion/controlled/summary.json) |
| [图2 原图训练与验证曲线](report_work/assets/02_training_curves.png) | [种子42完整240轮记录](results_completion/clean/clean_curve_metrics.csv) |
| [图3 测试混淆矩阵与固定错例](report_work/assets/03_confusion_errors.png) | [种子42两视图测试结果](results_horizon_prediction/results.json) |
| [图4 两视图解释与遮挡样例](report_work/assets/04_explanation.png) | [固定样例数据](results_two_view_extension/interpretability.json)、[样例选择规则](results_completion/explanation/summary.json) |

## 运行

参考环境为Python3.12、PyTorch2.9.1+cu128和torchvision0.24.1，依赖见[requirements.txt](requirements.txt)。依次执行：

```powershell
git clone https://github.com/ctasr/ai-experiment3-image-classification.git
cd ai-experiment3-image-classification
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare_data.py
python download_checkpoints.py
python evaluate_release.py --seed 42 --split validation --device cuda --precision bfloat16 --output outputs/seed42_validation.json
```

默认下载v1.0.0的三个最佳学生和两个教师权重，逐个校验大小与SHA。BEST按验证准确率最高、同分时硬标签CE最低选择，LAST为末轮权重。CUDA/BF16与CPU/FP32属于不同数值口径。

以下官方测试使用批量128，各次输出的`two_view.accuracy`按三个种子求均值与样本标准差：

```powershell
foreach ($seed in 42,17,73) {
    python evaluate_release.py --seed $seed --split test --device cuda --precision bfloat16 --batch-size 128 --output "outputs/seed${seed}_test.json"
}
```

需要对照端点时按组获取，默认命令不会下载所有历史权重：

```powershell
python download_checkpoints.py --group alignment240-best
python download_checkpoints.py --references-only --data-dir data
```

可选组为`alignment-best`、`alignment240-best`、`kl-last`、`weighted-last`、`budget-best`、`confidence-mass`、`references`。组名、种子、BEST/LAST端点和来源见[release_checkpoints.json](release_checkpoints.json)。种子42解释参考由无像素资产和本地训练数据重建，完整SHA须等于原缓存。

历史源码副本用于核对既有权重来源。旧Source10/15/16权重不能用于当前源码续训，重新训练使用对应配置和独立输出目录。

从头训练主模型：

```powershell
python download_pretrained.py
python -m horizon_study.train --config configs_horizon/horizon240_seed42.json --run-id reader_horizon240_seed42
```
