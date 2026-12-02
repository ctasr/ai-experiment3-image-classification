# 两视图联合解释的固定对照

沿用宽48、240轮原KL模型的三个BEST（种子42、17、73）及原5000张验证图，比较三种选窗规则。固定类别为原种子42缓存中的两视图预测类别，所有模型和方法共享；遮挡后不重新选类别。

| 方法 | 已映回原坐标的分支图 |
|---|---|
| joint | `ReLU(map0 + map1)` |
| single_original_probability | `ReLU(map0)`，原图**概率**Grad-CAM |
| branch_relu_sum | `ReLU(map0) + ReLU(map1)` |

分支图已经含0.5梯度因子；原图对照的统一正因子不影响选窗。三方法均不作逐分支归一化，以相同FP32池化选取8×8平均响应最高窗，并保留首个行优先最大值、平图及并列窗。在已按训练统计归一化的原图上填零（训练通道均值），随后生成翻转。评价量始终是同一固定类别的两视图未校准概率平均`q`的下降。

联合图相对原图概率对照，平均降幅多0.0060435266，三个种子均为正，97.5%条件区间为[0.0048555907, 0.0072427487]。相对分支先ReLU对照，差值为−0.0000175646，区间跨0；三种子的相同窗计数为4991、4966、4952（各5000），合计14909/15000，即99.39%。同时优于两对照的预设条件未通过。

[完整数值与边界](../../results_completion/joint_explanation/summary.json) · [原配对CSV](../../results_completion/joint_explanation/paired_contrasts.csv) · [两对照图](../../results_completion/joint_explanation/figures/joint_explanation_fixed_comparison.png) · [来源](../../results_completion/joint_explanation/provenance.json)

## 运行

在仓库根目录运行。`DATA`为原数据目录，`CACHE`为既有[全验证集解释入口](../full_explanation/README.md)生成的运行目录，包含`identity.json`、`frozen_design.npz`和`full/seed42.npz`等三个完整缓存及原回执。三权重使用默认下载组中的原B BEST。以下`INPUTS`替换为实际参数，OUTPUT须独立于源码、DATA、CACHE和权重：

```text
--data-dir DATA --cache-dir CACHE --weights-42 BEST42 --weights-17 BEST17 --weights-73 BEST73 --output-dir OUTPUT
```

```text
python -m contributions.joint_explanation.run prepare INPUTS
python -m contributions.joint_explanation.run check INPUTS
python -m contributions.joint_explanation.run full INPUTS
python -m contributions.joint_explanation.analysis analyze --input-dir OUTPUT --output-dir OUTPUT/derived
```

`prepare`只在CPU校验来源和原5000图身份。`check`在GPU以同一算子重建三方法的全部窗，要求联合窗与原缓存逐个相同；CNN仅检查每种子的固定前32图及首图同窗重复探针，共594张前向输入。`full`要求该检查通过，再以相同新布局重算三方法全部遮挡概率，共90000张前向输入；不新算干净预测、不训练或访问测试集。

只复核已交付CSV的区间与结论，无需模型或GPU：

```text
python -m contributions.joint_explanation.analysis verify --csv results_completion/joint_explanation/paired_contrasts.csv --summary results_completion/joint_explanation/summary.json
```

按真实类别分层、共享抽样10000次，先在每张图内平均三个固定模型的配对差。逐种子符号门槛来自原数值摘要；99.39%的计数来自原位置回执，不从概率差倒推，也不伪造逐图标记。

## 解释范围

原first32旧缓存概率桥通过；全5000旧/新`q`的2e−6检查三个种子均未通过，真实最大差保留在摘要中。主要对照使用同一新布局重算，同窗输出一致，共享干净概率在配对差中抵消；不声称全量旧缓存逐值等价，也不放宽原桥门槛。

区间以固定模型、固定图像和既有选择为条件，不涵盖训练、种子或选模不确定性。结果支持解释时纳入翻转信息，未确认延后ReLU的独立优势；不代表分类准确率提升、物体定位正确、因果关系或全面优于logit Grad-CAM。负差、零差、平图与并列窗均保留。
