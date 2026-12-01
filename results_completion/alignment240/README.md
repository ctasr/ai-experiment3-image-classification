# 宽48、240轮目标对齐验证

固定原45k/5k划分、Teacher42、BF16和配方，只比较A（当前裁剪教师概率按实际CutMix面积混合）与已有B（教师直接预测实际CutMix输入）。三组A均完成240轮；B复用原公开记录和BEST权重。

B相对A的原图验证准确率均值增加0.18个百分点，native BF16 CE均值降低0.0217253；两视图准确率均值增加0.126667个百分点、NLL降低0.0202894。两项准确率条件区间均含0，预设三种子确认条件未通过；本次没有执行新的官方测试或完整A42独立重训。原图描述性FP64 NLL的区间不属于native CE区间。

`summary.json`保留六模型的验证结果、混淆矩阵/每类准确率、错误修正与退化例、无增强训练拟合、全部观测耗时及较长轮次。`provenance.json`给出原记录SHA和JSON指针，区分原字节拷贝与删去机器路径后的派生整理。A的config/result/history、配对CSV及五图保留原字节，B记录使用已有公开路径。CSV为5000个独立图像，每图先平均三个固定种子的配对差值，不能当作15000个独立样本。

在完整代码与结果目录中，仅需NumPy和标准库运行：

```text
python results_completion/alignment240/verify_results.py
```

程序只读公开CSV/JSON/history/PNG，重算按真实类别分层的10000次共享抽样、四个95%条件区间及原定门槛；不导入模型或读取测试数据。`verification_passed=true`表示公开记录一致，科学结论仍为`scientific_gate_passed=false`。

区间以已训练且用同一验证集选择的BEST为条件，不涵盖重训、种子或选模不确定性。历史B官方测试已知，本次验证不称为独立盲测。耗时保留暂停等全部历史观测，不解释为纯GPU速度；拟合间隙不自动判为过拟合。

训练和BEST评估见[运行说明](../../contributions/alignment240/README.md)。获取A的三个BEST（约28 MiB）及核对来源：

```text
python download_checkpoints.py --group alignment240-best
python download_checkpoints.py --group alignment240-best --verify-only --verify-identities
```

B使用既有默认下载入口`python download_checkpoints.py`，其中包含三个B BEST和两个教师权重。各组端点、大小和SHA见`release_checkpoints.json`；权重不放入Git。
