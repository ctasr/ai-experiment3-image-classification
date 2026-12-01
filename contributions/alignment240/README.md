# 宽48、240轮教师目标对齐复现

固定残差宽48、240轮、5轮预热、原45k/5k划分、BF16、α=0.25、T=1。A按实际CutMix面积混合当前裁剪的教师概率，B让同一教师预测实际CutMix输入；只改变目标构造。训练调用原Source12核心，新产物另记录便携适配器身份。

三个种子的A均已完成240轮，B复用原BEST和历史记录。三种子确认门槛未通过，本次没有新增官方测试或完整A42独立重训。详细指标、条件区间、成本和CPU复核见[宽48/240结果](../../results_completion/alignment240/README.md)；[宽32/160实验](../alignment/README.md)保留独立入口。

## 输入

在仓库根目录运行。以下`INPUTS`表示五项公共参数，需替换为实际路径：

```text
--data-dir DATA --teacher-cutmix CUTMIX.pt --teacher-transfer TRANSFER.pt
--imagenet-weights RESNET18_INITIAL.pth --output-dir OUTPUT
```

DATA包含原五个训练批次、固定划分和归一化JSON。教师及ImageNet初始化的SHA须与清单一致。OUTPUT应在数据和源码目录之外；更换数据或源码身份须使用新OUTPUT。

## 短检查与完整训练

先核对数据、教师及源码身份：

```text
python -m contributions.alignment240.run cpu-check INPUTS
```

3轮检查使用完整45k/5k数据，配置仍为240轮、5轮预热。对A、B分别在CONT输出中连续运行至3轮，在另一RESUME输出中先运行至1轮，再用同一输出恢复至3轮；相应命令使用`--stop-after 3`或`--stop-after 1`：

```text
python -m contributions.alignment240.run train INPUTS --role A --seed 42 --stop-after 3
python -m contributions.alignment240.run gpu-proof --continuous-root CONT --resumed-root RESUME --epochs 3 --output PROOF.json
```

8轮检查使用固定`--pilot2048`选项：前2048张训练图和前1000张验证图，比较连续8轮与3轮后恢复至8轮，proof改用`--epochs 8`。调度仍是240轮、5轮预热。3/8轮检查用于验证运行和恢复，不能当作完整240轮结果。

CONT和RESUME必须为独立目录，BEST/LAST也不能互为硬链接。proof核对实际分段记录、检查点SHA链及非计时数值状态；不接受同路径自比较。

正式训练另用独立OUTPUT，不带`--stop-after`或`--pilot2048`：

```text
python -m contributions.alignment240.run train INPUTS --role A --seed 42 --preflight-proof PROOF.json
```

该命令完整训练240轮，同身份、同配置可从该OUTPUT的完整epoch断点恢复。角色可选A/B，种子固定42、17、73。B的既有结果可直接复用；重新训练B属于显式复现。

## BEST评估与数值比较

```text
python -m contributions.alignment240.run evaluate INPUTS --role A --seed 42 --checkpoint runs/alignment240/A_seed42/best.pt --history runs/alignment240/A_seed42/history.csv --split validation
python -m contributions.alignment240.run evaluate INPUTS --role A --seed 42 --checkpoint runs/alignment240/A_seed42/best.pt --history runs/alignment240/A_seed42/history.csv --split clean_train
python -m contributions.alignment240.run compare-numeric --actual-run REPLICA --reference-run ORIGINAL --epochs 240 --output COMPARISON.json
```

评估核对BEST选择、原配置和逐轮记录。原图native CE沿用BF16、batch256口径；两视图为原图/翻转概率的FP64均值与NLL。clean_train只评估无增强原图。数值比较检查BEST/LAST模型及LAST优化器、调度器、RNG和全部非计时history，允许来源元数据与文件SHA不同。

`--split test`还须提供有效的`--test-lock`，先核验三种子验证确认及六个BEST身份才读取官方测试。本次确认结果为false，未执行该阶段；历史B测试已知，不作独立盲测声明。
