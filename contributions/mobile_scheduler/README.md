# MobileNet学习率调度对照

固定预训练MobileNetV3-Small、种子42、60轮、96×96输入、批量128、SGD及5轮预热，只比较预热后的余弦调度与恒定学习率。两组BEST验证准确率分别为92.56%和88.94%，未追加其他种子或官方测试。

原余弦结果见`results_mobile_transfer/training_results.json`；恒定结果、逐轮记录和环境见`runs/mobile_refinement/constant_schedule_seed42/`下的`result.json`、`history.csv`和`environment.json`。计划与原12源SHA位于`results_mobile_refinement/plan.json`和`source_manifest.json`。输出中的`portable_mobile_scheduler_identity.json`分别记录原12源与包装器SHA。

在仓库根目录执行。`--data-dir`指包含`raw/`、`splits/`、`dataset_manifest.json`和`normalization.json`的data目录：

```powershell
python -m pip install -r requirements.txt
python prepare_data.py
New-Item -ItemType Directory -Force ../weights | Out-Null
Invoke-WebRequest 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth' -OutFile '../weights/mobilenet_v3_small-047dcff4.pth'
python -m contributions.mobile_scheduler.run --data-dir data --weights ../weights/mobilenet_v3_small-047dcff4.pth --check-inputs
```

输入检查只读，核验源码、固定划分与归一化、5个官方训练批次和V1权重完整SHA，不开始训练。正式训练需要CUDA，输出须位于仓库和data目录之外：

```powershell
python -m contributions.mobile_scheduler.run --data-dir data --weights ../weights/mobilenet_v3_small-047dcff4.pth --output-dir ../mobile-constant42
```

新结果位于输出目录的`runs/constant_schedule_seed42/`。首次运行使用全新输出目录；续训仅接受本入口建立且来源、输入SHA一致的目录，按同一命令恢复，不混用历史断点。
