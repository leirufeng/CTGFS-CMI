# CTGFS-CMI 使用说明

[English](README.md)

本仓库包含三个数据集的固定划分、75 个神经网络快照、15 个十维逻辑回归器、预测结果和[逐组测试指标](metrics/per_fold_metrics_10d.csv)。原始权重采用**复用验证集**方案。重新训练时可以明确选择复用或互斥两种方案。

## 安装与校验

建议在 Python 3.10 的独立环境中运行。下载完整仓库并进入根目录。GPU 用户请安装与本机驱动兼容的 PyTorch 2.8.0。顶层训练和预测命令会自动选择可用设备，也可指定 `--device cpu` 或 `--device cuda:0`。

```bash
python -m pip install -r requirements.txt
python predict_10d.py verify
python -m unittest discover -s tests -v
```

校验包括发布清单、保存的快照分数、回归器参数及逐组七项指标。此步骤不运行神经网络。复制文件时请保留原始换行和编码，避免校验失败。

## 使用仓库中的已训练权重

```bash
python predict_10d.py evaluate --datasets CMI-9589 --folds 1
python predict_10d.py evaluate
```

第一条只复算 CMI-9589 第 1 组。第二条复算全部 15 组。每组按原节点顺序加载测试配对、5 个快照及对应的 `stacker_10d.json`，无需重新拟合。输出在 `outputs/reevaluation/`，包括预测分数、测试指标和相对于存档的差异。

## 两种验证方案与完整训练

```bash
python train_10d.py --protocol shared --datasets CMI-9589 --folds 1
python train_10d.py --protocol disjoint --datasets CMI-9589 --folds 1
```

| 方案 | 早停及筛选快照 | 拟合逻辑回归 |
| --- | --- | --- |
| `shared`，仓库原权重 | 完整验证集 | 同一完整验证集 |
| `disjoint`，互斥验证 | 分层抽取的验证集一半 | 验证集另一半 |

以 CMI-9589 第 1 组为例，训练、验证、测试分别有 15,342、1,918、1,918 个样本。复用方案两次使用同一批 1,918 个验证样本。互斥方案分别使用 959 和 959 个不重叠的样本。互斥方案从头训练神经网络，不能用复用方案已经挑选的快照代替。

三个数据集各有五组预定义配对留出，每组训练、验证、测试约占 80%、10%、10%。同一数据集的五组测试配对互不重叠，合计约覆盖一半基准配对。抽样未标注对作为评测负类。图只由训练正边构建。测试标签不参与选模、拟合或阈值选择。

每组按验证 AUROC 与 AP 的均值筛选同一训练轨迹中的五个快照。十维输入依次为五个单独的快照 logit，以及三步游走数、miRNA 度、circRNA 度、度数乘积的 log1p 变换和归一化三步游走量。决策阈值固定为 0.5。指标中的 `aupr` 实际为 average precision（AP）。

去掉数据集和折号限制后，将训练三个数据集的全部 15 组。以下例子将互斥训练结果写入另一目录。

```bash
python train_10d.py --protocol disjoint --output-dir outputs/full
```

默认输出根目录为 `outputs/training`。每种方案在独立子目录中保存 `per_fold_metrics_10d.csv` 和 `models/<数据集>/fold<N>/`。每组保存可重新加载的权重、十维回归器、训练曲线、指标、两种用途的验证索引及重叠数。已完成的组不会被覆盖。再次训练相同组时请指定新的输出根目录。训练含随机性，固定种子也可能选出不同轮次。

复算上面单组示例训练出的互斥模型可运行

```bash
python predict_10d.py evaluate --models-dir outputs/training/disjoint/models --datasets CMI-9589 --folds 1
```

默认写入 `outputs/training/disjoint/reevaluation/`。预测命令的 `--output-dir` 可另行指定结果位置。

## 历史方案的原始入口

以下命令保留历史复用方案，按同一批快照比较六维和十维。十维对应 `snapshot_logits_structure_10d`。

```bash
python -m circpu.experiments_historical_stacking preflight
python -m circpu.experiments_historical_stacking worker --device cuda:0
python -m circpu.experiments_historical_stacking summarize
```

原始入口使用数据文件编号 0–4，输出到 `outputs/historical_protocol_6d_10d_20261103/`。无 GPU 时将设备改为 `cpu`。顶层 `train_10d.py` 与 `predict_10d.py` 均使用编号 1–5。源码包为 `circpu`，保留 `codes` 以兼容旧脚本。仅需仓库附带的 `5fold_CV` 数据时，建议使用顶层命令。
