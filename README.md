# ASRL-Bind

**Adaptive Spatial Relation Learning with Graph Transformers for Multi-Ligand Binding Residue Prediction**

ASRL-Bind V1 使用冻结的 ESM-2 残基表示和 ESMFold 预测结构，对 11 种配体分别预测蛋白质链上各残基的结合概率。这里提供完整模型的训练、测试代码及种子 42–49 的八份权重。复现从已经计算好的特征和图开始，不需要重新运行 ESMFold 或 ESM-2。

**快速查看结果** · [八次测试汇总](reference/summary.csv) · [种子 43 的逐配体指标](reference/43/per_ligand.csv) · [下载 v1.0.0 数据](https://github.com/Loken2Xie/ASRL-Bind/releases/tag/v1.0.0)

| 测试结果 | AUPR (AP) | AUROC | MCC |
| --- | ---: | ---: | ---: |
| 种子 43，默认测试 | 0.543 | 0.924 | 0.510 |
| 八个种子，均值 ± 样本标准差 | 0.537 ± 0.005 | 0.925 ± 0.002 | 0.501 ± 0.007 |

先按配体计算残基级指标，再对 11 项任务等权平均。筛后训练、验证和测试集分别有 1,996、444 和 538 条配体–序列记录。测试集共 189,637 个残基位置，其中 8,933 个为阳性。运行环境不同可能造成微小数值差异。

## 1. 下载项目和数据

建议使用 Linux、Python 3.9、pip 和 venv，预留至少 30 GB 可用空间。仅做数据准备和文件校验时使用 Python 标准库。有 GitHub 访问权限的账号才能下载私有仓库的文件。

1. 在仓库首页选择 **Code → Download ZIP** 并解压，进入包含 `reproduce.py` 的目录。也可使用 `git clone`。
2. 在 [Releases → v1.0.0](https://github.com/Loken2Xie/ASRL-Bind/releases/tag/v1.0.0) 的 **Assets** 中下载下表四个 ZIP，共约 6.44 GB。GitHub 自动提供的 Source code 仅包含仓库文件，不含这四个数据包。
3. 把四个 ZIP 原样放到 `prepare.py` 旁边，无需手动解压。进入这个目录运行以下命令。

| 附件 | 内容 |
| --- | --- |
| [asrl-v1-esm2-1.zip](https://github.com/Loken2Xie/ASRL-Bind/releases/download/v1.0.0/asrl-v1-esm2-1.zip) | ESM-2 残基特征，第 1 组 |
| [asrl-v1-esm2-2.zip](https://github.com/Loken2Xie/ASRL-Bind/releases/download/v1.0.0/asrl-v1-esm2-2.zip) | ESM-2 残基特征，第 2 组 |
| [asrl-v1-esm2-3.zip](https://github.com/Loken2Xie/ASRL-Bind/releases/download/v1.0.0/asrl-v1-esm2-3.zip) | ESM-2 残基特征，第 3 组 |
| [asrl-v1-structures-graphs-splits.zip](https://github.com/Loken2Xie/ASRL-Bind/releases/download/v1.0.0/asrl-v1-structures-graphs-splits.zip) | 预测结构、接触图和筛后数据划分 |

```bash
python3 prepare.py
bash run.sh check
```

`prepare.py` 会核对四个附件的 SHA-256 和文件清单，将输入还原到 `data/`，并逐文件校验。若下载文件放在其他目录，可改用 `python3 prepare.py --from-dir "/path/to/downloads"`。若下载损坏，请重新下载提示的附件。重复运行会跳过已校验的相同文件，遇到内容不一致的旧文件会停止。

**可选的一步下载方式**　已安装 GitHub CLI 并使用有权限的账号登录时，可在解压源码后直接运行以下两条命令，代替手动下载四个附件和上面的准备步骤。

```bash
python3 prepare.py --download
bash run.sh check
```

## 2. 检查环境并复现测试结果

```bash
bash run.sh smoke
bash run.sh
```

第一条检查数据划分、11 个预测头及一次临时参数更新，不改变随附权重。第二条加载种子 43 的最佳权重，运行一次完整测试。终端会打印输出路径，打开 `outputs/eval_时间戳/summary.csv` 查看结果。只核对论文中的种子 43 成绩，执行到这里即可。

Linux 启动脚本优先使用项目内的 `.venv`，其次使用系统的 `python3`。若无法导入 PyTorch，脚本会尝试创建虚拟环境并联网安装 PyTorch 2.6.0，根据 GPU 检测结果选择 CUDA 11.8 或 CPU 版本。使用已有 Conda 环境时，请先激活它并执行 `export PYTHON="$(command -v python)"`。离线环境需提前装好可用的 PyTorch。

### 其他运行方式

每次选择一条命令，等待当前任务结束。没有可用 GPU 时默认使用 CPU。

| 目的 | Linux 命令 |
| --- | --- |
| 依次测试种子 42–49 | `bash run.sh eval --all` |
| 测试指定种子 | `bash run.sh eval --seed 42` |
| 强制使用 CPU 测试 | `bash run.sh eval --device cpu` |
| 从头训练种子 43，并测试最佳权重 | `bash run.sh train` |
| 从头依次训练八个种子 | `bash run.sh train --all` |
| 继续中断的训练 | `bash run.sh resume --run "outputs/training/实际训练目录名"` |

续训时使用终端打印的 Training directory，确认该目录已有 `last.pt`，并保持训练开始后的项目位置不变。初次解压可任选可读写路径。

### Windows

在已安装 PyTorch 的 Python 环境中打开 PowerShell，进入项目目录，按第 1 节放好四个 ZIP，再执行：

```powershell
python prepare.py
python reproduce.py check
python reproduce.py smoke
python reproduce.py
```

其他模式将 `bash run.sh` 换成 `python reproduce.py` 即可，例如 `python reproduce.py eval --all`。

## 3. 文件与输出

- `src/` 存放模型、数据加载、训练、评估和预处理代码，`reference/42/` 至 `reference/49/` 存放八份最佳权重、配置、训练历史和参考成绩。
- `assets.json` 记录下载包的大小和 SHA-256。`data.sha256`、`code.sha256` 供原项目校验命令使用。
- 每次评估或训练会生成独立目录。除 `summary.csv` 外，按种子查看 `per_ligand.csv`、`predictions.csv` 和 `delta_vs_reference.json`。八种子运行另生成 `mean_sd.csv`。
- 训练权重及记录保存在 `outputs/training/` 对应子目录的 `best.pt`、`last.pt` 和 `history.csv`。

## 4. 范围与来源

本版本覆盖 ASRL-Bind V1 完整模型在固定筛后划分上的测试和训练，不包含论文中的其他基线与消融模型，也不提供任意新序列的一键预测服务。

原始序列、标签与划分来自 [Symphony-Bind](https://github.com/Li-Yizhe/Symphony-Bind) 及其[论文](https://doi.org/10.1021/acsomega.6c02849)，结合残基注释可追溯至 [BioLiP2](https://doi.org/10.1093/nar/gkad630)。序列表示及预测结构使用 [ESM-2 与 ESMFold](https://doi.org/10.1126/science.ade2574)，序列聚类使用 [CD-HIT](https://doi.org/10.1093/bioinformatics/btl158)。使用及再分发第三方材料时，请核对各来源的许可与使用条件。

