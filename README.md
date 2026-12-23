# Deep Tensor Attention Prior Network for Hyperspectral Image Denoising

独立 PyTorch 实现，对应 Shen、Liu、Li、Tian 的论文。包含 CP-ALS、DCPAM 的空间和通道注意力、ResNet / Skip / U-Net 三种先验、ADMM 展开、训练、检查点推理、模拟噪声、图表和 LDA 评估。 [论文 DOI](https://doi.org/10.1109/JSTARS.2023.3294619)

## 安装

使用 64 位 Python 3.11。解压后在本目录打开 PowerShell。先选择一种 PyTorch 安装方式，再安装其余依赖。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\Activate.ps1
```

如需复用验证用的完整 Windows 依赖版本，安装 PyTorch 后用 `requirements-lock-windows.txt` 替换 `requirements.txt`。

CUDA 11.8 版将上面安装 PyTorch 的一行替换为以下命令。训练时添加 `--device cuda`。交付验证使用 Windows、Python 3.11 和 CPU。CUDA 版本提供安装命令，未在本次运行中验证。

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Linux / macOS 可用 `python3.11 -m venv .venv` 和 `source .venv/bin/activate` 后运行对应的 `python -m pip` 命令。macOS 可从 PyPI 安装 `torch==2.5.1`。PowerShell 如禁止执行激活脚本，可直接把下面命令中的 `python` 改成 `.\.venv\Scripts\python.exe`。 [PyTorch 2.5.1 安装说明](https://pytorch.org/get-started/previous-versions/#v251)

## 快速验证

```powershell
python run.py demo --stages 2 --width 4 --steps 8 --patch 16 --tile 16 --overlap 4 --pixel 8 11 --attention-map --out runs/demo
```

结果目录保存 `report.json`、复原立方体 `denoised.npy`、观测与参考数据、训练检查点和图表。PSNR / SSIM 按波段求平均，SAM 用弧度，ERGAS 的分辨率比取 1 并跳过参考均值为零的波段。`--bands` 从 1 开始，`--crop` 和 `--pixel` 从 0 开始。

## 数据和论文实验

```powershell
python fetch_data.py pavia
python fetch_data.py indian
```

输入可为 `.mat`、`.npy` 或 `.npz`。默认 `H×W×B`，若文件为 `B×H×W` 加 `--layout chw`。MAT/NPZ 含多个候选数组时用 `--key` 指定变量。程序逐波段做最小–最大归一化。Pavia 和 Indian Pines 可由下载脚本获取并校验形状。OHS 需要自行取得相应场景。 [公开数据目录](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) · [可用镜像](https://huggingface.co/datasets/wefab/Hyperspectral_Image_Dataset)

| 论文位置 | 项目命令及数据 |
|---|---|
| 表 II，OHS-3D | `python benchmark.py ohs3d --input data/OHS3D.mat --key cube --crop 0 0 500 500 --out runs/ohs3d -- --attention-map`。论文场景约 5057×5056×32，中心 45.9312°N、84.537874°E。命令中的裁剪原点应替换为实际实验记录，训练时避免与测试窗口相交。 |
| 表 III，Pavia University | `python benchmark.py pavia --input data/PaviaU.mat --key paviaU --out runs/pavia -- --attention-map`。默认从左上角裁 300×300×103，训练只取其余区域的 patch。 |
| 表 IV，OHS-3C | `python benchmark.py ohs3c --input data/OHS3C.mat --key cube --crop 0 0 500 500 --out runs/ohs3c`。用中心 43.939689°N、87.56131°E 的 32 波段场景。若持有同波段训练 cube，可在 `--` 后传入 `--train-cube data/OHS3D.mat --train-key cube`，也可按各噪声方案加载已训练模型。 |
| 图 16 / 表 V，消融 | 将 OHS-3D 命令中的 `ohs3d` 改为 `rank` 或 `prior`，同时换输出目录。前者用 σ=50 扫描 R=1…7，只启用从深到浅第 2 个解码注意力。后者在 σ=50、100 比较三种先验和去掉注意力的 U-Net。 |
| 图 17–18，OHS-2D | `python benchmark.py ohs2d --input data/OHS2D.mat --key cube --crop 0 0 500 500 --out runs/ohs2d`。论文场景中心 18.858084°N、109.517711°E。真实数据使用自拟合或已训练检查点。 |
| 表 VI / 图 19–20，Indian Pines | `python benchmark.py indian --input data/Indian_pines_corrected.mat --key indian_pines_corrected --labels data/Indian_pines_gt.mat --label-key indian_pines_gt --out runs/indian`。LDA 在同一随机分层划分上比较原图和去噪图，输出 OA、κ、分类图和样本索引。 |

模拟批处理运行 σ=25/50/75/100 的同方差高斯噪声、逐波段均匀采样的 `rand(25)` 和 `rand(50)`、密度 0.1 的椒盐噪声。每一项有自己的结果目录，`summary.csv` 汇总指标。只跑一种设置时可直接运行 `run.py simulated --noise gaussian --level 50 ...`。`--noise salt-pepper` 的 `--level` 是概率，其他噪声用 8 位强度量纲。输入噪声保留越界值，质量评估和显示用裁切到 [0,1] 的值。

### 单独训练和推理

```powershell
python run.py simulated --input data/PaviaU.mat --key paviaU --crop 0 0 300 300 --scene-holdout --noise band-gaussian --level 25 --out runs/pavia-fit
python run.py simulated --input data/PaviaU.mat --key paviaU --crop 0 0 300 300 --noise band-gaussian --level 25 --checkpoint runs/pavia-fit/model.pt --out runs/pavia-eval
```

固定 `--seed` 可在第二条命令重建相同的测试噪声。真实数据用 `run.py real`。检查点绑定波段数量，并携带模型配置。整张推理用 `--tile 0`。默认 96 像素分块和加权重叠融合会改变全图 CP 因子，适合显存有限的设备。`--attention-map` 保存第一个已启用 DCPAM 在最后一次有效先验调用时的空间注意力图。

`--scene-holdout` 先对整景归一化，再从测试窗口外抽取训练 patch。也可用 `--train-cube` 提供独立训练数据。`--supervised` 是可选的干净目标实验，默认按式 (14) 用观测作为目标。真实场景自拟合时可用 `--steps` 控制早停，指标随迭代变化。

如果有同场景未加噪的参考数据，可以运行下面的带监督对照。残差输出从恒等映射初始化，限定每次先验修正的幅值，是本项目的额外稳定化变体。保留默认的直接输出可以与该变体单独比较。

```powershell
python run.py simulated --input data/PaviaU.mat --key paviaU --crop 0 0 300 300 --scene-holdout --supervised --prior-output residual --noise band-gaussian --level 25 --width 12 --lr .002 --steps 180 --patch 32 --tile 64 --overlap 16 --bands 57 27 17 --pixel 174 144 --attention-map --out runs/pavia-supervised
```

## 实现与原文的对应和差异

- `model.py` 的 CP-ALS 用带岭项的最小二乘更新，CP 因子做列平衡和符号固定。注意力由式 (2) 的空间因子乘积、式 (3) 的通道相关和池化计算。卷积核、宽度、因子初始化、扫掠次数、激活函数等未能从论文确定的量采用显式默认值。
- 式 (10)–(13) 和图 6 先更新 S，Algorithm 2 先更新 X。默认 `--order s-first` 采用图 6 顺序，`--order x-first` 运行算法框的顺序并以最后一次 X 为输出。默认 10 层共享先验和一个初值为 1 的正值 μ。
- 默认 Adam、初始学习率 0.01。先验最后一层使用 sigmoid，训练用梯度范数裁剪，并设置宽度 16、patch 48、500 步。这些稳定性和资源设置属于本实现。在读取不到作者精确配置时，指标只能与所用配置一起解释。
- LDA 使用 10% 分层训练划分及相同索引比较各方法。若要使用论文中的对比方法，可向 `run.py` 重复传入 `--baseline NAME normalized_output.npy`。外部结果必须使用同一测试窗口、噪声实现以及 [0,1]、HWC 数据格式。项目提供统一评估入口，第三方基线和作者模型权重需另行获取。
- 未找到可核实的作者训练代码、原始 OHS 裁剪坐标和所有原始划分。附带的本机验证记录区分了实际已跑的测试与需要取得 OHS 后执行的实验，也保留观察到的指标退化。

## 文件

| 文件 | 内容 |
|---|---|
| `model.py` | CP-ALS、三种 DCPAM 先验网络和 ADMM 展开 |
| `run.py` | 训练与检查点推理、模拟噪声、光谱/波段曲线、LDA 和输出 |
| `benchmark.py` | 批量运行论文场景、消融配置及汇总 CSV |
| `fetch_data.py` | Pavia / Indian Pines 数据下载与校验 |
| `requirements.txt` | Python 依赖版本 |
| `validation/` | 本机实际运行的部分原始报告 |

