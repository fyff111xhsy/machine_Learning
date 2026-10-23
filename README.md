# Machine Learning Practice Repository

用于机器学习基础复习、考研复试与项目展示，保留经典算法的手写实现和示例。数学联系包括向量距离、矩阵运算、梯度与概率模型；这些内容可辅助数学复习，机器学习算法本身不属于 408 的核心考试内容。

## 目录

- `codes/`：14 个经典算法 Python 文件。
- `datasets/`：西瓜 3.0 CSV 与 3.0α TXT。
- `experiments/run_minimal.py`：统一实验入口，复用现有手写算法函数。
- `experiments/results/minimal.json`：一次真实运行的环境、数据指纹、划分、参数、预测与指标。
- `requirements.txt`：历史依赖清单，存在问题，见下文。
- `notes/`：规划中的理论笔记目录，当前未创建。

## 首批选择：逻辑回归与 KNN

| 算法 | 复用代码 | 复习与展示重点 | 当前实验 |
| --- | --- | --- | --- |
| 逻辑回归 | `codes/Logistic_Regression_plus.py` 的 logistic_model、predict、J_cost | Sigmoid、交叉熵、矩阵梯度、决策边界；可口述梯度下降与牛顿法差异 | 梯度下降，学习率 0.3，1000 次，概率阈值 0.5 |
| KNN | `codes/KNN.py` 的 KNN | 欧氏距离、近邻搜索、多数投票；解释尺度和 k 的影响 | k=3，欧氏距离 |

先完成两种算法的共同数据闭环。决策树暂缓：现有实现只构树，缺少预测函数和未见属性值处理，且把连续值直接当作离散分支；修复建议见下文。

## 快速复现

以下命令在仓库根目录执行。使用 Python 3.12；Linux、WSL、macOS 示例：

```bash
git clone https://github.com/fyff111xhsy/machine_Learning.git
cd machine_Learning
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 matplotlib==3.10.8
python experiments/run_minimal.py
```

Windows PowerShell 用 ` .\.venv\Scripts\Activate.ps1` 激活环境，其余 Python 命令相同。依赖安装需要网络；实验运行只读取仓库 CSV，无外部数据下载、无图形窗口、无需 GPU。上述版本对应已有运行环境，未在全新虚拟环境中重新安装验证。

默认输出到 `experiments/results/minimal.json`，再次运行会覆盖。保留新一轮结果：

```bash
python experiments/run_minimal.py --output experiments/results/run_02.json
python -m pip freeze > experiments/results/run_02_environment.txt
git rev-parse HEAD
```

把最后一条命令的 SHA 写入下方记录模板。入口使用自身文件位置定位数据，支持从其他工作目录以绝对路径启动；相对 `--output` 路径以当前工作目录为准。

### 原始示例入口与区别

```bash
python codes/KNN.py
python codes/Logistic_Regression.py
```

KNN 原始入口使用 scikit-learn 自带 Iris 数据（150 行、4 个数值特征、3 类），固定 random_state=42，80/20 非分层划分，只打印预测与标签。Logistic_Regression.py 使用内嵌西瓜数值数据，打印逻辑回归参数与 LDA 方向。这两个原始命令没有完整的测试指标或结果文件；共同西瓜实验请使用统一入口。

`python codes/Logistic_Regression_plus.py` 的原始主程序在 Linux 实测因路径失败；Windows 也要求从根目录启动。统一入口通过导入其函数绕开主程序的路径与绘图，不修改算法实现。

## 数据与字段

`datasets/watermelon3_0_Ch.csv`：UTF-8、逗号分隔、首行列名，17 行样本，8 个好瓜与 9 个坏瓜。

| 字段 | 类型与取值 | 实验用途 |
| --- | --- | --- |
| 编号 | 整数 1 至 17 | 标识、记录划分，禁止作为特征 |
| 色泽 | 青绿、乌黑、浅白 | 类别特征，本轮未使用 |
| 根蒂 | 蜷缩、稍蜷、硬挺 | 同上 |
| 敲声 | 浊响、沉闷、清脆 | 同上 |
| 纹理 | 清晰、稍糊、模糊 | 同上 |
| 脐部 | 凹陷、稍凹、平坦 | 同上 |
| 触感 | 硬滑、软粘 | 同上 |
| 密度 | 浮点数，0.243 至 0.774 | 输入第 1 列 |
| 含糖率 | 浮点数，0.042 至 0.460 | 输入第 2 列 |
| 好瓜 | 是、否 | 标签：是=1，否=0 |

当前文件无缺失值。仓库未提供测量单位、采集流程或独立外部测试集，请勿自行补造。

`datasets/watermelon3_0a_Ch.txt`：空格分隔，列名为“密度 含糖率 好瓜”，同样 17 行，标签已为 1/0，无编号；数值与 CSV 两列及标签对应。可用 `pd.read_csv(path, sep=r"\s+")` 读取。当前统一入口只用 CSV，避免维护两套输入。

## 实验协议与评价

1. 读取列名，取密度和含糖率，映射标签并检查有限数值。
2. `train_test_split(test_size=0.3, stratify=y, random_state=42)`，11 行训练、6 行测试。两种算法共用划分。
3. 固定 NumPy 种子 42，训练仅访问训练集；本轮不缩放，两列直接作为数值输入。
4. 测试集预测，生成 Accuracy、Precision、Recall、F1、混淆矩阵和逐行预测，写入 JSON。
5. 复习时结合错分编号回看数据，解释距离邻域或线性边界的局限。

好瓜为正类。Accuracy=正确数/总数；Precision=TP/(TP+FP)；Recall=TP/(TP+FN)；F1=2PR/(P+R)。分母为零时使用 zero_division=0。混淆矩阵标签顺序固定 [0,1]，行是真实、列是预测，即 [[TN,FP],[FN,TP]]。训练负对数似然记录为总和，仅用于逻辑回归优化诊断，与测试分类指标分开解释。

### 已验证结果

核对基础版本：`8e5c935d25d84084ec774b9fc72ce14a86c38714`。验证日期：2026-10-23，Linux、Python 3.12.14，依赖版本见快速复现与结果 JSON。

训练编号：[16,1,5,4,9,10,17,11,14,6,2]。
测试编号：[3,15,12,13,7,8]，对应真实标签：[1,0,0,0,1,1]。

| 模型 | Accuracy | Precision | Recall | F1 | 混淆矩阵 |
| --- | --- | --- | --- | --- | --- |
| 手写逻辑回归 | 0.5000 | 0.5000 | 0.3333 | 0.4000 | [[2,1],[2,1]] |
| 手写 KNN k=3 | 0.8333 | 0.7500 | 1.0000 | 0.8571 | [[2,1],[0,3]] |

原样保留较低结果，未根据测试集调参。在根目录与其他目录各运行一次，结果一致。测试集只有 6 个样本，一例改变 Accuracy 约 16.7 个百分点，无法据此宣称算法优劣或实际应用效果。后续可预先确定分层交叉验证方案，所有缩放与参数选择在训练折内完成；保留当前结果作为起点，避免反复观察测试集选参数。

## 结果记录模板

复制本段到一次独立实验笔记；结果 JSON 与环境清单同时保存。

```text
实验名 / 日期：
代码 commit SHA：
命令：
Python / NumPy / pandas / scikit-learn / matplotlib 版本：
数据文件 / SHA256：
特征及标签映射：
划分方法 / seed / 训练编号 / 测试编号：
预处理（拟合范围）：
模型 / 超参数 / 初始化 / 阈值：
Accuracy / Precision / Recall / F1：
混淆矩阵（标签顺序与行列含义）：
错分编号（结合 y_true 与 y_pred）：
结果 JSON / 环境清单路径：
观察与解释：
限制 / 下一步假设（训练内部验证）：
```

JSON 的 source_base_commit 记录被复用算法的核对版本；本次实验实际运行的代码 SHA 需另记于笔记。

## 已知输入缺口与最小修正建议

下表除逻辑回归路径错误经过实际复现外，其余为源码检查结论，未逐个执行全部历史示例。

| 文件或部分 | 具体问题与影响 | 最小修正建议 |
| --- | --- | --- |
| requirements.txt | 包含标准库 time、math、collections，无法作为第三方依赖正常安装；pytorch 与代码 import torch 不匹配；CNN 另需 torchvision；版本未固定 | 本轮使用上面的四个固定依赖；后续删除标准库条目，深度学习单独声明 torch、torchvision 并验证兼容版本 |
| Logistic_Regression_plus.py | 实际为 Windows 风格相对路径 `r'.\datasets\watermelon3_0_Ch.csv'`，Linux FileNotFoundError；主程序全量训练只绘图，无测试集 | 当前统一入口已解决实验读取与评价；若直接修原入口，用下方 pathlib 方案 |
| 同文件牛顿法 | 直接求 Hessian 逆，奇异矩阵会报错；exp/log 在大幅度输入可能溢出，随机初始化未固定 | 先用本轮固定种子的梯度下降；后续用 solve 加阻尼、稳定 sigmoid 与 logaddexp，并记录收敛条件 |
| decision_tree.py | 使用内嵌 30 行仿西瓜数据，未读仓库 CSV；连续数值按类别分支；只有构树与打印，没有预测接口或未见值回退 | 先读 CSV 的六个类别列，加 predict 与节点多数类回退；补相同划分和指标后再展示泛化 |
| SVM.py | 用 Iris 前两类及 breast_cancer 内置数据；在划分前 fit 标准化，产生测试信息泄漏 | 先划分，再只在训练集 fit scaler，或用 Pipeline；补分层划分、F1 与记录 |
| SVM_plus.py | TXT 路径同样使用 Windows 反斜杠；期望标签 ±1；默认 max_iter=-1 无硬迭代上限，构造参数 seed 未设置 NumPy 随机种子 | pathlib 定位、将 0 映射 -1、显式 np.random.seed，并设置有限 max_iter；先验证收敛再对比 |
| BP.py | 内嵌数值编码未给出完整映射，正标签仅前 5 行，与 CSV 前 8 行为正不一致；初始化随机 | 从 CSV 统一构造 X/y，记录编码表与种子，加独立评价；核对标签来源后再运行比较 |
| CNN.py | 仓库无 MNIST，首次 download=True 需要外网；缺 torch/torchvision 兼容依赖和固定种子 | 明确数据下载或缓存路径，安装匹配依赖并固定随机性，单列深度学习实验 |
| K_means.py | 模拟数据，Python random 与 NumPy 均未固定；空簇均值可能产生 NaN，只绘图 | 固定两套种子，空簇重置或保留旧中心，补 SSE/轮廓系数与结果文件 |
| Adaboost.py / Bagging.py / Stacking.py / dbscan.py / SVR.py | 使用生成或内嵌数据，多数只绘图；AdaBoost、Stacking 打印训练分数，Bagging 为 OOB；dbscan 无指标；SVR 无留出集 | 明确数据来源与指标含义；分类补留出评价，聚类补轮廓系数和噪声比例，回归补 MAE/RMSE；AdaBoost 的 algorithm 参数还需按所选 sklearn 版本核对兼容性 |

原始逻辑回归与 SVM_plus 的跨平台路径最小修改示例（各自替换旧路径变量）：

```python
from pathlib import Path
root = Path(__file__).resolve().parents[1]
data_path = root / "datasets" / "watermelon3_0_Ch.csv"
# SVM_plus.py 使用：
# path = root / "datasets" / "watermelon3_0a_Ch.txt"
```

已有数据足以完成本轮最小闭环。扩展项目展示仍缺：正式数据来源与许可说明、单位与采集元数据、较大规模独立数据、其余算法统一预测及评价接口。当前仓库未声明许可证，引用或分发前需补充授权说明。

