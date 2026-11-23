# 固定272例前列腺碳离子放疗 F4 三轴摆位偏移预测（独立审查与重写仓库）

本仓库仅包含算法代码、中文研究方案、合成数据测试与带中文注释的交互运行版 Notebook，**不含任何患者原始数据、DICOM 或受限输出文件**（已通过 `.gitignore` 严格屏蔽）。

## 文件说明

- `方案.md`：独立审查报告、两类划分反向分析、原始文献对照、公式定义、多模态特征增量方案与预定五项替换规则
- `models.py`：核心统计模型库（三轴联合 REML、`Gaussian_Nugget_AR1`、平面解耦锚定 `VSOMPredictor`、内层 NLL 选参、Smyth 2004 经验贝叶斯随机波动 SD）
- `ml_features.py`：多模态基线特征工程与机器学习扩展库（临床基线 8 项 + 计划 CT 体廓与局部脂肪 5 项 + 双侧股骨头骨性几何 5 项，残差收缩 Huber / 2 层正则 MLP + 保形 95% 区间 + 次要终点 log-SD 对照）
- `run_evaluation.py`：主评估脚本（支持 `--synthetic-smoke` 合成测试与固定 272 例正式建模、SHA-256 冻结校验、原始 SREG DICOM 抽查与多模态质控门控）
- `test_rewrite.py`：纯合成数据数学与端到端 `pytest` 测试套件（11 项测试）
- `F4摆位偏移预测_交互运行版.ipynb`：中文注释交互版（默认 `RUN_REAL_272 = False` 合成演示模式；确认后改为 `True` 即可运行正式 272 例）

## 常用命令（PowerShell）

### 1. 运行静态检查与合成单元测试（不触碰真实 272 例数据）
```powershell
$py = 'C:\Users\13938\AppData\Local\Programs\Python\Python311\python.exe'
& $py -m py_compile models.py ml_features.py run_evaluation.py test_rewrite.py
& $py -m pytest -v test_rewrite.py
```

### 2. 审定后运行固定 272 例正式建模
```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$py = 'C:\Users\13938\AppData\Local\Programs\Python\Python311\python.exe'
& $py run_evaluation.py --workspace 'F:\90例数据' --out 'F:\90例数据\outputs\固定272例F4独立审查重写_20261122_v1' --dicom-spot-check 5
```
