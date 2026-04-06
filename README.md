# CatAndDog

一个用于练手的猫狗二分类项目：
- 使用 TensorFlow/Keras 在 `cat_and_dog.ipynb` 中完成数据准备、迁移学习训练、评估和可解释性可视化
- 使用 `app` 目录中的 FastAPI + 前端页面实现本地推理演示

## 1. 项目结构

- `cat_and_dog.ipynb`：训练与评估主流程（Colab 远程内核）
- `PetImages/`：本地数据目录（训练主流程在 Colab 中使用 `/content/CatAndDog/PetImages`）
- `app/backend/main.py`：本地推理后端（FastAPI）
- `app/frontend/index.html`：本地推理前端页面
- `app/backend/models/best_finetune.keras`：本地推理模型文件

## 2. 训练流程说明（cat_and_dog.ipynb）

### 2.1 数据集

使用 Microsoft 提供的 Kaggle Cats vs Dogs 压缩包直链下载：

- `https://download.microsoft.com/download/3/e/1/3e1c3f21-ecdb-4869-8368-6deba77b919f/kagglecatsanddogs_5340.zip`

Notebook 会自动：
1. 下载并解压到 `/content/CatAndDog`
2. 清洗损坏图片
3. 过滤无法解码图片（避免训练中断）
4. 按 80/10/10 划分 train/val/test

### 2.2 模型与迁移学习策略

主干模型：EfficientNetB0（`weights=imagenet`）

二阶段迁移学习：
1. **阶段一（特征提取）**
1. 冻结主干网络参数（`base_model.trainable = False`）
2. 只训练分类头（GAP + Dropout + Dense(sigmoid)）
2. **阶段二（微调）**
1. 解冻主干网络末尾部分层（其余层继续冻结）
2. 以更小学习率继续训练

这种做法兼顾：
- 收敛速度（先训头部）
- 上限性能（后续微调）
- 训练稳定性（小学习率微调）

### 2.3 可观测性与训练控制

Notebook 中已经包含：
- 训练指标：`acc`、`auc`、`precision`、`recall`、`loss`
- 验证集同名指标（`val_*`）
- 回调：
1. `EarlyStopping`（基于 `val_loss`）
2. `ReduceLROnPlateau`
3. `ModelCheckpoint`
4. `CSVLogger`
5. `TensorBoard`
- 结果分析：
1. 损失/精度/AUC 曲线
2. 混淆矩阵
3. 分类报告
4. Grad-CAM 可视化

训练结果示例：

![训练损失曲线](assets/training-loss-curve.png)

![训练精度曲线](assets/training-acc-curve.png)

![训练AUC曲线](assets/training-auc-curve.png)

![测试集混淆矩阵](assets/evaluation-confusion-matrix.png)

![Grad-CAM可解释性可视化](assets/interpretability-grad-cam.png)

## 3. 在 Google Colab 中运行训练

你可以使用两种方式：

1. **Colab 网页版直接运行**
2. **VS Code + Colab 扩展，远程连接 Colab 内核运行**

注意：无论哪种方式，只要连接的是 Colab 内核，训练产物默认都保存在 Colab 远端文件系统，而非本地。

### 3.1 运行建议

1. 按单元顺序执行（先环境、再数据、再训练）
2. 训练完成后执行最后一个“打包下载产物”单元
3. 若浏览器自动下载不稳定，优先用 Google Drive 兜底

### 3.2 产物内容与存放位置

每次运行会创建时间戳目录：

- 远端根目录：`/content/CatAndDog/runs/run_YYYYMMDD_HHMMSS/`
- 模型：
1. `/content/CatAndDog/runs/run_*/checkpoints/best_stage1.keras`
2. `/content/CatAndDog/runs/run_*/checkpoints/best_finetune.keras`
- 日志：
1. `/content/CatAndDog/runs/run_*/logs/training_log.csv`
2. `/content/CatAndDog/runs/run_*/logs/tensorboard/`

打包导出单元还会复制到：
- `/content/CatAndDog/exports/`

### 3.3 推荐获取方式（下载不稳定时）

推荐启用 Google Drive 同步：
- 在最后一个导出单元将 `AUTO_COPY_TO_DRIVE = True`
- 产物会复制到：`/content/drive/MyDrive/CatAndDog_exports/`

这样可以从 Google Drive 稳定获取，不依赖浏览器下载弹窗。

## 4. 本地启动推理服务（app）

前提：你已将训练得到的 `best_finetune.keras` 放到 `app/backend/models/best_finetune.keras`。

### 4.1 安装并启动后端

在项目根目录执行：

```powershell
cd app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

健康检查：
- `http://127.0.0.1:8000/health`

推理接口：
- `POST http://127.0.0.1:8000/predict`
- 表单字段：`file`（图片）

### 4.2 启动前端

方式 1（直接打开文件）：
- 打开 `app/frontend/index.html`

方式 2（本地静态服务）：

```powershell
cd app/frontend
python -m http.server 5500
```

访问：
- `http://127.0.0.1:5500`

### 4.3 使用流程

1. 前端上传图片
2. 点击 `Run Inference`
3. 页面显示：
1. 预测标签（Cat 或 Dog）
2. Dog/Cat 概率

前端推理示例：

![前端上传与推理结果展示](assets/frontend-demo-result.png)

## 5. 常见问题

### 5.1 为什么本地找不到 Colab 训练产物？

因为训练在 Colab 远端运行，产物默认保存在 `/content`，不会自动同步到本地。

### 5.2 为什么会出现训练中图像解码报错？

原始数据里可能有损坏图或异常通道图。Notebook 已加入：
- 训练前可解码过滤
- 数据管道 `ignore_errors()` 兜底

### 5.3 指标在阶段切换点有波动正常吗？

正常。第 1 阶段和第 2 阶段（微调）之间会重新编译并调整可训练层，曲线可能在切换点出现短暂波动。

## 6. 环境说明（本次实验）

- 训练环境：Google Colab（GPU T4）
- 开发工具：VS Code + Colab 扩展（远程内核模式）
- 推理部署：本地 FastAPI + 静态前端页面
