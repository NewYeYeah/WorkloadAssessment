### 1. 项目设计核心理念

1. **专业化前处理**：EEG 信号极其敏感，强制集成 **MNE-Python** 库进行专业的伪影去除（Artifact Removal）和滤波，而非简单的 Numpy 计算。
2. **SOTA 轻量化模型**：脑电分支采用 **EEGNet**，这是目前处理 EEG 信号最经典的轻量级卷积网络，能有效提取时空特征。
3. **模块化编码器**：将 ECG/EMG 通用化为标准 1D-CNN，将车辆/眼动通用化为 RNN Encoder，降低代码冗余。
4. **注意力融合**：在特征融合层引入 **Attention 机制**，让模型自动学习“何时该信赖哪种传感器”。

------

### 2. 项目目录结构

建议采用如下标准化的深度学习工程结构：

Plaintext

```
DeepDriverLoad/
│
├── configs/                    # [配置中心]
│   ├── dataset_config.yaml     # 路径、采样率、通道定义、窗口大小(T)
│   └── model_config.yaml       # EEGNet参数、CNN核大小、LSTM维度、LR等
│
├── data/                       # [数据工程核心]
│   ├── raw/                    # 原始数据 (只读)
│   ├── processed/              # 预处理后的 .npy 或 .pkl 文件
│   ├── loader.py               # PyTorch/TF Dataset 类定义
│   ├── preprocessing/          # 信号处理逻辑
│   │   ├── mne_pipeline.py     # 核心：基于 MNE 的 EEG 清洗类
│   │   ├── signal_utils.py     # 通用滤波、归一化、重采样
│   │   └── aligner.py          # 核心：多模态时间戳同步与切片逻辑
│   └── raw_importer.py         # 负责读取不同格式原始文件
│
├── models/                     # [模型定义]
│   ├── encoders/
│   │   ├── eegnet.py           # 核心：复现 EEGNet 结构
│   │   ├── physio_cnn.py       # 通用 1D-CNN (用于 ECG/EMG)
│   │   └── temporal_rnn.py     # LSTM/GRU (用于车辆/眼动)
│   ├── layers/
│   │   └── attention.py        # 实现 SE-Block 或 Multi-head Attention
│   └── fusion_framework.py     # 组装各 Encoder 并定义分类头
│
├── experiments/                # [实验记录]
│   ├── checkpoints/            # 模型权重
│   └── logs/                   # TensorBoard 日志
│
├── scripts/                    # [执行脚本]
│   ├── step1_preprocess.py     # 运行 MNE 清洗和数据对齐，生成中间文件
│   ├── step2_train.py          # 训练主循环
│   ├── step3_evaluate.py       # 评估与混淆矩阵生成
│   └── utils.py                # 辅助函数 (Metric计算, Seed固定)
│
└── main.py                     # 项目统一入口 (可选)
```

------

### 3. 关键模块详细实现规划

#### 3.1 数据处理模块 (`data/preprocessing/`)

这是项目成败的关键。

- **`mne_pipeline.py` (类: `EEGProcessor`)**
  - **功能**：封装 MNE 的操作。
  - **关键方法**：
    - `load_raw()`: 读取 `.edf`, `.bdf` 或 `.csv` 并转换为 `mne.Raw` 对象。
    - `filter()`: 执行带通滤波 (Band-pass, e.g., 1-40Hz) 去除漂移和高频噪点。
    - `artifact_repair()`: **关键步骤**。使用 MNE 的 ICA (独立成分分析) 自动识别并剔除眼电 (EOG) 和肌电 (EMG) 伪影。
    - `get_epochs()`: 输出清洗后的 Numpy 数组。
  - **引用库**：`import mne`
- **`aligner.py` (类: `MultimodalSynchronizer`)**
  - **功能**：解决 1024Hz (ECG) vs 256Hz (EEG) vs 20Hz (Car) 的对齐问题。
  - **实现逻辑**：
    1. **锚点选择**：以 EEG 的时间轴 (256Hz) 为基准。
    2. **重采样 (Resampling)**：
       - ECG/EMG (1024Hz) -> 降采样至 256Hz (与 EEG 对齐，方便后续处理) 或保持独立频率但在窗口切分时对齐时间戳。**建议：** ECG降采样至 256Hz 可大幅减少显存占用且不丢失R波特征。
       - 车辆/眼动 (20Hz/50Hz) -> 保持原频率，通过**时间戳索引**进行匹配。
    3. **滑动窗口 (Sliding Window)**：定义窗口长度 $T$ (如 5秒)。
       - Output EEG/ECG: shape `(C, 5*256)`
       - Output Vehicle: shape `(C, 5*20)`

#### 3.2 模型定义模块 (`models/`)

- **`encoders/eegnet.py` (类: `EEGNet`)**
  - **功能**：实现 Compact-CNN 结构。
  - **结构细节**：
    1. `Conv2d`: Temporal Convolution (提取时间特征)。
    2. `DepthwiseConv2d`: Spatial Filter (提取不同脑电通道的空间特征)。
    3. `SeparableConv2d`: 进一步提取特征并减少参数。
    4. `AvgPool`: 降维。
  - **输入**：`(Batch, 1, Channels, TimePoints)` (注意 EEGNet 通常需要 4D 输入)。
- **`encoders/physio_cnn.py` (类: `TimeSeriesEncoder`)**
  - **功能**：处理 ECG 和 EMG。
  - **结构**：标准 3层 1D-CNN + BatchNorm + ReLU + MaxPool。
  - **复用性**：ECG 和 EMG 实例化同一个类，只是输入通道数参数不同。
- **`fusion_framework.py` (类: `CognitiveLoadModel`)**
  - **功能**：端到端模型组装。
  - **流程**：
    1. `x_eeg` -> `EEGNet` -> `feat_eeg`
    2. `x_ecg` -> `TimeSeriesEncoder` -> `feat_ecg`
    3. `x_veh` -> `LSTM` -> `feat_veh`
    4. **Fusion**: `concat([feat_eeg, feat_ecg, feat_veh])`
    5. **Attention**: 经过一个 `SE-Block` (Squeeze-and-Excitation)，学习特征通道的权重。
    6. **Classifier**: `Dense` -> `Softmax` (输出 1-5 分)。

------

### 4. 项目实施步骤与关键点 (Roadmap)

请严格按照以下顺序执行，不要试图一步到位。

#### 阶段一：数据工程 (耗时约 40%)

1. **格式统一**：编写脚本将所有原始数据转换为统一的结构（建议处理成 Pandas DataFrame 或 MNE Raw 对象列表）。
2. **MNE 调试**：抽取一个受试者的 EEG 数据，在 Notebook 中运行 MNE 流程，可视化 ICA 剔除眼电的效果，确保信号干净。
3. **硬同步**：编写 `step1_preprocess.py`。
   - **关键点**：确保切分出的第 $i$ 个 EEG 窗口和第 $i$ 个 车辆数据窗口，在绝对时间上是重合的。如果时间戳对不齐，模型学不到因果关系。
   - **产出**：保存处理好的数据集为 `.npy` 文件 (e.g., `X_eeg.npy`, `X_vehicle.npy`, `Y_labels.npy`)。

#### 阶段二：单模态基线验证 (耗时约 20%)

- **目的**：验证各 Encoder 是否工作正常。
- **操作**：
  - 仅使用 EEG 数据训练 EEGNet，记录 Accuracy。
  - 仅使用 车辆数据训练 LSTM，记录 Accuracy。
  - *预期*：EEG 应该比随机猜测好，车辆数据可能在特定路况下表现好。

#### 阶段三：多模态融合与训练 (耗时约 30%)

1. 编写 `fusion_framework.py`，将各分支拼接。
2. **加入 Attention**：这是提升论文档次和模型效果的关键点。
3. **处理样本不平衡**：如果 Label=2 的数据很多，Label=5 的很少，需要在 Loss 函数中使用 `class_weights`。

#### 阶段四：评估与解释 (耗时约 10%)

1. 计算混淆矩阵。
2. (进阶) 使用 **Grad-CAM** 或分析 Attention 层的权重，解释模型在判断“高负荷”时，更关注 EEG 的哪个频段或哪个传感器。

### 5. 可行性总结与技术护栏

- **为什么用 MNE + EEGNet？**
  - 这是学术界处理 EEG 的标准范式。MNE 提供了最鲁棒的去噪能力，EEGNet 提供了参数量最少但效果最好的特征提取能力。这种组合极大降低了因为“数据太脏”或“模型过拟合”导致失败的风险。
- **最大的坑在哪里？**
  - **内存溢出 (OOM)**：如果一次性加载所有生理信号的高频数据，内存会爆。
  - **解决方案**：在 `loader.py` 中使用 **Lazy Loading** (只保存文件路径，训练时实时读取切片) 或者将数据保存为 `.npy` 的 `mmap_mode`。
- **对齐误差**：
  - **护栏**：在 `step1_preprocess.py` 中加入 `assert` 语句，强制检查不同模态的数据长度是否严格对应（例如 `assert len(eeg_window) // ratio == len(vehicle_window)`）。