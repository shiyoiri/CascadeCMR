# CascadeCMR — Cardiac MRI Multi-Modal Segmentation

PyTorch 实现的心脏 MRI 多模态自动分割，采用两阶段级联方案：

- **Stage 1**：输入 C0、LGE、T2 三个序列，预测心肌区域。
- **Stage 2**：输入 C0、LGE、T2 三个序列，预测病理区域（水肿 + 梗死）。

模型主体为带 Attention Gate、T2 可学习增强模块和 Deep Supervision 的 U-Net。支持 5 折交叉验证、EMA、梯度累积、早停、warmup + cosine 学习率调度，Stage 1 后生成软概率图用于可选 ROI 裁剪。

## 项目结构

```
├── config.py          # 训练配置、数据路径、模型超参
├── preprocess.py      # 原始 3D NIfTI 数据预处理与 2D 切片保存
├── dataset.py         # CMRDataset、数据增强、ROI crop、case-level subset
├── model.py           # Attention U-Net、T2Enhance、Deep Supervision
├── losses.py          # Dice、Tversky、Focal、HybridLoss
└── train.py           # 两阶段 5 折训练入口
```

## 环境依赖

Python 3.10+ / 3.12，主要依赖：

```bash
pip install torch torchvision torchaudio
pip install numpy scipy opencv-python nibabel SimpleITK pillow tensorboard
```

## 数据格式

在 `config.py` 中修改数据路径：

```python
_shared_data = Path("/your/dataset/path")
input_root = _shared_data / "Train"
output_root = _shared_data / "Train_pre"
data_root = _shared_data / "Train_pre"
test_data_root = _shared_data / "Test_pre"
```

原始数据按病例存放 3D NIfTI：

```text
Dataset/
└── Train/
    ├── Case001/
    │   ├── Case001_C0.nii.gz
    │   ├── Case001_LGE.nii.gz
    │   ├── Case001_T2.nii.gz
    │   └── Case001_gd.nii.gz
    └── Case002/
        └── ...
```

预处理后转为 2D 切片：

```text
Train_pre/
└── Case_001/
    ├── C0/    → Case_001_C0_z000.nii.gz ...
    ├── LGE/   → Case_001_LGE_z000.nii.gz ...
    ├── T2/    → Case_001_T2_z000.nii.gz ...
    └── Label/ → Case_001_Label_z000.nii.gz ...
```

标签映射（`preprocess.py`）：

| 原始值 | 训练值 | 含义 |
|--------|--------|------|
| 0      | 0      | 背景 |
| 200    | 1      | 心肌 |
| 1220   | 2      | 心肌 |
| 2221   | 3      | 心肌 |
| 600    | 4      | 水肿 |
| 500    | 5      | 梗死 |

`dataset.py` 将标签转为训练通道：

- `label_mode="myo"` → 1 通道，1/2/3 合并为心肌
- `label_mode="pathology_only"` → 2 通道，水肿 + 梗死
- `label_mode="full"` → 3 通道，心肌 + 水肿 + 梗死

## 预处理

```bash
python preprocess.py
# 或指定路径
python preprocess.py --input_root /path/to/Dataset/Train --output_root /path/to/Dataset/Train_pre
```

步骤：3D N4 bias correction → 0.5%-99.5% 百分位裁剪 → volume-level z-score → 保存为 512×512 2D 切片。

## 训练

在 `config.py` 中确认超参后启动：

```bash
python train.py
```

训练流程：
1. 加载全部预处理切片，按病例统计病理负担和心肌比例
2. 构建 5 折 case-level 双维分层划分（burden + myo%）
3. Stage 1 训练心肌分割模型
4. 各折 Stage 1 模型生成心肌软概率图
5. Stage 2 训练病理分割模型（Focal Loss 为主，γ=2, α=0.75, weight=0.7）
6. 输出每折 Dice 和 CV 均值

权重保存：

```text
checkpoints/plan_c_full/
├── best_model_stage1_fold0.pth ... best_model_stage1_fold4.pth
├── best_model_stage2_fold0.pth ... best_model_stage2_fold4.pth
└── masks/fold{0..4}/  → S1 软概率图
```

已完成的 checkpoint 会自动跳过，支持断点续训（`latest_*.pth`）。

## 模型架构

`model.py` — `SimpleUNet`：

- `DoubleConv`：Conv2d + GroupNorm + ReLU + Dropout ×2
- `AttentionGate`：skip connection 空间注意力
- `T2Enhance`：C0/LGE/T2 分别 embedding 后融合
- encoder/decoder：4 层下采样 + 转置卷积上采样
- aux heads：decoder 中间层辅助监督

默认配置：`base_channels=128`, `encoder_depth=4`, `dropout=0.25`

Stage 2 输入为 C0+LGE+T2 三通道（Plan C，不拼接 Stage 1 mask）。

## 损失函数

`losses.py` — `HybridLoss` 组合：

| 组件 | Stage 1 权重 | Stage 2 权重 |
|------|-------------|-------------|
| DiceLoss | 0.5 | 0.15 |
| TverskyLoss | 0.3 | 0.15 |
| FocalLoss (γ=2, α=0.75) | 0.2 | **0.7** |

支持 deep supervision 辅助输出。

## CV 结果

Plan C Full，5-fold case-level 双维分层：

- **Stage 1 (Myo)**：CV 0.8858 ± 0.0124
- **Stage 2 (Patho)**：Best Fold 5 0.9049

## License

MIT
