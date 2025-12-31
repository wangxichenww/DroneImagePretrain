# DroneImagePretrain

基于 Vision Transformer (ViT) 的 Masked Autoencoder (MAE) 无监督预训练项目，专门用于无人机图像数据的预训练和评估。

## 📋 项目简介

本项目实现了基于 MAE 架构的无监督预训练方法，用于学习无人机图像数据的通用表示。MAE 通过随机遮挡图像块并重建被遮挡区域来学习图像特征，无需标注数据即可进行预训练。

### 核心特性

- ✅ **MAE 架构**: 基于 Vision Transformer 的 Masked Autoencoder 实现
- ✅ **无人机图像支持**: 专门处理 TIFF 格式的无人机遥感图像
- ✅ **灵活的数据处理**: 支持滑窗采样和随机采样两种模式
- ✅ **多种 Mask 策略**: 支持块级（block）和网格级（grid）mask 生成
- ✅ **混合精度训练**: 支持 AMP (Automatic Mixed Precision) 加速训练
- ✅ **评估功能**: 提供完整的训练和评估流程

## 🛠️ 环境要求

- Python >= 3.10
- PyTorch >= 2.0.0
- CUDA >= 12.0 (推荐，用于 GPU 加速)
- 其他依赖包见 `requirements.txt`

### 主要依赖

- `torch`: PyTorch 深度学习框架
- `rasterio`: 用于读取和处理 TIFF 格式的遥感图像
- `numpy`: 数值计算
- `torchvision`: 图像处理和模型工具

## 📦 安装

1. 克隆项目：
```bash
git clone <repository-url>
cd DroneImagePretrain
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

如果没有 `requirements.txt`，可以手动安装：
```bash
pip install torch torchvision numpy rasterio
```

## 📁 项目结构

```
DroneImagePretrain/
├── backbone/              # Vision Transformer backbone 实现
├── datasets/              # 数据集相关代码
│   ├── tiff_dataset.py           # TIFF 图像数据集（用于 SimCLR 等）
│   └── patch_masked_dataset.py   # 用于 MAE 的 masked patch 数据集
├── decoder/               # 解码器实现
│   ├── patch/            # Patch 级别解码器
│   └── Sim/              # SimCLR 相关解码器
├── train_path.py         # MAE 训练和评估函数
├── train_simclr.py       # SimCLR 训练脚本（可选）
└── README.md             # 项目说明文档
```

## 🚀 使用方法

### 数据准备

1. 准备 TIFF 格式的无人机图像数据
2. 将图像文件路径整理成列表，支持多文件

### 训练 MAE 模型

使用 `train_path.py` 中的函数进行训练。基本使用示例：

```python
from train_path import train_epoch_masked, eval_epoch_masked
from datasets.patch_masked_dataset import MaskedTIFFPatchDataset
from torch.utils.data import DataLoader

# 准备数据集
tiff_paths = ['path/to/image1.tif', 'path/to/image2.tif', ...]
dataset = MaskedTIFFPatchDataset(
    paths=tiff_paths,
    patch=224,              # patch 大小
    stride=224,             # 滑窗步长
    random_sample=False,    # 是否随机采样
    chans=(1,),             # 使用的通道（如单通道灰度图）
    pct_clip=(1, 99),       # 分位数裁剪范围
    var_thr=5.0             # 方差阈值（过滤低方差块）
)

dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)

# 定义模型（需要实现 ViT-based MAE 模型）
# model = YourMAEModel(...)

# 训练
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

for epoch in range(num_epochs):
    loss = train_epoch_masked(
        model=model,
        loader=dataloader,
        optimizer=optimizer,
        device=device,
        mask_mode='block',      # 'block' 或 'grid'
        block_or_grid=16,       # mask 块大小
        mask_ratio=0.6,         # 遮挡比例
        loss_type='l2',         # 'l2' 或 'l1'
        amp=True                 # 混合精度训练
    )
    print(f'Epoch {epoch}, Loss: {loss:.4f}')
```

### 评估模型

```python
# 评估
eval_loss = eval_epoch_masked(
    model=model,
    loader=eval_dataloader,
    device=device,
    mask_mode='block',
    block_or_grid=16,
    mask_ratio=0.6,
    loss_type='l2'
)
print(f'Evaluation Loss: {eval_loss:.4f}')
```

## ⚙️ 配置参数说明

### 数据集参数

- `patch`: Patch 大小，默认 224（需与 ViT 的 patch size 匹配）
- `stride`: 滑窗步长，默认 224（非重叠采样）
- `random_sample`: 是否随机采样，`True` 为随机，`False` 为滑窗
- `max_patches_per_img`: 每张图像最大采样 patch 数（仅当 `random_sample=True` 时有效）
- `chans`: 使用的通道索引，如 `(1,)` 表示单通道，`(1,2,3)` 表示多通道
- `pct_clip`: 分位数裁剪范围，用于归一化，默认 `(1, 99)`
- `var_thr`: 方差阈值，过滤低方差（信息量少）的 patch，默认 5.0

### 训练参数

- `mask_mode`: Mask 生成模式，`'block'` 或 `'grid'`（两者实现等价）
- `block_or_grid`: Mask 块大小，默认 16（需能被图像尺寸整除）
- `mask_ratio`: 遮挡比例，默认 0.6（60% 的区域被遮挡）
- `loss_type`: 损失函数类型，`'l2'`（MSE）或 `'l1'`（MAE）
- `amp`: 是否使用混合精度训练，默认 `True`

## 🔬 MAE 原理

MAE (Masked Autoencoder) 的核心思想：

1. **编码阶段**: 将图像分割成 patch，随机遮挡部分 patch，只对可见 patch 进行编码
2. **解码阶段**: 使用编码特征和 mask token 重建被遮挡的 patch
3. **损失计算**: 仅在遮挡区域计算重建损失，迫使模型学习有意义的表示

本项目实现了块级 mask 策略，按固定大小的块（如 16×16）随机遮挡，更适合处理遥感图像的局部结构。

## 📊 评估指标

- **重建损失**: 在遮挡区域上的 L1/L2 重建误差
- **下游任务性能**: 将预训练模型用于下游任务（分类、分割等）的性能

## 🔧 扩展功能

### 自定义模型

需要实现符合以下接口的 MAE 模型：

```python
class MAEModel(nn.Module):
    def __init__(self, ...):
        # 初始化 ViT encoder 和 decoder
        pass
    
    def forward(self, x_masked):
        # x_masked: [B, C, H, W] 被遮挡的图像
        # 返回: [B, C, H, W] 重建的图像
        return reconstructed_image
```

### 支持 SimCLR 训练

项目还包含 `train_simclr.py`，可用于对比学习预训练（可选）。

## 📝 注意事项

1. **内存管理**: 处理大尺寸 TIFF 图像时注意内存使用，可通过调整 `stride` 和 `max_patches_per_img` 控制
2. **数据预处理**: 16-bit 图像会自动进行分位数拉伸到 [0,1] 范围
3. **低方差过滤**: 自动过滤方差过低的 patch，避免训练无效数据
4. **GPU 加速**: 推荐使用 GPU 训练，可通过 `device='cuda'` 指定

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

[添加许可证信息]

## 🙏 致谢

- MAE 论文: [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377)
- Vision Transformer: [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)

---

如有问题或建议，请提交 Issue。
