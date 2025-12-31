import math, random, os, json, time
import numpy as np
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import rasterio
from rasterio.windows import Window


# =======================
# Mask 生成器
# =======================
def make_block_mask(h, w, block, mask_ratio) -> torch.Tensor:
    """
    按固定 block 大小（如 16x16）随机抹去若干块。
    返回 [1,H,W] 的 {0/1} mask，1 表示“被遮挡”区域。
    """
    assert h % block == 0 and w % block == 0, "H/W 必须能整除 block"
    gh, gw = h // block, w // block
    total = gh * gw
    num_mask = int(round(total * mask_ratio))
    idx = torch.randperm(total)[:num_mask]
    mask_grid = torch.zeros(gh * gw, dtype=torch.float32)
    mask_grid[idx] = 1.0
    mask_grid = mask_grid.view(gh, gw).unsqueeze(0)  # [1,gh,gw]
    mask = torch.nn.functional.interpolate(mask_grid.unsqueeze(0), size=(h, w), mode="nearest").squeeze(0)  # [1,H,W]
    return mask  # [1,H,W]

def make_patchgrid_mask(h, w, grid, mask_ratio) -> torch.Tensor:
    """
    与上类似，但 grid 可与 block 等价，语义上强调“按网格 patch”遮挡。
    """
    return make_block_mask(h, w, grid, mask_ratio)


def train_epoch_masked(model: nn.Module, loader: DataLoader, optimizer, device: str,
                       mask_mode: str = "block", block_or_grid: int = 16,
                       mask_ratio: float = 0.6, loss_type: str = "l2", amp: bool = True):
    """
    只在“被遮挡区域”上计算重建损失。
    mask_mode: "block" / "grid"（两者等价实现）
    loss_type: "l2" / "l1"
    """
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    total, count = 0.0, 0

    for img in loader:
        img = img.to(device, non_blocking=True)  # [B,C,H,W]
        B, C, H, W = img.shape

        # 生成 mask 并构造 masked 输入
        if mask_mode == "block":
            masks = torch.stack([make_block_mask(H, W, block_or_grid, mask_ratio) for _ in range(B)], dim=0).to(device)  # [B,1,H,W]
        else:
            masks = torch.stack([make_patchgrid_mask(H, W, block_or_grid, mask_ratio) for _ in range(B)], dim=0).to(device)

        x_masked = img * (1.0 - masks)  # 把被遮挡区域置零（也可以置均值）

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            pred = model(x_masked)  # [B,C,H,W]，与 img 同形
            if loss_type == "l1":
                diff = torch.abs(pred - img)
            else:
                diff = (pred - img) ** 2

            # 只在被遮挡区域计算
            loss = (diff * masks).sum() / (masks.sum() * C + 1e-6)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total += loss.item() * B
        count += B

    return total / max(1, count)


@torch.no_grad()
def eval_epoch_masked(model: nn.Module, loader: DataLoader, device: str,
                      mask_mode: str = "block", block_or_grid: int = 16,
                      mask_ratio: float = 0.6, loss_type: str = "l2"):
    model.eval()
    total, count = 0.0, 0

    for img in loader:
        img = img.to(device)
        B, C, H, W = img.shape
        if mask_mode == "block":
            masks = torch.stack([make_block_mask(H, W, block_or_grid, mask_ratio) for _ in range(B)], dim=0).to(device)
        else:
            masks = torch.stack([make_patchgrid_mask(H, W, block_or_grid, mask_ratio) for _ in range(B)], dim=0).to(device)

        x_masked = img * (1.0 - masks)
        pred = model(x_masked)

        if loss_type == "l1":
            diff = torch.abs(pred - img)
        else:
            diff = (pred - img) ** 2

        loss = (diff * masks).sum() / (masks.sum() * C + 1e-6)
        total += loss.item() * B
        count += B

    return total / max(1, count)
