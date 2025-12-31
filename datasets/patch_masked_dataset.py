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
# Dataset：读取 TIFF patch
# =======================
class MaskedTIFFPatchDataset(Dataset):
    """
    与你现有 TIFFPatchDataset 基本一致，只是这里默认不做两视角增强，
    返回单个 patch，用于遮挡重建（mask 在训练时动态生成，以提升随机性）。
    """
    def __init__(self, paths, patch=224, stride=224, random_sample=False, max_patches_per_img=None,
                 chans=(1,), pct_clip=(1, 99), var_thr=5.0):
        self.items = []  # [(path, width, height, count)]
        for p in paths:
            with rasterio.open(p) as ds:
                self.items.append((p, ds.width, ds.height, ds.count))
        self.patch, self.stride = patch, stride
        self.random_sample = random_sample
        self.max_patches_per_img = max_patches_per_img
        self.chans = chans
        self.pct_clip = pct_clip
        self.var_thr = var_thr

        self.index = []
        for i, (p, W, H, C) in enumerate(self.items):
            if random_sample:
                n = max_patches_per_img or max(1, (W // stride) * (H // stride) // 4)
                self.index += [(i, None)] * n
            else:
                for y in range(0, max(1, H - patch + 1), stride):
                    for x in range(0, max(1, W - patch + 1), stride):
                        self.index.append((i, (x, y)))

    def __len__(self): 
        return len(self.index)

    def _read_patch(self, path, x, y):
        with rasterio.open(path) as ds:
            window = Window(x, y, self.patch, self.patch)
            arr = ds.read(indexes=list(self.chans), window=window, boundless=False)  # (C,H,W)
        arr = arr.astype(np.float32)
        # 16-bit 分位拉伸到 [0,1]
        for c in range(arr.shape[0]):
            v = arr[c]
            lo, hi = np.percentile(v, self.pct_clip)
            if hi <= lo: hi = lo + 1.0
            v = (v - lo) / (hi - lo + 1e-6)
            arr[c] = np.clip(v, 0, 1)
        # 丢弃低方差块
        if arr.var() * 255 * 255 < self.var_thr:
            return None
        return arr

    def __getitem__(self, idx):
        img_idx, xy = self.index[idx]
        path, W, H, _ = self.items[img_idx]
        if xy is None:
            x = random.randrange(0, max(1, W - self.patch + 1))
            y = random.randrange(0, max(1, H - self.patch + 1))
        else:
            x, y = xy

        arr = self._read_patch(path, x, y)
        retries = 5
        while arr is None and retries > 0:
            x = random.randrange(0, max(1, W - self.patch + 1))
            y = random.randrange(0, max(1, H - self.patch + 1))
            arr = self._read_patch(path, x, y)
            retries -= 1
        if arr is None:
            arr = np.zeros((len(self.chans), self.patch, self.patch), np.float32)

        img = torch.from_numpy(arr)  # [C,H,W] in [0,1]
        return img