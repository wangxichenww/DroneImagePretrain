# ssl_train_simclr_tiff.py
import math, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import rasterio
from rasterio.windows import Window

# ---------- 数据集：按滑窗/随机取 patch，16-bit 分位拉伸 ----------
class TIFFPatchDataset(Dataset):
    def __init__(self, paths, patch=224, stride=224, random_sample=False, max_patches_per_img=None,
                 chans=(1,),  # 选择哪些 band: (1,) 表示第一通道；(1,2) 表示强度+深度
                 pct_clip=(1, 99), var_thr=5.0, two_views_transform=None):
        self.items = []  # [(path, width, height)]
        for p in paths:
            with rasterio.open(p) as ds:
                self.items.append((p, ds.width, ds.height, ds.count))
        self.patch, self.stride = patch, stride
        self.random_sample = random_sample
        self.max_patches_per_img = max_patches_per_img
        self.chans = chans
        self.pct_clip = pct_clip
        self.var_thr = var_thr
        self.two_views_transform = two_views_transform

        # 预生成窗口索引（若 random_sample=True，可只存图级别，在 __getitem__ 随机）
        self.index = []
        for i, (p, W, H, C) in enumerate(self.items):
            if random_sample:
                # 用图级索引占位
                n = max_patches_per_img or max(1, (W//stride)*(H//stride)//4)
                self.index += [(i, None)] * n
            else:
                for y in range(0, H - patch + 1, stride):
                    for x in range(0, W - patch + 1, stride):
                        self.index.append((i, (x, y)))

    def __len__(self): return len(self.index)

    def _read_patch(self, path, x, y):
        with rasterio.open(path) as ds:
            window = Window(x, y, self.patch, self.patch)
            arr = ds.read(indexes=list(self.chans), window=window, boundless=False)
            # arr: (C, H, W), dtype=uint16/float
        arr = arr.astype(np.float32)
        # 按通道做分位数拉伸
        for c in range(arr.shape[0]):
            v = arr[c]
            lo, hi = np.percentile(v, self.pct_clip)
            if hi <= lo: hi = lo + 1.0
            v = (v - lo) / (hi - lo + 1e-6)
            arr[c] = np.clip(v, 0, 1)
        # 丢弃低方差块
        if arr.var() * 255 * 255 < self.var_thr:
            return None
        return arr  # (C,H,W) in [0,1]

    def __getitem__(self, idx):
        img_idx, xy = self.index[idx]
        path, W, H, _ = self.items[img_idx]
        if xy is None:
            # 随机采样
            x = random.randrange(0, max(1, W - self.patch + 1))
            y = random.randrange(0, max(1, H - self.patch + 1))
        else:
            x, y = xy

        arr = self._read_patch(path, x, y)
        # 可能命中低方差块，简易回退重采
        retries = 5
        while arr is None and retries > 0:
            x = random.randrange(0, max(1, W - self.patch + 1))
            y = random.randrange(0, max(1, H - self.patch + 1))
            arr = self._read_patch(path, x, y)
            retries -= 1
        if arr is None:
            arr = np.zeros((len(self.chans), self.patch, self.patch), np.float32)

        # 转 Tensor
        img = torch.from_numpy(arr)  # CxHxW
        if self.two_views_transform is not None:
            v1 = self.two_views_transform(img)
            v2 = self.two_views_transform(img)
            return v1, v2
        return img, img