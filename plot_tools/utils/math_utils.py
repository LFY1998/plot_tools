"""数学辅助函数集合."""

from __future__ import annotations

import numpy as np


class MathUtils:
    """集中图像/CT 数学转换逻辑的静态类。"""

    @staticmethod
    def pixel2HU(img, window=None):
        """按给定窗口把像素值映射到 HU。"""
        if window is None:
            window = [-1024, 3072]
        return img * (window[1] - window[0]) + window[0]

    @staticmethod
    def miu2pixel(miu, HU_range=None):
        """把线衰减系数转换到像素值区间 [0,1]。"""
        miu_water = 0.183
        if miu_water == 0:
            miu_water = 1.0
        hu = (miu - miu_water) * 1e3 / miu_water - 24
        if HU_range is None:
            HU_range = [-1024, 3072]
        denom = HU_range[1] - HU_range[0]
        if denom == 0:
            denom = 1
        img = (hu - HU_range[0]) / denom
        return np.clip(img, 0, 1)

    @staticmethod
    def apply_colormap_jet(norm_data):
        """把 0-1 浮点灰度转换为 Jet 伪彩色 RGB（uint8）。"""
        if norm_data is None:
            return None
        x = np.clip(norm_data, 0, 1)
        r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0, 1)
        g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0, 1)
        b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0, 1)
        rgb = np.stack([r, g, b], axis=-1)
        return (rgb * 255).astype(np.uint8)
