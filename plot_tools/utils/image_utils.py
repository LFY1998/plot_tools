"""图像加载、预处理与窗宽窗位工具。"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PIL import Image

from .math_utils import MathUtils


class ImageUtils:
    """封装常用的图像读取与窗口化操作。"""

    @staticmethod
    def load_processed_data(path: str, data_format: str = "pixel", is_color: bool = False):
        """读取磁盘图像/npy 并按需求转换.

        Args:
            path: 文件路径.
            data_format: 'pixel' 或 'miu'.
            is_color: True 表示以 RGB 方式处理.
        """
        if not path or not os.path.exists(path):
            return None
        try:
            if path.endswith(".npy"):
                arr = np.load(path)
                if arr.ndim == 3 and not is_color:
                    arr = arr[arr.shape[0] // 2]
                arr = arr.astype(np.float32)
            else:
                if is_color:
                    img = Image.open(path).convert("RGB")
                    arr = np.array(img).astype(np.float32) / 255.0
                else:
                    img = Image.open(path).convert("L")
                    arr = np.array(img).astype(np.float32) / 255.0

            if is_color and data_format == "miu":
                return arr
            if data_format == "miu":
                return MathUtils.miu2pixel(arr)
            return arr
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None

    @staticmethod
    def apply_windowing(
        img_arr: Optional[np.ndarray], min_hu: float, max_hu: float, win_center: float, win_width: float
    ):
        """对灰度图应用窗宽窗位，彩色图直接归一化到 uint8."""
        if img_arr is None:
            return None
        if img_arr.ndim == 3:
            return (np.clip(img_arr, 0, 1) * 255).astype(np.uint8)

        hu_image = img_arr * (max_hu - min_hu) + min_hu
        min_visible = win_center - (win_width / 2.0)
        max_visible = win_center + (win_width / 2.0)
        denom = max_visible - min_visible
        if denom == 0:
            denom = 1
        display_img = np.clip(hu_image, min_visible, max_visible)
        display_img = (display_img - min_visible) / denom
        display_img = (display_img * 255).astype(np.uint8)
        return display_img
