"""ROI 数据模型定义."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from PyQt6.QtCore import QRectF, QPointF
from PyQt6.QtGui import QColor


@dataclass
class ROIInfo:
    """描述 ROI 位置、配色与箭头信息."""

    rect_norm: QRectF
    color: QColor = field(default_factory=lambda: QColor("red"))
    zoom_pos: int = 0
    arrow_start: Optional[QPointF] = None
    arrow_end: Optional[QPointF] = None
    arrow_color: QColor = field(default_factory=lambda: QColor("yellow"))
