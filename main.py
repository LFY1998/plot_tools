import sys
import os
import glob
import math
import numpy as np
from pathlib import Path
from PIL import Image
import json  # <--- 新增
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QFileDialog,
    QGridLayout,
    QScrollArea,
    QFrame,
    QComboBox,
    QColorDialog,
    QMessageBox,
    QGroupBox,
    QFormLayout,
    QSpinBox,
    QDoubleSpinBox,
    QRadioButton,
    QButtonGroup,
    QCheckBox,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QTabWidget,
    QSizePolicy,
)
from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QPointF, QRectF, QSize, QMimeData
from PyQt6.QtGui import (
    QPixmap,
    QImage,
    QPainter,
    QPen,
    QColor,
    QFont,
    QDrag,
    QPolygonF,
    QKeyEvent,
)

# ==========================================
# 0. 基础工具类
# ==========================================


class MathUtils:
    @staticmethod
    def pixel2HU(img, window=None):
        if window is None:
            window = [-1024, 3072]
        return img * (window[1] - window[0]) + window[0]

    @staticmethod
    def miu2pixel(miu, HU_range=None):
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
        """
        将 0-1 的浮点灰度图转换为 Jet 伪彩色 RGB 图像 (numpy uint8)
        """
        if norm_data is None:
            return None

        # Clip to 0-1
        x = np.clip(norm_data, 0, 1)

        # Jet color map implementation: Blue -> Cyan -> Green -> Yellow -> Red
        r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0, 1)
        g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0, 1)
        b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0, 1)

        rgb = np.stack([r, g, b], axis=-1)
        return (rgb * 255).astype(np.uint8)


class ImageUtils:
    @staticmethod
    def load_processed_data(path, data_format="pixel", is_color=False):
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
            else:
                return arr
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None

    @staticmethod
    def apply_windowing(img_arr, min_hu, max_hu, win_center, win_width):
        if img_arr is None:
            return None
        # 如果已经是RGB或三通道，直接返回uint8
        if img_arr.ndim == 3:
            return (np.clip(img_arr, 0, 1) * 255).astype(np.uint8)

        # 灰度图进行窗宽窗位调整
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


# ==========================================
# 1. 自定义控件
# ==========================================


class NoScrollComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, e):
        e.ignore()


class ROIInfo:
    def __init__(self, rect_norm, color=QColor("red"), zoom_pos=0):
        self.rect_norm = rect_norm
        self.color = color
        self.zoom_pos = zoom_pos  # 0:TL, 1:TR, 2:BL, 3:BR
        self.arrow_start = None
        self.arrow_end = None
        self.arrow_color = QColor("yellow")


class ManualFileWidget(QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            "ManualFileWidget { border: 1px solid #ccc; border-radius: 4px; margin: 2px; background-color: #f0f8ff; }"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        self.status_light = QLabel()
        self.status_light.setFixedSize(16, 16)
        self.set_status(False)
        layout.addWidget(self.status_light)

        self.chk_enable = QCheckBox(title)
        self.chk_enable.setChecked(True)
        self.chk_enable.setFixedWidth(80)

        self.line_name = QLineEdit(title)
        self.line_name.setFixedWidth(60)

        self.line_path = QLineEdit()
        self.line_path.setPlaceholderText("File path...")
        self.line_path.setReadOnly(True)

        self.btn_browse = QPushButton("...")
        self.btn_browse.setFixedWidth(30)
        self.btn_browse.clicked.connect(self.browse_file)

        self.combo_format = NoScrollComboBox()
        self.combo_format.addItems(["Pixel", "μ"])
        self.combo_format.setFixedWidth(70)

        layout.addWidget(self.chk_enable)
        layout.addWidget(self.line_name)
        layout.addWidget(self.line_path)
        layout.addWidget(self.btn_browse)
        layout.addWidget(self.combo_format)

        self.full_path = None
        self.setProperty("is_manual", True)

    def set_status(self, found):
        color = "#4CAF50" if found else "#9E9E9E"
        self.status_light.setStyleSheet(
            f"background-color: {color}; border-radius: 8px; border: 1px solid gray;"
        )

    def browse_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.png *.jpg *.tiff *.npy)"
        )
        if f:
            self.set_file_path(f)

    def set_file_path(self, path):
        if path and os.path.exists(path):
            self.full_path = path
            self.line_path.setText(os.path.basename(path))
            self.chk_enable.setChecked(True)
            self.set_status(True)
        else:
            self.set_status(False)


class FileSelectionWidget(QWidget):
    def __init__(self, model_name, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            "FileSelectionWidget { border: 1px solid #eee; border-radius: 4px; margin: 1px; }"
        )

        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(5, 5, 5, 5)

        self.status_light = QLabel()
        self.status_light.setFixedSize(16, 16)
        self.set_status(False)
        self.layout.addWidget(self.status_light)

        self.chk_show = QCheckBox()
        self.chk_show.setChecked(True)
        self.chk_show.setFixedWidth(20)

        self.line_model_name = QLineEdit(model_name)
        self.line_model_name.setMinimumWidth(80)

        self.combo_file = NoScrollComboBox()
        self.combo_file.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )

        self.combo_format = NoScrollComboBox()
        self.combo_format.addItems(["Pixel", "μ"])
        self.combo_format.setFixedWidth(80)

        self.layout.addWidget(self.chk_show)
        self.layout.addWidget(self.line_model_name)
        self.layout.addWidget(self.combo_file)
        self.layout.addWidget(self.combo_format)

        self.setProperty("is_manual", False)

    def set_status(self, found):
        color = "#4CAF50" if found else "#F44336"
        self.status_light.setStyleSheet(
            f"background-color: {color}; border-radius: 8px; border: 1px solid gray;"
        )
        self.status_light.setToolTip(
            "File Matched" if found else "File Not Found / Name Mismatch"
        )


class DraggableImagePanel(QWidget):
    roi_created = pyqtSignal(QRectF)
    swap_trigger = pyqtSignal(int, int)
    arrow_drawn = pyqtSignal(int, QPointF, QPointF)
    drawing_cancelled = pyqtSignal()

    def __init__(self, index, parent=None):
        super().__init__(parent)
        self.index = index
        self.raw_data = None
        self.display_data = None
        self.gt_data = None
        self.heatmap_norm_value = None

        self.caption = ""
        self.roi_items = []

        self.associated_list_widget = None

        self.show_label_inside = False
        self.label_color = QColor("black")

        self.view_mode = "Corner"
        self.show_heatmap = False

        self.can_draw_roi = False
        self.is_drawing_roi = False
        self.is_swap_mode = False
        self.is_drawing_arrow = False
        self.target_arrow_roi_index = -1

        self.start_pos = QPoint()
        self.current_pos = QPoint()
        self.zoom_rects_cache = {}

        self.setMinimumSize(200, 200)
        # self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # --- Sizing Helpers ---
    def get_extra_rows(self):
        if self.view_mode != "Bottom":
            return 0
        valid_rois = self.roi_items[:2]
        needed_slots = 0
        if len(valid_rois) > 0:
            if self.show_heatmap:
                needed_slots = len(valid_rois) * 2
            else:
                needed_slots = len(valid_rois)

        extra_rows = 0
        if needed_slots > 0:
            extra_rows = 1
        if needed_slots > 2:
            extra_rows = 2
        return extra_rows

    def get_virtual_aspect(self):
        if self.display_data is None:
            return 1.0
        h, w = self.display_data.shape[:2]
        if h == 0:
            return 1.0

        extra_rows = self.get_extra_rows()
        total_h_ratio = 1.0 + (extra_rows * 0.5)
        return w / (h * total_h_ratio)

    def sizeHint(self):
        base_w = 300
        aspect = self.get_virtual_aspect()
        if aspect <= 0:
            aspect = 1.0
        target_h = base_w / aspect
        return QSize(int(base_w), int(target_h + 30))

    # 将这两个方法添加到 DraggableImagePanel 类中（例如放在 sizeHint 方法下面）

    def hasHeightForWidth(self):
        # 告诉布局管理器：这个控件的高度依赖于宽度
        return True

    def heightForWidth(self, width):
        # 根据当前给定的宽度 width，动态计算高度
        aspect = self.get_virtual_aspect()
        if aspect <= 0:
            aspect = 1.0

        # 计算图片部分所需的高度
        image_h = width / aspect

        # 加上额外的文字区域高度（与 render_content 逻辑保持一致）
        # 如果文字显示在内部(show_label_inside)，则不需要额外高度，否则预留 30 像素
        top_margin = 30 if not self.show_label_inside else 0

        return int(image_h + top_margin)

    # --- Setters ---
    def set_data(self, caption, raw_data, gt_data=None):
        self.caption = caption
        self.raw_data = raw_data
        self.gt_data = gt_data
        self.updateGeometry()
        self.update()

    def update_windowing(self, display_data):
        self.display_data = display_data
        self.update()

    def set_roi_list(self, roi_items):
        self.roi_items = roi_items
        self.updateGeometry()
        self.update()

    def set_draw_mode(self, enabled):
        self.can_draw_roi = enabled
        self.update_cursor()

    def set_swap_mode(self, enabled):
        self.is_swap_mode = enabled
        self.update_cursor()

    def set_arrow_edit_mode(self, roi_index):
        self.target_arrow_roi_index = roi_index
        self.update_cursor()
        self.update()
        if roi_index != -1:
            self.setFocus()

    def update_cursor(self):
        if self.target_arrow_roi_index != -1:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self.can_draw_roi:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self.is_swap_mode:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    # --- Events ---
    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key.Key_Escape:
            if self.is_drawing_arrow:
                self.is_drawing_arrow = False
                self.start_pos = QPoint()
                self.current_pos = QPoint()
                self.update()
            if self.is_drawing_roi:
                self.is_drawing_roi = False
                self.start_pos = QPoint()
                self.current_pos = QPoint()
                self.update()
            self.drawing_cancelled.emit()
        super().keyPressEvent(event)

    def get_zoom_rect(self, img_w, img_h, roi_info):
        zoom_w, zoom_h = img_w // 3, img_h // 3
        corner = roi_info.zoom_pos
        if corner == 0:  # TL
            bx, by = 0, 0
        elif corner == 1:  # TR
            bx, by = img_w - zoom_w, 0
        elif corner == 2:  # BL
            bx, by = 0, img_h - zoom_h
        else:  # BR
            bx, by = img_w - zoom_w, img_h - zoom_h
        return QPoint(bx, by), QSize(zoom_w, zoom_h)

    def get_square_rect(self, start_p, curr_p, limits_rect):
        dx = curr_p.x() - start_p.x()
        dy = curr_p.y() - start_p.y()
        side = max(abs(dx), abs(dy))
        sign_x = 1 if dx >= 0 else -1
        sign_y = 1 if dy >= 0 else -1
        final_x = start_p.x() + sign_x * side
        final_y = start_p.y() + sign_y * side
        return QPoint(int(final_x), int(final_y))

    def dragEnterEvent(self, event):
        if self.is_swap_mode and event.mimeData().hasText():
            event.accept()
        else:
            event.ignore()

    def dropEvent(self, event):
        if self.is_swap_mode and event.mimeData().hasText():
            source_idx = int(event.mimeData().text())
            if source_idx != self.index:
                self.swap_trigger.emit(source_idx, self.index)
            event.accept()

    # --- Core Rendering (核心绘制逻辑: 修复1/2) ---
    def render_content(self, painter, target_rect, scale_factor=1.0):
        """
        :param scale_factor: 用于高分屏保存时，放大字体、线宽等。
                             屏幕显示时传 1.0。
        """
        # 填充背景白色，避免间距问题
        # 修改签名，增加 is_transparent 参数，默认为 False
    # 修改签名，增加 is_transparent 参数，默认为 False
    def render_content(
        self, painter, target_rect, scale_factor=1.0, is_transparent=False
    ):
        """
        :param scale_factor: 用于高分屏保存时，放大字体、线宽等。
        :param is_transparent: 如果为 True，则不填充背景色（实现透明底）。
        """
        # 只有当不是透明模式时，才填充白色背景
        if not is_transparent:
            painter.fillRect(target_rect, Qt.GlobalColor.white)

        if self.display_data is None:
            painter.setPen(Qt.GlobalColor.black)
            font = QFont("Arial", int(12 * scale_factor))
            painter.setFont(font)
            painter.drawText(target_rect, Qt.AlignmentFlag.AlignCenter, "No Image")
            return

        h, w = self.display_data.shape[:2]
        ensure_contiguous = np.ascontiguousarray(self.display_data)

        if self.display_data.ndim == 3:
            qimg_main = QImage(
                ensure_contiguous.data, w, h, 3 * w, QImage.Format.Format_RGB888
            )
        else:
            qimg_main = QImage(
                ensure_contiguous.data, w, h, w, QImage.Format.Format_Grayscale8
            )

        top_margin = 30 * scale_factor if not self.show_label_inside else 0
        virtual_aspect = self.get_virtual_aspect()

        # 计算可用绘图区域
        avail_w = target_rect.width()
        avail_h = target_rect.height() - top_margin

        if avail_w / avail_h > virtual_aspect:
            draw_h = avail_h
            draw_w = draw_h * virtual_aspect
        else:
            draw_w = avail_w
            draw_h = draw_w / virtual_aspect

        # 居中显示
        x_offset = target_rect.x() + (avail_w - draw_w) / 2
        y_offset = target_rect.y() + top_margin + (avail_h - draw_h) / 2

        scale_img_factor = draw_w / w
        main_img_h = h * scale_img_factor

        self.image_display_rect = QRectF(x_offset, y_offset, draw_w, main_img_h)

        # 1. 绘制主图
        scaled_main_pix = QPixmap.fromImage(qimg_main).scaled(
            QSize(int(draw_w), int(main_img_h)),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap(int(x_offset), int(y_offset), scaled_main_pix)

        if not hasattr(self, "zoom_rects_cache"):
            self.zoom_rects_cache = {}
        current_zoom_cache = {}

        # 2. 绘制 ROI
        valid_rois = (
            self.roi_items[:2] if self.view_mode == "Bottom" else self.roi_items
        )

        def get_roi_slice(arr, r_norm):
            if arr is None:
                return None
            # 确保 arr 至少是 2D
            if arr.ndim < 2:
                return None

            raw_rx, raw_ry = int(r_norm.x() * w), int(r_norm.y() * h)
            raw_rw, raw_rh = int(r_norm.width() * w), int(r_norm.height() * h)
            if raw_rw <= 0 or raw_rh <= 0:
                return None

            # 安全切片
            if arr.ndim == 3:
                return arr[raw_ry : raw_ry + raw_rh, raw_rx : raw_rx + raw_rw, :]
            else:
                return arr[raw_ry : raw_ry + raw_rh, raw_rx : raw_rx + raw_rw]

        for idx, r_info in enumerate(self.roi_items):
            if self.view_mode == "Bottom" and idx >= 2:
                continue

            r_norm = r_info.rect_norm
            color = r_info.color

            # 主图上方框
            pen_box = QPen(color, 2 * scale_factor)
            painter.setPen(pen_box)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            rx = x_offset + r_norm.x() * draw_w
            ry = y_offset + r_norm.y() * main_img_h
            rw = r_norm.width() * draw_w
            rh = r_norm.height() * main_img_h
            painter.drawRect(QRectF(rx, ry, rw, rh))

            # 准备 Zoom 内容
            roi_slice = get_roi_slice(self.display_data, r_norm)
            if roi_slice is None:
                continue

            roi_contig = np.ascontiguousarray(roi_slice)
            if roi_slice.ndim == 3:
                roi_qimg = QImage(
                    roi_contig.data,
                    roi_slice.shape[1],
                    roi_slice.shape[0],
                    3 * roi_slice.shape[1],
                    QImage.Format.Format_RGB888,
                )
            else:
                roi_qimg = QImage(
                    roi_contig.data,
                    roi_slice.shape[1],
                    roi_slice.shape[0],
                    roi_slice.shape[1],
                    QImage.Format.Format_Grayscale8,
                )

            draw_areas = []

            if self.view_mode == "Corner":
                inset_pos, inset_size = self.get_zoom_rect(
                    int(draw_w), int(main_img_h), r_info
                )
                dest_rect = QRectF(
                    x_offset + inset_pos.x(),
                    y_offset + inset_pos.y(),
                    inset_size.width(),
                    inset_size.height(),
                )
                draw_areas.append((dest_rect, False))

            elif self.view_mode == "Bottom":
                cell_w = draw_w / 2
                cell_h = main_img_h / 2
                base_y = y_offset + main_img_h

                if self.show_heatmap:
                    if len(valid_rois) == 1:
                        draw_areas.append(
                            (QRectF(x_offset, base_y, cell_w, cell_h), False)
                        )
                        draw_areas.append(
                            (QRectF(x_offset + cell_w, base_y, cell_w, cell_h), True)
                        )
                    else:
                        if idx == 0:
                            draw_areas.append(
                                (QRectF(x_offset, base_y, cell_w, cell_h), False)
                            )
                            draw_areas.append(
                                (
                                    QRectF(x_offset, base_y + cell_h, cell_w, cell_h),
                                    True,
                                )
                            )
                        elif idx == 1:
                            draw_areas.append(
                                (
                                    QRectF(x_offset + cell_w, base_y, cell_w, cell_h),
                                    False,
                                )
                            )
                            draw_areas.append(
                                (
                                    QRectF(
                                        x_offset + cell_w,
                                        base_y + cell_h,
                                        cell_w,
                                        cell_h,
                                    ),
                                    True,
                                )
                            )
                else:
                    col_idx = idx % 2
                    row_idx = idx // 2
                    bx = x_offset + col_idx * cell_w
                    by = base_y + row_idx * cell_h
                    draw_areas.append((QRectF(bx, by, cell_w, cell_h), False))

            for dest_rect, is_diff in draw_areas:
                current_zoom_cache[idx] = dest_rect
                img_to_draw = roi_qimg

                # -------------------------
                # 修复 2: 残差图计算逻辑修正
                # -------------------------
                if is_diff:
                    raw_slice = get_roi_slice(self.raw_data, r_norm)
                    gt_slice = (
                        get_roi_slice(self.gt_data, r_norm)
                        if self.gt_data is not None
                        else None
                    )

                    if (
                        raw_slice is not None
                        and gt_slice is not None
                        and raw_slice.shape == gt_slice.shape
                    ):
                        try:
                            # 1. 强制转换为 float32 防止 uint8 溢出
                            r_f = raw_slice.astype(np.float32)
                            g_f = gt_slice.astype(np.float32)

                            # 2. 如果是RGB，转灰度/均值，保持差值逻辑与基准一致
                            if r_f.ndim == 3:
                                r_f = np.mean(r_f, axis=2)
                                g_f = np.mean(g_f, axis=2)

                            # 3. 计算绝对差值
                            diff = np.abs(r_f - g_f)

                            # 4. 归一化逻辑：优先使用baseline的最大残差作为全局标准
                            if (
                                self.heatmap_norm_value is not None
                                and self.heatmap_norm_value > 0
                            ):
                                diff_norm = np.clip(
                                    diff / self.heatmap_norm_value, 0, 1
                                )
                            else:
                                max_val = np.max(diff)
                                if max_val < 1e-6:
                                    diff_norm = diff
                                else:
                                    diff_norm = diff / max_val

                            diff_rgb = MathUtils.apply_colormap_jet(diff_norm)
                            h_d, w_d = diff_rgb.shape[:2]
                            diff_contig = np.ascontiguousarray(diff_rgb)
                            img_to_draw = QImage(
                                diff_contig.data,
                                w_d,
                                h_d,
                                3 * w_d,
                                QImage.Format.Format_RGB888,
                            )
                        except Exception as e:
                            print(f"Diff Calc Error: {e}")

                painter.setBrush(QColor(0, 0, 0))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRect(dest_rect)

                painter.drawPixmap(
                    int(dest_rect.x()),
                    int(dest_rect.y()),
                    QPixmap.fromImage(img_to_draw).scaled(
                        dest_rect.size().toSize(),
                        Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    ),
                )

                if self.target_arrow_roi_index == idx:
                    painter.setPen(
                        QPen(
                            Qt.GlobalColor.white,
                            2 * scale_factor,
                            Qt.PenStyle.DashLine,
                        )
                    )
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(dest_rect.adjusted(2, 2, -2, -2))

                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(color, 2 * scale_factor))
                painter.drawRect(dest_rect)

                if r_info.arrow_start is not None and r_info.arrow_end is not None:
                    self.draw_arrow(
                        painter,
                        dest_rect,
                        r_info.arrow_start,
                        r_info.arrow_end,
                        r_info.arrow_color,
                        scale_factor,
                    )

        self.zoom_rects_cache = current_zoom_cache

        # 3. 文字标签 (修复1: 字体大小一致性)
        painter.setPen(self.label_color)
        base_font_size = 12
        font = QFont("Arial", int(base_font_size * scale_factor), QFont.Weight.Bold)
        painter.setFont(font)

        if self.show_label_inside:
            painter.drawText(
                int(x_offset + 10 * scale_factor),
                int(y_offset + 30 * scale_factor),
                self.caption,
            )
        else:
            title_rect = QRectF(
                target_rect.x(),
                target_rect.y(),
                target_rect.width(),
                top_margin,
            )
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignCenter, self.caption)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        # 屏幕绘制：scale_factor = 1.0
        self.render_content(painter, QRectF(self.rect()), scale_factor=1.0)

        # 交互绘制 (ROI, Arrow) 仅在屏幕显示
        if self.is_drawing_roi and self.can_draw_roi:
            pen = QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            rect = self.image_display_rect
            start_x = min(max(self.start_pos.x(), rect.left()), rect.right())
            start_y = min(max(self.start_pos.y(), rect.top()), rect.bottom())
            cur_x = min(max(self.current_pos.x(), rect.left()), rect.right())
            cur_y = min(max(self.current_pos.y(), rect.top()), rect.bottom())
            x = min(start_x, cur_x)
            y = min(start_y, cur_y)
            w = abs(cur_x - start_x)
            h = abs(cur_y - start_y)
            painter.drawRect(QRectF(x, y, w, h))

        if (
            self.is_drawing_arrow
            and self.target_arrow_roi_index in self.zoom_rects_cache
        ):
            z_rect = self.zoom_rects_cache[self.target_arrow_roi_index]
            s_norm = QPointF(
                (self.start_pos.x() - z_rect.x()) / z_rect.width(),
                (self.start_pos.y() - z_rect.y()) / z_rect.height(),
            )
            e_norm = QPointF(
                (self.current_pos.x() - z_rect.x()) / z_rect.width(),
                (self.current_pos.y() - z_rect.y()) / z_rect.height(),
            )
            self.draw_arrow(painter, z_rect, s_norm, e_norm, QColor("cyan"), 1.0)

    def draw_arrow(self, painter, rect, start_norm, end_norm, color, scale_factor):
        sx = rect.x() + start_norm.x() * rect.width()
        sy = rect.y() + start_norm.y() * rect.height()
        ex = rect.x() + end_norm.x() * rect.width()
        ey = rect.y() + end_norm.y() * rect.height()

        pen = QPen(color, 2 * scale_factor)
        painter.setPen(pen)
        painter.setBrush(color)

        p1 = QPointF(sx, sy)
        p2 = QPointF(ex, ey)
        painter.drawLine(p1, p2)

        angle = math.atan2(p1.y() - p2.y(), p1.x() - p2.x())
        arrow_size = 8 * scale_factor
        arrow_p1 = p2 + QPointF(
            math.cos(angle + math.pi / 6) * arrow_size,
            math.sin(angle + math.pi / 6) * arrow_size,
        )
        arrow_p2 = p2 + QPointF(
            math.cos(angle - math.pi / 6) * arrow_size,
            math.sin(angle - math.pi / 6) * arrow_size,
        )

        triangle = QPolygonF([p2, arrow_p1, arrow_p2])
        painter.drawPolygon(triangle)

    def wheelEvent(self, event):
        event.ignore()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.target_arrow_roi_index != -1:
                if self.target_arrow_roi_index in self.zoom_rects_cache:
                    z_rect = self.zoom_rects_cache[self.target_arrow_roi_index]
                    if z_rect.contains(event.position()):
                        self.is_drawing_arrow = True
                        self.start_pos = event.position()
                        self.current_pos = event.position()
                        return
            if self.can_draw_roi:
                if hasattr(
                    self, "image_display_rect"
                ) and self.image_display_rect.contains(event.position()):
                    self.start_pos = event.position()
                    self.current_pos = event.position()
                    self.is_drawing_roi = True
                    self.update()

    def mouseMoveEvent(self, event):
        if self.is_swap_mode:
            if event.buttons() & Qt.MouseButton.LeftButton:
                drag = QDrag(self)
                mime = QMimeData()
                mime.setText(str(self.index))
                drag.setMimeData(mime)
                drag.exec(Qt.DropAction.MoveAction)
            return

        if self.is_drawing_arrow and self.target_arrow_roi_index != -1:
            if self.target_arrow_roi_index in self.zoom_rects_cache:
                z_rect = self.zoom_rects_cache[self.target_arrow_roi_index]
                cx = min(max(event.position().x(), z_rect.left()), z_rect.right())
                cy = min(max(event.position().y(), z_rect.top()), z_rect.bottom())
                self.current_pos = QPointF(cx, cy)
                self.update()
            return

        if (
            self.is_drawing_roi
            and self.can_draw_roi
            and hasattr(self, "image_display_rect")
        ):
            raw_curr = event.position()
            constrained_curr = self.get_square_rect(
                self.start_pos, raw_curr, self.image_display_rect
            )
            rect = self.image_display_rect
            self.current_pos = QPointF(
                min(max(constrained_curr.x(), rect.left()), rect.right()),
                min(max(constrained_curr.y(), rect.top()), rect.bottom()),
            )
            self.update()

    def mouseReleaseEvent(self, event):
        if self.is_drawing_arrow and self.target_arrow_roi_index != -1:
            self.is_drawing_arrow = False
            if self.target_arrow_roi_index in self.zoom_rects_cache:
                z_rect = self.zoom_rects_cache[self.target_arrow_roi_index]
                start_norm = QPointF(
                    (self.start_pos.x() - z_rect.x()) / z_rect.width(),
                    (self.start_pos.y() - z_rect.y()) / z_rect.height(),
                )
                end_norm = QPointF(
                    (self.current_pos.x() - z_rect.x()) / z_rect.width(),
                    (self.current_pos.y() - z_rect.y()) / z_rect.height(),
                )
                if (self.start_pos - self.current_pos).manhattanLength() > 5:
                    self.arrow_drawn.emit(
                        self.target_arrow_roi_index, start_norm, end_norm
                    )
            self.update()
            return

        if (
            self.is_drawing_roi
            and self.can_draw_roi
            and hasattr(self, "image_display_rect")
        ):
            self.is_drawing_roi = False
            rect = self.image_display_rect
            constrained_curr = self.get_square_rect(
                self.start_pos, event.position(), rect
            )
            start_x = min(max(self.start_pos.x(), rect.left()), rect.right())
            start_y = min(max(self.start_pos.y(), rect.top()), rect.bottom())
            end_x = min(max(constrained_curr.x(), rect.left()), rect.right())
            end_y = min(max(constrained_curr.y(), rect.top()), rect.bottom())
            x = min(start_x, end_x)
            y = min(start_y, end_y)
            w = abs(end_x - start_x)
            h = abs(end_y - start_y)
            self.update()
            if w > 5 and h > 5:
                norm_x = (x - rect.x()) / rect.width()
                norm_y = (y - rect.y()) / rect.height()
                norm_w = w / rect.width()
                norm_h = h / rect.height()
                self.roi_created.emit(QRectF(norm_x, norm_y, norm_w, norm_h))


# ==========================================
# 2. 主窗口
# ==========================================


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SCI Plot Tool V14 - Strict WYSIWYG & Diff Fix")
        self.resize(1600, 1000)

        self.root_dir = ""
        self.models = []
        self.widgets = []
        self.raw_images_cache = {}
        self.roi_manager = []
        self.gt_data_global = None
        self.is_add_roi_mode = False
        self.is_swap_mode = False
        self.current_arrow_editing_roi_index = -1
        self.font_color = QColor("black")
        self.current_template_filename = ""
        self.last_sub_path = ""

        self.widget_gt = ManualFileWidget("GT")
        self.widget_base = ManualFileWidget("Baseline")

        self.setup_ui()

    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # Tabs
        self.tabs_control = QTabWidget()
        self.tabs_control.setFixedWidth(500)

        # Tab 1
        self.tab_data = QWidget()
        layout_data = QVBoxLayout(self.tab_data)

        grp_io = QGroupBox("1. Data Source")
        io_layout = QVBoxLayout()
        h_root = QHBoxLayout()
        self.btn_root = QPushButton("Select Root Dir")
        self.btn_root.clicked.connect(self.select_root_dir)
        self.lbl_root = QLabel("None")
        self.lbl_root.setWordWrap(True)
        h_root.addWidget(self.btn_root)
        h_root.addWidget(self.lbl_root)
        io_layout.addLayout(h_root)

        h_mode = QHBoxLayout()
        self.check_is_color = QRadioButton("RGB")
        self.check_is_gray = QRadioButton("Gray")
        self.check_is_gray.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.check_is_color)
        bg.addButton(self.check_is_gray)
        h_mode.addWidget(QLabel("Mode:"))
        h_mode.addWidget(self.check_is_gray)
        h_mode.addWidget(self.check_is_color)
        io_layout.addLayout(h_mode)
        grp_io.setLayout(io_layout)
        layout_data.addWidget(grp_io)

        grp_match = QGroupBox("2. Image List")
        match_layout = QVBoxLayout()
        h_template = QHBoxLayout()
        self.btn_select_template = QPushButton("Select Template (Auto Fill)")
        self.btn_select_template.clicked.connect(self.select_template_image)
        h_template.addWidget(self.btn_select_template)
        match_layout.addLayout(h_template)
        h_subpath = QHBoxLayout()
        h_subpath.addWidget(QLabel("Sample Subpath:"))
        self.line_sub_path = QLineEdit()
        self.line_sub_path.editingFinished.connect(self.on_subpath_changed)
        h_subpath.addWidget(self.line_sub_path)
        match_layout.addLayout(h_subpath)
        match_layout.addWidget(QFrame(frameShape=QFrame.Shape.HLine))
        self.scroll_files = QScrollArea()
        self.scroll_files.setWidgetResizable(True)
        self.widget_file_list_container = QWidget()
        self.file_list_layout = QVBoxLayout(self.widget_file_list_container)
        self.file_list_layout.setContentsMargins(0, 0, 0, 0)
        self.file_list_layout.setSpacing(2)
        self.file_list_layout.addStretch()
        self.scroll_files.setWidget(self.widget_file_list_container)
        match_layout.addWidget(self.scroll_files)
        self.file_list_layout.insertWidget(0, self.widget_gt)
        self.file_list_layout.insertWidget(1, self.widget_base)
        self.btn_confirm_data = QPushButton("Generate Canvas")
        self.btn_confirm_data.setStyleSheet(
            "background-color: #4CAF50; color: white; font-weight: bold; height: 40px;"
        )
        self.btn_confirm_data.clicked.connect(self.generate_canvas)
        match_layout.addWidget(self.btn_confirm_data)
        grp_match.setLayout(match_layout)
        layout_data.addWidget(grp_match)
        self.tabs_control.addTab(self.tab_data, "1. Data & Match")

        # Tab 2
        self.tab_settings = QWidget()
        layout_set = QVBoxLayout(self.tab_settings)

        grp_view = QGroupBox("View Mode Settings")
        view_layout = QVBoxLayout()
        h_view_mode = QHBoxLayout()
        self.radio_view_corner = QRadioButton("Corner Mode")
        self.radio_view_bottom = QRadioButton("Bottom Mode (Max 2 ROI)")
        self.radio_view_corner.setChecked(True)
        bg_view = QButtonGroup(self)
        bg_view.addButton(self.radio_view_corner)
        bg_view.addButton(self.radio_view_bottom)
        h_view_mode.addWidget(self.radio_view_corner)
        h_view_mode.addWidget(self.radio_view_bottom)
        view_layout.addLayout(h_view_mode)
        self.chk_heatmap = QCheckBox("Show Diff Heatmap (Requires GT)")
        view_layout.addWidget(self.chk_heatmap)
        self.radio_view_corner.toggled.connect(self.refresh_display_style)
        self.chk_heatmap.toggled.connect(self.refresh_display_style)
        grp_view.setLayout(view_layout)
        layout_set.addWidget(grp_view)

        grp_interact = QGroupBox("Interaction Mode")
        interact_layout = QHBoxLayout()
        self.btn_swap_mode = QPushButton("Swap Image Order Mode: OFF")
        self.btn_swap_mode.setCheckable(True)
        self.btn_swap_mode.clicked.connect(self.toggle_swap_mode)
        interact_layout.addWidget(self.btn_swap_mode)
        grp_interact.setLayout(interact_layout)
        layout_set.addWidget(grp_interact)

        grp_roi = QGroupBox("3. ROI Manager")
        roi_layout = QVBoxLayout()
        self.btn_add_roi_mode = QPushButton("Add ROI (Click to Toggle Mode)")
        self.btn_add_roi_mode.setCheckable(True)
        self.btn_add_roi_mode.toggled.connect(self.toggle_add_roi_mode)
        roi_layout.addWidget(self.btn_add_roi_mode)
        self.table_roi = QTableWidget()
        self.table_roi.setColumnCount(7)
        self.table_roi.setHorizontalHeaderLabels(
            ["ID", "Box Color", "Pos", "Arrow Col", "Arrow", "Clear", "Del"]
        )
        self.table_roi.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        roi_layout.addWidget(self.table_roi)
        grp_roi.setLayout(roi_layout)
        layout_set.addWidget(grp_roi)

        grp_settings = QGroupBox("4. Plot Settings")
        set_layout = QFormLayout()
        h_grid = QHBoxLayout()
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(1, 50)
        self.spin_rows.setValue(2)
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(1, 50)
        self.spin_cols.setValue(5)
        self.spin_rows.valueChanged.connect(self.rearrange_grid)
        self.spin_cols.valueChanged.connect(self.rearrange_grid)
        h_grid.addWidget(QLabel("R:"))
        h_grid.addWidget(self.spin_rows)
        h_grid.addWidget(QLabel("C:"))
        h_grid.addWidget(self.spin_cols)
        set_layout.addRow("Grid:", h_grid)

        h_space = QHBoxLayout()
        self.spin_space_x = QSpinBox()
        self.spin_space_x.setRange(0, 200)
        self.spin_space_x.setValue(5)
        self.spin_space_y = QSpinBox()
        self.spin_space_y.setRange(0, 200)
        self.spin_space_y.setValue(30)
        h_space.addWidget(QLabel("X:"))
        h_space.addWidget(self.spin_space_x)
        h_space.addWidget(QLabel("Y:"))
        h_space.addWidget(self.spin_space_y)
        self.spin_space_x.valueChanged.connect(self.rearrange_grid)
        self.spin_space_y.valueChanged.connect(self.rearrange_grid)
        set_layout.addRow("Spacing:", h_space)

        h_style = QHBoxLayout()
        self.radio_style_a = QRadioButton("External Title")
        self.radio_style_b = QRadioButton("Inner Label")
        self.radio_style_a.setChecked(True)
        self.radio_style_a.toggled.connect(self.refresh_display_style)
        h_style.addWidget(self.radio_style_a)
        h_style.addWidget(self.radio_style_b)
        set_layout.addRow("Style:", h_style)

        self.btn_font_color = QPushButton("Set Font Color")
        self.btn_font_color.clicked.connect(self.pick_font_color)
        set_layout.addRow(self.btn_font_color)
        grp_settings.setLayout(set_layout)
        layout_set.addWidget(grp_settings)

        grp_ct = QGroupBox("5. Windowing (Gray)")
        ct_layout = QFormLayout()
        self.spin_min_hu = QDoubleSpinBox()
        self.spin_min_hu.setRange(-5000, 5000)
        self.spin_min_hu.setValue(-1024)
        self.spin_max_hu = QDoubleSpinBox()
        self.spin_max_hu.setRange(-5000, 5000)
        self.spin_max_hu.setValue(3072)
        self.spin_wc = QDoubleSpinBox()
        self.spin_wc.setRange(-2000, 3000)
        self.spin_wc.setValue(40)
        self.spin_ww = QDoubleSpinBox()
        self.spin_ww.setRange(1, 5000)
        self.spin_ww.setValue(400)
        self.spin_wc.valueChanged.connect(self.apply_windowing_all)
        self.spin_ww.valueChanged.connect(self.apply_windowing_all)
        ct_layout.addRow("Range:", self.spin_min_hu)
        ct_layout.addRow("", self.spin_max_hu)
        ct_layout.addRow("Level/Width:", self.spin_wc)
        ct_layout.addRow("", self.spin_ww)
        grp_ct.setLayout(ct_layout)
        layout_set.addWidget(grp_ct)

        self.chk_save_transparent = QCheckBox("Transparent Background (Save Only)")
        layout_set.addWidget(self.chk_save_transparent)

        self.btn_save = QPushButton("Save High-Res Image")
        self.btn_save.setFixedHeight(40)
        self.btn_save.clicked.connect(self.save_final_image)
        layout_set.addWidget(self.btn_save)
        layout_set.addStretch()

        self.tabs_control.addTab(self.tab_settings, "2. Settings & Tools")
        main_layout.addWidget(self.tabs_control)

        self.scroll_area = QScrollArea()
        self.canvas_container = QWidget()
        self.canvas_layout = QGridLayout(self.canvas_container)
        self.canvas_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_container.setStyleSheet("background-color: white;")
        # Fix 1: 消除 QGridLayout 默认间距
        self.canvas_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_area.setWidget(self.canvas_container)
        self.scroll_area.setWidgetResizable(True)
        main_layout.addWidget(self.scroll_area)

    # --- Logic ---

    def select_root_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Root Directory")
        if d:
            self.root_dir = d
            self.lbl_root.setText(d)
            self.models = [
                name for name in os.listdir(d) if os.path.isdir(os.path.join(d, name))
            ]
            QMessageBox.information(
                self, "Data Loaded", f"Found {len(self.models)} model folders in:\n{d}"
            )
            self.populate_file_list(self.current_template_filename)

    def select_template_image(self):
        if not self.root_dir:
            QMessageBox.warning(self, "Warning", "Please select root directory first.")
            return
        f, _ = QFileDialog.getOpenFileName(
            self, "Select Template", self.root_dir, "Files (*.png *.jpg *.tiff *.npy)"
        )
        if not f:
            return
        p = Path(f)
        try:
            rel = p.relative_to(self.root_dir)
            parts = rel.parts
            if len(parts) < 2:
                raise ValueError
            sub_path = os.path.join(*parts[1:-1]) if len(parts) > 2 else ""
            filename = parts[-1]
            self.current_template_filename = filename
            self.last_sub_path = sub_path.replace("\\", "/")
            self.line_sub_path.setText(sub_path)
            self.populate_file_list(filename)
        except Exception:
            QMessageBox.warning(
                self,
                "Error",
                "Selected file is not inside the root directory structure.",
            )

    def populate_file_list(self, target_file):
        while self.file_list_layout.count():
            child = self.file_list_layout.takeAt(0)
            if child.widget():
                child.widget().setParent(None)
        self.file_list_layout.addWidget(self.widget_gt)
        self.file_list_layout.addWidget(self.widget_base)
        for model in self.models:
            w = FileSelectionWidget(model)
            w.setProperty("physical_folder", model)
            w.combo_file.currentIndexChanged.connect(self.update_file_list_status)
            self.refresh_widget_combo(w, target_file)
            self.file_list_layout.addWidget(w)
        self.file_list_layout.addStretch()
        self.update_file_list_status()

    def refresh_widget_combo(self, widget, target_to_select=None):
        model = widget.property("physical_folder")
        sub_path = self.line_sub_path.text()
        search_dir = os.path.join(self.root_dir, model, sub_path)
        current_text = widget.combo_file.currentText()
        widget.combo_file.clear()
        if os.path.exists(search_dir):
            files = []
            for ext in ["*.png", "*.jpg", "*.tiff", "*.npy"]:
                files.extend(
                    [
                        os.path.basename(x)
                        for x in glob.glob(os.path.join(search_dir, ext))
                    ]
                )
            files.sort()
            widget.combo_file.addItems(files)
            if target_to_select:
                idx = widget.combo_file.findText(target_to_select)
                if idx >= 0:
                    widget.combo_file.setCurrentIndex(idx)
                    return
            if current_text:
                idx = widget.combo_file.findText(current_text)
                if idx >= 0:
                    widget.combo_file.setCurrentIndex(idx)

    def on_subpath_changed(self):
        new_text = self.line_sub_path.text()
        new_path_norm = new_text.replace("\\", "/")
        old_path_norm = self.last_sub_path.replace("\\", "/")
        if not old_path_norm or new_path_norm == old_path_norm:
            self.last_sub_path = new_path_norm
            return
        for w_manual in [self.widget_gt, self.widget_base]:
            if w_manual.chk_enable.isChecked() and w_manual.full_path:
                current_p_raw = w_manual.full_path
                current_p_norm = current_p_raw.replace("\\", "/")
                if old_path_norm in current_p_norm:
                    new_p_norm = current_p_norm.replace(old_path_norm, new_path_norm)
                    new_p_sys = new_p_norm.replace("/", os.sep)
                    if os.path.exists(new_p_sys):
                        w_manual.set_file_path(new_p_sys)
        self.last_sub_path = new_path_norm
        self.update_file_list_status()

    def update_file_list_status(self):
        sub_path = self.line_sub_path.text()
        target_name = self.current_template_filename
        count = self.file_list_layout.count()
        for i in range(count):
            item = self.file_list_layout.itemAt(i)
            if not item or not item.widget():
                continue
            w = item.widget()
            if w.property("is_manual"):
                continue
            model = w.property("physical_folder")
            fname = w.combo_file.currentText()
            exists = False
            is_match = False
            if model and fname:
                full_path = os.path.join(self.root_dir, model, sub_path, fname)
                if os.path.exists(full_path):
                    exists = True
                if fname == target_name:
                    is_match = True
            w.set_status(exists and is_match)
            if not exists and w.combo_file.count() == 0:
                self.refresh_widget_combo(w, target_name)
                if w.combo_file.count() > 0:
                    fname_new = w.combo_file.currentText()
                    full_path_new = os.path.join(
                        self.root_dir, model, sub_path, fname_new
                    )
                    w.set_status(
                        os.path.exists(full_path_new) and fname_new == target_name
                    )

    def generate_canvas(self):
        is_color = self.check_is_color.isChecked()
        self.gt_data_global = None
        if self.widget_gt.chk_enable.isChecked() and self.widget_gt.full_path:
            fmt = "miu" if self.widget_gt.combo_format.currentIndex() == 1 else "pixel"
            self.gt_data_global = ImageUtils.load_processed_data(
                self.widget_gt.full_path, fmt, is_color
            )
        baseline_max_diff = None
        if (
            self.gt_data_global is not None
            and self.widget_base.chk_enable.isChecked()
            and self.widget_base.full_path
        ):
            try:
                fmt_base = (
                    "miu" if self.widget_base.combo_format.currentIndex() == 1 else "pixel"
                )
                base_data = ImageUtils.load_processed_data(
                    self.widget_base.full_path, fmt_base, is_color
                )
                if base_data is not None and base_data.shape == self.gt_data_global.shape:
                    b_f = base_data.astype(np.float32)
                    g_f = self.gt_data_global.astype(np.float32)
                    if b_f.ndim == 3:
                        b_f = np.mean(b_f, axis=2)
                        g_f = np.mean(g_f, axis=2)
                    baseline_max_diff = float(np.max(np.abs(b_f - g_f)))
                    print(
                        f"Global Heatmap Standard (Baseline Max Diff): {baseline_max_diff}"
                    )
            except Exception as e:
                print(f"Error calculating baseline diff: {e}")
        if self.chk_heatmap.isChecked() and self.gt_data_global is None:
            QMessageBox.warning(
                self,
                "Missing GT",
                "Heatmap is enabled but no GT file loaded.\nDisabling Heatmap mode.",
            )
            self.chk_heatmap.setChecked(False)

        for i in reversed(range(self.canvas_layout.count())):
            w = self.canvas_layout.itemAt(i).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        self.widgets = []
        self.roi_manager = []
        self.refresh_roi_table()
        self.is_add_roi_mode = False
        self.btn_add_roi_mode.setChecked(False)
        self.is_swap_mode = False
        self.btn_swap_mode.setChecked(False)

        sub_path = self.line_sub_path.text()

        def add_panel(name, path, fmt_str, checked, list_widget_ref=None):
            if not checked or not path or not os.path.exists(path):
                return
            try:
                cache_key = f"{path}_{fmt_str}_{is_color}"
                if cache_key not in self.raw_images_cache:
                    data = ImageUtils.load_processed_data(path, fmt_str, is_color)
                    if data is None:
                        return
                    self.raw_images_cache[cache_key] = data
                arr = self.raw_images_cache[cache_key]
                panel = DraggableImagePanel(len(self.widgets))
                panel.roi_created.connect(self.on_canvas_roi_created)
                panel.swap_trigger.connect(self.swap_widgets)
                panel.arrow_drawn.connect(self.on_arrow_drawn)
                panel.drawing_cancelled.connect(self.on_drawing_cancelled)
                panel.heatmap_norm_value = baseline_max_diff
                panel.associated_list_widget = list_widget_ref
                panel.label_color = self.font_color
                panel.set_data(name, arr, self.gt_data_global)
                panel.set_roi_list(self.roi_manager)
                self.widgets.append(panel)
            except Exception as e:
                print(f"Skipping {name}: {e}")

        count = self.file_list_layout.count()
        for i in range(count):
            item = self.file_list_layout.itemAt(i)
            if not item or not item.widget():
                continue
            w = item.widget()
            if w.property("is_manual"):
                fmt = "miu" if w.combo_format.currentIndex() == 1 else "pixel"
                add_panel(
                    w.line_name.text(), w.full_path, fmt, w.chk_enable.isChecked(), w
                )
            elif isinstance(w, FileSelectionWidget):
                folder = w.property("physical_folder")
                fname = w.combo_file.currentText()
                fmt = "miu" if w.combo_format.currentIndex() == 1 else "pixel"
                if fname and folder:
                    fpath = os.path.join(self.root_dir, folder, sub_path, fname)
                    add_panel(
                        w.line_model_name.text(), fpath, fmt, w.chk_show.isChecked(), w
                    )
        self.auto_calc_grid()
        self.rearrange_grid()
        self.apply_windowing_all()
        self.refresh_display_style()

    def auto_calc_grid(self):
        count = len(self.widgets)
        if count > 0:
            best_cols = 5
            if count <= 5:
                best_cols = count
            else:
                found = False
                for c in [5, 4, 3, 2]:
                    if count % c == 0:
                        best_cols = c
                        found = True
                        break
                if not found:
                    best_cols = 5
            self.spin_cols.blockSignals(True)
            self.spin_cols.setValue(best_cols)
            self.spin_cols.blockSignals(False)
            best_rows = math.ceil(count / best_cols)
            self.spin_rows.blockSignals(True)
            self.spin_rows.setValue(best_rows)
            self.spin_rows.blockSignals(False)

    def rearrange_grid(self):
        rows = self.spin_rows.value()
        cols = self.spin_cols.value()
        sx = self.spin_space_x.value()
        sy = self.spin_space_y.value()
        if cols == 0:
            cols = 1

        for i in reversed(range(self.canvas_layout.count())):
            item = self.canvas_layout.itemAt(i)
            if item.widget():
                item.widget().setParent(None)

        for idx, w in enumerate(self.widgets):
            r = idx // cols
            c = idx % cols
            self.canvas_layout.addWidget(w, r, c)
            w.show()

        self.canvas_layout.setHorizontalSpacing(sx)
        self.canvas_layout.setVerticalSpacing(sy)

    def toggle_swap_mode(self, checked):
        self.is_swap_mode = checked
        self.btn_swap_mode.setText(
            f"Swap Image Order Mode: {'ON' if checked else 'OFF'}"
        )
        self.btn_swap_mode.setStyleSheet(
            "background-color: #ffd700;" if checked else ""
        )
        if checked:
            if self.is_add_roi_mode:
                self.btn_add_roi_mode.click()
            if self.current_arrow_editing_roi_index != -1:
                self.stop_arrow_editing()
        for w in self.widgets:
            w.set_swap_mode(checked)

    def swap_widgets(self, src_idx, target_idx):
        if 0 <= src_idx < len(self.widgets) and 0 <= target_idx < len(self.widgets):
            self.widgets[src_idx], self.widgets[target_idx] = (
                self.widgets[target_idx],
                self.widgets[src_idx],
            )
            for i, w in enumerate(self.widgets):
                w.index = i
            w1 = self.widgets[src_idx].associated_list_widget
            w2 = self.widgets[target_idx].associated_list_widget
            if w1 and w2:
                idx1 = self.file_list_layout.indexOf(w1)
                idx2 = self.file_list_layout.indexOf(w2)
                if idx1 != -1 and idx2 != -1:
                    first_idx = min(idx1, idx2)
                    second_idx = max(idx1, idx2)
                    w_first = self.file_list_layout.itemAt(first_idx).widget()
                    w_second = self.file_list_layout.itemAt(second_idx).widget()
                    self.file_list_layout.removeWidget(w_second)
                    self.file_list_layout.removeWidget(w_first)
                    self.file_list_layout.insertWidget(first_idx, w_second)
                    self.file_list_layout.insertWidget(second_idx, w_first)
            self.rearrange_grid()

    def toggle_add_roi_mode(self, checked):
        self.is_add_roi_mode = checked
        self.btn_add_roi_mode.setText(
            "Draw ROI: ON" if checked else "Add ROI (Click to Toggle Mode)"
        )
        self.btn_add_roi_mode.setStyleSheet(
            "background-color: #ffcccc;" if checked else ""
        )
        if checked and self.is_swap_mode:
            self.btn_swap_mode.click()
        for w in self.widgets:
            w.set_draw_mode(checked)

    def on_drawing_cancelled(self):
        pass

    def on_canvas_roi_created(self, rect_norm):
        new_roi = ROIInfo(rect_norm)
        cols = [
            QColor("red"),
            QColor("green"),
            QColor("blue"),
            QColor("yellow"),
            QColor("cyan"),
            QColor("magenta"),
        ]
        idx = len(self.roi_manager)
        new_roi.color = cols[idx % len(cols)]
        default_pos_map = [2, 3, 1, 0]
        new_roi.zoom_pos = default_pos_map[idx % 4]
        self.roi_manager.append(new_roi)
        self.refresh_roi_table()
        self.sync_rois()
        self.btn_add_roi_mode.click()

    def start_arrow_editing(self, roi_index):
        if self.is_swap_mode:
            self.btn_swap_mode.click()
        if self.is_add_roi_mode:
            self.btn_add_roi_mode.click()
        self.current_arrow_editing_roi_index = roi_index
        QMessageBox.information(
            self,
            "Draw Arrow",
            "Mode Enabled: Draw arrow inside Zoomed Area.\nPress ESC to cancel.",
        )
        for w in self.widgets:
            w.set_arrow_edit_mode(roi_index)

    def stop_arrow_editing(self):
        self.current_arrow_editing_roi_index = -1
        for w in self.widgets:
            w.set_arrow_edit_mode(-1)

    def on_arrow_drawn(self, roi_index, start_norm, end_norm):
        if 0 <= roi_index < len(self.roi_manager):
            self.roi_manager[roi_index].arrow_start = start_norm
            self.roi_manager[roi_index].arrow_end = end_norm
            self.sync_rois()
            self.stop_arrow_editing()
            self.refresh_roi_table()

    def refresh_roi_table(self):
        self.table_roi.setRowCount(0)
        for i, roi in enumerate(self.roi_manager):
            self.table_roi.insertRow(i)
            self.table_roi.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            btn_col = QPushButton("")
            btn_col.setStyleSheet(
                f"background-color: {roi.color.name()}; border: none;"
            )
            btn_col.clicked.connect(lambda _, idx=i: self.change_roi_color(idx))
            self.table_roi.setCellWidget(i, 1, btn_col)
            cb_pos = NoScrollComboBox()
            cb_pos.addItems(["TL", "TR", "BL", "BR"])
            cb_pos.setCurrentIndex(roi.zoom_pos)
            cb_pos.currentIndexChanged.connect(
                lambda idx_c, row=i: self.change_roi_pos(row, idx_c)
            )
            self.table_roi.setCellWidget(i, 2, cb_pos)
            btn_arrow_col = QPushButton("")
            btn_arrow_col.setStyleSheet(
                f"background-color: {roi.arrow_color.name()}; border: none;"
            )
            btn_arrow_col.clicked.connect(lambda _, idx=i: self.change_arrow_color(idx))
            self.table_roi.setCellWidget(i, 3, btn_arrow_col)
            btn_arrow = QPushButton("Draw")
            if roi.arrow_start:
                btn_arrow.setText("Redraw")
                btn_arrow.setStyleSheet("color: blue;")
            btn_arrow.clicked.connect(lambda _, idx=i: self.start_arrow_editing(idx))
            self.table_roi.setCellWidget(i, 4, btn_arrow)
            btn_clear_arr = QPushButton("Cls Arr")
            btn_clear_arr.clicked.connect(lambda _, idx=i: self.clear_arrow(idx))
            self.table_roi.setCellWidget(i, 5, btn_clear_arr)
            btn_del = QPushButton("X")
            btn_del.setStyleSheet("color: red; font-weight: bold;")
            btn_del.clicked.connect(lambda _, idx=i: self.delete_roi(idx))
            self.table_roi.setCellWidget(i, 6, btn_del)

    def change_roi_color(self, idx):
        c = QColorDialog.getColor(self.roi_manager[idx].color)
        if c.isValid():
            self.roi_manager[idx].color = c
            self.refresh_roi_table()
            self.sync_rois()

    def change_arrow_color(self, idx):
        c = QColorDialog.getColor(self.roi_manager[idx].arrow_color)
        if c.isValid():
            self.roi_manager[idx].arrow_color = c
            self.refresh_roi_table()
            self.sync_rois()

    def change_roi_pos(self, row, pos_idx):
        self.roi_manager[row].zoom_pos = pos_idx
        self.sync_rois()

    def clear_arrow(self, idx):
        self.roi_manager[idx].arrow_start = None
        self.roi_manager[idx].arrow_end = None
        self.refresh_roi_table()
        self.sync_rois()

    def delete_roi(self, idx):
        self.roi_manager.pop(idx)
        self.refresh_roi_table()
        self.sync_rois()

    def sync_rois(self):
        for w in self.widgets:
            w.set_roi_list(self.roi_manager)

    def apply_windowing_all(self):
        min_h, max_h = self.spin_min_hu.value(), self.spin_max_hu.value()
        c, w_val = self.spin_wc.value(), self.spin_ww.value()
        for wd in self.widgets:
            disp = ImageUtils.apply_windowing(wd.raw_data, min_h, max_h, c, w_val)
            wd.update_windowing(disp)

    def pick_font_color(self):
        c = QColorDialog.getColor()
        if c.isValid():
            self.font_color = c
            self.refresh_display_style()

    def refresh_display_style(self):
        is_inside = self.radio_style_b.isChecked()
        if is_inside:
            self.font_color = QColor("yellow")
        else:
            self.font_color = QColor("black")
        view_mode = "Bottom" if self.radio_view_bottom.isChecked() else "Corner"
        show_heatmap = self.chk_heatmap.isChecked()
        for w in self.widgets:
            w.show_label_inside = is_inside
            w.label_color = self.font_color
            w.view_mode = view_mode
            w.show_heatmap = show_heatmap
            w.updateGeometry()
            w.update()
        self.rearrange_grid()

    # --- 修复 1: 保存逻辑重构 (Strict WYSIWYG) ---
    def save_final_image(self):
        if not self.widgets:
            return

        # 1. 强制保存为 PNG
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Image", "", "PNG Image (*.png)"
        )
        if not file_path:
            return

        # 补全扩展名
        if not file_path.lower().endswith(".png"):
            file_path += ".png"

        # --- 获取配置 ---
        is_transparent = self.chk_save_transparent.isChecked()

        # 2. 确定尺寸参数 (保持原有高分屏逻辑)
        BASE_CELL_WIDTH = 1200
        scale_factor = BASE_CELL_WIDTH / 300.0

        cols = self.spin_cols.value()
        rows = math.ceil(len(self.widgets) / cols)
        sx = self.spin_space_x.value() * scale_factor
        sy = self.spin_space_y.value() * scale_factor

        max_height_ratio = 1.0
        for w in self.widgets:
            aspect = w.get_virtual_aspect()
            if aspect > 0:
                h_ratio = 1.0 / aspect
                if h_ratio > max_height_ratio:
                    max_height_ratio = h_ratio

        cell_h = int(BASE_CELL_WIDTH * max_height_ratio)
        total_w = int(cols * BASE_CELL_WIDTH + (cols - 1) * sx)
        total_h = int(rows * cell_h + (rows - 1) * sy)

        margin = int(50 * scale_factor)
        final_w = total_w + 2 * margin
        final_h = total_h + 2 * margin

        # 3. 初始化画布 (ARGB32 支持透明)
        image = QImage(final_w, final_h, QImage.Format.Format_ARGB32)

        if is_transparent:
            image.fill(Qt.GlobalColor.transparent)  # 填充透明
        else:
            image.fill(Qt.GlobalColor.white)  # 填充白色

        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # 4. 绘制内容
        for idx, widget in enumerate(self.widgets):
            r = idx // cols
            c = idx % cols

            x_pos = margin + c * (BASE_CELL_WIDTH + sx)
            y_pos = margin + r * (cell_h + sy)

            target_rect = QRectF(x_pos, y_pos, BASE_CELL_WIDTH, cell_h)

            # 传入 is_transparent 参数
            widget.render_content(painter, target_rect, scale_factor, is_transparent)

        painter.end()

        # 5. 保存图片
        save_success = image.save(file_path)

        if save_success:
            # --- 保存 JSON 信息 (含间距) ---
            try:
                json_path = os.path.splitext(file_path)[0] + ".json"

                # 收集信息
                template_path = ""
                if self.current_template_filename:
                    template_path = os.path.join(
                        self.line_sub_path.text(), self.current_template_filename
                    )

                meta_data = {
                    "root_dir": self.root_dir,
                    "template_path": template_path,
                    "sub_path": self.line_sub_path.text(),
                    "windowing": {
                        "level (center)": self.spin_wc.value(),
                        "width": self.spin_ww.value(),
                        "min_hu": self.spin_min_hu.value(),
                        "max_hu": self.spin_max_hu.value(),
                    },
                    "layout": {
                        "rows": rows,
                        "cols": cols,
                        "spacing_x": self.spin_space_x.value(),  # [新增] X间距
                        "spacing_y": self.spin_space_y.value(),  # [新增] Y间距
                    },
                    "is_transparent": is_transparent,
                }

                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(meta_data, f, indent=4, ensure_ascii=False)

                QMessageBox.information(
                    self,
                    "Success",
                    f"Image saved to:\n{file_path}\n\nMetadata saved to:\n{json_path}",
                )
            except Exception as e:
                QMessageBox.warning(
                    self, "Warning", f"Image saved but JSON failed:\n{e}"
                )
        else:
            QMessageBox.critical(self, "Error", "Failed to save image.")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


