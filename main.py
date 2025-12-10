import sys
import os
import glob
import math
import numpy as np
from pathlib import Path
from PIL import Image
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
    QSpacerItem,
)
from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QPointF, QRectF, QSize, QMimeData
from PyQt6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont, QDrag, QPolygonF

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
        self.zoom_pos = zoom_pos
        self.arrow_start = None
        self.arrow_end = None
        self.arrow_color = QColor("yellow")


class ManualFileWidget(QWidget):
    """用于 GT 和 Baseline，路径由用户手动指定或自动推导"""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        # 给个边框，看起来像列表项
        self.setStyleSheet(
            "ManualFileWidget { border: 1px solid #ccc; border-radius: 4px; margin: 2px; background-color: #f0f8ff; }"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        # 状态指示灯（模拟 FileSelectionWidget）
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
        # 添加属性以便与其他 Widget 统一处理
        self.setProperty("is_manual", True)

    def set_status(self, found):
        color = "#4CAF50" if found else "#9E9E9E"  # 绿色或灰色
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
    """用于从文件夹中搜索匹配文件"""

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

    def __init__(self, index, parent=None):
        super().__init__(parent)
        self.index = index
        self.raw_data = None
        self.display_data = None
        self.caption = ""
        self.roi_items = []

        # 记录关联的 List Widget，用于交换
        self.associated_list_widget = None

        self.show_label_inside = False
        self.label_color = QColor("black")

        self.can_draw_roi = False
        self.is_drawing_roi = False
        self.is_swap_mode = False
        self.is_drawing_arrow = False
        self.target_arrow_roi_index = -1

        self.start_pos = QPoint()
        self.current_pos = QPoint()
        self.zoom_rects_cache = {}

        self.setMinimumSize(200, 200)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)

    def set_data(self, caption, raw_data):
        self.caption = caption
        self.raw_data = raw_data
        self.update()

    def update_windowing(self, display_data):
        self.display_data = display_data
        self.update()

    def set_roi_list(self, roi_items):
        self.roi_items = roi_items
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

    def update_cursor(self):
        if self.target_arrow_roi_index != -1:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self.can_draw_roi:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self.is_swap_mode:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def get_zoom_rect(self, img_w, img_h, roi_info):
        zoom_w, zoom_h = img_w // 3, img_h // 3
        corner = roi_info.zoom_pos
        if corner == 0:  # Top-Left
            bx, by = 0, 0
        elif corner == 1:  # Top-Right
            bx, by = img_w - zoom_w, 0
        elif corner == 2:  # Bottom-Left
            bx, by = 0, img_h - zoom_h
        else:  # Bottom-Right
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

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.display_data is None:
            painter.setPen(Qt.GlobalColor.black)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No Image")
            return

        h, w = self.display_data.shape[:2]
        ensure_contiguous = np.ascontiguousarray(self.display_data)

        if self.display_data.ndim == 3:
            qimg = QImage(
                ensure_contiguous.data, w, h, 3 * w, QImage.Format.Format_RGB888
            )
        else:
            qimg = QImage(
                ensure_contiguous.data, w, h, w, QImage.Format.Format_Grayscale8
            )

        target_rect = self.rect()
        top_margin = 30 if not self.show_label_inside else 0
        img_rect = QRectF(
            0, top_margin, target_rect.width(), target_rect.height() - top_margin
        )

        scaled_pixmap = QPixmap.fromImage(qimg).scaled(
            img_rect.size().toSize(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        x_offset = (img_rect.width() - scaled_pixmap.width()) / 2
        y_offset = top_margin + (img_rect.height() - scaled_pixmap.height()) / 2
        self.image_display_rect = QRectF(
            x_offset, y_offset, scaled_pixmap.width(), scaled_pixmap.height()
        )

        painter.drawPixmap(int(x_offset), int(y_offset), scaled_pixmap)

        self.zoom_rects_cache = {}

        # 绘制 ROI
        for idx, r_info in enumerate(self.roi_items):
            r_norm = r_info.rect_norm
            color = r_info.color

            painter.setPen(QPen(color, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)

            rx = x_offset + r_norm.x() * scaled_pixmap.width()
            ry = y_offset + r_norm.y() * scaled_pixmap.height()
            rw = r_norm.width() * scaled_pixmap.width()
            rh = r_norm.height() * scaled_pixmap.height()
            painter.drawRect(QRectF(rx, ry, rw, rh))

            raw_rx, raw_ry = int(r_norm.x() * w), int(r_norm.y() * h)
            raw_rw, raw_rh = int(r_norm.width() * w), int(r_norm.height() * h)

            if raw_rw <= 0 or raw_rh <= 0:
                continue

            if self.display_data.ndim == 3:
                roi_slice = self.display_data[
                    raw_ry : raw_ry + raw_rh, raw_rx : raw_rx + raw_rw, :
                ]
            else:
                roi_slice = self.display_data[
                    raw_ry : raw_ry + raw_rh, raw_rx : raw_rx + raw_rw
                ]

            if roi_slice.size > 0:
                roi_contig = np.ascontiguousarray(roi_slice)
                if self.display_data.ndim == 3:
                    roi_qimg = QImage(
                        roi_contig.data,
                        raw_rw,
                        raw_rh,
                        3 * raw_rw,
                        QImage.Format.Format_RGB888,
                    )
                else:
                    roi_qimg = QImage(
                        roi_contig.data,
                        raw_rw,
                        raw_rh,
                        raw_rw,
                        QImage.Format.Format_Grayscale8,
                    )

                inset_pos, inset_size = self.get_zoom_rect(
                    scaled_pixmap.width(), scaled_pixmap.height(), r_info
                )

                zoom_abs_rect = QRectF(
                    x_offset + inset_pos.x(),
                    y_offset + inset_pos.y(),
                    inset_size.width(),
                    inset_size.height(),
                )
                self.zoom_rects_cache[idx] = zoom_abs_rect

                painter.setBrush(QColor(0, 0, 0))
                painter.drawRect(zoom_abs_rect)

                painter.drawPixmap(
                    int(zoom_abs_rect.x()),
                    int(zoom_abs_rect.y()),
                    QPixmap.fromImage(roi_qimg).scaled(
                        inset_size,
                        Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    ),
                )

                if self.target_arrow_roi_index == idx:
                    painter.setPen(QPen(Qt.GlobalColor.white, 2, Qt.PenStyle.DashLine))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(zoom_abs_rect.adjusted(2, 2, -2, -2))

                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(color, 2))
                painter.drawRect(zoom_abs_rect)

                if r_info.arrow_start is not None and r_info.arrow_end is not None:
                    self.draw_arrow(
                        painter,
                        zoom_abs_rect,
                        r_info.arrow_start,
                        r_info.arrow_end,
                        r_info.arrow_color,
                    )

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
            self.draw_arrow(painter, z_rect, s_norm, e_norm, QColor("cyan"))

        painter.setPen(self.label_color)
        font = QFont("Arial", 12, QFont.Weight.Bold)
        painter.setFont(font)

        if self.show_label_inside:
            painter.drawText(int(x_offset + 10), int(y_offset + 20), self.caption)
        else:
            painter.drawText(
                QRectF(0, 0, target_rect.width(), 30),
                Qt.AlignmentFlag.AlignCenter,
                self.caption,
            )

    def draw_arrow(self, painter, rect, start_norm, end_norm, color):
        sx = rect.x() + start_norm.x() * rect.width()
        sy = rect.y() + start_norm.y() * rect.height()
        ex = rect.x() + end_norm.x() * rect.width()
        ey = rect.y() + end_norm.y() * rect.height()

        painter.setPen(QPen(color, 2))
        painter.setBrush(color)

        p1 = QPointF(sx, sy)
        p2 = QPointF(ex, ey)
        painter.drawLine(p1, p2)

        angle = math.atan2(p1.y() - p2.y(), p1.x() - p2.x())
        arrow_size = 8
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
            self.current_pos = self.get_square_rect(
                self.start_pos, raw_curr, self.image_display_rect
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
            raw_curr = event.position()
            constrained_curr = self.get_square_rect(
                self.start_pos, raw_curr, self.image_display_rect
            )
            self.update()

            rect = self.image_display_rect
            start_x = min(max(self.start_pos.x(), rect.left()), rect.right())
            start_y = min(max(self.start_pos.y(), rect.top()), rect.bottom())
            end_x = min(max(constrained_curr.x(), rect.left()), rect.right())
            end_y = min(max(constrained_curr.y(), rect.top()), rect.bottom())

            x = min(start_x, end_x)
            y = min(start_y, end_y)
            w = abs(end_x - start_x)
            h = abs(end_y - start_y)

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
        self.setWindowTitle("SCI Plot Tool V12 - Ultimate Fix (No ListWidget)")
        self.resize(1600, 1000)

        self.root_dir = ""
        self.models = []
        self.widgets = []
        self.raw_images_cache = {}
        self.roi_manager = []

        self.is_add_roi_mode = False
        self.is_swap_mode = False
        self.current_arrow_editing_roi_index = -1

        self.font_color = QColor("black")

        self.current_template_filename = ""
        self.last_sub_path = ""

        # === 核心修改：预先创建 GT 和 Baseline 控件 ===
        self.widget_gt = ManualFileWidget("GT")
        self.widget_base = ManualFileWidget("Baseline")

        self.setup_ui()

    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # === 左侧 Tabs ===
        self.tabs_control = QTabWidget()
        self.tabs_control.setFixedWidth(500)

        # Tab 1: Data & Match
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

        # 模板选择和路径输入
        h_template = QHBoxLayout()
        self.btn_select_template = QPushButton("Select Template (Auto Fill)")
        self.btn_select_template.clicked.connect(self.select_template_image)
        h_template.addWidget(self.btn_select_template)
        match_layout.addLayout(h_template)

        h_subpath = QHBoxLayout()
        h_subpath.addWidget(QLabel("Sample Subpath:"))
        self.line_sub_path = QLineEdit()
        self.line_sub_path.setPlaceholderText("e.g. AAPM/body1/sample-0")
        self.line_sub_path.editingFinished.connect(self.on_subpath_changed)
        h_subpath.addWidget(self.line_sub_path)
        match_layout.addLayout(h_subpath)

        match_layout.addWidget(QFrame(frameShape=QFrame.Shape.HLine))

        # === 核心修改：使用 QScrollArea + QVBoxLayout 代替 QListWidget ===
        # 这样可以随意 removeWidget / insertWidget 而不销毁对象，避免崩溃
        self.scroll_files = QScrollArea()
        self.scroll_files.setWidgetResizable(True)
        self.widget_file_list_container = QWidget()
        self.file_list_layout = QVBoxLayout(self.widget_file_list_container)
        self.file_list_layout.setContentsMargins(0, 0, 0, 0)
        self.file_list_layout.setSpacing(2)
        self.file_list_layout.addStretch()  # 底部弹簧

        self.scroll_files.setWidget(self.widget_file_list_container)
        match_layout.addWidget(self.scroll_files)

        # 初始添加 GT 和 Baseline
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

        # Tab 2: Settings & Tools
        self.tab_settings = QWidget()
        layout_set = QVBoxLayout(self.tab_settings)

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
        self.table_roi.setColumnCount(6)
        self.table_roi.setHorizontalHeaderLabels(
            ["ID", "Box Color", "Pos", "Arrow Col", "Arrow", "Del"]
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

        self.btn_save = QPushButton("Save High-Res Image")
        self.btn_save.setFixedHeight(40)
        self.btn_save.clicked.connect(self.save_final_image)
        layout_set.addWidget(self.btn_save)
        layout_set.addStretch()

        self.tabs_control.addTab(self.tab_settings, "2. Settings & Tools")
        main_layout.addWidget(self.tabs_control)

        # === 右侧画布 ===
        self.scroll_area = QScrollArea()
        self.canvas_container = QWidget()
        self.canvas_layout = QGridLayout(self.canvas_container)
        self.canvas_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_container.setStyleSheet("background-color: white;")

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
            # 清空并重新生成列表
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
        # 1. 清空 Layout 中的 FileSelectionWidget，但保留 GT 和 Base (如果它们在)
        # 简单粗暴方案：移除所有，然后重新添加
        while self.file_list_layout.count():
            child = self.file_list_layout.takeAt(0)
            if child.widget():
                child.widget().setParent(None)  # 彻底移除，除了我们特意保留引用的

        # 2. 重新添加 GT 和 Base
        self.file_list_layout.addWidget(self.widget_gt)
        self.file_list_layout.addWidget(self.widget_base)

        # 3. 添加新的模型文件
        for model in self.models:
            w = FileSelectionWidget(model)
            w.setProperty("physical_folder", model)
            w.combo_file.currentIndexChanged.connect(self.update_file_list_status)
            self.refresh_widget_combo(w, target_file)
            self.file_list_layout.addWidget(w)

        self.file_list_layout.addStretch()  # 重新添加底部的 stretch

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

        # 更新 GT 和 Baseline 的路径推导
        for w_manual in [self.widget_gt, self.widget_base]:
            if w_manual.chk_enable.isChecked() and w_manual.full_path:
                current_p_raw = w_manual.full_path
                current_p_norm = current_p_raw.replace("\\", "/")

                if old_path_norm in current_p_norm:
                    new_p_norm = current_p_norm.replace(old_path_norm, new_path_norm)
                    new_p_sys = new_p_norm.replace("/", os.sep)

                    if os.path.exists(new_p_sys):
                        w_manual.set_file_path(new_p_sys)
                    else:
                        QMessageBox.warning(
                            self,
                            "File Not Found",
                            f"Could not auto-update {w_manual.line_name.text()} path.\n"
                            f"Tried replacing '{old_path_norm}' with '{new_path_norm}'.\n"
                            f"Resulting path not found:\n{new_p_sys}\n\nPlease check manually.",
                        )

        self.last_sub_path = new_path_norm
        self.update_file_list_status()

    def update_file_list_status(self):
        sub_path = self.line_sub_path.text()
        target_name = self.current_template_filename

        # 遍历 Layout
        count = self.file_list_layout.count()
        for i in range(count):
            item = self.file_list_layout.itemAt(i)
            if not item or not item.widget():
                continue

            w = item.widget()
            # 跳过 ManualFileWidget (GT/Base)
            if w.property("is_manual"):
                continue

            # 处理 FileSelectionWidget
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
        # 清空 Canvas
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
        self.btn_swap_mode.setText("Swap Image Order Mode: OFF")

        is_color = self.check_is_color.isChecked()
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

                panel.associated_list_widget = list_widget_ref

                panel.label_color = self.font_color
                panel.set_data(name, arr)
                panel.set_roi_list(self.roi_manager)
                self.widgets.append(panel)
            except Exception as e:
                print(f"Skipping {name} due to error: {e}")

        # === 核心逻辑修改：按 Layout 顺序生成 ===
        count = self.file_list_layout.count()
        for i in range(count):
            item = self.file_list_layout.itemAt(i)
            if not item or not item.widget():
                continue

            w = item.widget()

            # 判断类型
            if w.property("is_manual"):
                # GT / Base
                fmt = "miu" if w.combo_format.currentIndex() == 1 else "pixel"
                add_panel(
                    w.line_name.text(),
                    w.full_path,
                    fmt,
                    w.chk_enable.isChecked(),
                    list_widget_ref=w,
                )
            elif isinstance(w, FileSelectionWidget):
                # Model Files
                folder = w.property("physical_folder")
                fname = w.combo_file.currentText()
                fmt = "miu" if w.combo_format.currentIndex() == 1 else "pixel"
                if fname and folder:
                    fpath = os.path.join(self.root_dir, folder, sub_path, fname)
                    add_panel(
                        w.line_model_name.text(),
                        fpath,
                        fmt,
                        w.chk_show.isChecked(),
                        list_widget_ref=w,
                    )

        # 重新排列网格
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

    # === 核心修复：彻底解决卡死的 Swap 逻辑 ===
    def swap_widgets(self, src_idx, target_idx):
        if 0 <= src_idx < len(self.widgets) and 0 <= target_idx < len(self.widgets):
            # 1. 交换 Canvas 列表中的对象
            self.widgets[src_idx], self.widgets[target_idx] = (
                self.widgets[target_idx],
                self.widgets[src_idx],
            )
            # 更新索引
            for i, w in enumerate(self.widgets):
                w.index = i

            # 2. 同步左侧列表 (Layout 排序)
            # 使用 Layout 的 insertWidget 和 removeWidget，这是绝对安全的
            w1 = self.widgets[src_idx].associated_list_widget
            w2 = self.widgets[target_idx].associated_list_widget

            if w1 and w2:
                # 获取它们当前的 layout index
                idx1 = self.file_list_layout.indexOf(w1)
                idx2 = self.file_list_layout.indexOf(w2)

                if idx1 != -1 and idx2 != -1:
                    # 我们希望交换位置。
                    # 为了安全，先移除 index 较大的，再移除较小的
                    # 然后按新顺序插入
                    first_idx = min(idx1, idx2)
                    second_idx = max(idx1, idx2)

                    first_widget = self.file_list_layout.itemAt(first_idx).widget()
                    second_widget = self.file_list_layout.itemAt(second_idx).widget()

                    # 移除 (不会删除对象，只是从布局中拿出来)
                    self.file_list_layout.removeWidget(second_widget)
                    self.file_list_layout.removeWidget(first_widget)

                    # 插入 (交换位置)
                    # 注意：如果原本是 [A(0), B(1)]，我们想要 [B(0), A(1)]
                    # 此时 first_idx=0, second_idx=1
                    # 我们先插入原来的 second_widget 到 first_idx
                    self.file_list_layout.insertWidget(first_idx, second_widget)
                    # 再插入原来的 first_widget 到 second_idx
                    self.file_list_layout.insertWidget(second_idx, first_widget)

            self.rearrange_grid()

    # --- ROI 相关 (未变) ---

    def toggle_add_roi_mode(self, checked):
        self.is_add_roi_mode = checked
        self.btn_add_roi_mode.setText(
            "Draw ROI: ON (Square Only)"
            if checked
            else "Add ROI (Click to Toggle Mode)"
        )
        self.btn_add_roi_mode.setStyleSheet(
            "background-color: #ffcccc;" if checked else ""
        )

        if checked and self.is_swap_mode:
            self.btn_swap_mode.click()

        for w in self.widgets:
            w.set_draw_mode(checked)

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
        new_roi.zoom_pos = idx % 4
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
            "Mode Enabled: Please draw an arrow inside the Zoomed Area of ANY image.\n"
            "Drag from tail to head.",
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

            btn_del = QPushButton("X")
            btn_del.setStyleSheet("color: red; font-weight: bold;")
            btn_del.clicked.connect(lambda _, idx=i: self.delete_roi(idx))
            self.table_roi.setCellWidget(i, 5, btn_del)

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

        for w in self.widgets:
            w.show_label_inside = is_inside
            w.label_color = self.font_color
            w.update()
        self.rearrange_grid()

    def save_final_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save", "", "Images (*.png *.jpg)")
        if not path:
            return

        cols = self.spin_cols.value()
        if cols == 0:
            cols = 1
        rows = (len(self.widgets) + cols - 1) // cols
        unit_w, unit_h = 512, 512
        sx, sy = self.spin_space_x.value(), self.spin_space_y.value()
        is_inside = self.radio_style_b.isChecked()
        header_h = 50 if not is_inside else 0
        total_w = cols * unit_w + (cols - 1) * sx
        total_h = rows * (unit_h + header_h) + (rows - 1) * sy
        img = QImage(total_w, total_h, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.white)
        p = QPainter(img)

        dummy_panel = DraggableImagePanel(0)

        for idx, w in enumerate(self.widgets):
            r = idx // cols
            c = idx % cols
            x = c * (unit_w + sx)
            y = r * (unit_h + header_h + sy)
            if w.display_data is not None:
                arr = w.display_data
                h_d, w_d = arr.shape[:2]
                contig = np.ascontiguousarray(arr)
                qi = (
                    QImage(contig.data, w_d, h_d, 3 * w_d, QImage.Format.Format_RGB888)
                    if arr.ndim == 3
                    else QImage(
                        contig.data, w_d, h_d, w_d, QImage.Format.Format_Grayscale8
                    )
                )
                scaled = qi.scaled(
                    unit_w,
                    unit_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                dx = x + (unit_w - scaled.width()) // 2
                dy = y + header_h + (unit_h - scaled.height()) // 2
                p.drawImage(dx, dy, scaled)

                for roi_i, roi_info in enumerate(self.roi_manager):
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(roi_info.color, 4))
                    rx = dx + roi_info.rect_norm.x() * scaled.width()
                    ry = dy + roi_info.rect_norm.y() * scaled.height()
                    p.drawRect(
                        QRectF(
                            rx,
                            ry,
                            roi_info.rect_norm.width() * scaled.width(),
                            roi_info.rect_norm.height() * scaled.height(),
                        )
                    )

                    raw_rx, raw_ry = int(roi_info.rect_norm.x() * w_d), int(
                        roi_info.rect_norm.y() * h_d
                    )
                    raw_rw, raw_rh = int(roi_info.rect_norm.width() * w_d), int(
                        roi_info.rect_norm.height() * h_d
                    )
                    if raw_rw > 0 and raw_rh > 0:
                        if arr.ndim == 3:
                            roi_sl = arr[
                                raw_ry : raw_ry + raw_rh, raw_rx : raw_rx + raw_rw, :
                            ]
                        else:
                            roi_sl = arr[
                                raw_ry : raw_ry + raw_rh, raw_rx : raw_rx + raw_rw
                            ]
                        roi_c = np.ascontiguousarray(roi_sl)
                        q_z = (
                            QImage(
                                roi_c.data,
                                raw_rw,
                                raw_rh,
                                3 * raw_rw,
                                QImage.Format.Format_RGB888,
                            )
                            if arr.ndim == 3
                            else QImage(
                                roi_c.data,
                                raw_rw,
                                raw_rh,
                                raw_rw,
                                QImage.Format.Format_Grayscale8,
                            )
                        )

                        zoom_w, zoom_h = unit_w // 3, unit_h // 3
                        corner = roi_info.zoom_pos
                        if corner == 0:
                            zx, zy = dx, dy
                        elif corner == 1:
                            zx, zy = dx + scaled.width() - zoom_w, dy
                        elif corner == 2:
                            zx, zy = dx, dy + scaled.height() - zoom_h
                        else:
                            zx, zy = (
                                dx + scaled.width() - zoom_w,
                                dy + scaled.height() - zoom_h,
                            )

                        zoom_rect = QRectF(zx, zy, zoom_w, zoom_h)

                        p.setBrush(Qt.GlobalColor.black)
                        p.setPen(Qt.PenStyle.NoPen)
                        p.drawRect(zoom_rect)

                        p.drawImage(zoom_rect, q_z)

                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.setPen(QPen(roi_info.color, 4))
                        p.drawRect(zoom_rect)

                        if roi_info.arrow_start and roi_info.arrow_end:
                            dummy_panel.draw_arrow(
                                p,
                                zoom_rect,
                                roi_info.arrow_start,
                                roi_info.arrow_end,
                                roi_info.arrow_color,
                            )

                p.setPen(self.font_color)
                font = QFont("Arial", 28, QFont.Weight.Bold)
                p.setFont(font)
                if is_inside:
                    p.drawText(int(dx + 20), int(dy + 60), w.caption)
                else:
                    p.drawText(
                        QRectF(x, y, unit_w, header_h),
                        Qt.AlignmentFlag.AlignCenter,
                        w.caption,
                    )
        p.end()
        img.save(path)

        try:
            txt_path = os.path.splitext(path)[0] + ".txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("=== Image Information ===\n")
                f.write(f"Root Directory: {self.root_dir}\n")
                f.write(f"Sample Subpath: {self.line_sub_path.text()}\n")
                f.write(f"Windowing Center: {self.spin_wc.value()}\n")
                f.write(f"Windowing Width: {self.spin_ww.value()}\n")
                f.write(f"ROI Count: {len(self.roi_manager)}\n")
        except Exception as e:
            QMessageBox.warning(
                self, "Warning", f"Image saved but info file failed: {e}"
            )
            return

        QMessageBox.information(
            self, "Success", f"Saved image to {path}\nSaved info to {txt_path}"
        )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
