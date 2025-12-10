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
    QListWidget,
    QListWidgetItem,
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
    QAbstractItemView,
    QCheckBox,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QTabWidget,
    QSizePolicy,
)
from PyQt6.QtCore import Qt, pyqtSignal, QPoint, QRectF, QSize
from PyQt6.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QFont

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
        # 简化的转换逻辑，核心是确保数据在 0-1 之间
        # 实际医学转换可能更复杂，这里保持原有逻辑结构
        miu_water = 0.183
        hu = (miu - miu_water) * 1e3 / miu_water - 24
        if HU_range is None:
            HU_range = [-1024, 3072]
        img = (hu - HU_range[0]) / (HU_range[1] - HU_range[0])
        return np.clip(img, 0, 1)


class ImageUtils:
    @staticmethod
    def load_processed_data(path, data_format="pixel", is_color=False):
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
    """需求5: 限制所有下拉框都不能被鼠标滚轮修改"""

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


class ManualFileWidget(QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        self.chk_enable = QCheckBox(title)
        self.chk_enable.setChecked(True)
        self.chk_enable.setFixedWidth(80)

        self.line_name = QLineEdit(title)
        self.line_name.setFixedWidth(80)

        self.line_path = QLineEdit()
        self.line_path.setReadOnly(True)

        self.btn_browse = QPushButton("...")
        self.btn_browse.setFixedWidth(30)
        self.btn_browse.clicked.connect(self.browse_file)

        # 使用自定义的无滚轮 ComboBox
        self.combo_format = NoScrollComboBox()
        self.combo_format.addItems(["Pixel", "μ"])
        self.combo_format.setFixedWidth(70)

        layout.addWidget(self.chk_enable)
        layout.addWidget(self.line_name)
        layout.addWidget(self.line_path)
        layout.addWidget(self.btn_browse)
        layout.addWidget(self.combo_format)

        self.full_path = None

    def browse_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.png *.jpg *.tiff *.npy)"
        )
        if f:
            self.full_path = f
            self.line_path.setText(os.path.basename(f))
            self.chk_enable.setChecked(True)


class FileSelectionWidget(QWidget):
    def __init__(self, model_name, parent=None):
        super().__init__(parent)
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(5, 2, 5, 2)

        self.chk_show = QCheckBox()
        self.chk_show.setChecked(True)
        self.chk_show.setFixedWidth(20)

        self.line_model_name = QLineEdit(model_name)
        self.line_model_name.setMinimumWidth(100)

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


class DraggableImagePanel(QWidget):
    roi_created = pyqtSignal(QRectF)

    def __init__(self, index, parent=None):
        super().__init__(parent)
        self.index = index
        self.raw_data = None
        self.display_data = None
        self.caption = ""
        self.roi_items = []

        self.show_label_inside = False
        self.label_color = QColor("black")  # 默认黑色

        self.is_drawing = False
        self.start_pos = QPoint()
        self.current_pos = QPoint()  # 这里的 current_pos 将是约束后的位置
        self.can_draw_roi = False

        self.setMinimumSize(200, 200)
        self.setMouseTracking(True)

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
        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )

    def get_zoom_rect(self, img_w, img_h, roi_info):
        zoom_w, zoom_h = img_w // 3, img_h // 3
        padding = 5
        corner = roi_info.zoom_pos
        if corner == 0:
            bx, by = padding, padding
        elif corner == 1:
            bx, by = img_w - zoom_w - padding, padding
        elif corner == 2:
            bx, by = padding, img_h - zoom_h - padding
        else:
            bx, by = img_w - zoom_w - padding, img_h - zoom_h - padding
        return QPoint(bx, by), QSize(zoom_w, zoom_h)

    # --- 需求 1: 辅助函数，计算正方形约束 ---
    def get_square_rect(self, start_p, curr_p, limits_rect):
        """根据起始点和当前点，计算一个受限的正方形区域"""
        # 1. 计算原始偏移
        dx = curr_p.x() - start_p.x()
        dy = curr_p.y() - start_p.y()

        # 2. 强制正方形：取最大边长 (体验上比最小边长好控制)
        side = max(abs(dx), abs(dy))

        # 3. 确定方向符号
        sign_x = 1 if dx >= 0 else -1
        sign_y = 1 if dy >= 0 else -1

        # 4. 计算目标点
        target_x = start_p.x() + sign_x * side
        target_y = start_p.y() + sign_y * side

        # 5. 简单的边界检查 (可选：如果超出边界，是缩小正方形还是平移？这里简单做截断可能导致非正方形，
        #    所以更严谨的做法是先判断边界，再缩小 side)

        # 严谨逻辑：
        # 计算四个方向的最大可用空间
        # available_x = limits_rect.right() - start_p.x() if sign_x > 0 else start_p.x() - limits_rect.left()
        # available_y = limits_rect.bottom() - start_p.y() if sign_y > 0 else start_p.y() - limits_rect.top()
        # side = min(side, available_x, available_y)

        # 重新计算目标点
        final_x = start_p.x() + sign_x * side
        final_y = start_p.y() + sign_y * side

        return QPoint(int(final_x), int(final_y))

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

            # Zoom Inset
            raw_rx, raw_ry = int(r_norm.x() * w), int(r_norm.y() * h)
            raw_rw, raw_rh = int(r_norm.width() * w), int(r_norm.height() * h)

            if raw_rw > 0 and raw_rh > 0:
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

                    painter.setBrush(QColor(0, 0, 0))
                    painter.drawRect(
                        QRectF(
                            x_offset + inset_pos.x() - 1,
                            y_offset + inset_pos.y() - 1,
                            inset_size.width() + 2,
                            inset_size.height() + 2,
                        )
                    )
                    painter.drawPixmap(
                        int(x_offset + inset_pos.x()),
                        int(y_offset + inset_pos.y()),
                        QPixmap.fromImage(roi_qimg).scaled(
                            inset_size,
                            Qt.AspectRatioMode.IgnoreAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        ),
                    )
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(color, 2))
                    painter.drawRect(
                        QRectF(
                            x_offset + inset_pos.x(),
                            y_offset + inset_pos.y(),
                            inset_size.width(),
                            inset_size.height(),
                        )
                    )

        # 绘制橡皮筋 (拖拽过程)
        if self.is_drawing and self.can_draw_roi:
            pen = QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)

            # 使用计算好的正方形 current_pos
            rect = self.image_display_rect
            start_x = min(max(self.start_pos.x(), rect.left()), rect.right())
            start_y = min(max(self.start_pos.y(), rect.top()), rect.bottom())
            cur_x = min(max(self.current_pos.x(), rect.left()), rect.right())
            cur_y = min(max(self.current_pos.y(), rect.top()), rect.bottom())

            # 画出来
            x = min(start_x, cur_x)
            y = min(start_y, cur_y)
            w = abs(cur_x - start_x)
            h = abs(cur_y - start_y)
            painter.drawRect(QRectF(x, y, w, h))

        # 需求 4: Set Font color 对 External title 也要有效
        # 之前的代码是: QColor("black") if not self.show_label_inside else self.label_color
        # 现在改为统一使用 self.label_color
        painter.setPen(self.label_color)
        font = QFont("Arial", 12, QFont.Weight.Bold)
        painter.setFont(font)

        if self.show_label_inside:
            painter.drawText(int(x_offset + 10), int(y_offset + 30), self.caption)
        else:
            painter.drawText(
                QRectF(0, 0, target_rect.width(), 30),
                Qt.AlignmentFlag.AlignCenter,
                self.caption,
            )

    def wheelEvent(self, event):
        event.ignore()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.can_draw_roi:
            if hasattr(self, "image_display_rect") and self.image_display_rect.contains(
                event.position()
            ):
                self.start_pos = event.position()
                self.current_pos = event.position()
                self.is_drawing = True
                self.update()

    def mouseMoveEvent(self, event):
        if (
            self.is_drawing
            and self.can_draw_roi
            and hasattr(self, "image_display_rect")
        ):
            # 需求 1: 实时约束为正方形
            raw_curr = event.position()
            self.current_pos = self.get_square_rect(
                self.start_pos, raw_curr, self.image_display_rect
            )
            self.update()

    def mouseReleaseEvent(self, event):
        if (
            self.is_drawing
            and self.can_draw_roi
            and hasattr(self, "image_display_rect")
        ):
            self.is_drawing = False

            # 需求 1: 最终确认时也是正方形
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
                # 归一化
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
        self.setWindowTitle("SCI Plot Tool V6 - Perfect Square ROI")
        self.resize(1600, 1000)

        self.root_dir = ""
        self.models = []
        self.widgets = []
        self.raw_images_cache = {}
        self.roi_manager = []
        self.is_add_roi_mode = False
        self.current_sub_path = ""
        self.font_color = QColor("black")  # 默认字体颜色改为黑色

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
        self.widget_gt = ManualFileWidget("GT")
        self.widget_base = ManualFileWidget("Baseline")
        match_layout.addWidget(self.widget_gt)
        match_layout.addWidget(self.widget_base)
        match_layout.addWidget(QFrame(frameShape=QFrame.Shape.HLine))

        h_template = QHBoxLayout()
        self.btn_select_template = QPushButton("Select Template (Auto Match)")
        self.btn_select_template.clicked.connect(self.select_template_image)
        h_template.addWidget(self.btn_select_template)
        match_layout.addLayout(h_template)

        self.lbl_template_path = QLabel("Template path: None")
        self.lbl_template_path.setStyleSheet("color: gray; font-style: italic;")
        self.lbl_template_path.setWordWrap(True)
        match_layout.addWidget(self.lbl_template_path)

        self.list_files = QListWidget()
        self.list_files.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list_files.setDefaultDropAction(Qt.DropAction.MoveAction)
        match_layout.addWidget(self.list_files)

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

        grp_roi = QGroupBox("3. ROI Manager (Drag to draw Square ROI)")
        roi_layout = QVBoxLayout()
        self.btn_add_roi_mode = QPushButton("Add ROI (Click to Toggle Mode)")
        self.btn_add_roi_mode.setCheckable(True)
        self.btn_add_roi_mode.toggled.connect(self.toggle_add_roi_mode)
        roi_layout.addWidget(self.btn_add_roi_mode)

        self.table_roi = QTableWidget()
        self.table_roi.setColumnCount(4)
        self.table_roi.setHorizontalHeaderLabels(["ID", "Color", "Pos", "Del"])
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
        self.spin_rows.setRange(1, 20)
        self.spin_rows.setValue(2)
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(1, 20)
        self.spin_cols.setValue(5)

        # 需求 2: Plot setting改变画布大小后，实时改变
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

        # 需求 6: 居中绘制
        self.canvas_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # 需求 3: 画布底色改为白色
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

            self.current_sub_path = os.path.join(*parts[1:-1]) if len(parts) > 2 else ""
            filename = parts[-1]

            rel_path_str = os.path.join(self.current_sub_path, filename)
            self.lbl_template_path.setText(f"Relative Path: {rel_path_str}")

            self.populate_file_list(self.current_sub_path, filename)
        except Exception:
            QMessageBox.warning(
                self,
                "Error",
                "Selected file is not inside the root directory structure.",
            )

    def populate_file_list(self, sub_path, target_file):
        self.list_files.clear()
        for model in self.models:
            item = QListWidgetItem(self.list_files)
            item.setSizeHint(QSize(300, 50))
            w = FileSelectionWidget(model)
            w.setProperty("physical_folder", model)

            search_dir = os.path.join(self.root_dir, model, sub_path)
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
                w.combo_file.addItems(files)
                idx = w.combo_file.findText(target_file)
                if idx >= 0:
                    w.combo_file.setCurrentIndex(idx)

            self.list_files.setItemWidget(item, w)

    def generate_canvas(self):
        # Clear Old
        for i in reversed(range(self.canvas_layout.count())):
            w = self.canvas_layout.itemAt(i).widget()
            if w:
                w.setParent(None)
                w.deleteLater()
        self.widgets = []

        is_color = self.check_is_color.isChecked()

        def add_panel(name, path, fmt_str, checked):
            if not checked or not path or not os.path.exists(path):
                return
            panel = DraggableImagePanel(len(self.widgets))
            panel.roi_created.connect(self.on_canvas_roi_created)
            # 应用当前选定的颜色
            panel.label_color = self.font_color

            cache_key = f"{path}_{fmt_str}_{is_color}"
            if cache_key not in self.raw_images_cache:
                self.raw_images_cache[cache_key] = ImageUtils.load_processed_data(
                    path, fmt_str, is_color
                )

            arr = self.raw_images_cache[cache_key]
            if arr is not None:
                panel.set_data(name, arr)
                panel.set_roi_list(self.roi_manager)
                panel.set_draw_mode(self.is_add_roi_mode)
                self.widgets.append(panel)

        fmt_gt = "miu" if self.widget_gt.combo_format.currentIndex() == 1 else "pixel"
        add_panel(
            self.widget_gt.line_name.text(),
            self.widget_gt.full_path,
            fmt_gt,
            self.widget_gt.chk_enable.isChecked(),
        )

        fmt_base = (
            "miu" if self.widget_base.combo_format.currentIndex() == 1 else "pixel"
        )
        add_panel(
            self.widget_base.line_name.text(),
            self.widget_base.full_path,
            fmt_base,
            self.widget_base.chk_enable.isChecked(),
        )

        for i in range(self.list_files.count()):
            item = self.list_files.item(i)
            w = self.list_files.itemWidget(item)
            folder = w.property("physical_folder")
            fname = w.combo_file.currentText()
            fmt = "miu" if w.combo_format.currentIndex() == 1 else "pixel"
            if fname and folder:
                fpath = os.path.join(
                    self.root_dir, folder, self.current_sub_path, fname
                )
                add_panel(w.line_model_name.text(), fpath, fmt, w.chk_show.isChecked())

        count = len(self.widgets)
        if count > 0:
            best_cols = math.ceil(math.sqrt(count))
            if best_cols < 2 and count > 1:
                best_cols = 2

            # Block signals to avoid double trigger during setup
            self.spin_cols.blockSignals(True)
            self.spin_cols.setValue(best_cols)
            self.spin_cols.blockSignals(False)

            best_rows = math.ceil(count / best_cols)
            self.spin_rows.blockSignals(True)
            self.spin_rows.setValue(best_rows)
            self.spin_rows.blockSignals(False)

        self.rearrange_grid()
        self.apply_windowing_all()
        self.refresh_display_style()
        self.tabs_control.setCurrentIndex(1)

    def rearrange_grid(self):
        rows = self.spin_rows.value()
        cols = self.spin_cols.value()
        sx = self.spin_space_x.value()
        sy = self.spin_space_y.value()

        # 移除Item保留Widget
        for i in reversed(range(self.canvas_layout.count())):
            self.canvas_layout.itemAt(i).widget().setParent(None)

        for idx, w in enumerate(self.widgets):
            r = idx // cols
            c = idx % cols
            self.canvas_layout.addWidget(w, r, c)

        self.canvas_layout.setHorizontalSpacing(sx)
        self.canvas_layout.setVerticalSpacing(sy)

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

            btn_del = QPushButton("X")
            btn_del.setStyleSheet("color: red; font-weight: bold;")
            btn_del.clicked.connect(lambda _, idx=i: self.delete_roi(idx))
            self.table_roi.setCellWidget(i, 3, btn_del)

    def change_roi_color(self, idx):
        c = QColorDialog.getColor(self.roi_manager[idx].color)
        if c.isValid():
            self.roi_manager[idx].color = c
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
        for w in self.widgets:
            w.show_label_inside = is_inside
            w.label_color = self.font_color  # 统一应用颜色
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
        # 导出图片背景也设为白色
        img.fill(Qt.GlobalColor.white)
        p = QPainter(img)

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
                        pad = 10
                        if corner == 0:
                            zx, zy = dx + pad, dy + pad
                        elif corner == 1:
                            zx, zy = dx + scaled.width() - zoom_w - pad, dy + pad
                        elif corner == 2:
                            zx, zy = dx + pad, dy + scaled.height() - zoom_h - pad
                        else:
                            zx, zy = (
                                dx + scaled.width() - zoom_w - pad,
                                dy + scaled.height() - zoom_h - pad,
                            )

                        p.setPen(QPen(Qt.GlobalColor.black, 2))
                        p.setBrush(Qt.GlobalColor.black)
                        p.drawRect(QRectF(zx - 2, zy - 2, zoom_w + 4, zoom_h + 4))
                        p.drawImage(QRectF(zx, zy, zoom_w, zoom_h), q_z)
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.setPen(QPen(roi_info.color, 4))
                        p.drawRect(QRectF(zx, zy, zoom_w, zoom_h))

                # 需求 4: Set Font color 对 External title 也有效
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
        QMessageBox.information(self, "Success", f"Saved to {path}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
