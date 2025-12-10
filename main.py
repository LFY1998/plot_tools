import sys
import os
import glob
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
    QSplitter,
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
    QStyle,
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
    def HU2miu(HU):
        miu_water = 0.183
        return miu_water + ((HU + 24) * miu_water / 1e3)

    @staticmethod
    def miu2HU(miu):
        miu_water = 0.183
        return (miu - miu_water) * 1e3 / miu_water - 24

    @staticmethod
    def HU2pixel(HU, new_window=None):
        if new_window is None:
            new_window = [-1024, 3072]
        img = (HU - new_window[0]) / (new_window[1] - new_window[0])
        img = np.clip(img, 0, 1)
        return img

    @staticmethod
    def miu2pixel(miu, HU_range=None):
        HU = MathUtils.miu2HU(miu)
        return MathUtils.HU2pixel(HU, HU_range)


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
# 1. 自定义控件增强
# ==========================================


class NoScrollComboBox(QComboBox):
    """禁止滚轮切换的 ComboBox"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, e):
        # 拦截滚轮事件，不传递给父类
        e.ignore()


class ROIInfo:
    """存储单个 ROI 的元数据"""

    def __init__(self, rect_norm, color=QColor("red"), zoom_pos=0):
        self.rect_norm = rect_norm  # QRectF (0-1)
        self.color = color
        self.zoom_pos = zoom_pos  # 0:TL, 1:TR, 2:BL, 3:BR


class ManualFileWidget(QWidget):
    """用于 GT 和 Baseline 的手动选择控件"""

    def __init__(self, title, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        self.chk_enable = QCheckBox(title)
        self.chk_enable.setChecked(True)
        self.chk_enable.setFixedWidth(80)

        self.line_name = QLineEdit(title)
        self.line_name.setFixedWidth(80)
        self.line_name.setPlaceholderText("Name")

        self.line_path = QLineEdit()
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

    def browse_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.png *.jpg *.tiff *.npy)"
        )
        if f:
            self.full_path = f
            self.line_path.setText(os.path.basename(f))
            self.chk_enable.setChecked(True)


class FileSelectionWidget(QWidget):
    """自动匹配列表项控件"""

    def __init__(self, model_name, parent=None):
        super().__init__(parent)
        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(5, 2, 5, 2)

        self.chk_show = QCheckBox()
        self.chk_show.setChecked(True)
        self.chk_show.setFixedWidth(20)

        # 可重命名的输入框
        self.line_model_name = QLineEdit(model_name)
        self.line_model_name.setFixedWidth(100)

        self.combo_file = NoScrollComboBox()
        self.combo_format = NoScrollComboBox()
        self.combo_format.addItems(["Pixel", "μ"])
        self.combo_format.setFixedWidth(80)

        self.layout.addWidget(self.chk_show)
        self.layout.addWidget(self.line_model_name)
        self.layout.addWidget(self.combo_file)
        self.layout.addWidget(self.combo_format)


class DraggableImagePanel(QWidget):
    """
    图像显示面板
    支持：鼠标拖拽画框、橡皮筋显示、ROI渲染
    """

    roi_created = pyqtSignal(QRectF)  # 当用户画完一个框时发送信号

    def __init__(self, index, parent=None):
        super().__init__(parent)
        self.index = index
        self.raw_data = None
        self.display_data = None
        self.caption = ""

        self.roi_items = []  # List of ROIInfo objects

        # Settings
        self.show_label_inside = False
        self.label_color = QColor("white")

        # Interaction state
        self.is_drawing = False
        self.start_pos = QPoint()
        self.current_pos = QPoint()
        self.can_draw_roi = False  # 由主窗口控制是否处于“添加ROI模式”

        self.setMinimumSize(200, 200)
        self.setMouseTracking(True)  # 开启鼠标追踪以支持橡皮筋

    def set_data(self, caption, raw_data):
        self.caption = caption
        self.raw_data = raw_data
        self.update()

    def update_windowing(self, display_data):
        self.display_data = display_data
        self.update()

    def set_roi_list(self, roi_items):
        """同步外部 ROI 列表"""
        self.roi_items = roi_items
        self.update()

    def set_draw_mode(self, enabled):
        self.can_draw_roi = enabled
        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )

    def get_zoom_rect(self, img_w, img_h, roi_idx, roi_info):
        """根据 ROI 的 zoom_pos 计算放大图位置"""
        zoom_w, zoom_h = img_w // 3, img_h // 3
        padding = 5
        corner = roi_info.zoom_pos

        # 0:TL, 1:TR, 2:BL, 3:BR
        if corner == 0:
            bx, by = padding, padding
        elif corner == 1:
            bx, by = img_w - zoom_w - padding, padding
        elif corner == 2:
            bx, by = padding, img_h - zoom_h - padding
        else:
            bx, by = img_w - zoom_w - padding, img_h - zoom_h - padding

        # 简单的堆叠逻辑：为了避免重叠，暂时不根据 index 偏移太多，
        # 或者假设用户会手动把 ROI 分配到不同角。
        # 这里仅做简单的 y 轴微调，防止完全重叠
        # offset = (roi_idx % 2) * 5
        return QPoint(bx, by), QSize(zoom_w, zoom_h)

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.display_data is None:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No Image")
            return

        # 1. 绘制底图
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

        # 2. 绘制已确定的 ROIs
        for idx, r_info in enumerate(self.roi_items):
            r_norm = r_info.rect_norm
            color = r_info.color

            pen = QPen(color, 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            # Draw Box on Main
            rx = x_offset + r_norm.x() * scaled_pixmap.width()
            ry = y_offset + r_norm.y() * scaled_pixmap.height()
            rw = r_norm.width() * scaled_pixmap.width()
            rh = r_norm.height() * scaled_pixmap.height()
            painter.drawRect(QRectF(rx, ry, rw, rh))

            # Draw Zoom Inset
            raw_rx = int(r_norm.x() * w)
            raw_ry = int(r_norm.y() * h)
            raw_rw = int(r_norm.width() * w)
            raw_rh = int(r_norm.height() * h)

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
                        scaled_pixmap.width(), scaled_pixmap.height(), idx, r_info
                    )

                    # Draw Zoom Border & Image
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

        # 3. 绘制正在拖拽的 ROI (橡皮筋)
        if self.is_drawing and self.can_draw_roi:
            pen = QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)

            # 计算当前鼠标位置限制在图像区域内
            rect = self.image_display_rect
            cur_x = min(max(self.current_pos.x(), rect.left()), rect.right())
            cur_y = min(max(self.current_pos.y(), rect.top()), rect.bottom())
            start_x = min(max(self.start_pos.x(), rect.left()), rect.right())
            start_y = min(max(self.start_pos.y(), rect.top()), rect.bottom())

            x = min(start_x, cur_x)
            y = min(start_y, cur_y)
            w = abs(cur_x - start_x)
            h = abs(cur_y - start_y)

            painter.drawRect(QRectF(x, y, w, h))

        # 4. 标题
        painter.setPen(
            QColor("black") if not self.show_label_inside else self.label_color
        )
        font = QFont("Arial", 12, QFont.Weight.Bold)
        painter.setFont(font)

        if self.show_label_inside:
            painter.drawText(int(x_offset + 10), int(y_offset + 30), self.caption)
        else:
            text_rect = QRectF(0, 0, target_rect.width(), 30)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.caption)

    # --- Interaction ---
    def wheelEvent(self, event):
        # 禁用滚轮，防止误触 (父类无行为，但以防万一)
        event.ignore()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.can_draw_roi:
            if hasattr(self, "image_display_rect") and self.image_display_rect.contains(
                event.position()
            ):
                self.start_pos = event.position()
                self.current_pos = event.position()
                self.is_drawing = True
                self.update()  # Trigger repaint for rubber band

    def mouseMoveEvent(self, event):
        if self.is_drawing and self.can_draw_roi:
            self.current_pos = event.position()
            self.update()  # Real-time update rubber band

    def mouseReleaseEvent(self, event):
        if (
            self.is_drawing
            and self.can_draw_roi
            and hasattr(self, "image_display_rect")
        ):
            self.is_drawing = False
            self.update()  # Clear rubber band

            curr_pos = event.position()
            rect = self.image_display_rect

            # Clamp
            x1 = min(max(self.start_pos.x(), rect.left()), rect.right())
            y1 = min(max(self.start_pos.y(), rect.top()), rect.bottom())
            x2 = min(max(curr_pos.x(), rect.left()), rect.right())
            y2 = min(max(curr_pos.y(), rect.top()), rect.bottom())

            x, y = min(x1, x2), min(y1, y2)
            w, h = abs(x2 - x1), abs(y2 - y1)

            if w > 5 and h > 5:
                # Convert to normalized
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
        self.setWindowTitle("SCI Plot Tool V4 - Pro")
        self.resize(1500, 1000)

        self.root_dir = ""
        self.models = []
        self.widgets = []  # List of DraggableImagePanel
        self.raw_images_cache = {}

        self.roi_manager = []  # List of ROIInfo objects
        self.is_add_roi_mode = False

        self.setup_ui()

    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        # === 左侧控制面板 ===
        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setFixedWidth(500)

        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_scroll.setWidget(control_panel)

        # --- 1. 数据源 ---
        grp_io = QGroupBox("1. 数据来源")
        io_layout = QVBoxLayout()

        # 根目录
        h_root = QHBoxLayout()
        self.btn_root = QPushButton("选择根目录")
        self.btn_root.clicked.connect(self.select_root_dir)
        self.lbl_root = QLabel("未选择")
        self.lbl_root.setWordWrap(True)
        h_root.addWidget(self.btn_root)
        h_root.addWidget(self.lbl_root)
        io_layout.addLayout(h_root)

        # 模式
        h_mode = QHBoxLayout()
        self.check_is_color = QRadioButton("RGB")
        self.check_is_gray = QRadioButton("Gray")
        self.check_is_gray.setChecked(True)
        bg = QButtonGroup(self)
        bg.addButton(self.check_is_color)
        bg.addButton(self.check_is_gray)
        h_mode.addWidget(QLabel("模式:"))
        h_mode.addWidget(self.check_is_gray)
        h_mode.addWidget(self.check_is_color)
        io_layout.addLayout(h_mode)

        grp_io.setLayout(io_layout)
        control_layout.addWidget(grp_io)

        # --- 2. 图像列表 (GT, Baseline, Models) ---
        grp_match = QGroupBox("2. 图像管理")
        match_layout = QVBoxLayout()

        # GT & Baseline
        self.widget_gt = ManualFileWidget("GT")
        self.widget_base = ManualFileWidget("Baseline")
        match_layout.addWidget(self.widget_gt)
        match_layout.addWidget(self.widget_base)

        # 分割线
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        match_layout.addWidget(line)

        # 自动匹配部分
        self.btn_select_template = QPushButton("选择模板自动匹配")
        self.btn_select_template.clicked.connect(self.select_template_image)
        match_layout.addWidget(self.btn_select_template)

        self.list_files = QListWidget()
        self.list_files.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list_files.setDefaultDropAction(Qt.DropAction.MoveAction)
        match_layout.addWidget(self.list_files)

        self.btn_confirm_data = QPushButton("生成/刷新画布")
        self.btn_confirm_data.setStyleSheet(
            "background-color: #4CAF50; color: white; font-weight: bold; height: 35px;"
        )
        self.btn_confirm_data.clicked.connect(self.generate_canvas)
        match_layout.addWidget(self.btn_confirm_data)

        grp_match.setLayout(match_layout)
        control_layout.addWidget(grp_match)

        # --- 3. ROI 管理 ---
        grp_roi = QGroupBox("3. ROI 管理")
        roi_layout = QVBoxLayout()

        self.btn_add_roi_mode = QPushButton("新增 ROI (点击进入画框模式)")
        self.btn_add_roi_mode.setCheckable(True)
        self.btn_add_roi_mode.toggled.connect(self.toggle_add_roi_mode)
        roi_layout.addWidget(self.btn_add_roi_mode)

        self.table_roi = QTableWidget()
        self.table_roi.setColumnCount(4)
        self.table_roi.setHorizontalHeaderLabels(["ID", "Color", "Pos", "Del"])
        self.table_roi.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table_roi.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        roi_layout.addWidget(self.table_roi)

        grp_roi.setLayout(roi_layout)
        control_layout.addWidget(grp_roi)

        # --- 4. 绘图参数 ---
        grp_settings = QGroupBox("4. 绘图参数")
        set_layout = QFormLayout()

        # 行列
        h_grid = QHBoxLayout()
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(1, 10)
        self.spin_rows.setValue(2)
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(1, 10)
        self.spin_cols.setValue(5)
        h_grid.addWidget(QLabel("R:"))
        h_grid.addWidget(self.spin_rows)
        h_grid.addWidget(QLabel("C:"))
        h_grid.addWidget(self.spin_cols)
        set_layout.addRow("Grid:", h_grid)

        # 间距
        h_space = QHBoxLayout()
        self.spin_space_x = QSpinBox()
        self.spin_space_x.setRange(0, 100)
        self.spin_space_x.setValue(5)
        self.spin_space_y = QSpinBox()
        self.spin_space_y.setRange(0, 100)
        self.spin_space_y.setValue(30)
        h_space.addWidget(QLabel("X:"))
        h_space.addWidget(self.spin_space_x)
        h_space.addWidget(QLabel("Y:"))
        h_space.addWidget(self.spin_space_y)

        self.spin_space_x.valueChanged.connect(self.rearrange_grid)
        self.spin_space_y.valueChanged.connect(self.rearrange_grid)
        set_layout.addRow("Spacing:", h_space)

        # 样式
        self.radio_style_a = QRadioButton("外部标题")
        self.radio_style_b = QRadioButton("内部角标")
        self.radio_style_a.setChecked(True)
        self.radio_style_a.toggled.connect(self.refresh_display_style)
        h_style = QHBoxLayout()
        h_style.addWidget(self.radio_style_a)
        h_style.addWidget(self.radio_style_b)
        set_layout.addRow("Title:", h_style)

        # 字体颜色
        self.btn_font_color = QPushButton("Set Font Color")
        self.btn_font_color.clicked.connect(self.pick_font_color)
        set_layout.addRow(self.btn_font_color)

        grp_settings.setLayout(set_layout)
        control_layout.addWidget(grp_settings)

        # --- 5. Windowing ---
        grp_ct = QGroupBox("5. Windowing (Gray Only)")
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

        ct_layout.addRow("Data Range:", self.spin_min_hu)
        ct_layout.addRow("", self.spin_max_hu)
        ct_layout.addRow("Level / Width:", self.spin_wc)
        ct_layout.addRow("", self.spin_ww)
        grp_ct.setLayout(ct_layout)
        control_layout.addWidget(grp_ct)

        # Save
        self.btn_save = QPushButton("Save High-Res Image")
        self.btn_save.setFixedHeight(40)
        self.btn_save.clicked.connect(self.save_final_image)
        control_layout.addWidget(self.btn_save)

        control_layout.addStretch()
        main_layout.addWidget(control_scroll)

        # === 右侧画布 ===
        self.scroll_area = QScrollArea()
        self.canvas_container = QWidget()
        self.canvas_layout = QGridLayout(self.canvas_container)
        self.canvas_container.setStyleSheet("background-color: #333;")
        self.scroll_area.setWidget(self.canvas_container)
        self.scroll_area.setWidgetResizable(True)
        main_layout.addWidget(self.scroll_area)

    # --- Logic: Setup ---
    def select_root_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Select Root Directory")
        if d:
            self.root_dir = d
            self.lbl_root.setText(d)
            self.models = [
                name for name in os.listdir(d) if os.path.isdir(os.path.join(d, name))
            ]

    def select_template_image(self):
        if not self.root_dir:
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
            self.populate_file_list(self.current_sub_path, filename)
        except Exception:
            QMessageBox.warning(self, "Error", "Invalid path.")

    def populate_file_list(self, sub_path, target_file):
        self.list_files.clear()
        for model in self.models:
            item = QListWidgetItem(self.list_files)
            item.setSizeHint(QSize(300, 50))
            w = FileSelectionWidget(model)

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

    # --- Logic: Canvas Generation ---
    def generate_canvas(self):
        # Clear existing widgets
        for i in reversed(range(self.canvas_layout.count())):
            self.canvas_layout.itemAt(i).widget().setParent(None)
        self.widgets = []

        is_color = self.check_is_color.isChecked()

        # Helper to load and create panel
        def add_panel(name, path, fmt_str, checked):
            if not checked or not path or not os.path.exists(path):
                return

            panel = DraggableImagePanel(len(self.widgets))
            panel.roi_created.connect(self.on_canvas_roi_created)  # Connect signal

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

        # 1. GT
        fmt_gt = "miu" if self.widget_gt.combo_format.currentIndex() == 1 else "pixel"
        add_panel(
            self.widget_gt.line_name.text(),
            self.widget_gt.full_path,
            fmt_gt,
            self.widget_gt.chk_enable.isChecked(),
        )

        # 2. Baseline
        fmt_base = (
            "miu" if self.widget_base.combo_format.currentIndex() == 1 else "pixel"
        )
        add_panel(
            self.widget_base.line_name.text(),
            self.widget_base.full_path,
            fmt_base,
            self.widget_base.chk_enable.isChecked(),
        )

        # 3. Models
        for i in range(self.list_files.count()):
            item = self.list_files.item(i)
            w = self.list_files.itemWidget(item)

            filename = w.combo_file.currentText()
            if filename:
                full_path = os.path.join(
                    self.root_dir,
                    w.lbl_model.text() if hasattr(w, "lbl_model") else self.models[i],
                    self.current_sub_path,
                    filename,
                )  # Wait, need robust model mapping.
                # Actually, w.line_model_name is the display name, but we need physical folder name.
                # In populate_file_list, I didn't store folder name in w. Let's assume folder order matches or reconstruct.
                # Correction: populate_file_list loop iterates self.models.
                # Let's fix path retrieval: FileSelectionWidget needs to store physical folder.
                # Quick fix: The original widget had lbl_model. Now I replaced it with line_model_name.
                # I should store physical folder in the widget.
                pass

        # Re-implementation of loop correctly
        # In populate(), we iterate self.models. The item order initially matches self.models.
        # But drag-drop changes order.
        # We need to store hidden data.

        # Fixing populate_file_list first? No, let's just pass physical folder to FileSelectionWidget ctor and store it.
        # See modified Class below.

        # (Assuming FileSelectionWidget modification done, see below)

        pass  # placeholder

        # Actual Loop
        for i in range(self.list_files.count()):
            item = self.list_files.item(i)
            w = self.list_files.itemWidget(item)

            # Retrieve stored physical folder
            # Since I can't easily modify the class above without re-pasting, I will attach it dynamically in populate
            # or rely on the label I replaced. Wait, I replaced QLabel with QLineEdit.
            # Let's check `populate_file_list` again.
            # I used `w = FileSelectionWidget(model)`. `model` is the folder name.
            # Inside `FileSelectionWidget.__init__`: `self.line_model_name = QLineEdit(model_name)`.
            # So the initial text is the folder name.
            # But if user renames it, we lose the folder name.
            # Fix: Store folder name in a property.

            physical_folder = w.property("physical_folder")
            filename = w.combo_file.currentText()
            fmt_str = "miu" if w.combo_format.currentIndex() == 1 else "pixel"

            if filename and physical_folder:
                full_path = os.path.join(
                    self.root_dir, physical_folder, self.current_sub_path, filename
                )
                add_panel(
                    w.line_model_name.text(), full_path, fmt_str, w.chk_show.isChecked()
                )

        self.rearrange_grid()
        self.apply_windowing_all()
        self.refresh_display_style()

    def rearrange_grid(self):
        rows = self.spin_rows.value()
        cols = self.spin_cols.value()
        sx = self.spin_space_x.value()
        sy = self.spin_space_y.value()

        for i in reversed(range(self.canvas_layout.count())):
            self.canvas_layout.itemAt(i).widget().setParent(None)

        for idx, w in enumerate(self.widgets):
            r = idx // cols
            c = idx % cols
            self.canvas_layout.addWidget(w, r, c)

        self.canvas_layout.setHorizontalSpacing(sx)
        self.canvas_layout.setVerticalSpacing(sy)

    # --- Logic: ROI Management ---

    def toggle_add_roi_mode(self, checked):
        self.is_add_roi_mode = checked
        text = (
            "画框模式: ON (点击图片添加)" if checked else "新增 ROI (点击进入画框模式)"
        )
        self.btn_add_roi_mode.setText(text)
        self.btn_add_roi_mode.setStyleSheet(
            "background-color: #ffcccc;" if checked else ""
        )

        for w in self.widgets:
            w.set_draw_mode(checked)

    def on_canvas_roi_created(self, rect_norm):
        # 1. Add to manager
        new_roi = ROIInfo(rect_norm)
        # Assign default color cycling
        colors = [
            QColor("red"),
            QColor("green"),
            QColor("blue"),
            QColor("yellow"),
            QColor("cyan"),
            QColor("magenta"),
        ]
        idx = len(self.roi_manager)
        new_roi.color = colors[idx % len(colors)]
        new_roi.zoom_pos = idx % 4

        self.roi_manager.append(new_roi)

        # 2. Update Table
        self.refresh_roi_table()

        # 3. Update All Canvases
        self.sync_rois()

        # 4. Turn off draw mode (optional, UX decision)
        # self.btn_add_roi_mode.setChecked(False)

    def refresh_roi_table(self):
        self.table_roi.setRowCount(0)
        for i, roi in enumerate(self.roi_manager):
            self.table_roi.insertRow(i)

            # ID
            self.table_roi.setItem(i, 0, QTableWidgetItem(str(i + 1)))

            # Color (Button to pick)
            btn_col = QPushButton("")
            btn_col.setStyleSheet(
                f"background-color: {roi.color.name()}; border: none;"
            )
            btn_col.clicked.connect(lambda _, idx=i: self.change_roi_color(idx))
            self.table_roi.setCellWidget(i, 1, btn_col)

            # Pos (Combo)
            cb_pos = NoScrollComboBox()
            cb_pos.addItems(["TL", "TR", "BL", "BR"])
            cb_pos.setCurrentIndex(roi.zoom_pos)
            cb_pos.currentIndexChanged.connect(
                lambda idx_c, row=i: self.change_roi_pos(row, idx_c)
            )
            self.table_roi.setCellWidget(i, 2, cb_pos)

            # Del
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

    # --- Logic: Display Settings ---
    def apply_windowing_all(self):
        min_h = self.spin_min_hu.value()
        max_h = self.spin_max_hu.value()
        c = self.spin_wc.value()
        w = self.spin_ww.value()
        for wd in self.widgets:
            disp = ImageUtils.apply_windowing(wd.raw_data, min_h, max_h, c, w)
            wd.update_windowing(disp)

    def pick_font_color(self):
        c = QColorDialog.getColor()
        if c.isValid():
            self.font_color = c
            self.refresh_display_style()

    def refresh_display_style(self):
        is_inside = self.radio_style_b.isChecked()
        col = getattr(self, "font_color", QColor("yellow"))
        for w in self.widgets:
            w.show_label_inside = is_inside
            w.label_color = col
            w.update()
        self.rearrange_grid()

    # --- Logic: Save ---
    def save_final_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save", "", "Images (*.png *.jpg)")
        if not path:
            return

        # Render high-res
        cols = self.spin_cols.value()
        if cols == 0:
            cols = 1
        rows = (len(self.widgets) + cols - 1) // cols

        unit_w, unit_h = 512, 512
        sx = self.spin_space_x.value()
        sy = self.spin_space_y.value()

        is_inside = self.radio_style_b.isChecked()
        header_h = 50 if not is_inside else 0

        total_w = cols * unit_w + (cols - 1) * sx
        total_h = rows * (unit_h + header_h) + (rows - 1) * sy

        img = QImage(total_w, total_h, QImage.Format.Format_RGB32)
        img.fill(Qt.GlobalColor.white)
        p = QPainter(img)

        for idx, w in enumerate(self.widgets):
            r = idx // cols
            c = idx % cols
            x = c * (unit_w + sx)
            y = r * (unit_h + header_h + sy)

            if w.display_data is not None:
                # Draw Main
                arr = w.display_data
                h_d, w_d = arr.shape[:2]
                contig = np.ascontiguousarray(arr)
                if arr.ndim == 3:
                    qi = QImage(
                        contig.data, w_d, h_d, 3 * w_d, QImage.Format.Format_RGB888
                    )
                else:
                    qi = QImage(
                        contig.data, w_d, h_d, w_d, QImage.Format.Format_Grayscale8
                    )

                scaled = qi.scaled(
                    unit_w,
                    unit_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )

                # Center in unit slot
                dx = x + (unit_w - scaled.width()) // 2
                dy = y + header_h + (unit_h - scaled.height()) // 2

                p.drawImage(dx, dy, scaled)

                # Draw ROIs
                for roi_i, roi_info in enumerate(self.roi_manager):
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.setPen(QPen(roi_info.color, 4))

                    rx = dx + roi_info.rect_norm.x() * scaled.width()
                    ry = dy + roi_info.rect_norm.y() * scaled.height()
                    rw = roi_info.rect_norm.width() * scaled.width()
                    rh = roi_info.rect_norm.height() * scaled.height()
                    p.drawRect(QRectF(rx, ry, rw, rh))

                    # Zoom Inset
                    raw_rx = int(roi_info.rect_norm.x() * w_d)
                    raw_ry = int(roi_info.rect_norm.y() * h_d)
                    raw_rw = int(roi_info.rect_norm.width() * w_d)
                    raw_rh = int(roi_info.rect_norm.height() * h_d)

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
                        if arr.ndim == 3:
                            q_z = QImage(
                                roi_c.data,
                                raw_rw,
                                raw_rh,
                                3 * raw_rw,
                                QImage.Format.Format_RGB888,
                            )
                        else:
                            q_z = QImage(
                                roi_c.data,
                                raw_rw,
                                raw_rh,
                                raw_rw,
                                QImage.Format.Format_Grayscale8,
                            )

                        # Calculate Position (Scaled)
                        zoom_w, zoom_h = unit_w // 3, unit_h // 3
                        # Same logic as widget get_zoom_rect
                        corner = roi_info.zoom_pos
                        pad = 10  # slightly larger for High-Res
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

                        # Draw Zoom Box
                        p.setPen(QPen(Qt.GlobalColor.black, 2))
                        p.setBrush(Qt.GlobalColor.black)
                        p.drawRect(QRectF(zx - 2, zy - 2, zoom_w + 4, zoom_h + 4))
                        p.drawImage(QRectF(zx, zy, zoom_w, zoom_h), q_z)
                        p.setBrush(Qt.BrushStyle.NoBrush)
                        p.setPen(QPen(roi_info.color, 4))
                        p.drawRect(QRectF(zx, zy, zoom_w, zoom_h))

                # Draw Caption
                p.setPen(QColor("black") if not is_inside else w.label_color)
                font = QFont("Arial", 28, QFont.Weight.Bold)
                p.setFont(font)
                if is_inside:
                    p.drawText(int(dx + 20), int(dy + 60), w.caption)
                else:
                    rect_t = QRectF(x, y, unit_w, header_h)
                    p.drawText(rect_t, Qt.AlignmentFlag.AlignCenter, w.caption)

        p.end()
        img.save(path)
        QMessageBox.information(self, "Success", f"Saved to {path}")

    # Fix for file populate to attach property
    def populate_file_list(self, sub_path, target_file):
        self.list_files.clear()
        for model in self.models:
            item = QListWidgetItem(self.list_files)
            item.setSizeHint(QSize(300, 50))

            # Create Widget
            w = FileSelectionWidget(model)
            w.setProperty("physical_folder", model)  # Store the physical folder name!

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


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
