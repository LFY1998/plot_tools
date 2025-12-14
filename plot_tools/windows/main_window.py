"""Main application window for the plotting tool."""

from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path
import numpy as np
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QHeaderView,
)

from plot_tools.models.roi import ROIInfo
from plot_tools.utils.image_utils import ImageUtils
from plot_tools.widgets.controls import FileSelectionWidget, ManualFileWidget, NoScrollComboBox
from plot_tools.widgets.image_panel import DraggableImagePanel


class MainWindow(QMainWindow):
    """Main window that wires all widgets and business logic."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("SCI Plot Tool")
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
        """Build all UI widgets and layouts."""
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
        self.spin_space_y.setValue(5)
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
        """Open folder dialog and scan model directories."""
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
        """Pick a template image and infer its relative sub path."""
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
        """Recreate all model file selectors.

        Args:
            target_file: Preferred filename to auto select.
        """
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
        """Refresh the combo options for a single model widget.

        Args:
            widget: FileSelectionWidget to update.
            target_to_select: Filename to preselect when available.
        """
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
        """Handle manual edits to the sample sub directory path."""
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
        """Update status indicators according to current selections."""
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
        """Load selected images, reset ROI state and recreate panels."""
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
                panel.is_ground_truth = list_widget_ref is self.widget_gt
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
        """Estimate sensible grid size according to widget count."""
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
        """Place widgets into the grid layout per row/column settings."""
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
        """Enable or disable swap-by-drag mode.

        Args:
            checked: Whether swap mode is active.
        """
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
        """Swap two canvas widgets and their list entries.

        Args:
            src_idx: Source widget index.
            target_idx: Destination widget index.
        """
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
        """Enable or disable ROI drawing mode.

        Args:
            checked: Whether drawing mode is active.
        """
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
        """React to drawing cancel events emitted by child panels."""
        pass

    def on_canvas_roi_created(self, rect_norm):
        """Append a ROI entry created from the canvas.

        Args:
            rect_norm: Normalized ROI rectangle.
        """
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
        """Start arrow drawing mode for the given ROI.

        Args:
            roi_index: Index of the ROI to edit.
        """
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
        """Quit arrow drawing mode on all panels."""
        self.current_arrow_editing_roi_index = -1
        for w in self.widgets:
            w.set_arrow_edit_mode(-1)

    def on_arrow_drawn(self, roi_index, start_norm, end_norm):
        """Persist an arrow drawn on a zoomed ROI.

        Args:
            roi_index: ROI index.
            start_norm: Normalized arrow start coordinate.
            end_norm: Normalized arrow end coordinate.
        """
        if 0 <= roi_index < len(self.roi_manager):
            self.roi_manager[roi_index].arrow_start = start_norm
            self.roi_manager[roi_index].arrow_end = end_norm
            self.sync_rois()
            self.stop_arrow_editing()
            self.refresh_roi_table()

    def refresh_roi_table(self):
        """Rebuild the ROI management table."""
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
        """Change the outline color for a ROI.

        Args:
            idx: ROI index.
        """
        c = QColorDialog.getColor(self.roi_manager[idx].color)
        if c.isValid():
            self.roi_manager[idx].color = c
            self.refresh_roi_table()
            self.sync_rois()

    def change_arrow_color(self, idx):
        """Change the arrow color for a ROI zoom view.

        Args:
            idx: ROI index.
        """
        c = QColorDialog.getColor(self.roi_manager[idx].arrow_color)
        if c.isValid():
            self.roi_manager[idx].arrow_color = c
            self.refresh_roi_table()
            self.sync_rois()

    def change_roi_pos(self, row, pos_idx):
        """Adjust the zoom placement corner for a ROI.

        Args:
            row: ROI index.
            pos_idx: Selected corner index.
        """
        self.roi_manager[row].zoom_pos = pos_idx
        self.sync_rois()

    def clear_arrow(self, idx):
        """Remove arrow annotations from a ROI.

        Args:
            idx: ROI index.
        """
        self.roi_manager[idx].arrow_start = None
        self.roi_manager[idx].arrow_end = None
        self.refresh_roi_table()
        self.sync_rois()

    def delete_roi(self, idx):
        """Delete the specified ROI entry.

        Args:
            idx: ROI index.
        """
        self.roi_manager.pop(idx)
        self.refresh_roi_table()
        self.sync_rois()

    def sync_rois(self):
        """Push the ROI list to every canvas panel."""
        for w in self.widgets:
            w.set_roi_list(self.roi_manager)

    def apply_windowing_all(self):
        """Apply current window/level to every panel."""
        min_h, max_h = self.spin_min_hu.value(), self.spin_max_hu.value()
        c, w_val = self.spin_wc.value(), self.spin_ww.value()
        for wd in self.widgets:
            disp = ImageUtils.apply_windowing(wd.raw_data, min_h, max_h, c, w_val)
            wd.update_windowing(disp)

    def pick_font_color(self):
        """Open a color dialog to pick label text color."""
        c = QColorDialog.getColor()
        if c.isValid():
            self.font_color = c
            self.refresh_display_style()

    def refresh_display_style(self):
        """Update panel appearance according to current mode toggles."""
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
        """Export a WYSIWYG PNG canvas along with JSON metadata."""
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
