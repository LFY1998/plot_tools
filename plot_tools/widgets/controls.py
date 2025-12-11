"""文件/格式选择相关自定义控件."""

from __future__ import annotations

import os

from PyQt6.QtWidgets import (
    QWidget,
    QHBoxLayout,
    QLabel,
    QCheckBox,
    QLineEdit,
    QPushButton,
    QFileDialog,
    QSizePolicy,
    QComboBox,
)
from PyQt6.QtCore import Qt


class NoScrollComboBox(QComboBox):
    """禁用滚轮切换的下拉框，避免意外改动."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, e):
        e.ignore()


class ManualFileWidget(QWidget):
    """用于手动指定 GT/Base 文件的控件."""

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
        self.combo_format.addItems(["Pixel", "µ"])
        self.combo_format.setFixedWidth(70)

        layout.addWidget(self.chk_enable)
        layout.addWidget(self.line_name)
        layout.addWidget(self.line_path)
        layout.addWidget(self.btn_browse)
        layout.addWidget(self.combo_format)

        self.full_path = None
        self.setProperty("is_manual", True)

    def set_status(self, found: bool):
        """更新状态灯颜色."""
        color = "#4CAF50" if found else "#9E9E9E"
        self.status_light.setStyleSheet(
            f"background-color: {color}; border-radius: 8px; border: 1px solid gray;"
        )

    def browse_file(self):
        """打开文件选择对话框."""
        f, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", "Images (*.png *.jpg *.tiff *.npy)"
        )
        if f:
            self.set_file_path(f)

    def set_file_path(self, path: str):
        """设置文件路径并刷新状态."""
        if path and os.path.exists(path):
            self.full_path = path
            self.line_path.setText(os.path.basename(path))
            self.chk_enable.setChecked(True)
            self.set_status(True)
        else:
            self.set_status(False)


class FileSelectionWidget(QWidget):
    """展示模型文件列表的控件."""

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
        self.combo_format.addItems(["Pixel", "µ"])
        self.combo_format.setFixedWidth(80)

        self.layout.addWidget(self.chk_show)
        self.layout.addWidget(self.line_model_name)
        self.layout.addWidget(self.combo_file)
        self.layout.addWidget(self.combo_format)

        self.setProperty("is_manual", False)

    def set_status(self, found: bool):
        """设置状态灯颜色与提示."""
        color = "#4CAF50" if found else "#F44336"
        self.status_light.setStyleSheet(
            f"background-color: {color}; border-radius: 8px; border: 1px solid gray;"
        )
        self.status_light.setToolTip(
            "File Matched" if found else "File Not Found / Name Mismatch"
        )
