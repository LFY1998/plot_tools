"""应用入口."""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from plot_tools.windows.main_window import MainWindow


def main():
    """启动 Qt 应用并展示主窗口."""
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
