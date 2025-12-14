"""Image display panel widget."""

from __future__ import annotations

import math
import numpy as np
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
from PyQt6.QtWidgets import QWidget, QSizePolicy

from plot_tools.models.roi import ROIInfo
from plot_tools.utils.math_utils import MathUtils


class DraggableImagePanel(QWidget):
    """Interactive image panel that supports ROI and arrow drawing."""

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
        self.is_ground_truth = False
        self._colorbar_pixmap = None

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
                if is_diff and self.is_ground_truth:
                    self.render_heatmap_placeholder(painter, dest_rect, scale_factor)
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
                    continue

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

    def render_heatmap_placeholder(self, painter, rect, scale_factor):
        """Render legend placeholder for GT residual maps."""
        painter.save()
        painter.fillRect(rect, QColor(15, 15, 15, 230))
        painter.setPen(Qt.GlobalColor.white)
        title_font = QFont("Arial", int(14 * scale_factor), QFont.Weight.Bold)
        painter.setFont(title_font)
        painter.drawText(
            rect.adjusted(0, 5 * scale_factor, 0, 0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            "[residual map]",
        )

        bar_pixmap = self.get_colorbar_pixmap()
        bar_margin_x = rect.width() * 0.12
        bar_width = rect.width() - 2 * bar_margin_x
        bar_height = min(
            max(14 * scale_factor, rect.height() * 0.25), rect.height() * 0.45
        )
        bar_x = rect.x() + bar_margin_x
        bar_y = rect.y() + rect.height() * 0.45
        target_rect = QRectF(bar_x, bar_y, bar_width, bar_height)
        painter.drawPixmap(target_rect, bar_pixmap, QRectF(bar_pixmap.rect()))

        label_font = QFont("Arial", int(11 * scale_factor))
        painter.setFont(label_font)
        min_val = "0"
        max_norm = (
            f"{self.heatmap_norm_value:.3g}"
            if self.heatmap_norm_value and self.heatmap_norm_value > 0
            else "1.0"
        )
        label_rect = QRectF(
            bar_x,
            bar_y + bar_height + 5 * scale_factor,
            bar_width,
            18 * scale_factor,
        )
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            min_val,
        )
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            max_norm,
        )
        painter.restore()

    def get_colorbar_pixmap(self):
        """Prepare a cached Jet colorbar pixmap."""
        if self._colorbar_pixmap is None:
            gradient = np.linspace(0, 1, 256, dtype=np.float32)
            gradient = np.tile(gradient, (10, 1))
            colorbar = MathUtils.apply_colormap_jet(gradient)
            colorbar_contig = np.ascontiguousarray(colorbar)
            qimg = QImage(
                colorbar_contig.data,
                colorbar.shape[1],
                colorbar.shape[0],
                colorbar.shape[1] * 3,
                QImage.Format.Format_RGB888,
            )
            self._colorbar_pixmap = QPixmap.fromImage(qimg)
        return self._colorbar_pixmap
