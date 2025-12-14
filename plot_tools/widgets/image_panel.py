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
    QFontMetrics,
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
        """Calculate how many extra rows are needed below the main image."""
        valid_rois = self.roi_items[:2]
        if not valid_rois:
            return 0

        # Corner Mode Logic (Including Hybrid)
        if self.view_mode == "Corner":
            # Hybrid Mode: Only trigger if Heatmap is ON and exactly 2 ROIs
            if self.show_heatmap and len(valid_rois) == 2:
                return 1  # One row for the Diffs
            return 0  # Otherwise standard Corner mode (no extra rows)

        # Bottom Mode Logic
        if self.view_mode == "Bottom":
            if self.show_heatmap:
                # 1 ROI: 1 row (Zoom Left, Diff Right)
                # 2 ROIs: 2 rows (Row 1 Zooms, Row 2 Diffs)
                return 2 if len(valid_rois) == 2 else 1
            else:
                # 1 or 2 ROIs: 1 row (Zooms)
                return 1

        return 0

    def get_virtual_aspect(self):
        if self.display_data is None:
            return 1.0
        h, w = self.display_data.shape[:2]
        if h == 0:
            return 1.0

        extra_rows = self.get_extra_rows()
        # Assume extra rows are roughly half the height of main image each (Bottom mode convention)
        total_h_ratio = 1.0 + (extra_rows * 0.5)
        return w / (h * total_h_ratio)

    def sizeHint(self):
        base_w = 300
        aspect = self.get_virtual_aspect()
        if aspect <= 0:
            aspect = 1.0
        target_h = base_w / aspect
        return QSize(int(base_w), int(target_h + 30))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        aspect = self.get_virtual_aspect()
        if aspect <= 0:
            aspect = 1.0
        image_h = width / aspect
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

    # --- Core Rendering ---
    def render_content(
        self, painter, target_rect, scale_factor=1.0, is_transparent=False
    ):
        # 1. Background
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

        # Layout Main Image
        avail_w = target_rect.width()
        avail_h = target_rect.height() - top_margin

        if avail_w / avail_h > virtual_aspect:
            draw_h = avail_h
            draw_w = draw_h * virtual_aspect
        else:
            draw_w = avail_w
            draw_h = draw_w / virtual_aspect

        x_offset = target_rect.x() + (avail_w - draw_w) / 2
        y_offset = target_rect.y() + top_margin + (avail_h - draw_h) / 2

        scale_img_factor = draw_w / w
        main_img_h = h * scale_img_factor

        self.image_display_rect = QRectF(x_offset, y_offset, draw_w, main_img_h)

        # Draw Main Image
        scaled_main_pix = QPixmap.fromImage(qimg_main).scaled(
            QSize(int(draw_w), int(main_img_h)),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap(int(x_offset), int(y_offset), scaled_main_pix)

        # --- ROI & Sub-view Layout Logic ---
        valid_rois = self.roi_items[:2]
        layout_items = (
            []
        )  # List of dicts with keys: rect, is_diff, roi_idx, type ('corner', 'bottom_zoom', 'bottom_diff')

        # 1. Main Image ROI Rects (Overlay)
        for idx, r_info in enumerate(valid_rois):
            r_norm = r_info.rect_norm
            rx = x_offset + r_norm.x() * draw_w
            ry = y_offset + r_norm.y() * main_img_h
            rw = r_norm.width() * draw_w
            rh = r_norm.height() * main_img_h

            pen_box = QPen(r_info.color, 2 * scale_factor)
            painter.setPen(pen_box)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(rx, ry, rw, rh))

        # 2. Plan Layout Areas

        # Define Gaps & Sizing
        # gap_w: Space between left and right bottom cells
        # gap_h: Space between main image and bottom cells
        gap_w = 10 * scale_factor
        gap_h = 10 * scale_factor

        # Bottom Cell Dimensions (Split mode)
        # Width: (Total Width - Gap) / 2
        # Height: (Half Main Image Height) - gap_h
        # Note: We subtract gap_h from height to keep total height aligned with "1.5x" logic while adding top gap.
        cell_w_split = (draw_w - gap_w) / 2
        cell_h_split = (main_img_h / 2) - gap_h

        # A. Zoom Views
        for idx, r_info in enumerate(valid_rois):
            if self.view_mode == "Corner":
                # Corner Insets (Overlay) - No extra gaps needed
                inset_pos, inset_size = self.get_zoom_rect(
                    int(draw_w), int(main_img_h), r_info
                )
                r = QRectF(
                    x_offset + inset_pos.x(),
                    y_offset + inset_pos.y(),
                    inset_size.width(),
                    inset_size.height(),
                )
                layout_items.append({"rect": r, "roi_idx": idx, "type": "corner_zoom"})

            elif self.view_mode == "Bottom":
                # Bottom Row 1 (Zooms)
                by = y_offset + main_img_h + gap_h
                if idx == 0:
                    bx = x_offset  # Stick Left
                else:
                    bx = x_offset + draw_w - cell_w_split  # Stick Right

                r = QRectF(bx, by, cell_w_split, cell_h_split)
                layout_items.append({"rect": r, "roi_idx": idx, "type": "bottom_zoom"})

        # B. Diff Views
        if self.show_heatmap:
            if len(valid_rois) == 1:
                # 1 ROI: Only show in Bottom mode
                if self.view_mode == "Bottom":
                    # Row 1, Right Slot
                    by = y_offset + main_img_h + gap_h
                    bx = x_offset + draw_w - cell_w_split  # Stick Right
                    r = QRectF(bx, by, cell_w_split, cell_h_split)
                    layout_items.append(
                        {"rect": r, "roi_idx": 0, "type": "bottom_diff"}
                    )

            elif len(valid_rois) == 2:
                # 2 ROIs: Show in both modes

                # Base Y Calculation
                # Corner: Row 1 (Index 0)
                # Bottom: Row 2 (Index 1) -> y + main_h + gap + cell_h + gap
                # Wait, if we shrink cell_h, we should add gap again for 2nd row?
                # Let's align row 2:
                # Row 1 Top: Y + H + gap
                # Row 1 Bottom: Y + H + gap + cell_h
                # Row 2 Top: Row 1 Bottom + gap = Y + H + 2*gap + cell_h

                if self.view_mode == "Corner":
                    base_y = y_offset + main_img_h + gap_h
                else:
                    # Bottom Mode
                    base_y = y_offset + main_img_h + gap_h + cell_h_split + gap_h

                if self.is_ground_truth:
                    # GT Merge: Combined area, Full Width
                    # Height matches split height for consistency
                    r = QRectF(x_offset, base_y, draw_w, cell_h_split)
                    layout_items.append(
                        {"rect": r, "roi_idx": -1, "type": "bottom_diff_merged"}
                    )
                else:
                    # Normal Split
                    for idx in range(2):
                        if idx == 0:
                            bx = x_offset
                        else:
                            bx = x_offset + draw_w - cell_w_split

                        r = QRectF(bx, base_y, cell_w_split, cell_h_split)
                        layout_items.append(
                            {"rect": r, "roi_idx": idx, "type": "bottom_diff"}
                        )

        # 3. Draw Layout Items
        if not hasattr(self, "zoom_rects_cache"):
            self.zoom_rects_cache = {}
        current_zoom_cache = {}

        def get_roi_slice_helper(roi_idx, is_diff):
            # Helper to get image slice
            if roi_idx < 0 or roi_idx >= len(self.roi_items):
                return None
            r_info = self.roi_items[roi_idx]
            r_norm = r_info.rect_norm

            source = self.raw_data if is_diff else self.display_data

            if source is None or source.ndim < 2:
                return None

            raw_rx, raw_ry = int(r_norm.x() * w), int(r_norm.y() * h)
            raw_rw, raw_rh = int(r_norm.width() * w), int(r_norm.height() * h)
            if raw_rw <= 0 or raw_rh <= 0:
                return None

            if source.ndim == 3:
                return source[raw_ry : raw_ry + raw_rh, raw_rx : raw_rx + raw_rw, :]
            else:
                return source[raw_ry : raw_ry + raw_rh, raw_rx : raw_rx + raw_rw]

        for item in layout_items:
            # Outer rect (Border position)
            border_rect = item["rect"]
            roi_idx = item["roi_idx"]
            itype = item["type"]

            # Update cache for interaction if it's a zoom view
            if "zoom" in itype and roi_idx >= 0:
                current_zoom_cache[roi_idx] = border_rect

            # Determine Visual Style & Inner Image Rect
            if itype == "corner_zoom":
                # Corner Zoom: Overlay style, image fills rect, solid border
                image_rect = border_rect
                draw_border_style = "solid"
                border_width = 2 * scale_factor
                border_col = (
                    self.roi_items[roi_idx].color
                    if roi_idx >= 0
                    else Qt.GlobalColor.black
                )

            else:
                # Bottom/Diff: Separate cell style, dashed border, padding for image
                draw_border_style = "dashed"
                border_width = 2 * scale_factor  # Thicker border as requested

                # Color logic
                if roi_idx >= 0:
                    border_col = self.roi_items[roi_idx].color
                else:
                    # Merged or Fallback
                    border_col = Qt.GlobalColor.gray

                # Shrink image inside the border "大一圈" -> Padding
                pad = 3 * scale_factor
                image_rect = border_rect.adjusted(pad, pad, -pad, -pad)

            # Draw Border & Background
            painter.setBrush(
                QColor(0, 0, 0) if itype != "corner_zoom" else Qt.BrushStyle.NoBrush
            )

            if draw_border_style == "dashed":
                pen = QPen(border_col, border_width, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(border_rect)  # Draw border on outer rect
            else:
                # Corner zoom solid border
                painter.setPen(QPen(border_col, border_width))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(border_rect)

            # Draw Content (in image_rect)
            if itype == "bottom_diff_merged":
                # Merged GT Placeholder
                self.render_heatmap_placeholder(
                    painter, image_rect, scale_factor, is_transparent
                )

            elif "diff" in itype and self.is_ground_truth:
                # Single GT Placeholder
                self.render_heatmap_placeholder(
                    painter, image_rect, scale_factor, is_transparent
                )

            else:
                # Image Content (Zoom or Diff Heatmap)
                is_diff = "diff" in itype

                # Get Slice
                roi_slice = get_roi_slice_helper(
                    roi_idx, is_diff=False
                )  # Get display/raw slice base
                if roi_slice is None:
                    continue

                img_to_draw = None

                if is_diff:
                    # Calc Diff
                    r_norm = self.roi_items[roi_idx].rect_norm
                    raw_slice = get_roi_slice_helper(
                        roi_idx, is_diff=True
                    )  # use raw data

                    # Need GT slice
                    gt_slice = None
                    if self.gt_data is not None:
                        # Manual slicing for GT
                        grx, gry = int(r_norm.x() * w), int(r_norm.y() * h)
                        grw, grh = int(r_norm.width() * w), int(r_norm.height() * h)
                        if self.gt_data.ndim == 3:
                            gt_slice = self.gt_data[gry : gry + grh, grx : grx + grw, :]
                        else:
                            gt_slice = self.gt_data[gry : gry + grh, grx : grx + grw]

                    if (
                        raw_slice is not None
                        and gt_slice is not None
                        and raw_slice.shape == gt_slice.shape
                    ):
                        try:
                            r_f = raw_slice.astype(np.float32)
                            g_f = gt_slice.astype(np.float32)
                            if r_f.ndim == 3:
                                r_f = np.mean(r_f, axis=2)
                            if g_f.ndim == 3:
                                g_f = np.mean(g_f, axis=2)
                            diff = np.abs(r_f - g_f)

                            norm_val = (
                                self.heatmap_norm_value
                                if (
                                    self.heatmap_norm_value
                                    and self.heatmap_norm_value > 0
                                )
                                else np.max(diff)
                            )
                            if norm_val < 1e-6:
                                norm_val = 1.0
                            diff_norm = np.clip(diff / norm_val, 0, 1)

                            diff_rgb = MathUtils.apply_colormap_jet(diff_norm)
                            h_d, w_d = diff_rgb.shape[:2]
                            d_contig = np.ascontiguousarray(diff_rgb)
                            img_to_draw = QImage(
                                d_contig.data,
                                w_d,
                                h_d,
                                3 * w_d,
                                QImage.Format.Format_RGB888,
                            )
                        except Exception:
                            pass
                else:
                    # Zoom
                    roi_contig = np.ascontiguousarray(roi_slice)
                    if roi_slice.ndim == 3:
                        img_to_draw = QImage(
                            roi_contig.data,
                            roi_slice.shape[1],
                            roi_slice.shape[0],
                            3 * roi_slice.shape[1],
                            QImage.Format.Format_RGB888,
                        )
                    else:
                        img_to_draw = QImage(
                            roi_contig.data,
                            roi_slice.shape[1],
                            roi_slice.shape[0],
                            roi_slice.shape[1],
                            QImage.Format.Format_Grayscale8,
                        )

                if img_to_draw:
                    painter.drawPixmap(
                        int(image_rect.x()),
                        int(image_rect.y()),
                        QPixmap.fromImage(img_to_draw).scaled(
                            image_rect.size().toSize(),
                            Qt.AspectRatioMode.IgnoreAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        ),
                    )

                # Draw Arrow on top if needed
                if (
                    roi_idx >= 0
                    and self.roi_items[roi_idx].arrow_start
                    and self.roi_items[roi_idx].arrow_end
                ):
                    self.draw_arrow(
                        painter,
                        image_rect,
                        self.roi_items[roi_idx].arrow_start,
                        self.roi_items[roi_idx].arrow_end,
                        self.roi_items[roi_idx].arrow_color,
                        scale_factor,
                    )

                # Draw selection box if arrow editing
                if self.target_arrow_roi_index == roi_idx:
                    painter.setPen(
                        QPen(
                            Qt.GlobalColor.white, 2 * scale_factor, Qt.PenStyle.DashLine
                        )
                    )
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(image_rect.adjusted(2, 2, -2, -2))

        self.zoom_rects_cache = current_zoom_cache

        # 4. Label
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
        self.render_content(painter, QRectF(self.rect()), scale_factor=1.0)

        # Interactive overlay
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

    def render_heatmap_placeholder(self, painter, rect, scale_factor, is_transparent):
        """Render legend placeholder for GT residual maps."""
        painter.save()

        # 1. Background
        if not is_transparent:
            painter.fillRect(rect, Qt.GlobalColor.white)
        else:
            painter.fillRect(rect, Qt.GlobalColor.transparent)

        # 2. Border
        # Note: Border is drawn by the caller (render_content) to match styles.
        # But we ensure internal content doesn't overlap.

        # 3. Layout Calculation
        # Margins inside the box
        margin_x = rect.width() * 0.05
        margin_y = rect.height() * 0.05
        content_rect = rect.adjusted(margin_x, margin_y, -margin_x, -margin_y)

        if (
            content_rect.height() < 10 * scale_factor
            or content_rect.width() < 10 * scale_factor
        ):
            painter.restore()
            return

        # Fonts with dynamic sizing
        gap = 5 * scale_factor

        max_h = content_rect.height()
        base_title_h = min(14 * scale_factor, max_h * 0.25)
        base_label_h = min(12 * scale_factor, max_h * 0.2)

        def get_fitting_font(text, base_size, is_bold=False):
            size = int(base_size)
            while size > 4:
                font = QFont(
                    "Arial", size, QFont.Weight.Bold if is_bold else QFont.Weight.Normal
                )
                fm = QFontMetrics(font)
                w = fm.horizontalAdvance(text)
                if w < content_rect.width():
                    return font, size, fm.height()
                size -= 1
            return (
                QFont(
                    "Arial", 4, QFont.Weight.Bold if is_bold else QFont.Weight.Normal
                ),
                4,
                QFontMetrics(QFont("Arial", 4)).height(),
            )

        title_text = "residual map"
        title_font, title_size, h_title = get_fitting_font(
            title_text, base_title_h, is_bold=True
        )

        max_val_str = (
            f"{self.heatmap_norm_value:.3g}" if self.heatmap_norm_value else "1.0"
        )
        label_font, label_size, h_label = get_fitting_font(
            max_val_str, base_label_h, is_bold=False
        )

        # Determine Bar Height
        needed_fixed = h_title + h_label + 2 * gap
        available_bar = content_rect.height() - needed_fixed

        if available_bar < 5 * scale_factor:
            available_bar = 5 * scale_factor

        # Updated bar height logic
        bar_h = min(available_bar, max(15 * scale_factor, rect.height() * 0.15))

        total_block_h = h_title + gap + bar_h + gap + h_label
        y_start = content_rect.y() + (content_rect.height() - total_block_h) / 2

        # Draw Title
        painter.setPen(Qt.GlobalColor.black)
        painter.setFont(title_font)
        r_title = QRectF(content_rect.x(), y_start, content_rect.width(), h_title)
        painter.drawText(
            r_title,
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            title_text,
        )

        # Draw Bar
        y_bar = y_start + h_title + gap
        r_bar = QRectF(content_rect.x(), y_bar, content_rect.width(), bar_h)
        bar_pixmap = self.get_colorbar_pixmap()
        painter.drawPixmap(r_bar, bar_pixmap, QRectF(bar_pixmap.rect()))

        # Draw Labels
        y_label = y_bar + bar_h + gap
        r_label = QRectF(content_rect.x(), y_label, content_rect.width(), h_label)

        min_val = "0"

        painter.setFont(label_font)
        painter.drawText(
            r_label, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, min_val
        )
        painter.drawText(
            r_label,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            max_val_str,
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
