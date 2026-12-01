"""
detector_cabina.py — Etapa 1 de BASUR-IA (OpenCV, ~2 ms)
Detecta si la cabina/mesa esta vacia, tiene 1 objeto (devolviendo un auto-recorte
centrado con margen) o tiene 2+ objetos separados a la vez.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ResultadoCabina:
    estado: str  # "SIN_CALIBRAR", "VACIO", "UN_OBJETO", "MULTIPLES"
    num_objetos: int
    boxes: list[tuple[int, int, int, int]]  # (x, y, w, h) dentro del ROI
    crop: np.ndarray  # Imagen recortada lista para pasar a YOLO11s-cls


class DetectorCabina:
    def __init__(self, min_area_ratio: float = 0.015, diff_thresh: int = 26):
        self.bg_lab: np.ndarray | None = None
        self.min_area_ratio = min_area_ratio
        self.diff_thresh = diff_thresh

    def calibrar(self, roi_bgr: np.ndarray) -> None:
        blur = cv2.GaussianBlur(roi_bgr, (9, 9), 0)
        self.bg_lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    def reset(self) -> None:
        self.bg_lab = None

    def analizar(self, roi_bgr: np.ndarray) -> ResultadoCabina:
        h, w = roi_bgr.shape[:2]
        if self.bg_lab is None or self.bg_lab.shape[:2] != (h, w):
            return ResultadoCabina(estado="SIN_CALIBRAR", num_objetos=1, boxes=[], crop=roi_bgr)

        blur = cv2.GaussianBlur(roi_bgr, (9, 9), 0)
        cur_lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Diferencia perceptual en LAB (mas resistente a sombras ligeras que solo gris)
        diff = np.sqrt(np.sum((cur_lab - self.bg_lab) ** 2, axis=2))
        mask = (diff > self.diff_thresh).astype(np.uint8) * 255

        # Limpiar ruido y unir partes cercanas del mismo objeto
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = h * w * self.min_area_ratio

        boxes = []
        for c in contours:
            area = cv2.contourArea(c)
            if area >= min_area:
                x, y, bw, bh = cv2.boundingRect(c)
                # Ignorar tiras finas pegadas al borde por cambio de luz
                if bw >= 22 and bh >= 22:
                    boxes.append((x, y, bw, bh))

        # Ordenar por area descendente
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)

        if len(boxes) == 0:
            return ResultadoCabina(estado="VACIO", num_objetos=0, boxes=[], crop=roi_bgr)

        if len(boxes) >= 2:
            # Verificar si el segundo contorno es realmente significativo (no una sombra chica)
            area1 = boxes[0][2] * boxes[0][3]
            area2 = boxes[1][2] * boxes[1][3]
            if area2 >= max(min_area * 1.4, area1 * 0.15):
                return ResultadoCabina(estado="MULTIPLES", num_objetos=len(boxes), boxes=boxes[:4], crop=roi_bgr)

        # Un solo objeto -> generar recorte cuadrado centrado con 22% de margen
        x, y, bw, bh = boxes[0]
        cx = x + bw // 2
        cy = y + bh // 2
        side = int(max(bw, bh) * 1.35)
        side = max(side, int(min(h, w) * 0.35))  # Evitar recortes minusculos
        side = min(side, min(h, w))

        x1 = max(0, min(w - side, cx - side // 2))
        y1 = max(0, min(h - side, cy - side // 2))
        crop = roi_bgr[y1 : y1 + side, x1 : x1 + side]

        return ResultadoCabina(
            estado="UN_OBJETO",
            num_objetos=1,
            boxes=[(x, y, bw, bh)],
            crop=crop if crop.size > 0 else roi_bgr,
        )
