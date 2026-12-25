"""The sheets to print for the rig, as an A4 PDF with real-world sizes.

A PDF page has a physical size, unlike a PNG, so "print at 100 %" (or "actual size")
gives exactly these millimetres. Each page has a 100 mm bar to check with a ruler,
because printers like to shrink pages to fit.
"""
from __future__ import annotations

from typing import List

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .calibrate import board_image, board_size_mm
from .rig import TableSpec, aruco_dictionary

K = 10                                     # pixels per millimetre (254 dpi)
A4 = (297, 210)                            # landscape


def _page(title: str):
    img = Image.new("L", (A4[0] * K, A4[1] * K), 255)
    d = ImageDraw.Draw(img)
    d.text((15 * K, 8 * K), title, fill=0, font=_font(4.5))
    x, y = 15 * K, 200 * K                 # the bar to measure
    d.line([(x, y), (x + 100 * K, y)], fill=0, width=3)
    for q in (0, 100):
        d.line([(x + q * K, y - 2 * K), (x + q * K, y + 2 * K)], fill=0, width=3)
    d.text((x + 104 * K, y - 2 * K), "This bar must be exactly 100 mm long. If not, print again at 100 % / actual size.",
           fill=0, font=_font(3.5))
    return img, d


def _font(mm: float):
    return ImageFont.load_default(size=int(mm * K))


def _markers(ids, size_mm: float, per_row: int, title: str, label) -> Image.Image:
    img, d = _page(title)
    step = (A4[0] - 30) / per_row
    for i, mid in enumerate(ids):
        cx, cy = 15 + step * (i % per_row + 0.5), 52 + (i // per_row) * (size_mm + 30)
        m = cv2.aruco.generateImageMarker(aruco_dictionary(), int(mid), int(size_mm * K))
        img.paste(Image.fromarray(m), (int((cx - size_mm / 2) * K), int((cy - size_mm / 2) * K)))
        cut = size_mm / 2 + 6              # the white border is part of the marker: it is found by its black edge
        # the label is above the white border but inside the cutting line, so it stays on the marker
        d.rectangle([(int((cx - cut) * K), int((cy - cut - 7) * K)), (int((cx + cut) * K), int((cy + cut) * K))],
                    outline=190, width=2)
        d.text((int((cx - cut + 1.5) * K), int((cy - cut - 5.5) * K)), f"^ up    {label(mid)}", fill=0, font=_font(3.2))
    return img


def pages(spec: TableSpec, robots: int = 0) -> List[Image.Image]:
    """The calibration board, the four corner markers and, if asked for, robot markers."""
    w, h = board_size_mm()
    first, _ = _page("Calibration board: glue or tape it flat onto something stiff")
    first.paste(Image.fromarray(board_image(K)), (int((A4[0] - w) / 2 * K), 25 * K))
    where = dict(zip(spec.corner_ids, ("top left", "top right", "bottom right", "bottom left")))
    second = _markers(spec.corner_ids, spec.corner_marker_mm, 4, "Table corner markers: cut along the grey lines",
                      lambda m: f"{m}: {where[m]}")
    d = ImageDraw.Draw(second)
    (x0, y0), (x1, _), (_, y1) = (spec.corner_centres()[spec.corner_ids[i]] for i in (0, 1, 2))
    lines = ["Tape them flat, all four the same way up, seen as in the camera picture:",
             f"- centre to centre: {x1 - x0:.0f} mm across, {y1 - y0:.0f} mm down",
             f"- check both diagonals: {np.hypot(x1 - x0, y1 - y0):.0f} mm",
             f"The {spec.cols} x {spec.rows} grid of {spec.cell_mm:.0f} mm cells lies between them "
             f"({spec.width_mm:.0f} x {spec.height_mm:.0f} mm). Boxes go there."]
    for i, line in enumerate(lines):
        d.text((25 * K, (100 + 9 * i) * K), line, fill=0, font=_font(4.5))
    out = [first, second]
    ids = list(spec.robot_ids[:robots])
    for i in range(0, len(ids), 10):
        out.append(_markers(ids[i:i + 10], spec.robot_marker_mm, 5, "Robot markers (only for real robots)", lambda m: f"robot {m}"))
    return out


def save_pdf(path, spec: TableSpec, robots: int = 0) -> int:
    p = pages(spec, robots)
    p[0].save(path, "PDF", save_all=True, append_images=p[1:], resolution=K * 25.4)
    return len(p)
