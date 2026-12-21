"""Load a floor plan from an image: dark pixels are walls.

The image is stretched over the grid; a cell is a wall when at least `min_share`
of it is dark. Images are checked for size before they are decoded, so an
oversized (or decompression-bomb) file is refused without using the memory.
"""
from __future__ import annotations

from pathlib import Path
from typing import Set, Tuple

import numpy as np
from PIL import Image

MAX_PIXELS = 25_000_000                       # 5000 × 5000 is plenty for a floor plan

Cell = Tuple[int, int]


def load_floorplan(path, cols: int, rows: int, dark: int = 128, min_share: float = 0.25) -> Set[Cell]:
    path = Path(path)
    with Image.open(path) as im:              # lazy: only the header is read here
        w, h = im.size
        if w * h > MAX_PIXELS:
            raise ValueError(f"{path.name} is {w}×{h} px; floor plans are limited to {MAX_PIXELS:,} pixels")
        gray = np.asarray(im.convert("L"), np.float32)
    walls = (gray < dark).astype(np.float32)
    # share of dark pixels per cell (area average over each cell's pixel block)
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    out = set()
    for r in range(rows):
        for c in range(cols):
            block = walls[ys[r]:max(ys[r + 1], ys[r] + 1), xs[c]:max(xs[c + 1], xs[c] + 1)]
            if block.size and block.mean() >= min_share:
                out.add((c, r))
    return out
