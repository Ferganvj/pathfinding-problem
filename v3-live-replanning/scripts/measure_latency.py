"""Measure the camera's glass-to-glass latency (live/latency.py).

    python scripts/measure_latency.py --device 0 --seconds 20

Point the camera at the window so the big patch fills most of the view. The
patch flips between black and white at random intervals; the result is the time
from each flip to the camera showing it, including the monitor's own delay.
Untested so far: no camera has been connected yet.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args(argv)

    import cv2
    import pygame

    from live.latency import flash_latencies, summary
    from sources.camera import CameraSource

    cam = CameraSource(args.device).start()
    pygame.init()
    screen = pygame.display.set_mode((900, 700))
    pygame.display.set_caption("Latency: point the camera at this window")
    font = pygame.font.SysFont("DejaVu Sans", 16)
    flips, samples = [], []
    level, next_flip = 0, time.monotonic() + 1.0
    seq = 0
    t_end = time.monotonic() + args.seconds
    try:
        while time.monotonic() < t_end:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    t_end = 0
            now = time.monotonic()
            flipped = now >= next_flip
            if flipped:
                level = 1 - level
                next_flip = now + random.uniform(0.4, 0.9)
            screen.fill((128, 128, 128))
            pygame.draw.rect(screen, (255, 255, 255) if level else (0, 0, 0), (100, 60, 700, 560))
            screen.blit(font.render(f"{int(t_end - now)} s left · Esc to stop", True, (20, 20, 20)), (100, 20))
            pygame.display.flip()
            if flipped:
                flips.append((time.monotonic(), level))
            f = cam.latest(after=seq)
            if f is not None:
                seq = f.seq
                h, w = f.image.shape[:2]
                centre = cv2.cvtColor(f.image[h // 4:3 * h // 4, w // 4:3 * w // 4], cv2.COLOR_BGR2GRAY)
                samples.append((f.t, float(centre.mean())))
            time.sleep(0.002)
    finally:
        cam.stop()
        pygame.quit()
    print(summary(flash_latencies(flips, samples)))


if __name__ == "__main__":
    main()
