"""Record the README demo GIF with the same renderer the app uses.

Run from v2-cbs-robot/ (needs ffmpeg on PATH):
    python scripts/record_demo.py ../docs/cbs-demo.gif
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cbs_sim.api import SimulatorAPI
from cbs_sim.render import draw_scene

SEED, AGENTS, SUBSTEPS, FPS, HOLD = 11, 6, 4, 12, 14


def main(out: str) -> None:
    random.seed(SEED)
    api = SimulatorAPI()
    api.request("POST", "/agents/shuffle", {"count": AGENTS})
    api.request("POST", "/plan")
    if not api.solution:
        sys.exit("no plan for this seed")
    m = api.metrics
    makespan = max(len(p) for p in api.solution.values()) - 1

    with tempfile.TemporaryDirectory() as tmp:
        times = [t + s / SUBSTEPS for t in range(makespan) for s in range(SUBSTEPS)] + [makespan] * HOLD
        for i, t in enumerate(times):
            api.tick = int(t)
            fig = draw_scene(api, t=t, dpi=80)
            fig.savefig(f"{tmp}/f{i:04d}.png", facecolor="white")
            plt.close(fig)
        subprocess.run([
            "ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", f"{tmp}/f%04d.png",
            "-vf", "scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];"
                   "[b][p]paletteuse=dither=bayer:bayer_scale=5",
            out,
        ], check=True)
    print(f"wrote {out}: {AGENTS} agents, {m.conflicts_resolved} conflicts resolved, makespan {m.makespan}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cbs-demo.gif")
