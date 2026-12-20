"""Download a few standard MAPF benchmark maps from movingai.com.

Maps and scenarios come from the MovingAI MAPF benchmark (Stern et al., 2019,
"Multi-Agent Pathfinding: Definitions, Variants, and Benchmarks", SoCS).
They are not stored in this repository: this script downloads them into
data/movingai/ (ignored by git) and checks each download against a pinned
SHA-256, so a changed or tampered file is refused.

Usage (from v3-live-replanning/):
    python scripts/fetch_movingai.py
"""
from __future__ import annotations

import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://movingai.com/benchmarks/mapf/"
MAPS = ["empty-16-16", "random-32-32-10", "random-32-32-20", "room-32-32-4"]
DEST = Path(__file__).resolve().parent.parent / "data" / "movingai"

# SHA-256 of each zip as downloaded on 2026-12-20.
PINNED: dict[str, str] = {
    "empty-16-16.map.zip": "246bdf4731693a5d7320823b305132fb57a64aa760bf01d1b683b047af769c96",
    "empty-16-16.map-scen-random.zip": "e4f369e7a53c67f8901bd7d3529cdaf7ca0c9d80d02f9654585d95d7bf27b772",
    "random-32-32-10.map.zip": "85677076f12905358affac79c7b2eaff2b5adfeced12e1cdbe8df997448590e2",
    "random-32-32-10.map-scen-random.zip": "ad9dea86d9da286f26b16dee54a7c10da362fef6e69e66f144e6938829f229ae",
    "random-32-32-20.map.zip": "1413022a9238c2e87874972384c6fd85d8f4b474973456172dedc21712c12d5a",
    "random-32-32-20.map-scen-random.zip": "ce151cb8ca6043a34720a8090d1a5e470c6e1e801296ed14f67542b448c62def",
    "room-32-32-4.map.zip": "2a48d61e985ca80748b9b69a84bad6d83902ff54016a1106d567baccb2b9b8f7",
    "room-32-32-4.map-scen-random.zip": "6fc66aa6d845be271c830a336d2b8d07e24311d7612e94c84a4b8b9a7bea5922",
}


def fetch(name: str) -> bytes:
    with urllib.request.urlopen(BASE + name, timeout=60) as r:
        return r.read()


def extract(blob: bytes, suffixes: tuple[str, ...]) -> list[str]:
    """Extract only plain .map / .scen files, flattened into DEST."""
    written = []
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for info in z.infolist():
            base = Path(info.filename).name
            if info.is_dir() or not base.endswith(suffixes) or base.startswith("."):
                continue
            if info.file_size > 5_000_000:
                raise SystemExit(f"refusing oversized file {base}")
            (DEST / base).write_bytes(z.read(info))
            written.append(base)
    return written


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    unpinned = []
    for m in MAPS:
        for zname, suffixes in ((f"{m}.map.zip", (".map",)), (f"{m}.map-scen-random.zip", (".scen",))):
            blob = fetch(zname)
            digest = hashlib.sha256(blob).hexdigest()
            expected = PINNED.get(zname)
            if expected is None:
                unpinned.append((zname, digest))
            elif digest != expected:
                raise SystemExit(f"checksum mismatch for {zname}: got {digest}, expected {expected}")
            files = extract(blob, suffixes)
            print(f"{zname}: {len(files)} file(s), sha256 {digest[:16]}…")
    if unpinned:
        print("\nNot yet pinned; add these to PINNED after checking them:", file=sys.stderr)
        for zname, digest in unpinned:
            print(f'    "{zname}": "{digest}",', file=sys.stderr)


if __name__ == "__main__":
    main()
