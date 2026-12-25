"""Which model is live, which versions exist, and how each came to be.

A folder with one .npz and .json per version and a `state.json`. Versions are never
changed or deleted, so going back is one step. The state is written to a temporary
file first and then renamed, so a crash can't leave half a file.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

from .model import FloorModel

BASE = Path(__file__).resolve().parent / "base" / "floor.npz"      # the model that ships with the code


class Registry:
    def __init__(self, root, base: Optional[Path] = BASE):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "state.json"
        if not self.path.exists():
            self._write({"live": None, "previous": [], "events": []})
            if base is not None and Path(base).exists():
                for suffix in (".npz", ".json"):
                    shutil.copyfile(Path(base).with_suffix(suffix), self.root / f"v1{suffix}")
                self.promote("v1", "shipped with the code")

    def _read(self) -> Dict:
        return json.loads(self.path.read_text())

    def _write(self, state: Dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, self.path)

    # --- what there is --------------------------------------------------------------------

    @property
    def live(self) -> Optional[str]:
        return self._read()["live"]

    @property
    def events(self) -> List[Dict]:
        return self._read()["events"]

    def versions(self) -> List[str]:
        return sorted((p.stem for p in self.root.glob("v*.npz")), key=lambda v: int(v[1:]))

    def load(self, version: Optional[str] = None) -> Optional[FloorModel]:
        version = version or self.live
        return None if version is None else FloorModel.load(self.root / f"{version}.npz")

    def load_live(self) -> Optional[FloorModel]:
        """The live model or, if its file is damaged, the newest earlier one that isn't. None if there is none."""
        while self.live is not None:
            try:
                return self.load()
            except (OSError, ValueError, KeyError) as e:
                if self.roll_back(f"can't be loaded: {e}") is None:
                    break
        return None

    # --- changes ---------------------------------------------------------------------------

    def add(self, model: FloorModel) -> str:
        """Store a new version. It isn't live until it is promoted."""
        have = self.versions()
        version = f"v{int(have[-1][1:]) + 1 if have else 1}"
        model.save(self.root / f"{version}.npz")
        return version

    def note(self, what: str, version: Optional[str], why: str) -> None:
        state = self._read()
        state["events"] = (state["events"] + [{"time": round(time.time()), "what": what, "version": version,
                                               "why": why}])[-200:]
        self._write(state)

    def promote(self, version: str, why: str) -> None:
        self.load(version)                                 # must exist and match its checksum
        state = self._read()
        if state["live"] is not None:
            state["previous"].append(state["live"])
        state["live"] = version
        self._write(state)
        self.note("live", version, why)

    def roll_back(self, why: str) -> Optional[str]:
        """Make the version before the live one live again. Returns it, or None if there is none."""
        state = self._read()
        if not state["previous"]:
            return None
        bad, state["live"] = state["live"], state["previous"].pop()
        self._write(state)
        self.note("rolled back", bad, why)
        return state["live"]
