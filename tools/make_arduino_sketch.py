"""Copies the detector sources (firmware/src + firmware/generated) into the Arduino sketch's src/ folder.
Run after every `python -m falldet.cli train`."""
import shutil
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "firmware"
dst = R / "arduino" / "falldet_band" / "src"; dst.mkdir(parents=True, exist_ok=True)
for d in ("src", "generated"):
    for f in (R / d).glob("*.[ch]"):
        shutil.copy2(f, dst / f.name); print("copied", f.name)
