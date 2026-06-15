"""Regenerate the documentation plot gallery in ``docs/images/``.

Every image is produced by driving the *real* :class:`SymbolicKernel` exactly as
a user would from a notebook cell -- so the gallery doubles as an end-to-end
check that ``plot`` / accumulation / ``separate`` / ``scatter`` / ``parametric``
/ ``contour`` / ``plot3d`` all work. The plots contain only mathematics (no
personal data), so the resulting PNGs are safe to commit.

    python docs/make_images.py        # writes docs/images/*.png
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

_DOCS = Path(__file__).resolve().parent
_REPO = _DOCS.parent
sys.path.insert(0, str(_REPO / "parsers" / "python"))

from scienceum.symbolic import PLOT_FILENAME, SymbolicKernel  # noqa: E402

_IMAGES = _DOCS / "images"
_IMAGES.mkdir(parents=True, exist_ok=True)

# Each entry is (output filename, [cells]). The cells run in one stateful kernel,
# so a list with several `plot`/`scatter` lines demonstrates accumulation onto a
# single figure. The final cell must produce the PNG that gets captured.
GALLERY: list[tuple[str, list[str]]] = [
    # Accumulation: three `plot` cells overlay on one shared figure.
    ("overlay.png", [
        "plot(sin(x), (x, -2*pi, 2*pi))",
        "plot(cos(x), (x, -2*pi, 2*pi))",
        "plot(sin(x)*cos(x), (x, -2*pi, 2*pi))",
    ]),
    # A curve with explicit sample points scattered on top of it.
    ("scatter.png", [
        "plot(x^2, (x, -3, 3))",
        "scatter([-3, -2, -1, 0, 1, 2, 3], [9, 4, 1, 0, 1, 4, 9])",
    ]),
    # A 2D parametric curve (a Lissajous figure).
    ("parametric.png", [
        "parametric(sin(3*t), sin(2*t), (t, 0, 2*pi))",
    ]),
    # A filled contour map of a two-variable expression.
    ("contour.png", [
        "contour(sin(x)*cos(y), (x, -3, 3), (y, -3, 3))",
    ]),
    # A 3D surface (the classic radial ripple).
    ("plot3d.png", [
        "plot3d(sin(sqrt(x^2 + y^2)), (x, -6, 6), (y, -6, 6))",
    ]),
]


def main() -> None:
    for name, cells in GALLERY:
        kernel = SymbolicKernel()  # fresh kernel per image (no cross-bleed)
        result = None
        for src in cells:
            result = kernel.eval(src)
        assert result == PLOT_FILENAME, f"{name}: last cell did not return a plot"
        shutil.copy(Path(PLOT_FILENAME).resolve(), _IMAGES / name)
        print(f"  wrote images/{name}")
    print(f"\nGallery written to {_IMAGES}")


if __name__ == "__main__":
    import os

    work = Path(tempfile.mkdtemp(prefix="scienceum_work_"))
    os.chdir(work)  # the kernel writes PLOT_FILENAME relative to the cwd
    main()
