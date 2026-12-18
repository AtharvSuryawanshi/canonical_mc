"""Assets for the HTML deck (presentation/html/slides.qmd) that come from hand-made source PDFs, not from a script.

  vector figures  PDF -> SVG (pdftocairo, TeX Live), so they stay sharp; multi-page crops -> one SVG per page (a page
                  pdftocairo cannot convert becomes a 220-dpi PNG). Sources: presentation/html/sources/ (paper crops,
                  built with pdflatex from papers/*.pdf, which stay local; and the intro sketch).

    python presentation/html/build_assets.py          (in cmc_env, from the repo root)
    quarto render presentation/html/slides.qmd

Writes presentation/html/assets/. Every other figure of the deck is written straight into assets/ by the scripts in
results/scripts/ (talk_style.save); see results/INDEX.md. The bitmaps and GIFs this script used to copy or build
(wiring_*.png, tv_period_driscoll_*.png, lesion_period_*.png, front_yang.gif, nsga.gif, fig_setup) are no longer on
any slide: they and their sources are in archives/presentation/ (2026-12-18 cleanup).
"""
import shutil
import subprocess
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE / "sources"
OUT = HERE / "assets"

SVG = {  # hand-made source pdf (relative to presentation/html/sources/) -> pages to convert. The talk figures are
    # not listed: results/scripts/talk_style.save writes their SVGs straight into assets/
    "fig1_intro_question.pdf": [1], "yang2019_crops.pdf": [1, 2], "song2016_crops.pdf": [1],
    "fakhar2026_crops.pdf": [1], "driscoll2024_crops.pdf": [1, 2],
}
PNG = []          # bitmaps copied as they are (relative to presentation/html/sources/); none on the deck at present
GIF = {}          # name: (frame glob relative to presentation/html/sources/, ms per frame, ms to hold the last frame, width)


def svg(src, page):
    """SVG of one page; if pdftocairo fails on it (it crashes on some paper crops), a 220-dpi PNG instead."""
    stem = Path(src).stem + (f"_p{page}" if len(SVG[src]) > 1 else "")
    r = subprocess.run(["pdftocairo", "-svg", "-f", str(page), "-l", str(page), str(SRC / src),
                        str(OUT / f"{stem}.svg")], capture_output=True)
    if r.returncode == 0:
        return f"{stem}.svg"
    (OUT / f"{stem}.svg").unlink(missing_ok=True)
    subprocess.run(["pdftocairo", "-png", "-r", "220", "-singlefile", "-f", str(page), "-l", str(page),
                    str(SRC / src), str(OUT / stem)], check=True)
    return f"{stem}.png"


def gif(name, pattern, ms, hold, width):
    frames = []
    for f in sorted(SRC.glob(pattern)):
        im = Image.open(f).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    durations = [ms] * (len(frames) - 1) + [hold]
    frames[0].save(OUT / name, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   optimize=True, disposal=1)
    return name, len(frames)


def main():
    OUT.mkdir(exist_ok=True)
    for src, pages in SVG.items():
        for p in pages:
            print("svg", svg(src, p))
    for src in PNG:
        shutil.copy(SRC / src, OUT / Path(src).name)
        print("png", Path(src).name)
    for name, args in GIF.items():
        n, k = gif(name, *args)
        print(f"gif {n}: {k} frames, {(OUT / n).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
