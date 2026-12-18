"""Trace a raster logo (dark shape on a light / transparent background) into a clean SVG.

Made for the GSN logo on the title slide (source: a screenshot of the Graduate School of Systemic
Neurosciences, LMU Munich logo, saved as a PNG), but generic: any single-shape logo on white works.

Method
  1. Ink field: ink = (1 - min(R,G,B)/255) * alpha, so any saturated or dark colour counts as ink.
  2. Upsample x4 (cubic), light Gaussian blur, and take the sub-pixel iso-contour at --level with
     contourpy (closed loops; outer outlines and holes both come out, filled with fill-rule evenodd).
     Loops smaller than --min-area px^2 (specks) are dropped.
  3. Each loop is resampled by arc length, smoothed with a periodic Gaussian (--smooth px of arc
     length), and fitted with cubic Beziers by Schneider's algorithm (Graphics Gems 1990) to within
     --tol px; one <path> for the whole logo.
  4. Colour: the ink pixels' colours are projected on their first principal axis. If they vary, an
     elliptical radial gradient (centre, axis ratio and angle fitted by least squares) is written, its
     stops the median colour in bins of gradient radius; otherwise one flat colour.
  5. The dark-mode twin keeps the shape and hues, and remaps lightness into --dark-light (so the darkest
     stop stays visible on a near-black background).
  6. With --check-dir: a check image STEM_check.png (original | traced mask over the thresholded
     original | XOR of the two) is written there, and the IoU of traced vs thresholded is printed.

Outputs: STEM.svg (light) and STEM_dark.svg (dark), transparent background, tight viewBox.

Usage
  python results/scripts/figures/logo_trace.py SRC.png presentation/html/assets/logo_gsn --title "GSN LMU Munich" \
      --check-dir /path/to/scratch
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import argparse
import colorsys
import os

import contourpy
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize

UP = 4  # upsampling factor for the contour field


# ----------------------------------------------------------------------------- contours
def ink_field(rgba):
    rgb = rgba[..., :3] / 255.0
    alpha = rgba[..., 3] / 255.0 if rgba.shape[-1] == 4 else 1.0
    return (1.0 - rgb.min(axis=-1)) * alpha


def extract_loops(ink, level, min_area, blur):
    f = ndimage.zoom(ink, UP, order=3)
    f = ndimage.gaussian_filter(f, blur * UP)
    f = np.pad(f, 2, constant_values=0.0)  # guarantee closed loops at the image border
    gen = contourpy.contour_generator(z=f, line_type="Separate")
    loops = []
    for ln in gen.lines(level):
        p = (ln - 2.0 + 0.5) / UP - 0.5  # back to original pixel-centre coordinates
        if np.allclose(p[0], p[-1]):
            p = p[:-1]
        x, y = p[:, 0], p[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        if area >= min_area:
            loops.append(p)
    return loops


def resample_smooth(p, step, sigma):
    q = np.vstack([p, p[:1]])
    seg = np.hypot(*np.diff(q, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    L = s[-1]
    n = max(int(round(L / step)), 16)
    t = np.linspace(0, L, n, endpoint=False)
    r = np.column_stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])])
    if sigma > 0:
        r = ndimage.gaussian_filter1d(r, sigma / (L / n), axis=0, mode="wrap")
    return r


# ----------------------------------------------------------------------------- Schneider fit
def _bez(ctrl, t):
    t = np.asarray(t)[:, None]
    mt = 1 - t
    return mt**3 * ctrl[0] + 3 * mt**2 * t * ctrl[1] + 3 * mt * t**2 * ctrl[2] + t**3 * ctrl[3]


def _bez_d(ctrl, t):
    t = np.asarray(t)[:, None]
    mt = 1 - t
    return 3 * (mt**2 * (ctrl[1] - ctrl[0]) + 2 * mt * t * (ctrl[2] - ctrl[1]) + t**2 * (ctrl[3] - ctrl[2]))


def _bez_dd(ctrl, t):
    t = np.asarray(t)[:, None]
    return 6 * ((1 - t) * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + t * (ctrl[3] - 2 * ctrl[2] + ctrl[1]))


def _generate(pts, u, t1, t2):
    a1 = t1 * (3 * (1 - u) ** 2 * u)[:, None]
    a2 = t2 * (3 * (1 - u) * u**2)[:, None]
    p0, p3 = pts[0], pts[-1]
    C = np.array([[np.sum(a1 * a1), np.sum(a1 * a2)], [np.sum(a1 * a2), np.sum(a2 * a2)]])
    base = _bez(np.array([p0, p0, p3, p3]), u)
    tmp = pts - base
    X = np.array([np.sum(a1 * tmp), np.sum(a2 * tmp)])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    seg = np.linalg.norm(p3 - p0)
    if abs(det) > 1e-12:
        al = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        ar = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
    else:
        al = ar = 0.0
    eps = 1e-6 * seg
    if al < eps or ar < eps:
        al = ar = seg / 3.0
    return np.array([p0, p0 + t1 * al, p3 + t2 * ar, p3])


def _reparam(ctrl, pts, u):
    d = _bez(ctrl, u) - pts
    d1, d2 = _bez_d(ctrl, u), _bez_dd(ctrl, u)
    num = np.sum(d * d1, axis=1)
    den = np.sum(d1 * d1, axis=1) + np.sum(d * d2, axis=1)
    ok = np.abs(den) > 1e-12
    un = u.copy()
    un[ok] = u[ok] - num[ok] / den[ok]
    return np.clip(un, 0, 1)


def _chord(pts):
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    return d / d[-1]


def fit_cubic(pts, t1, t2, tol):
    if len(pts) == 2:
        dist = np.linalg.norm(pts[1] - pts[0]) / 3
        return [np.array([pts[0], pts[0] + t1 * dist, pts[1] + t2 * dist, pts[1]])]
    u = _chord(pts)
    ctrl = _generate(pts, u, t1, t2)
    err = np.sum((_bez(ctrl, u) - pts) ** 2, axis=1)
    if err.max() < tol**2:
        return [ctrl]
    if err.max() < (4 * tol) ** 2:
        for _ in range(20):
            u = _reparam(ctrl, pts, u)
            ctrl = _generate(pts, u, t1, t2)
            err = np.sum((_bez(ctrl, u) - pts) ** 2, axis=1)
            if err.max() < tol**2:
                return [ctrl]
    split = int(np.clip(np.argmax(err[1:-1]) + 1, 1, len(pts) - 2))
    tc = pts[split - 1] - pts[split + 1]
    tc = tc / (np.linalg.norm(tc) + 1e-12)
    return fit_cubic(pts[: split + 1], t1, tc, tol) + fit_cubic(pts[split:], -tc, t2, tol)


def fit_loop(r, tol):
    """Closed loop -> list of cubic Bezier control arrays. Start at the point of least curvature."""
    tang = np.roll(r, -1, axis=0) - np.roll(r, 1, axis=0)
    ang = np.arctan2(tang[:, 1], tang[:, 0])
    curv = np.abs(np.angle(np.exp(1j * (np.roll(ang, -1) - ang))))
    k = int(np.argmin(ndimage.uniform_filter1d(curv, 9, mode="wrap")))
    r = np.roll(r, -k, axis=0)
    pts = np.vstack([r, r[:1]])
    t = r[1] - r[-1]
    t = t / np.linalg.norm(t)
    return fit_cubic(pts, t, -t, tol)


# ----------------------------------------------------------------------------- colour
def fit_gradient(rgba, ink, n_stops):
    core = ndimage.binary_erosion(ink > 0.5, iterations=1)
    ys, xs = np.nonzero(core)
    col = rgba[ys, xs, :3].astype(float)
    mu = col.mean(0)
    _, sv, vt = np.linalg.svd(col - mu, full_matrices=False)
    s = (col - mu) @ vt[0]
    if s.std() < 8:
        return None, np.median(col, 0)

    def dist(p):
        cx, cy, lsx, ang = p
        c, sn = np.cos(ang), np.sin(ang)
        u = (xs - cx) * c + (ys - cy) * sn
        v = -(xs - cx) * sn + (ys - cy) * c
        return np.hypot(u * np.exp(lsx), v * np.exp(-lsx))

    def cost(p):
        d = dist(p)
        d = d / d.max()
        A = np.vstack([np.ones_like(d), d, d**2, d**3]).T
        co, *_ = np.linalg.lstsq(A, s, rcond=None)
        return ((A @ co - s) ** 2).mean()

    best = None
    cx0, cy0 = xs.mean(), ys.mean()
    for a0 in np.linspace(0, np.pi, 6, endpoint=False):
        for l0 in (-0.4, 0.0, 0.4):
            r = minimize(cost, [cx0, cy0, l0, a0], method="Nelder-Mead", options=dict(maxiter=3000))
            if best is None or r.fun < best.fun:
                best = r
    cx, cy, lsx, ang = best.x
    d = dist(best.x)
    dmax = d.max()
    off = d / dmax
    print(f"gradient fit: explained {1 - best.fun / s.var():.2f} of colour variance along PC1")
    edges = np.linspace(off.min(), 1.0, n_stops + 1)
    stops = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (off >= lo) & (off <= hi)
        if m.sum() >= 30:
            stops.append(((lo + hi) / 2, np.median(col[m], 0)))
    # pad ends so the gradient covers everything with the end colours
    stops = [(0.0, stops[0][1])] + stops + [(1.0, stops[-1][1])]
    geom = dict(cx=cx, cy=cy, rx=dmax / np.exp(lsx), ry=dmax / np.exp(-lsx), ang=np.degrees(ang))
    return geom, stops


def hexcol(c):
    c = np.clip(np.round(c), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def dark_variant(stops, lo, hi):
    cols = np.array([c for _, c in stops]) / 255.0
    hls = np.array([colorsys.rgb_to_hls(*c) for c in cols])
    L = hls[:, 1]
    Ln = (L - L.min()) / max(L.max() - L.min(), 1e-6)
    out = []
    for (o, _), (h, _, s), ln in zip(stops, hls, Ln):
        rgb = colorsys.hls_to_rgb(h, lo + (hi - lo) * ln, min(1.0, s))
        out.append((o, np.array(rgb) * 255))
    return out


# ----------------------------------------------------------------------------- SVG
def path_d(beziers_per_loop, ox, oy):
    f = lambda v: ("%.2f" % v).rstrip("0").rstrip(".")
    parts = []
    for bz in beziers_per_loop:
        p0 = bz[0][0]
        parts.append("M%s %s" % (f(p0[0] - ox), f(p0[1] - oy)))
        for c in bz:
            parts.append("C%s %s %s %s %s %s" % tuple(f(v) for v in
                         (c[1][0] - ox, c[1][1] - oy, c[2][0] - ox, c[2][1] - oy, c[3][0] - ox, c[3][1] - oy)))
        parts.append("Z")
    return "".join(parts)


def svg_doc(d, w, h, geom, stops, ox, oy, title):
    if geom is None:
        fill, defs = hexcol(stops), ""
    else:
        st = "".join('<stop offset="%.3f" stop-color="%s"/>' % (o, hexcol(c)) for o, c in stops)
        tf = "translate(%.2f %.2f) rotate(%.3f) scale(%.3f %.3f)" % (
            geom["cx"] - ox, geom["cy"] - oy, geom["ang"], geom["rx"], geom["ry"])
        defs = ('<defs><radialGradient id="g" gradientUnits="userSpaceOnUse" cx="0" cy="0" r="1" '
                'gradientTransform="%s">%s</radialGradient></defs>' % (tf, st))
        fill = "url(#g)"
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %.2f %.2f" width="%.0f" height="%.0f">'
            '<title>%s</title>%s<path fill="%s" fill-rule="evenodd" d="%s"/></svg>\n'
            % (w, h, w, h, title, defs, fill, d))


# ----------------------------------------------------------------------------- check
def check(beziers_per_loop, ink, level, out_png):
    from matplotlib.path import Path
    H, W = ink.shape
    yy, xx = np.mgrid[0:H, 0:W]
    grid = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    mask = np.zeros(H * W, bool)
    tt = np.linspace(0, 1, 12, endpoint=False)
    for bz in beziers_per_loop:
        poly = np.vstack([_bez(c, tt) for c in bz])
        mask ^= Path(poly).contains_points(grid)
    mask = mask.reshape(H, W)
    ref = ink > level
    iou = (mask & ref).sum() / (mask | ref).sum()
    xor = mask ^ ref
    over = np.dstack([1 - 0.25 * ref, 1 - 0.25 * ref, np.ones_like(ink)])
    over[mask] = [0.1, 0.3, 0.8]
    diff = np.ones((H, W, 3))
    diff[xor & mask] = [0.85, 0.1, 0.1]
    diff[xor & ~mask] = [0.1, 0.6, 0.1]
    orig = np.dstack([1 - ink] * 3)
    Image.fromarray((np.hstack([orig, over, diff]) * 255).astype(np.uint8)).save(out_png)
    return iou, xor.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("stem", help="output stem: writes STEM.svg and STEM_dark.svg")
    ap.add_argument("--level", type=float, default=0.5, help="ink iso-level of the outline")
    ap.add_argument("--blur", type=float, default=0.6, help="Gaussian blur of the ink field (px)")
    ap.add_argument("--smooth", type=float, default=4.0, help="contour smoothing sigma (px of arc length)")
    ap.add_argument("--tol", type=float, default=0.5, help="Bezier fit tolerance (px)")
    ap.add_argument("--min-area", type=float, default=30.0, help="drop loops smaller than this (px^2)")
    ap.add_argument("--pad", type=float, default=2.0, help="viewBox padding (px)")
    ap.add_argument("--stops", type=int, default=8)
    ap.add_argument("--dark-light", type=float, nargs=2, default=(0.4, 0.6),
                    help="HLS lightness range of the dark-mode gradient (darkest, lightest stop)")
    ap.add_argument("--title", default="logo")
    ap.add_argument("--check-dir", default=None)
    a = ap.parse_args()

    rgba = np.asarray(Image.open(a.src).convert("RGBA")).astype(float)
    ink = ink_field(rgba)
    loops = extract_loops(ink, a.level, a.min_area, a.blur)
    bz = [fit_loop(resample_smooth(p, 0.5, a.smooth), a.tol) for p in loops]
    tt = np.linspace(0, 1, 9)
    allp = np.vstack([_bez(c, tt) for b in bz for c in b])  # bbox of the curve, not its handles
    ox, oy = allp.min(0) - a.pad
    w, h = allp.max(0) + a.pad - (ox, oy)
    d = path_d(bz, ox, oy)
    print(f"{len(loops)} loops, {sum(len(b) for b in bz)} cubic segments, path {len(d)} chars, "
          f"viewBox {w:.0f} x {h:.0f}")

    geom, stops = fit_gradient(rgba, ink, a.stops)
    with open(a.stem + ".svg", "w") as fh:
        fh.write(svg_doc(d, w, h, geom, stops, ox, oy, a.title))
    dstops = dark_variant(stops if geom is not None else [(0, stops)], *a.dark_light)
    with open(a.stem + "_dark.svg", "w") as fh:
        fh.write(svg_doc(d, w, h, geom, dstops if geom is not None else dstops[0][1], ox, oy, a.title))
    print("light stops:", [hexcol(c) for _, c in (stops if geom is not None else [(0, stops)])])
    print("dark stops: ", [hexcol(c) for _, c in dstops])
    print("wrote", a.stem + ".svg", a.stem + "_dark.svg")

    if a.check_dir:
        os.makedirs(a.check_dir, exist_ok=True)
        out = os.path.join(a.check_dir, os.path.basename(a.stem) + "_check.png")
        iou, nx = check(bz, ink, a.level, out)
        print(f"check: IoU with thresholded original {iou:.4f}, {nx} differing px -> {out}")


if __name__ == "__main__":
    main()
