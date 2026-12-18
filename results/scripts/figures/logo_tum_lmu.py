"""Rebuild the TUM and LMU logos as clean SVGs (title slide logo row; GSN is done by logo_trace.py).

Sources: user-provided screenshots of the TUM mark (blue "TUM") and the LMU mark (green square,
white "LMU").

TUM: the mark is one rectilinear polygon of equal-width bars. Its edges were measured in the PNG at
  sub-pixel precision (0.5 crossings of the ink profile, see measure_tum), and the polygon is rebuilt
  on a grid where every bar (stems, top bars, U bottom) has width 10 and every gap the measured mean
  gap in the same units; the T and M tops are aligned. No curves.
LMU: the square is a rect. The white glyphs are contoured (contourpy, sub-pixel). Runs of the contour
  with radius of curvature > 300 px are lines, fitted by least squares (near-axis lines snapped to
  horizontal/vertical; equal coordinates clustered so baseline, cap height and stem edges are
  shared); corners are exact intersections of neighbouring lines (the anti-aliased rounding there
  is dropped). Only the U bowl and the small rounded tips inside the M are cubic Beziers, tangent
  to the neighbouring lines (Schneider fit, 0.5 px).
  Output: green rect + white letter path.

Outputs (in --out-dir): logo_tum.svg, logo_tum_dark.svg (white), logo_lmu.svg, logo_lmu_dark.svg
(same as light: the green square reads on dark). --check-dir writes rasterised-vs-original PNGs.

Usage
  python results/scripts/figures/logo_tum_lmu.py TUM.png LMU.png --out-dir presentation/html/assets \
      --check-dir /path/to/scratch
"""
# results/scripts layout: shared helpers at the root, compute/ and figures/ import each other
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "compute", "figures")]
import argparse
import os
import sys

import contourpy
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from logo_trace import _bez, _chord, _generate, fit_cubic  # noqa: E402

TUM_BLUE = "#0065bd"
TUM_DARK = "#ffffff"
LMU_GREEN = "#2f854c"


def f2(v):
    return ("%.2f" % v).rstrip("0").rstrip(".")


# ----------------------------------------------------------------------------- TUM
def crossings(profile):
    out = []
    for i in range(len(profile) - 1):
        p, q = profile[i], profile[i + 1]
        if (p - 0.5) * (q - 0.5) < 0:
            out.append(i + (0.5 - p) / (q - p))
    return np.array(out)


def measure_tum(rgb):
    ink = 1 - rgb[..., 0] / 255.0  # blue: red channel is the ink
    H, W = ink.shape
    rows = [crossings(ink[y]) for y in range(H)]
    # row through the stems (10 edges), row through the U bottom (8 edges)
    xs10 = np.median(np.array([r for r in rows if len(r) == 10]), axis=0)
    xs4 = np.median(np.array([r for r in rows if len(r) == 4]), axis=0)  # through the top bars
    # xs4: T bar l/r, M bar l/r; xs10: T stem, U left stem, U right stem, M mid leg, M right leg (l/r each)
    xT0, xT1 = xs4[0], xs4[1]
    xM0, xM1 = xs4[2], xs4[3]
    s = xs10
    cols = [crossings(ink[:, int(round(c))]) for c in
            ((xT0 + s[0]) / 2, (s[0] + s[1]) / 2, (s[5] + s[6]) / 2, (s[3] + s[4]) / 2)]
    t_top, t_bar = cols[0][0], cols[0][1]
    bottom = cols[1][1]
    m_top, m_bar = cols[2][0], cols[2][1]
    u_inner = cols[3][0]
    bars = [s[0] - xT0, s[1] - s[0], s[3] - s[2], s[5] - s[4], s[7] - s[6], s[9] - s[8],
            t_bar - t_top, m_bar - m_top, bottom - u_inner]
    gaps = [s[2] - s[1], s[4] - s[3], s[6] - s[5], s[8] - s[7]]
    heights = [bottom - t_top, bottom - m_top]
    print("TUM measured px: bars", np.round(bars, 1), "gaps", np.round(gaps, 1), "heights", np.round(heights, 1))
    w = np.mean(bars)
    g, H = round(10 * np.mean(gaps) / w, 1), round(10 * np.mean(heights) / w, 1)
    # least-squares placement of the ideal grid on the measured edges (for the check image only)
    gx = np.array([0, 10, 20, 20 + g, 30 + g, 30 + 2 * g, 40 + 2 * g, 40 + 3 * g, 50 + 3 * g, 50 + 4 * g, 60 + 4 * g])
    mx = np.concatenate([[xT0], s])
    gy = np.array([0, 0, 10, 10, H - 10, H])
    my = np.array([t_top, m_top, t_bar, m_bar, u_inner, bottom])
    fx = np.polyfit(gx, mx, 1)
    fy = np.polyfit(gy, my, 1)
    return dict(gap=g, height=H, fx=fx, fy=fy)


def tum_polygon(g, H, w=10.0):
    a = [0.0]
    a.append(w)            # T stem left
    a.append(2 * w)        # T stem right
    a.append(2 * w + g)    # U left stem left
    a.append(3 * w + g)    # U left stem right (= T bar right)
    a.append(3 * w + 2 * g)  # U right stem / M left leg left
    a.append(4 * w + 2 * g)
    a.append(4 * w + 3 * g)  # M mid leg
    a.append(5 * w + 3 * g)
    a.append(5 * w + 4 * g)  # M right leg
    a.append(6 * w + 4 * g)
    b = H - w
    pts = [(a[0], 0), (a[4], 0), (a[4], b), (a[5], b), (a[5], 0), (a[10], 0), (a[10], H), (a[9], H),
           (a[9], w), (a[8], w), (a[8], H), (a[7], H), (a[7], w), (a[6], w), (a[6], H), (a[3], H),
           (a[3], w), (a[2], w), (a[2], H), (a[1], H), (a[1], w), (a[0], w)]
    return np.array(pts), a[10]


def tum_svg(pts, W, H, fill):
    d = "M" + " ".join("%s %s" % (f2(x), f2(y)) for x, y in pts) + "Z"
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %s %s" width="%s" height="%s">'
            '<title>TUM</title><path fill="%s" d="%s"/></svg>\n' % (f2(W), f2(H), f2(W * 4), f2(H * 4), fill, d))


# ----------------------------------------------------------------------------- LMU
def fit_line(pts):
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c)
    d = vt[0]
    return c, d / np.linalg.norm(d)


def intersect(c1, d1, c2, d2):
    A = np.column_stack([d1, -d2])
    t = np.linalg.solve(A, c2 - c1)
    return c1 + t[0] * d1


def glyph_loops(rgb, sq):
    x0, y0, S = sq
    white = np.clip((rgb[..., 0] - 47.0) / (255 - 47.0), 0, 1)
    up = 4
    f = ndimage.gaussian_filter(ndimage.zoom(white, up, order=3), 0.3 * up)
    gen = contourpy.contour_generator(z=f, line_type="Separate")
    loops = []
    for ln in gen.lines(0.5):
        p = (ln + 0.5) / up - 0.5
        if np.allclose(p[0], p[-1]):
            p = p[:-1]
        area = 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
        if area > 200:
            loops.append(p)
    return loops


def resample(p, step):
    q = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    n = int(round(s[-1] / step))
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])])


def _flat(p, step, sigma, min_radius):
    """Per point: True where the (smoothed) contour's radius of curvature exceeds min_radius."""
    s = ndimage.gaussian_filter1d(p, sigma / step, axis=0, mode="wrap")
    d1 = (np.roll(s, -1, 0) - np.roll(s, 1, 0)) / 2
    d2 = np.roll(s, -1, 0) - 2 * s + np.roll(s, 1, 0)
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (np.hypot(*d1.T) ** 3 + 1e-12)
    return np.abs(k) < 1.0 / min_radius


def _segments(p, step, min_line, min_radius, sigma=3.0):
    n = len(p)
    q = np.vstack([p, p[:1]])
    flat = np.append(_flat(p, step, sigma, min_radius), False)
    segs = []
    i = 0
    while i < n:
        j = i
        while j < n and flat[j] == flat[i]:
            j += 1
        is_line = flat[i] and (j - i) * step >= min_line
        segs.append(["L" if is_line else "c", i, j])
        i = j
    segs[-1][2] = n
    el = []
    for s in segs:  # consecutive non-straight pieces form one curve run
        if el and s[0] == "c" and el[-1][0] == "c":
            el[-1][2] = s[2]
        else:
            el.append(list(s))
    return q, el


def _dist_ray(pts, x, d):
    """Distance of pts to the ray from x along unit d."""
    r = pts - x
    t = np.clip(r @ d, 0, None)
    return np.linalg.norm(r - t[:, None] * d, axis=1)


def lines_and_curves(p, step=0.5, min_line=5.0, min_radius=300.0, corner_tol=1.5, line_tol=0.5, snap_deg=1.5):
    """Closed loop -> list of elements ['L', c, d, i0, i1] / ['C', i0, i1] over the returned points.

    A run of points whose radius of curvature exceeds min_radius and that is at least min_line long
    is a line; everything between lines is a curve run. Curve runs that hug the sharp corner of their
    two neighbouring lines are anti-aliasing and are dropped (the lines then meet exactly)."""
    # start at the point farthest from the centroid (a corner), then re-start at the first line
    k = int(np.argmax(np.linalg.norm(p - p.mean(0), axis=1)))
    p = np.roll(p, -k, axis=0)
    _, el = _segments(p, step, min_line, min_radius)
    first = next(e for e in el if e[0] == "L")
    p = np.roll(p, -first[1], axis=0)
    q, el = _segments(p, step, min_line, min_radius)

    # straight edges broken up by anti-aliasing ripple: merge line, bump, line, ... while all their
    # points stay within line_tol of one least-squares line
    def straight(i0, i1):
        c, d = fit_line(q[i0:i1 + 1])
        r = q[i0:i1 + 1] - c
        return np.abs(d[0] * r[:, 1] - d[1] * r[:, 0]).max() < line_tol

    merged, i = [], 0
    while i < len(el):
        e = el[i]
        if e[0] == "L":
            j = i
            while j + 2 < len(el) and el[j + 1][0] == "c" and el[j + 2][0] == "L" and straight(e[1], el[j + 2][2]):
                j += 2
            merged.append(["L", e[1], el[j][2]])
            i = j + 1
        else:
            merged.append(e)
            i += 1
    el = merged
    def mkline(i, j):  # least-squares line of q[i..j] (ends trimmed), axis-snapped, oriented i -> j
        trim = min(6, (j - i) // 4)
        c, d = fit_line(q[i + trim:j - trim + 1])
        ang = np.degrees(np.arctan2(d[1], d[0])) % 180
        if min(ang, 180 - ang) < snap_deg:
            d = np.array([1.0, 0.0])
        elif abs(ang - 90) < snap_deg:
            d = np.array([0.0, 1.0])
        if np.dot(d, q[j] - q[i]) < 0:
            d = -d
        return ["L", c, d, i, j]

    def dline(pts, ln):
        r = pts - ln[1]
        return np.abs(ln[2][0] * r[:, 1] - ln[2][1] * r[:, 0])

    def turn(a, b):
        return np.degrees(np.arcsin(min(1.0, abs(a[2][0] * b[2][1] - a[2][1] * b[2][0]))))

    el = [mkline(e[1], e[2]) if e[0] == "L" else e for e in el]
    # a short straight edge between two corners (e.g. the end of the L's foot) can vanish in the
    # curvature test: inside a curve run between two lines, the points > 2.5 px from both lines
    # that sit on one straight line become a line of their own
    out = []
    for k, e in enumerate(el):
        prv, nxt = el[k - 1], el[(k + 1) % len(el)]
        if e[0] == "c" and prv[0] == "L" and nxt[0] == "L":
            pts = q[e[1]:e[2] + 1]
            far = np.nonzero((dline(pts, prv) > 2.5) & (dline(pts, nxt) > 2.5))[0]
            if len(far) >= 6 and far[-1] - far[0] + 1 == len(far):
                i0, i1 = e[1] + far[0], e[1] + far[-1]
                ln = mkline(i0, i1)
                if dline(q[i0:i1 + 1], ln).max() < 0.3 and turn(ln, prv) > 20 and turn(ln, nxt) > 20:
                    out += [["c", e[1], i0], ln, ["c", i1, e[2]]]
                    continue
        out.append(e)
    el = out
    # a short line with no corner at either end is a flat stretch of a curve (bottom of the U bowl)
    out = []
    for k, e in enumerate(el):
        if e[0] == "L" and np.linalg.norm(q[e[4]] - q[e[3]]) < 60:
            prv, nxt = el[k - 1], el[(k + 1) % len(el)]
            if not any(n[0] == "L" and turn(n, e) > 20 for n in (prv, nxt)) and \
                    not any(n[0] == "c" and np.linalg.norm(q[n[2]] - q[n[1]]) < 15 for n in (prv, nxt)):
                e = ["c", e[3], e[4]]
        if e[0] == "c" and out and out[-1][0] == "c":
            out[-1][2] = e[2]
        else:
            out.append(e)
    el = out
    # a curve run between two lines whose points all lie within corner_tol of the sharp corner the
    # two lines make is anti-aliasing of that corner: drop it, the lines then meet exactly
    keep = []
    for k, e in enumerate(el):
        prv, nxt = el[k - 1], el[(k + 1) % len(el)]
        if e[0] == "c" and prv[0] == "L" and nxt[0] == "L" and \
                abs(prv[2][0] * nxt[2][1] - prv[2][1] * nxt[2][0]) > np.sin(np.radians(5)):
            x = intersect(prv[1], prv[2], nxt[1], nxt[2])
            pts = q[e[1]:e[2] + 1]
            dev = np.minimum(_dist_ray(pts, x, -prv[2]), _dist_ray(pts, x, nxt[2]))
            if dev.max() < corner_tol:
                continue
        keep.append(e)
    # merge neighbouring collinear lines
    out = []
    for e in keep:
        if e[0] == "L" and out and out[-1][0] == "L" and \
                abs(out[-1][2][0] * e[2][1] - out[-1][2][1] * e[2][0]) < np.sin(np.radians(2)):
            out[-1] = ["L", (out[-1][1] + e[1]) / 2, out[-1][2], out[-1][3], e[4]]
            continue
        out.append(e)
    return q, out


def cluster(vals, tol=1.5):
    vals = np.asarray(vals, float)
    order = np.argsort(vals)
    res = vals.copy()
    grp = [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if vals[b] - vals[a] <= tol:
            grp.append(b)
        else:
            res[grp] = vals[grp].mean()
            grp = [b]
    res[grp] = vals[grp].mean()
    return res


def lmu_paths(loops):
    parsed = [lines_and_curves(resample(p, 0.5)) for p in loops]
    # share coordinates of axis-aligned lines across all glyphs (baseline, cap height, stem edges)
    hs = [(li, ei) for li, (_, el) in enumerate(parsed) for ei, e in enumerate(el) if e[0] == "L" and e[2][1] == 0]
    vs = [(li, ei) for li, (_, el) in enumerate(parsed) for ei, e in enumerate(el) if e[0] == "L" and e[2][0] == 0]
    for group, axis in ((hs, 1), (vs, 0)):
        if group:
            new = cluster([parsed[li][1][ei][1][axis] for li, ei in group])
            for (li, ei), v in zip(group, new):
                parsed[li][1][ei][1][axis] = v
    d = []
    nseg = [0, 0]
    for q, el in parsed:
        m = len(el)
        # corner points: for each element, its start point
        starts, ends = [], []
        for k, e in enumerate(el):
            prv, nxt = el[k - 1], el[(k + 1) % m]
            if e[0] == "L":
                s = intersect(prv[1], prv[2], e[1], e[2]) if prv[0] == "L" else \
                    e[1] + np.dot(q[e[3]] - e[1], e[2]) * e[2]
                t = intersect(e[1], e[2], nxt[1], nxt[2]) if nxt[0] == "L" else \
                    e[1] + np.dot(q[e[4]] - e[1], e[2]) * e[2]
                starts.append(s)
                ends.append(t)
            else:
                starts.append(None)
                ends.append(None)
        cmds = []
        for k, e in enumerate(el):
            if e[0] == "L":
                if not cmds:
                    cmds.append("M%s %s" % (f2(starts[k][0]), f2(starts[k][1])))
                cmds.append("L%s %s" % (f2(ends[k][0]), f2(ends[k][1])))
                nseg[0] += 1
            else:
                prv, nxt = el[k - 1], el[(k + 1) % m]
                a, b = ends[k - 1], starts[(k + 1) % m]
                pts = q[e[1]:e[2] + 1].copy()
                pts[0], pts[-1] = a, b
                arc = np.hypot(*np.diff(pts, axis=0).T).sum()
                if arc < 30:  # small rounded tip: one cubic tangent to both lines
                    bz = [_generate(pts, _chord(pts), prv[2], -nxt[2])]
                else:
                    bz = fit_cubic(pts, prv[2], -nxt[2], 0.5)
                for c in bz:
                    cmds.append("C" + " ".join(f2(v) for v in c[1:].ravel()))
                nseg[1] += len(bz)
        if el[0][0] != "L":
            raise RuntimeError("loop must start with a line")
        d.append("".join(cmds) + "Z")
    print(f"LMU: {len(loops)} glyph loops, {nseg[0]} lines, {nseg[1]} cubic segments")
    return "".join(d)


def lmu_svg(d, sq, green):
    x0, y0, S = sq
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="%s %s %s %s" width="%s" height="%s">'
            '<title>LMU</title><rect x="%s" y="%s" width="%s" height="%s" fill="%s"/>'
            '<path fill="#ffffff" fill-rule="evenodd" d="%s"/></svg>\n'
            % (f2(x0), f2(y0), f2(S), f2(S), f2(S / 4), f2(S / 4), f2(x0), f2(y0), f2(S), f2(S), green, d))


# ----------------------------------------------------------------------------- check
def raster_check(path_polys_fn, ref_mask, out_png, scale=1):
    """Polygons (list of Nx2 in source px) -> XOR image against ref_mask, and IoU."""
    from matplotlib.path import Path
    H, W = ref_mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    grid = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    mask = np.zeros(H * W, bool)
    for poly in path_polys_fn:
        mask ^= Path(poly).contains_points(grid)
    mask = mask.reshape(H, W)
    iou = (mask & ref_mask).sum() / (mask | ref_mask).sum()
    diff = np.ones((H, W, 3))
    diff[ref_mask] = 0.8
    diff[mask & ~ref_mask] = [0.85, 0.1, 0.1]
    diff[~mask & ref_mask] = [0.1, 0.6, 0.1]
    Image.fromarray((diff * 255).astype(np.uint8)).save(out_png)
    return iou, (mask ^ ref_mask).sum()


def parse_d(d):
    """Minimal M/L/C/Z parser -> list of dense polygons."""
    import re
    toks = re.findall(r"[MLCZ]|-?\d*\.?\d+", d)
    polys, cur, i, pen = [], [], 0, None
    tt = np.linspace(0, 1, 16)[1:]
    while i < len(toks):
        t = toks[i]
        if t == "M":
            pen = np.array([float(toks[i + 1]), float(toks[i + 2])]); cur = [pen]; i += 3
        elif t == "L":
            pen = np.array([float(toks[i + 1]), float(toks[i + 2])]); cur.append(pen); i += 3
        elif t == "C":
            c = np.array([float(v) for v in toks[i + 1:i + 7]]).reshape(3, 2)
            ctrl = np.vstack([pen, c])
            cur.extend(_bez(ctrl, tt)); pen = c[-1]; i += 7
        elif t == "Z":
            polys.append(np.array(cur)); i += 1
        else:
            i += 1
    return polys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tum_png")
    ap.add_argument("lmu_png")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-dir", default=None)
    a = ap.parse_args()

    # TUM
    rgb = np.asarray(Image.open(a.tum_png).convert("RGB")).astype(float)
    m = measure_tum(rgb)
    pts, W = tum_polygon(m["gap"], m["height"])
    print(f"TUM grid: bar 10, gap {m['gap']}, height {m['height']}, width {W:.1f}")
    for stem, fill in (("logo_tum", TUM_BLUE), ("logo_tum_dark", TUM_DARK)):
        with open(os.path.join(a.out_dir, stem + ".svg"), "w") as fh:
            fh.write(tum_svg(pts, W, m["height"], fill))
    if a.check_dir:
        poly = np.column_stack([np.polyval(m["fx"], pts[:, 0]), np.polyval(m["fy"], pts[:, 1])])
        iou, nx = raster_check([poly], (1 - rgb[..., 0] / 255) > 0.5,
                               os.path.join(a.check_dir, "logo_tum_check.png"))
        print(f"TUM check: IoU {iou:.4f}, {nx} differing px")

    # LMU
    rgb = np.asarray(Image.open(a.lmu_png).convert("RGB")).astype(float)
    green = (rgb[..., 0] < 120) & (rgb[..., 1] > 100)
    ys, xs = np.nonzero(green)
    # square: sub-pixel left edge from the partly covered first column
    x0 = xs.min() - 1 + (rgb[ys.mean().astype(int), xs.min() - 1, 0] - 255) / (47 - 255) if xs.min() > 0 else 0
    sq = (round(float(x0), 2), 0.0, round(float(rgb.shape[1] - x0), 2))
    loops = glyph_loops(rgb, sq)
    d = lmu_paths(loops)
    for stem in ("logo_lmu", "logo_lmu_dark"):
        with open(os.path.join(a.out_dir, stem + ".svg"), "w") as fh:
            fh.write(lmu_svg(d, sq, LMU_GREEN))
    if a.check_dir:
        iou, nx = raster_check(parse_d(d), (rgb[..., 0] - 47) / 208 > 0.5,
                               os.path.join(a.check_dir, "logo_lmu_check.png"))
        print(f"LMU check: IoU {iou:.4f}, {nx} differing px")


if __name__ == "__main__":
    main()
