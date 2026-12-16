// Clustered task-variance maps across the front, one network per point (seed 0), data assets/tv_ei_front_data_f66.js
// (window.TV_FRONT, results/scripts/tv_ei_front_data.py: the method of the slide-30 inset, fig_tv_ei_inset.py).
//
//  .anim-tvfront  (appendix "Task-variance maps across the front"): left, the front twice (E, I), points coloured by
//     the silhouette of the static map (silhouette_f66.svg: mean over k = 3-20 and the point's networks, viridis, same
//     range) over its interpolated field; right, the hovered / clicked network's E and I maps, Yang et al. 2019 Fig. 2
//     style: rows = 20 tasks (family order), columns = active neurons sorted by k-means group, colour = task variance /
//     the neuron's largest ("hot", the same in light and dark), grey strip = groups. Starts on the unconstrained network.
//  .silgrp-maps + .sil-inset  (slide "Groups of neurons"): invisible hover targets laid exactly over the points of the
//     static silhouette_f66.svg (axes boxes read from that SVG); hovering / clicking a point puts an accent ring on it
//     and redraws the top-right inset (until then the static tv_ei_inset_f66.svg, so the slide is unchanged with no hover).
// Off the map the last choice stays. SVG + canvas, no libraries; colours are the deck's CSS variables (key D).
(function () {
  if (window.__tvFrontAnim) return;              // loaded once (slide "Groups of neurons"); guard against a second copy
  window.__tvFrontAnim = true;
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const VIR = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
  const COL = { E: "var(--E)", I: "var(--I)" };

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  function virRGB(t) {
    t = Math.min(Math.max(t, 0), 1) * (VIR.length - 1);
    const i = Math.min(Math.floor(t), VIR.length - 2), f = t - i, a = hex(VIR[i]), b = hex(VIR[i + 1]);
    return a.map((v, k) => Math.round(v + (b[k] - v) * f));
  }
  const viridis = t => `rgb(${virRGB(t).join(",")})`;
  // matplotlib "hot" (its segment data), one entry per uint8 value
  const HOT = (() => {
    const seg = (x, pts) => { for (let k = 1; k < pts.length; k++) if (x <= pts[k][0]) {
      const [x0, y0] = pts[k - 1], [x1, y1] = pts[k]; return y0 + (y1 - y0) * (x - x0) / (x1 - x0); } return 1; };
    const R = [[0, 0.0416], [0.365079, 1], [1, 1]], G = [[0, 0], [0.365079, 0], [0.746032, 1], [1, 1]],
          B = [[0, 0], [0.746032, 0], [1, 1]];
    return Array.from({ length: 256 }, (_, v) => [R, G, B].map(s => Math.round(255 * seg(v / 255, s))));
  })();
  const sup = v => { const x = Math.pow(10, v); return x >= 0.1 ? x.toFixed(2) : x.toPrecision(2); };
  const cache = new Map();
  function bytes(p, pop) {
    const key = p.id + pop;
    if (!cache.has(key)) {
      const s = atob(p["tv" + pop]), a = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i);
      cache.set(key, a);
    }
    return cache.get(key);
  }
  // one population's map as a data URL: n neurons wide, 20 tasks high, one pixel each (drawn pixelated)
  function heatURL(p, pop, nT) {
    const n = p["n" + pop], a = bytes(p, pop);
    const cv = document.createElement("canvas");
    cv.width = Math.max(n, 1); cv.height = nT;
    const ctx = cv.getContext("2d"), im = ctx.createImageData(cv.width, nT);
    for (let j = 0; j < n; j++) for (let t = 0; t < nT; t++) {
      const c = HOT[a[j * nT + t]], o = 4 * (t * n + j);
      im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
    return cv.toDataURL();
  }
  // group strip: alternating greys, one rect per group
  function strip(g, p, pop, x, y, w, h, sep) {
    while (g.firstChild) g.removeChild(g.firstChild);
    const n = p["n" + pop], dx = w / n;
    let j = 0;
    p["g" + pop].forEach((m, c) => {
      el(g, "rect", { x: x + j * dx, y, width: m * dx + 0.05, height: h, fill: c % 2 ? "var(--line2)" : "var(--ax)" });
      j += m;
    });
    if (sep) {                                   // thin separators between groups, over the map (appendix only)
      j = 0;
      p["g" + pop].forEach((m, c) => {
        if (c) el(g, "line", { x1: x + j * dx, x2: x + j * dx, y1: sep[0], y2: sep[1], stroke: "var(--bg)", "stroke-width": 1 });
        j += m;
      });
    }
  }
  // interpolated colour field behind a map (build_figs.py front_field), as dist_front_anim.js
  function field(parent, F, sx, sy, lo, hi) {
    const [x0, x1, nx] = F.xs, [y0, y1, ny] = F.ys;
    const cv = document.createElement("canvas");
    cv.width = nx; cv.height = ny;
    const ctx = cv.getContext("2d"), im = ctx.createImageData(nx, ny);
    F.v.forEach((v, k) => {
      if (v === null) return;
      const c = virRGB((v / 1000 - lo) / (hi - lo)), o = 4 * ((ny - 1 - Math.floor(k / nx)) * nx + k % nx);
      im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255;
    });
    ctx.putImageData(im, 0, 0);
    const dx = (sx(x1) - sx(x0)) / (nx - 1), dy = (sy(y0) - sy(y1)) / (ny - 1);
    return el(parent, "image", { href: cv.toDataURL(), x: sx(x0) - dx / 2, y: sy(y1) - dy / 2, width: dx * nx,
                                 height: dy * ny, opacity: 0.4, preserveAspectRatio: "none" });
  }
  // nearest point under the pointer inside a hover rect
  function hoverArea(svg, rect, XY, onPick) {
    const area = el(svg, "rect", Object.assign({ fill: "transparent", style: "cursor: pointer; pointer-events: all" }, rect));
    let near = -1;
    const pick = e => {
      const m = area.getScreenCTM();
      if (!m) return;
      const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
      let b = 0, bd = Infinity;
      XY.forEach(([x, y], i) => { const d = (x - q.x) ** 2 + (y - q.y) ** 2; if (d < bd) { bd = d; b = i; } });
      if (b !== near) { near = b; onPick(b); }
    };
    area.addEventListener("pointermove", pick);
    area.addEventListener("pointerdown", pick);
    return area;
  }
  function costs(t, p, unc) {                    // "C_rate 0.12 · C_syn 0.0050" or "unconstrained" into a text node
    if (p === unc) { el(t, "tspan", {}, "unconstrained"); return; }
    el(t, "tspan", {}, "C");
    el(t, "tspan", { "baseline-shift": "sub", "font-size": "70%" }, "rate");
    el(t, "tspan", {}, ` ${sup(p.x)} · C`);
    el(t, "tspan", { "baseline-shift": "sub", "font-size": "70%" }, "syn");
    el(t, "tspan", {}, ` ${sup(p.y)}`);
  }
  const clear = n => { while (n.firstChild) n.removeChild(n.firstChild); };

  // tiny silhouette-vs-k plot (slide "Groups of neurons", left of the inset): the network's seed-0 curves s(k), k = 3-20,
  // E and I; dot = the k of the shown map; thin dashed line = the curve's mean over k = 3-20 (the value the maps average)
  // y range fixed for all networks (yr = [lo, hi], shared by E and I) so points can be compared; clipped to it
  function curvePlot(box, W, H, yr) {
    const svg = el(box, "svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H,
                                 style: "display: block; overflow: visible; font-family: " + FONT });
    const L = 27, R = W - 5, Tp = 6, B = H - 24;
    const X = k => L + (R - L) * (k - 3) / 17;
    el(svg, "line", { x1: L, x2: R, y1: B, y2: B, stroke: "var(--ax)", "stroke-width": 0.8 });
    el(svg, "line", { x1: L, x2: L, y1: Tp, y2: B, stroke: "var(--ax)", "stroke-width": 0.8 });
    [3, 10, 20].forEach(k => {
      el(svg, "line", { x1: X(k), x2: X(k), y1: B, y2: B + 3, stroke: "var(--ax)", "stroke-width": 0.8 });
      el(svg, "text", { x: X(k), y: B + 13, "font-size": 10, fill: "var(--muted)", "text-anchor": "middle" }, String(k));
    });
    el(svg, "text", { x: (L + R) / 2, y: B + 23, "font-size": 11, fill: "var(--muted)", "text-anchor": "middle",
                      "font-style": "italic" }, "k");
    el(svg, "text", { x: 0, y: 0, "font-size": 11, fill: "var(--muted)", "text-anchor": "middle", "font-style": "italic",
                      transform: `translate(4 ${(Tp + B) / 2 + 3})` }, "s");
    const [lo, hi] = yr, fmt = v => (v === 0 ? "0" : v.toFixed(2));
    el(svg, "text", { x: L - 3, y: B + 3, "font-size": 10, fill: "var(--muted)", "text-anchor": "end" }, fmt(lo));
    el(svg, "text", { x: L - 3, y: Tp + 4, "font-size": 10, fill: "var(--muted)", "text-anchor": "end" }, fmt(hi));
    const cid = "silcurve-clip-" + Math.random().toString(36).slice(2, 8);
    el(el(svg, "clipPath", { id: cid }), "rect", { x: L - 4, y: Tp - 4, width: R - L + 8, height: B - Tp + 8 });
    const g = el(svg, "g", { "clip-path": `url(#${cid})` });
    return p => {
      clear(g);
      const Y = v => B - (B - Tp) * (Math.min(Math.max(v, lo), hi) - lo) / (hi - lo);
      ["E", "I"].forEach(pop => {
        const c = p["c" + pop];
        el(g, "line", { x1: L, x2: R, y1: Y(p["cm" + pop]), y2: Y(p["cm" + pop]), stroke: COL[pop], "stroke-width": 0.9,
                        "stroke-dasharray": "3 2", opacity: 0.8 });
        let d = "", pen = false;
        c.forEach((v, j) => {
          if (v === null) { pen = false; return; }
          d += `${pen ? "L" : "M"}${X(j + 3).toFixed(1)} ${Y(v).toFixed(1)} `; pen = true;
        });
        el(g, "path", { d, fill: "none", stroke: COL[pop], "stroke-width": 1.5, "stroke-linejoin": "round" });
      });
      ["E", "I"].forEach((pop, j) => {           // dots on top of both curves; k = 2 (tiny I populations) is off the axis
        const k = p["k" + pop];
        if (k >= 3 && c0(p, pop, k) !== null)
          el(g, "circle", { cx: X(k), cy: Y(c0(p, pop, k)), r: 3, fill: COL[pop], stroke: "var(--bg)", "stroke-width": 0.9 });
        else
          el(g, "text", { x: R, y: Tp + 8 + 10 * j, "font-size": 9, fill: COL[pop], "text-anchor": "end" }, `${pop}: k = ${k}`);
      });
    };
  }
  const c0 = (p, pop, k) => p["c" + pop][k - 3];

  // ============================================================ appendix slide
  function setupFront(root) {
    const D = window.TV_FRONT;
    if (!D) return;
    const nT = D.tasks.length, unc = D.points.find(p => p.id === "unconstrained");
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 590", width: "100%",
                                                             style: "display: block; font-family: " + FONT });
    const T = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 15, fill: "var(--muted)" }, o), s);
    const XL = D.xl, YL = D.yl, lo = D.lo, hi = D.hi;

    // ---------------------------------------------------------------- left: E and I maps, one colour bar
    const MX0 = 92, MS = 196, MX1 = MX0 + MS, MY = [40, 318];
    const sx = v => MX0 + (MX1 - MX0) * (v - XL[0]) / (XL[1] - XL[0]);
    const rings = [];
    let select = () => {};
    MY.forEach((Y0, r) => {
      const pop = "EI"[r], Y1 = Y0 + MS;
      const sy = v => Y1 - (Y1 - Y0) * (v - YL[0]) / (YL[1] - YL[0]);
      const lab = T(svg, (MX0 + MX1) / 2, Y0 - 12, "", { "text-anchor": "middle", "font-size": 19, fill: "var(--ink)" });
      el(lab, "tspan", { fill: COL[pop], "font-weight": 600 }, pop);
      el(lab, "tspan", {}, " neurons");
      field(svg, D["field" + pop], sx, sy, lo, hi);
      el(svg, "rect", { x: MX0, y: Y0, width: MS, height: MS, fill: "none", stroke: "var(--line)" });
      cmcCostArrows(svg, MX0, MX1, Y0, Y1, { fs: 19, short: true });
      const XY = D.points.map(p => [sx(p.x), sy(p.y)]);
      D.points.map((p, i) => i).sort((a, b) => (D.points[a] === unc) - (D.points[b] === unc)).forEach(i => {
        const p = D.points[i];
        el(svg, "circle", { cx: XY[i][0], cy: XY[i][1], r: p === unc ? 7.5 : 5.5, fill: viridis((p["m" + pop] - lo) / (hi - lo)),
                            stroke: "var(--ink)", "stroke-width": 0.8 });
      });
      rings.push({ ring: el(svg, "circle", { r: 11, fill: "none", stroke: "var(--accent)", "stroke-width": 3, opacity: 0 }), XY });
      hoverArea(svg, { x: MX0 - 10, y: Y0 - 10, width: MS + 20, height: MS + 20 }, XY, i => select(i));
    });
    const CX = MX1 + 22, CW = 14, CY0 = MY[0], CY1 = MY[1] + MS, CH = CY1 - CY0, NB = 60;
    for (let b = 0; b < NB; b++)
      el(svg, "rect", { x: CX, y: CY1 - (b + 1) * CH / NB, width: CW, height: CH / NB + 0.6, fill: viridis((b + 0.5) / NB) });
    el(svg, "rect", { x: CX, y: CY0, width: CW, height: CH, fill: "none", stroke: "var(--ax)", "stroke-width": 0.8 });
    for (let v = Math.ceil(lo * 50) / 50; v <= hi + 1e-9; v += 0.02) {
      const y = CY1 - (v - lo) / (hi - lo) * CH;
      el(svg, "line", { x1: CX + CW, x2: CX + CW + 4, y1: y, y2: y, stroke: "var(--ax)" });
      T(svg, CX + CW + 7, y + 5, v.toFixed(2));
    }
    const LX = CX + CW + 52, LY = (CY0 + CY1) / 2;
    T(svg, LX, LY, "silhouette (mean over k = 3–20, 5 seeds)", { "text-anchor": "middle", "font-size": 16,
      transform: `rotate(-90 ${LX} ${LY})` });

    // ---------------------------------------------------------------- right: the selected network's E and I maps
    const HX0 = 560, HX1 = 1232, HW = HX1 - HX0, RH = 11, HH = nT * RH, SH = 8;
    const head = T(svg, HX0 - 120, 22, "", { "font-size": 19, fill: "var(--ink)" });
    el(svg, "circle", { cx: HX0 - 134, cy: 16, r: 7, fill: "none", stroke: "var(--accent)", "stroke-width": 2.6 });
    const famEnd = [];
    D.families.reduce((s, [, n]) => { famEnd.push(s + n); return s + n; }, 0);
    const panels = MY.map((Y0, r) => {
      const pop = "EI"[r], y0 = Y0 + 14;
      const lab = T(svg, HX0, y0 - 8, "", { "font-size": 17, fill: "var(--ink)" });
      D.tasks.forEach((t, k) => T(svg, HX0 - 6, y0 + (k + 0.78) * RH, t, { "text-anchor": "end", "font-size": 12 }));
      const img = el(svg, "image", { x: HX0, y: y0, width: HW, height: HH, preserveAspectRatio: "none",
                                     style: "image-rendering: pixelated" });
      const g = el(svg, "g", {});
      famEnd.slice(0, -1).forEach(k => el(svg, "line", { x1: HX0, x2: HX1, y1: y0 + k * RH, y2: y0 + k * RH,
                                                          stroke: "var(--bg)", "stroke-width": 1.5 }));
      el(svg, "rect", { x: HX0, y: y0, width: HW, height: HH, fill: "none", stroke: "var(--line)" });
      const foot = T(svg, HX0 + HW / 2, y0 + HH + SH + 22, "", { "text-anchor": "middle", "font-size": 16 });
      return { pop, y0, lab, img, g, foot };
    });

    select = i => {
      const p = D.points[i];
      rings.forEach(R => set(R.ring, { cx: R.XY[i][0], cy: R.XY[i][1], opacity: 1 }));
      clear(head);
      if (p !== unc) el(head, "tspan", { "font-weight": 600 }, p.id + "\u2003");
      costs(head, p, unc);
      el(head, "tspan", { fill: "var(--muted)" }, `\u2003·\u2003worst task ${p.acc.toFixed(2)}`);
      panels.forEach(P => {
        const pop = P.pop;
        set(P.img, { href: heatURL(p, pop, nT) });
        strip(P.g, p, pop, HX0, P.y0 + HH + 3, HW, SH, [P.y0, P.y0 + HH]);
        clear(P.lab);
        el(P.lab, "tspan", { fill: COL[pop], "font-weight": 600 }, pop);
        el(P.lab, "tspan", {}, `\u2002${p["n" + pop]} active`);
        el(P.lab, "tspan", { fill: "var(--muted)" }, `\u2003·\u2003seed 0: k = ${p["k" + pop]}, s = ${p["s" + pop].toFixed(2)}`);
        P.foot.textContent = pop === "I" ? "neurons, by group" : "";
      });
    };
    select(D.points.indexOf(unc));
  }

  // ============================================================ slide "Groups of neurons": hover the static maps
  // axes boxes of silhouette_f66.svg (and its _dark twin: same layout), in its viewBox units
  const SIL = { vb: [419.070594, 192.749023], x: [[16.942031, 181.973163], [201.776899, 366.808031]],
                y: [176.309023, 11.277891] };
  // layout of tv_ei_inset_f66.svg (fig_tv_ei_inset.py), in its viewBox units
  const INS = { vb: [177.080586, 78.941386], x0: 10.940586, x1: 175.640586, y0: 10.44, h: 50.716981, sy: 64.443442,
                sh: 4.057358, wspace: 0.07 };

  function setupSil(maps) {
    const D = window.TV_FRONT, slide = maps.closest("section");
    const inset = slide && slide.querySelector(".sil-inset");
    const holder = maps.querySelector("p") || maps;
    if (!D || !inset || !holder.querySelector("img")) return;
    const nT = D.tasks.length;
    holder.style.position = "relative";
    const ov = el(holder, "svg", { viewBox: `0 0 ${SIL.vb[0]} ${SIL.vb[1]}`, preserveAspectRatio: "none",
                                   style: "position: absolute; left: 0; top: 0; width: 100%; height: 100%; overflow: visible" });
    const sy = v => SIL.y[0] + (SIL.y[1] - SIL.y[0]) * (v - D.yl[0]) / (D.yl[1] - D.yl[0]);
    const rings = SIL.x.map(([a, b]) => {
      const sx = v => a + (b - a) * (v - D.xl[0]) / (D.xl[1] - D.xl[0]);
      const XY = D.points.map(p => [sx(p.x), sy(p.y)]);
      const ring = el(ov, "circle", { r: 4.6, fill: "none", stroke: "var(--accent)", "stroke-width": 1.5, opacity: 0,
                                      "pointer-events": "none" });
      hoverArea(ov, { x: a - 5, y: SIL.y[1] - 5, width: b - a + 10, height: SIL.y[0] - SIL.y[1] + 10 }, XY, i => pick(i));
      return { ring, XY };
    });

    // the live inset: same size and layout as the static one, drawn on first pick
    const live = el(inset, "svg", { viewBox: `0 0 ${INS.vb[0]} ${INS.vb[1]}`, width: "100%",
                                    style: "display: none; font-family: 'DejaVu Sans', Verdana, sans-serif" });
    const cap = document.createElement("div");
    cap.className = "sil-inset-cap";
    inset.appendChild(cap);
    const tE = el(live, "text", { y: 8.28, "font-size": 9, "font-weight": 700, fill: COL.E, "text-anchor": "middle" }, "E");
    const tI = el(live, "text", { y: 8.28, "font-size": 9, "font-weight": 700, fill: COL.I, "text-anchor": "middle" }, "I");
    const yc = INS.y0 + INS.h / 2;
    el(live, "text", { x: 0, y: 0, "font-size": 7.5, fill: "var(--muted)", "text-anchor": "middle",
                       transform: `translate(7.14 ${yc}) rotate(-90)` }, "tasks");
    const xlab = el(live, "text", { y: 75.7, "font-size": 7.5, fill: "var(--muted)", "text-anchor": "middle" }, "neurons, by group");
    const imgE = el(live, "image", { y: INS.y0, height: INS.h, preserveAspectRatio: "none", style: "image-rendering: pixelated" });
    const imgI = el(live, "image", { y: INS.y0, height: INS.h, preserveAspectRatio: "none", style: "image-rendering: pixelated" });
    const gE = el(live, "g", {}), gI = el(live, "g", {});
    const cbox = document.createElement("div");                  // s(k) plot, left of the inset (g5_31 seed 0 first)
    cbox.className = "sil-curve";
    inset.appendChild(cbox);
    const all = D.points.flatMap(p => [].concat(p.cE, p.cI)).filter(v => v !== null);   // all 67 seed-0 curves, k = 3-20
    const curve = curvePlot(cbox, 132, 100, [Math.floor(20 * Math.min(...all)) / 20, Math.ceil(20 * Math.max(...all)) / 20]);
    const first = D.points.find(p => p.id === "g5_31");
    if (first) curve(first);

    function pick(i) {
      const p = D.points[i];
      curve(p);
      rings.forEach(R => set(R.ring, { cx: R.XY[i][0], cy: R.XY[i][1], opacity: 1 }));
      // widths as matplotlib's gridspec: ratios nE : max(nI, 0.32 nE), wspace = fraction of the mean axes width
      const wE = p.nE, wI = Math.max(p.nI, 0.32 * p.nE), S = (INS.x1 - INS.x0) / (1 + INS.wspace / 2);
      const WE = S * wE / (wE + wI), WI = S * wI / (wE + wI), xI = INS.x1 - WI;
      set(imgE, { x: INS.x0, width: WE, href: heatURL(p, "E", nT) });
      set(imgI, { x: xI, width: WI, href: heatURL(p, "I", nT) });
      set(tE, { x: INS.x0 + WE / 2 }); set(tI, { x: xI + WI / 2 }); set(xlab, { x: INS.x0 + WE / 2 });
      strip(gE, p, "E", INS.x0, INS.sy, WE, INS.sh);
      strip(gI, p, "I", xI, INS.sy, WI, INS.sh);
      inset.querySelectorAll("img").forEach(m => { m.style.visibility = "hidden"; m.style.position = "absolute"; });
      live.style.display = "block";
      cap.textContent = `${p.id}, seed 0 · E: k = ${p.kE}, s = ${p.sE.toFixed(2)} · I: k = ${p.kI}, s = ${p.sI.toFixed(2)}`;
    }
  }

  function init() {
    document.querySelectorAll(".anim-tvfront").forEach(setupFront);
    document.querySelectorAll(".silgrp-maps[data-tvhover]").forEach(setupSil);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
