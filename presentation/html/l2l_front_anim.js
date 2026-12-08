// Like-to-like histograms across the front (slide "Like-to-like histograms across the front"): hover (or click) a point
// of the front on the left, its four histograms appear on the right (E->E, E->I, I->E, I->I): similarity r of two
// neurons' task-variance profiles, grey bars = unconnected pairs, line = connected pairs, each a fraction of its pairs,
// mean over the point's seeds. Data: assets/l2l_front_data.js (build_figs.py l2l_front). The same view for other
// pairwise measures: <div class="anim-l2lfront" data-front="HEBB_FRONT"> reads window.HEBB_FRONT (activity correlation,
// build_figs.py hebb_front), whose xlab / amin / amax set the x label and the map colour range. SVG, no libraries; all
// colours are the deck's CSS variables, so key D (dark mode) applies.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Inter, "Segoe UI", -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif';
  let XL, YL, XT, AMIN, AMAX;                                  // per data set: axes (log10 rate / synaptic cost), map colour range
  let ATICKS;
  // map colour: PuOr centred at 0.5 (no relation = near the background), as the matplotlib front maps (l2l_front_map.py,
  // hebb_front_map.py); purple above 0.5, orange below. Dark mode: the same whiteness/blackness swap as talk_style._dark_cmap.
  const PUOR = ["#7f3b08", "#b25706", "#e08214", "#fcb761", "#fee0b6", "#f6f6f7", "#d8daeb", "#b1aad1", "#8073ac", "#532687", "#2d004b"];
  const DARKBG = [0x1c, 0x1c, 0x1e];
  const COL = { E: "var(--E)", I: "var(--I)" };

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 14, fill: "var(--muted)", "font-family": FONT }, o), s);
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  function puor(t) {                                         // [r, g, b] 0..255
    t = Math.min(Math.max(t, 0), 1) * (PUOR.length - 1);
    const i = Math.min(Math.floor(t), PUOR.length - 2), f = t - i, a = hex(PUOR[i]), b = hex(PUOR[i + 1]);
    return a.map((v, k) => v + (b[k] - v) * f);
  }
  function darkOf(c) {
    const x = c.map(v => v / 255), lo = Math.min(...x), hi = Math.max(...x);
    return x.map((v, k) => (DARKBG[k] / 255 + (v - lo + (1 - hi)) * (1 - DARKBG[k] / 255)) * 255);
  }
  const rgb = c => `rgb(${c.map(v => Math.round(v)).join(",")})`;
  const tOf = a => a < 0.5 ? 0.5 * (a - AMIN) / (0.5 - AMIN) : 0.5 + 0.5 * (a - 0.5) / (AMAX - 0.5);   // two-slope, centre 0.5
  // fill via CSS (style.css .mapcol): light and dark colour carried on the element, key D switches between them
  const aucCol = a => { const c = puor(tOf(a)); return `--cl:${rgb(c)};--cd:${rgb(darkOf(c))}`; };
  const sup = v => { const x = Math.pow(10, v); return x >= 0.1 ? x.toFixed(2) : x.toPrecision(2); };
  const minus = s => String(s).replace("-", "−");

  function setup(root) {
    const D = window[root.dataset.front || "L2L_FRONT"];
    if (!D) return;
    XL = D.xl || [-3.25, 0.1]; YL = D.yl || [-2.75, -1.2]; XT = D.xt || [-3, -2, -1, 0];   // L1 or L2 front, else L2
    AMIN = D.amin ?? 0.4; AMAX = D.amax ?? 0.85;                 // map colour: E->E AUC (default: as l2l_front_map.py)
    ATICKS = D.aticks || [0.4, 0.5, 0.6, 0.7, 0.8];
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 520", width: "100%" });
    const nB = D.bins.length - 1;

    // ------------------------------------------------------------ left: the front, coloured by E->E AUC
    const X0 = 70, X1 = 350, Y0 = 96, Y1 = 376;
    const sx = v => X0 + (X1 - X0) * (v - XL[0]) / (XL[1] - XL[0]);
    const sy = v => Y1 - (Y1 - Y0) * (v - YL[0]) / (YL[1] - YL[0]);
    txt(svg, (X0 + X1) / 2, 64, "the front: hover a point", { "text-anchor": "middle", "font-size": 16, fill: "var(--ink)", "font-weight": 600 });
    el(svg, "rect", { x: X0, y: Y0, width: X1 - X0, height: Y1 - Y0, fill: "none", stroke: "var(--line)" });
    el(svg, "line", { x1: X0, y1: Y1, x2: X1, y2: Y1, stroke: "var(--ax)" });
    el(svg, "line", { x1: X0, y1: Y0, x2: X0, y2: Y1, stroke: "var(--ax)" });
    XT.forEach(v => {
      el(svg, "line", { x1: sx(v), x2: sx(v), y1: Y1, y2: Y1 + 5, stroke: "var(--ax)" });
      txt(svg, sx(v), Y1 + 20, minus(v), { "text-anchor": "middle", "font-size": 13 });
    });
    [-2.5, -2, -1.5].forEach(v => {
      el(svg, "line", { x1: X0 - 5, x2: X0, y1: sy(v), y2: sy(v), stroke: "var(--ax)" });
      txt(svg, X0 - 9, sy(v) + 4, minus(v), { "text-anchor": "end", "font-size": 13 });
    });
    txt(svg, (X0 + X1) / 2, Y1 + 42, "rate cost (log₁₀)", { "text-anchor": "middle", "font-size": 14 });
    txt(svg, X0 - 50, (Y0 + Y1) / 2, "synaptic cost (log₁₀)", { "text-anchor": "middle", "font-size": 14,
                                                               transform: `rotate(-90 ${X0 - 50} ${(Y0 + Y1) / 2})` });
    const CBX = X1 + 14, cbH = Y1 - Y0;
    for (let k = 0; k < 40; k++) el(svg, "rect", { x: CBX, y: Y1 - (k + 1) * cbH / 40, width: 10, height: cbH / 40 + 0.5,
                                                   class: "mapcol", style: aucCol(k < 20 ? AMIN + (0.5 - AMIN) * (k + 0.5) / 20
                                                                                          : 0.5 + (AMAX - 0.5) * (k - 19.5) / 20) });
    ATICKS.filter(a => a >= AMIN - 1e-9 && a <= AMAX + 1e-9).forEach(a => {
      const y = Y1 - cbH * tOf(a);
      el(svg, "line", { x1: CBX + 10, x2: CBX + 14, y1: y, y2: y, stroke: "var(--ax)" });
      txt(svg, CBX + 17, y + 4, a.toFixed(1), { "font-size": 12 });
    });
    const cbt = txt(svg, CBX + 50, (Y0 + Y1) / 2, "", { "text-anchor": "middle", "font-size": 13,
                                                        transform: `rotate(-90 ${CBX + 50} ${(Y0 + Y1) / 2})` });
    el(cbt, "tspan", { fill: "var(--E)" }, "E");
    el(cbt, "tspan", {}, "→");
    el(cbt, "tspan", { fill: "var(--E)" }, "E");
    el(cbt, "tspan", {}, " AUC");

    const sel = el(svg, "circle", { r: 12, fill: "none", stroke: "var(--accent)", "stroke-width": 3, opacity: 0 });
    D.points.forEach((p, i) => {
      const cx = sx(p.x), cy = sy(p.y);
      el(svg, "circle", { cx, cy, r: p.name ? 7 : 5, class: "mapcol", style: aucCol(p.EE.auc), stroke: "var(--ink)",
                          "stroke-width": p.name ? 1.4 : 0.6, "stroke-opacity": p.name ? 1 : 0.5 });
    });

    // anywhere over the map selects the nearest dot (no dead space between dots); off the map the choice stays
    const PXY = D.points.map(p => [sx(p.x), sy(p.y)]), PAD = 10;
    const area = el(svg, "rect", { x: X0 - PAD, y: Y0 - PAD, width: X1 - X0 + 2 * PAD, height: Y1 - Y0 + 2 * PAD,
                                   fill: "transparent", style: "cursor: pointer" });
    let near = -1;
    const pick = e => {
      const m = area.getScreenCTM();
      if (!m) return;
      const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
      let b = 0, bd = Infinity;
      PXY.forEach(([x, y], i) => { const d = (x - q.x) ** 2 + (y - q.y) ** 2; if (d < bd) { bd = d; b = i; } });
      if (b !== near) { near = b; show(b); }
    };
    area.addEventListener("pointermove", pick);
    area.addEventListener("pointerdown", pick);

    // ------------------------------------------------------------ right: 2 x 2 histograms of the chosen point
    const head = txt(svg, 870, 26, "", { "text-anchor": "middle", "font-size": 16, fill: "var(--ink)", "font-weight": 600 });
    const sub = txt(svg, 870, 47, "", { "text-anchor": "middle", "font-size": 13.5 });
    // legend
    el(svg, "rect", { x: 728, y: 64, width: 16, height: 10, fill: "var(--grey)" });
    txt(svg, 750, 74, "unconnected pairs", { "font-size": 13 });
    el(svg, "line", { x1: 892, x2: 910, y1: 69, y2: 69, stroke: "var(--ink)", "stroke-width": 2.6 });
    txt(svg, 916, 74, "connected pairs (colour: sender)", { "font-size": 13 });

    const PW = 300, PH = 128, PXs = [535, 905], PYs = [112, 330];
    const panels = D.quads.map((q, k) => {
      const px = PXs[k % 2], py = PYs[Math.floor(k / 2)];
      const g = el(svg, "g", {});
      const X = r => px + (r + 1) / 2 * PW;
      const t = txt(g, px + PW / 2, py - 10, "", { "text-anchor": "middle", "font-size": 14.5, fill: "var(--ink)" });
      el(t, "tspan", { fill: COL[q[0]], "font-weight": 600 }, q[0]);
      el(t, "tspan", { "font-weight": 600 }, "→");
      el(t, "tspan", { fill: COL[q[1]], "font-weight": 600 }, q[1]);
      const tInfo = el(t, "tspan", { fill: "var(--muted)" }, "");
      const bars = [];
      for (let b = 0; b < nB; b++)
        bars.push(el(g, "rect", { x: X(D.bins[b]) + 0.4, width: X(D.bins[b + 1]) - X(D.bins[b]) - 0.8, y: py + PH, height: 0,
                                  fill: "var(--grey)" }));
      const path = el(g, "path", { fill: "none", stroke: COL[q[0]], "stroke-width": 2.4, "stroke-linejoin": "round" });
      el(g, "line", { x1: px, x2: px + PW, y1: py + PH, y2: py + PH, stroke: "var(--ax)" });
      el(g, "line", { x1: px, x2: px, y1: py, y2: py + PH, stroke: "var(--ax)" });
      [-1, -0.5, 0, 0.5, 1].forEach(v => {
        el(g, "line", { x1: X(v), x2: X(v), y1: py + PH, y2: py + PH + 4, stroke: "var(--ax)" });
        txt(g, X(v), py + PH + 18, minus(v), { "text-anchor": "middle", "font-size": 12 });
      });
      txt(g, px + PW / 2, py + PH + 36, D.xlab || "similarity r of the two task profiles", { "text-anchor": "middle", "font-size": 12.5 });
      el(g, "line", { x1: px - 4, x2: px, y1: py, y2: py, stroke: "var(--ax)" });
      el(g, "line", { x1: px - 4, x2: px, y1: py + PH, y2: py + PH, stroke: "var(--ax)" });
      const yTop = txt(g, px - 7, py + 4, "", { "text-anchor": "end", "font-size": 12 });
      txt(g, px - 7, py + PH + 4, "0", { "text-anchor": "end", "font-size": 12 });
      txt(g, px - 38, py + PH / 2, "fraction of pairs", { "text-anchor": "middle", "font-size": 12.5,
                                                         transform: `rotate(-90 ${px - 38} ${py + PH / 2})` });
      return { q, X, py, bars, path, tInfo, yTop };
    });

    function show(i) {
      const p = D.points[i];
      set(sel, { cx: sx(p.x), cy: sy(p.y), opacity: 1 });
      head.textContent = p.name || "a point on the front";
      sub.textContent = `rate cost ${sup(p.x)} · synaptic cost ${sup(p.y)} · mean of ${p.n} networks`;
      panels.forEach(P => {
        const h = p[P.q], c = h.c.map(v => v / 1e4), u = h.u.map(v => v / 1e4);
        const top = Math.max(0.05, Math.ceil(20 * Math.max(...c, ...u) * 1.02) / 20);  // y range: next 0.05 up
        const Y = v => P.py + PH - v / top * PH;
        P.yTop.textContent = top.toFixed(2);
        u.forEach((v, b) => set(P.bars[b], { y: Y(v), height: P.py + PH - Y(v) }));
        let d = "";
        c.forEach((v, b) => {
          const x0 = P.X(D.bins[b]), x1 = P.X(D.bins[b + 1]);
          d += `${b ? "L" : "M"} ${x0.toFixed(1)} ${Y(v).toFixed(1)} L ${x1.toFixed(1)} ${Y(v).toFixed(1)} `;
        });
        set(P.path, { d, opacity: h.p > 0 ? 1 : 0 });
        const auc = Number.isFinite(h.auc) ? h.auc.toFixed(2) : "–";
        P.tInfo.textContent = `   AUC ${auc} · ${h.p < 1 ? h.p.toFixed(1) : Math.round(h.p)}% of pairs connected`;
      });
    }
    const start = D.points.findIndex(p => p.name === "Synaptic constraint");
    show(start >= 0 ? start : 0);
  }

  function init() { document.querySelectorAll(".anim-l2lfront").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
