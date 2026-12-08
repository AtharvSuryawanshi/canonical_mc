// Lesion matrices across the front (slide "Lesion matrices across the front"): hover (or click) a point of the front
// on the left, its two 20 x 20 lesion matrices appear on the right (E groups of 10, I groups of 2; mean-clamped; mean
// over the point's seeds). Data: assets/lesion_front_data.js (build_figs.py lesion_front). SVG, no libraries; all
// colours are the deck's CSS variables, so key D (dark mode) applies.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Inter, "Segoe UI", -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif';
  const D0 = window.LESION_FRONT || {};                       // axes from the data (L2 or L1 front), L2 as fallback
  const XL = D0.xl || [-3.25, 0.1], YL = D0.yl || [-2.75, -1.2], XT = D0.xt || [-3, -2, -1, 0];  // log10 rate, synaptic cost
  const CAP = 200;                                             // matrix colour cap: 20 % points (data in 0.1 pts)
  const FMIN = 1, FMAX = 5;                                    // map colour: E family specificity, log scale
  const VIR = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];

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
  function viridis(t) {
    t = Math.min(Math.max(t, 0), 1) * (VIR.length - 1);
    const i = Math.min(Math.floor(t), VIR.length - 2), f = t - i, a = hex(VIR[i]), b = hex(VIR[i + 1]);
    return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
  }
  const specCol = f => viridis(Math.log(Math.max(f, FMIN) / FMIN) / Math.log(FMAX / FMIN));
  const heat = v => `color-mix(in srgb, var(--loss) ${(100 * Math.min(v / CAP, 1)).toFixed(1)}%, var(--bg))`;
  const sup = v => {                                           // 10^v as text, 2 significant digits
    const x = Math.pow(10, v);
    return x >= 0.1 ? x.toFixed(2) : x.toPrecision(2);
  };

  function setup(root) {
    const D = window.LESION_FRONT;
    if (!D) return;
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 520", width: "100%" });
    const nT = D.tasks.length;

    // ------------------------------------------------------------ left: the front, coloured by E family specificity
    const X0 = 70, X1 = 350, Y0 = 96, Y1 = 376;
    const sx = v => X0 + (X1 - X0) * (v - XL[0]) / (XL[1] - XL[0]);
    const sy = v => Y1 - (Y1 - Y0) * (v - YL[0]) / (YL[1] - YL[0]);
    txt(svg, (X0 + X1) / 2, 64, "the front: hover a point", { "text-anchor": "middle", "font-size": 16, fill: "var(--ink)", "font-weight": 600 });
    el(svg, "rect", { x: X0, y: Y0, width: X1 - X0, height: Y1 - Y0, fill: "none", stroke: "var(--line)" });
    el(svg, "line", { x1: X0, y1: Y1, x2: X1, y2: Y1, stroke: "var(--ax)" });
    el(svg, "line", { x1: X0, y1: Y0, x2: X0, y2: Y1, stroke: "var(--ax)" });
    XT.forEach(v => {
      el(svg, "line", { x1: sx(v), x2: sx(v), y1: Y1, y2: Y1 + 5, stroke: "var(--ax)" });
      txt(svg, sx(v), Y1 + 20, String(v).replace("-", "−"), { "text-anchor": "middle", "font-size": 13 });
    });
    [-2.5, -2, -1.5].forEach(v => {
      el(svg, "line", { x1: X0 - 5, x2: X0, y1: sy(v), y2: sy(v), stroke: "var(--ax)" });
      txt(svg, X0 - 9, sy(v) + 4, String(v).replace("-", "−"), { "text-anchor": "end", "font-size": 13 });
    });
    txt(svg, (X0 + X1) / 2, Y1 + 42, "rate cost (log₁₀)", { "text-anchor": "middle", "font-size": 14 });
    txt(svg, X0 - 50, (Y0 + Y1) / 2, "synaptic cost (log₁₀)", { "text-anchor": "middle", "font-size": 14,
                                                               transform: `rotate(-90 ${X0 - 50} ${(Y0 + Y1) / 2})` });
    // colour bar (E family specificity)
    const CBX = X1 + 14, cbH = Y1 - Y0;
    for (let k = 0; k < 40; k++) el(svg, "rect", { x: CBX, y: Y1 - (k + 1) * cbH / 40, width: 10, height: cbH / 40 + 0.5,
                                                   fill: specCol(FMIN * Math.pow(FMAX / FMIN, (k + 0.5) / 40)) });
    [1, 2, 3, 5].forEach(f => {
      const y = Y1 - cbH * Math.log(f / FMIN) / Math.log(FMAX / FMIN);
      el(svg, "line", { x1: CBX + 10, x2: CBX + 14, y1: y, y2: y, stroke: "var(--ax)" });
      txt(svg, CBX + 17, y + 4, `${f}×`, { "font-size": 12 });
    });
    txt(svg, CBX + 50, (Y0 + Y1) / 2, "family specificity, E groups", { "text-anchor": "middle", "font-size": 13,
                                                                        transform: `rotate(-90 ${CBX + 50} ${(Y0 + Y1) / 2})` });

    const sel = el(svg, "circle", { r: 12, fill: "none", stroke: "var(--accent)", "stroke-width": 3, opacity: 0 });
    const dots = D.points.map((p, i) => {
      const cx = sx(p.x), cy = sy(p.y);
      const c = el(svg, "circle", { cx, cy, r: p.name ? 7 : 5, fill: specCol(p.fE), stroke: "var(--ink)",
                                    "stroke-width": p.name ? 1.4 : 0.6, "stroke-opacity": p.name ? 1 : 0.5 });
      return c;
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

    // ------------------------------------------------------------ right: the two matrices of the chosen point
    const head = txt(svg, 852, 30, "", { "text-anchor": "middle", "font-size": 16, fill: "var(--ink)", "font-weight": 600 });
    const sub = txt(svg, 852, 52, "", { "text-anchor": "middle", "font-size": 13.5 });
    const cs = 16, MW = nT * cs, MY = 96;
    const famSpan = []; let b0 = 0;
    D.families.forEach(([name, n]) => { famSpan.push({ name, b0, b1: b0 + n }); b0 += n; });
    const mats = [["E", "E groups (10 neurons)", 495], ["I", "I groups (2 neurons)", 890]].map(([k, title, MX]) => {
      const g = el(svg, "g", {});
      const t = txt(g, MX + MW / 2, MY - 12, title, { "text-anchor": "middle", "font-size": 14.5, fill: "var(--ink)" });
      const cells = [];
      for (let r = 0; r < nT; r++) for (let c = 0; c < nT; c++)
        cells.push(el(g, "rect", { x: MX + c * cs, y: MY + r * cs, width: cs - 0.6, height: cs - 0.6, fill: "var(--bg)" }));
      famSpan.forEach(({ name, b0, b1 }) => {
        el(g, "rect", { x: MX + b0 * cs - 0.8, y: MY + b0 * cs - 0.8, width: (b1 - b0) * cs + 0.4, height: (b1 - b0) * cs + 0.4,
                        fill: "none", stroke: "var(--ink)", "stroke-width": 1.4 });
        txt(g, MX - 6, MY + (b0 + b1) / 2 * cs + 4, name, { "text-anchor": "end", "font-size": 12 });
        txt(g, MX + (b0 + b1) / 2 * cs, MY + MW + 16, name, { "text-anchor": "middle", "font-size": 12 });
      });
      return { k, t, title, cells };
    });
    txt(svg, 495 + MW / 2, MY + MW + 40, "rows: neurons picked on a task · columns: task tested",
        { "text-anchor": "middle", "font-size": 12.5 });
    // matrix colour bar (horizontal, under the I matrix)
    const HX = 890, HY = MY + MW + 30, HW = MW;
    for (let k = 0; k < 40; k++) el(svg, "rect", { x: HX + k * HW / 40, y: HY, width: HW / 40 + 0.5, height: 9, fill: heat(CAP * k / 39) });
    [[0, "0"], [0.5, "−10"], [1, "≤ −20"]].forEach(([f, s]) =>
      txt(svg, HX + f * HW, HY + 24, s, { "text-anchor": f === 0 ? "start" : f === 1 ? "end" : "middle", "font-size": 12 }));
    txt(svg, HX + HW / 2, HY + 42, "accuracy change (% points)", { "text-anchor": "middle", "font-size": 12.5 });

    function show(i) {
      const p = D.points[i];
      set(sel, { cx: sx(p.x), cy: sy(p.y), opacity: 1 });
      head.textContent = p.name || "a point on the front";
      sub.textContent = `rate cost ${sup(p.x)} · synaptic cost ${sup(p.y)} · mean of ${p.n} networks`;
      mats.forEach(m => {
        const v = p[m.k];
        m.cells.forEach((c, j) => set(c, { fill: heat(v[j]) }));
        const f = m.k === "E" ? p.fE : p.fI;
        m.t.textContent = `${m.title} · specificity ${Number.isFinite(f) ? f.toFixed(1) + "×" : "–"}`;
      });
      dots.forEach((d, j) => set(d, { opacity: 1 }));
    }
    const start = D.points.findIndex(p => p.name === "Rate constraint");
    show(start >= 0 ? start : 0);
  }

  function init() { document.querySelectorAll(".anim-lesfront").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
