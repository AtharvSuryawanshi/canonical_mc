// Rates and synaptic weights across the front (slide "Rates and synaptic weights across the front"): hover (or click) a
// point of the front on the left, its histograms appear on the right: each neuron's mean rate (E, I; silent = below
// 10^-3, given as % in the panel title) and the weight |W|/c of every kept synapse (> 0.01) per type. Line = the point, the 3 networks of
// the point pooled; grey bars = the control, for reference. Data: assets/dist_front_data.js (build_figs.py
// dist_front). SVG, no libraries; all colours are the deck's CSS variables, so key D (dark mode) applies.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Inter, "Segoe UI", -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif';
  const GMIN = 0.2, GMAX = 0.7;                                // map colour: Gini of the E rates
  const VIR = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
  const COL = { E: "var(--E)", I: "var(--I)" };
  const POW = { "-3": "10⁻³", "-2": "0.01", "-1": "0.1", "0": "1", "1": "10" };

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
  const gCol = g => viridis((g - GMIN) / (GMAX - GMIN));
  const sup = v => { const x = Math.pow(10, v); return x >= 0.1 ? x.toFixed(2) : x.toPrecision(2); };
  const minus = s => String(s).replace("-", "−");
  const num = v => v >= 100 ? Math.round(v).toLocaleString("en-US") : v.toFixed(0);
  const pct = v => v === 0 ? "0" : v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2);

  function setup(root) {
    const D = window.DIST_FRONT;
    if (!D) return;
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 620", width: "100%" });
    const XL = D.xl, YL = D.yl, XT = D.xt;
    const ctrl = D.points.find(p => p.name === "Control");

    // ------------------------------------------------------------ left: the front, coloured by the Gini of the E rates
    const X0 = 70, X1 = 350, Y0 = 150, Y1 = 430;
    const sx = v => X0 + (X1 - X0) * (v - XL[0]) / (XL[1] - XL[0]);
    const sy = v => Y1 - (Y1 - Y0) * (v - YL[0]) / (YL[1] - YL[0]);
    txt(svg, (X0 + X1) / 2, Y0 - 32, "the front: hover a point", { "text-anchor": "middle", "font-size": 19, fill: "var(--ink)", "font-weight": 600 });
    el(svg, "rect", { x: X0, y: Y0, width: X1 - X0, height: Y1 - Y0, fill: "none", stroke: "var(--line)" });
    el(svg, "line", { x1: X0, y1: Y1, x2: X1, y2: Y1, stroke: "var(--ax)" });
    el(svg, "line", { x1: X0, y1: Y0, x2: X0, y2: Y1, stroke: "var(--ax)" });
    XT.forEach(v => {
      el(svg, "line", { x1: sx(v), x2: sx(v), y1: Y1, y2: Y1 + 5, stroke: "var(--ax)" });
      txt(svg, sx(v), Y1 + 22, minus(v), { "text-anchor": "middle", "font-size": 16 });
    });
    [-2.5, -2, -1.5].forEach(v => {
      el(svg, "line", { x1: X0 - 5, x2: X0, y1: sy(v), y2: sy(v), stroke: "var(--ax)" });
      txt(svg, X0 - 9, sy(v) + 5, minus(v), { "text-anchor": "end", "font-size": 16 });
    });
    txt(svg, (X0 + X1) / 2, Y1 + 46, "rate cost (log₁₀)", { "text-anchor": "middle", "font-size": 17 });
    txt(svg, X0 - 54, (Y0 + Y1) / 2, "synaptic cost (log₁₀)", { "text-anchor": "middle", "font-size": 17,
                                                               transform: `rotate(-90 ${X0 - 54} ${(Y0 + Y1) / 2})` });
    const CBX = X1 + 14, cbH = Y1 - Y0;
    for (let k = 0; k < 40; k++) el(svg, "rect", { x: CBX, y: Y1 - (k + 1) * cbH / 40, width: 10, height: cbH / 40 + 0.5,
                                                   fill: gCol(GMIN + (GMAX - GMIN) * (k + 0.5) / 40) });
    [0.2, 0.3, 0.4, 0.5, 0.6, 0.7].forEach(g => {
      const y = Y1 - cbH * (g - GMIN) / (GMAX - GMIN);
      el(svg, "line", { x1: CBX + 10, x2: CBX + 14, y1: y, y2: y, stroke: "var(--ax)" });
      txt(svg, CBX + 17, y + 5, g.toFixed(1), { "font-size": 15 });
    });
    const cbt = txt(svg, CBX + 58, (Y0 + Y1) / 2, "", { "text-anchor": "middle", "font-size": 16,
                                                        transform: `rotate(-90 ${CBX + 58} ${(Y0 + Y1) / 2})` });
    el(cbt, "tspan", { fill: "var(--E)" }, "E");
    el(cbt, "tspan", {}, " rates: Gini (0 equal, 1 one neuron)");

    const sel = el(svg, "circle", { r: 12, fill: "none", stroke: "var(--accent)", "stroke-width": 3, opacity: 0 });
    D.points.forEach((p, i) => {
      const cx = sx(p.x), cy = sy(p.y);
      el(svg, "circle", { cx, cy, r: p.name ? 7 : 5, fill: gCol(p.gE), stroke: "var(--ink)",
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

    // ------------------------------------------------------------ right: 3 x 2 histograms of the chosen point
    const head = txt(svg, 870, 24, "", { "text-anchor": "middle", "font-size": 19, fill: "var(--ink)", "font-weight": 600 });
    const sub = txt(svg, 870, 46, "", { "text-anchor": "middle", "font-size": 16 });
    el(svg, "rect", { x: 836, y: 58, width: 18, height: 12, fill: "var(--grey)" });
    txt(svg, 860, 70, "control", { "font-size": 15 });

    const PW = 300, PH = 88, PXs = [535, 905], PYs = [102, 284, 466];
    const specs = [
      { kind: "r", pop: "E", key: "rE" }, { kind: "r", pop: "I", key: "rI" },
      ...D.quads.map(q => ({ kind: "w", q }))];
    const panels = specs.map((s, k) => {
      const px = PXs[k % 2], py = PYs[Math.floor(k / 2)];
      const g = el(svg, "g", {});
      // rates: bins from -3 (silent neurons, below 10^-3, only in the title); weights: bins from -2 (the 0.01 threshold)
      const lo = s.kind === "r" ? D.rate_bins[0] : D.w_bins[0], hi = s.kind === "r" ? D.rate_bins[D.rate_bins.length - 1] : D.w_bins[D.w_bins.length - 1];
      const X = v => px + (v - lo) / (hi - lo) * PW;
      const edges = s.kind === "r" ? D.rate_bins.slice(0, -1).map((v, b) => [v, D.rate_bins[b + 1]])
                                   : D.w_bins.slice(0, -1).map((v, b) => [v, D.w_bins[b + 1]]);
      const t = txt(g, px + PW / 2, py - 10, "", { "text-anchor": "middle", "font-size": 17, fill: "var(--ink)" });
      const send = s.kind === "r" ? s.pop : s.q[0];
      if (s.kind === "r") {
        el(t, "tspan", { fill: COL[s.pop], "font-weight": 600 }, s.pop);
        el(t, "tspan", { "font-weight": 600 }, " rates");
      } else {
        el(t, "tspan", { fill: COL[s.q[0]], "font-weight": 600 }, s.q[0]);
        el(t, "tspan", { "font-weight": 600 }, "→");
        el(t, "tspan", { fill: COL[s.q[1]], "font-weight": 600 }, s.q[1]);
        el(t, "tspan", { "font-weight": 600 }, " weights");
      }
      const tInfo = el(t, "tspan", { fill: "var(--muted)" }, "");
      const bars = edges.map(([a, b]) => el(g, "rect", { x: X(a) + 0.4, width: X(b) - X(a) - 0.8, y: py + PH, height: 0, fill: "var(--grey)" }));
      const path = el(g, "path", { fill: "none", stroke: COL[send], "stroke-width": 2.4, "stroke-linejoin": "round" });
      el(g, "line", { x1: px, x2: px + PW, y1: py + PH, y2: py + PH, stroke: "var(--ax)" });
      el(g, "line", { x1: px, x2: px, y1: py, y2: py + PH, stroke: "var(--ax)" });
      const ticks = s.kind === "r" ? [-3, -2, -1, 0] : [-2, -1, 0, 1];
      ticks.forEach(v => {
        el(g, "line", { x1: X(v), x2: X(v), y1: py + PH, y2: py + PH + 4, stroke: "var(--ax)" });
        txt(g, X(v), py + PH + 19, POW[String(v)], { "text-anchor": "middle", "font-size": 15 });
      });
      if (s.kind === "r") {
        txt(g, px + PW / 2, py + PH + 37, "mean rate over the 20 tasks", { "text-anchor": "middle", "font-size": 15 });
        txt(g, px + PW / 2, py + PH + 54, "(log scale; % below 10⁻³ in the title)", { "text-anchor": "middle", "font-size": 15 });
      } else {
        txt(g, px + PW / 2, py + PH + 37, "|W|/c of kept synapses", { "text-anchor": "middle", "font-size": 15 });
        txt(g, px + PW / 2, py + PH + 54, "(log scale, from the 0.01 cut)", { "text-anchor": "middle", "font-size": 15 });
      }
      el(g, "line", { x1: px - 4, x2: px, y1: py, y2: py, stroke: "var(--ax)" });
      el(g, "line", { x1: px - 4, x2: px, y1: py + PH, y2: py + PH, stroke: "var(--ax)" });
      const yTop = txt(g, px - 7, py + 5, "", { "text-anchor": "end", "font-size": 15 });
      txt(g, px - 7, py + PH + 5, "0", { "text-anchor": "end", "font-size": 15 });
      ["fraction", s.kind === "r" ? "of neurons" : "of synapses"].forEach((line, j) => {
        const lx = px - 66 + 19 * j;
        txt(g, lx, py + PH / 2, line, { "text-anchor": "middle", "font-size": 15, transform: `rotate(-90 ${lx} ${py + PH / 2})` });
      });
      return Object.assign({ X, py, edges, bars, path, tInfo, yTop }, s);
    });

    const hist = (p, P) => (P.kind === "r" ? p[P.key].slice(1) : p[P.q].h).map(v => v / 1e4);   // rates: drop the silent slot
    // control bars once
    panels.forEach(P => { P.c = hist(ctrl, P); });

    function show(i) {
      const p = D.points[i];
      set(sel, { cx: sx(p.x), cy: sy(p.y), opacity: 1 });
      head.textContent = p.name || "a point on the front";
      sub.textContent = `rate cost ${sup(p.x)} · synaptic cost ${sup(p.y)} · ${p.n} networks pooled`;
      panels.forEach(P => {
        const h = hist(p, P);
        const top = Math.max(0.05, Math.ceil(20 * Math.max(...h, ...P.c) * 1.02) / 20);   // y range: next 0.05 up
        const Y = v => P.py + PH - v / top * PH;
        P.yTop.textContent = top.toFixed(2);
        P.c.forEach((v, b) => set(P.bars[b], { y: Y(v), height: P.py + PH - Y(v) }));
        let d = "";
        h.forEach((v, b) => {
          const [a, c] = P.edges[b], x0 = P.X(a), x1 = P.X(c);
          d += `${b ? "L" : "M"} ${x0.toFixed(1)} ${Y(v).toFixed(1)} L ${x1.toFixed(1)} ${Y(v).toFixed(1)} `;
        });
        if (P.kind === "r") {
          P.tInfo.textContent = `   ${pct(p[P.key][0] / 100)}% below 10⁻³ · Gini ${(P.pop === "E" ? p.gE : p.gI).toFixed(2)}`;
          set(P.path, { d, opacity: 1 });
        } else {
          const w = p[P.q];
          P.tInfo.textContent = `   ${num(w.n)} per network (${pct(w.p)}%)`;
          set(P.path, { d, opacity: w.n > 0 ? 1 : 0 });
        }
      });
    }
    let start = 0;
    D.points.forEach((p, i) => { if (p.gE > D.points[start].gE) start = i; });
    show(start);
  }

  function init() { document.querySelectorAll(".anim-distfront").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
