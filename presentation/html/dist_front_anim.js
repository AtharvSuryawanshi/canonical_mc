// Rates and synaptic weights across the front (slide "Trends across the front: rates and synaptic weights"). Left: the
// front twice, top coloured by the Gini coefficient of the mean rates of all neurons (E and I pooled), bottom by the
// Gini of |W|/c of all kept synapses (the four types pooled); 5-seed means (gR, gW). Hover (or click) the top map: the
// rate histograms (top right) show that point; hover the bottom map: the weight histograms (bottom right) show that
// point. Histograms: each neuron's mean rate (E, I; silent = below 10^-3, as % in the panel title) and |W|/c of every
// kept synapse (> 0.01) per type; line = the point, its networks pooled; grey bars = the unconstrained networks. Data:
// assets/dist_front_data_f66.js (build_figs.py dist_front); behind the points of each map its colour field, interpolated
// between them as in the static front maps (fieldR / fieldW), faded towards the background. SVG, no libraries; colours are the deck's CSS variables
// (and the viridis map below), so key D (dark mode) applies.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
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
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 15, fill: "var(--muted)", "font-family": FONT }, o), s);
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  function viridis(t) {
    t = Math.min(Math.max(t, 0), 1) * (VIR.length - 1);
    const i = Math.min(Math.floor(t), VIR.length - 2), f = t - i, a = hex(VIR[i]), b = hex(VIR[i + 1]);
    return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
  }
  // interpolated colour field behind a map (build_figs.py front_field, as the static front maps): grid values in
  // thousandths, null = outside the points' hull; drawn on a canvas, placed as an SVG image at 40% opacity (blends
  // towards the background in light and dark mode)
  function field(parent, F, sx, sy, colOf) {
    const [x0, x1, nx] = F.xs, [y0, y1, ny] = F.ys;
    const cv = document.createElement("canvas");
    cv.width = nx; cv.height = ny;
    const ctx = cv.getContext("2d"), im = ctx.createImageData(nx, ny);
    F.v.forEach((v, k) => {
      if (v === null) return;
      const c = colOf(v / 1000), o = 4 * ((ny - 1 - Math.floor(k / nx)) * nx + k % nx);   // rows: y low -> high
      im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255;
    });
    ctx.putImageData(im, 0, 0);
    const dx = (sx(x1) - sx(x0)) / (nx - 1), dy = (sy(y0) - sy(y1)) / (ny - 1);
    return el(parent, "image", { href: cv.toDataURL(), x: sx(x0) - dx / 2, y: sy(y1) - dy / 2, width: dx * nx,
                                 height: dy * ny, opacity: 0.4, preserveAspectRatio: "none" });
  }
  const sup = v => { const x = Math.pow(10, v); return x >= 0.1 ? x.toFixed(2) : x.toPrecision(2); };
  const num = v => v >= 100 ? Math.round(v).toLocaleString("en-US") : v.toFixed(0);
  const pct = v => v === 0 ? "0" : v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2);

  function setup(root) {
    const D = window.DIST_FRONT;
    if (!D) return;
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 622", width: "100%", style: "display: block; max-height: 604px; margin: 38px auto 0" });
    const XL = D.xl, YL = D.yl;
    const ctrl = D.points.find(p => p.name === "Control");

    // ------------------------------------------------------------ left: two maps of the front, coloured by a Gini
    const MX0 = 92, MX1 = 312, MS = 190;                         // map x range; map height
    const sx = v => MX0 + (MX1 - MX0) * (v - XL[0]) / (XL[1] - XL[0]);
    const PXY = D.points.map(p => sx(p.x));

    function map(Y0, key, label, onPick) {
      const Y1 = Y0 + MS;
      const sy = v => Y1 - (Y1 - Y0) * (v - YL[0]) / (YL[1] - YL[0]);
      const vals = D.points.map(p => p[key]);
      const lo = Math.floor(20 * Math.min(...vals)) / 20, hi = Math.ceil(20 * Math.max(...vals)) / 20;
      const col = g => viridis((g - lo) / (hi - lo));
      field(svg, D["field" + key[1]], sx, sy, g => viridis((g - lo) / (hi - lo)).slice(4, -1).split(",").map(Number));
      el(svg, "rect", { x: MX0, y: Y0, width: MX1 - MX0, height: MS, fill: "none", stroke: "var(--line)" });
      cmcCostArrows(svg, MX0, MX1, Y0, Y1, { fs: 19, short: true });
      const order = D.points.map((p, i) => i).sort((a, b) => (D.points[a].name ? 1 : 0) - (D.points[b].name ? 1 : 0));
      order.forEach(i => {
        const p = D.points[i];
        el(svg, "circle", { cx: sx(p.x), cy: sy(p.y), r: p.name ? 7.5 : 5.5, fill: col(p[key]), stroke: "var(--ink)", "stroke-width": 0.8 });
      });
      const ring = el(svg, "circle", { r: 11, fill: "none", stroke: "var(--accent)", "stroke-width": 3, opacity: 0 });
      // colour bar
      const CX = MX1 + 22, CW = 14, NB = 40;
      for (let b = 0; b < NB; b++)
        el(svg, "rect", { x: CX, y: Y1 - (b + 1) * MS / NB, width: CW, height: MS / NB + 0.6, fill: viridis((b + 0.5) / NB), stroke: "none" });
      el(svg, "rect", { x: CX, y: Y0, width: CW, height: MS, fill: "none", stroke: "var(--ax)", "stroke-width": 0.8 });
      [lo, (lo + hi) / 2, hi].forEach(v => {
        const y = Y1 - (v - lo) / (hi - lo) * MS;
        el(svg, "line", { x1: CX + CW, x2: CX + CW + 4, y1: y, y2: y, stroke: "var(--ax)" });
        txt(svg, CX + CW + 7, y + 5, v.toFixed(2), { "font-size": 15 });
      });
      const lx = CX + CW + 54, ly = Y0 + MS / 2;
      txt(svg, lx, ly, label, { "text-anchor": "middle", "font-size": 18, fill: "var(--ink)", transform: `rotate(-90 ${lx} ${ly})` });
      // anywhere over the map selects the nearest dot; off the map the choice stays
      const XY = D.points.map((p, i) => [PXY[i], sy(p.y)]), PAD = 10;
      const area = el(svg, "rect", { x: MX0 - PAD, y: Y0 - PAD, width: MX1 - MX0 + 2 * PAD, height: MS + 2 * PAD,
                                     fill: "transparent", style: "cursor: pointer" });
      let near = -1;
      const pick = e => {
        const m = area.getScreenCTM();
        if (!m) return;
        const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
        let b = 0, bd = Infinity;
        XY.forEach(([x, y], i) => { const d = (x - q.x) ** 2 + (y - q.y) ** 2; if (d < bd) { bd = d; b = i; } });
        if (b !== near) { near = b; select(b); }
      };
      area.addEventListener("pointermove", pick);
      area.addEventListener("pointerdown", pick);
      function select(i) { near = i; set(ring, { cx: XY[i][0], cy: XY[i][1], opacity: 1 }); onPick(i); }
      return select;
    }

    // ------------------------------------------------------------ right: rate histograms (top), weight histograms (bottom)
    const HX0 = 500, HX1 = 1215, PW = 300, PXs = [HX0, HX1 - PW];
    function heading(y, what) {
      const t = txt(svg, HX0 - 70, y, "", { "font-size": 19, fill: "var(--ink)" });
      el(t, "tspan", { "font-weight": 600 }, what);
      const rest = el(t, "tspan", { fill: "var(--muted)" }, "");
      return (p) => {
        rest.textContent = "";
        while (rest.firstChild) rest.removeChild(rest.firstChild);
        if (p.name === "Control") { rest.appendChild(document.createTextNode("\u2003unconstrained")); return; }
        rest.appendChild(document.createTextNode("\u2003C"));
        el(rest, "tspan", { "baseline-shift": "sub", "font-size": "70%" }, "rate");
        rest.appendChild(document.createTextNode(` ${sup(p.x)} · C`));
        el(rest, "tspan", { "baseline-shift": "sub", "font-size": "70%" }, "syn");
        rest.appendChild(document.createTextNode(` ${sup(p.y)}`));
      };
    }
    el(svg, "rect", { x: HX1 - 118, y: 10, width: 18, height: 12, fill: "var(--grey)" });
    txt(svg, HX1 - 94, 22, "unconstrained", { "font-size": 15 });

    function panel(s, px, py, PH) {
      const g = el(svg, "g", {});
      const B = s.kind === "r" ? D.rate_bins : D.w_bins, lo = B[0], hi = B[B.length - 1];
      const X = v => px + (v - lo) / (hi - lo) * PW;
      const edges = B.slice(0, -1).map((v, b) => [v, B[b + 1]]);
      const t = txt(g, px + PW / 2, py - 10, "", { "text-anchor": "middle", "font-size": 17, fill: "var(--ink)" });
      const send = s.kind === "r" ? s.pop : s.q[0];
      if (s.kind === "r") {
        el(t, "tspan", { fill: COL[s.pop], "font-weight": 600 }, s.pop);
        el(t, "tspan", { "font-weight": 600 }, " rates");
      } else {
        el(t, "tspan", { fill: COL[s.q[0]], "font-weight": 600 }, s.q[0]);
        el(t, "tspan", { "font-weight": 600 }, "→");
        el(t, "tspan", { fill: COL[s.q[1]], "font-weight": 600 }, s.q[1]);
      }
      const tInfo = el(t, "tspan", { fill: "var(--muted)" }, "");
      const bars = edges.map(([a, b]) => el(g, "rect", { x: X(a) + 0.4, width: X(b) - X(a) - 0.8, y: py + PH, height: 0, fill: "var(--grey)" }));
      const path = el(g, "path", { fill: "none", stroke: COL[send], "stroke-width": 2.4, "stroke-linejoin": "round" });
      el(g, "line", { x1: px, x2: px + PW, y1: py + PH, y2: py + PH, stroke: "var(--ax)" });
      el(g, "line", { x1: px, x2: px, y1: py, y2: py + PH, stroke: "var(--ax)" });
      (s.kind === "r" ? [-3, -2, -1, 0] : [-2, -1, 0, 1]).forEach(v => {
        el(g, "line", { x1: X(v), x2: X(v), y1: py + PH, y2: py + PH + 4, stroke: "var(--ax)" });
        txt(g, X(v), py + PH + 19, POW[String(v)], { "text-anchor": "middle" });
      });
      txt(g, px + PW / 2, py + PH + 38, s.kind === "r" ? "mean rate (log scale)" : "|W|/c of kept synapses (log scale)",
          { "text-anchor": "middle" });
      el(g, "line", { x1: px - 4, x2: px, y1: py, y2: py, stroke: "var(--ax)" });
      el(g, "line", { x1: px - 4, x2: px, y1: py + PH, y2: py + PH, stroke: "var(--ax)" });
      const yTop = txt(g, px - 7, py + 5, "", { "text-anchor": "end" });
      txt(g, px - 7, py + PH + 5, "0", { "text-anchor": "end" });
      const lx = px - 48;
      txt(g, lx, py + PH / 2, "fraction", { "text-anchor": "middle", transform: `rotate(-90 ${lx} ${py + PH / 2})` });
      const P = Object.assign({ X, py, PH, edges, bars, path, tInfo, yTop }, s);
      P.c = hist(ctrl, P);
      return P;
    }
    const hist = (p, P) => (P.kind === "r" ? p[P.key].slice(1) : p[P.q].h).map(v => v / 1e4);   // rates: drop the silent slot

    function draw(P, p) {
      const h = hist(p, P), PH = P.PH;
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
        P.tInfo.textContent = `   ${pct(p[P.key][0] / 100)}% below 10⁻³`;
        set(P.path, { d, opacity: 1 });
      } else {
        const w = p[P.q];
        P.tInfo.textContent = `   ${num(w.n)} per network (${pct(w.p)}%)`;
        set(P.path, { d, opacity: w.n > 0 ? 1 : 0 });
      }
    }

    // rows: rates 26..216 (map) / histograms 72..172; weights 362..552 (map) / histograms 318..408, 484..574
    const headR = heading(22, "Rates"), headW = heading(272, "Synaptic weights");
    const rateP = [{ kind: "r", pop: "E", key: "rE" }, { kind: "r", pop: "I", key: "rI" }]
      .map((s, k) => panel(s, PXs[k], 72, 100));
    const wP = D.quads.map((q, k) => panel({ kind: "w", q }, PXs[k % 2], [318, 484][Math.floor(k / 2)], 90));

    const selR = map(26, "gR", "Gini (rates)", i => { headR(D.points[i]); rateP.forEach(P => draw(P, D.points[i])); });
    const selW = map(362, "gW", "Gini (weights)", i => { headW(D.points[i]); wP.forEach(P => draw(P, D.points[i])); });

    let start = 0;
    D.points.forEach((p, i) => { if (p.gE > D.points[start].gE) start = i; });
    selR(start);
    selW(start);
  }

  function init() { document.querySelectorAll(".anim-distfront").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
