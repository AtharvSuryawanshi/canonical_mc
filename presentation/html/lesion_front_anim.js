// Lesion matrices across the front (slide "Lesion matrices across the front"): hover (or click) a point of the front
// on the left, its two 20 x 20 lesion matrices appear on the right (E groups of 10, I groups of 2; mean-clamped; mean
// over the point's seeds). Entry = SPECIFIC loss (2026-12-16): the top group's loss on the tested task minus the mean
// loss of the 20 random groups of the same size on that task (data keys Es / Is; absolute E / I kept in the data), so
// it can be negative: diverging scale, white at 0, --loss red = more loss than random groups, --gain blue = less.
// Tasks ordered by Yang's five families: family blocks framed on the diagonal, separator lines
// between the blocks, family brackets outside the task names (as the lesion explainer). Under the map: the chosen
// point's mean specific loss on the rest of the clamped task's family vs on the other families. Data:
// assets/lesion_front_data_f66.js (build_figs.py lesion_front). SVG, no libraries; all colours are the deck's CSS
// variables, so key D (dark mode) applies.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const D0 = window.LESION_FRONT || {};                       // axes from the data (L2 or L1 front), L2 as fallback
  const XL = D0.xl || [-3.25, 0.1], YL = D0.yl || [-2.75, -1.2], XT = D0.xt || [-3, -2, -1, 0];  // log10 rate, synaptic cost
  const CAP = 200;                                             // matrix colour cap: ±20 % points (data in 0.1 pts)
  const KEY = { E: "Es", I: "Is" };                            // specific loss (top group - random groups)
  const INK = "var(--ink)", MUTED = "var(--muted)", AX = "var(--ax)", GREY = "var(--grey)";

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 14, fill: MUTED, "font-family": FONT }, o), s);
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const heat = v => `color-mix(in srgb, var(${v < 0 ? "--gain" : "--loss"}) ${(100 * Math.min(Math.abs(v) / CAP, 1)).toFixed(1)}%, var(--bg))`;
  const vtitle = (p, x, y, s, o) => txt(p, x, y, s, Object.assign({ "text-anchor": "middle", "font-size": 13,
                                                                     transform: `rotate(-90 ${x} ${y})` }, o));
  const sup = v => {                                           // 10^v as text, 2 significant digits
    const x = Math.pow(10, v);
    return x >= 0.1 ? x.toFixed(2) : x.toPrecision(2);
  };

  function setup(root) {
    const D = window.LESION_FRONT;
    if (!D) return;
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 612", width: "100%" });
    const nT = D.tasks.length;
    const famSpan = [];                                        // [name, first task, end] in the deck's task order
    D.families.forEach(([name, n]) => { const b0 = famSpan.length ? famSpan[famSpan.length - 1][2] : 0; famSpan.push([name, b0, b0 + n]); });
    const fam = D.tasks.map((_, t) => famSpan.findIndex(([, b0, b1]) => t >= b0 && t < b1));

    // ------------------------------------------------------------ left: the front (only for picking a point)
    const X0 = 58, X1 = 270, Y0 = 112, Y1 = 324;
    const sx = v => X0 + (X1 - X0) * (v - XL[0]) / (XL[1] - XL[0]);
    const sy = v => Y1 - (Y1 - Y0) * (v - YL[0]) / (YL[1] - YL[0]);
    txt(svg, (X0 + X1) / 2, 68, "the front: hover a point", { "text-anchor": "middle", "font-size": 15, fill: INK, "font-weight": 600 });
    el(svg, "rect", { x: X0, y: Y0, width: X1 - X0, height: Y1 - Y0, fill: "none", stroke: "var(--line)" });
    el(svg, "line", { x1: X0, y1: Y1, x2: X1, y2: Y1, stroke: AX });
    el(svg, "line", { x1: X0, y1: Y0, x2: X0, y2: Y1, stroke: AX });
    cmcCostArrows(svg, X0, X1, Y0, Y1, { fs: 14, short: true });

    const sel = el(svg, "circle", { r: 11, fill: "none", stroke: "var(--accent)", "stroke-width": 3, opacity: 0 });
    D.points.forEach(p => el(svg, "circle", { cx: sx(p.x), cy: sy(p.y), r: p.name ? 6.5 : 5, fill: p.name ? INK : "var(--grey)",
                                              stroke: INK, "stroke-width": 0.6, "stroke-opacity": 0.5 }));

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

    // under the map: the chosen point's mean loss by family (filled in by show)
    const FK = Y1 + 70;
    txt(svg, X0 - 46, FK, "specific loss of the 20 groups", { "font-size": 13.5, fill: INK, "font-weight": 600 });
    txt(svg, X0 + 120, FK + 24, "E groups", { "font-size": 13, "text-anchor": "end" });
    txt(svg, X0 + 200, FK + 24, "I groups", { "font-size": 13, "text-anchor": "end" });
    const famRows = [["rest of its family", "same"], ["other families", "other"]].map(([lab, k], i) => {
      const y = FK + 48 + i * 22;
      txt(svg, X0 - 46, y, lab, { "font-size": 13, fill: INK });
      return { k, e: txt(svg, X0 + 120, y, "", { "font-size": 14, fill: k === "same" ? "var(--loss)" : INK, "font-weight": 600, "text-anchor": "end" }),
               i: txt(svg, X0 + 200, y, "", { "font-size": 14, fill: k === "same" ? "var(--loss)" : INK, "font-weight": 600, "text-anchor": "end" }) };
    });
    const famMean = v => {                                     // v: 400 values, 0.1 % points; rows = clamped task
      const r = { same: 0, other: 0 };
      for (let a = 0; a < nT; a++) {
        let s0 = 0, n0 = 0, s1 = 0, n1 = 0;
        for (let t = 0; t < nT; t++) {
          if (t === a) continue;
          if (fam[t] === fam[a]) { s0 += v[a * nT + t]; n0++; } else { s1 += v[a * nT + t]; n1++; }
        }
        r.same += s0 / n0 / nT; r.other += s1 / n1 / nT;
      }
      return r;
    };

    // ------------------------------------------------------------ right: the two matrices of the chosen point
    const cs = 16.2, MW = nT * cs, MY = 100, MXE = 465, MXI = MXE + MW + 22;
    const MC = (MXE + MXI + MW) / 2;
    const head = txt(svg, MC, 24, "", { "text-anchor": "middle", "font-size": 16, fill: INK, "font-weight": 600 });
    const sub = txt(svg, MC, 44, "", { "text-anchor": "middle", "font-size": 13.5 });
    const mats = [["E", "E groups (10 neurons)", MXE], ["I", "I groups (2 neurons)", MXI]].map(([k, title, MX]) => {
      const g = el(svg, "g", {});
      txt(g, MX + MW / 2, MY - 14, title, { "text-anchor": "middle", "font-size": 14.5, fill: INK, "font-weight": 600 });
      const cells = [];
      for (let r = 0; r < nT; r++) for (let c = 0; c < nT; c++)
        cells.push(el(g, "rect", { x: MX + c * cs, y: MY + r * cs, width: cs - 1, height: cs - 1, fill: "var(--bg)" }));
      famSpan.slice(1).forEach(([, b0]) => {                  // separators between the family blocks
        el(g, "line", { x1: MX + b0 * cs - 0.5, x2: MX + b0 * cs - 0.5, y1: MY - 2, y2: MY + MW + 1, stroke: MUTED, "stroke-width": 0.8 });
        el(g, "line", { x1: MX - 2, x2: MX + MW + 1, y1: MY + b0 * cs - 0.5, y2: MY + b0 * cs - 0.5, stroke: MUTED, "stroke-width": 0.8 });
      });
      famSpan.forEach(([name, b0, b1]) => {                    // diagonal blocks; family brackets under the column names
        el(g, "rect", { x: MX + b0 * cs - 1, y: MY + b0 * cs - 1, width: (b1 - b0) * cs + 1, height: (b1 - b0) * cs + 1,
                        fill: "none", stroke: INK, "stroke-width": 1.8 });
        const x0 = MX + b0 * cs + 1, x1 = MX + b1 * cs - 2;
        el(g, "path", { d: `M ${x0} ${MY + MW + 96} v 4 H ${x1} v -4`, fill: "none", stroke: GREY, "stroke-width": 1.2 });
        txt(g, (x0 + x1) / 2, MY + MW + 116, name, { "text-anchor": "middle", "font-size": 12.5, fill: INK });
      });
      D.tasks.forEach((name, c) => {                           // columns: task name below
        const xc = MX + c * cs + cs / 2 - 0.5;
        txt(g, xc + 4, MY + MW + 6, name, { "text-anchor": "end", "font-size": 12,
                                            transform: `rotate(-90 ${xc + 4} ${MY + MW + 6})` });
      });
      return { k, cells, MX, g };
    });
    D.tasks.forEach((name, r) => {                             // rows (left of the E matrix): task name, family bracket
      txt(svg, MXE - 6, MY + r * cs + cs / 2 + 3.5, name, { "text-anchor": "end", "font-size": 12 });
    });
    famSpan.forEach(([name, b0, b1]) => {
      const y0 = MY + b0 * cs + 1, y1 = MY + b1 * cs - 2;
      el(svg, "path", { d: `M ${MXE - 96} ${y0} h -4 V ${y1} h 4`, fill: "none", stroke: GREY, "stroke-width": 1.2 });
      txt(svg, MXE - 106, (y0 + y1) / 2 + 4, name, { "text-anchor": "end", "font-size": 12.5, fill: INK });
    });
    vtitle(svg, MXE - 176, MY + MW / 2, "neurons picked on task (row)");
    txt(svg, MC, MY + MW + 140, "tested task (column)", { "text-anchor": "middle", "font-size": 13 });
    // matrix colour bar (vertical, right of the I matrix): more loss than random groups on top, less at the bottom
    const CBX = MXI + MW + 12;
    for (let k = 0; k < 40; k++) el(svg, "rect", { x: CBX, y: MY + k * MW / 40, width: 10, height: MW / 40 + 0.5,
                                                   fill: heat(CAP * (1 - 2 * k / 39)) });
    [[0, "≥ 20"], [0.25, "10"], [0.5, "0"], [0.75, "−10"], [1, "≤ −20"]].forEach(([f, s]) => {
      el(svg, "line", { x1: CBX + 10, x2: CBX + 14, y1: MY + f * MW, y2: MY + f * MW, stroke: AX });
      txt(svg, CBX + 17, MY + f * MW + 4, s, { "font-size": 12 });
    });
    vtitle(svg, CBX + 60, MY + MW / 2, "specific loss (% points)",
           { "font-size": 12.5 });

    function show(i) {
      const p = D.points[i];
      set(sel, { cx: sx(p.x), cy: sy(p.y), opacity: 1 });
      head.textContent = (p.name || `front point ${p.key}`).replace(/^control/, "unconstrained");
      sub.textContent = `rate cost ${sup(p.x)} · synaptic cost ${sup(p.y)} · mean of ${p.n} networks`;
      mats.forEach(m => { const v = p[KEY[m.k]]; m.cells.forEach((c, j) => set(c, { fill: heat(v[j]) })); });
      const fe = famMean(p[KEY.E]), fi = famMean(p[KEY.I]);
      const num = v => (v < 0 ? "−" : "") + Math.abs(v / 10).toFixed(1);
      famRows.forEach(r => { r.e.textContent = num(fe[r.k]); r.i.textContent = num(fi[r.k]); });
    }
    const start = D.points.findIndex(p => /^control/.test(p.name));    // start at the unconstrained network
    show(start >= 0 ? start : 0);
  }

  function init() { document.querySelectorAll(".anim-lesfront").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
