// Lesion matrices across the front (slide "Lesion matrices across the front"): hover (or click) a point of the front
// on the left, its two 20 x 20 lesion matrices appear on the right (E groups of 10, I groups of 2; mean-clamped; mean
// over the point's seeds). Marks as on slide 42: task names and functional-unit dots on rows and columns; frame width =
// number of units the two tasks share (1, 2, 3+; off the diagonal), small grey cross = none. Data:
// assets/lesion_front_data.js (build_figs.py lesion_front). SVG, no libraries; all colours are the deck's CSS
// variables, so key D (dark mode) applies.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Inter, "Segoe UI", -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif';
  const D0 = window.LESION_FRONT || {};                       // axes from the data (L2 or L1 front), L2 as fallback
  const XL = D0.xl || [-3.25, 0.1], YL = D0.yl || [-2.75, -1.2], XT = D0.xt || [-3, -2, -1, 0];  // log10 rate, synaptic cost
  const CAP = 200;                                             // matrix colour cap: 20 % points (data in 0.1 pts)
  const INK = "var(--ink)", MUTED = "var(--muted)", AX = "var(--ax)";
  const UNAME = { single: "one stimulus", anti: "anti", rt: "RT (no go cue)", memory: "memory", dm: "DM", mod1: "ring 1",
                  mod2: "ring 2", ctx: "context", multi: "multisensory", match: "match", category: "category",
                  nonmatch: "non-match" };

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 14, fill: MUTED, "font-family": FONT }, o), s);
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const heat = v => `color-mix(in srgb, var(--loss) ${(100 * Math.min(Math.max(v, 0) / CAP, 1)).toFixed(1)}%, var(--bg))`;
  const ucol = u => `var(--u-${u})`;
  const cross = (g, cx, cy, h, w) => el(g, "path", { d: `M${cx - h},${cy - h}L${cx + h},${cy + h}M${cx - h},${cy + h}L${cx + h},${cy - h}`,
                                                     stroke: MUTED, "stroke-width": w || 1.2, fill: "none" });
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
    const nT = D.tasks.length, S = D.S;
    const spec = root.dataset.kind === "specific";             // data-kind="specific": specific loss = top 10 - random 10
    const KEY = spec ? { E: "Es", I: "Is" } : { E: "E", I: "I" };
    // specific loss can be negative (the task's group hurts less than random groups): diverging scale, white at 0,
    // red = more loss than random, blue = less
    const col = v => (spec && v < 0 ? `color-mix(in srgb, var(--gain) ${(100 * Math.min(-v / CAP, 1)).toFixed(1)}%, var(--bg))`
                                    : heat(v));

    // ------------------------------------------------------------ left: the front (only for picking a point)
    const X0 = 64, X1 = 290, Y0 = 112, Y1 = 338;
    const sx = v => X0 + (X1 - X0) * (v - XL[0]) / (XL[1] - XL[0]);
    const sy = v => Y1 - (Y1 - Y0) * (v - YL[0]) / (YL[1] - YL[0]);
    txt(svg, (X0 + X1) / 2, 68, "the front: hover a point", { "text-anchor": "middle", "font-size": 15, fill: INK, "font-weight": 600 });
    el(svg, "rect", { x: X0, y: Y0, width: X1 - X0, height: Y1 - Y0, fill: "none", stroke: "var(--line)" });
    el(svg, "line", { x1: X0, y1: Y1, x2: X1, y2: Y1, stroke: AX });
    el(svg, "line", { x1: X0, y1: Y0, x2: X0, y2: Y1, stroke: AX });
    XT.forEach(v => {
      el(svg, "line", { x1: sx(v), x2: sx(v), y1: Y1, y2: Y1 + 5, stroke: AX });
      txt(svg, sx(v), Y1 + 20, String(v).replace("-", "−"), { "text-anchor": "middle", "font-size": 13 });
    });
    [-2.5, -2, -1.5].forEach(v => {
      el(svg, "line", { x1: X0 - 5, x2: X0, y1: sy(v), y2: sy(v), stroke: AX });
      txt(svg, X0 - 9, sy(v) + 4, String(v).replace("-", "−"), { "text-anchor": "end", "font-size": 13 });
    });
    txt(svg, (X0 + X1) / 2, Y1 + 42, "rate cost (log₁₀)", { "text-anchor": "middle", "font-size": 14 });
    vtitle(svg, X0 - 46, (Y0 + Y1) / 2, "synaptic cost (log₁₀)", { "font-size": 14 });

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

    // frame key, under the map
    const FK = Y1 + 86;
    txt(svg, X0 - 46, FK, "units the two tasks share", { "font-size": 13, fill: INK, "font-weight": 600 });
    cross(svg, X0 - 39.5, FK + 18, 3);
    txt(svg, X0 - 24, FK + 22.5, "none", { "font-size": 13, fill: INK });
    [[1, "1"], [2, "2"], [3, "3 or more"]].forEach(([w, s], i) => {
      const y = FK + 37 + i * 20;
      el(svg, "rect", { x: X0 - 46 + w / 2, y: y - 6.5 + w / 2, width: 13 - w, height: 13 - w, fill: "none", stroke: INK, "stroke-width": w });
      txt(svg, X0 - 24, y + 4.5, s, { "font-size": 13, fill: INK });
    });

    // ------------------------------------------------------------ right: the two matrices of the chosen point
    const cs = 16.2, MW = nT * cs, MY = 112, MXE = 465, MXI = MXE + MW + 22;
    const MC = (MXE + MXI + MW) / 2;
    const head = txt(svg, MC, 24, "", { "text-anchor": "middle", "font-size": 16, fill: INK, "font-weight": 600 });
    const sub = txt(svg, MC, 44, "", { "text-anchor": "middle", "font-size": 13.5 });
    const marks = g => {                                       // shared-unit marks, the same for both matrices
      S.forEach((row, r) => row.forEach((s, c) => {
        if (r === c) return;
        const x = g.MX + c * cs, y = MY + r * cs;
        if (s === 0) cross(g.g, x + cs / 2 - 0.5, y + cs / 2 - 0.5, 2);
        else {
          const w = Math.min(s, 3);
          el(g.g, "rect", { x: x + w / 2, y: y + w / 2, width: cs - 1 - w, height: cs - 1 - w, fill: "none", stroke: INK,
                            "stroke-width": w });
        }
      }));
    };
    const mats = [["E", "E groups (10 neurons)", MXE], ["I", "I groups (2 neurons)", MXI]].map(([k, title, MX]) => {
      const g = el(svg, "g", {});
      txt(g, MX + MW / 2, MY - 46, title, { "text-anchor": "middle", "font-size": 14.5, fill: INK, "font-weight": 600 });
      const cells = [];
      for (let r = 0; r < nT; r++) for (let c = 0; c < nT; c++)
        cells.push(el(g, "rect", { x: MX + c * cs, y: MY + r * cs, width: cs - 1, height: cs - 1, fill: "var(--bg)" }));
      D.units.forEach((us, c) => {                             // columns: unit dots on top, task name below
        const xc = MX + c * cs + cs / 2 - 0.5;
        us.forEach((u, k) => el(g, "circle", { cx: xc, cy: MY - 7 - k * 6.5, r: 2.5, fill: ucol(u) }));
        txt(g, xc + 4, MY + MW + 6, D.tasks[c], { "text-anchor": "end", "font-size": 12,
                                                  transform: `rotate(-90 ${xc + 4} ${MY + MW + 6})` });
      });
      const m = { k, cells, MX, g };
      marks(m);
      return m;
    });
    D.units.forEach((us, r) => {                               // rows (left of the E matrix): unit dots and task name
      const yc = MY + r * cs + cs / 2 - 0.5;
      us.forEach((u, k) => el(svg, "circle", { cx: MXE - 7 - k * 6.5, cy: yc, r: 2.5, fill: ucol(u) }));
      txt(svg, MXE - 42, yc + 4, D.tasks[r], { "text-anchor": "end", "font-size": 12 });
    });
    vtitle(svg, MXE - 150, MY + MW / 2, "neurons picked on task (row)");
    txt(svg, MC, MY + MW + 118, "tested task (column)", { "text-anchor": "middle", "font-size": 13 });
    // matrix colour bar (vertical, right of the I matrix)
    const CBX = MXI + MW + 12;
    for (let k = 0; k < 40; k++) el(svg, "rect", { x: CBX, y: MY + k * MW / 40, width: 10, height: MW / 40 + 0.5,
                                                   fill: spec ? col(CAP * (2 * k / 39 - 1)) : heat(CAP * k / 39) });
    (spec ? [[0, "≤ −20"], [0.25, "−10"], [0.5, "0"], [0.75, "10"], [1, "≥ 20"]]
          : [[0, "0"], [0.5, "−10"], [1, "≤ −20"]]).forEach(([f, s]) => {
      el(svg, "line", { x1: CBX + 10, x2: CBX + 14, y1: MY + f * MW, y2: MY + f * MW, stroke: AX });
      txt(svg, CBX + 17, MY + f * MW + 4, s, { "font-size": 12 });
    });
    vtitle(svg, CBX + 60, MY + MW / 2, spec ? "specific loss (% points)" : "accuracy change (% points)",
           { "font-size": 12.5 });

    // functional-unit legend (bottom, one row)
    txt(svg, 40, 600, "functional units:", { "font-size": 13, fill: INK, "font-weight": 600 });
    let ux = 160;
    D.unit_names.forEach(u => {
      el(svg, "circle", { cx: ux + 5, cy: 595.5, r: 4.5, fill: ucol(u) });
      txt(svg, ux + 14, 600, UNAME[u], { "font-size": 13, fill: INK });
      ux += 30 + 6.6 * UNAME[u].length;
    });

    function show(i) {
      const p = D.points[i];
      set(sel, { cx: sx(p.x), cy: sy(p.y), opacity: 1 });
      head.textContent = p.name || `front point ${p.key}`;
      sub.textContent = `rate cost ${sup(p.x)} · synaptic cost ${sup(p.y)} · mean of ${p.n} networks`;
      mats.forEach(m => { const v = p[KEY[m.k]]; m.cells.forEach((c, j) => set(c, { fill: col(v[j]) })); });
    }
    const start = ["f42", "Rate constraint"].map(k => D.points.findIndex(p => p.key === k || p.name === k)).find(j => j >= 0);
    show(start !== undefined ? start : 0);
  }

  function init() { document.querySelectorAll(".anim-lesfront").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
