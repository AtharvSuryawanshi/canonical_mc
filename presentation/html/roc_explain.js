// ROC / AUC explainer on a toy model (slide "Comparing two distributions: ROC and AUC", just before the deck first
// uses AUC). General: two distributions of a value, distribution 1 (E line) and distribution 2 (grey bars), both
// Gaussian (sd 0.25) on 40 bins over [-1, 1], each as a fraction of its draws. The step is the number of visible
// fragments ".roc-frag" (four spans):
//   0  on entering the slide: the two histograms grow (~1 s).
//   1  the ROC panel appears; a threshold sweeps from right to left (3 s); a dot follows x = fraction of
//      distribution 2 above the threshold (false alarms), y = fraction of distribution 1 above it (hits), tracing
//      the curve.
//   2  the area under the curve fills and "AUC = 0.80" appears (means +0.2 and -0.1).
//   3  a 0..1 scale under the ROC (0 = 2 always larger, 0.5 = same, 1 = 1 always larger) with a dot at the AUC
//      (the formula AUC = P(X1 > X2) is an HTML fragment on the slide, same click).
//   4  distribution 1 slides onto distribution 2 (identical), the sweep repeats: the curve is the diagonal,
//      AUC = 0.50, and the scale dot moves to 0.5.
// Every step replays from its start when entered (also on re-entering the slide); going back a step shows its end
// state. prefers-reduced-motion shows end states. SVG, no libraries; colours are CSS variables (key D works).
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const E = "var(--E)", INK = "var(--ink)", MUTED = "var(--muted)", GREY = "var(--grey)";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const REDUCED = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const NB = 40, SD = 0.25, MU_2 = -0.1, MU_1 = [0.2, -0.1];     // toy model: AUC = Phi(0.3 / (0.25 sqrt 2)) = 0.80
  const SWEEP = 3, S1 = 0.4, S4 = { shift: 0.3, sweep: 1.6, area: 4.7 };

  const clamp = v => Math.min(Math.max(v, 0), 1);
  const ease = p => { p = clamp(p); return p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2; };
  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 18, fill: MUTED, "font-family": FONT }, o), s);

  const edges = Array.from({ length: NB + 1 }, (_, k) => -1 + 2 * k / NB);
  function hist(mu) {                                             // Gaussian mass per bin (midpoint), sums to 1
    const h = edges.slice(0, NB).map((a, k) => Math.exp(-0.5 * Math.pow(((a + edges[k + 1]) / 2 - mu) / SD, 2)));
    const s = h.reduce((a, b) => a + b, 0);
    return h.map(v => v / s);
  }
  function above(h, v) {                                          // fraction of the histogram above threshold v
    let f = 0;
    for (let k = 0; k < NB; k++) f += h[k] * clamp((edges[k + 1] - v) / (edges[k + 1] - edges[k]));
    return f;
  }
  function roc(h1, h2) {                                          // threshold 1 -> -1: points and trapezoid AUC
    const pts = [];
    for (let k = 0; k <= 200; k++) { const v = 1 - 2 * k / 200; pts.push([above(h2, v), above(h1, v)]); }
    let auc = 0;
    for (let k = 1; k < pts.length; k++) auc += (pts[k][0] - pts[k - 1][0]) * (pts[k][1] + pts[k - 1][1]) / 2;
    return { pts, auc };
  }

  function setup(root) {
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1100 480", width: "100%" });
    const h2 = hist(MU_2), R = MU_1.map(mu => roc(hist(mu), h2));
    const hmax = Math.max(...hist(0)) * 1.12;

    // ------------------------------------------------------------ histograms
    const hx0 = 90, hx1 = 610, hy0 = 80, hy1 = 330;
    const X = r => hx0 + (r + 1) / 2 * (hx1 - hx0), Yh = v => hy1 - v / hmax * (hy1 - hy0);
    const H = el(svg, "g", {});
    const shade = el(H, "rect", { y: hy0 - 8, height: hy1 - hy0 + 8, fill: INK, opacity: 0 });
    const bars2 = h2.map((_, k) => el(H, "rect", { x: X(edges[k]) + 0.6, width: X(edges[k + 1]) - X(edges[k]) - 1.2, fill: GREY }));
    const path1 = el(H, "path", { fill: "none", stroke: E, "stroke-width": 3, "stroke-linejoin": "round" });
    el(H, "line", { x1: hx0, x2: hx1, y1: hy1, y2: hy1, stroke: INK, "stroke-width": 1.2 });
    txt(H, (hx0 + hx1) / 2, hy1 + 40, "value", { "text-anchor": "middle", "font-size": 21 });
    txt(H, hx0 - 22, (hy0 + hy1) / 2, "fraction", { "text-anchor": "middle", "font-size": 21,
                                                     transform: `rotate(-90 ${hx0 - 22} ${(hy0 + hy1) / 2})` });
    const leg = el(H, "g", {});
    el(leg, "line", { x1: hx0 + 6, x2: hx0 + 30, y1: 26, y2: 26, stroke: E, "stroke-width": 3 });
    txt(leg, hx0 + 40, 33, "distribution 1", { fill: E, "font-size": 22 });
    el(leg, "rect", { x: hx0 + 6, y: 46, width: 24, height: 15, fill: GREY });
    txt(leg, hx0 + 40, 60, "distribution 2", { "font-size": 22 });
    const thrLine = el(H, "line", { y1: hy0 - 12, y2: hy1, stroke: INK, "stroke-width": 2.2, opacity: 0 });
    const thrTxt = txt(H, 0, hy0 - 18, "threshold", { "text-anchor": "middle", fill: INK, opacity: 0 });

    // ------------------------------------------------------------ ROC
    const cx0 = 790, cs = 250, cy1 = 330, cy0 = cy1 - cs;
    const RX = f => cx0 + f * cs, RY = t => cy1 - t * cs;
    const C = el(svg, "g", { opacity: 0 });
    txt(C, cx0 + cs / 2, cy0 - 16, "ROC curve", { "text-anchor": "middle", fill: INK, "font-size": 22 });
    el(C, "rect", { x: cx0, y: cy0, width: cs, height: cs, fill: "none", stroke: INK, "stroke-width": 1.2 });
    const area = el(C, "path", { fill: E, opacity: 0 });
    el(C, "line", { x1: RX(0), y1: RY(0), x2: RX(1), y2: RY(1), stroke: MUTED, "stroke-width": 1.5, "stroke-dasharray": "6 5" });
    const curve = el(C, "path", { fill: "none", stroke: E, "stroke-width": 3, "stroke-linejoin": "round" });
    const dot = el(C, "circle", { r: 7, fill: E, stroke: "var(--bg)", "stroke-width": 1.5, opacity: 0 });
    const aucTxt = txt(C, RX(0.62), RY(0.2), "", { "text-anchor": "middle", fill: INK, "font-size": 24, opacity: 0 });
    [[0, "0"], [1, "1"]].forEach(([v, s]) => {
      txt(C, RX(v), cy1 + 24, s, { "text-anchor": "middle" });
      txt(C, cx0 - 10, RY(v) + 6, s, { "text-anchor": "end" });
    });
    txt(C, cx0 + cs / 2, cy1 + 48, "2 above threshold", { "text-anchor": "middle", "font-size": 21 });
    txt(C, cx0 - 30, cy0 + cs / 2, "1 above threshold", { "text-anchor": "middle", "font-size": 21, fill: E,
                                                           transform: `rotate(-90 ${cx0 - 30} ${cy0 + cs / 2})` });

    // ------------------------------------------------------------ AUC scale (anchors)
    const sy = 420, SX = a => 735 + a * 345;                      // wider than the ROC panel: room for the words
    const Sc = el(svg, "g", { opacity: 0 });
    el(Sc, "line", { x1: SX(0), x2: SX(1), y1: sy, y2: sy, stroke: INK, "stroke-width": 1.2 });
    [[0, "0", "2 always larger", "start"], [0.5, "0.5", "same", "middle"], [1, "1", "1 always larger", "end"]]
      .forEach(([a, s, w, anc]) => {
        el(Sc, "line", { x1: SX(a), x2: SX(a), y1: sy - 6, y2: sy + 6, stroke: INK });
        txt(Sc, SX(a), sy - 14, s, { "text-anchor": "middle", "font-size": 17 });
        txt(Sc, SX(a) + (anc === "start" ? -6 : anc === "end" ? 6 : 0), sy + 30, w, { "text-anchor": anc, "font-size": 17 });
      });
    txt(Sc, SX(0) - 16, sy + 6, "AUC", { "text-anchor": "end", fill: INK, "font-size": 19 });
    const sDot = el(Sc, "circle", { cy: sy, r: 7, fill: E, stroke: "var(--bg)", "stroke-width": 1.5 });

    const pathOf = (pts, n) => { let d = ""; for (let k = 0; k <= n; k++) d += (k ? "L" : "M") + RX(pts[k][0]).toFixed(1) + " " + RY(pts[k][1]).toFixed(1); return d; };
    const areaOf = pts => { let d = `M ${RX(0)} ${RY(0)}`; pts.forEach(q => { d += ` L ${RX(q[0]).toFixed(1)} ${RY(q[1]).toFixed(1)}`; }); return d + ` L ${RX(1)} ${RY(0)} Z`; };

    function draw(step, t) {                                      // t: seconds since the step began (large = finished)
      // histograms: grow (step 0); distribution 1 slides onto distribution 2 (step 4)
      const g = step === 0 ? ease(t / 0.8) : 1, g1 = step === 0 ? ease((t - 0.3) / 0.8) : 1;
      const mu = step < 4 ? MU_1[0] : MU_1[0] + (MU_1[1] - MU_1[0]) * ease((t - S4.shift) / 1.0);
      h2.forEach((v, k) => { const y = Yh(v * g); bars2[k].setAttribute("y", y); bars2[k].setAttribute("height", hy1 - y); });
      let d = `M ${X(-1)} ${hy1}`;
      hist(mu).forEach((v, k) => { const y = Yh(v * g1); d += ` L ${X(edges[k])} ${y} L ${X(edges[k + 1])} ${y}`; });
      path1.setAttribute("d", d + ` L ${X(1)} ${hy1}`);

      C.setAttribute("opacity", step === 0 ? 0 : step === 1 ? ease(t / 0.4) : 1);
      Sc.setAttribute("opacity", step < 3 ? 0 : step === 3 ? ease(t / 0.5) : 1);

      // sweep (steps 1 and 4): threshold from +1 to -1, the dot and the traced curve
      const ts = step === 1 ? S1 : step === 4 ? S4.sweep : null;
      const r = step === 4 ? R[1] : R[0];
      let n = 200, sweeping = false;
      if (ts !== null) {
        n = Math.round(ease((t - ts) / SWEEP) * 200);
        sweeping = t >= ts && t < ts + SWEEP + 0.1;
      }
      const x = X(1 - 2 * n / 200);
      thrLine.setAttribute("x1", x); thrLine.setAttribute("x2", x); thrLine.setAttribute("opacity", sweeping ? 1 : 0);
      thrTxt.setAttribute("x", x); thrTxt.setAttribute("opacity", sweeping ? clamp((x - 290) / 40) : 0);   // fades before the legend
      shade.setAttribute("x", x); shade.setAttribute("width", hx1 - x); shade.setAttribute("opacity", sweeping ? 0.06 : 0);
      dot.setAttribute("cx", RX(r.pts[n][0])); dot.setAttribute("cy", RY(r.pts[n][1])); dot.setAttribute("opacity", sweeping ? 1 : 0);

      // curve: step 4 first fades out the old curve and area, then traces its own
      const old = step === 4 ? 1 - ease(t / 0.4) : 0;
      if (ts !== null && t >= ts) { curve.setAttribute("d", pathOf(r.pts, n)); curve.setAttribute("opacity", 1); }
      else if (step === 4) { curve.setAttribute("d", pathOf(R[0].pts, 200)); curve.setAttribute("opacity", old); }
      else { curve.setAttribute("d", step >= 2 ? pathOf(R[0].pts, 200) : ""); curve.setAttribute("opacity", 1); }

      // area and AUC value
      let ra = R[0], a = 0;
      if (step === 2) a = ease(t / 0.5);
      else if (step === 3) a = 1;
      else if (step === 4) { if (t >= S4.area) { ra = R[1]; a = ease((t - S4.area) / 0.5); } else a = old; }
      area.setAttribute("d", areaOf(ra.pts));
      area.setAttribute("opacity", 0.22 * a);
      aucTxt.textContent = `AUC = ${ra.auc.toFixed(2)}`;
      aucTxt.setAttribute("opacity", a);

      // scale dot: at the AUC, moves to 0.5 in step 4
      const sv = step === 4 ? R[0].auc + (R[1].auc - R[0].auc) * ease((t - S4.area) / 0.8) : R[0].auc;
      sDot.setAttribute("cx", SX(sv));
    }

    const section = root.closest("section");
    let cur = -1, t0 = 0, done = false;
    (function frame(now) {
      const shown = !section || section.classList.contains("present");
      if (shown) {
        const step = section ? Math.min(section.querySelectorAll(".roc-frag.visible").length, 4) : 4;
        if (step !== cur) { done = REDUCED || (cur !== -1 && step < cur); cur = step; t0 = now; }
        draw(step, done ? 1e3 : (now - t0) / 1000);
      } else cur = -1;
      requestAnimationFrame(frame);
    })(performance.now());
  }

  function init() { document.querySelectorAll(".anim-roc").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
