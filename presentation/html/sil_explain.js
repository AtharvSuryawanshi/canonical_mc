// How the silhouette works (slide "Groups of neurons: ..."), drawn as a sketch next to the silhouette maps.
// The step is the number of visible fragments ".sil-frag" (one span):
//   0  each neuron's profile over the 20 tasks: task variance, divided by the neuron's largest, as a bar strip
//      (four real E neurons of front66 g5_31 seed 0: neuron 192 of the Task variance slide and the two example pairs of
//      the shared-task-profile slide; same numbers as assets/tv_data_f66.js / l2l_data_f66.js). On entering the slide
//      the bars grow from the baseline, row by row (~1 s).
//   1  k-means groups (a 2D sketch of 20-dimensional profiles): the points settle into three compact clusters, the
//      cluster circles fade in (the strips take their group's colour), then one neuron's a (solid, own group) and
//      b (dashed, nearest other group) lines draw, and the colour-coded formula fades in under the SVG
//      (.sil-eq in slides.qmd, MathJax; a and b in --sil-a / --sil-b, the colours of the lines) (~1.8 s).
// Going back a step shows the end state, no replay; prefers-reduced-motion shows end states only.
// SVG, no libraries; colours are the deck's CSS variables (key D works).
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const INK = "var(--ink)", MUTED = "var(--muted)", AX = "var(--ax)", E = "var(--E)", FAINT = "var(--faint)";
  const GRP = ["var(--grp1)", "var(--grp2)", "var(--grp3)"];
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const PROF = [   // normalized task variance, deck task order (Go ... DNMC); group of the sketch
    { g: 0, x: [0, 0, 0, 0, 0, 0, 0.02, 0.08, 1, 0, 0, 0.08, 0, 0.24, 0, 0, 0.06, 0, 0.15, 0] },
    { g: 1, x: [0, 0, 0.62, 0, 0, 0.9, 0.18, 0.18, 0.22, 0.29, 0.34, 0.63, 0.54, 0.89, 1, 0.95, 0.99, 0.09, 0, 0] },
    { g: 1, x: [0, 0, 0.21, 0, 0, 0.36, 0.23, 0.31, 0.64, 0.51, 0.36, 0.33, 0.33, 0.72, 0.75, 0.66, 1, 0.22, 0, 0.01] },
    { g: 2, x: [0.3, 1, 0, 0, 0, 0, 0, 0, 0.02, 0.01, 0.01, 0, 0, 0.01, 0.03, 0.02, 0.01, 0.09, 0.08, 0.06] }];
  const FAM = [["Go", 0, 3], ["Anti", 3, 6], ["DM", 6, 11], ["Dly DM", 11, 16], ["Match", 16, 20]];
  const REDUCED = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 15, fill: MUTED, "font-family": FONT }, o), s);
  const tri = (x, y, s) => `M ${x} ${y - s * 1.15} L ${x + s} ${y + s * 0.75} L ${x - s} ${y + s * 0.75} Z`;
  const clamp = v => Math.max(0, Math.min(1, v));
  const ease = p => 1 - Math.pow(1 - p, 3);                          // ease-out cubic
  const prog = (t, t0, dur) => ease(clamp((t - t0) / dur));

  function setup(root) {
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 470 372", width: "100%" });

    // ---------------------------------------------------------------- top: profiles as bar strips
    const S1 = el(svg, "g", {});
    const X0 = 64, BW = 19, BH = 30, Y0 = 38, DY = 42, YL = Y0 + 3 * DY;
    FAM.slice(1).forEach(([, b0]) => el(S1, "line", { x1: X0 + b0 * BW - 1, x2: X0 + b0 * BW - 1, y1: Y0 - BH - 4,
                                                      y2: YL + 3, stroke: "var(--line2)", "stroke-width": 1 }));
    const strips = PROF.map((p, i) => {
      const yb = Y0 + i * DY;
      el(S1, "line", { x1: X0 - 3, x2: X0 - 3, y1: yb - BH, y2: yb + 0.5, stroke: AX, "stroke-width": 0.8 });  // y axis
      el(S1, "line", { x1: X0 - 3, x2: X0 + 20 * BW, y1: yb + 0.5, y2: yb + 0.5, stroke: AX, "stroke-width": 0.8 });
      const bars = p.x.map(v => el(S1, "rect", { width: BW - 4, rx: 1.5, fill: E, style: "transition: fill 0.6s" }));
      bars.forEach((r, t) => r.setAttribute("x", X0 + t * BW + 2));
      const glyph = el(S1, "path", { d: tri(X0 - 17, yb - 9, 5), fill: E, style: "transition: fill 0.6s" });
      return { bars, glyph, g: p.g, v: p.x, yb };
    });
    FAM.forEach(([name, b0, b1]) => txt(S1, X0 + (b0 + b1) / 2 * BW - 1, YL + 20, name,
                                        { "text-anchor": "middle", "font-size": 14 }));
    const ly = (Y0 - BH + YL) / 2;
    txt(S1, 13, ly, "task variance", { "text-anchor": "middle", "font-size": 16, fill: INK,
                                       transform: `rotate(-90 13 ${ly})` });

    // ---------------------------------------------------------------- bottom: k-means groups (2D sketch), a and b
    let seed = 11;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const gauss = () => { let s = 0; for (let k = 0; k < 6; k++) s += rnd(); return (s - 3) / Math.sqrt(0.5); };
    const C = [[112, 262], [362, 250], [246, 328]], R = 22;
    const pts = [];
    C.forEach(([cx, cy], g) => {                                   // compact clusters: a jittered sunflower disc
      for (let k = 0; k < 11; k++) {
        const r = R * Math.sqrt((k + 0.5) / 11), th = 2.39996 * k + 1.7 * g;
        pts.push({ g, x: cx + r * Math.cos(th) + 2.5 * gauss(), y: cy + r * Math.sin(th) + 2.5 * gauss() });
      }
    });
    pts.forEach(p => { p.x0 = 40 + 400 * rnd(); p.y0 = 222 + 140 * rnd(); p.dl = 0.3 * rnd(); });  // start: scattered

    const me = pts.reduce((b, p) => (p.g === 0 && p.x - 0.4 * p.y > b.x - 0.4 * b.y ? p : b), pts[0]);
    const d = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
    const own = pts.filter(p => p.g === 0 && p !== me);
    const near = [1, 2].map(g => pts.filter(p => p.g === g))
      .reduce((b, ps) => { const m = ps.reduce((s, p) => s + d(me, p), 0) / ps.length; return m < b.m ? { ps, m } : b; },
              { ps: null, m: Infinity });

    const S2 = el(svg, "g", {});
    const rings = C.map((_, g) => {                                // tight circle around each cluster's points
      const ps = pts.filter(p => p.g === g);
      const cx = ps.reduce((s, p) => s + p.x, 0) / ps.length, cy = ps.reduce((s, p) => s + p.y, 0) / ps.length;
      const r = Math.max(...ps.map(p => Math.hypot(p.x - cx, p.y - cy))) + 10;
      return { r, n: el(S2, "circle", { cx, cy, r, fill: GRP[g], "fill-opacity": 0.1, stroke: GRP[g],
                                         "stroke-opacity": 0.6, "stroke-width": 1.3 }) };
    });
    const lines = [
      ...own.map(p => ({ p, n: el(S2, "line", { stroke: "var(--sil-a)", "stroke-width": 1.5, "stroke-opacity": 0.9 }) })),
      ...near.ps.map(p => ({ p, n: el(S2, "line", { stroke: "var(--sil-b)", "stroke-width": 1.3, "stroke-opacity": 0.75,
                                                    "stroke-dasharray": "3 3" }) }))];
    lines.forEach((l, k) => { l.dl = k < own.length ? 0.02 * k : 0.25 + 0.02 * (k - own.length); });
    const dots = pts.map(p => el(S2, "circle", { r: 5, fill: FAINT, stroke: "var(--bg)", "stroke-width": 1,
                                                 style: "transition: fill 0.35s" }));
    const meDot = el(S2, "circle", { cx: me.x, cy: me.y, r: 7.5, fill: GRP[0], stroke: INK, "stroke-width": 2 });

    // the colour-coded formula and its a / b key: HTML (MathJax) under the SVG, in the slide (.sil-eq)
    const LG = root.querySelector(".sil-eq") || el(S2, "g", {});
    LG.style.opacity = 0;

    // ---------------------------------------------------------------- timeline
    // tS: seconds since the bars started growing; tC: seconds since the clusters started (< 0: hidden)
    function render(tS, tC) {
      strips.forEach((s, i) => {
        const e = prog(tS, 0.17 * i, 0.45);
        s.bars.forEach((r, t) => { const h = BH * s.v[t] * e; r.setAttribute("y", s.yb - h);
                                   r.setAttribute("height", Math.max(h, 0.01)); });
        const c = tC >= 0.7 ? GRP[s.g] : E;
        s.bars.forEach(r => r.setAttribute("fill", c));
        s.glyph.setAttribute("fill", c);
      });
      S2.style.opacity = tC >= 0 ? 1 : 0;
      if (tC < 0) { LG.style.opacity = 0; return; }
      pts.forEach((p, k) => {                                    // points settle into their clusters
        const raw = clamp((tC - p.dl) / 0.6), e = ease(raw);
        dots[k].setAttribute("cx", p.x0 + (p.x - p.x0) * e);
        dots[k].setAttribute("cy", p.y0 + (p.y - p.y0) * e);
        dots[k].style.opacity = clamp(raw * 4);
        dots[k].setAttribute("fill", raw >= 0.6 ? GRP[p.g] : FAINT);
      });
      rings.forEach(({ r, n }) => {                              // circles close in around them
        const e = prog(tC, 0.75, 0.4);
        n.style.opacity = e;
        n.setAttribute("r", r * (1.3 - 0.3 * e));
      });
      lines.forEach(l => {                                       // a (solid), then b (dashed) draw out from the neuron
        const e = prog(tC, 1.15 + l.dl, 0.4);
        l.n.setAttribute("x1", me.x); l.n.setAttribute("y1", me.y);
        l.n.setAttribute("x2", me.x + (l.p.x - me.x) * e); l.n.setAttribute("y2", me.y + (l.p.y - me.y) * e);
        l.n.style.opacity = e > 0 ? 1 : 0;
      });
      meDot.style.opacity = prog(tC, 1.05, 0.2);
      LG.style.opacity = prog(tC, 1.3, 0.4);
    }

    const section = root.closest("section");
    const END = 1e3;
    let cur = -1, tS0 = 0, tC0 = null, running = false;
    (function frame(now) {
      now = (now || performance.now()) / 1000;
      if (!section || section.classList.contains("present")) {
        const step = section ? section.querySelectorAll(".sil-frag.visible").length : 1;
        if (step !== cur) {
          if (cur === -1) {                                      // entering: forward grows the bars, backward = end state
            tS0 = step === 0 && !REDUCED ? now : now - END;
            tC0 = step >= 1 ? now - END : null;
          } else if (step >= 1 && cur === 0) tC0 = REDUCED ? now - END : now;
          else if (step === 0) tC0 = null;
          cur = step; running = true;
        }
        if (running) {
          const tS = now - tS0, tC = tC0 === null ? -1 : now - tC0;
          render(tS, tC);
          running = tS < 1.2 || (tC >= 0 && tC < 2);
        }
      } else if (cur !== -1) { cur = -1; render(0, -1); }        // reset: bars down, clusters hidden
      requestAnimationFrame(frame);
    })();
    render(0, -1);
  }

  function init() { document.querySelectorAll(".anim-sil").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
