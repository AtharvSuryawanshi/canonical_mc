// Memory-unit lesions, step by step (slide "Lesions teach us what a unit does"). Four networks of the L1 front, the
// same seed: unconstrained, rate budget, synaptic budget, both. Slider / play = the fraction of active E (or I, toggle) with
// the most memory-specific task variance, mean-clamped. Per network:
//   top     Delay Go, 16 stimulus directions: the delay-period states on the intact network's 2D PCA (same basis at
//           every step); the end of the delay (= what is remembered at the go cue) as a dot; faint: intact ring
//   bottom  accuracy on the 20 tasks, memory tasks (unit colour) left, the others (grey) right; tick = intact,
//           dashed = the same number of random active neurons clamped
// Data: assets/lesion_ring_data.js (results/scripts/compute/lesion_ring.py). SVG, no libraries; all colours are CSS variables.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const INK = "var(--ink)", MUTED = "var(--muted)", AX = "var(--ax)", MEM = "var(--u-memory)", GREY = "var(--grey)";
  const PCOL = { control: "var(--control)", "rate budget": "var(--rate)", "synaptic budget": "var(--syn)", both: "var(--both)" };
  // 16 directions: a cyclic ramp through four deck colours (blue, green, amber, red)
  const ANCH = ["var(--E)", "var(--u-dm)", "var(--u-rt)", "var(--I)"];
  const dcol = i => {
    const s = i / 4, a = Math.floor(s) % 4, b = (a + 1) % 4, t = s - Math.floor(s);
    return `color-mix(in srgb, ${ANCH[b]} ${(100 * t).toFixed(0)}%, ${ANCH[a]})`;
  };
  const clamp = (v, a, b) => Math.min(Math.max(v, a), b);

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 14, fill: MUTED, "font-family": FONT }, o), s);
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const h = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text) n.textContent = text; return n; };

  function setup(root) {
    const D = window.LESION_RING;
    if (!D) return;
    const nT = D.tasks.length, NS_ = D.fracs.E.length;
    // task order on the bars: memory tasks, a gap, the others
    const memIdx = D.tasks.map((_, j) => j).filter(j => D.memory[j]);
    const othIdx = D.tasks.map((_, j) => j).filter(j => !D.memory[j]);
    const jGo = D.tasks.indexOf("Dly Go");

    // ------------------------------------------------------------ controls (HTML)
    let pop = "E", pos = 0, playing = false, last = null;
    const ctl = h("div", "sim-row2 ring-ctl");
    const left = h("div", "sim-transport");
    const bE = h("button", "sim-btn", "clamp E"), bI = h("button", "sim-btn", "clamp I");
    bE.onclick = () => { pop = "E"; draw(); };
    bI.onclick = () => { pop = "I"; draw(); };
    const play = h("button", "sim-btn sim-play");
    play.onclick = () => { if (!playing && pos >= NS_ - 1) pos = 0; playing = !playing; last = null; draw(); if (playing) requestAnimationFrame(tick); };
    const slider = h("input", "ring-slider");
    Object.assign(slider, { type: "range", min: 0, max: NS_ - 1, step: 0.01, value: 0 });
    slider.oninput = () => { playing = false; pos = +slider.value; draw(); };
    ["keydown", "keyup"].forEach(e => slider.addEventListener(e, ev => ev.stopPropagation()));
    const lab = h("span", "sim-clock ring-lab");
    [bE, bI, play, slider, lab].forEach(n => left.appendChild(n));
    ctl.appendChild(left);
    root.appendChild(ctl);

    // ------------------------------------------------------------ four columns (SVG)
    const W = 1240, H = 406;
    const svg = el(root.appendChild(h("div", "anim-svg")), "svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" });
    const CW = 290, CX0 = 44, R = 88, RY = 150, BY0 = 294, BH = 66, BW = 10, BG = 3, GAP = 16;
    const cols = D.points.map((P, c) => {
      const x0 = CX0 + c * (CW + 10), cx = x0 + CW / 2;
      const g = el(svg, "g", {});
      txt(g, cx, 16, P.label === "control" ? "unconstrained" : P.label, { "text-anchor": "middle", "font-size": 17, "font-weight": 650, fill: PCOL[P.label] || INK });
      const sub = txt(g, cx, 34, "", { "text-anchor": "middle", "font-size": 13 });
      // ring panel
      el(g, "rect", { x: cx - R - 22, y: RY - R - 18, width: 2 * R + 44, height: 2 * R + 40, rx: 10, fill: "var(--card)" });
      const ends0 = P.E_ring[0].map(tr => tr[tr.length - 1]);
      el(g, "path", { d: ends0.map((p, i) => `${i ? "L" : "M"}${cx + R * p[0] / 1000},${RY - R * p[1] / 1000}`).join("") + "Z",
                      fill: "none", stroke: AX, "stroke-width": 1.2, "stroke-dasharray": "3 3", opacity: 0.7 });
      const lines = [], dots = [];
      for (let d = 0; d < D.n_dir; d++) {
        lines.push(el(g, "path", { fill: "none", stroke: dcol(d), "stroke-width": 1.6, opacity: 0.55, "stroke-linejoin": "round" }));
      }
      for (let d = 0; d < D.n_dir; d++) dots.push(el(g, "circle", { r: 5, fill: dcol(d), stroke: "var(--bg)", "stroke-width": 1 }));
      const goTxt = txt(g, cx, RY + R + 40, "", { "text-anchor": "middle", "font-size": 14, fill: INK });
      // accuracy bars
      const bx0 = cx - (memIdx.length * (BW + BG) + GAP + othIdx.length * (BW + BG)) / 2;
      const xs = {};
      memIdx.forEach((j, i) => { xs[j] = bx0 + i * (BW + BG); });
      othIdx.forEach((j, i) => { xs[j] = bx0 + memIdx.length * (BW + BG) + GAP + i * (BW + BG); });
      const by = v => BY0 + BH * (1 - v);
      el(g, "line", { x1: bx0 - 4, x2: bx0 + (nT) * (BW + BG) + GAP, y1: by(0), y2: by(0), stroke: AX });
      if (c === 0) {
        [[0, "0"], [0.5, "50"], [1, "100%"]].forEach(([v, s]) => {
          el(g, "line", { x1: bx0 - 8, x2: bx0 - 4, y1: by(v), y2: by(v), stroke: AX });
          txt(g, bx0 - 11, by(v) + 4, s, { "text-anchor": "end", "font-size": 12 });
        });
      }
      const bars = {}, rnd = {};
      D.tasks.forEach((name, j) => {
        const mem = D.memory[j];
        el(g, "line", { x1: xs[j] - 1, x2: xs[j] + BW + 1, y1: by(P.intact[j]), y2: by(P.intact[j]), stroke: AX, "stroke-width": 1 });
        bars[j] = el(g, "rect", { x: xs[j], width: BW, fill: mem ? MEM : GREY, opacity: j === jGo ? 1 : 0.85,
                                  stroke: j === jGo ? INK : "none", "stroke-width": 1.2 });
        el(bars[j], "title", {}, name);
        rnd[j] = el(g, "line", { x1: xs[j] - 1.5, x2: xs[j] + BW + 1.5, stroke: INK, "stroke-width": 1.6, "stroke-dasharray": "2.5 1.5" });
      });
      txt(g, xs[memIdx[0]] + (memIdx.length * (BW + BG)) / 2 - BG, by(0) + 17, "memory tasks", { "text-anchor": "middle", "font-size": 12.5, fill: MEM, "font-weight": 600 });
      txt(g, xs[othIdx[0]] + (othIdx.length * (BW + BG)) / 2 - BG, by(0) + 17, "others", { "text-anchor": "middle", "font-size": 12.5 });
      txt(g, xs[jGo] + BW / 2, by(0) + 31, "▲ Dly Go", { "text-anchor": "start", "font-size": 11.5, fill: INK, dx: -6 });
      return { P, sub, lines, dots, goTxt, bars, rnd, by, cx };
    });
    // legend row (bottom)
    const LY = H - 3;
    el(svg, "line", { x1: 330, x2: 352, y1: LY - 4, y2: LY - 4, stroke: AX, "stroke-dasharray": "3 3" });
    txt(svg, 358, LY, "intact ring", { "font-size": 12.5 });
    el(svg, "circle", { cx: 455, cy: LY - 4, r: 4.5, fill: dcol(0) });
    el(svg, "circle", { cx: 467, cy: LY - 4, r: 4.5, fill: dcol(6) });
    el(svg, "circle", { cx: 479, cy: LY - 4, r: 4.5, fill: dcol(11) });
    txt(svg, 490, LY, "end of delay, one per stimulus direction", { "font-size": 12.5 });
    el(svg, "line", { x1: 770, x2: 784, y1: LY - 4, y2: LY - 4, stroke: AX });
    txt(svg, 790, LY, "intact", { "font-size": 12.5 });
    el(svg, "line", { x1: 845, x2: 859, y1: LY - 4, y2: LY - 4, stroke: INK, "stroke-width": 1.6, "stroke-dasharray": "2.5 1.5" });
    txt(svg, 865, LY, "same number of random neurons", { "font-size": 12.5 });

    const mix = (A, i0, i1, t) => A[i0] + (A[i1] - A[i0]) * t;
    function draw() {
      bE.classList.toggle("on", pop === "E"); bI.classList.toggle("on", pop === "I");
      play.textContent = playing ? "❚❚ pause" : "▶ play";
      slider.value = pos;
      const i0 = Math.floor(pos), i1 = Math.min(i0 + 1, NS_ - 1), t = pos - i0;
      const F = D.fracs[pop], f = F[i0] + (F[i1] - F[i0]) * t;
      lab.textContent = `memory neurons clamped: ${(100 * f).toFixed(0)}% of active ${pop}`;
      const near = t < 0.5 ? i0 : i1;
      cols.forEach(C => {
        const P = C.P, ring0 = P[pop + "_ring"][i0], ring1 = P[pop + "_ring"][i1];
        C.sub.textContent = `${P[pop + "_k"][near]} of ${P[pop + "_n_active"]} active ${pop} clamped`;
        for (let d = 0; d < D.n_dir; d++) {
          const a = ring0[d], b = ring1[d];
          const pts = a.map((p, k) => [C.cx + R * (p[0] + (b[k][0] - p[0]) * t) / 1000,
                                       RY - R * (p[1] + (b[k][1] - p[1]) * t) / 1000]);
          const cl = pts.map(([x, y]) => [clamp(x, C.cx - R - 20, C.cx + R + 20), clamp(y, RY - R - 16, RY + R + 20)]);
          set(C.lines[d], { d: cl.map(([x, y], k) => `${k ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("") });
          const e = cl[cl.length - 1];
          set(C.dots[d], { cx: e[0].toFixed(1), cy: e[1].toFixed(1) });
        }
        const A0 = P[pop + "_acc"][i0], A1 = P[pop + "_acc"][i1], Q0 = P[pop + "_rand"][i0], Q1 = P[pop + "_rand"][i1];
        for (let j = 0; j < nT; j++) {
          const v = clamp(A0[j] + (A1[j] - A0[j]) * t, 0, 1), r = clamp(Q0[j] + (Q1[j] - Q0[j]) * t, 0, 1);
          set(C.bars[j], { y: C.by(v), height: Math.max(C.by(0) - C.by(v), 0.5) });
          set(C.rnd[j], { y1: C.by(r), y2: C.by(r) });
        }
        const go = A0[jGo] + (A1[jGo] - A0[jGo]) * t;
        const boom = (P[pop + "_runaway"] || [])[near];          // activity blew up (most I clamped): ring off the panel
        C.lines.forEach(n => set(n, { opacity: boom ? 0.12 : 0.55 }));
        C.dots.forEach(n => set(n, { opacity: boom ? 0.25 : 1 }));
        C.goTxt.textContent = (boom ? "activity runs away · " : "") + `Delay Go accuracy ${(100 * go).toFixed(0)}%`;
      });
    }
    function tick(ts) {
      if (!playing) return;
      if (last !== null) pos = Math.min(pos + (ts - last) / 1000 * (NS_ - 1) / 7, NS_ - 1);   // whole range in 7 s
      last = ts;
      if (pos >= NS_ - 1) playing = false;
      draw();
      if (playing) requestAnimationFrame(tick);
    }
    window.addEventListener("themechange", draw);
    draw();
  }

  function init() { document.querySelectorAll(".anim-ring").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
