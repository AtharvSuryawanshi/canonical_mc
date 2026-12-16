// The k50 explainer (slide "The smallest group that breaks one computation"), on one real network: front66 g3_35 seed 0
// (assets/k50_data_f66.js; before 2026-12-16 L1 front f63 seed 0, assets/k50_data.js; build_figs.py k50, from results/scripts/lesion_components_k50.py). SVG + requestAnimationFrame,
// no libraries. The step is the number of visible fragments ".k50-frag" (three spans):
//   0  one computation (memory): the tasks that need it (orange) and the others (grey); network intact
//   1  clamp the optimiser's neurons one more at a time: bars = share of each task's margin lost; two gauges = the two
//      conditions; stops at k50
//   2  the same for decision: another task breaks first; not separable
//   3  across the front: per computation, at how many of the budgeted points (seed 0) it is separable, and the median k50
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const E = "var(--E)", I = "var(--I)", INK = "var(--ink)", MUTED = "var(--muted)", GREY = "var(--grey)", AX = "var(--ax)";
  const LES = "var(--les)", LOSS = "var(--loss)", OK = "var(--front)";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const STEPS = ["1: one computation", "2: clamp until it breaks", "3: a shared computation", "4: across the front"];
  const HALF = 0.5, TOL = 0.05;

  const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
  const ease = t => { t = clamp(t, 0, 1); return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; };
  const lerp = (a, b, t) => a + (b - a) * t;
  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 14, fill: MUTED, "font-family": FONT }, o), s);
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const tri = (x, y, s) => `M ${x} ${y - s * 1.15} L ${x + s} ${y + s * 0.75} L ${x - s} ${y + s * 0.75} Z`;
  const line = (p, x1, y1, x2, y2, o) => el(p, "line", Object.assign({ x1, y1, x2, y2, stroke: AX, "stroke-width": 1 }, o));
  const vtitle = (p, x, y, s, o) => txt(p, x, y, s, Object.assign({ "text-anchor": "middle", "font-size": 13,
                                                                     transform: `rotate(-90 ${x} ${y})` }, o));
  const NAME = { memory: "memory", anti: "anti", decision: "decision", nogo: "no-go", match: "match", context: "context",
                 modality: "modality", integrate: "integration" };

  function setup(root) {
    const D = window.K50_DATA;
    if (!D) return;
    const cap = root.querySelector(".anim-cap");
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 470", width: "100%" });
    const nT = D.tasks.length, nA = D.units.length;

    // ------------------------------------------------------------ progress strip
    const PW = 292;
    const pills = STEPS.map((s, i) => {
      const x = 20 + i * (PW + 8), g = el(svg, "g", {});
      const r = el(g, "rect", { x, y: 6, width: PW, height: 28, rx: 14, fill: "var(--card)" });
      const t = txt(g, x + PW / 2, 25.5, s, { "text-anchor": "middle", "font-size": 14.5 });
      return { r, t };
    });

    // ------------------------------------------------------------ A: the active neurons
    const A = el(svg, "g", {});
    txt(A, 170, 64, `the network: ${nA} active neurons`, { "text-anchor": "middle", "font-size": 15, fill: INK, "font-weight": 600 });
    const lgA = el(A, "g", {});
    el(lgA, "path", { d: tri(92, 83, 4), fill: E }); txt(lgA, 101, 88, "E", { "font-size": 13 });
    el(lgA, "circle", { cx: 140, cy: 83, r: 3.6, fill: I }); txt(lgA, 149, 88, "I", { "font-size": 13 });
    el(lgA, "circle", { cx: 190, cy: 83, r: 7, fill: "none", stroke: LES, "stroke-width": 2 });
    txt(lgA, 202, 88, "clamped", { "font-size": 13 });
    let seed = 11;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const COLS = 14, X0 = 34, Y0 = 112, GX = 21.5, GY = 18.5;
    const order = D.units.map((u, i) => i).sort(() => rnd() - 0.5);
    const pos = {};
    order.forEach((i, k) => {
      const u = D.units[i], x = X0 + (k % COLS) * GX + (rnd() - 0.5) * 6, y = Y0 + Math.floor(k / COLS) * GY + (rnd() - 0.5) * 5;
      const isE = u < D.n_e;
      const shape = isE ? el(A, "path", { d: tri(x, y, 3.6), fill: E, opacity: 0.6 })
        : el(A, "circle", { cx: x, cy: y, r: 3.2, fill: I, opacity: 0.6 });
      const ring = el(A, "circle", { cx: x, cy: y, r: 8, fill: "none", stroke: LES, "stroke-width": 2.2, opacity: 0 });
      pos[u] = { shape, ring };
    });
    const counter = txt(A, 170, 418, "", { "text-anchor": "middle", "font-size": 19, fill: INK, "font-weight": 600 });
    const counter2 = txt(A, 170, 440, "", { "text-anchor": "middle", "font-size": 13.5 });

    // ------------------------------------------------------------ C: every task, share of its margin lost
    const C = el(svg, "g", {});
    const CX = 400, CW = 500, C0 = 96, CH = 200, cw = CW / nT;
    const title = txt(C, CX + CW / 2, 64, "", { "text-anchor": "middle", "font-size": 15, fill: INK, "font-weight": 600 });
    line(C, CX - 6, C0, CX - 6, C0 + CH);
    [[0, "0%"], [0.5, "50%"], [1, "100%"]].forEach(([v, s]) => {
      const y = C0 + v * CH; line(C, CX - 10, y, CX - 6, y); txt(C, CX - 13, y + 4, s, { "text-anchor": "end", "font-size": 12 });
    });
    line(C, CX - 6, C0, CX + CW, C0);
    vtitle(C, CX - 52, C0 + CH / 2, "share of the task's margin lost");
    line(C, CX - 6, C0 + HALF * CH, CX + CW, C0 + HALF * CH, { stroke: INK, "stroke-dasharray": "5 4", "stroke-width": 1.2 });
    txt(C, CX + CW + 4, C0 + HALF * CH + 4, "half", { "font-size": 12.5, fill: INK });
    const bars = D.tasks.map((_, b) => el(C, "rect", { x: CX + b * cw + 2, width: cw - 4, y: C0, height: 0, rx: 2, fill: GREY }));
    const names = D.tasks.map((s, b) => {
      const xc = CX + b * cw + cw / 2 + 4, y = C0 + CH + 8;
      return txt(C, xc, y, s, { "text-anchor": "end", "font-size": 11.5, transform: `rotate(-90 ${xc} ${y})` });
    });
    const keyC = el(C, "g", {});
    const keyWith = txt(keyC, CX + 40, 418, "", { "font-size": 13, fill: INK });
    el(keyC, "rect", { x: CX + 22, y: 408, width: 12, height: 12, rx: 2, fill: LES });
    el(keyC, "rect", { x: CX + 22, y: 428, width: 12, height: 12, rx: 2, fill: GREY });
    const keyOther = txt(keyC, CX + 40, 438, "", { "font-size": 13, fill: INK });
    el(keyC, "rect", { x: CX + 262, y: 428, width: 12, height: 12, rx: 2, fill: LOSS });
    txt(keyC, CX + 280, 438, "other task, lost > 5 points", { "font-size": 13, fill: INK });
    txt(keyC, CX + 22, 460, "margin = intact accuracy − accuracy with every active neuron clamped", { "font-size": 12.5 });

    // ------------------------------------------------------------ G: the two conditions
    const G = el(svg, "g", {});
    const GX0 = 950, GW = 250;
    txt(G, GX0 + GW / 2, 64, "k50 = the first k with both", { "text-anchor": "middle", "font-size": 15, fill: INK, "font-weight": 600 });
    function gauge(y, lab1, lab2, max, limit, limLab) {
      const g = el(G, "g", {});
      const l1 = txt(g, GX0, y, lab1, { "font-size": 13.5, fill: INK });
      txt(g, GX0, y + 17, lab2, { "font-size": 13.5, fill: INK });
      el(g, "rect", { x: GX0, y: y + 28, width: GW, height: 18, rx: 3, fill: "var(--card)" });
      const bar = el(g, "rect", { x: GX0, y: y + 28, width: 0, height: 18, rx: 3, fill: LES });
      const lx = GX0 + GW * limit / max;
      line(g, lx, y + 23, lx, y + 51, { stroke: INK, "stroke-width": 2 });
      txt(g, lx, y + 66, limLab, { "text-anchor": "middle", "font-size": 12, fill: INK });
      const val = txt(g, GX0 + GW, y + 66, "", { "text-anchor": "end", "font-size": 13, fill: INK, "font-weight": 600 });
      const mark = txt(g, GX0 + GW + 8, y + 43, "", { "font-size": 20, "font-weight": 700 });
      return { l1, bar, val, mark, max };
    }
    const g1 = gauge(104, "", "share of the margin lost (mean)", 1, HALF, "≥ 50%");
    const g2 = gauge(210, "", "accuracy lost by the worst one", 0.5, TOL, "≤ 5 points");
    const res = txt(G, GX0 + GW / 2, 330, "", { "text-anchor": "middle", "font-size": 21, "font-weight": 700 });
    const res2 = txt(G, GX0 + GW / 2, 352, "", { "text-anchor": "middle", "font-size": 13.5, fill: INK });
    const res3 = txt(G, GX0 + GW / 2, 370, "", { "text-anchor": "middle", "font-size": 13.5, fill: INK });

    // ------------------------------------------------------------ S: across the front
    const S = el(svg, "g", { opacity: 0 });
    const SX = 420, SW = 520, SY = 104, SR = 40, n69 = D.summary[0].n;
    txt(S, 620, 64, `across the front: points with a group for it (seed 0, ${n69} budgeted points)`,
        { "text-anchor": "middle", "font-size": 15, fill: INK, "font-weight": 600 });
    const srows = [...D.summary].sort((a, b) => b.sep - a.sep).map((s, i) => {
      const y = SY + i * SR;
      txt(S, SX - 14, y + 17, NAME[s.name], { "text-anchor": "end", "font-size": 16, fill: INK, "font-weight": 600 });
      el(S, "rect", { x: SX, y, width: SW, height: 24, rx: 4, fill: "var(--card)" });
      const bar = el(S, "rect", { x: SX, y, width: 0, height: 24, rx: 4, fill: LES });
      const lab = s.sep ? `${s.sep} of ${s.n} points, median ${s.med} neurons` : `0 of ${s.n}: never`;
      const t = txt(S, SX + SW + 12, y + 17, lab, { "font-size": 14.5, fill: s.sep ? INK : MUTED, opacity: 0 });
      return { bar, t, f: s.sep / s.n };
    });

    // decision (D.comps[1]): first k at which a task without decision loses > TOL, and that loss at the end of the sweep
    const dc = D.comps[1], offLoss = a => Math.max(...a.map((v, b) => dc.with_.includes(b) ? -1 : D.acc0[b] - v));
    const decFirst = dc.ks[Math.max(0, dc.acc.findIndex(a => offLoss(a) > TOL))];
    const decEnd = Math.round(100 * offLoss(dc.acc[dc.acc.length - 1]));
    const CAP = [
      `A computation, e.g. memory, is needed by ${D.comps[0].n_with} of the 20 tasks (orange), not by the other ` +
      `${nT - D.comps[0].n_with} (grey). Lesion = clamp a neuron's rate to its trial average.`,
      "Clamp neurons in the order an optimiser ranks them, one more each time, until the memory tasks lose half their " +
      `margin while no other task loses more than 5 points: here after ${D.comps[0].k50} of ${nA} neurons.`,
      `Decision: after ${decFirst} neurons another task already loses more than 5 points. When the decision tasks have ` +
      `lost half, the others have lost ${decEnd} points. No group passes: decision has no neurons of its own.`,
      "Memory has its own small group at almost every front point (anti's count does not repeat across seeds); " +
      "decision, context, modality and integration at none."];

    function state(ci, kf) {                      // accuracy of every task at fractional sweep position kf (-1 = intact)
      const c = D.comps[ci];
      if (kf < 0) return { acc: D.acc0, k: 0 };
      // between sweep steps i and i + 1 the bars move from k = ks[i] to ks[i + 1]
      const i = Math.min(Math.floor(kf), c.ks.length - 1), f = clamp(kf - i, 0, 1), j = Math.min(i + 1, c.ks.length - 1);
      return { acc: c.acc[i].map((v, b) => lerp(v, c.acc[j][b], f)), k: c.ks[i] };
    }

    function draw(step, t) {
      cap.textContent = CAP[step];
      pills.forEach((p, i) => {
        set(p.r, { fill: i === step ? LES : i < step ? "color-mix(in srgb, var(--les) 30%, var(--bg))" : "var(--card)" });
        set(p.t, { fill: i === step ? "var(--bg)" : INK, "font-weight": i === step ? 600 : 400 });
      });
      const ci = step >= 2 ? 1 : 0, c = D.comps[ci], W = new Set(c.with_);
      const main = step === 3 ? 1 - ease(t / 0.5) : 1;
      [A, C, G].forEach(g => set(g, { opacity: main }));
      set(S, { opacity: step === 3 ? ease((t - 0.3) / 0.5) : 0 });
      srows.forEach((r, i) => {
        const g = step === 3 ? ease((t - 0.8 - i * 0.12) / 0.6) : 0;
        set(r.bar, { width: SW * r.f * g }); set(r.t, { opacity: g });
      });
      if (step === 3) return;

      // sweep position: step 0 intact; step 1 memory, 0.8 s per k; step 2 decision, 0.42 s per k
      const per = step === 1 ? 0.8 : 0.42, kf = step === 0 ? -1 : clamp((t - 0.6) / per, 0, c.ks.length - 1);
      const st = state(ci, Math.floor(kf) + ease((kf - Math.floor(kf)) / 0.5));
      const nK = step === 0 ? 0 : c.ks[Math.min(Math.floor(kf), c.ks.length - 1)];
      const clamped = new Set(c.order.slice(0, nK));
      D.units.forEach(u => {
        const on = clamped.has(u);
        set(pos[u].ring, { opacity: on ? 1 : 0 });
        set(pos[u].shape, { opacity: on ? 0.25 : 0.6 });
      });
      const nE = c.order.slice(0, nK).filter(u => u < D.n_e).length;
      counter.textContent = step === 0 ? "nothing clamped" : `k = ${nK} clamped`;
      counter2.textContent = step === 0 ? "" : `${nE} E, ${nK - nE} I`;

      title.textContent = `clamp k neurons: every task (${NAME[c.name]} tasks in orange)`;
      keyWith.textContent = `needs ${NAME[c.name]} (${c.n_with} tasks)`;
      keyOther.textContent = `does not (${nT - c.n_with})`;
      let on = 0, off = 0;
      st.acc.forEach((a, b) => {
        const lostPts = D.acc0[b] - a, lost = clamp(lostPts / (D.acc0[b] - D.chance[b]), 0, 1);
        const w = W.has(b);
        if (w) on += lost / c.n_with; else off = Math.max(off, lostPts);
        set(bars[b], { height: lost * CH, fill: w ? LES : lostPts > TOL + 1e-9 ? LOSS : GREY });
        set(names[b], { fill: w ? LES : INK, "font-weight": w ? 700 : 400 });
      });
      off = Math.max(off, 0);
      g1.l1.textContent = `tasks that need ${NAME[c.name]}:`;
      g2.l1.textContent = "the other tasks:";
      const ok1 = on >= HALF - 1e-9, ok2 = off <= TOL + 1e-9;
      set(g1.bar, { width: GW * clamp(on, 0, 1), fill: ok1 ? OK : LES });
      set(g2.bar, { width: GW * clamp(off / g2.max, 0, 1), fill: ok2 ? OK : LOSS });
      g1.val.textContent = `${Math.round(100 * on)}%`;
      g2.val.textContent = `${Math.round(100 * off)} points`;
      g1.mark.textContent = step === 0 ? "" : ok1 ? "✓" : "✗"; set(g1.mark, { fill: ok1 ? OK : LOSS });
      g2.mark.textContent = step === 0 ? "" : ok2 ? "✓" : "✗"; set(g2.mark, { fill: ok2 ? OK : LOSS });
      const end = step > 0 && kf >= c.ks.length - 1;
      if (step === 1 && end) {
        res.textContent = `k50(memory) = ${c.k50}`; set(res, { fill: OK });
        res2.textContent = `${c.k50} of ${nA} active neurons (${nE} E, ${nK - nE} I)`;
        res3.textContent = "";
      } else if (step === 2 && end) {
        res.textContent = "not separable"; set(res, { fill: LOSS });
        res2.textContent = "the other tasks break first,";
        res3.textContent = "at every k and every ranking tried";
      } else { res.textContent = ""; res2.textContent = ""; res3.textContent = ""; }
    }

    const section = root.closest("section");
    let cur = -1, t0 = 0, done = false;
    (function frame(now) {
      const shown = !section || section.classList.contains("present");
      if (shown) {
        const step = section ? Math.min(section.querySelectorAll(".k50-frag.visible").length, 3) : 3;
        if (step !== cur) { done = cur === -1 ? step > 0 : step < cur; cur = step; t0 = now; }
        draw(step, done ? 1e3 : (now - t0) / 1000);
      } else cur = -1;
      requestAnimationFrame(frame);
    })(performance.now());
  }

  function init() { document.querySelectorAll(".anim-k50").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
