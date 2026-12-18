// Slide "Clamping the 9 memory neurons breaks only memory tasks": the memory k50 group of front66 g3_35 seed 0, one
// thing per click. Data: assets/k50_clamp_data_f66.js (window.K50_CLAMP; results/scripts/compute/k50_clamp_data.py: 16 fixed
// noise-free trials per shown task, re-simulated intact and with the 9 neurons mean-clamped; 20-task accuracies from
// the k50 cache). SVG + requestAnimationFrame, no libraries; every colour is a CSS variable (light / dark).
// The step is the number of visible ".k50c-frag" spans:
//   0  Dly Anti, intact: the 16 trials in state space (top 3 PCs), the answers on the output ring, the score
//   1  the 9 neurons clamped (orange rings, as on the previous two slides): Dly Anti fails
//   2  DM 1, intact
//   3  DM 1, the same 9 clamped: nothing happens
//   4  all 20 tasks, intact (outline) and with the 9 clamped (bar); memory tasks in the memory colour
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const INK = "var(--ink)", MUTED = "var(--muted)", LES = "var(--les)", MEM = "var(--u-memory)", GREY = "var(--grey)";
  const OK = "var(--front)", BAD = "var(--loss)";
  // 16 directions: the cyclic ramp of lesion_ring_anim.js (blue, green, amber, red)
  const ANCH = ["var(--E)", "var(--u-dm)", "var(--u-rt)", "var(--I)"];
  const dcol = i => {
    const s = i / 4, a = Math.floor(s) % 4, b = (a + 1) % 4, t = s - Math.floor(s);
    return `color-mix(in srgb, ${ANCH[b]} ${(100 * t).toFixed(0)}%, ${ANCH[a]})`;
  };
  const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
  const ease = t => { t = clamp(t, 0, 1); return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; };
  const pop = t => { t = clamp(t, 0, 1); const c = 1.7; return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2); };
  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 18, fill: MUTED, "font-family": FONT }, o), s);
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const tri = (x, y, s) => `M ${x} ${y - s * 1.15} L ${x + s} ${y + s * 0.75} L ${x - s} ${y + s * 0.75} Z`;
  const pct = v => { const p = 100 * v; return `${Math.abs(p - Math.round(p)) < 0.05 ? Math.round(p) : p.toFixed(1)}%`; };
  const STEP_S = 0.06;                    // seconds per data step (40 ms of trial time)

  function setup(root) {
    const D = window.K50_CLAMP;
    if (!D) return;
    const W = 1240, H = 530;
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" });
    const group = new Set(D.group);

    // ================================================================ trial view (steps 0-3)
    const TV = el(svg, "g", {});
    // ---- header: task and condition
    const head = txt(TV, 800, 36, "", { "text-anchor": "middle", "font-size": 30, fill: INK, "font-weight": 650 });
    const hTask = el(head, "tspan", {}), hSep = el(head, "tspan", { fill: MUTED, "font-weight": 400 }, "   ");
    const hCond = el(head, "tspan", { "font-size": 23, "font-weight": 600 });

    // ---- the network: the 202 active neurons, the layout of the previous slide (same seed and order)
    const NETX = 186;
    txt(TV, NETX, 70, `${D.units.length} neurons`, { "text-anchor": "middle", "font-size": 19, fill: INK, "font-weight": 600 });
    let seed = 11;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const COLS = 14, X0 = 40, Y0 = 108, GX = 22.4, GY = 21;
    const order = D.units.map((u, i) => i).sort(() => rnd() - 0.5);
    const rings = [];
    order.forEach((i, k) => {
      const u = D.units[i], x = X0 + (k % COLS) * GX + (rnd() - 0.5) * 6, y = Y0 + Math.floor(k / COLS) * GY + (rnd() - 0.5) * 5;
      const isE = u < D.n_e;
      const shape = isE ? el(TV, "path", { d: tri(x, y, 4.1), fill: "var(--E)", opacity: 0.6 })
        : el(TV, "circle", { cx: x, cy: y, r: 3.7, fill: "var(--I)", opacity: 0.6 });
      if (group.has(u)) rings.push({ u, x, y, shape, ring: el(TV, "circle", { cx: x, cy: y, r: 9, fill: "none", stroke: LES, "stroke-width": 2.6, opacity: 0 }) });
    });
    rings.sort((a, b) => D.group.indexOf(a.u) - D.group.indexOf(b.u));
    const lg = el(TV, "g", {});
    el(lg, "path", { d: tri(NETX - 34, 434, 5), fill: "var(--E)" }); txt(lg, NETX - 24, 440, "E", { "font-size": 17 });
    el(lg, "circle", { cx: NETX + 18, cy: 434, r: 4.6, fill: "var(--I)" }); txt(lg, NETX + 28, 440, "I", { "font-size": 17 });
    const cnt = txt(TV, NETX, 482, "", { "text-anchor": "middle", "font-size": 24, "font-weight": 650 });
    const cnt2 = txt(TV, NETX, 508, "", { "text-anchor": "middle", "font-size": 18 });

    // ---- state space: top 3 PCs of the intact rates, slowly turning box
    const SX = 615, SY = 262, SS = 165;
    const SP = el(TV, "g", {});
    txt(TV, SX, 70, "network state", { "text-anchor": "middle", "font-size": 19, fill: INK, "font-weight": 600 });
    const box = el(SP, "path", { fill: "none", stroke: "var(--line2)", "stroke-width": 1.2 });
    const axl = ["PC1", "PC2", "PC3"].map(s => txt(SP, 0, 0, s, { "text-anchor": "middle", "font-size": 16 }));
    const ghosts = [], paths = [], heads = [];
    for (let d = 0; d < 16; d++) ghosts.push(el(SP, "path", { fill: "none", stroke: GREY, "stroke-width": 1.4, opacity: 0, "stroke-linejoin": "round" }));
    for (let d = 0; d < 16; d++) paths.push(el(SP, "path", { fill: "none", stroke: dcol(d), "stroke-width": 2, opacity: 0.8, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    for (let d = 0; d < 16; d++) heads.push(el(SP, "circle", { r: 5.5, fill: dcol(d), stroke: "var(--bg)", "stroke-width": 1.2 }));

    // ---- output ring: targets (open) and the network's answers (dots)
    const RX = 1025, RY = 205, R = 104;
    txt(TV, RX, 70, "output", { "text-anchor": "middle", "font-size": 19, fill: INK, "font-weight": 600 });
    el(TV, "circle", { cx: RX, cy: RY, r: R, fill: "none", stroke: "var(--ax)", "stroke-width": 1.4 });
    const tgts = [], ans = [];
    for (let d = 0; d < 16; d++) tgts.push(el(TV, "circle", { r: 8, fill: "none", stroke: dcol(d), "stroke-width": 2.4, opacity: 0 }));
    for (let d = 0; d < 16; d++) ans.push(el(TV, "circle", { r: 6, fill: dcol(d), stroke: "var(--bg)", "stroke-width": 1.2, opacity: 0 }));
    const lgO = el(TV, "g", {});
    el(lgO, "circle", { cx: RX - 92, cy: RY + R + 30, r: 6.5, fill: "none", stroke: INK, "stroke-width": 2 });
    txt(lgO, RX - 80, RY + R + 36, "correct", { "font-size": 16 });
    el(lgO, "circle", { cx: RX + 12, cy: RY + R + 30, r: 5.5, fill: INK });
    txt(lgO, RX + 24, RY + R + 36, "answer", { "font-size": 16 });
    const score = txt(TV, RX, 400, "", { "text-anchor": "middle", "font-size": 30, "font-weight": 700 });
    const score2 = txt(TV, RX, 428, "", { "text-anchor": "middle", "font-size": 18 });

    // ---- epochs and the time cursor
    const TLX0 = 420, TLX1 = 1190, TLY = 470, TLH = 30;
    const TL = el(TV, "g", {});
    const BAND = { fix1: ["fixation", "var(--card)"], stim1: ["stimulus", "color-mix(in srgb, var(--u-rt) 30%, var(--bg))"],
                   delay1: ["delay", "color-mix(in srgb, var(--E) 22%, var(--bg))"],
                   go1: ["response", "color-mix(in srgb, var(--front) 22%, var(--bg))"] };
    const cursor = el(svg, "line", { y1: TLY - 6, y2: TLY + TLH + 6, stroke: INK, "stroke-width": 2.5 });
    TV.appendChild(cursor);

    // ================================================================ all 20 tasks (step 4)
    const BV = el(svg, "g", { opacity: 0 });
    const memIdx = D.tasks.map((_, j) => j).filter(j => D.memory[j]);
    const othIdx = D.tasks.map((_, j) => j).filter(j => !D.memory[j]);
    const RH = 37, BH = 23, BY0 = 92, NW = 150, BW = 300;
    const barRows = [];
    [[memIdx, 70, "need memory", MEM], [othIdx, 668, "no memory needed", MUTED]].forEach(([idx, x0, lab, col], c) => {
      const bx = x0 + NW + 14;
      txt(BV, bx, 52, lab, { "font-size": 21, fill: col, "font-weight": 650 });
      idx.forEach((j, r) => {
        const y = BY0 + r * RH, hot = D.tasks[j] === "Dly Anti" || D.tasks[j] === "DM 1";
        txt(BV, bx - 12, y + BH / 2 + 6, D.tasks[j], { "text-anchor": "end", "font-size": 19, fill: INK, "font-weight": hot ? 700 : 400 });
        el(BV, "rect", { x: bx, y, width: BW * D.acc0[j], height: BH, rx: 3, fill: "none", stroke: "var(--ax)", "stroke-width": 1.2 });
        const bar = el(BV, "rect", { x: bx, y, width: 0, height: BH, rx: 3, fill: c === 0 ? MEM : GREY });
        const val = txt(BV, bx + BW + 12, y + BH / 2 + 6, "", { "font-size": 18, fill: c === 0 ? MEM : MUTED, "font-weight": c === 0 ? 650 : 400 });
        barRows.push({ j, bar, val, r, c });
      });
      const ay = BY0 + (c === 0 ? memIdx.length : othIdx.length) * RH + 4;
      el(BV, "line", { x1: bx, x2: bx + BW, y1: ay, y2: ay, stroke: "var(--ax)" });
      [[0, "0"], [0.5, "50"], [1, "100%"]].forEach(([v, s]) => {
        el(BV, "line", { x1: bx + BW * v, x2: bx + BW * v, y1: ay, y2: ay + 5, stroke: "var(--ax)" });
        txt(BV, bx + BW * v, ay + 23, s, { "text-anchor": "middle", "font-size": 16 });
      });
      if (c === 1) {
        txt(BV, bx, ay + 62, "accuracy, 9 neurons clamped; outline: intact", { "font-size": 16 });
      }
    });

    // ================================================================ drawing
    let curTask = null, ep = null;
    function buildTimeline(name) {
      const Tr = D.trials[name];
      while (TL.firstChild) TL.removeChild(TL.firstChild);
      const xs = t => TLX0 + (TLX1 - TLX0) * t / (Tr.T - 1);
      ["fix1", "stim1", "delay1", "go1"].forEach(k => {
        if (!Tr.epochs[k]) return;
        const a = Tr.epochs[k][0] == null ? 0 : Tr.epochs[k][0], b = Tr.epochs[k][1] == null ? Tr.T - 1 : Tr.epochs[k][1];
        el(TL, "rect", { x: xs(a), y: TLY, width: xs(b) - xs(a), height: TLH, fill: BAND[k][1] });
        txt(TL, (xs(a) + xs(b)) / 2, TLY + TLH / 2 + 6, BAND[k][0], { "text-anchor": "middle", "font-size": 17, fill: INK });
      });
      ep = { go: Tr.epochs.go1[0], xs };
      // box bounds over both conditions
      const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
      [Tr.P0, Tr.P1].forEach(P => P.forEach(tr => tr.forEach(p => p.forEach((v, k) => { lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v); }))));
      const c = lo.map((v, k) => (v + hi[k]) / 2), h = lo.map((v, k) => (hi[k] - v) / 2 * 1.06);
      const rad = Math.hypot(h[0], h[1], h[2]);
      ep.norm = p => [(p[0] - c[0]) / rad, (p[1] - c[1]) / rad, (p[2] - c[2]) / rad];
      ep.h = h.map(v => v / rad);
      Tr.target.forEach((a, d) => set(tgts[d], { cx: RX + R * Math.cos(a), cy: RY - R * Math.sin(a) }));
      curTask = name;
    }
    function proj(p, az, el_) {
      const ca = Math.cos(az), sa = Math.sin(az), ce = Math.cos(el_), se = Math.sin(el_);
      const u = -p[0] * sa + p[1] * ca, v = p[2] * ce - (p[0] * ca + p[1] * sa) * se;
      return [SX + SS * u, SY - SS * v];
    }
    const pathOf = (tr, n, az, e) => tr.slice(0, n).map((p, k) => { const q = proj(ep.norm(p), az, e); return `${k ? "L" : "M"}${q[0].toFixed(1)},${q[1].toFixed(1)}`; }).join("");

    function drawTrial(name, clamped, t) {
      if (curTask !== name) buildTimeline(name);
      const Tr = D.trials[name], P = clamped ? Tr.P1 : Tr.P0, A = clamped ? Tr.a1 : Tr.a0;
      // header
      hTask.textContent = name;
      hCond.textContent = clamped ? `${D.group.length} neurons clamped` : "intact";
      set(hCond, { fill: clamped ? LES : MUTED });
      // network: rings pop in one by one when clamped (0 - 1.1 s)
      const t0 = clamped ? 1.5 : 0.3;            // trial start
      rings.forEach((r, i) => {
        const g = clamped ? pop((t - 0.1 - i * 0.1) / 0.35) : 0;
        set(r.ring, { opacity: clamp(g, 0, 1), r: 9 * Math.max(g, 0.01) });
        set(r.shape, { opacity: clamped && g > 0.5 ? 0.3 : 0.6 });
      });
      const nOn = clamped ? clamp(Math.floor((t - 0.1) / 0.1) + 1, 0, rings.length) : 0;
      cnt.textContent = clamped ? `${nOn} clamped` : "nothing clamped";
      set(cnt, { fill: clamped ? LES : MUTED });
      const nE = rings.slice(0, nOn).filter(r => r.u < D.n_e).length;
      cnt2.textContent = clamped && nOn > 0 ? `${nE} E, ${nOn - nE} I` : "";
      // time
      const k = clamp(Math.floor((t - t0) / STEP_S), 0, Tr.T - 1), started = t >= t0;
      const n = started ? k + 1 : 0, end = started && k >= Tr.T - 1;
      const sweep = clamp((t - t0) / (Tr.T * STEP_S), 0, 1);
      const az = (-118 + 60 * ease(sweep)) * Math.PI / 180, e = (30 - 8 * ease(sweep)) * Math.PI / 180;
      // box
      const hh = ep.h, cs = [];
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) cs.push([sx * hh[0], sy * hh[1], sz * hh[2]]);
      const segs = [];
      cs.forEach((a, i) => cs.forEach((b, j) => {
        if (j > i && [0, 1, 2].filter(q => a[q] !== b[q]).length === 1) {
          const p = proj(a, az, e), q = proj(b, az, e);
          segs.push(`M${p[0].toFixed(1)},${p[1].toFixed(1)}L${q[0].toFixed(1)},${q[1].toFixed(1)}`);
        }
      }));
      set(box, { d: segs.join("") });
      [[[0, -1.12, -1], 0], [[-1.12, 0, -1], 1], [[-1, -1.12, 0], 2]].forEach(([s, q]) => {
        const p = proj([s[0] * hh[0], s[1] * hh[1], s[2] * hh[2]], az, e);
        set(axl[q], { x: p[0].toFixed(1), y: (p[1] + 6).toFixed(1) });
      });
      for (let d = 0; d < 16; d++) {
        set(paths[d], { d: n > 1 ? pathOf(P[d], n, az, e) : "" });
        // clamped: the intact trajectories as faint grey ghosts
        set(ghosts[d], { d: clamped ? pathOf(Tr.P0[d], n, az, e) : "", opacity: clamped ? 0.35 : 0 });
        if (n > 0) {
          const q = proj(ep.norm(P[d][n - 1]), az, e);
          set(heads[d], { cx: q[0].toFixed(1), cy: q[1].toFixed(1), opacity: 1 });
        } else set(heads[d], { opacity: 0 });
        // output: targets from the go cue, answers move out along the decoded angle during the response
        const sinceGo = k - ep.go;
        set(tgts[d], { opacity: started && sinceGo >= 0 ? 1 : 0 });
        const rr = started && sinceGo >= 1 ? R * 0.78 * ease(sinceGo / 6) : 0;
        const a = A[d][k];
        set(ans[d], { cx: RX + rr * Math.cos(a), cy: RY - rr * Math.sin(a), opacity: started && sinceGo >= 1 ? 1 : 0 });
      }
      // cursor and score
      const cx = ep.xs(k);
      set(cursor, { x1: cx, x2: cx, opacity: started ? 1 : 0.4 });
      const ok = clamped ? Tr.ok1 : Tr.ok0, good = ok >= 14;
      const sp = end ? pop((t - t0 - Tr.T * STEP_S) / 0.45) : 0;
      score.textContent = end ? `${ok} / ${Tr.n} correct` : "";
      set(score, { fill: good ? OK : BAD, opacity: clamp(sp, 0, 1),
                   transform: `translate(${RX} 400) scale(${0.6 + 0.4 * sp}) translate(${-RX} -400)` });
      score2.textContent = end ? (clamped ? `all test trials: ${pct(Tr.acc0)} → ${pct(Tr.acc1)}` : `all test trials: ${pct(Tr.acc0)}`) : "";
      set(score2, { fill: INK, opacity: clamp((t - t0 - Tr.T * STEP_S - 0.3) / 0.4, 0, 1) });
    }

    function drawBars(t) {
      barRows.forEach(b => {
        const j = b.j, a0 = D.acc0[j], a1 = D.acc1[j];
        const g0 = ease((t - 0.5 - 0.035 * (b.r + 11 * b.c)) / 0.4);               // rows come in at intact accuracy
        const g1 = ease((t - 1.8 - 0.06 * b.r) / 0.9);                              // then the clamp
        set(b.bar, { width: BW * g0 * (a0 + (a1 - a0) * g1) });
        const dv = Math.round(100 * (a1 - a0));
        b.val.textContent = g1 > 0.98 ? (dv === 0 ? "0" : `−${Math.abs(dv)}`) : "";
      });
    }

    function draw(step, t) {
      if (step <= 3) {
        set(TV, { opacity: 1 }); set(BV, { opacity: 0 });
        drawTrial(step < 2 ? "Dly Anti" : "DM 1", step % 2 === 1, t);
      } else {
        set(TV, { opacity: 1 - ease(t / 0.45) });
        set(BV, { opacity: ease((t - 0.35) / 0.4) });
        drawBars(t);
      }
    }

    const section = root.closest("section");
    let cur = -1, t0 = 0, done = false;
    (function frame(now) {
      const shown = !section || section.classList.contains("present");
      if (shown) {
        const step = section ? Math.min(section.querySelectorAll(".k50c-frag.visible").length, 4) : 0;
        if (step !== cur) { done = cur === -1 ? step > 0 : step < cur; cur = step; t0 = now; }
        draw(step, done ? 1e3 : (now - t0) / 1000);
      } else cur = -1;
      requestAnimationFrame(frame);
    })(performance.now());
  }

  function init() { document.querySelectorAll(".anim-k50c").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
