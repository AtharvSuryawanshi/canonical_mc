// What task variance is (slide "What is task variance?"), on two real E neurons of the like-to-like example network
// (assets/tv_data.js, build_figs.py tv). SVG + requestAnimationFrame, no libraries. Mostly schematic: the input rings,
// two neurons lighting up with their real rates, the response, one dot per trial and neuron; one small bar profile
// per neuron. Neuron 1 (blue) and neuron 2 (grey) are treated identically.
// The step is the number of visible fragments ".tv-frag" (two empty spans in slides.qmd):
//   0  Ctx DM 1 (attend modality 1): 6 trials; neuron 1's and neuron 2's responses change from trial to trial
//   1  Ctx DM 2 (same stimuli, attend modality 2): 4 trials; neuron 1 silent every time (no spread), neuron 2 varies
//   2  every task's task variance, then divided by the largest: each neuron's profile over the 20 tasks
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const E = "var(--E)", INK = "var(--ink)", MUTED = "var(--muted)", GREY = "var(--grey)", LINE = "var(--line2)", N2C = "var(--muted)";
  const ACT = "76,47,216";                                     // input activity (purple, as on the setup slide)
  const FONT = 'Inter, "Segoe UI", -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif';
  const PLAY = [1.5, 1.0], GAP = [0.45, 0.3], INTRO = 0.8;     // per trial: playback and pause (s), per step 0 / 1
  const COL = [E, N2C];

  const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
  const ease = t => { t = clamp(t, 0, 1); return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; };
  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 15, fill: MUTED, "font-family": FONT }, o), s);
  const set = (n, a) => { for (const k in a) n.setAttribute(k, a[k]); };
  const triPath = (x, y, s) => `M ${x} ${y - s * 1.15} L ${x + s} ${y + s * 0.75} L ${x - s} ${y + s * 0.75} Z`;

  function setup(root) {
    const D = window.TV_DATA;
    if (!D) return;
    const cap = root.querySelector(".anim-cap");
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 420", width: "100%" });
    const [A, B] = D.demo;

    // ------------------------------------------------------------ left: task, inputs, two neurons, response
    const title = txt(svg, 30, 30, "", { fill: INK, "font-size": 19, "font-weight": 600 });
    const sub = txt(svg, 30, 54, "", { "font-size": 15 });
    const RING = [{ cx: 120, cy: 160 }, { cx: 120, cy: 310 }], R = 44, NU = A.trials[0].ring1.length;
    const NEU = [{ x: 320, y: 180 }, { x: 320, y: 290 }], NSZ = 15;
    const OX = 475, OY = 235;
    const ang = k => 2 * Math.PI * k / NU;
    const rings = RING.map((c, m) => {
      const g = el(svg, "g", {});
      const lab = txt(g, c.cx, c.cy - R - 16, `modality ${m + 1}`, { "text-anchor": "middle", "font-size": 14 });
      el(g, "circle", { cx: c.cx, cy: c.cy, r: R, fill: "none", stroke: LINE, "stroke-width": 1 });
      const dots = [];
      for (let k = 0; k < NU; k++) {
        const x = c.cx + R * Math.cos(ang(k)), y = c.cy - R * Math.sin(ang(k));
        el(g, "circle", { cx: x, cy: y, r: 5.5, fill: "var(--bg)", stroke: GREY, "stroke-width": 1 });
        dots.push(el(g, "circle", { cx: x, cy: y, r: 5.5, fill: "var(--act)", opacity: 0 }));
      }
      const tag = txt(g, c.cx, c.cy + 5, "attend", { "text-anchor": "middle", "font-size": 13, "font-weight": 600,
                                                     fill: "var(--act)", opacity: 0 });
      NEU.forEach(nu => el(svg, "line", { x1: c.cx + R + 12, y1: c.cy, x2: nu.x - NSZ - 6, y2: nu.y,
                                          stroke: LINE, "stroke-width": 1.3 }));
      return { g, lab, dots, tag };
    });
    const glows = NEU.map((nu, j) => {
      el(svg, "line", { x1: nu.x + NSZ + 6, y1: nu.y, x2: OX - R - 12, y2: OY, stroke: LINE, "stroke-width": 1.3 });
      el(svg, "path", { d: triPath(nu.x, nu.y, NSZ), fill: "var(--bg)" });
      const glow = el(svg, "path", { d: triPath(nu.x, nu.y, NSZ), fill: COL[j], opacity: 0 });
      el(svg, "path", { d: triPath(nu.x, nu.y, NSZ), fill: "none", stroke: COL[j], "stroke-width": 1.6 });
      txt(svg, nu.x, nu.y + NSZ * 0.75 + 19, `neuron ${j + 1}`, { "text-anchor": "middle", fill: COL[j], "font-size": 14 });
      return glow;
    });
    txt(svg, OX, OY - R - 16, "response", { "text-anchor": "middle", "font-size": 14 });
    el(svg, "circle", { cx: OX, cy: OY, r: R, fill: "none", stroke: LINE, "stroke-width": 1 });
    for (let k = 0; k < NU; k++)
      el(svg, "circle", { cx: OX + R * Math.cos(ang(k)), cy: OY - R * Math.sin(ang(k)), r: 3, fill: GREY });
    const arrow = el(svg, "g", { opacity: 0 });
    const arrowLine = el(arrow, "line", { x1: OX, y1: OY, x2: OX, y2: OY, stroke: INK, "stroke-width": 2.6, "stroke-linecap": "round" });
    const arrowHead = el(arrow, "circle", { cx: OX, cy: OY, r: 6, fill: INK });

    // trial timeline (fixation | stimulus | response) with a cursor
    const TL = { x0: 40, x1: 530, y: 392 };
    const ep = A.epochs, tdim = A.tdim, tx = s => TL.x0 + (TL.x1 - TL.x0) * s / tdim;
    const segs = [["fixation", ep.fix1], ["stimulus", ep.stim1], ["response", ep.go1]].map(([name, [s, e]]) => {
      const r = el(svg, "rect", { x: tx(s) + 1, y: TL.y - 9, width: tx(e) - tx(s) - 2, height: 18, rx: 4, fill: "var(--card)" });
      txt(svg, (tx(s) + tx(e)) / 2, TL.y + 5, name, { "text-anchor": "middle", "font-size": 13 });
      return { r, s, e };
    });
    const cursor = el(svg, "line", { x1: TL.x0, x2: TL.x0, y1: TL.y - 14, y2: TL.y + 14, stroke: INK, "stroke-width": 2, opacity: 0 });
    const trialLab = txt(svg, TL.x0, TL.y - 22, "", { "font-size": 13, fill: INK });

    // ------------------------------------------------------------ middle: one dot per trial, one row per neuron
    const COLX = [610, 690], RH = 92, ROWB = [228, 340];        // task columns; row height; row baselines
    txt(svg, 650, 92, "each trial's response", { "text-anchor": "middle", "font-size": 14 });
    ROWB.forEach((b, j) => {
      el(svg, "line", { x1: 580, x2: 724, y1: b + 8, y2: b + 8, stroke: LINE, "stroke-width": 1 });
      el(svg, "path", { d: triPath(566, b - RH / 2, 7), fill: "var(--bg)", stroke: COL[j], "stroke-width": 1.4 });
    });
    [A, B].forEach((d, i) => txt(svg, COLX[i], ROWB[1] + 30, d.name, { "text-anchor": "middle", "font-size": 13, fill: INK }));
    const word = (lo, hi) => { const s = hi - lo; return s < 0.05 ? "≈ 0" : s < 0.25 ? "small" : "large"; };
    // spread[task][neuron]
    const spread = [A, B].map((d, i) => [0, 1].map(j => {
      const g = el(svg, "g", { opacity: 0 }), cy = v => ROWB[j] - RH * v;
      const dots = d.trials.map((t, k) => el(g, "circle", { cx: COLX[i] + (k % 2 ? 6 : -6), cy: cy(t.resp[j]), r: 5.5,
                                                             fill: COL[j], "fill-opacity": 0.8, stroke: "var(--bg)",
                                                             "stroke-width": 1.1, opacity: 0 }));
      const v = d.trials.map(t => t.resp[j]), lo = Math.min(...v), hi = Math.max(...v);
      const br = el(g, "path", { d: `M ${COLX[i] + 16} ${cy(hi)} h 5 V ${cy(lo)} h -5`, fill: "none", stroke: INK,
                                 "stroke-width": 1.4, opacity: 0 });
      const brLab = txt(g, COLX[i] + 25, (cy(hi) + cy(lo)) / 2 + 4, word(lo, hi), { "font-size": 12.5, fill: INK, opacity: 0 });
      return { g, dots, br, brLab };
    }));

    // ------------------------------------------------------------ right: profiles over the 20 tasks, one row per neuron
    const BX0 = 790, BW = 430, nT = D.tasks.length, bw = BW / nT;
    const rows = [{ base: 210, H: 100 }, { base: 382, H: 100 }];
    const tvMax = D.tv.map(v => Math.max(...v));
    const rowG = rows.map((row, j) => {
      el(svg, "line", { x1: BX0 - 4, x2: BX0 + BW, y1: row.base, y2: row.base, stroke: GREY, "stroke-width": 1 });
      const bars = D.tv[j].map((_, i) => el(svg, "rect", { x: BX0 + i * bw + 2, width: bw - 4, y: row.base, height: 0,
                                                            rx: 2, fill: COL[j], opacity: 0.85 }));
      [[0, 6, "Go / Anti"], [6, 16, "decisions"], [16, 20, "matching"]].forEach(([a, b, name]) => {
        const x0 = BX0 + a * bw + 3, x1 = BX0 + b * bw - 3;
        el(svg, "path", { d: `M ${x0} ${row.base + 7} v 4 H ${x1} v -4`, fill: "none", stroke: GREY, "stroke-width": 1 });
        txt(svg, (x0 + x1) / 2, row.base + 24, name, { "text-anchor": "middle", "font-size": 12.5 });
      });
      const ttl = txt(svg, BX0 - 4, row.base - row.H - 24, "", { fill: COL[j], "font-size": 15 });
      const ax = txt(svg, BX0 - 10, 0, "", { "text-anchor": "end", "font-size": 12 });
      return { bars, ttl, ax };
    });
    const barLab = [A, B].map(d => txt(svg, 0, 0, d.name, { "font-size": 12, fill: INK, opacity: 0 }));
    const leaders = [A, B].map(() => el(svg, "line", { stroke: INK, "stroke-width": 0.8, opacity: 0 }));

    const CAP = [
      "Two neurons, one task (Ctx DM 1: attend modality 1, point to the stronger stimulus), trial after trial with " +
      "different stimuli. How much does each neuron's response change from trial to trial?",
      "Same stimuli, other task (Ctx DM 2: attend modality 2). Neuron 1 stays silent on every trial: task variance " +
      "≈ 0. Neuron 2 still varies.",
      "Task variance in every task, divided by the largest: each neuron's profile over the 20 tasks. Neuron 1 is " +
      "specific to Ctx DM 1; neuron 2 takes part in many tasks. Next: are neurons with similar profiles connected?"];

    // one trial of demo d at u in [0, 1] (outside: idle, neurons dark)
    function showTrial(d, k, u, label) {
      const tr = d.trials[k], att = d === A ? 0 : 1, s = Math.floor(clamp(u, 0, 0.9999) * d.tdim);
      const live = u >= 0 && u <= 1;
      const inStim = live && s >= d.epochs.stim1[0] && s < d.epochs.stim1[1];
      const inGo = live && s >= d.epochs.go1[0];
      rings.forEach((rg, m) => {
        const v = m ? tr.ring2 : tr.ring1;
        rg.dots.forEach((dot, i) => set(dot, { opacity: inStim ? v[i] / 100 : 0 }));
        set(rg.g, { opacity: m === att ? 1 : 0.45 });
        set(rg.tag, { opacity: m === att ? 1 : 0 });
        set(rg.lab, { fill: m === att ? "var(--act)" : MUTED, "font-weight": m === att ? 600 : 400 });
      });
      const si = Math.min(s, tr.rate[0].length - 1);
      glows.forEach((g, j) => set(g, { opacity: live ? tr.rate[j][si] / 100 : 0 }));
      const ex = OX + (R - 8) * Math.cos(tr.target), ey = OY - (R - 8) * Math.sin(tr.target);
      set(arrow, { opacity: inGo ? 1 : 0 });
      set(arrowLine, { x2: ex, y2: ey }); set(arrowHead, { cx: ex, cy: ey });
      set(cursor, { opacity: live ? 1 : 0, x1: tx(s), x2: tx(s) });
      segs.forEach(sg => set(sg.r, { fill: live && s >= sg.s && s < sg.e ? "var(--line)" : "var(--card)" }));
      trialLab.textContent = label ? `trial ${k + 1} of ${d.trials.length} shown` : "";
    }

    // play demo i's trials; returns seconds since the last trial ended (negative while playing)
    function play(i, t, speed) {
      const d = [A, B][i], per = PLAY[speed] + GAP[speed], n = d.trials.length, tt = t - INTRO;
      const k = clamp(Math.floor(tt / per), 0, n - 1), u = (tt - k * per) / PLAY[speed];
      showTrial(d, k, tt < 0 ? -1 : u, tt >= 0 && tt < n * per);
      spread[i].forEach(sp => sp.dots.forEach((dot, m) => set(dot, { opacity: tt > m * per + PLAY[speed] ? 1 : 0 })));
      return tt - n * per;
    }
    const fill = i => spread[i].forEach(sp => sp.dots.forEach(dot => set(dot, { opacity: 1 })));

    // bars: growth of the two demo tasks (0-1), of the rest (step 2, seconds), norm = 0 raw .. 1 profile
    function bars(growA, growB, growRest, norm) {
      const scale = 0.6 + 0.4 * norm;                          // raw: largest bar at 60% height; profile: 100%
      rows.forEach((row, j) => {
        rowG[j].bars.forEach((b, i) => {
          const g = i === A.task_index ? growA : i === B.task_index ? growB : ease((growRest - i * 0.05) / 0.5);
          const h = row.H * scale * (D.tv[j][i] / tvMax[j]) * g;
          set(b, { y: row.base - h, height: h });
        });
        rowG[j].ttl.textContent = `neuron ${j + 1}: ` + (norm > 0.5 ? "profile (÷ largest, 0 to 1)" : "task variance in each task");
        set(rowG[j].ax, { y: row.base - row.H * scale + 4 });
        rowG[j].ax.textContent = norm > 0.5 ? "1" : "";
      });
      [A, B].forEach((d, k) => {                               // labels above row 1, with leader lines
        const i = d.task_index, xc = BX0 + i * bw + bw / 2, g = k ? growB : growA, on = g > 0 ? 1 : 0;
        const y = rows[0].base - rows[0].H - 2 + k * 22;
        set(barLab[k], { x: xc + (k ? 7 : -7), y, "text-anchor": k ? "start" : "end", opacity: on });
        const top = rows[0].base - rows[0].H * scale * (D.tv[0][i] / tvMax[0]) * g;
        set(leaders[k], { x1: xc, x2: xc, y1: Math.max(Math.min(top - 3, rows[0].base - 4), y + 3), y2: y - 4, opacity: on });
      });
    }

    function draw(step, t) {
      cap.textContent = CAP[step];
      title.textContent = step === 0 ? `Task: ${A.name}` : step === 1 ? `Task: ${B.name}` : "Every task";
      sub.textContent = step === 0 ? "two stimuli in each modality; attend modality 1, point to the stronger one"
        : step === 1 ? "the same kind of stimuli; attend modality 2, point to the stronger one"
          : "task variance: how much the response changes across the trials of each task";
      const end = [-1, -1];
      if (step === 0) end[0] = play(0, t, 0);
      else {
        fill(0); end[0] = 1e3;
        if (step === 1) end[1] = play(1, t, 1);
        else { fill(1); end[1] = 1e3; showTrial(B, 0, 2, false); }
      }
      spread.forEach((col, i) => col.forEach(sp => {
        set(sp.g, { opacity: i === 0 || step >= 1 ? 1 : 0 });
        const a = clamp(end[i] / 0.5, 0, 1);
        set(sp.br, { opacity: a }); set(sp.brLab, { opacity: a });
      }));
      const gA = step === 0 ? ease((end[0] - 0.4) / 0.8) : 1;
      const gB = step === 0 ? 0 : step === 1 ? ease((end[1] - 0.4) / 0.8) : 1;
      bars(gA, gB, step >= 2 ? t : 0, step >= 2 ? ease((t - 2.2) / 1.2) : 0);
    }

    const section = root.closest("section");
    let cur = -1, t0 = 0, done = false;
    (function frame(now) {
      const shown = !section || section.classList.contains("present");
      if (shown) {
        const step = section ? Math.min(section.querySelectorAll(".tv-frag.visible").length, 2) : 2;
        if (step !== cur) { done = cur === -1 ? step > 0 : step < cur; cur = step; t0 = now; }
        draw(step, done ? 1e3 : (now - t0) / 1000);
      } else cur = -1;
      requestAnimationFrame(frame);
    })(performance.now());
  }

  function init() { document.querySelectorAll(".anim-tv").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
