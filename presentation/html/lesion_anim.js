// How the lesions work (slide "Lesions: ..."), on one real network (assets/lesion_data.js, build_figs.py lesion:
// L1 front point f42 seed 1, E groups of 10 = 5% of E, mean-clamped, from front_all.py part lesion).
// SVG + requestAnimationFrame, no libraries. The step is the number of visible fragments ".les-frag" (three spans):
//   0  pick: every E neuron sized by its task variance on the demo task; the top 5% of E get orange rings
//   1  clamp: three of them, trial-by-trial rates collapse onto their trial average
//   2  test all 20 tasks: accuracy drop on each, own task / shares a functional unit / shares none (unit dots)
//   3  every task: the rows stack into the 20 x 20 damage matrix, unit dots on rows and columns, grey dot =
//      no shared unit; random groups for reference; AUC of lesion_components.py
// Every plot has both axes drawn and titled; the rule of the pick (task, top 5%, task variance) stays on screen.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const E = "var(--E)", I = "var(--I)", INK = "var(--ink)", MUTED = "var(--muted)", GREY = "var(--grey)", AX = "var(--ax)";
  const LES = "var(--les)";                                      // the picked (clamped) group
  const LOSS = "var(--loss)", LOSS2 = "var(--loss2)";                  // accuracy loss: own task / tasks sharing a unit
  const FONT = 'Inter, "Segoe UI", -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif';
  const STEPS = ["1: pick top 5% by task variance", "2: clamp to trial average", "3: test all 20 tasks",
                 "4: repeat for every task"];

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
  const heat = v => {                                          // accuracy loss 0 .. 0.2+ : white -> red
    const a = clamp(v / 0.2, 0, 1);
    return `color-mix(in srgb, var(--loss) ${(100 * a).toFixed(1)}%, var(--bg))`;
  };
  const pts = v => (v > 0.0005 ? "−" : "") + (100 * v).toFixed(1);   // loss (fraction) -> accuracy change, % points
  const line = (p, x1, y1, x2, y2, o) => el(p, "line", Object.assign({ x1, y1, x2, y2, stroke: AX, "stroke-width": 1 }, o));
  const vtitle = (p, x, y, s, o) => txt(p, x, y, s, Object.assign({ "text-anchor": "middle", "font-size": 13,
                                                                     transform: `rotate(-90 ${x} ${y})` }, o));
  // y axis: line at x from y0 (bottom) to y1 (top); ticks [[y, label]]
  function yAxis(p, x, y0, y1, ticks, fs) {
    line(p, x, y0, x, y1);
    ticks.forEach(([y, s]) => { line(p, x - 4, y, x, y); txt(p, x - 7, y + 4, s, { "text-anchor": "end", "font-size": fs || 12 }); });
  }

  function setup(root) {
    const D = window.LESION_DATA;
    if (!D) return;
    const cap = root.querySelector(".anim-cap");
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "0 0 1240 485", width: "100%" });
    const a = D.demo, task = D.tasks[a], group = new Set(D.groups[a]), nT = D.tasks.length;

    // ------------------------------------------------------------ progress strip
    const PW = 292;
    const pills = STEPS.map((s, i) => {
      const x = 20 + i * (PW + 8), g = el(svg, "g", {});
      const r = el(g, "rect", { x, y: 6, width: PW, height: 28, rx: 14, fill: "var(--card)" });
      const t = txt(g, x + PW / 2, 25.5, s, { "text-anchor": "middle", "font-size": 14.5 });
      return { r, t };
    });

    // ------------------------------------------------------------ A: the network, E sized by task variance (stays)
    const A = el(svg, "g", {});
    const tvE = D.tv.slice(0, D.n_e), tvMax = Math.max(...tvE);
    let seed = 7;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const COLS = 16, X0 = 46, Y0 = 108, GX = 17.5, GY = 16.2;
    const order = Array.from({ length: D.n }, (_, i) => i).sort(() => rnd() - 0.5);   // E and I mixed in the cloud
    const neurons = order.map((u, k) => {
      const x = X0 + (k % COLS) * GX + (rnd() - 0.5) * 7, y = Y0 + Math.floor(k / COLS) * GY + (rnd() - 0.5) * 6;
      const isE = u < D.n_e;
      const shape = isE ? el(A, "path", { d: tri(x, y, 3.2), fill: E, opacity: 0.55 })
        : el(A, "circle", { cx: x, cy: y, r: 2.8, fill: I, opacity: 0.55 });
      return { u, x, y, isE, shape, ring: null };
    });
    neurons.filter(n => group.has(n.u)).forEach(n => {
      n.ring = el(A, "circle", { cx: n.x, cy: n.y, r: 10, fill: "none", stroke: LES, "stroke-width": 2.2, opacity: 0 });
      n.bar = el(A, "line", { x1: n.x - 6, x2: n.x + 6, y1: n.y + 13, y2: n.y + 13, stroke: INK, "stroke-width": 2.4, opacity: 0 });
    });
    txt(A, 186, 62, `the network, task: ${task}`, { "text-anchor": "middle", "font-size": 15, fill: INK, "font-weight": 600 });
    const lg0 = el(A, "g", {});                                 // E / I key (always)
    el(lg0, "path", { d: tri(104, 79, 4), fill: E }); txt(lg0, 113, 84, `E (${D.n_e})`, { "font-size": 13 });
    el(lg0, "circle", { cx: 196, cy: 79, r: 3.5, fill: I }); txt(lg0, 205, 84, `I (${D.n - D.n_e})`, { "font-size": 13 });
    const lg1 = el(A, "g", { opacity: 0 });                     // size = task variance (from step 0, stays)
    el(lg1, "path", { d: tri(36, 384, 3), fill: E }); el(lg1, "path", { d: tri(52, 383, 7), fill: E });
    txt(lg1, 66, 388, `size = task variance on ${task}`, { "font-size": 13.5, fill: INK });
    const lg2 = el(A, "g", { opacity: 0 });                     // the pick rule (stays)
    el(lg2, "circle", { cx: 44, cy: 406, r: 8, fill: "none", stroke: LES, "stroke-width": 2.2 });
    txt(lg2, 66, 411, `picked: top 5% of E by task variance (${D.m} of ${D.n_e})`, { "font-size": 13.5, fill: INK });
    const lg3 = el(A, "g", { opacity: 0 });                     // clamped (from step 1)
    line(lg3, 37, 430, 51, 430, { stroke: INK, "stroke-width": 2.4 });
    txt(lg3, 66, 434, "clamped to its trial-averaged rate", { "font-size": 13.5, fill: INK });

    // ------------------------------------------------------------ B: clamping three of them
    const B = el(svg, "g", { opacity: 0 });
    const BX = 440, BW = 280, BH = 64, BY = [98, 192, 286];
    const T = D.traces[0].mean.length, dt = D.dt || 20, px = s => BX + BW * s / (T - 1);
    txt(B, BX + BW / 2, 62, `three picked neurons, ${D.traces[0].trials.length} trials each`,
        { "text-anchor": "middle", "font-size": 15, fill: INK, "font-weight": 600 });
    vtitle(B, BX - 40, (BY[0] + BY[2] + BH) / 2, "firing rate (÷ its max)");
    const traces = D.traces.map((tr, j) => {
      const y0 = BY[j] + BH, py = v => y0 - BH * v / 100;
      yAxis(B, BX - 6, y0, BY[j], [[y0, "0"], [BY[j], "1"]]);
      line(B, BX - 6, y0, BX + BW, y0);
      vtitle(B, BX + BW + 14, BY[j] + BH / 2, `neuron ${j + 1}`, { "font-size": 12.5, fill: LES, "font-weight": 600 });
      const ghosts = tr.trials.map(k => el(B, "path", { d: "", fill: "none", stroke: E, "stroke-width": 1, opacity: 0 }));
      const lines = tr.trials.map(() => el(B, "path", { d: "", fill: "none", stroke: E, "stroke-width": 1.3, opacity: 0.55 }));
      const mean = el(B, "path", { d: "", fill: "none", stroke: INK, "stroke-width": 2, opacity: 0 });
      return { tr, ghosts, lines, mean, py };
    });
    const yb = BY[2] + BH;                                      // shared time axis under the last box
    for (let s = 0; s <= (T - 1) * dt / 1000 + 1e-9; s += 0.5) {
      const x = px(s * 1000 / dt);
      line(B, x, yb, x, yb + 4);
      txt(B, x, yb + 17, s.toFixed(1), { "text-anchor": "middle", "font-size": 12 });
    }
    txt(B, BX + BW / 2, yb + 34, "time in the trial (s)", { "text-anchor": "middle", "font-size": 13 });
    const ep = D.epochs;                                        // epoch bands behind every box
    [["stim 1", ep.stim1], ["stim 2", ep.stim2], [ep.stim2 ? "response" : "stim 2 = response", ep.go1]]   // matching
      .filter(b => b[1]).forEach(([name, [s0, s1]]) => {                                         // tasks: no go cue
      const x0 = px(s0), x1 = px(Math.min(s1, T - 1));
      BY.forEach(y => el(B, "rect", { x: x0, y, width: x1 - x0, height: BH, fill: "var(--card)" }));
      txt(B, (x0 + x1) / 2, BY[0] - 8, name, { "text-anchor": "middle", "font-size": 11.5 });
    });
    traces.forEach(({ ghosts, lines, mean }) => { ghosts.concat(lines).forEach(l => B.appendChild(l)); B.appendChild(mean); });   // traces above bands
    const bState = txt(B, BX + BW / 2, 432, "", { "text-anchor": "middle", "font-size": 14, fill: INK });
    const pathOf = (vals, py) => vals.map((v, s) => `${s ? "L" : "M"} ${px(s).toFixed(1)} ${py(v).toFixed(1)}`).join(" ");

    // ------------------------------------------------------------ units: colour per functional unit (steps 2, 3)
    const UNAME = { single: "one stimulus", anti: "anti", rt: "RT (no go cue)", memory: "memory", dm: "DM", mod1: "ring 1",
                    mod2: "ring 2", ctx: "context", multi: "multisensory", match: "match", category: "category",
                    nonmatch: "non-match" };
    const ucol = u => `var(--u-${u})`, S = D.S;
    const UL = el(svg, "g", { opacity: 0 });
    txt(UL, 40, 474, "functional units:", { "font-size": 13, fill: INK, "font-weight": 600 });
    let ux = 160;
    D.unit_names.forEach(u => {
      el(UL, "circle", { cx: ux + 5, cy: 469.5, r: 4.5, fill: ucol(u) });
      txt(UL, ux + 14, 474, UNAME[u], { "font-size": 13, fill: INK });
      ux += 30 + 6.6 * UNAME[u].length;
    });

    // ------------------------------------------------------------ C: test every task
    const C = el(svg, "g", { opacity: 0 });
    const top = Math.max(0.1, Math.ceil(Math.max(...D.D[a]) * 10 - 1e-9) / 10), tick = top > 0.2 ? 0.1 : 0.05;
    const CX = 812, CW = 408, C0 = 96, CH = 150 / top, cw = CW / nT;     // zero line at C0; CH px per unit accuracy
    txt(C, CX + CW / 2, 62, `${task} group clamped: every task`, { "text-anchor": "middle", "font-size": 15, fill: INK,
                                                                        "font-weight": 600 });
    const yBot = C0 + top * CH;
    const cticks = [];
    for (let v = 0; v <= top + 1e-9; v += tick) cticks.push([C0 + v * CH, v < 1e-9 ? "0" : `−${Math.round(100 * v)}`]);
    yAxis(C, CX - 6, yBot, C0, cticks);
    line(C, CX - 6, C0, CX + CW, C0);
    vtitle(C, CX - 50, (C0 + yBot) / 2, "accuracy change (% points)");
    const relCol = b => (b === a ? LOSS : S[a][b] > 0 ? LOSS2 : GREY);
    const bars = D.D[a].map((v, b) => el(C, "rect", { x: CX + b * cw + 2, width: cw - 4, y: C0, height: 0, rx: 2, fill: relCol(b) }));
    const mean = v => v.reduce((s, x) => s + x, 0) / v.length;
    const randA = mean(D.R.map(row => mean(row)));                      // random groups, all tasks
    const ry = C0 + randA * CH;
    line(C, CX - 6, ry, CX + CW, ry, { stroke: INK, "stroke-dasharray": "4 3", "stroke-width": 1.2 });
    D.units.forEach((us, b) => {                                // unit dots and the task name under each bar
      const xc = CX + b * cw + cw / 2;
      us.forEach((u, k) => el(C, "circle", { cx: xc, cy: yBot + 10 + k * 8, r: 3.2, fill: ucol(u) }));
      txt(C, xc + 4, yBot + 52, D.tasks[b], { "text-anchor": "end", "font-size": 11.5, transform: `rotate(-90 ${xc + 4} ${yBot + 52})`,
                                             fill: b === a ? LOSS : S[a][b] > 0 ? INK : MUTED, "font-weight": b === a ? 600 : 400 });
    });
    const onV = D.D[a].filter((_, b) => b !== a && S[a][b] > 0), offV = D.D[a].filter((_, b) => S[a][b] === 0);
    const notes = [];
    const key = el(C, "g", {});                                 // colour key with the numbers
    [[LOSS, "own task (expected)", pts(D.D[a][a])], [LOSS2, `shares a unit with ${task} (mean)`, pts(mean(onV))],
     [GREY, "shares no unit (mean)", pts(mean(offV))], [null, "random groups (mean)", pts(randA)]].forEach(([c, k, v], i) => {
      const y = yBot + 140 + i * 19;
      if (c) el(key, "rect", { x: CX + 20, y: y - 10, width: 12, height: 12, rx: 2, fill: c });
      else line(key, CX + 18, y - 4, CX + 34, y - 4, { stroke: INK, "stroke-dasharray": "4 3", "stroke-width": 1.2 });
      txt(key, CX + 40, y, k, { "font-size": 13, fill: INK });
      txt(key, CX + 330, y, `${v} pts`, { "font-size": 13, fill: INK, "font-weight": 600, "text-anchor": "end" });
    });
    notes.push(key);
    notes.forEach(n => set(n, { opacity: 0 }));

    // ------------------------------------------------------------ D: the 20 x 20 matrix (+ random groups)
    const M = el(svg, "g", { opacity: 0 });
    const MX = 500, MY = 92, cs = 14, MW = nT * cs;
    txt(M, MX + MW / 2, 62, "accuracy change: one row per task's group", { "text-anchor": "middle", "font-size": 15, fill: INK,
                                                                          "font-weight": 600 });
    const cells = D.D.map((row, r) => row.map((v, c) => el(M, "rect", { x: MX + c * cs, y: MY + r * cs, width: cs - 1, height: cs - 1,
                                                                         fill: heat(v), opacity: 0 })));
    const dots = [];                                            // grey dot: the two tasks share no unit
    S.forEach((row, r) => row.forEach((s, c) => {
      if (s === 0) dots.push(el(M, "circle", { cx: MX + c * cs + cs / 2 - 0.5, cy: MY + r * cs + cs / 2 - 0.5, r: 1.7, fill: MUTED,
                                               opacity: 0 }));
    }));
    D.units.forEach((us, r) => {                                // row: name + unit dots; column: unit dots
      const yc = MY + r * cs + cs / 2 - 0.5, xc = MX + r * cs + cs / 2 - 0.5;
      us.forEach((u, k) => {
        el(M, "circle", { cx: MX - 7 - k * 6.5, cy: yc, r: 2.5, fill: ucol(u) });
        el(M, "circle", { cx: xc, cy: MY + MW + 6 + k * 6.5, r: 2.5, fill: ucol(u) });
      });
      txt(M, MX - 40, yc + 4, D.tasks[r], { "text-anchor": "end", "font-size": 11, fill: r === a ? LES : MUTED,
                                            "font-weight": r === a ? 600 : 400 });
    });
    vtitle(M, MX - 128, MY + MW / 2, "neurons picked on task (row)");
    txt(M, MX + MW / 2, MY + MW + 52, "tested task (column, same order)", { "text-anchor": "middle", "font-size": 13 });
    const rowMark = el(M, "rect", { x: MX - 2, y: MY + a * cs - 2, width: MW + 3, height: cs + 3, fill: "none",
                                    stroke: LES, "stroke-width": 2, rx: 2 });
    const CBX = MX + MW + 14;                                   // colour bar, shared by both matrices
    const cbar = el(M, "g", { opacity: 0 });
    for (let k = 0; k < 40; k++) el(cbar, "rect", { x: CBX, y: MY + k * MW / 40, width: 10, height: MW / 40 + 0.5,
                                                    fill: heat(0.2 * k / 39) });
    [[0, "0"], [0.1, "−10"], [0.2, "≤ −20"]].forEach(([v, s]) => {
      const y = MY + v / 0.2 * MW;
      line(cbar, CBX + 10, y, CBX + 14, y);
      txt(cbar, CBX + 17, y + 4, s, { "font-size": 12 });
    });
    vtitle(cbar, CBX + 62, MY + MW / 2, "accuracy change (% points)");
    const RX = 880, RY = 118, rs = 7, RW = nT * rs;
    const Rg = el(M, "g", { opacity: 0 });
    txt(Rg, RX + RW / 2, RY - 26, "control: random groups", { "text-anchor": "middle", "font-size": 13.5, fill: INK, "font-weight": 600 });
    txt(Rg, RX + RW / 2, RY - 10, `(${D.m} E each)`, { "text-anchor": "middle", "font-size": 12 });
    D.R.forEach((row, r) => row.forEach((v, c) => el(Rg, "rect", { x: RX + c * rs, y: RY + r * rs, width: rs - 0.5, height: rs - 0.5, fill: heat(v) })));
    line(Rg, RX - 3, RY, RX - 3, RY + RW); line(Rg, RX, RY + RW + 3, RX + RW, RY + RW + 3);
    vtitle(Rg, RX - 12, RY + RW / 2, "random group", { "font-size": 12 });
    txt(Rg, RX + RW / 2, RY + RW + 18, "tested task", { "text-anchor": "middle", "font-size": 12 });
    txt(Rg, RX + RW / 2, RY + RW + 36, "same colour scale", { "text-anchor": "middle", "font-size": 11.5 });
    const sum = el(M, "g", { opacity: 0 });
    const SX = 1048;
    [["pairs sharing a unit*", `${pts(D.on_raw)} pts`, LOSS], ["pairs sharing none", `${pts(D.off_raw)} pts`, INK],
     ["random groups", `${pts(D.rand)} pts`, MUTED], ["AUC: loss follows units", D.auc.toFixed(2), LOSS]].forEach(([k, v, c], i) => {
      txt(sum, SX, 112 + i * 46, k, { "font-size": 13 });
      txt(sum, SX, 132 + i * 46, v, { "font-size": i === 3 ? 20 : 16, fill: c, "font-weight": 600 });
    });
    txt(sum, SX, 300, "* own task (diagonal) excluded", { "font-size": 11.5 });
    txt(sum, SX, 318, "AUC: P(loss on a sharing pair", { "font-size": 11.5 });
    txt(sum, SX, 333, "  > on a non-sharing pair)", { "font-size": 11.5 });
    txt(sum, SX, 351, "0.5 = loss ignores the units", { "font-size": 11.5 });
    const dkey = el(M, "g", { opacity: 0 });
    el(dkey, "circle", { cx: MX + 4, cy: MY + MW + 70, r: 2.2, fill: MUTED });
    txt(dkey, MX + 12, MY + MW + 74, "= the two tasks share no unit", { "font-size": 12 });

    const CAP = [
      `Pick: on one task (${task}), the 5% of E neurons with the highest task variance (top ${D.m} of ${D.n_e}). ` +
      "No clustering.",
      "Clamp: each picked neuron is held at its trial-averaged rate at every moment. The rest of the network still " +
      "receives their average output, but no trial-to-trial information.",
      `Test all 20 tasks with the group clamped. Each task is a mix of functional units (dots; ${task} = ` +
      `${D.units[a].map(u => UNAME[u]).join(" + ")}). Accuracy on the own task drops (expected). Where else does it ` +
      "drop: on the tasks that share a unit, or everywhere?",
      "Repeat for every task: a 20 × 20 matrix of accuracy changes. Compare the loss on pairs of tasks that share a " +
      "unit with pairs that share none (AUC). Random groups of the same size barely hurt."];

    function draw(step, t) {
      cap.textContent = CAP[step];
      pills.forEach((p, i) => {
        set(p.r, { fill: i === step ? LES : i < step ? "color-mix(in srgb, var(--les) 30%, var(--bg))" : "var(--card)" });
        set(p.t, { fill: i === step ? "var(--on-accent)" : i < step ? INK : MUTED, "font-weight": i === step ? 600 : 400 });
      });
      // A: sizes by task variance (step 0, from t = 0.6), then the group rings (t = 2.2); sizes and rule stay
      const grow = step === 0 ? ease((t - 0.6) / 1.2) : 1, pick = step === 0 ? ease((t - 2.2) / 0.8) : 1;
      neurons.forEach(n => {
        const g = group.has(n.u);
        if (n.isE) {
          const s = 3.2 + grow * 7 * Math.sqrt(tvE[n.u] / tvMax);
          set(n.shape, { d: tri(n.x, n.y, s), fill: g && pick > 0.5 ? LES : E, opacity: g ? 0.95 : 0.55 - 0.25 * pick });
        } else set(n.shape, { opacity: 0.55 - 0.25 * pick });
        if (n.ring) {
          set(n.ring, { opacity: pick });
          set(n.bar, { opacity: step >= 1 ? ease(step === 1 ? (t - 1) / 0.6 : 1) : 0 });
        }
      });
      set(lg1, { opacity: grow });
      set(lg2, { opacity: pick });
      set(lg3, { opacity: step >= 1 ? ease(step === 1 ? (t - 1) / 0.6 : 1) : 0 });
      // B: clamp (step 1); hidden from step 3
      const bOn = step === 1 ? ease(t / 0.5) : step === 2 ? 1 : step >= 3 ? 1 - ease(t / 0.5) : 0;
      set(B, { opacity: step >= 3 && t > 0.5 ? 0 : bOn });
      const col = step === 1 ? ease((t - 1.2) / 1.6) : step >= 2 ? 1 : 0;
      traces.forEach(({ tr, ghosts, lines, mean, py }) => {
        ghosts.forEach((gh, k) => set(gh, { d: pathOf(tr.trials[k], py), opacity: 0.2 * ease((col - 0.6) / 0.4) }));
        lines.forEach((ln, k) => set(ln, { d: pathOf(tr.trials[k].map((v, s) => lerp(v, tr.mean[s], col)), py),
                                           opacity: col > 0.95 ? 0.0 : 0.55 }));
        set(mean, { d: pathOf(tr.mean, py), opacity: step === 1 ? ease((t - 0.6) / 0.5) * (col > 0.95 ? 1 : 0.5) : col > 0.95 ? 1 : 0 });
      });
      bState.textContent = col < 0.05 ? "intact: each trial differs (blue); average in black"
        : col < 0.95 ? "clamping…" : "clamped: the average on every trial (faint blue = before)";
      // C: bars (step 2), hidden from step 3
      set(C, { opacity: step === 2 ? 1 : step >= 3 ? 1 - ease(t / 0.5) : 0 });
      bars.forEach((b, k) => {
        const g = step === 2 ? ease((t - 0.3 - k * 0.06) / 0.5) : step > 2 ? 1 : 0, h = D.D[a][k] * CH * g;
        set(b, { height: h });
      });
      notes.forEach((n, i) => set(n, { opacity: step === 2 ? ease((t - 1.8 - i * 0.3) / 0.5) : 0 }));
      // D: the matrix (step 3): the demo row first, then the others top to bottom; then random groups and numbers
      set(M, { opacity: step >= 3 ? ease((t - 0.3) / 0.5) : 0 });
      cells.forEach((row, r) => {
        const start = r === a ? 0.6 : 1.4 + (r < a ? r : r - 1) * 0.08;
        row.forEach(c => set(c, { opacity: step >= 3 ? ease((t - start) / 0.3) : 0 }));
      });
      const markOn = step >= 3 ? (t < 3.2 ? 1 : 1 - ease((t - 3.2) / 0.6)) : 0;
      set(rowMark, { opacity: markOn });
      set(cbar, { opacity: step >= 3 ? ease((t - 1.0) / 0.5) : 0 });
      set(Rg, { opacity: step >= 3 ? ease((t - 3.6) / 0.6) : 0 });
      set(sum, { opacity: step >= 3 ? ease((t - 4.4) / 0.6) : 0 });
      set(UL, { opacity: step === 2 ? ease((t - 1.2) / 0.5) : step >= 3 ? 1 : 0 });
      dots.forEach(d => set(d, { opacity: step >= 3 ? ease((t - 3.0) / 0.5) : 0 }));
      set(dkey, { opacity: step >= 3 ? ease((t - 3.0) / 0.5) : 0 });
    }

    const section = root.closest("section");
    let cur = -1, t0 = 0, done = false;
    (function frame(now) {
      const shown = !section || section.classList.contains("present");
      if (shown) {
        const step = section ? Math.min(section.querySelectorAll(".les-frag.visible").length, 3) : 3;
        if (step !== cur) { done = cur === -1 ? step > 0 : step < cur; cur = step; t0 = now; }
        draw(step, done ? 1e3 : (now - t0) / 1000);
      } else cur = -1;
      requestAnimationFrame(frame);
    })(performance.now());
  }

  function init() { document.querySelectorAll(".anim-les").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
