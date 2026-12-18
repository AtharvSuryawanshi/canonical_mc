// The optimised clamping behind k50 (appendix slide "Optimised clamping: how the group is found"):
//   .k50x-gates                 animated: keep-gates partially clamp neurons and sharpen to 0 or 1 over training,
//                               with a theta inset (keep = sigmoid(s*theta) steepening) while training is shown
//                               (see gates() below; driven by the hidden fragment .k50x-gfrag and the first goal)
//   .k50x-rd                    animated readout: gates ranked, clamp the top k = 1, 2, 3 until Break and Spare
//                               are both ticked (see readout() below; plays when .k50x-read appears)
// and as static sketches:
//   .k50x-ico[data-ico=break]   bars of the tasks that use the computation drop (orange)
//   .k50x-ico[data-ico=spare]   bars of the other tasks stay within a band (grey)
//   .k50x-ico[data-ico=few]     gates, only two closed
// Schematic, not data. SVG, no libraries; colours are the deck's CSS variables (key D works). The build-up is plain
// Reveal fragments on the wrapper divs of the slide.
// The readout is also the last panel of the main-deck slide "Is a computation modular?": every .k50x-rd on the page
// gets its own instance, driven by its own slide and fragment. The script is included on both slides, so it runs once.
(function () {
  if (window.__k50x) return;
  window.__k50x = true;
  const NS = "http://www.w3.org/2000/svg";
  const INK = "var(--ink)", MUTED = "var(--muted)", GREY = "var(--grey)", LES = "var(--les)", AX = "var(--ax)";
  const E = "var(--E)", I = "var(--I)";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 15, fill: MUTED, "font-family": FONT }, o), s);
  const tri = (x, y, s) => `M ${x} ${y - s * 1.15} L ${x + s} ${y + s * 0.75} L ${x - s} ${y + s * 0.75} Z`;
  const svgIn = (root, w, h) => el(root, "svg", { viewBox: `0 0 ${w} ${h}`, width: "100%" });

  // one gate: a track (height h) filled to keep; closed gates drawn empty with an orange frame
  function gate(p, x, y, keep, h, w) {
    w = w || 10;
    const closed = keep < 0.5;
    el(p, "rect", { x: x - w / 2, y, width: w, height: h, rx: 3, fill: "var(--card)",
                    stroke: closed ? LES : "var(--line2)", "stroke-width": closed ? 1.6 : 1 });
    if (keep > 0.02) el(p, "rect", { x: x - w / 2 + 1.5, y: y + h * (1 - keep) + 1.5, width: w - 3,
                                     height: Math.max(h * keep - 3, 0.5), rx: 2, fill: closed ? LES : AX });
  }
  function neuron(p, x, y, isE, clamped, s) {
    s = s || 6;
    const c = clamped ? LES : isE ? E : I;
    if (isE) el(p, "path", { d: tri(x, y, s), fill: c });
    else el(p, "circle", { cx: x, cy: y, r: s * 0.85, fill: c });
    if (clamped) el(p, "circle", { cx: x, cy: y - 1, r: s + 6, fill: "none", stroke: LES, "stroke-width": 1.8 });
  }

  // ---- the animated top panel (.k50x-gates) ----
  // Left card: a small frozen network; nodes light up with their rate as trial time runs (looping cursor); one neuron
  // is circled. Right card: that neuron's rate r over trial time on 5 trials of one task (thin lines, different stimulus
  // directions) and their mean r-bar (dashed, the clamp target). Each trial trace is drawn as what the network uses,
  // keep*r + (1-keep)*r-bar (blue -> orange as keep -> 0), so at keep 0 all trials collapse onto r-bar.
  // Step 0 (slide entry): network intact, keep = 1. Step 1 (hidden fragment .k50x-gfrag): the gates appear, all drop
  // to 0.5 (theta = 0), then training steps 0 -> 200 with keep = sigmoid(s*theta), s = 100^(step/199): the gates split
  // to 0 or 1, the circled neuron is slowly clamped onto its mean. Synthetic, seeded traces; not data.
  // While step 1 is shown the left card widens and a theta inset fades in: the curve keep = sigmoid(s*theta) steepens
  // with s, and every gate is a dot on it (theta_k moves left/right, keep_k follows the gate bar). Step 2 (the first
  // goal panel) fades the inset out and the cards slide back to the entry layout.
  const REDUCED = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp01 = v => Math.max(0, Math.min(1, v));
  const smooth = u => { u = clamp01(u); return u * u * (3 - 2 * u); };
  const sig = x => 1 / (1 + Math.exp(-x));
  function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
  const tint = c => smooth((c - 0.3) / 0.6);       // how orange a gate / neuron is, from 1 - keep
  const mixC = (a, b, p) => `color-mix(in srgb, ${a} ${(100 * clamp01(p)).toFixed(1)}%, ${b})`;

  const NT = 161;                                    // samples of trial time t in [0, 1]
  function traces(i) {                               // one trial (own) and the trial mean of neuron i, both in [0.05, 0.92]
    const r = rng(17 + 31 * i);
    const P = i === 3 ? { b: 0.2, a1: 0.32, c1: 0.15, a2: 0.12, c2: 0.5, a3: 0.25, c3: 0.78, f: [2.3, 5.1, 9.7],
                          ph: [0.7, 2.1, 4.0], A: [0.16, 0.08, 0.04], d: 0.18 }
                      : { b: 0.1 + 0.3 * r(), a1: 0.5 * r(), c1: 0.1 + 0.3 * r(), a2: 0.3 * r(), c2: 0.45 + 0.2 * r(),
                          a3: 0.4 * r(), c3: 0.6 + 0.3 * r(), f: [1.5 + 2 * r(), 4 + 2 * r(), 8 + 3 * r()],
                          ph: [6 * r(), 6 * r(), 6 * r()], A: [0.15 * r(), 0.1 * r(), 0.05], d: 0.3 * (r() - 0.5) };
    const own = [], mean = [];
    for (let k = 0; k < NT; k++) {
      const t = k / (NT - 1);
      const m = P.b + P.a1 * smooth((t - P.c1) / 0.15) - P.a2 * smooth((t - P.c2) / 0.15)
              + P.a3 * Math.exp(-(((t - P.c3) / 0.07) ** 2));
      let d = P.d * smooth((t - 0.55) / 0.2);
      for (let j = 0; j < 3; j++) d += P.A[j] * Math.sin(2 * Math.PI * P.f[j] * t + P.ph[j]);
      mean.push(m); own.push(m + smooth((t - 0.05) / 0.1) * d);
    }
    const lo = Math.min(...own, ...mean), hi = Math.max(...own, ...mean);
    const nz = v => 0.05 + 0.87 * (v - lo) / (hi - lo);
    return { own: own.map(nz), mean: mean.map(nz) };
  }
  // the circled neuron on 5 trials of one task (stimulus direction th_j): tuned stimulus response, a decaying memory
  // plateau, then a response bump with a different preferred direction, so the trials cross. Rates >= 0, scaled so the
  // largest is 0.95; mean = the exact mean of the displayed trials (the clamp target r-bar).
  function trialTraces() {
    const NTR = 5, S = (t, a, b) => smooth((t - a) / 0.04) - smooth((t - b) / 0.04);
    const raw = [];
    for (let j = 0; j < NTR; j++) {
      const r = rng(101 + 17 * j), th = 0.3 + 2 * Math.PI * j / NTR;
      const g = 0.5 * (1 + Math.cos(th)), q = 0.5 * (1 + Math.cos(th - 2.6));
      const f = [3 + 2 * r(), 7 + 3 * r()], ph = [6.3 * r(), 6.3 * r()];
      const a = [];
      for (let k = 0; k < NT; k++) {
        const t = k / (NT - 1);
        const v = 0.14 + 0.4 * g * Math.exp(-(((t - 0.2) / 0.035) ** 2)) + 0.42 * g * S(t, 0.15, 0.45)
                + 0.3 * g * S(t, 0.45, 0.75) * (1 - 0.4 * clamp01((t - 0.45) / 0.3))
                + 0.5 * q * smooth((t - 0.75) / 0.05)
                + 0.035 * Math.sin(2 * Math.PI * f[0] * t + ph[0]) + 0.02 * Math.sin(2 * Math.PI * f[1] * t + ph[1]);
        a.push(Math.max(0, v));
      }
      raw.push(a);
    }
    const hi = Math.max(...raw.map(a => Math.max(...a))) / 0.95;
    const trials = raw.map(a => a.map(v => v / hi));
    const mean = trials[0].map((_, k) => trials.reduce((s, a) => s + a[k], 0) / NTR);
    return { trials, mean };
  }

  function gates(root) {
    const W = 1000, EXT = 206, H = 214, N = 14, X0 = 44, DX = 34, YN = 80, YG = 102, HG = 66, WG = 12, PICK = 3;
    const IS_I = new Set([4, 9, 13]);
    const svg = svgIn(root, W + EXT, H);              // W + EXT wide; viewBox shifted so the entry layout is centred
    // per-neuron gate trajectory: theta(u) -> target, with a wobble; clamped ones end negative
    const TARGET = [], WOB = [];
    const rg = rng(5);
    for (let k = 0; k < N; k++) {
      const clamped = k === PICK || k === 8 || k === 11;
      TARGET.push(clamped ? -(0.09 + 0.12 * rg()) : 0.05 + 0.22 * rg());
      WOB.push(k === PICK ? 0 : (rg() - 0.5) * 0.14);
    }
    const theta = (k, u) => TARGET[k] * (1 - Math.exp(-4 * u)) / (1 - Math.exp(-4)) + WOB[k] * Math.sin(Math.PI * u);
    const TT = trialTraces();
    const TR = Array.from({ length: N }, (_, k) => k === PICK ? { own: TT.trials[0], mean: TT.mean } : traces(k));

    // cards: the left one widens by ext (0 -> EXT) while the theta inset is shown; the right card (group RG) moves with it
    const cardL = el(svg, "rect", { x: 0, y: 0, width: 520, height: H, rx: 14, fill: "var(--card)" });
    const insG = el(svg, "g", { opacity: 0 });                   // the theta inset, in the widened part of the left card
    const RG = el(svg, "g", {});
    el(RG, "rect", { x: 544, y: 0, width: 456, height: H, rx: 14, fill: "var(--card)" });

    // left: a few synapses (decoration), neurons, gates
    const syn = el(svg, "g", { fill: "none", stroke: "var(--line2)", "stroke-width": 1.2 });
    [[0, 2], [1, 4], [2, 6], [5, 7], [6, 10], [8, 12], [9, 11], [10, 13], [3, 5], [7, 9], [11, 13], [0, 5]].forEach(([a, b]) => {
      const xa = X0 + a * DX, xb = X0 + b * DX, h = 10 + 5 * (b - a);
      el(syn, "path", { d: `M ${xa} ${YN - 10} Q ${(xa + xb) / 2} ${YN - 10 - h} ${xb} ${YN - 10}` });
    });
    const gG = el(svg, "g", {});                                 // gates + their legend: hidden until the click
    const nodes = [], rings = [], gts = [];
    for (let k = 0; k < N; k++) {
      const x = X0 + k * DX, isE = !IS_I.has(k);
      nodes.push(isE ? el(svg, "path", { d: tri(x, YN, 8) }) : el(svg, "circle", { cx: x, cy: YN, r: 7 }));
      rings.push(el(svg, "circle", { cx: x, cy: YN - 1, r: 13, fill: "none", stroke: LES, "stroke-width": 2 }));
      const track = el(gG, "rect", { x: x - WG / 2, y: YG, width: WG, height: HG, rx: 3, fill: "var(--bg)", "stroke-width": 1.4 });
      const fill = el(gG, "rect", { x: x - WG / 2 + 2, width: WG - 4, rx: 2 });
      gts.push({ track, fill });
    }
    const xp = X0 + PICK * DX;
    el(svg, "circle", { cx: xp, cy: YN - 1, r: 19, fill: "none", stroke: INK, "stroke-width": 1.6, "stroke-dasharray": "4 3" });
    const conn = el(svg, "path", { fill: "none", stroke: INK, "stroke-width": 1.2, "stroke-dasharray": "4 3" });
    // gate legend: full grey gate = intact, empty orange gate = clamped
    const lg = (x, keep, s, col) => {
      el(gG, "rect", { x, y: 184, width: 10, height: 22, rx: 2, fill: "var(--bg)", stroke: keep ? "var(--line2)" : LES, "stroke-width": 1.4 });
      if (keep) el(gG, "rect", { x: x + 2, y: 186, width: 6, height: 18, rx: 1.5, fill: AX });
      txt(gG, x + 18, 201, s, { "font-size": 16, fill: col });
    };
    lg(26, 1, "keep = 1: intact", INK);
    lg(206, 0, "keep = 0: clamped to its mean", LES);
    const stepT = txt(svg, 500, 36, "", { "text-anchor": "end", "font-size": 16, fill: MUTED });

    // the theta inset: keep against theta, the curve sigmoid(s*theta) for the current s, one dot per gate
    const IX0 = 562, IX1 = 694, IY0 = 54, IY1 = 116, TM = 0.32, IXC = (IX0 + IX1) / 2;
    const ix = th => IX0 + (IX1 - IX0) * (clamp01((th + TM) / (2 * TM))), iy = v => IY1 - (IY1 - IY0) * v;
    el(insG, "line", { x1: IX0, x2: IX1, y1: IY0, y2: IY0, stroke: "var(--line2)", "stroke-dasharray": "2 3" });
    el(insG, "line", { x1: IXC, x2: IXC, y1: IY0 - 4, y2: IY1, stroke: "var(--line2)" });
    el(insG, "line", { x1: IX0, x2: IX1, y1: IY1 + 0.5, y2: IY1 + 0.5, stroke: AX });
    txt(insG, IX0 - 6, IY0 + 5, "1", { "text-anchor": "end" });
    txt(insG, IX0 - 6, IY1 + 5, "0", { "text-anchor": "end" });
    txt(insG, IX1 + 5, IY1 + 5, "θ", { "font-size": 17, "font-style": "italic" });
    const curve = el(insG, "path", { fill: "none", stroke: INK, "stroke-width": 2, "stroke-linejoin": "round" });
    const idots = [];
    for (let k = 0; k < N; k++) if (k !== PICK) idots[k] = el(insG, "circle", { r: 3.6, "fill-opacity": 0.85 });
    idots[PICK] = el(insG, "circle", { r: 4.6, stroke: INK, "stroke-width": 1.4 });      // the circled neuron, on top
    const tsp = (p, parts, attrs) => {
      const t = el(p, "text", Object.assign({ "font-family": FONT, "text-anchor": "middle" }, attrs));
      parts.forEach(([s, it]) => el(t, "tspan", it ? { "font-style": "italic" } : {}, s));
      return t;
    };
    tsp(insG, [["keep = σ(", 0], ["s", 1], [" · ", 0], ["θ", 1], [")", 0]], { x: IXC - 6, y: 146, "font-size": 19, fill: INK });
    tsp(insG, [["s", 1], [": 1 → 100 over training", 0]], { x: IXC - 6, y: 168, "font-size": 16, fill: MUTED });
    tsp(insG, [["θ", 1], [": trained by Adam · network frozen", 0]],
        { x: 716, y: 201, "font-size": 16, fill: MUTED, "text-anchor": "end" });

    // right: formula, the circled neuron's rate on 5 trials of one task and their mean r-bar
    // r-bar = an italic "r" with a real overline (a line placed on the laid-out glyph, see placeBars)
    const OVL = [];
    const overline = (t, i, size, col) => OVL.push({ t, i, size, l: el(t.parentNode, "line", { stroke: col, "stroke-width": 0.07 * size, "stroke-linecap": "round" }) });
    function placeBars() {
      OVL.forEach(b => {
        if (b.done) return;
        try {
          const e = b.t.getExtentOfChar(b.i);
          if (!(e.width > 0)) return;
          const y = +b.t.getAttribute("y") - 0.6 * b.size;
          b.l.setAttribute("x1", e.x + 0.3 * e.width); b.l.setAttribute("x2", e.x + 1.02 * e.width);
          b.l.setAttribute("y1", y); b.l.setAttribute("y2", y);
          b.done = true;
        } catch (err) { /* not laid out yet (slide hidden) */ }
      });
    }
    const fx = el(RG, "text", { x: 772, y: 32, "text-anchor": "middle", "font-size": 19, fill: INK, "font-family": FONT });
    const FPARTS = [["r", 1], [" → keep · ", 0], ["r", 1], [" + (1 − keep) · ", 0], ["r", 1]];
    FPARTS.forEach(([s, it]) => el(fx, "tspan", it ? { "font-style": "italic" } : {}, s));
    overline(fx, FPARTS.reduce((n, [s]) => n + s.length, 0) - 1, 19, INK);
    const PX0 = 572, PX1 = 922, PY0 = 166, PH = 108;
    const px = k => PX0 + (PX1 - PX0) * k / (NT - 1), py = v => PY0 - PH * v;
    const path = a => a.map((v, k) => `${k ? "L" : "M"} ${px(k).toFixed(1)} ${py(v).toFixed(1)}`).join(" ");
    el(RG, "line", { x1: PX0, x2: PX1, y1: PY0 + 2, y2: PY0 + 2, stroke: AX });
    txt(RG, PX0, PY0 + 22, "trial time →", { "font-size": 16 });
    txt(RG, 752, PY0 + 22, "5 trials of one task", { "text-anchor": "middle", "font-size": 16 });
    const trl = TT.trials.map(() => el(RG, "path", { fill: "none", "stroke-width": 1.7, "stroke-linejoin": "round", "stroke-opacity": 0.75 }));
    el(RG, "path", { d: path(TT.mean), fill: "none", stroke: INK, "stroke-width": 2.2, "stroke-dasharray": "6 4" });
    const yMeanEnd = py(TT.mean[NT - 1]) + 6;
    const mLab = txt(RG, PX1 + 9, yMeanEnd, "r", { "font-size": 19, fill: INK, "font-style": "italic" });
    overline(mLab, 0, 19, INK);
    const TOP = TT.trials.reduce((b, a, j) => a[NT - 1] > TT.trials[b][NT - 1] ? j : b, 0);
    const rLab = txt(RG, PX1 + 9, 0, "r", { "font-size": 19, "font-style": "italic" });
    const cur = el(RG, "line", { y1: PY0 - PH - 4, y2: PY0 + 2, stroke: AX, "stroke-width": 1, "stroke-dasharray": "2 3" });
    const dots = TT.trials.map(() => el(RG, "circle", { r: 3.5 }));
    const keepT = txt(RG, PX1, PY0 + 22, "", { "text-anchor": "end", "font-size": 18, fill: INK });

    // timeline (seconds): training starts at the click
    const DROP = 0.8, HOLD = 1.6, TRAIN = 6.5, TB_END = HOLD + TRAIN, LOOP = 4;
    function render(tB, tc, ex) {                   // tB < 0: before the click; tc = trial-time phase in [0, 1); ex = inset open
      const on = tB >= 0;
      const u = on ? clamp01((tB - HOLD) / TRAIN) : 0;
      const s = Math.pow(100, u);
      const th = k => on && tB >= HOLD ? theta(k, u) : 0;
      const keep = k => !on ? 1 : tB < HOLD ? 1 - 0.5 * smooth(tB / DROP) : sig(s * theta(k, u));
      const ext = EXT * ex;
      svg.setAttribute("viewBox", `${(-EXT / 2 * (1 - ex)).toFixed(2)} 0 ${W + EXT} ${H}`);
      cardL.setAttribute("width", (520 + ext).toFixed(2));
      RG.setAttribute("transform", `translate(${ext.toFixed(2)} 0)`);
      conn.setAttribute("d", `M ${xp} ${YN - 20} V 12 H ${(562 + ext).toFixed(2)}`);
      stepT.setAttribute("x", (500 + ext).toFixed(2));
      const gOp = on ? smooth(tB / 0.4) : 0;
      gG.style.opacity = gOp;
      insG.style.opacity = gOp * smooth((ex - 0.55) / 0.45);
      stepT.textContent = on ? `training step ${Math.round(199 * u) + (u > 0 ? 1 : 0)}` : "";
      const ki = Math.max(0, Math.min(NT - 1, Math.round(tc * (NT - 1)))) || 0;
      if (ex > 0.5) {
        let d = "";
        for (let j = 0; j <= 64; j++) { const v = -TM + 2 * TM * j / 64; d += `${j ? "L" : "M"} ${ix(v).toFixed(1)} ${iy(sig(s * v)).toFixed(1)} `; }
        curve.setAttribute("d", d);
      }
      for (let k = 0; k < N; k++) {
        const kp = keep(k), c = 1 - kp, base = mixC(LES, IS_I.has(k) ? I : E, tint(c));
        const rate = kp * TR[k].own[ki] + c * TR[k].mean[ki];
        nodes[k].style.fill = mixC(base, "var(--card)", 0.18 + 0.82 * rate);
        rings[k].style.opacity = clamp01((0.5 - kp) / 0.4);
        const g = gts[k], h = Math.max((HG - 4) * kp, 0.5);
        g.fill.setAttribute("y", YG + 2 + (HG - 4) - h);
        g.fill.setAttribute("height", h);
        g.fill.style.fill = mixC(LES, AX, tint(c));
        g.track.style.stroke = mixC(LES, "var(--line2)", clamp01((c - 0.6) / 0.3));
        idots[k].setAttribute("cx", ix(th(k)).toFixed(1)); idots[k].setAttribute("cy", iy(kp).toFixed(1));
        idots[k].style.fill = mixC(LES, AX, tint(c));
      }
      placeBars();
      const kp = keep(PICK), c = 1 - kp, col = mixC(LES, E, smooth((c - 0.55) / 0.4));   // blue until clamped, no grey mid-mix
      cur.setAttribute("x1", px(ki)); cur.setAttribute("x2", px(ki));
      TT.trials.forEach((a, j) => {                 // what the network uses on trial j: keep*r + (1-keep)*r-bar
        const bl = a.map((v, k) => kp * v + c * TT.mean[k]);
        trl[j].setAttribute("d", path(bl));
        trl[j].style.stroke = col;
        dots[j].setAttribute("cx", px(ki)); dots[j].setAttribute("cy", py(bl[ki]));
        dots[j].style.fill = col;
      });
      const yTop = py(kp * TT.trials[TOP][NT - 1] + c * TT.mean[NT - 1]) + 6;
      rLab.setAttribute("y", Math.min(yTop, yMeanEnd - 20));
      rLab.style.fill = col;
      rLab.style.opacity = clamp01((kp - 0.05) / 0.3);
      keepT.textContent = `keep = ${kp.toFixed(2)}`;
      keepT.style.fill = col;
    }

    // steps: 0 entry, 1 training (.k50x-gfrag; inset open), 2 from the first goal panel on (inset closed)
    const section = root.closest("section");
    const END = 1e3, EXD = 0.8;
    let step = -1, tB0 = null, t00 = 0, running = false, exA = 0, exB = 0, exT = 0;
    const exAt = now => exA + (exB - exA) * smooth(REDUCED ? 1 : (now - exT) / EXD);
    (function frame(now) {
      now = (now || performance.now()) / 1000;
      if (!section || section.classList.contains("present")) {
        const st = !section ? 1 : !section.querySelector(".k50x-gfrag.visible") ? 0
                 : section.querySelector(".k50x-goals .fragment.visible") ? 2 : 1;
        if (st !== step) {
          const tgt = st === 1 ? 1 : 0;
          if (step === -1) { t00 = now; tB0 = st >= 1 ? now - END : null; exA = exB = tgt; }   // entering backwards: trained
          else {
            if (st === 0) tB0 = null;
            else if (step === 0) tB0 = REDUCED ? now - END : now;
            exA = exAt(now); exB = tgt;
          }
          exT = now; step = st; running = true;
        }
        if (running) {
          const tc = REDUCED ? 0.62 : Math.max(0, now - t00) % LOOP / LOOP;
          render(tB0 === null ? -1 : Math.min(now - tB0, TB_END), tc, exAt(now));
          running = !REDUCED || (tB0 !== null && now - tB0 < TB_END + 0.1);
        }
      } else if (step !== -1) { step = -1; render(-1, 0, 0); }
      requestAnimationFrame(frame);
    })();
    render(-1, 0, 0);
  }

  // ---- the animated readout (.k50x-rd): rank the neurons by gate, clamp the top k = 1, 2, 3, ...; Break (the tasks
  // that use the computation lose >= half their margin) and Spare (every other task within 5 points) get a tick or a
  // cross; it stops at the first k with two ticks. Plays once each time the .k50x-read fragment appears.
  function readout(root) {
    const W = 908, H = 104, NK = 12, KS = 3;
    const KEEP = [0.02, 0.03, 0.05, 0.07, 0.2, 0.42, 0.68, 0.84, 0.92, 0.96, 0.98, 1], ISI = new Set([2, 7, 10]);
    const BRK = [[0.95, 0.9, 1, 0.92, 0.97], [0.86, 0.8, 0.9, 0.84, 0.88], [0.66, 0.56, 0.72, 0.6, 0.68], [0.4, 0.3, 0.44, 0.36, 0.4]];
    const SPR = [[0.95, 0.9, 1, 0.92, 0.97], [0.94, 0.89, 0.99, 0.91, 0.96], [0.93, 0.88, 0.98, 0.9, 0.95], [0.92, 0.88, 0.97, 0.9, 0.95]];
    const svg = svgIn(root, W, H);
    const GX = k => 34 + k * 28, YNr = 46, YGr = 62, HGr = 36, YB = 98, HB = 64;
    // ranked gates (most clamped first) with their neurons; the top k neurons turn orange and get a ring
    const nrn = [], nring = [];
    for (let k = 0; k < NK; k++) {
      const x = GX(k);
      nrn.push(ISI.has(k) ? el(svg, "circle", { cx: x, cy: YNr, r: 6 }) : el(svg, "path", { d: tri(x, YNr, 7) }));
      nring.push(el(svg, "circle", { cx: x, cy: YNr - 1, r: 11.5, fill: "none", stroke: LES, "stroke-width": 1.6 }));
      gate(svg, x, YGr, KEEP[k], HGr, 10);
    }
    const br = el(svg, "path", { fill: "none", stroke: LES, "stroke-width": 1.8 });
    const brT = txt(svg, GX(0) - 12, 16, "", { "font-size": 18, fill: LES, "font-weight": 600 });
    el(svg, "path", { d: "M 384 72 h 46 m -7 -5 l 7 5 l -7 5", fill: "none", stroke: AX, "stroke-width": 1.4 });
    // two bar groups like the Break / Spare icons: dashed = intact, solid = with the top k clamped
    function group(x0, col, title, rest, band, half) {
      const t = el(svg, "text", { x: x0 - 6, y: 16, "font-size": 16, fill: MUTED, "font-family": FONT });
      el(t, "tspan", { "font-weight": 700, fill: col === LES ? LES : INK }, title);
      el(t, "tspan", {}, rest);
      if (band) el(svg, "rect", { x: x0 - 6, y: YB - HB * band[1], width: 5 * 30, height: HB * (band[1] - band[0]),
                                  fill: GREY, "fill-opacity": 0.25 });
      const bars = BRK[0].map((_, k) => {
        const x = x0 + k * 30;
        el(svg, "rect", { x, y: YB - HB * BRK[0][k], width: 20, height: HB * BRK[0][k], rx: 2, fill: "none", stroke: col,
                          "stroke-dasharray": "3 2", "stroke-width": 1.2 });
        return el(svg, "rect", { x: x + 2, width: 16, rx: 2, fill: col });
      });
      el(svg, "line", { x1: x0 - 6, x2: x0 + 144, y1: YB + 0.5, y2: YB + 0.5, stroke: AX });
      if (half) el(svg, "line", { x1: x0 - 6, x2: x0 + 144, y1: YB - HB * half, y2: YB - HB * half, stroke: LES,
                                  "stroke-width": 1.4, "stroke-dasharray": "5 3" });
      const mark = el(svg, "text", { x: x0 + 158, y: 76, "font-size": 28, "font-weight": 700, "font-family": FONT });
      return { bars, mark };
    }
    const gB = group(470, LES, "Break", "  ≥ ½ margin", null, 0.48);
    const gS = group(706, GREY, "Spare", "  ≤ 5 points", [0.86, 1.02], null);

    const T1 = 0.5, DT = 1.0, TW = 0.4;            // k = 1 at T1, then one k per DT; each change tweens over TW
    function render(t) {                            // t = seconds since the fragment appeared (Infinity: final)
      let k = 0, p = 1;
      for (let j = 1; j <= KS; j++) if (t >= T1 + (j - 1) * DT) { k = j; p = smooth((t - T1 - (j - 1) * DT) / TW); }
      const lerp = (A, i) => k === 0 ? A[0][i] : A[k - 1][i] + (A[k][i] - A[k - 1][i]) * p;
      gB.bars.forEach((b, i) => { const v = lerp(BRK, i); b.setAttribute("y", YB - HB * v); b.setAttribute("height", HB * v); });
      gS.bars.forEach((b, i) => { const v = lerp(SPR, i); b.setAttribute("y", YB - HB * v); b.setAttribute("height", HB * v); });
      const kk = k === 0 ? 0 : k - 1 + p;           // bracket end, continuous
      if (kk > 0) {
        const x1 = GX(0) - 12, x2 = kk >= 1 ? GX(0) + 12 + 28 * (kk - 1) : x1 + 24 * kk;
        br.setAttribute("d", `M ${x1} 32 v -6 H ${x2.toFixed(1)} v 6`);
      } else br.setAttribute("d", "");
      for (let j = 0; j < NK; j++) {
        const cl = j < k ? (j === k - 1 ? p : 1) : 0;
        nrn[j].style.fill = mixC(LES, ISI.has(j) ? I : E, cl);
        nring[j].style.opacity = cl;
      }
      const done = k === KS && p >= 1;
      brT.textContent = k === 0 ? "" : done ? `k = ${k}: smallest group` : `k = ${k}`;
      const okB = k >= KS && p >= 1, okS = k >= 1;
      gB.mark.textContent = k === 0 ? "" : okB ? "✓" : "✗"; gB.mark.style.fill = okB ? "var(--front)" : "var(--loss)";
      gS.mark.textContent = k === 0 ? "" : okS ? "✓" : "✗"; gS.mark.style.fill = okS ? "var(--front)" : "var(--loss)";
    }
    const section = root.closest("section"), wrap = root.closest(".fragment") || root;
    const END = T1 + KS * DT + TW;
    let vis = null, t0 = 0, fin = false;
    (function frame(now) {
      now = (now || performance.now()) / 1000;
      if (!section || section.classList.contains("present")) {
        const v = !section || wrap === root || wrap.classList.contains("visible");
        if (v !== vis) { t0 = vis === null || REDUCED ? now - END : now; vis = v; fin = false; }   // entering backwards: final state
        if (v && !fin) { render(Math.min(now - t0, END)); fin = now - t0 >= END; }   // the last frame lands on the end
        else if (!v) render(-1);
      } else vis = null;
      requestAnimationFrame(frame);
    })();
    render(-1);
  }

  function bars(p, x0, y0, H, before, after, col, band) {
    before.forEach((b, k) => {
      const x = x0 + k * 34;
      el(p, "rect", { x, y: y0 - H * b, width: 22, height: H * b, rx: 2, fill: "none", stroke: col,
                      "stroke-dasharray": "3 2", "stroke-width": 1.2 });
      el(p, "rect", { x: x + 2, y: y0 - H * after[k], width: 18, height: H * after[k], rx: 2, fill: col });
    });
    el(p, "line", { x1: x0 - 6, x2: x0 + before.length * 34 - 6, y1: y0 + 0.5, y2: y0 + 0.5, stroke: AX });
    if (band) el(p, "rect", { x: x0 - 6, y: y0 - H * band[1], width: before.length * 34, height: H * (band[1] - band[0]),
                              fill: GREY, "fill-opacity": 0.25 });
  }
  const ICONS = {
    break(svg) {
      bars(svg, 22, 82, 66, [0.95, 0.9, 1, 0.92, 0.97], [0.45, 0.3, 0.5, 0.38, 0.42], LES);
      el(svg, "path", { d: "M 196 20 v 40 m -7 -9 l 7 9 l 7 -9", fill: "none", stroke: LES, "stroke-width": 2.2 });
    },
    spare(svg) {
      bars(svg, 22, 82, 66, [0.95, 0.9, 1, 0.92, 0.97], [0.94, 0.88, 0.99, 0.9, 0.96], GREY, [0.86, 1.02]);
    },
    few(svg) {
      const CL = new Set([2, 6]);
      for (let k = 0; k < 9; k++) {
        const x = 26 + k * 22;
        neuron(svg, x, 22, k % 4 !== 3, CL.has(k), 5);
        gate(svg, x, 38, CL.has(k) ? 0.02 : 0.95, 40, 9);
      }
    },
  };

  function init() {
    document.querySelectorAll(".k50x-gates").forEach(gates);
    document.querySelectorAll(".k50x-rd").forEach(readout);
    document.querySelectorAll(".k50x-ico").forEach(root => {
      const f = ICONS[root.dataset.ico];
      if (f) f(svgIn(root, 230, 96));
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
