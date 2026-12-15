// NSGA-III on one real search, every generation (slide "Mapping the front: NSGA-III"; since 2026-12-15 Filippo's L1
// search, 6 x 48 networks; 2026-12-07 to 12-14 the first LRZ L1 search, 4 x 24; size and generations from window.NSGA_META). Canvas 2D via
// plot3d.js; data in assets/nsga_data.js (build_figs.py nsga): per network its generation g, budgets bx, by (log, before
// training), reached costs rx, ry (log), worst-task accuracy a, k (bit G: picked as a parent after generation G, from a
// pymoo replay of the search) and f (bit G: on the front of generations 0..G).
// Loop: random budgets -> train -> every task >= 0.6? -> pick POP parents -> new budgets; generations 0 and 1 in full,
// the rest fast, then the result. Restarts when the slide is shown, pauses while it is hidden.
(function () {
  // theme colours (_theme.html), read when drawn so the key D switch applies at once; fallbacks = light mode
  const TC = (n, f) => (window.cmcColor && window.cmcColor(n)) || f;
  const TH = { get INK() { return TC("ink", "#1d1d1f"); }, get RED() { return TC("I", "#E0393E"); },
               get BLUE() { return TC("E", "#1F8AD0"); } };
  const tick = v => ({ v, label: String(v) });
  // box = data range + PAD (log10) on each side, so the empty margin is the same on every side; ticks inside the box
  const PAD = 0.1, span = v => [Math.min(...v) - PAD, Math.max(...v) + PAD];
  const ticks = (r, list) => list.filter(v => v >= r[0] && v <= r[1]).map(tick);
  const ND = window.NSGA_DATA && window.NSGA_DATA.length ? window.NSGA_DATA : [{ bx: -2, rx: -2, by: -2, ry: -2 }];
  const BX = span(ND.flatMap(d => [d.bx, d.rx])), BY = span(ND.flatMap(d => [d.by, d.ry]));   // budgets and reached costs
  const CFG = {
    X: BX, Y: BY, Z: [0.15, 1.0],
    XT: ticks(BX, [-3, -2.5, -2, -1.5, -1, -0.5]), YT: ticks(BY, [-2.8, -2.4, -2, -1.6, -1.2]),
    ZT: [0.2, 0.4, 0.6, 0.8, 1.0].map(v => ({ v, label: v.toFixed(1) })),
    xTitle: "rate cost (log₁₀)", yTitle: "synaptic cost (log₁₀)", zTitle: "worst-task accuracy",
    aspect: [1, 1, 0.66], margin: { l: 122, r: 108, t: 22, b: 64 },
  };
  const META = window.NSGA_META || { pop: 48, ngen: 6 };
  const AZ = [-52, -24], EL = 24 * Math.PI / 180, NGEN = META.ngen, POP = META.pop;
  const LATER = NGEN > 3 ? `Generations 2 to ${NGEN - 1}: the same loop.` : "Generation 2: the same loop.";
  const RDYLGN = ["#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b", "#ffffbf", "#d9ef8b", "#a6d96a", "#66bd63", "#1a9850", "#006837"];

  const STAGES = [];
  const add = (name, gen, dur, hold, step, cap) => STAGES.push({ name, gen, dur, hold, step, cap });
  add("init", 0, 1.8, 0.8, 0, `Generation 0: ${POP} networks, each given a random pair of budgets (rate, synaptic). Not trained yet.`);
  add("train", 0, 3.2, 0.9, 1, "Each network is trained under its own budgets. It rises to its worst-task accuracy and moves to the costs it actually reached.");
  add("check", 0, 1.2, 1.2, 2, "Networks that fail a task (×) are kept in the results, but they rank last.");
  add("keep", 0, 1.2, 2.0, 3, `Ringed: the front, networks that no other network beats on accuracy and both costs at once. All ${POP} become parents.`);
  add("breed", 1, 1.8, 0.8, 4, `The parents' budgets are mixed and slightly changed: ${POP} new pairs of budgets (blue), generation 1.`);
  add("train", 1, 3.0, 0.7, 1, "Generation 1 is trained the same way.");
  add("check", 1, 1.0, 0.8, 2, "Networks that fail a task rank last.");
  add("keep", 1, 1.4, 3.0, 3, `Parents and children (${2 * POP}) are ranked together; the best ${POP} become the next parents. Faded: not picked as parents, but still counted.`);
  for (let g = 2; g < NGEN; g++) {
    add("breed", g, 0.7, 0.15, 4, LATER);
    add("train", g, 1.1, 0.15, 1, LATER);
    add("check", g, 0.35, 0.1, 2, LATER);
    add("keep", g, 0.7, 0.5, 3, `Once the front has more than ${POP} networks, parents are picked to spread along it. Faded front networks still count.`);
  }
  add("result", NGEN - 1, 1.4, 5.5, -1, "");
  const TOTAL = STAGES.reduce((s, k) => s + k.dur + k.hold, 0);

  const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
  const ease = t => { t = clamp(t, 0, 1); return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; };
  const back = t => { t = clamp(t, 0, 1); const c = 1.7; return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2); };
  const lerp = (a, b, t) => a + (b - a) * t;
  const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const mix = (a, b, t) => a.map((v, i) => Math.round(lerp(v, b[i], t)));
  const css = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
  const CM = RDYLGN.map(rgb);
  const accCol = a => { a = clamp(a, 0, 1) * 10; const i = Math.min(Math.floor(a), 9); return mix(CM[i], CM[i + 1], a - i); };

  function stageAt(t) {
    let k = 0;
    while (k < STAGES.length - 1 && t > STAGES[k].dur + STAGES[k].hold) { t -= STAGES[k].dur + STAGES[k].hold; k++; }
    return { k, p: clamp(t / STAGES[k].dur, 0, 1) };
  }
  function prog(k, p, name, gen) {
    const j = STAGES.findIndex(s => s.name === name && s.gen === gen);
    return j < 0 ? 0 : k < j ? 0 : k > j ? 1 : p;
  }
  const stagger = (p, i, n, spread) => clamp((p - (i / n) * spread) / (1 - spread), 0, 1);

  function setup(root) {
    const D = window.NSGA_DATA || [];
    const P = Plot3D(root.querySelector("canvas"), CFG), ctx = P.ctx;
    const { X, Y, Z } = CFG;
    const steps = [...root.querySelectorAll(".nsga-step")];
    const cap = root.querySelector(".nsga-cap");
    const pts = D.map((d, i) => ({ ...d, ok: d.a >= 0.6, c: accCol(d.a), idx: D.filter((e, j) => j < i && e.g === d.g).length }));
    const nG = [...Array(NGEN)].map((_, g) => pts.filter(d => d.g === g).length);
    const nFail = [...Array(NGEN)].map((_, g) => pts.filter(d => d.g === g && !d.ok).length);
    const nFront = [...Array(NGEN)].map((_, g) => pts.filter(d => (d.f >> g) & 1).length);
    const nOk = pts.filter(d => d.ok).length;
    const bit = (v, g) => (g < 0 ? 0 : (v >> g) & 1);
    const azs = []; for (let a = AZ[0]; a <= AZ[1]; a += 2) azs.push(a);

    function plane(alpha) {
      if (alpha <= 0) return;
      const pl = [[X[0], Y[0]], [X[1], Y[0]], [X[1], Y[1]], [X[0], Y[1]]].map(([x, y]) => P.proj(x, y, 0.6));
      P.poly(pl); ctx.fillStyle = css(rgb(TH.RED), 0.07 * alpha); ctx.fill();
      ctx.setLineDash([5, 4]); ctx.strokeStyle = css(rgb(TH.RED), 0.6 * alpha); ctx.stroke(); ctx.setLineDash([]);
      const q = pl.reduce((a, b) => (b.x < a.x ? b : a));
      ctx.globalAlpha *= alpha;
      P.text("every task ≥ 0.6", { x: q.x - 8, y: q.y }, { color: TH.RED, align: "right", size: 14 });
      ctx.globalAlpha /= alpha;
    }

    function draw(t) {
      P.resize();
      P.fit(azs, EL);
      const { k, p } = stageAt(t);
      const st = STAGES[k];
      P.az = (AZ[0] + (AZ[1] - AZ[0]) * (t / TOTAL)) * Math.PI / 180;
      P.el = EL;
      ctx.globalAlpha = clamp(Math.min(t / 0.5, (TOTAL - t) / 0.6), 0, 1);

      P.drawBox();
      plane(prog(k, p, "check", 0));
      P.drawAxes();

      const res = prog(k, p, "result", NGEN - 1);
      const items = [];
      pts.forEach(d => {
        const born = stagger(prog(k, p, d.g ? "breed" : "init", d.g), d.idx, nG[d.g], 0.6);
        if (born <= 0) return;
        const tr = ease(stagger(prog(k, p, "train", d.g), d.idx, nG[d.g], 0.5));
        const ck = d.ok ? 0 : ease(prog(k, p, "check", d.g) * 1.4 - 0.2);
        const x = lerp(d.bx, d.rx, tr), y = lerp(d.by, d.ry, tr);
        const z = lerp(Z[0], d.a, tr);                        // failing networks stay at their accuracy (red cross)
        let c = mix(d.g === 0 ? rgb(TC("ax", "#8e8e93")) : rgb(TH.BLUE), d.c, tr);
        if (!d.ok) c = mix(c, rgb(TH.RED), clamp(ck * 2, 0, 1));
        // kept / not kept after each generation's "keep" (exact NSGA-III population), then the result
        let a = 1, ring = 0;
        for (let g = Math.max(d.g, 1); g < NGEN; g++) a = lerp(a, bit(d.k, g) ? 1 : 0.22, ease(prog(k, p, "keep", g)));
        for (let g = d.g; g < NGEN; g++) {
          const q = ease(prog(k, p, "keep", g) * 1.5);
          if (q > 0) ring = lerp(g > d.g ? bit(d.f, g - 1) : 0, bit(d.f, g), q);
        }
        if (res > 0) { a = lerp(a, bit(d.f, NGEN - 1) ? 1 : 0.3, ease(res)); }
        items.push({ q: P.proj(x, y, z), x, y, z, c, a, ring, cross: !d.ok && ck > 0.5, pop: back(born) });
      });

      items.forEach(it => {
        if (it.z <= Z[0] + 0.005 || it.cross) return;
        const f = P.proj(it.x, it.y, Z[0]);
        ctx.strokeStyle = `rgba(0,0,0,${(window.cmcDark && cmcDark() ? 0.4 : 0.11) * it.a})`; ctx.lineWidth = 1; P.line(it.q, f);
        ctx.beginPath(); ctx.ellipse(f.x, f.y, 4 * f.f, 1.8 * f.f, 0, 0, 2 * Math.PI);
        ctx.fillStyle = `rgba(0,0,0,${(window.cmcDark && cmcDark() ? 0.4 : 0.1) * it.a})`; ctx.fill();
      });
      items.sort((a, b) => b.q.d - a.q.d).forEach(it => {
        const r = 6 * it.q.f * it.pop;
        if (it.cross) {
          ctx.strokeStyle = css(rgb(TH.RED), 0.9 * it.a); ctx.lineWidth = 2.2; const s = 4.8 * it.q.f;
          P.line({ x: it.q.x - s, y: it.q.y - s }, { x: it.q.x + s, y: it.q.y + s });
          P.line({ x: it.q.x - s, y: it.q.y + s }, { x: it.q.x + s, y: it.q.y - s });
          return;
        }
        ctx.beginPath(); ctx.arc(it.q.x, it.q.y, Math.max(r, 0), 0, 2 * Math.PI);
        ctx.fillStyle = css(it.c, it.a); ctx.fill();
        ctx.lineWidth = 1; ctx.strokeStyle = css(rgb(TC("bg", "#ffffff")), 0.9 * it.a); ctx.stroke();
        if (it.ring > 0) {
          ctx.beginPath(); ctx.arc(it.q.x, it.q.y, r + 3 + 5 * (1 - it.ring), 0, 2 * Math.PI);
          ctx.lineWidth = 1.6; ctx.strokeStyle = css(rgb(TH.INK), it.ring); ctx.stroke();
        }
      });

      // counts, top left
      const g = st.gen, seen = nG.slice(0, g + 1).reduce((s, v) => s + v, 0);
      let label = `Generation ${g}: ${nG[g]} networks`;
      if (st.name === "check") label = `Generation ${g}: ${nFail[g]} of ${nG[g]} fail a task`;
      if (st.name === "keep") label = g ? `Generation ${g}: ${POP} of ${2 * POP} picked as parents · front so far: ${nFront[g]}` : `Generation 0: front so far: ${nFront[0]}`;
      if (st.name === "result") label = `${NGEN} generations: ${seen} networks trained, ${nOk} do every task, ${nFront[NGEN - 1]} on the front`;
      P.text(label, { x: 4, y: 14 }, { size: 16, color: TH.INK, align: "left" });
      // front size per generation, small bars under the label
      const done = st.name === "keep" ? (p > 0.3 ? g : g - 1) : st.name === "result" ? NGEN - 1 : g - 1;
      P.text("front size", { x: 4, y: 40 }, { size: 12, align: "left" });
      for (let j = 0; j < NGEN; j++) {
        const h = j <= done ? nFront[j] * 0.42 : 0, bx = 70 + j * 16;
        ctx.fillStyle = j <= done ? TC("ax", "#8e8e93") : TC("line", "#e5e5ea"); ctx.fillRect(bx, 80 - (j <= done ? h : 2), 11, j <= done ? h : 2);
        P.text(String(j), { x: bx + 5.5, y: 88 }, { size: 10 });
        if (j <= done) P.text(String(nFront[j]), { x: bx + 5.5, y: 80 - h - 7 }, { size: 10 });
      }
      ctx.globalAlpha = 1;

      steps.forEach((s, i) => s.classList.toggle("on", i === st.step));
      const capText = st.name === "result"
        ? `The front is taken over all ${seen} networks. Generation 0 already reached ${Math.max(...pts.filter(d => d.g === 0).map(d => d.a)).toFixed(2)}; later generations mostly added points along the front (${nFront[0]} → ${nFront[NGEN - 1]}).`
        : st.cap;
      if (cap.dataset.k !== String(k)) { cap.dataset.k = String(k); cap.textContent = capText; }
    }

    Plot3D.onSlide(root, t => draw(t % TOTAL));
  }

  function init() { document.querySelectorAll(".nsga-anim").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
