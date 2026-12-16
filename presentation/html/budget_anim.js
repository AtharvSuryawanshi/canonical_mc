// Slide animations for "Synaptic budget" and "Rate budget" (slides.qmd). Plain SVG + requestAnimationFrame,
// no libraries. Each animation restarts when its slide is shown and pauses while it is hidden.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const E = "var(--E)", I = "var(--I)", CUT = "var(--cut)", INK = "var(--ink)", MUTED = "var(--ax)", LINE = "var(--line2)";

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const lerp = (a, b, t) => a + (b - a) * t;
  const sum = a => a.reduce((s, x) => s + x, 0);

  // run draw(t_seconds) while the element's slide is on screen; t restarts at 0 each time the slide is entered
  function onSlide(root, draw) {
    let t0 = null;
    const section = root.closest("section");
    (function frame(now) {
      const shown = !section || section.classList.contains("present");
      if (shown) {
        if (t0 === null) t0 = now;
        draw((now - t0) / 1000);
      } else t0 = null;
      requestAnimationFrame(frame);
    })(performance.now());
  }

  function setCaption(box, step, text) {
    const key = step + text;
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    box.innerHTML = (step ? `<span class="anim-step">${step}</span>` : "") + text;
  }

  // ---------------------------------------------------------------- synaptic budget: subtractive normalisation
  // theta such that sum(max(w - theta, 0)) = budget (the L1 projection the network uses, Duchi et al. 2008)
  function theta(w, budget) {
    const u = w.filter(x => x > 0).sort((a, b) => b - a);
    let cs = 0, th = 0;
    for (let k = 0; k < u.length; k++) {
      cs += u[k];
      const t = (cs - budget) / (k + 1);
      if (u[k] - t > 0) th = t;
    }
    return Math.max(th, 0);
  }

  function synaptic(root) {
    const cap = root.querySelector(".anim-cap");
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "-20 -10 670 440", width: "100%" });
    const W0 = [0.95, 0.42, 0.22, 0.80, 0.10, 0.62, 0.48, 0.88, 0.30, 0.55, 0.72, 0.18, 0.66, 0.36, 0.58, 0.26];
    const isI = W0.map((_, i) => i === 3 || i === 9 || i === 13);
    const B = sum(W0);
    const n = W0.length;
    const CYCLES = 8;
    // deterministic "random" learning: each step 3 live synapses grow, strong ones more likely (competition)
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const C = [];   // per cycle: {pre, grown, th, after}
    let w = W0.slice();
    for (let c = 0; c < CYCLES; c++) {
      const grown = w.slice();
      const picked = new Set();
      while (picked.size < Math.min(3, w.filter(x => x > 0).length)) {
        const wt = w.map(x => (x < 1.5 ? x : 0.05)), tot = sum(wt);
        let r = rnd() * tot, i = 0;
        for (; i < n; i++) { r -= wt[i]; if (r <= 0 && w[i] > 0) break; }
        if (i < n) picked.add(i);
      }
      picked.forEach(i => { grown[i] += 0.28 + 0.14 * rnd(); });
      const th = theta(grown, B);
      const after = grown.map(x => Math.max(x - th, 0));
      C.push({ pre: w, grown, th, after });
      w = after;
    }
    // phases per cycle (seconds): grow, show theta slice, cut, remove zeros, rest
    const P = { grow: 0.45, mark: 0.35, cut: 0.5, gone: 0.35, rest: 0.25 };
    const CYC = P.grow + P.mark + P.cut + P.gone + P.rest;
    const START = 1.0, END = 2.0;
    const total = START + CYCLES * CYC + END;

    // layout
    const x0 = 48, x1 = 470, yb = 360, H = 300;
    const ymax = Math.max(1.45, ...C.map(c => Math.max(...c.grown)) ) * 1.04;
    const y = v => yb - (v / ymax) * H;
    const bw = (x1 - x0) / n;
    el(svg, "line", { x1: x0 - 6, x2: x1, y1: yb, y2: yb, stroke: INK, "stroke-width": 1.5 });
    el(svg, "text", { x: (x0 + x1) / 2, y: yb + 34, "text-anchor": "middle", "font-size": 22, fill: MUTED },
       "Recurrent synapses");
    el(svg, "text", { x: 6, y: yb - H / 2, "text-anchor": "middle", "font-size": 22, fill: MUTED,
                      transform: `rotate(-90 6 ${yb - H / 2})` }, "Synaptic strength |W|");
    const bars = [], slices = [], marks = [];
    for (let i = 0; i < n; i++) {
      const bx = x0 + i * bw + bw * 0.16;
      bars.push(el(svg, "rect", { x: bx, width: bw * 0.68, rx: 2, fill: E }));
      slices.push(el(svg, "rect", { x: bx, width: bw * 0.68, rx: 2, fill: CUT }));
      marks.push(el(svg, "text", { x: bx + bw * 0.34, y: yb - 6, "text-anchor": "middle", "font-size": 26,
                                   fill: MUTED, opacity: 0 }, "×"));
    }
    const brk = el(svg, "g", {});
    const brkPath = el(brk, "path", { fill: "none", stroke: CUT, "stroke-width": 2 });
    const brkTxt = el(brk, "text", { "font-size": 26, fill: CUT, "text-anchor": "end" }, "θ");

    // total gauge
    const gx = 516, gw = 46;
    el(svg, "text", { x: gx + gw / 2, y: yb + 34, "text-anchor": "middle", "font-size": 22, fill: MUTED }, "cost");
    const gScale = v => yb - (v / B) * (H * 0.62);
    const gBody = el(svg, "rect", { x: gx, width: gw, rx: 3, fill: "var(--grey)" });
    const gOver = el(svg, "rect", { x: gx, width: gw, rx: 3, fill: CUT });
    el(svg, "line", { x1: gx - 8, x2: gx + gw + 6, y1: gScale(B), y2: gScale(B), stroke: INK,
                      "stroke-width": 2, "stroke-dasharray": "6 4" });
    el(svg, "text", { x: gx + gw + 10, y: gScale(B) + 7, "font-size": 22, fill: INK }, "budget");
    el(svg, "line", { x1: gx - 4, x2: gx + gw + 4, y1: yb, y2: yb, stroke: INK, "stroke-width": 1.5 });
    const keptTxt = el(svg, "text", { x: gx + gw, y: 24, "text-anchor": "end", "font-size": 22, fill: MUTED });
    const stepTxt = el(svg, "text", { x: x0, y: 24, "font-size": 22, fill: MUTED });

    onSlide(root, t => {
      t = t % total;
      // h: bar heights, sl: theta slice height on top of each bar (0..th), op: bar opacity, c: cycle
      let h, sl = 0, th = 0, op = W0.map(() => 1), c = -1, step = 1, txt;
      if (t < START) { h = W0.slice(); txt = "At budget: total synaptic strength = budget"; }
      else if (t >= START + CYCLES * CYC) {
        h = w.slice(); c = CYCLES - 1; step = 0;
        txt = `After ${CYCLES} learning steps: ${h.filter(v => v > 0).length} of ${n} synapses left, total still at budget`;
      } else {
        c = Math.floor((t - START) / CYC);
        let s = t - START - c * CYC;
        const k = C[c];
        th = k.th;
        if (s < P.grow) {
          const a = ease(s / P.grow);
          h = k.pre.map((v, i) => lerp(v, k.grown[i], a));
          step = 2; txt = "Learning: some synapses grow, total over budget";
        } else if ((s -= P.grow) < P.mark) {
          h = k.grown.slice(); sl = th * ease(s / P.mark);
          step = 3; txt = "Subtract the same θ from every synapse";
        } else if ((s -= P.mark) < P.cut) {
          const a = ease(s / P.cut);
          h = k.grown.map(v => Math.max(v - th * a, 0)); sl = th * (1 - a);
          step = 3; txt = "Subtract the same θ from every synapse";
        } else {
          s -= P.cut;
          h = k.after.slice();
          const f = Math.min(s / P.gone, 1);
          // synapses pushed to zero this step: keep a stub that fades out
          op = k.after.map((v, i) => (v <= 0 && k.pre[i] > 0 ? 1 - f : 1));
          step = 4; txt = "Synapses at zero are removed";
        }
      }
      const pre = c >= 0 ? C[c].pre : W0;
      for (let i = 0; i < n; i++) {
        const dead = h[i] <= 1e-6;
        const stillFading = dead && pre[i] > 0 && op[i] > 0 && op[i] < 1;
        const hh = stillFading ? 0.035 : h[i];
        const top = Math.min(sl, hh);
        bars[i].setAttribute("y", y(hh)); bars[i].setAttribute("height", Math.max(yb - y(hh), 0));
        bars[i].setAttribute("opacity", dead && !stillFading ? 0 : op[i]);
        slices[i].setAttribute("y", y(hh)); slices[i].setAttribute("height", Math.max(y(hh - top) - y(hh), 0));
        slices[i].setAttribute("opacity", top > 1e-6 ? 0.9 : 0);
        marks[i].setAttribute("opacity", dead ? (stillFading ? 1 - op[i] : 1) : 0);
      }
      // theta bracket on the tallest bar while the slice is shown
      if (sl > 1e-3) {
        const j = h.indexOf(Math.max(...h));
        const bx = x0 + j * bw + bw * 0.16 - 6;
        const yt = y(h[j]), yl = y(h[j] - sl);
        brkPath.setAttribute("d", `M ${bx + 4} ${yt} H ${bx} V ${yl} H ${bx + 4}`);
        brkTxt.setAttribute("x", bx - 4); brkTxt.setAttribute("y", (yt + yl) / 2 + 6);
        brk.setAttribute("opacity", 1);
      } else brk.setAttribute("opacity", 0);
      const tot = sum(h);
      const gt = gScale(tot), bud = gScale(Math.min(tot, B));
      gBody.setAttribute("y", bud); gBody.setAttribute("height", yb - bud);
      gOver.setAttribute("y", gt); gOver.setAttribute("height", Math.max(bud - gt, 0));
      keptTxt.textContent = `synapses kept: ${h.filter(v => v > 1e-6).length} / ${n}`;
      stepTxt.textContent = c >= 0 ? `learning step ${c + 1} / ${CYCLES}` : "";
      setCaption(cap, step, txt);
    });
  }

  // ---------------------------------------------------------------- rate budget: learned weight + rho term
  // Toy model: one rate cost r (in units of the budget), task loss a (r - 3)^2 (the task alone wants 3x the budget),
  // gradient descent on r; lambda follows the training rule (BudgetConstraint: eta 0.01, EMA 0.9, clip, lambda0 0.01).
  function toy(rho, T) {
    const a = 0.15, rTask = 3, lr = 0.05, eta = 0.01;
    let r = rTask, integ = Math.log(0.01), vema = null;
    const R = [], L = [];
    for (let t = 0; t < T; t++) {
      const lam = Math.exp(integ), v = r - 1;
      r = Math.max(r - lr * (2 * a * (r - rTask) + lam + rho * Math.max(v, 0)), 0);
      vema = vema === null ? r - 1 : 0.9 * vema + 0.1 * (r - 1);
      integ = Math.min(Math.max(integ + eta * Math.max(-1, Math.min(1, vema)), Math.log(1e-6)), Math.log(1e4));
      R.push(r); L.push(Math.exp(integ));
    }
    return { R, L };
  }

  function rate(root) {
    const cap = root.querySelector(".anim-cap");
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: "-20 -10 670 440", width: "100%" });
    const T = 2000, DRAW = 11, HOLD = 4;
    const on = toy(1, T), off = toy(0, T);

    const xa = 84, xb = 620;
    const X = t => xa + (t / T) * (xb - xa);
    // top panel: rate cost / budget
    const ta = 18, tb = 196, rmax = 3.3;
    const Yr = v => tb - (v / rmax) * (tb - ta);
    // bottom panel: lambda, log axis
    const ba = 232, bb = 372, lmin = Math.log10(0.005), lmax = Math.log10(2);
    const Yl = v => bb - ((Math.log10(v) - lmin) / (lmax - lmin)) * (bb - ba);

    el(svg, "rect", { x: xa, y: ta, width: xb - xa, height: Yr(1) - ta, fill: CUT, opacity: 0.07 });
    el(svg, "text", { x: xb - 6, y: ta + 24, "text-anchor": "end", "font-size": 21, fill: CUT }, "over budget");
    el(svg, "line", { x1: xa, x2: xb, y1: Yr(1), y2: Yr(1), stroke: INK, "stroke-width": 2,
                      "stroke-dasharray": "6 4" });
    el(svg, "text", { x: xb - 6, y: Yr(1) + 24, "text-anchor": "end", "font-size": 21, fill: INK }, "budget");
    [0, 1, 2, 3].forEach(v => {
      el(svg, "text", { x: xa - 8, y: Yr(v) + 7, "text-anchor": "end", "font-size": 19, fill: MUTED },
         v === 1 ? "1×" : v + "×");
    });
    el(svg, "line", { x1: xa, x2: xa, y1: ta, y2: tb, stroke: LINE });
    el(svg, "line", { x1: xa, x2: xb, y1: tb, y2: tb, stroke: LINE });
    el(svg, "text", { x: 6, y: (ta + tb) / 2, "text-anchor": "middle", "font-size": 22, fill: MUTED,
                      transform: `rotate(-90 6 ${(ta + tb) / 2})` }, "Rate cost");

    [0.01, 0.1, 1].forEach(v => {
      el(svg, "line", { x1: xa, x2: xb, y1: Yl(v), y2: Yl(v), stroke: "var(--card)" });
      el(svg, "text", { x: xa - 8, y: Yl(v) + 7, "text-anchor": "end", "font-size": 19, fill: MUTED }, String(v));
    });
    el(svg, "line", { x1: xa, x2: xa, y1: ba, y2: bb, stroke: LINE });
    el(svg, "line", { x1: xa, x2: xb, y1: bb, y2: bb, stroke: LINE });
    el(svg, "text", { x: -6, y: (ba + bb) / 2, "text-anchor": "middle", "font-size": 22, fill: MUTED,
                      transform: `rotate(-90 -6 ${(ba + bb) / 2})` }, "weight of the");
    el(svg, "text", { x: 18, y: (ba + bb) / 2, "text-anchor": "middle", "font-size": 22, fill: MUTED,
                      transform: `rotate(-90 18 ${(ba + bb) / 2})` }, "rate cost (λ)");
    el(svg, "text", { x: (xa + xb) / 2, y: bb + 38, "text-anchor": "middle", "font-size": 22, fill: MUTED },
       "Training step");

    const style = (col, dash, w) => ({ fill: "none", stroke: col, "stroke-width": w, "stroke-dasharray": dash,
                                       "stroke-linejoin": "round" });
    const rOff = el(svg, "path", style("var(--ax)", "5 4", 2));
    const lOff = el(svg, "path", style("var(--ax)", "5 4", 2));
    const rOn = el(svg, "path", style(INK, "", 3));
    const lOn = el(svg, "path", style("var(--term-lam)", "", 3));
    const dR = el(svg, "circle", { r: 6, fill: "var(--term-rho)" });
    const dL = el(svg, "circle", { r: 6, fill: "var(--term-lam)" });
    // legend
    const lg = el(svg, "g", { transform: `translate(${xa + 296}, ${ta + 44})` });
    el(lg, "line", { x1: 0, x2: 22, y1: 0, y2: 0, stroke: INK, "stroke-width": 3 });
    el(lg, "text", { x: 30, y: 5, "font-size": 15, fill: INK }, "with ρ term (as trained)");
    el(lg, "line", { x1: 0, x2: 22, y1: 22, y2: 22, stroke: "var(--ax)", "stroke-width": 2, "stroke-dasharray": "5 4" });
    el(lg, "text", { x: 30, y: 27, "font-size": 15, fill: MUTED }, "λ only (ρ = 0)");
    const path = (A, Y, n) => {
      let d = "";
      for (let t = 0; t < n; t += 4) d += (t ? "L" : "M") + X(t).toFixed(1) + " " + Y(A[t]).toFixed(1);
      return d;
    };
    const settled = on.R.findIndex((v, t) => t > 50 && on.R.slice(t).every(x => Math.abs(x - 1) < 0.03));

    onSlide(root, s => {
      s = s % (DRAW + HOLD);
      const n = Math.max(2, Math.min(T, Math.round((s / DRAW) * T)));
      rOn.setAttribute("d", path(on.R, Yr, n)); lOn.setAttribute("d", path(on.L, Yl, n));
      rOff.setAttribute("d", path(off.R, Yr, n)); lOff.setAttribute("d", path(off.L, Yl, n));
      const t = n - 1;
      dR.setAttribute("cx", X(t)); dR.setAttribute("cy", Yr(on.R[t]));
      dL.setAttribute("cx", X(t)); dL.setAttribute("cy", Yl(on.L[t]));
      if (t < 25) setCaption(cap, 1, "Start: the task alone would run the rate at 3× the budget");
      else if (t < 250) setCaption(cap, 2, "ρ term: pushes back at once, in proportion to the overshoot");
      else if (t < settled) setCaption(cap, 3, "λ keeps rising while the rate is above budget, and pulls it down");
      else setCaption(cap, 4, "On budget: the ρ term is now zero, λ stops changing and holds the rate there");
    });
  }

  function init() {
    document.querySelectorAll(".anim-syn").forEach(synaptic);
    document.querySelectorAll(".anim-rate").forEach(rate);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
