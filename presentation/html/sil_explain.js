// How k-means groups neurons and how k is chosen (slide "Clustering based on task variance across the front"), a sketch
// next to the maps. The step is the number of visible fragments ".sil-frag" (one span):
//   0  each neuron's profile over the 20 tasks: task variance, divided by the neuron's largest, as a bar strip
//      (four real E neurons of front66 g5_31 seed 0: neuron 192 of the Task variance slide and the two example pairs of
//      the shared-task-profile slide; same numbers as assets/tv_data_f66.js / l2l_data_f66.js). On entering the slide
//      the bars grow from the baseline, row by row (~1 s).
//   1  the search over k on a 2D sketch of the 20-dimensional profiles: 48 grey points in four compact blobs appear;
//      then k-means for k = 2, 3, 4, 5, 6 in turn (~0.85 s each): k centroids (diamonds) appear at seeded random
//      positions, rounds of assign (points take the nearest centroid's colour) and update (centroids glide to their
//      group's mean) until nothing changes, and that k's silhouette grows as a bar in the small chart on the right
//      (k under it). Then the best bar turns accent, the points go back to the best k's grouping (k = 4, the blobs),
//      circles close around the groups and the strips take their group's colour (~5.4 s in all).
//      All real, computed here: Lloyd's k-means from seeded random starts (per k the lowest-SSE solution of 60
//      starts), mean silhouette per k (Euclidean, on the sketch points).
// Going back a step shows the end state, no replay; prefers-reduced-motion shows end states only.
// SVG, no libraries; colours are the deck's CSS variables (key D works).
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const INK = "var(--ink)", MUTED = "var(--muted)", AX = "var(--ax)", E = "var(--E)", FAINT = "var(--faint)";
  const ACC = "var(--accent)";
  const GRP = [1, 2, 3, 4, 5, 6].map(i => `var(--grp${i})`);       // 1-4: the drawn blobs; 5, 6: only while k > 4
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
  const smooth = (t, t0, dur) => { const p = clamp((t - t0) / dur); return p * p * (3 - 2 * p); };

  // ------------------------------------------------------------------ the sketch data and the real k-means / silhouette
  const BLOB = [[92, 252], [222, 232], [128, 338], [258, 324]], RB = 17, NPB = 12, KS = [2, 3, 4, 5, 6];
  function sketch() {
    let seed = 11;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const gauss = () => { let s = 0; for (let k = 0; k < 6; k++) s += rnd(); return (s - 3) / Math.sqrt(0.5); };
    const pts = [];
    BLOB.forEach(([cx, cy], g) => {                                 // four blobs: a jittered sunflower disc each
      for (let k = 0; k < NPB; k++) {
        const r = RB * Math.sqrt((k + 0.5) / NPB), th = 2.39996 * k + 1.7 * g;
        pts.push({ g, x: cx + r * Math.cos(th) + 2 * gauss(), y: cy + r * Math.sin(th) + 2 * gauss() });
      }
    });
    pts.forEach(p => { p.dl = 0.25 * rnd(); });                      // staggered fade-in
    const d = (p, q) => Math.hypot(p.x - q[0], p.y - q[1]);
    const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    function lloyd(init) {                                           // rounds of {assignment, centroids before, after}
      const rounds = [];
      let cen = init.map(c => c.slice()), lab = null;
      for (let n = 0; n < 30; n++) {
        const nl = pts.map(p => cen.reduce((b, q, j) => (d(p, q) < d(p, cen[b]) ? j : b), 0));
        if (lab && nl.every((v, i) => v === lab[i])) break;          // converged: assignment unchanged
        lab = nl;
        const nc = cen.map((q, j) => {
          const ps = pts.filter((p, i) => lab[i] === j);
          return ps.length ? [ps.reduce((s, p) => s + p.x, 0) / ps.length, ps.reduce((s, p) => s + p.y, 0) / ps.length] : q;
        });
        rounds.push({ lab, from: cen, to: nc });
        cen = nc;
      }
      const sse = pts.reduce((s, p, i) => s + d(p, cen[lab[i]]) ** 2, 0);
      return { init, rounds, cen, lab, sse, empty: cen.some((_, j) => !lab.includes(j)) };
    }
    function silhouette(lab, k) {                                    // mean over points of (b - a) / max(a, b)
      let tot = 0;
      pts.forEach((p, i) => {
        const m = Array(k).fill(0), c = Array(k).fill(0);
        pts.forEach((q, j) => { if (i !== j) { m[lab[j]] += Math.hypot(p.x - q.x, p.y - q.y); c[lab[j]]++; } });
        if (!c[lab[i]]) return;                                      // singleton: s = 0
        const a = m[lab[i]] / c[lab[i]];
        const b = Math.min(...m.map((v, j) => (j === lab[i] || !c[j] ? Infinity : v / c[j])));
        tot += (b - a) / Math.max(a, b);
      });
      return tot / pts.length;
    }
    const runs = KS.map(k => {                                       // per k: lowest SSE of 60 seeded random starts
      const tries = [];
      for (let s = 1; s <= 60; s++) {
        seed = 1000 * k + s;
        const r = lloyd(Array.from({ length: k }, () => [x0 + (x1 - x0) * rnd(), y0 + (y1 - y0) * rnd()]));
        if (!r.empty) tries.push(r);
      }
      const best = Math.min(...tries.map(r => r.sse));
      const ok = tries.filter(r => r.sse < best + 1e-6);             // ties: the start that shows 2-3 rounds
      ok.sort((a, b) => Math.abs(a.rounds.length - 2.5) - Math.abs(b.rounds.length - 2.5));
      const r = ok[0];
      // colours: a cluster mostly made of blob g takes blob g's colour (largest share first), the rest 5, 6
      const share = r.cen.map((_, j) => {
        const cnt = BLOB.map((_, g) => pts.filter((p, i) => r.lab[i] === j && p.g === g).length);
        const g = cnt.indexOf(Math.max(...cnt));
        return { j, g, f: cnt[g] };
      }).sort((a, b) => b.f - a.f);
      const col = Array(k), used = new Set();
      let spare = BLOB.length;
      share.forEach(({ j, g }) => { if (!used.has(g)) { col[j] = g; used.add(g); } else col[j] = spare++; });
      return Object.assign(r, { k, col, s: silhouette(r.lab, k) });
    });
    const ib = runs.reduce((b, r, i) => (r.s > runs[b].s ? i : b), 0);
    return { pts, runs, ib };
  }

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

    // ---------------------------------------------------------------- bottom: k-means for k = 2..6, silhouette per k
    const { pts, runs, ib } = sketch();
    const best = runs[ib];
    const S2 = el(svg, "g", {});
    const ly2 = 292;
    txt(S2, 13, ly2, "k-means", { "text-anchor": "middle", "font-size": 16, transform: `rotate(-90 13 ${ly2})` });
    const rings = BLOB.map((_, g) => {                               // tight circle around each blob's points
      const ps = pts.filter(p => p.g === g);
      const cx = ps.reduce((s, p) => s + p.x, 0) / ps.length, cy = ps.reduce((s, p) => s + p.y, 0) / ps.length;
      const r = Math.max(...ps.map(p => Math.hypot(p.x - cx, p.y - cy))) + 8;
      return { r, n: el(S2, "circle", { cx, cy, r, fill: GRP[g], "fill-opacity": 0.1, stroke: GRP[g],
                                         "stroke-opacity": 0.6, "stroke-width": 1.3 }) };
    });
    const dots = pts.map(p => el(S2, "circle", { cx: p.x, cy: p.y, r: 4.5, fill: FAINT, stroke: "var(--bg)",
                                                 "stroke-width": 1 }));
    const cents = runs.map(r => r.cen.map((_, j) => el(S2, "path", { d: "M 0 -8 L 7 0 L 0 8 L -7 0 Z",
      fill: GRP[r.col[j]], stroke: INK, "stroke-width": 1.5, "stroke-linejoin": "round", opacity: 0 })));
    // silhouette per k: a small bar chart
    const CX0 = 348, CDX = 26, CBW = 17, YB = 336, HB = 100;
    el(S2, "line", { x1: CX0 - 14, x2: CX0 + 4 * CDX + 14, y1: YB + 0.5, y2: YB + 0.5, stroke: AX, "stroke-width": 0.8 });
    txt(S2, CX0 - 14, YB - HB - 6, "silhouette", { "font-size": 14 });
    txt(S2, CX0 - 22, YB + 18, "k", { "text-anchor": "middle", "font-style": "italic", "font-size": 15 });
    const sbars = runs.map((r, i) => el(S2, "rect", { x: CX0 + i * CDX - CBW / 2, width: CBW, rx: 1.5, y: YB, height: 0,
                                                       fill: FAINT }));
    const klab = runs.map((r, i) => txt(S2, CX0 + i * CDX, YB + 18, String(r.k), { "text-anchor": "middle" }));

    // ---------------------------------------------------------------- timeline
    // tS: seconds since the bars started growing; tC: seconds since the search started (< 0: hidden)
    const TK0 = 0.45, PK = 0.85, TR = 0.55;                          // k phase i starts at TK0 + i PK; rounds take TR
    const tk = i => TK0 + i * PK;
    const TF = tk(runs.length), TEND = TF + 0.3, TSTOP = TF + 1;     // best k chosen at TF; converged look at TEND
    const ri = runs.map((r, i) => r.rounds.map((_, n) => tk(i) + 0.2 + n * TR / r.rounds.length));   // round starts
    // dot colour events: each assignment, then the best k's grouping again at TF
    const ev = [];
    runs.forEach((r, i) => r.rounds.forEach((rd, n) => ev.push({ t: ri[i][n], d: Math.min(0.15, 0.45 * TR / r.rounds.length),
                                                                 c: rd.lab.map(l => GRP[r.col[l]]) })));
    ev.push({ t: TF, d: 0.3, c: best.lab.map(l => GRP[best.col[l]]) });
    const mix = (a, b, e) => (a === b || e >= 1 ? b : e <= 0 ? a : `color-mix(in srgb, ${b} ${Math.round(100 * e)}%, ${a})`);
    function render(tS, tC) {
      strips.forEach((s, i) => {
        const e = prog(tS, 0.17 * i, 0.45);
        s.bars.forEach((r, t) => { const h = BH * s.v[t] * e; r.setAttribute("y", s.yb - h);
                                   r.setAttribute("height", Math.max(h, 0.01)); });
        const c = tC >= TEND ? GRP[s.g] : E;
        s.bars.forEach(r => r.setAttribute("fill", c));
        s.glyph.setAttribute("fill", c);
      });
      S2.style.opacity = tC >= 0 ? 1 : 0;
      if (tC < 0) return;
      const m = ev.reduce((b, e, i) => (tC >= e.t ? i : b), -1);   // latest colour event
      pts.forEach((p, i) => {
        dots[i].style.opacity = prog(tC, p.dl, 0.15);
        const now = m < 0 ? FAINT : ev[m].c[i], was = m < 1 ? FAINT : ev[m - 1].c[i];
        dots[i].style.fill = m < 0 ? FAINT : mix(was, now, prog(tC, ev[m].t, ev[m].d));
      });
      runs.forEach((r, i) => {                                       // centroids: pop in, glide, leave at the next k
        const n = r.rounds.reduce((b, _, q) => (tC >= ri[i][q] ? q : b), -1);
        const dur = TR / r.rounds.length;
        let vis = prog(tC, tk(i), 0.2) * (1 - smooth(tC, tk(i + 1) - 0.08, 0.15));
        if (i === ib && tC >= TF) vis = prog(tC, TF + 0.1, 0.25);    // the best k comes back, converged
        cents[i].forEach((node, j) => {
          let x = r.init[j][0], y = r.init[j][1];
          if (n >= 0) {
            const { from, to } = r.rounds[n], e = smooth(tC, ri[i][n] + 0.4 * dur, 0.6 * dur);
            x = from[j][0] + (to[j][0] - from[j][0]) * e; y = from[j][1] + (to[j][1] - from[j][1]) * e;
          }
          node.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${(0.4 + 0.6 * vis).toFixed(3)})`);
          node.style.opacity = vis;
        });
        const e = prog(tC, tk(i) + 0.2 + TR, 0.2);                   // converged: its silhouette bar grows
        sbars[i].setAttribute("height", (HB * r.s * e).toFixed(1));
        sbars[i].setAttribute("y", (YB - HB * r.s * e).toFixed(1));
        const pick = i === ib ? prog(tC, TF, 0.3) : 0;
        sbars[i].style.fill = mix(FAINT, ACC, pick);
        const on = tC >= tk(i) && tC < tk(i + 1);                    // the k being tried, then the chosen k
        klab[i].style.fill = pick > 0 ? ACC : on ? INK : MUTED;
        klab[i].style.fontWeight = on || pick > 0 ? "bold" : "normal";
      });
      rings.forEach(({ r, n }) => {                                  // chosen: circles close in around the groups
        const e = prog(tC, TEND, 0.4);
        n.style.opacity = e;
        n.setAttribute("r", r * (1.3 - 0.3 * e));
      });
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
          running = tS < 1.2 || (tC >= 0 && tC < TSTOP);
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
