// "The tasks in action" (slide after "The 20 tasks"): one schematic trial of each core5 task (Go, Anti, DM 1, Ctx DM 1,
// DMS), one column per task, revealed one per click (".td-frag" spans); the newest column plays its trial in a loop,
// earlier ones stay at their last frame; clicking a column replays it. Timings and rules follow cmc/task.py ("yang"):
//   Go / Anti  stimulus (ring 1 here; either ring in training) stays on; fixation input off = go cue; saccade to the
//              stimulus / to the opposite direction (+180 deg).
//   DM 1       two stimuli on ring 1 (>= 90 deg apart, strengths 1 +- 0.2), both off at the go cue; saccade to the stronger.
//   Ctx DM 1   the same two directions on both rings, independent strengths (here they disagree); ring 1 decides.
//   DMS        sample, delay, test (stays on); fixation input never turns off; match: saccade to the test at test
//              onset; non-match: keep fixating. The column alternates a match and a non-match trial.
// Ring view: inner circle ring 1, outer ring 2, a stimulus = a bump on its ring (height ~ strength); dashed = shown
// earlier, now off; centre dot = fixation input (hollow when off); arrow = the correct saccade. Below: the trial on one
// shared time axis (fixation input, ring 1, ring 2, saccade), played part solid. SVG only, colours are CSS variables.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const REDUCED = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const COL = { 1: "var(--u-mod1)", 2: "var(--u-mod2)", out: "var(--act)", ink: "var(--ink)", muted: "var(--muted)" };
  const W = 1244, H = 560, KEYW = 124, COLW = (W - KEYW) / 5;
  const CY = 218, R = { 1: 58, 2: 90 }, AMP = 22, SIG = 0.22;
  const TY0 = 384, ROW = 30, BAR = 14, TMS = 2100, TPAD = 16;
  const SPEED = 0.62, HOLD = 1600;                       // trial ms per real ms; pause at the end of a trial (real ms)

  const ease = p => { p = Math.min(Math.max(p, 0), 1); return p * p * (3 - 2 * p); };
  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  const txt = (p, x, y, s, o) => el(p, "text", Object.assign({ x, y, "font-size": 16, fill: COL.muted, "font-family": FONT }, o), s);

  const GO_PH = (s, g) => [[0, "fixation"], [s, "stimulus"], [g, "response"]];
  const TASKS = [
    { fam: 0, name: "Go", rule: "saccade to the stimulus",
      trials: [{ T: 2000, fixOff: 1500, stims: [{ ring: 1, dir: 60, s: 1, on: 500 }], resp: { dir: 60, on: 1500 },
                 ph: GO_PH(500, 1500), marks: [[1500, "go cue", true]] }] },
    { fam: 1, name: "Anti", rule: "saccade opposite (180°)",
      trials: [{ T: 2000, fixOff: 1500, stims: [{ ring: 1, dir: 35, s: 1, on: 500 }], resp: { dir: 215, on: 1500 },
                 ph: GO_PH(500, 1500), marks: [[1500, "go cue", true]] }] },
    { fam: 2, name: "DM 1", rule: "saccade to the stronger",
      trials: [{ T: 1600, fixOff: 1100,
                 stims: [{ ring: 1, dir: 110, s: 1.2, on: 300, off: 1100, lane: 0 }, { ring: 1, dir: 335, s: 0.8, on: 300, off: 1100, lane: 1 }],
                 resp: { dir: 110, on: 1100 }, ph: GO_PH(300, 1100), marks: [[1100, "go cue", true]] }] },
    { fam: 2, name: "Ctx DM 1", rule: "use ring 1, ignore ring 2",
      trials: [{ T: 1600, fixOff: 1100,
                 stims: [{ ring: 1, dir: 40, s: 1.2, on: 300, off: 1100, lane: 0 }, { ring: 1, dir: 215, s: 0.8, on: 300, off: 1100, lane: 1 },
                         { ring: 2, dir: 40, s: 0.8, on: 300, off: 1100, lane: 0 }, { ring: 2, dir: 215, s: 1.2, on: 300, off: 1100, lane: 1 }],
                 resp: { dir: 40, on: 1100 }, ph: GO_PH(300, 1100), marks: [[1100, "go cue", true]] }] },
    { fam: 3, name: "DMS", rule: "saccade only on a match",
      trials: [70, 190].map((test, k) => ({
        T: 2100, fixOff: null,
        stims: [{ ring: 1, dir: 70, s: 1, on: 400, off: 800 }, { ring: 1, dir: test, s: 1, on: 1600 }],
        resp: k ? null : { dir: test, on: 1600 },
        ph: [[0, "fixation"], [400, "sample"], [800, "delay"], [1600, k ? "non-match: keep fixating" : "match: saccade to test"]],
        marks: [[600, "sample"], [1200, "delay"], [1850, "test"]] })) },
  ];
  const FAMS = [["Go", 0, 1], ["Anti", 1, 2], ["Decision making", 2, 4], ["Matching", 4, 5]];

  function setup(root) {
    const svg = el(root.querySelector(".anim-svg"), "svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H });
    const cx0 = i => KEYW + COLW * i, ccx = i => KEYW + COLW * (i + 0.5);
    const tx = (i, ms) => cx0(i) + TPAD + ms / TMS * (COLW - 2 * TPAD);

    // ------------------------------------------------------------ key (left column)
    const key = el(svg, "g", {});
    const KX = 4, KT = KX + 26;
    const arcAt = (y, c, dash) => el(key, "path", { d: `M${KX} ${y + 5} A 16 16 0 0 1 ${KX + 18} ${y - 6}`, fill: "none",
      stroke: c, "stroke-width": 2.2, "stroke-dasharray": dash ? "4 3" : "none" });
    [[CY - 66, "ring 1 (inner)", g => arcAt(CY - 66, COL[1])],
     [CY - 38, "ring 2 (outer)", g => arcAt(CY - 38, COL[2])],
     [CY - 10, "shown earlier", g => arcAt(CY - 10, COL.muted, true)],
     [CY + 18, "fixation", g => el(key, "circle", { cx: KX + 9, cy: CY + 13, r: 5.5, fill: COL.ink })],
     [CY + 46, "saccade", g => { el(key, "line", { x1: KX, y1: CY + 41, x2: KX + 13, y2: CY + 41, stroke: COL.out, "stroke-width": 3 });
                                  el(key, "polygon", { points: `${KX + 20},${CY + 41} ${KX + 12},${CY + 36} ${KX + 12},${CY + 46}`, fill: COL.out }); }]]
      .forEach(([y, s, glyph]) => { glyph(); txt(key, KT, y, s, { fill: COL.ink }); });
    const ROWS = [["fixation", COL.ink], ["ring 1", COL[1]], ["ring 2", COL[2]], ["saccade", COL.out]];
    ROWS.forEach(([s, c], r) => {
      const y = TY0 + r * ROW;
      el(key, "rect", { x: KEYW - 22, y: y + 3, width: 8, height: 8, rx: 1.5, fill: c });
      txt(key, KEYW - 28, y + 12, s, { "text-anchor": "end", fill: COL.ink });
    });
    txt(key, KEYW - 28, TY0 + 4 * ROW + 16, "time →", { "text-anchor": "end" });

    // ------------------------------------------------------------ family headers (shown with their first column)
    const famG = FAMS.map(([name, a, b]) => {
      const g = el(svg, "g", { class: "td-fade" });
      txt(g, (cx0(a) + cx0(b)) / 2, 18, name.toUpperCase(), { "text-anchor": "middle", fill: "var(--accent)",
        "font-weight": 650, "letter-spacing": "0.08em" });
      el(g, "line", { x1: cx0(a) + 12, x2: cx0(b) - 12, y1: 28, y2: 28, stroke: "var(--line2)", "stroke-width": 1 });
      return { g, a };
    });

    // ------------------------------------------------------------ one column per task
    function ringPath(Rr, bumps) {                        // ring of radius Rr bulging outwards at each bump
      const N = 180, pts = [];
      for (let k = 0; k <= N; k++) {
        const th = 2 * Math.PI * k / N;
        let r = Rr;
        bumps.forEach(([d, a]) => { let x = Math.atan2(Math.sin(th - d), Math.cos(th - d)); r += a * Math.exp(-x * x / (2 * SIG * SIG)); });
        pts.push(`${k ? "L" : "M"}${(r * Math.cos(th)).toFixed(1)} ${(-r * Math.sin(th)).toFixed(1)}`);
      }
      return pts.join("") + "Z";
    }
    const circ = Rr => `M${Rr} 0A${Rr} ${Rr} 0 1 0 ${-Rr} 0A${Rr} ${Rr} 0 1 0 ${Rr} 0Z`;

    const cols = TASKS.map((task, i) => {
      const g = el(svg, "g", { class: "td-fade td-col" });
      el(g, "rect", { x: cx0(i) + 4, y: 34, width: COLW - 8, height: H - 34, fill: "transparent" });
      txt(g, ccx(i), 58, task.name, { "text-anchor": "middle", fill: COL.ink, "font-size": 24, "font-weight": 650 });
      txt(g, ccx(i), 84, task.rule, { "text-anchor": "middle", fill: COL.ink, "font-size": 18 });
      const v = el(g, "g", { transform: `translate(${ccx(i)} ${CY})` });
      const ring = {};
      [2, 1].forEach(rn => {
        ring[rn] = {
          fill: el(v, "path", { fill: COL[rn], "fill-opacity": 0.16, "fill-rule": "evenodd", stroke: "none" }),
          ghost: el(v, "path", { fill: "none", stroke: COL.muted, "stroke-width": 1.6, "stroke-dasharray": "4 3" }),
          line: el(v, "path", { fill: "none", stroke: COL[rn], "stroke-width": 2.2 }),
        };
      });
      const fix = el(v, "circle", { r: 6, "stroke-width": 1.6 });
      const arrow = el(v, "g", {});
      const aLine = el(arrow, "line", { x1: 0, y1: 0, stroke: COL.out, "stroke-width": 3.2, "stroke-linecap": "round" });
      const aHead = el(arrow, "polygon", { fill: COL.out });
      const phase = txt(g, ccx(i), CY + 138, "", { "text-anchor": "middle" });
      const tl = el(g, "g", {});
      return { task, g, ring, fix, arrow, aLine, aHead, phase, tl, trial: -1, bars: [] };
    });

    function buildTimeline(c, i, tr) {
      c.tl.textContent = ""; c.bars = [];
      const bar = (r, a, b, col, lane, nl) => {
        const h = nl > 1 ? (BAR - 2) / 2 : BAR, y = TY0 + r * ROW + (nl > 1 ? lane * (h + 2) : 0);
        const at = { x: tx(i, a), y, height: h, rx: 1.5, fill: col };
        el(c.tl, "rect", Object.assign({}, at, { width: tx(i, b) - tx(i, a), opacity: 0.2 }));
        c.bars.push({ a, b, n: el(c.tl, "rect", Object.assign({}, at, { width: 0 })) });
      };
      bar(0, 0, tr.fixOff ?? tr.T, COL.ink, 0, 1);
      tr.stims.forEach(s => bar(s.ring, s.on, s.off ?? tr.T, COL[s.ring], s.lane || 0, s.lane === undefined ? 1 : 2));
      if (tr.resp) bar(3, tr.resp.on, tr.T, COL.out, 0, 1);
      el(c.tl, "line", { x1: tx(i, 0), x2: tx(i, TMS), y1: TY0 + 4 * ROW - 6, y2: TY0 + 4 * ROW - 6, stroke: "var(--line2)", "stroke-width": 1 });
      tr.marks.forEach(([ms, s, cue]) => {
        if (cue) el(c.tl, "line", { x1: tx(i, ms), x2: tx(i, ms), y1: TY0 - 4, y2: TY0 + 4 * ROW - 6, stroke: COL.muted,
                                    "stroke-width": 1, "stroke-dasharray": "3 3" });
        txt(c.tl, tx(i, ms), TY0 + 4 * ROW + 16, s, { "text-anchor": "middle" });
      });
      c.head = el(c.tl, "line", { y1: TY0 - 6, y2: TY0 + 4 * ROW - 6, stroke: COL.ink, "stroke-width": 1.3, opacity: 0.55 });
    }

    function draw(c, i, k, tau, live) {                   // trial k of column i at trial time tau (ms)
      const tr = c.task.trials[k];
      if (c.trial !== k) { buildTimeline(c, i, tr); c.trial = k; }
      [1, 2].forEach(rn => {
        const on = [], ghost = [];
        tr.stims.filter(s => s.ring === rn).forEach(s => {
          const d = s.dir * Math.PI / 180, off = s.off ?? Infinity;
          const a = AMP * s.s * ease((tau - s.on) / 120) * (1 - ease((tau - off) / 120));
          if (a > 0.05) on.push([d, a]);
          if (tau > off) ghost.push([d, AMP * s.s]);
        });
        c.ring[rn].line.setAttribute("d", ringPath(R[rn], on));
        c.ring[rn].fill.setAttribute("d", on.length ? ringPath(R[rn], on) + circ(R[rn]) : "");
        c.ring[rn].ghost.setAttribute("d", ghost.length ? ringPath(R[rn], ghost) : "");
      });
      const fixOn = tr.fixOff == null || tau < tr.fixOff;
      c.fix.setAttribute("fill", fixOn ? COL.ink : "var(--bg)");
      c.fix.setAttribute("stroke", fixOn ? COL.ink : COL.muted);
      const p = tr.resp ? ease((tau - tr.resp.on - 60) / 260) : 0;
      c.arrow.setAttribute("opacity", p > 0 ? 1 : 0);
      if (tr.resp) {
        const d = tr.resp.dir * Math.PI / 180, ux = Math.cos(d), uy = -Math.sin(d), L = 11 + (R[1] - 22) * p;
        c.aLine.setAttribute("x1", 11 * ux); c.aLine.setAttribute("y1", 11 * uy);
        c.aLine.setAttribute("x2", (L - 6) * ux); c.aLine.setAttribute("y2", (L - 6) * uy);
        const tip = [L * ux, L * uy], bx = (L - 12) * ux, by = (L - 12) * uy, nx = -uy * 6, ny = ux * 6;
        c.aHead.setAttribute("points", `${tip[0]},${tip[1]} ${bx + nx},${by + ny} ${bx - nx},${by - ny}`);
      }
      let ph = tr.ph[0][1];
      tr.ph.forEach(([t0, s]) => { if (tau >= t0) ph = s; });
      c.phase.textContent = ph;
      c.bars.forEach(b => b.n.setAttribute("width", Math.max(0, tx(i, Math.min(tau, b.b)) - tx(i, b.a))));
      c.head.setAttribute("x1", tx(i, tau)); c.head.setAttribute("x2", tx(i, tau));
      c.head.setAttribute("opacity", live ? 0.55 : 0);
    }

    const section = root.closest("section");
    let cur = -1, active = 0, k = 0, t0 = 0;
    cols.forEach((c, i) => c.g.addEventListener("pointerdown", ev => {
      if (cur >= i) { active = i; k = 0; t0 = performance.now(); cols.forEach((cc, j) => j !== i && drawStatic(j)); }
      ev.stopPropagation();
    }));
    const drawStatic = i => draw(cols[i], i, 0, cols[i].task.trials[0].T, false);
    (function frame(now) {
      if (!section || section.classList.contains("present")) {
        const step = section ? Math.min(section.querySelectorAll(".td-frag.visible").length, 4) : 4;
        if (step !== cur) {
          cur = step; active = step; k = 0; t0 = now;
          cols.forEach((c, i) => { c.g.style.opacity = i <= step ? 1 : 0; c.g.style.pointerEvents = i <= step ? "auto" : "none";
                                   if (i <= step) drawStatic(i); });
          famG.forEach(f => { f.g.style.opacity = f.a <= step ? 1 : 0; });
        }
        const tr = cols[active].task.trials[k];
        let e = (now - t0) * SPEED;
        if (e > tr.T + HOLD * SPEED) { k = (k + 1) % cols[active].task.trials.length; t0 = now; e = 0; }
        draw(cols[active], active, k, REDUCED ? cols[active].task.trials[k].T : Math.min(e, cols[active].task.trials[k].T), !REDUCED);
      } else cur = -1;
      requestAnimationFrame(frame);
    })(performance.now());
  }

  function init() { document.querySelectorAll(".anim-td").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
