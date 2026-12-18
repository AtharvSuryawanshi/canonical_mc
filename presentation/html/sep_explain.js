// Is a computation modular? (main-deck slide before the k50 slides): two toy networks, schematic, not data.
//   .sepx-net[data-kind=mod]  memory has its own neurons (purple); clamping them breaks only the memory tasks:
//                             separable
//   .sepx-net[data-kind=mix]  the memory neurons also carry decision (split purple / green); clamping every memory
//                             neuron breaks the memory tasks and DM 1 too: not separable
// A panel is clamped while the hidden fragment .sepx-frag beside it is visible (orange rings, bars drop, verdict) and
// unclamped when stepping back. SVG, no libraries; colours are the deck's CSS variables (key D works).
(function () {
  if (window.__sepx) return;
  window.__sepx = true;
  const NS = "http://www.w3.org/2000/svg";
  const INK = "var(--ink)", MUTED = "var(--muted)", GREY = "var(--grey)", AX = "var(--ax)", LES = "var(--les)";
  const LOSS = "var(--loss)", FRONT = "var(--front)", MEM = "var(--u-memory)", DM = "var(--u-dm)";
  const FONT = 'Cambria, "Cambria Math", Georgia, serif';
  const REDUCED = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp01 = v => Math.max(0, Math.min(1, v));
  const smooth = u => { u = clamp01(u); return u * u * (3 - 2 * u); };
  const mixC = (a, b, p) => `color-mix(in srgb, ${a} ${(100 * clamp01(p)).toFixed(1)}%, ${b})`;

  function el(parent, tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  }
  // a text line from parts [string, {attrs}] (bold / coloured words inside one line)
  function line(p, x, y, size, parts, anchor) {
    const t = el(p, "text", { x, y, "font-size": size, fill: INK, "font-family": FONT, "text-anchor": anchor || "middle" });
    parts.forEach(([s, a]) => el(t, "tspan", a || {}, s));
    return t;
  }

  const W = 560, H = 274, R = 11;
  // tasks: name, uses memory; intact accuracy and accuracy with the group clamped (schematic)
  const TASKS = [["Dly Go", 1], ["Dly Anti", 1], ["Dly DM 1", 1], ["Go", 0], ["Anti", 0], ["DM 1", 0]];
  const INTACT = [0.95, 0.92, 0.97, 0.96, 0.93, 0.94];
  // node type: m memory, d decision, o other computations, x memory + decision (one neuron carries both)
  const KIND = {
    mod: {
      title: [["Modular", { "font-weight": 700 }], [": "], ["memory", { fill: MEM, "font-weight": 700 }], [" has its own neurons"]],
      nodes: [["m", 80, 70], ["m", 138, 64], ["m", 86, 120], ["m", 142, 114],
              ["d", 250, 72], ["d", 308, 66], ["d", 256, 118], ["d", 312, 120],
              ["o", 420, 70], ["o", 478, 74], ["o", 426, 118], ["o", 482, 112]],
      edges: [[0, 1], [0, 2], [1, 3], [2, 3], [0, 3], [4, 5], [4, 6], [5, 7], [6, 7], [5, 6],
              [8, 9], [8, 10], [9, 11], [10, 11], [8, 11], [3, 6], [7, 10]],
      after: [0.3, 0.36, 0.28, 0.95, 0.92, 0.93],
      verdict: [["only the memory tasks break: "], ["separable", { fill: FRONT, "font-weight": 700 }]],
    },
    mix: {
      title: [["Mixed", { "font-weight": 700 }], [": "], ["memory", { fill: MEM, "font-weight": 700 }],
              [" neurons also carry "], ["decision", { fill: DM, "font-weight": 700 }]],
      nodes: [["x", 78, 76], ["d", 128, 120], ["o", 150, 62], ["x", 204, 102], ["o", 252, 60], ["d", 284, 120],
              ["x", 330, 74], ["o", 372, 122], ["x", 414, 66], ["d", 452, 114], ["o", 492, 66], ["x", 500, 120]],
      edges: [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [3, 5], [4, 6], [5, 6], [6, 7], [6, 8], [7, 9], [8, 9],
              [8, 10], [9, 11], [10, 11], [1, 5], [2, 4]],
      after: [0.28, 0.34, 0.24, 0.95, 0.92, 0.36],
      verdict: [["DM 1 breaks too: "], ["not separable", { fill: LOSS, "font-weight": 700 }]],
    },
  };

  function panel(root) {
    const K = KIND[root.dataset.kind];
    if (!K) return;
    const svg = el(root, "svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" });
    line(svg, W / 2, 22, 19, K.title);

    // network: synapses (decoration), neurons coloured by the computation they carry, rings on the clamped group
    const syn = el(svg, "g", { stroke: "var(--line2)", "stroke-width": 1.4 });
    K.edges.forEach(([a, b]) => el(syn, "line", { x1: K.nodes[a][1], y1: K.nodes[a][2], x2: K.nodes[b][1], y2: K.nodes[b][2] }));
    const rings = [];
    K.nodes.forEach(([t, x, y]) => {
      if (t === "x") {                                   // both computations: left half memory, right half decision
        el(svg, "path", { d: `M ${x} ${y - R} A ${R} ${R} 0 0 0 ${x} ${y + R} Z`, fill: MEM });
        el(svg, "path", { d: `M ${x} ${y - R} A ${R} ${R} 0 0 1 ${x} ${y + R} Z`, fill: DM });
      } else el(svg, "circle", { cx: x, cy: y, r: R, fill: t === "m" ? MEM : t === "d" ? DM : GREY });
      if (t === "m" || t === "x") rings.push(el(svg, "circle", { cx: x, cy: y, r: R + 6, fill: "none", stroke: LES, "stroke-width": 2.4 }));
    });

    // tasks: dashed = intact accuracy, solid = with the group clamped; memory tasks named in bold purple
    const YB = 214, HB = 56, BW = 30;
    const cx = i => 52 + i * 86 + (i >= 3 ? 26 : 0);
    const bars = TASKS.map(([name, mem], i) => {
      const x = cx(i);
      el(svg, "rect", { x: x - BW / 2, y: YB - HB * INTACT[i], width: BW, height: HB * INTACT[i], rx: 2, fill: "none",
                        stroke: AX, "stroke-dasharray": "3 2", "stroke-width": 1.2 });
      el(svg, "text", { x, y: YB + 22, "font-size": 16, "text-anchor": "middle", "font-family": FONT,
                        fill: mem ? MEM : MUTED, "font-weight": mem ? 700 : 400 }, name);
      return el(svg, "rect", { x: x - BW / 2 + 2, width: BW - 4, rx: 2 });
    });
    el(svg, "line", { x1: cx(0) - 26, x2: cx(5) + 26, y1: YB + 0.5, y2: YB + 0.5, stroke: AX });
    el(svg, "text", { x: 0, y: 0, "font-size": 16, fill: MUTED, "font-family": FONT, "text-anchor": "middle",
                      transform: `translate(14 ${YB - HB / 2}) rotate(-90)` }, "accuracy");
    const verdict = line(svg, W / 2, H - 6, 19, K.verdict);

    function render(p) {                                // p = how far the clamp has gone, 0 intact -> 1 clamped
      rings.forEach(r => { r.style.opacity = p; r.setAttribute("r", (R + 6 + 8 * (1 - p)).toFixed(2)); });
      bars.forEach((b, i) => {
        const v = INTACT[i] + (K.after[i] - INTACT[i]) * p, broken = K.after[i] < 0.6;
        b.setAttribute("y", YB - HB * v); b.setAttribute("height", HB * v);
        b.style.fill = broken ? mixC(LOSS, GREY, p) : GREY;
      });
      verdict.style.opacity = smooth((p - 0.5) / 0.5);
    }

    const section = root.closest("section"), frag = root.parentNode.querySelector(".sepx-frag");
    const DUR = 1.1;
    let on = null, t0 = 0, from = 0, cur = 0, done = true;
    (function frame(now) {
      now = (now || performance.now()) / 1000;
      if (!section || section.classList.contains("present")) {
        const v = !frag || frag.classList.contains("visible");
        if (v !== on) {                                 // entering the slide: jump to the state; a click: animate
          if (on === null || REDUCED) { cur = from = v ? 1 : 0; t0 = now - DUR; }
          else { from = cur; t0 = now; }
          on = v; done = false;
        }
        if (!done) {                                    // tween to the target; the last frame always lands on it
          const u = smooth((now - t0) / DUR);
          cur = from + ((on ? 1 : 0) - from) * u; render(cur);
          done = u >= 1;
        }
      } else on = null;
      requestAnimationFrame(frame);
    })();
    render(0);
  }

  function init() { document.querySelectorAll(".sepx-net").forEach(panel); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
