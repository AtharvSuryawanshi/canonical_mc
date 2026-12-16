// The optimised lesion behind k50 (slide "Finding the smallest group: an optimised lesion"), as static sketches:
//   .k50x-gates                 one keep-gate per active neuron, the network frozen; a few gates closed = clamped
//   .k50x-ico[data-ico=break]   bars of the tasks that use the computation drop (orange)
//   .k50x-ico[data-ico=spare]   bars of the other tasks stay within a band (grey)
//   .k50x-ico[data-ico=few]     gates, only two closed
//   .k50x-ico[data-ico=rank]    gates sorted by keep, the top k clamped, k = 1, 2, 3, ...
// Schematic, not data. SVG, no libraries; colours are the deck's CSS variables (key D works). The build-up is plain
// Reveal fragments on the wrapper divs of the slide.
(function () {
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

  function gates(root) {
    const svg = svgIn(root, 1000, 150);
    txt(svg, 0, 40, "one keep-gate per active neuron", { fill: INK, "font-size": 19, "font-weight": 600 });
    txt(svg, 0, 66, "the trained network is frozen;", { fill: INK, "font-size": 17 });
    txt(svg, 0, 88, "only the gates are optimised", { fill: INK, "font-size": 17 });
    const N = 18, X0 = 330, DX = 36, CL = new Set([3, 8, 9, 14]), IS_I = new Set([4, 9, 13, 17]);
    // network frame and a few synapses (decoration)
    el(svg, "rect", { x: X0 - 26, y: 6, width: (N - 1) * DX + 52, height: 108, rx: 14, fill: "none",
                      stroke: "var(--line2)", "stroke-dasharray": "5 4" });
    for (let k = 0; k < N; k++) {
      const x = X0 + k * DX;
      neuron(svg, x, 34, !IS_I.has(k), CL.has(k));
      gate(svg, x, 54, CL.has(k) ? 0.02 : 0.93 + 0.07 * ((k * 7) % 3) / 2, 48);
    }
    txt(svg, X0 - 26, 140, "keep = 1: neuron intact", { "font-size": 15, fill: INK });
    txt(svg, X0 + 230, 140, "keep = 0: clamped to its trial-mean rate", { "font-size": 15, fill: LES });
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
    rank(svg) {
      const keep = [0.02, 0.03, 0.05, 0.08, 0.2, 0.45, 0.7, 0.86, 0.93, 0.96, 0.98, 1];
      keep.forEach((v, k) => gate(svg, 24 + k * 19, 30, v, 44, 9));
      el(svg, "path", { d: "M 16 20 v -6 H 82 v 6", fill: "none", stroke: LES, "stroke-width": 1.6 });
      txt(svg, 49, 10, "top k", { "text-anchor": "middle", "font-size": 14, fill: LES, "font-weight": 600 });
      txt(svg, 24, 92, "k = 1, 2, 3, …", { "font-size": 14 });
      el(svg, "path", { d: "M 120 86 h 80 m -7 -5 l 7 5 l -7 5", fill: "none", stroke: AX, "stroke-width": 1.4 });
    },
  };

  function init() {
    document.querySelectorAll(".k50x-gates").forEach(gates);
    document.querySelectorAll(".k50x-ico").forEach(root => {
      const f = ICONS[root.dataset.ico];
      if (f) f(svgIn(root, 230, 96));
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
