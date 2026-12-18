// Title and Thank-you slides: the E/I network sketch of assets/title_net.svg (results/scripts/figures/fig_title_net.py, same
// seed, layout and edges; decoration, not data), drawn as inline SVG with theme variables so light and dark need no
// second file, and animated: when the slide is shown the neurons appear one by one and the connections fade in; then
// now and then a "spike" (a dot in the presynaptic colour, E blue / I red) runs along a connection, lights it up and
// makes its target neuron flash, and sometimes passes on from there. Runs only while its slide is shown; with
// prefers-reduced-motion there are no spikes.
//   <div class="ei-net"></div>   (size from style.css)
(function () {
  // fig_title_net.py: rng(3), 40 neurons in the unit disc, 32 E / 8 I, each projects to some of its 3 nearest
  // neighbours. P in data units (y up), E: 1 = excitatory, edges: [pre, post].
  const NET = {"P":[[-0.829,-0.526],[0.603,0.164],[-0.812,-0.134],[-0.042,-0.681],[0.469,-0.773],[-0.218,0.033],[-0.432,0.297],[0.392,-0.415],[-0.403,-0.372],[-0.057,0.547],[-0.252,-0.818],[0.321,0.863],[0.366,0.64],[0.7,-0.212],[0.742,-0.449],[0.124,-0.201],[0.226,-0.607],[-0.639,0.494],[0.929,0.247],[-0.572,0.717],[-0.573,0.09],[0.179,0.339],[0.338,0.046],[-0.961,0.055],[-0.223,-0.239],[0.093,0.843],[-0.191,0.331],[-0.334,-0.606],[0.094,0.125],[-0.731,0.25],[-0.131,0.845],[-0.625,-0.703],[0.616,0.604],[0.822,-0.002],[0.179,-0.926],[-0.476,-0.867],[0.454,-0.145],[0.492,0.367],[-0.576,-0.169],[-0.279,0.535]],
    "E":[1,1,1,1,1,1,1,1,0,0,1,1,1,1,0,1,1,0,1,1,1,1,1,1,1,1,1,0,1,0,1,0,1,1,1,1,1,1,0,1],
    "edges":[[0,31],[0,2],[1,37],[1,22],[2,38],[2,23],[2,20],[3,10],[3,16],[3,27],[4,7],[5,24],[5,26],[5,28],[6,20],[6,39],[7,16],[7,36],[7,15],[8,24],[8,27],[8,38],[9,39],[9,26],[9,30],[10,27],[10,35],[10,3],[11,25],[11,32],[12,11],[12,32],[13,33],[14,13],[14,7],[14,36],[15,22],[15,36],[16,7],[16,3],[16,4],[17,19],[17,29],[17,6],[18,33],[18,1],[18,37],[19,17],[19,39],[19,6],[20,29],[20,6],[21,28],[21,37],[21,9],[22,28],[22,1],[23,2],[23,29],[23,20],[24,5],[24,15],[25,11],[25,9],[26,39],[26,6],[26,9],[27,10],[27,8],[27,35],[28,5],[29,20],[29,23],[30,25],[30,9],[31,35],[31,0],[31,27],[32,12],[32,37],[32,11],[33,18],[34,4],[35,10],[35,27],[36,22],[36,7],[37,1],[37,12],[38,2],[38,20],[38,8],[39,9],[39,26]]};
  const NS = "http://www.w3.org/2000/svg";
  const PT = 2.24 / 302.4;                       // data units per point (4.2 in figure, axes -1.12..1.12)
  const f = n => +n.toFixed(4);
  const col = i => NET.E[i] ? "var(--E)" : "var(--I)";
  function el(p, tag, at) {
    const e = document.createElementNS(NS, tag);
    for (const k in at) e.setAttribute(k, at[k]);
    p.appendChild(e); return e;
  }
  const quad = (a, c, b, t) => [(1 - t) * (1 - t) * a[0] + 2 * t * (1 - t) * c[0] + t * t * b[0],
                                (1 - t) * (1 - t) * a[1] + 2 * t * (1 - t) * c[1] + t * t * b[1]];
  const reduced = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;

  function build(host) {
    const svg = el(host, "svg", { viewBox: "-1.12 -1.12 2.24 2.24", class: "ei-net-svg", "aria-hidden": "true" });
    const gE = el(svg, "g", {}), gS = el(svg, "g", {}), gN = el(svg, "g", {});
    const P = NET.P.map(([x, y]) => [x, -y]);     // SVG y points down
    const order = P.map((p, i) => i).sort((a, b) => P[a][0] - P[b][0]);   // neurons appear left to right
    const rank = []; order.forEach((i, k) => rank[i] = k);
    const nodes = P.map(([x, y], i) => {
      const g = el(gN, "g", { class: "ein-node", style: `--d:${(0.15 + 0.028 * rank[i]).toFixed(3)}s` });
      const s = 0.5 * Math.sqrt(NET.E[i] ? 70 : 58) * PT;
      const shape = NET.E[i]
        ? el(g, "path", { d: `M${f(x)} ${f(y - s)} L${f(x + s)} ${f(y + s)} L${f(x - s)} ${f(y + s)} Z`, fill: col(i) })
        : el(g, "circle", { cx: f(x), cy: f(y), r: f(s), fill: col(i) });
      shape.setAttribute("class", "ein-body");
      return shape;
    });
    const out = P.map(() => []);
    const edges = NET.edges.map(([i, j], k) => {
      const a = P[i], b = P[j], dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
      // matplotlib arc3, rad = 0.18 (its control point, rewritten for SVG's y-down coordinates)
      const c = [(a[0] + b[0]) / 2 - 0.18 * dy, (a[1] + b[1]) / 2 + 0.18 * dx];
      const t0 = 6 * PT / L, t1 = 1 - 7 * PT / L;                 // shrinkA / shrinkB (6, 7 pt)
      const A = quad(a, c, b, t0), B = quad(a, c, b, t1);
      const C = [(1 - t0) * (1 - t1) * a[0] + (t0 * (1 - t1) + t1 * (1 - t0)) * c[0] + t0 * t1 * b[0],
                 (1 - t0) * (1 - t1) * a[1] + (t0 * (1 - t1) + t1 * (1 - t0)) * c[1] + t0 * t1 * b[1]];
      let ux = B[0] - C[0], uy = B[1] - C[1]; const n = Math.hypot(ux, uy); ux /= n; uy /= n;
      const hl = 3 * PT, hw = 1.5 * PT, bx = B[0] - hl * ux, by = B[1] - hl * uy;   // "-|>" head, mutation_scale 7
      const g = el(gE, "g", { class: "ein-edge", style: `--d:${(0.55 + 0.012 * k).toFixed(3)}s` });
      el(g, "path", { d: `M${f(A[0])} ${f(A[1])} Q${f(C[0])} ${f(C[1])} ${f(bx)} ${f(by)}`, fill: "none",
                      stroke: col(i), "stroke-width": f(0.9 * PT), "stroke-linecap": "round" });
      el(g, "path", { d: `M${f(B[0])} ${f(B[1])} L${f(bx - hw * uy)} ${f(by + hw * ux)} L${f(bx + hw * uy)} ${f(by - hw * ux)} Z`,
                      fill: col(i) });
      const e = { i, j, A, C, B, g, L };
      out[i].push(e);
      return e;
    });

    // ------------------------------------------------------------ spikes
    const section = host.closest("section");
    let raf = 0, live = [], born = [], nextAt = 0;
    function fire(e, t0) {
      const dot = el(gS, "circle", { r: f(2.6 * PT), fill: col(e.i), class: "ein-spike", opacity: 0 });
      born.push({ e, dot, t0, dur: 650 + 1100 * e.L });
    }
    function flash(node) {
      node.classList.remove("hit"); void node.getBBox(); node.classList.add("hit");
    }
    function frame(t) {
      if (!section.classList.contains("present")) {
        raf = 0; live.concat(born).forEach(s => { s.dot.remove(); s.e.g.classList.remove("lit"); }); live = []; born = []; return;
      }
      if (t >= nextAt && live.length < 4) {
        fire(edges[Math.floor(Math.random() * edges.length)], t);
        nextAt = t + 700 + Math.random() * 900;
      }
      live = live.filter(s => {
        const u = (t - s.t0) / s.dur;
        if (u < 0) return true;
        if (!s.lit) { s.e.g.classList.add("lit"); s.lit = true; }
        if (u >= 1) {
          s.dot.remove(); s.e.g.classList.remove("lit"); flash(nodes[s.e.j]);
          const nx = out[s.e.j];
          if (nx.length && Math.random() < 0.55 && live.length < 6)        // passes on, after a short delay
            fire(nx[Math.floor(Math.random() * nx.length)], t + 120 + Math.random() * 200);
          return false;
        }
        const v = u * u * (3 - 2 * u), [x, y] = quad(s.e.A, s.e.C, s.e.B, v);
        s.dot.setAttribute("cx", f(x)); s.dot.setAttribute("cy", f(y));
        s.dot.setAttribute("opacity", f(0.95 * Math.min(1, 6 * u, 6 * (1 - u))));
        return true;
      }).concat(born);
      born = [];
      raf = requestAnimationFrame(frame);
    }
    function shown() {
      if (!section.classList.contains("present")) return;
      if (!svg.classList.contains("play")) { svg.classList.add("play"); }
      if (!raf && !reduced) { nextAt = performance.now() + 1800; raf = requestAnimationFrame(frame); }
    }
    function left() { if (!section.classList.contains("present")) svg.classList.remove("play"); }
    return { shown, left };
  }

  function init() {
    const nets = Array.from(document.querySelectorAll(".reveal .ei-net")).map(build);
    const update = () => nets.forEach(n => { n.left(); n.shown(); });
    (function hook() {
      if (!window.Reveal || !Reveal.on) return setTimeout(hook, 100);
      ["ready", "slidechanged"].forEach(ev => Reveal.on(ev, () => requestAnimationFrame(update)));
      if (Reveal.isReady && Reveal.isReady()) update();
    })();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
