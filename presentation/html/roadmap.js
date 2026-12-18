// Roadmap (section index) slides and the Driscoll 2024 sketch. Pictorial line-art icons, drawn as inline SVG with
// theme variables only (style.css), so light and dark mode need no second set of files.
//   <div class="roadmap"> on a slide "## {.roadmap-slide .rm-N}": four columns of tiles, column N is current. Columns
//   before N are done, after N sit behind a veil (style.css); the veil over column N fades out when the slide is shown.
//   "## {.roadmap-slide .rm-N .rm-sub-K}" (K 1-based, several allowed): item K of column N highlighted, the column's
//   other items muted, only curves into the highlighted items in the accent.
//   Curves (EDGES) link each tile to the earlier ones it builds on; curves into column N are drawn in the accent.
//   <div class="rm-sketch" data-sketch="driscoll">: larger PCA sketch for the Driscoll et al. 2024 slide.
(function () {
  const K = "var(--caption)", MU = "var(--muted)", E = "var(--E)", I = "var(--I)", FR = "var(--front)",
        LN = "var(--line2)", MEM = "var(--u-memory)", ANTI = "var(--u-anti)", DM = "var(--u-dm)", LES = "var(--les)";
  const tint = (c, p) => `color-mix(in srgb, ${c} ${p}%, transparent)`;
  const f = n => +(+n).toFixed(2);

  // ---------------------------------------------------------------- primitives (64 x 64 icon box, stroke 2)
  const line = (x1, y1, x2, y2, c = K, w = 2, ex = "") =>
    `<line x1="${f(x1)}" y1="${f(y1)}" x2="${f(x2)}" y2="${f(y2)}" stroke="${c}" stroke-width="${w}" ${ex}/>`;
  const path = (d, c = K, w = 2, fill = "none", ex = "") =>
    `<path d="${d}" stroke="${c}" stroke-width="${w}" fill="${fill}" ${ex}/>`;
  const dot = (x, y, r, c, ex = "") => `<circle cx="${f(x)}" cy="${f(y)}" r="${r}" fill="${c}" ${ex}/>`;
  const ring = (x, y, r, c = K, w = 2, fill = "none", ex = "") =>
    `<circle cx="${f(x)}" cy="${f(y)}" r="${r}" stroke="${c}" stroke-width="${w}" fill="${fill}" ${ex}/>`;
  const tri = (x, y, s, c = E, ex = "") =>                       // E neuron: triangle, corners softened by the stroke
    `<path d="M${f(x)} ${f(y - 1.15 * s)} L${f(x + s)} ${f(y + 0.75 * s)} L${f(x - s)} ${f(y + 0.75 * s)} Z" fill="${c}" stroke="${c}" stroke-width="1.2" ${ex}/>`;
  function head(x, y, dx, dy, c = K, s = 4.6, w = 2) {         // open arrow head at (x, y), pointing along (dx, dy)
    const n = Math.hypot(dx, dy); dx /= n; dy /= n;
    const p = a => [x - s * (dx * Math.cos(a) - dy * Math.sin(a)), y - s * (dx * Math.sin(a) + dy * Math.cos(a))];
    const [x1, y1] = p(0.5), [x2, y2] = p(-0.5);
    return path(`M${f(x1)} ${f(y1)} L${f(x)} ${f(y)} L${f(x2)} ${f(y2)}`, c, w);
  }
  function bar(x, y, dx, dy, c, s = 4, w = 2.2) {              // inhibitory end: flat bar across (dx, dy)
    const n = Math.hypot(dx, dy); dx /= n; dy /= n;
    return line(x + dy * s, y - dx * s, x - dy * s, y + dx * s, c, w);
  }

  // ---------------------------------------------------------------- icons
  const ICON = {
    // Yang 2019: one recurrent network, inputs in, outputs out
    yang: () => [
      ring(33, 34, 14, K, 2, tint("var(--muted)", 10)),
      path("M27 20.5 C28 11 38 11 39 20.5", K, 1.8), head(39, 20.5, 0.15, 1, K, 4),
      dot(28, 30, 2.3, MU), dot(37.5, 29, 2.3, MU), dot(33, 36, 2.3, MU), dot(27, 40, 2.3, MU), dot(39, 40, 2.3, MU),
      line(5, 26, 19.4, 30), line(5, 34, 18.8, 34), line(5, 42, 19.4, 38),
      line(47.2, 31, 58, 27), head(58, 27, 10.8, -4), line(47.2, 37, 58, 41), head(58, 41, 10.8, 4),
    ],
    // Song 2016: an E and an I neuron, excitation one way, inhibition back
    song: () => [
      path("M21 22 Q32 9 43 23", E, 2.2), head(43, 23, 0.65, 0.76, E),
      path("M44 44 Q32 58 21 46", I, 2.2), bar(21, 46, -0.68, -0.74, I),
      tri(15, 34, 8), dot(49, 34, 7, I),
    ],
    // Fakhar & Astle 2026: two costs, a Pareto front, dominated points
    fakhar: () => [
      path("M10 8 V54 H58", K, 2),
      dot(31, 23, 2.6, MU), dot(45, 31, 2.6, MU), dot(52, 21, 2.6, MU), dot(37, 14, 2.6, MU),
      path("M16 11 Q20 47 57 49", FR, 2.4),
      dot(17.9, 21.5, 3.4, FR), dot(26.1, 36.1, 3.4, FR), dot(42.9, 45.9, 3.4, FR),
    ],
    // Driscoll 2024: trajectories of two tasks run through one shared segment
    driscoll: () => [
      line(8, 57, 22, 57, K, 1.6), line(8, 57, 8, 43, K, 1.6), line(8, 57, 17, 49, K, 1.6),
      path("M20 8 C21 20 24 28 31 30", MEM, 2.2), dot(20, 8, 2.6, MEM),
      path("M24 47 C24 38 26 32 31 30", ANTI, 2.2), dot(24, 47, 2.6, ANTI),
      path("M31 30 C35 28.2 39 28.2 43 30", K, 4.2),
      path("M43 30 C49 32 53 22 56 11", MEM, 2.2), head(56, 11, 0.3, -1, MEM, 4),
      path("M43 30 C49 32 53 40 58 45", ANTI, 2.2), head(58, 45, 0.7, 0.7, ANTI, 4),
    ],
    // our network: E/I recurrent network, tasks in, responses out
    net: () => [
      ring(32, 32, 16, K, 2, tint("var(--muted)", 10)),
      line(26, 27, 37.5, 27.5, LN, 1.4), line(26, 27, 29, 38.5, LN, 1.4), line(37.5, 27.5, 38.5, 38.5, LN, 1.4),
      line(29, 38.5, 38.5, 38.5, LN, 1.4),
      tri(26, 27, 3.8), tri(37.5, 27.5, 3.8), tri(29, 38.5, 3.8), dot(38.5, 38.5, 3.3, I),
      line(3, 32, 14, 32), head(14, 32, 1, 0), line(50, 32, 61, 32), head(61, 32, 1, 0),
    ],
    // two budgets: two costs, each under its ceiling
    budgets: () => [
      line(7, 55, 57, 55, K, 2),
      `<rect x="13" y="25" width="12" height="30" rx="1.5" fill="${tint("var(--caption)", 30)}" stroke="${K}" stroke-width="1.6"/>`,
      `<rect x="39" y="33" width="12" height="22" rx="1.5" fill="${tint("var(--caption)", 30)}" stroke="${K}" stroke-width="1.6"/>`,
      line(8, 20, 30, 20, "var(--cut)", 2.4), line(34, 28, 56, 28, "var(--cut)", 2.4),
      ...[11, 17, 23, 29].map(x => line(x, 19, x - 4, 14, "var(--cut)", 1.4)),
      ...[37, 43, 49, 55].map(x => line(x, 27, x - 4, 22, "var(--cut)", 1.4)),
    ],
    // NSGA-III: three objectives, a curved front surface
    nsga: () => [                                              // three objectives: a curved front between the axes
      line(20, 44, 60, 44, K, 1.8), line(20, 44, 20, 4, K, 1.8), line(20, 44, 5, 59, K, 1.8),
      path("M20 11 Q46 16 53 44 Q38 58 9 55 Q4 30 20 11 Z", FR, 2, tint("var(--front)", 22)),
      path("M20 11 Q30 36 31 52", FR, 1.2, "none", 'opacity="0.75"'),
      path("M7 38 Q30 32 50 31", FR, 1.2, "none", 'opacity="0.75"'),
      dot(23, 33, 2.8, FR), dot(40, 39, 2.8, FR), dot(33, 22, 2.8, FR), dot(17, 46, 2.8, FR),
    ],
    // 5 seeds per point
    seeds: () => {
      const out = [ring(32, 32, 15, LN, 1.4, "none", 'stroke-dasharray="2.5 3"'), dot(32, 32, 5.5, FR)];
      for (let k = 0; k < 5; k++) {
        const a = -Math.PI / 2 + k * 2 * Math.PI / 5;
        out.push(dot(32 + 15 * Math.cos(a), 32 + 15 * Math.sin(a), 3.2, K));
      }
      return out;
    },
    // firing rates: spike raster over a rate trace
    rates: () => {
      const xs = [8, 14, 21, 25, 28, 30.5, 33, 35.5, 38.5, 42, 48, 56];
      return [
        ...xs.map(x => line(x, 8, x, 17, K, 1.8)),
        path("M6 54 C16 54 19 29 30 28 C41 27 44 50 58 52", E, 2.4, tint("var(--E)", 14)),
        line(6, 54.5, 58, 54.5, K, 1.8),
      ];
    },
    // synapses: a sparse connectivity matrix, E columns blue, I column red, empty diagonal
    syn: () => {
      const on = { "0,1": 1, "0,4": 1, "1,3": 1, "2,0": 1, "2,4": 1, "3,2": 1, "4,1": 1, "4,3": 1, "1,0": 1 };
      const out = [];
      for (let r = 0; r < 5; r++) for (let c = 0; c < 5; c++) {
        const x = 7 + c * 10.5, y = 7 + r * 10.5, k = r + "," + c;
        out.push(on[k] ? `<rect x="${x}" y="${y}" width="8" height="8" rx="1.6" fill="${c === 4 ? I : E}"/>`
                       : `<rect x="${x + 0.6}" y="${y + 0.6}" width="6.8" height="6.8" rx="1.4" fill="none" stroke="${LN}" stroke-width="1.2"/>`);
      }
      return out;
    },
    // E vs I: a balance
    ei: () => [
      line(7, 38, 57, 38, K, 2.2),
      path("M32 39 L38 51 L26 51 Z", K, 2, tint("var(--caption)", 20)), line(20, 52, 44, 52, K, 2),
      tri(15, 31.6, 7), dot(49, 31, 6.4, I),
    ],
    // wired neurons co-fire: two connected neurons, matching activity
    cofire: () => {
      const tr = y => `M25 ${y} L29 ${y} C32 ${y} 33 ${y - 10} 36 ${y - 10} C39 ${y - 10} 39 ${y} 42 ${y} L46 ${y} C48.5 ${y} 49.5 ${y - 7} 51.5 ${y - 7} C53.5 ${y - 7} 54.5 ${y} 57 ${y} L60 ${y}`;
      return [
        line(36, 10, 36, 52, LN, 1.3, 'stroke-dasharray="2 2.5"'), line(51.5, 15, 51.5, 52, LN, 1.3, 'stroke-dasharray="2 2.5"'),
        line(12, 24.5, 12, 39), head(12, 39.5, 0, 1),
        tri(12, 17, 6), tri(12, 49, 6),
        path(tr(21), E, 2.2), path(tr(53), E, 2.2),
      ];
    },
    // motifs: a three-neuron feed-forward triangle
    motif: () => [
      line(21, 48, 42.5, 48), head(43, 48, 1, 0),
      line(17.5, 41.5, 27.6, 23.8), head(28, 23, 0.5, -0.87),
      line(36, 23, 46.6, 41.4), head(47, 42, 0.5, 0.87),
      tri(14, 47, 6), tri(50, 47, 6), tri(32, 16, 6),
    ],
    // task variance: one neuron's variance in each task
    tv: () => {
      const h = [40, 11, 29, 7, 44, 17, 25], c = ["--u-memory", "--u-dm", "--u-anti", "--u-ctx", "--u-match", "--u-rt", "--u-mod1"];
      return [...h.map((v, i) => `<rect x="${8 + i * 7}" y="${54 - v}" width="5" height="${v}" rx="1.2" fill="var(${c[i]})"/>`),
              line(5, 54.5, 59, 54.5, K, 1.8)];
    },
    // shared task profiles: connected neurons are engaged by the same tasks
    l2l: () => [
      line(14, 16, 31, 11, DM, 2.4), line(14, 16, 21, 32, DM, 2.4), line(31, 11, 21, 32, DM, 2.4),
      line(44, 33, 52, 51, MEM, 2.4), line(44, 33, 33, 50, MEM, 2.4), line(52, 51, 33, 50, MEM, 2.4),
      line(21, 32, 44, 33, LN, 1.4, 'stroke-dasharray="2.5 3"'),
      dot(14, 16, 4.6, DM), dot(31, 11, 4.6, DM), dot(21, 32, 4.6, DM),
      dot(44, 33, 4.6, MEM), dot(52, 51, 4.6, MEM), dot(33, 50, 4.6, MEM),
    ],
    // groups: neurons fall into a few clusters
    groups: () => {
      const off = [[-5, -3], [2, -5.5], [5.5, 1], [-1.5, 4.5], [0.5, -0.5], [-6, 3]];
      const cl = [[18, 19, DM], [46, 17, MEM], [32, 46, ANTI]], out = [];
      cl.forEach(([x, y, c]) => {
        out.push(`<ellipse cx="${x}" cy="${y}" rx="12" ry="10.5" fill="${tint(c, 12)}" stroke="${c}" stroke-width="1.3" stroke-dasharray="2.5 2.5"/>`);
        off.forEach(([dx, dy]) => out.push(dot(x + dx, y + dy, 2.2, c)));
      });
      return out;
    },
    // lesions and PCA: clamp a neuron, the trajectory changes
    lesion: () => [
      tri(15, 18, 8, E, 'opacity="0.4"'),
      line(7, 9, 23, 25, LES, 2.8), line(23, 9, 7, 25, LES, 2.8),
      path("M10 56 C20 56 26 40 34 36 C42 32 50 36 56 22", MEM, 2.2), dot(10, 56, 2.6, MEM), head(56, 22, 0.4, -1, MEM, 4),
      path("M34 36 C40 40 46 47 57 49", LES, 2.2, "none", 'stroke-dasharray="3 3"'),
    ],
  };
  const svgIcon = name => `<svg class="rm-ic" viewBox="0 0 64 64" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON[name]().join("")}</svg>`;

  // ---------------------------------------------------------------- roadmap
  const COLS = [
    { head: "Previous research", items: [
      ["yang", "Yang et al. 2019", "one network, 20 tasks"],
      ["song", "Song et al. 2016", "<span class='E'>E</span> and <span class='I'>I</span> neurons"],
      ["fakhar", "Fakhar & Astle 2026", "costs, Pareto front"],
      ["driscoll", "Driscoll et al. 2024", "shared dynamical motifs"]] },
    { head: "Setup", items: [
      ["net", "Our network"], ["budgets", "Two budgets"], ["nsga", "NSGA-III front"], ["seeds", "5 seeds per point"]] },
    { head: "Basic trends", items: [
      ["rates", "Firing rates"], ["syn", "Synapses"],
      ["ei", "<span class='E'>E</span> vs <span class='I'>I</span>"]] },
    { head: "Complex properties", items: [
      ["cofire", "Wired neurons co&#8209;fire"], ["motif", "Motifs"], ["tv", "Task variance"], ["l2l", "Shared task profiles"],
      ["groups", "Groups"], ["lesion", "Clamping & PCA"]] },
  ];
  const CHECK = `<svg class="rm-check" viewBox="0 0 16 16" width="16" height="16"><path d="M3 8.5 L6.5 12 L13 4.5" fill="none" stroke="var(--ink)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

  // which earlier item each later item builds on. kind: "x" next column (right edge -> left edge), "v" straight down
  // to the next tile of the same column, "r" arc on the column's right side (a = port offsets, b = bulge),
  // "lane" along the bottom of the columns (bottom edge -> bottom edge).
  const EDGES = [
    ["yang", "net"], ["song", "net"], ["fakhar", "budgets"], ["fakhar", "nsga"], ["driscoll", "lesion", "lane"],
    ["net", "rates"], ["net", "syn"], ["nsga", "seeds", "v"],
    ["rates", "cofire"], ["rates", "tv"], ["syn", "cofire"], ["syn", "motif"], ["syn", "l2l"],
    ["ei", "motif"],
    ["tv", "l2l", "r", [7, 0], 20], ["tv", "groups", "r", [-7, -7], 40], ["groups", "lesion", "r", [7, 0], 20],
  ];

  function buildRoadmap(root) {
    const sec = root.closest("section");
    const m = sec && sec.className.match(/\brm-(\d)\b/);
    const cur = m ? +m[1] : 1;
    // optional ".rm-sub-K" classes (1-based, several allowed): the current column's items K are highlighted, the rest muted
    const subs = sec ? [...sec.className.matchAll(/\brm-sub-(\d+)\b/g)].map(x => +x[1]) : [];
    let h = `<div class="rm-kicker">Outline</div><div class="rm-grid"><svg class="rm-links" aria-hidden="true"></svg><svg class="rm-links rm-links-todo" aria-hidden="true"></svg>`;
    COLS.forEach((c, i) => {
      const st = i + 1 < cur ? "done" : i + 1 === cur ? "cur" : "todo";
      h += `<div class="rm-col ${st}${c.items.length > 4 ? " dense" : ""}" style="grid-column:${i + 1}"><div class="rm-head">${c.head}</div><div class="rm-items">`;
      c.items.forEach(([ic, lab, sub], j) => {
        const hl = st === "cur" && subs.length ? (subs.includes(j + 1) ? " hl" : " dim") : "";
        h += `<div class="rm-item${hl}" data-k="${ic}" data-col="${i}">${svgIcon(ic)}<div class="rm-lab">${lab}${sub ? `<span class="rm-sub">${sub}</span>` : ""}</div></div>`;
      });
      h += `</div></div>`;
      h += `<div class="rm-seg ${st}" style="grid-column:${i + 1}"><span class="rm-line"></span>${st === "done" ? CHECK : ""}</div>`;
    });
    root.innerHTML = h + `</div>`;
    root.dataset.cur = cur;
    if (subs.length) root.classList.add("rm-has-sub");
  }

  // ---------------------------------------------------------------- dependency curves, from the tiles' layout
  // Layout offsets (offsetLeft/Top up to the grid) are in slide pixels whatever Reveal's scale or transition does.
  function box(el, grid) {
    let x = 0, y = 0, e = el;
    while (e && e !== grid) { x += e.offsetLeft; y += e.offsetTop; e = e.offsetParent; }
    return { l: x, t: y, r: x + el.offsetWidth, b: y + el.offsetHeight, cy: y + el.offsetHeight / 2 };
  }
  function arrowHead(x, y, dx, dy, s) {                         // filled head, tip at (x, y), pointing along (dx, dy)
    const L = 6.5 * s, W = 3.4 * s, px = -dy, py = dx;
    return `M${f(x)} ${f(y)} L${f(x - dx * L + px * W)} ${f(y - dy * L + py * W)} L${f(x - dx * L - px * W)} ${f(y - dy * L - py * W)} Z`;
  }
  function drawLinks(root) {
    const grid = root.querySelector(".rm-grid"), svgs = root.querySelectorAll(".rm-links"), svg = svgs[0];
    if (!grid || !svg || !grid.offsetWidth) return;              // slide not laid out (display: none)
    const W = grid.offsetWidth, H = grid.offsetHeight, cur = +root.dataset.cur - 1;
    const sig = [W, H, ...[...grid.querySelectorAll(".rm-item")].map(t => t.offsetTop + "," + t.offsetHeight)].join(";");
    if (svg.dataset.sig === sig) return;
    svg.dataset.sig = sig;
    svgs.forEach(v => { v.setAttribute("viewBox", `0 0 ${W} ${H}`); v.setAttribute("width", W); v.setAttribute("height", H); });
    const T = {}, C = {};
    const D = {};                                                // muted items (".rm-sub-K" slides): their curves stay grey
    grid.querySelectorAll(".rm-item").forEach(t => { T[t.dataset.k] = box(t, grid); C[t.dataset.k] = +t.dataset.col; D[t.dataset.k] = t.classList.contains("dim"); });
    const icx = k => T[k].l + (C[k] === 3 ? 33 : 41);           // x of the tile's icon centre (style.css paddings)
    // ports for "x" edges: spread along the tile edge, ordered by the other end's height so curves don't cross there
    const ports = {};
    EDGES.forEach((e, i) => { if (!e[2]) { (ports[e[0] + ">"] ||= []).push([T[e[1]].cy, i]); (ports[e[1] + "<"] ||= []).push([T[e[0]].cy, i]); } });
    const off = {};
    Object.entries(ports).forEach(([key, arr]) => {
      arr.sort((a, b) => a[0] - b[0]);
      const step = Math.min(10, (T[key.slice(0, -1)].b - T[key.slice(0, -1)].t) * 0.5 / Math.max(1, arr.length - 1));
      arr.forEach(([, i], j) => { off[key + i] = (j - (arr.length - 1) / 2) * step; });
    });
    const out = { lo: [], hi: [], todo: [] };
    EDGES.forEach(([a, b, kind, pa, bulge], i) => {
      const A = T[a], B = T[b], hot = C[b] === cur && !D[b], s = hot ? 1.15 : 1;
      let d, hd;
      if (!kind) {
        const x0 = A.r, y0 = A.cy + off[a + ">" + i], x1 = B.l - 0.5, y1 = B.cy + off[b + "<" + i], ex = x1 - 6 * s, k = (ex - x0) * 0.5;
        d = `M${f(x0)} ${f(y0)} C${f(x0 + k)} ${f(y0)} ${f(ex - k)} ${f(y1)} ${f(ex)} ${f(y1)}`;
        hd = arrowHead(x1, y1, 1, 0, s);
      } else if (kind === "v") {
        const x = icx(a), y0 = A.b, y1 = B.t - 0.5;
        d = `M${f(x)} ${f(y0)} L${f(x)} ${f(y1 - 6 * s)}`;
        hd = arrowHead(x, y1, 0, 1, s);
      } else if (kind === "r") {
        const x0 = A.r, y0 = A.cy + pa[0], x1 = B.r + 0.5, y1 = B.cy + pa[1], ex = x1 + 6 * s;
        d = `M${f(x0)} ${f(y0)} C${f(x0 + bulge)} ${f(y0)} ${f(ex + bulge)} ${f(y1)} ${f(ex)} ${f(y1)}`;
        hd = arrowHead(x1, y1, -1, 0, s);
      } else {                                                     // lane under the bottom tiles
        const x0 = A.r - 30, y0 = A.b, x1 = B.l + 30, y1 = B.b + 0.5, yl = Math.max(A.b, B.b) + 11, r = 9;
        d = `M${f(x0)} ${f(y0)} L${f(x0)} ${f(yl - r)} Q${f(x0)} ${f(yl)} ${f(x0 + r)} ${f(yl)} L${f(x1 - r)} ${f(yl)} Q${f(x1)} ${f(yl)} ${f(x1)} ${f(yl - r)} L${f(x1)} ${f(y1 + 6 * s)}`;
        hd = arrowHead(x1, y1, 0, -1, s);
      }
      out[C[b] > cur ? "todo" : hot ? "hi" : "lo"].push(`<path class="rm-link" d="${d}"/><path class="rm-head-ar" d="${hd}"/>`);
    });
    svg.innerHTML = `<g class="lo">${out.lo.join("")}</g><g class="hi">${out.hi.join("")}</g>`;
    svgs[1].innerHTML = `<g class="lo">${out.todo.join("")}</g>`;     // curves into veiled columns: above the veils, faded like them
  }
  const drawAll = () => document.querySelectorAll(".roadmap").forEach(drawLinks);

  // ---------------------------------------------------------------- Driscoll et al. 2024: own PCA sketch
  function driscoll() {
    const o = [], cx = 300, cy = 196, rx = 150, ry = 52;
    const P = th => [cx + rx * Math.cos(th), cy + ry * Math.sin(th)];
    // PC axes (oblique)
    const O = [80, 372];
    o.push(line(O[0], O[1], 530, O[1], K, 2), head(530, O[1], 1, 0, K, 9, 2));
    o.push(line(O[0], O[1], O[0], 26, K, 2), head(O[0], 26, 0, -1, K, 9, 2));
    o.push(line(O[0], O[1], 34, 410, K, 2), head(34, 410, -1, 0.83, K, 9, 2));
    const lab = (x, y, s, anc = "middle", c = MU, ex = "") =>
      `<text x="${x}" y="${y}" font-size="19" text-anchor="${anc}" fill="${c}" ${ex}>${s}</text>`;
    o.push(lab(530, 398, "PC1", "end"), lab(92, 32, "PC2", "start"), lab(54, 414, "PC3", "start"));
    // shared ring: back half lighter, front half darker
    o.push(`<path d="M${cx - rx} ${cy} A${rx} ${ry} 0 0 1 ${cx + rx} ${cy}" fill="none" stroke="${K}" stroke-width="5" opacity="0.35"/>`);
    o.push(`<path d="M${cx + rx} ${cy} A${rx} ${ry} 0 0 1 ${cx - rx} ${cy}" fill="none" stroke="${K}" stroke-width="5" opacity="0.7"/>`);
    // two tasks, three trials each, from their own start states onto the same ring
    const traj = (sx, sy, th, c, pull) => {
      const [ex, ey] = P(th), nx = Math.cos(th), ny = Math.sin(th);
      const d = `M${f(sx)} ${f(sy)} C${f(sx)} ${f(sy + pull)} ${f(ex + nx * 80)} ${f(ey + ny * 60)} ${f(ex)} ${f(ey)}`;
      return path(d, c, 3.2) + dot(sx, sy, 6, c) + dot(ex, ey, 5.5, c);
    };
    const A = [[124, 100, 3.25], [178, 76, 3.8], [238, 84, 4.35]].map(([x, y, t]) => traj(x, y, t, MEM, 70));
    const B = [[492, 296, 0.25], [454, 314, 0.85], [412, 320, 1.45]].map(([x, y, t]) => traj(x, y, t, ANTI, -60));
    o.push(...A, ...B);
    o.push(lab(178, 56, "Delay Go", "middle", MEM, 'font-weight="600"'));
    o.push(lab(452, 350, "Delay Anti", "middle", ANTI, 'font-weight="600"'));
    o.push(lab(cx + 60, cy - ry - 14, "shared ring", "start", K, 'font-style="italic"'));
    return `<svg class="rm-sketch-svg" viewBox="0 0 560 420" stroke-linecap="round" stroke-linejoin="round">${o.join("")}</svg>`;
  }

  function init() {
    document.querySelectorAll(".roadmap").forEach(buildRoadmap);
    document.querySelectorAll(".rm-sketch[data-sketch='driscoll']").forEach(r => { r.innerHTML = driscoll(); });
    // redraw whenever a roadmap slide may have been laid out anew: every slide change (neighbours are displayed too),
    // resize, fonts, Reveal ready; drawLinks skips hidden slides and unchanged layouts
    const hook = () => {
      if (!window.Reveal || !Reveal.on) return setTimeout(hook, 100);
      ["ready", "slidechanged", "resize", "slidetransitionend"].forEach(ev => Reveal.on(ev, () => requestAnimationFrame(drawAll)));
      if (Reveal.isReady && Reveal.isReady()) drawAll();
    };
    hook();
    window.addEventListener("resize", () => requestAnimationFrame(drawAll));
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(drawAll);
    window.addEventListener("load", drawAll);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
