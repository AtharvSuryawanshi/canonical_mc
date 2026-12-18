// Connectivity motif glyphs (slide "Connectivity motifs: 2 and 3 neurons"), drawn as inline SVG with theme variables
// only (style.css), so light and dark mode need no second set of files. Same geometry and style as the matplotlib
// assets/motif_*.svg: 72 x 63 box, nodes r = 7.65 at bottom-left L, bottom-right R and top T; E synapses end in a
// filled arrow head, I synapses in a bar; a synapse takes its sender's colour; reciprocal pairs are two arcs.
//   <div class="mglyph" data-m="ee_recip"></div>   one motif of M below; data-nolab: no letters in the nodes.
// The E-triad glyphs are the MAN classes of the directed triad census (results/scripts/compute/triads_dense.py); each is one
// representative orientation (checked with networkx.triadic_census).
(function () {
  const COL = { E: "var(--E)", I: "var(--I)" }, LAB = "var(--bg)";
  const R = 7.65, GS = 1.8, GT = 3.0, HL = 5.2, HW = 3.38, BAR = 4.16, SW = 1.3;
  const P = { L: [13.5, 48.6], R: [58.5, 48.6], T: [36, 11.7] };
  const f = n => +n.toFixed(2);

  // n: node -> [type, label]; e: [pre, post, bend]; bend 0 = straight, else the arc bows to the right of travel
  const EEE = { L: ["E", "E1"], R: ["E", "E2"], T: ["E", "E3"] };
  const rec = (a, b, k = 9) => [[a, b, k], [b, a, k]];
  const M = {
    ee_recip: { n: { L: ["E", "E1"], R: ["E", "E2"] }, e: rec("L", "R", 13.5) },
    ii_recip: { n: { L: ["I", "I1"], R: ["I", "I2"] }, e: rec("L", "R", 13.5) },
    ei_recip: { n: { L: ["E", "E"], R: ["I", "I"] }, e: rec("L", "R", 13.5) },
    lateral:  { n: { L: ["E", "E1"], R: ["E", "E2"], T: ["I", "I"] }, e: [["L", "T", 0], ["T", "R", 0]] },
    ffi:      { n: { L: ["E", "E1"], R: ["E", "E2"], T: ["I", "I"] }, e: [["L", "R", 0], ["L", "T", 0], ["T", "R", 0]] },
    disinh:   { n: { L: ["I", "I1"], R: ["E", "E"], T: ["I", "I2"] }, e: [["L", "T", 0], ["T", "R", 0]] },
    loop_inh: { n: { L: ["E", "E1"], R: ["E", "E2"], T: ["I", "I"] }, e: [["L", "R", 0], ["R", "T", 0], ["T", "L", 0]] },
    shared_inh: { n: { L: ["E", "E1"], R: ["E", "E2"], T: ["I", "I"] }, e: [["T", "L", 0], ["T", "R", 0]] },
    // single synapses, sender left (slide "Shared task profiles across the front")
    syn_EE: { n: { L: ["E", "E"], R: ["E", "E"] }, e: [["L", "R", 0]] },
    syn_EI: { n: { L: ["E", "E"], R: ["I", "I"] }, e: [["L", "R", 0]] },
    syn_IE: { n: { L: ["I", "I"], R: ["E", "E"] }, e: [["L", "R", 0]] },
    syn_II: { n: { L: ["I", "I"], R: ["I", "I"] }, e: [["L", "R", 0]] },
    // E triads, by number of synapses (3, 4, 5, 6)
    "030T": { n: EEE, e: [["L", "T", 0], ["T", "R", 0], ["L", "R", 0]] },             // feedforward triangle
    "030C": { n: EEE, e: [["L", "R", 0], ["R", "T", 0], ["T", "L", 0]] },             // cycle
    "111D": { n: EEE, e: [...rec("L", "T"), ["R", "T", 0]] },                         // edge into a reciprocal pair
    "111U": { n: EEE, e: [...rec("L", "T"), ["T", "R", 0]] },                         // edge out of a reciprocal pair
    "201":  { n: EEE, e: [...rec("L", "T"), ...rec("T", "R")] },                      // two reciprocal pairs, open
    "120D": { n: EEE, e: [...rec("L", "R"), ["T", "L", 0], ["T", "R", 0]] },          // T drives both of a pair
    "120U": { n: EEE, e: [...rec("L", "R"), ["L", "T", 0], ["R", "T", 0]] },          // both of a pair drive T
    "120C": { n: EEE, e: [...rec("L", "R"), ["L", "T", 0], ["T", "R", 0]] },          // a pair plus a path through T
    "210":  { n: EEE, e: [...rec("L", "R"), ...rec("L", "T"), ["T", "R", 0]] },       // 5 of 6
    "300":  { n: EEE, e: [...rec("L", "R"), ...rec("L", "T"), ...rec("T", "R")] },    // all 6
  };

  const unit = (x, y) => { const n = Math.hypot(x, y); return [x / n, y / n]; };
  function edge([a, b, k], type) {
    const [ax, ay] = P[a], [bx, by] = P[b], c = COL[type];
    const [dx, dy] = unit(bx - ax, by - ay);
    const cx = (ax + bx) / 2 - dy * k, cy = (ay + by) / 2 + dx * k;          // right of travel (screen y down)
    const [sx, sy] = unit(cx - ax, cy - ay), [ex, ey] = unit(cx - bx, cy - by);
    const x0 = ax + sx * (R + GS), y0 = ay + sy * (R + GS);
    const gap = type === "E" ? GT : GS, x1 = bx + ex * (R + gap), y1 = by + ey * (R + gap);
    let s = `<path d="M${f(x0)} ${f(y0)} Q${f(cx)} ${f(cy)} ${f(x1)} ${f(y1)}" fill="none" stroke="${c}" ` +
            `stroke-width="${SW}" stroke-linecap="round"/>`;
    const [ux, uy] = [-ex, -ey];                                              // direction of arrival
    if (type === "E") {
      const bx0 = x1 - ux * HL, by0 = y1 - uy * HL;
      s += `<path d="M${f(bx0 - uy * HW)} ${f(by0 + ux * HW)} L${f(x1)} ${f(y1)} L${f(bx0 + uy * HW)} ${f(by0 - ux * HW)} Z" ` +
           `fill="${c}" stroke="${c}" stroke-width="${SW}" stroke-linejoin="round"/>`;
    } else {
      s += `<path d="M${f(x1 - uy * BAR)} ${f(y1 + ux * BAR)} L${f(x1 + uy * BAR)} ${f(y1 - ux * BAR)}" stroke="${c}" ` +
           `stroke-width="${SW}" stroke-linecap="round"/>`;
    }
    return s;
  }

  function svg(name, lab) {
    const m = M[name];
    if (!m) return "";
    // 2-neuron motifs: crop to the bottom strip (y 30-63), same scale as the 3-neuron ones (height var(--gh) = 63 units)
    const two = !("T" in m.n), vb = two ? "0 30 72 33" : "0 0 72 63", h = two ? "calc(var(--gh) * 33 / 63)" : "var(--gh)";
    let s = `<svg viewBox="${vb}" style="height:${h}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${name}">`;
    for (const e of m.e) s += edge(e, m.n[e[0]][0]);
    for (const [k, [type, text]] of Object.entries(m.n)) {
      const [x, y] = P[k];
      s += `<circle cx="${x}" cy="${y}" r="${R}" fill="${COL[type]}"/>`;
      if (lab) s += `<text x="${x}" y="${y}" dy="0.36em" text-anchor="middle" font-size="7.5" ` +
                    `font-family="DejaVu Sans, Verdana, Arial, sans-serif" fill="${LAB}">${text}</text>`;
    }
    return s + "</svg>";
  }

  function init() {
    document.querySelectorAll(".mglyph[data-m]").forEach(el => {
      el.innerHTML = svg(el.dataset.m, !el.hasAttribute("data-nolab"));
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
