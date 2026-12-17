/* ============================================================
   ZTTS3 · Eval — prosody view, "contour (MPM)" mode (MPM span dot plot)
   One row per system, SORTED best→worst by mean span, so the
   ranking is vertical position; real speech (its reference half) is a
   green row on top, never ranked. Each row: the system's per-language
   spans (faint dots) with a mean marker + range, on the shared span
   axis (0 = real speech … 1 = contour-scrambled; past 1 = further
   from real than scrambled). Clean (FLEURS-R) only. Reads
   /api/mpm_dist (build_mpm_dist.py; systems by raw results/ id).
   Depends on app.js globals ($, el, svgEl, apiGet, STATE, sysName,
   sysColor, isRealSpeech, isZyphra, condNote, setLabel, labelWidth,
   prosodyShowing) and the chart kit + R_* palette from
   chart_common.js (loaded first).
   ============================================================ */
"use strict";

const MPM_SET = "clean";   // MPM is measured on FLEURS-R only (docs/mpm_itw_limits.md)
const MPM = { data: null, pin: null };

function ensureMpm() {
  return ensureCache(MPM, "/api/mpm_dist", (d) => !!(d.langs && d.langs.length));
}

// a row's display name: real speech is scored on a random 50/50 reference split
const mpmLabel = (model) => sysName(model) + (isRealSpeech(model) ? " · reference half" : "");

window.renderMPM = async function () {
  const chart = $("#mpm-chart");
  const ok = await ensureMpm();
  if (!ok) {
    chart.querySelectorAll("svg").forEach((n) => n.remove());
    if (!chart.querySelector(".loading"))
      chart.append(el("div", "loading", "no MPM cache — run scripts/prosody/score_mpm_shuffle_floor.py + scripts/results_doc/build_mpm_dist.py"));
    $("#mpm-legend").innerHTML = ""; $("#mpm-sets").innerHTML = "";
    $("#mpm-source").innerHTML = "";
    return;
  }
  chart.querySelectorAll(".loading").forEach((n) => n.remove());
  renderMpmSets();
  updateMpmHead();
  drawMpm(MPM.data);
  $("#mpm-source").innerHTML =
    `<span><b>Data:</b> ZTTS3-Eval · mpm_dist.json · ${setLabel(MPM_SET)} · MPM (TTSDS masked prosody model) · ` +
    `span = distance from real speech, normalized per language (0 = real speech, 1 = contour-scrambled), on audio ` +
    `cut to its Silero VAD speech span. Dot = one language; ◆ = mean over the system's languages. Point estimates.</span>` +
    `<span class="lic">CC BY</span>`;
};

// dataset chips like the other views: MPM is measured on Clean only, so the other core
// set is offered disabled, saying why, rather than hidden
const MPM_NOT_ITW = "MPM is not measured on In-The-Wild (YODAS3): its real-speech and scrambled anchors " +
  "collapse on short, noisy web segments (docs/mpm_itw_limits.md)";
function renderMpmSets() {
  const box = $("#mpm-sets");
  box.innerHTML = "";
  SET_ORDER.forEach((set) => {
    const on = set === MPM_SET;
    const c = el("button", "lang-chip" + (on ? " on" : ""), setLabel(set));
    if (on) c.onclick = () => { if (coreSet() !== MPM_SET) setCoreSet(MPM_SET); };
    else { c.disabled = true; c.title = MPM_NOT_ITW; }
    box.append(c);
  });
}

function updateMpmHead() {
  $("#mpm-title").textContent = "Prosody — contour realism (MPM)";
  $("#mpm-note").textContent =
    `${setLabel(MPM_SET)} only — MPM is not measured on In-The-Wild (YODAS3). Systems ranked, top = most ` +
    `realistic pitch and energy contour. Each ◆ is a system's mean span over its languages (its value in the ` +
    `right-hand column); faint dots are the individual languages, so a wide spread = inconsistent ` +
    `across languages. 0 = real speech (green rule), 1 = fully contour-scrambled — a mean past the scrambled ` +
    `line is further from real than scrambling the prosody would be. Real speech (a random half of the ` +
    `recordings against the other half) is shown on top, not ranked. Lower is better.`;
}

// focus = the system currently shown (hovered, or the pinned one). Dims other
// rows and (via the `after` hook) reveals the focused system's per-language labels.
const _mpmFocus = makeFocus("#mpm-chart", {
  dim: "0.18",
  after: (chart, shown) => {
    chart.querySelectorAll("[data-lbl]").forEach((e) => {
      e.style.opacity = (shown && e.getAttribute("data-lbl") === shown) ? "1" : "0";
    });
  },
});
const mpmTipKit = makeTip("#mpm-chart", "#mpm-tip");
cmpChart("#mpm-chart");
// rec: a row {model, mean, lo, hi, k} or one language {model, lang, span}
function mpmSummary(r, col) {
  const head = `<span class="sw" style="background:${col}"></span><b>${mpmLabel(r.model)}</b><br>`;
  if (r.lang) return head + `${r.lang} · span <b>${r.span.toFixed(2)}</b>${r.span > 1 ? " · past scrambled" : ""}`;
  return head + `mean span <b>${r.mean.toFixed(2)}</b> over ${r.k} language${r.k !== 1 ? "s" : ""}<br>` +
    `<span class="meta">languages range ${r.lo.toFixed(2)}–${r.hi.toFixed(2)}</span>`;
}
const mpmBind = makeBind((name) => _mpmFocus(name || MPM.pin), mpmTipKit, MPM, mpmSummary);

function drawMpm(d) {
  const chart = $("#mpm-chart");
  chart.querySelectorAll("svg").forEach((n) => n.remove());
  $("#mpm-tip").hidden = true;

  // pivot: system -> its per-language spans; real speech on top, then the systems
  // best (lowest mean) first
  const bySys = {};
  d.systems.filter((s) => sysShown(s.model)).forEach((s) => (bySys[s.model] = { model: s.model, mean: s.mean, pts: [] }));
  d.langs.forEach((L) => L.systems.forEach((s) => {
    if (bySys[s.model]) bySys[s.model].pts.push({ lang: L.lang, span: s.span });
  }));
  const all = Object.values(bySys);
  all.forEach((r) => {
    const spans = r.pts.map((p) => p.span);
    r.lo = Math.min(...spans); r.hi = Math.max(...spans); r.k = spans.length;
  });
  const rows = all.filter((r) => isRealSpeech(r.model))
    .concat(all.filter((r) => !isRealSpeech(r.model)).sort((a, b) => a.mean - b.mean));
  const nLangs = d.langs.length;

  // one number per mark, in a value column right of the plot (so it reads as the row's
  // mean, never as one outlying language); fewer languages say how many in parentheses
  const valOf = (r) => r.mean.toFixed(2) + (r.k < nLangs ? ` (${r.k}/${nLangs} languages)` : "");
  const rh = 40, mt = 34, mb = 46;
  const ml = Math.max(80, labelWidth(chart, "series-lab", rows.map((r) => mpmLabel(r.model))) + 24);
  const valW = labelWidth(chart, "axis-txt", rows.map(valOf).concat(["mean"]));
  const mr = valW + 26;
  const W = chartWidth(chart, 440, ml + mr);
  const plotW = W - ml - mr;
  const H = mt + rows.length * rh + mb;
  const xmax = Math.max(1.05, d.xmax);
  // real speech's split half can land just below 0: start the axis there so its marks
  // stay clear of the label column
  const xmin = Math.min(0, ...rows.map((r) => r.lo));
  const x = linMap(xmin, xmax, ml, ml + plotW);

  // The chart is as tall as it has systems, so it must set its own height: the
  // .scope-chart rule pins any bare <svg> to 440px, which a viewBox then honours by
  // shrinking the whole drawing (text included) to fit. newSvg sets width/height
  // inline, which wins, and the container has to stop clipping the overflow.
  chart.style.overflow = "visible";
  const svg = newSvg(W, H);
  const yTop = mt, yBot = mt + rows.length * rh;
  const yOf = (i) => mt + i * rh + rh / 2;
  rows.forEach((r, i) => rowBand(svg, i, ml, yOf(i), plotW, rh));

  // "worse than scrambled" zone
  if (xmax > 1) svg.append(svgEl("rect", { x: x(1), y: yTop, width: x(xmax) - x(1), height: rows.length * rh, fill: R_GOLD, opacity: 0.07 }));

  // x grid + anchor lines (0 = real speech, 1 = scrambled)
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  if (xmax > 1.25) ticks.push(Math.round(xmax * 10) / 10);
  // narrow screens draw this chart at its minimum width, where the quarter ticks sit
  // ~10px apart: label every 2nd quarter, or only the 0 / 1 anchors (the stride rounded
  // up to a divisor of 4); the far tick past 1 is always labelled
  const k = tickStride(x(0.25) - x(0), labelWidth(chart, "axis-txt", ["0.75"]));
  const quarter = k === 1 ? 1 : k === 2 ? 2 : 4;
  ticks.forEach((t) => {
    if (t === 0)
      svg.append(svgEl("line", { x1: x(0), y1: yTop - 4, x2: x(0), y2: yBot, stroke: R_GREEN, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
    else if (t === 1)
      svg.append(svgEl("line", { x1: x(1), y1: yTop - 4, x2: x(1), y2: yBot, stroke: R_GOLD, "stroke-width": 1.4 }));
    else
      svg.append(svgEl("line", { class: "gridline", x1: x(t), y1: yTop, x2: x(t), y2: yBot }));
    if (t > 1 || Math.round(t * 4) % quarter === 0)
      svg.append(stext("axis-txt", x(t), yBot + 15, String(t), { "text-anchor": "middle", fill: t === 0 ? R_GREEN : t === 1 ? R_GOLD : R_MUT }));
  });
  // "= real speech" / "= scrambled" sit over their lines; when the lines are too close
  // for both centred labels (narrow screens) they part outward from their lines
  const realCap = "= real speech", scrCap = "= scrambled";
  const apart = x(1) - x(0) < (labelWidth(chart, "axis-txt", [realCap]) + labelWidth(chart, "axis-txt", [scrCap])) / 2 + 8;
  svg.append(stext("axis-txt", apart ? x(0) + 4 : x(0), mt - 10, realCap, { "text-anchor": apart ? "end" : "middle", fill: R_GREEN }));
  svg.append(stext("axis-txt", apart ? x(1) - 4 : x(1), mt - 10, scrCap, { "text-anchor": apart ? "start" : "middle", fill: R_GOLD }));
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, "MPM span — distance from real speech (0) to contour-scrambled (1) — lower is better", W));
  svg.append(stext("axis-txt", ml + plotW + 16, mt - 10, "mean", { "text-anchor": "start", fill: R_MUT }));

  rows.forEach((row, i) => {
    const yc = yOf(i), c = sysColor(row.model);
    const g = mark(svgEl("g", {}), row.model);

    // full-row hit band FIRST (behind the marks) so dots stay hoverable; the row
    // focuses on hover, shows its mean, and toggles the pin on click
    const band = svgEl("rect", { x: ml, y: yc - rh / 2, width: plotW, height: rh, fill: "transparent" });
    mpmBind(band, row.model, row, c);
    g.append(band);

    // range line (min→max across languages) — shows spread
    g.append(svgEl("line", { x1: x(row.lo), y1: yc, x2: x(row.hi), y2: yc, stroke: R_RULE, "stroke-width": 2 }));

    // individual language dots + their (hidden) language labels
    row.pts.forEach((p) => {
      const past = p.span > 1;
      const dot = svgEl("circle", { cx: x(p.span), cy: yc, r: 3, fill: past ? R_GOLD : R_MID, opacity: 0.55 });
      mpmBind(dot, row.model, { model: row.model, lang: p.lang, span: p.span }, c);
      g.append(dot);
      const lbl = stext("axis-txt", x(p.span), yc - 8, p.lang, { "text-anchor": "middle", fill: past ? R_GOLD : R_MUT });
      lbl.setAttribute("data-lbl", row.model);
      lbl.style.opacity = "0"; lbl.style.pointerEvents = "none";
      g.append(lbl);
    });

    // mean marker (diamond, the system's colour) + value
    const mx = x(row.mean);
    const dia = svgEl("path", { d: `M${mx} ${yc - 6} L${mx + 6} ${yc} L${mx} ${yc + 6} L${mx - 6} ${yc} Z`, fill: c, stroke: "#fafaf9", "stroke-width": 1 });
    dia.style.pointerEvents = "none";
    g.append(dia);
    // the mean's value in the right-hand column, the same place on every row
    g.append(stext("axis-txt", ml + plotW + 16, yc, valOf(row), { "text-anchor": "start", "dominant-baseline": "middle", fill: row.mean > 1 ? R_GOLD : R_INK }));

    // system name (rank = row position)
    const lab = stext("series-lab", ml - 12, yc, mpmLabel(row.model), { "text-anchor": "end", "dominant-baseline": "middle", fill: R_INK });
    const cn = condNote(row.model);
    if (cn) { const t = svgEl("title", {}); t.textContent = cn; lab.append(t); }
    g.append(lab);
    svg.append(g);
  });

  chart.append(svg);
  const keys = [
    { glyph: "diamond", color: R_PRIMARY, label: "mean over the languages" },
    { glyph: "faint", color: R_MID, label: "one language" },
  ];
  if (rows.some((r) => isRealSpeech(r.model))) keys.push({ glyph: "diamond", color: R_GREEN, label: "real speech · reference half (not ranked)" });
  if (rows.some((r) => isZyphra(r.model))) keys.push(LEGEND.zyphra);
  keys.push(LEGEND.real("real speech (0)"));
  keys.push({ draw: (s) => {
    s.append(svgEl("rect", { x: 13, y: 0, width: 12, height: 12, fill: R_GOLD, opacity: 0.12 }));
    s.append(svgEl("line", { x1: 13, y1: 0, x2: 13, y2: 12, stroke: R_GOLD, "stroke-width": 1.4 }));
  }, label: "contour-scrambled (1); shaded = further from real than scrambled" });
  legendKeys($("#mpm-legend"), keys, rows.map((r) => r.model));
  if (MPM.pin) _mpmFocus(MPM.pin);
}

// redraw on resize while the prosody view shows its contour mode (the row layout is
// computed against the container width, so a stale draw is a stretched draw)
bindChartResize("#mpm-chart", prosodyShowing("mpm"), () => !!MPM.data, () => drawMpm(MPM.data));

bindChartDrawer("#mpm-chart", (sys) => {
  const set = (MPM && MPM.set) || "clean";
  return [sys, set, "en"];
});
