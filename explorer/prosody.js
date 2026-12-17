/* ============================================================
   ZTTS3 · Eval — prosody view, "distances" mode (six distances from the real speaker)
   Small multiples, one panel per prosody metric of the in-the-wild
   set; every metric is a distance, lower = closer to real speech.
   ×ceiling panels divide a distribution distance by the split-half
   ceiling (1 = as close as two halves of real speech); paired panels
   compare each generation with the held-out real recording of the
   same sentence (0 = the real recording).
   "all": ◆ = a system's mean over the panel's language basket (the
   languages every shown system has; see proBasket), faint dots = those
   languages. A language chip shows one dot per system. Rows keep one
   order across panels: mean rank over the panels a system appears in.
   Reads STATE.snap.rows (results_snapshot.json), task "in-the-wild",
   per-language rows only (the ITW "ALL" rows lack these metrics).
   Depends on app.js globals ($, el, svgEl, STATE, sysName, sysColor,
   condNote, setLabel, allLangsLabel, labelWidth, prosodyShowing) and the
   chart kit + R_* palette from chart_common.js (loaded first).
   ============================================================ */
"use strict";

const PRO_TASK = "in-the-wild";
const PRO_SMALL = 100;          // rows resting on fewer items are greyed
const PRO_MIN_BASKET = 3;       // a macro needs at least this many common languages
const PRO_CEIL_NOTE = "real speech (split-half ceiling)";
const PRO_PAIR_NOTE = "real speech (the real recording)";

// key, panel title, reference value, axis unit
const PRO_METRICS = [
  ["rhythm_rate_x", "rhythm pace ×ceiling", 1, "× split-half ceiling"],
  ["rhythm_x", "rhythm pauses ×ceiling", 1, "× split-half ceiling"],
  ["pitch_range_x", "pitch range ×ceiling", 1, "× split-half ceiling"],
  ["paired_dur", "duration |log2| vs the real recording", 0, "|log2| duration ratio"],
  ["paired_pause", "pause-count |Δ| vs the real recording", 0, "|Δ| pauses per utterance"],
  ["paired_range", "pitch range |log2| vs the real recording", 0, "|log2| pitch-range ratio"],
];

// lang: "ALL" (macro panels) or one ITW language
const PRO = { lang: "ALL", pin: null };

const proTipKit = makeTip("#pro-chart", "#pro-tip");
// focus dims the other systems in every panel at once
const proFocus = makeFocus("#pro-chart", { dim: "0.15" });
cmpChart("#pro-chart");
const proBind = makeBind((name) => proFocus(name || PRO.pin), proTipKit, PRO, proSummary);

function proColor(m, n) {
  return n < PRO_SMALL ? R_MID : sysColor(m);
}

// rec: {model, key, metric, value, hw, n, lang} for a single language, + {langs, lo, hi,
// loHw, hiHw} for a macro; every value is printed at the decimals of its 95% interval
function proSummary(r, col) {
  const head = `<span class="sw" style="background:${col || proColor(r.model, r.n)}"></span>` +
    `<b>${sysName(r.model)}</b> · ${r.title}<br>`;
  if (r.langs)
    return head + `<b>${fmtCI(r.value, r.hw)}</b> mean over the ${r.langs} shared languages<br>` +
      `<span class="meta">languages range ${fmtCI(r.lo, r.loHw)}–${fmtCI(r.hi, r.hiHw)} · n ${r.n.toLocaleString()} utterances` +
      `<br>${proBoardNote(r.model, r.key)}</span>`;
  return head + `${r.lang} <b>${fmtCI(r.value, r.hw)}</b><br><span class="meta">n ${r.n.toLocaleString()} utterances</span>`;
}

// The board's "all languages" number for the same system and metric, which averages every
// language of the set (and is empty when the system misses one), so the two can be told apart.
function proBoardNote(model, key) {
  const all = STATE.snap.rows.find((x) => x.model === model && x.task === PRO_TASK && x.set === "ALL");
  const m = METRIC[key], n = all && all.macro ? all.macro.of : null;
  if (!all || !m || n == null) return "";
  const v = m.get(all);
  return v == null || isNaN(v)
    ? `board “${m.label}”: no value over all ${n} languages (missing in some)`
    : `board “${m.label}”: ${m.fmt(v, all)}, over all ${n} languages`;
}

// nice 1-2-5 ticks from 0 to ≥ hi
function proTicks(hi) {
  const raw = (hi > 0 ? hi : 1) / 4;
  const e = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / e;
  const step = (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * e;
  const ticks = [];
  for (let t = 0; t < hi + step * 0.999; t += step) ticks.push(+t.toFixed(6));
  if (ticks.length < 2) ticks.push(step);
  return { ticks, step };
}

// Per-language values of one metric: {model: {lang: row}}
function proByModel(rows, key) {
  const out = {};
  rows.forEach((r) => {
    if (r[key] == null) return;
    (out[r.model] = out[r.model] || {})[r.set] = r;
  });
  return out;
}

// The "all" basket of one metric: candidates = systems with the metric in ≥1 language;
// basket = the languages every candidate has. While it has < PRO_MIN_BASKET languages and
// more than one candidate remains, drop the candidate covering the fewest languages (ties:
// alphabetically first raw name) and recompute. ok = the final basket is large enough.
function proBasket(by) {
  let cands = Object.keys(by).sort();
  const dropped = [];
  const common = () => {
    if (!cands.length) return [];
    return Object.keys(by[cands[0]]).filter((l) => cands.every((m) => by[m][l])).sort();
  };
  let basket = common();
  while (basket.length < PRO_MIN_BASKET && cands.length > 1) {
    const cnt = (m) => Object.keys(by[m]).length;
    const drop = cands.slice().sort((a, b) => cnt(a) - cnt(b) || a.localeCompare(b))[0];
    dropped.push(drop);
    cands = cands.filter((m) => m !== drop);
    basket = common();
  }
  return { cands, basket, dropped, ok: basket.length >= PRO_MIN_BASKET };
}

// One panel's model: rows to draw ({model, value, n, pts}) and what is not shown and why.
function proPanel(rows, systems, langs, [key, title, ref, unit]) {
  const by = proByModel(rows, key);
  const lang = PRO.lang;
  const p = { key, title, ref, unit, rows: [], missing: [], caption: "", empty: "", leftOut: [] };
  const absent = systems.filter((m) => !by[m]);
  if (lang !== "ALL") {
    systems.forEach((m) => {
      const r = by[m] && by[m][lang];
      if (r) p.rows.push({ model: m, key, title, lang, value: r[key], hw: hwFor(key, r), n: r.n, pts: [] });
      else if (by[m]) p.missing.push([m, `no value in ${lang}`]);
    });
    absent.forEach((m) => p.missing.push([m, "not measured"]));
    p.caption = `${lang} · one dot per system`;
    // an empty panel names the language once instead of listing every system
    if (!p.rows.length) { p.empty = `no system has this metric in ${lang}`; p.missing = []; }
    return p;
  }
  const b = proBasket(by);
  const cover = (m) => `covers ${Object.keys(by[m]).length} language${Object.keys(by[m]).length !== 1 ? "s" : ""}`;
  if (!b.ok) {
    Object.keys(by).sort().forEach((m) => p.missing.push([m, cover(m)]));
    p.empty = "too few heard pairs to compare across languages";
  } else {
    b.cands.forEach((m) => {
      const pts = b.basket.map((l) => ({ lang: l, value: by[m][l][key], hw: hwFor(key, by[m][l]), n: by[m][l].n }));
      const lo = pts.reduce((a, q) => (q.value < a.value ? q : a)), hi = pts.reduce((a, q) => (q.value > a.value ? q : a));
      p.rows.push({
        model: m, key, title, value: pts.reduce((a, q) => a + q.value, 0) / pts.length,
        hw: macroHw(pts.map((q) => q.hw)),
        n: pts.reduce((a, q) => a + q.n, 0), langs: b.basket.length,
        lo: lo.value, hi: hi.value, loHw: lo.hw, hiHw: hi.hw, pts,
      });
    });
    b.dropped.forEach((m) => p.missing.push([m, cover(m)]));
    // a basket of up to 10 languages is named in the caption
    p.caption = `macro over ${b.basket.length} shared languages${b.basket.length <= 10 ? ` (${b.basket.join(" ")})` : ""} · ◆ = mean, dots = languages`;
    p.leftOut = langs.filter((l) => !b.basket.includes(l));
    p.basket = b.basket;
  }
  absent.forEach((m) => p.missing.push([m, "not measured"]));
  return p;
}

// shared order: mean rank (1 = lowest distance) over the panels where a system has a
// value; ties by raw name
function proOrder(panels) {
  const sum = {}, cnt = {};
  panels.forEach((p) => {
    p.rows.slice().sort((a, b) => a.value - b.value || a.model.localeCompare(b.model))
      .forEach((r, i) => { sum[r.model] = (sum[r.model] || 0) + i + 1; cnt[r.model] = (cnt[r.model] || 0) + 1; });
  });
  return Object.keys(sum).sort((a, b) => sum[a] / cnt[a] - sum[b] / cnt[b] || a.localeCompare(b));
}

function proData() {
  const rows = STATE.snap.rows.filter((r) => r.task === PRO_TASK && r.set !== "ALL" && sysShown(r.model));
  const langs = [...new Set(rows.map((r) => r.set))].sort();
  const systems = [...new Set(rows.map((r) => r.model))].sort();
  return { rows, langs, systems };
}

window.renderProsody = function () {
  const d = proData();
  // the language picked last in any view (app.js adoptLang), then a stale pick
  const al = adoptLang(PRO.lang, d.langs, "ALL");
  if (al !== PRO.lang) { PRO.lang = al; PRO.pin = null; syncUrl(); }
  if (PRO.lang !== "ALL" && !d.langs.includes(PRO.lang)) { PRO.lang = "ALL"; syncUrl(); }   // stale pick
  renderProLangs(d.langs);
  $("#pro-note").textContent = `${setLabel(PRO_TASK)}. ` + (PRO.lang === "ALL"
    ? "Six distances from the real speaker, lower = closer. In each panel ◆ = one system's mean over the panel's " +
      "shared languages (those every shown system has), faint dots = those languages; the languages left out are " +
      "named under each panel. The board's “all languages” columns average every language of the set instead (and " +
      "stay empty for a system missing one), so their numbers differ from these; hover a ◆ for the board's value. " +
      "×ceiling panels: 1 = as close as two halves of the same real speech; paired panels compare each clone with " +
      `the real recording of the same sentence (0 = identical). Rows keep one order in every panel: mean rank over ` +
      `the panels a system appears in. Grey rows rest on fewer than ${PRO_SMALL} utterances.`
    : `Six distances from the real speaker in ${PRO.lang}, lower = closer: one dot per system. ×ceiling panels: ` +
      "1 = as close as two halves of the same real speech; paired panels: 0 = the real recording of the same sentence. " +
      `Rows keep one order in every panel: mean rank over the panels a system appears in. Grey rows rest on fewer ` +
      `than ${PRO_SMALL} utterances.`);
  drawProsody(d);
  renderProLegend(d);
  $("#pro-source").innerHTML =
    `<span><b>Data:</b> ZTTS3-Eval · results_snapshot.json · ${setLabel(PRO_TASK)}, per-language rows · ` +
    `×ceiling = distribution distance to the real recordings ÷ the split-half ceiling (scripts/prosody); ` +
    `paired = per-utterance generation vs held-out real recording (scripts/prosody/paired_itw.py: median |log2| ` +
    `duration on heard pairs, mean |Δ| pause count, median |log2| pitch range). Macro computed here over each panel's shared languages. ` +
    `Point estimates.</span><span class="lic">CC BY</span>`;
};

function renderProLangs(langs) {
  const box = $("#pro-langs");
  box.innerHTML = "";
  const chip = (key, label) => {
    const c = el("button", "lang-chip" + (PRO.lang === key ? " on" : ""), label);
    c.onclick = () => { PRO.lang = key; PRO.pin = null; pickLang(key); syncUrl(); window.renderProsody(); };
    box.append(c);
  };
  chip("ALL", "all languages");
  langs.forEach((l) => chip(l, l));
  revealChip(box);
}

function drawProsody(d) {
  d = d || proData();
  const chart = $("#pro-chart");
  chart.querySelectorAll(".pro-grid").forEach((n) => n.remove());
  $("#pro-tip").hidden = true;
  chart.style.overflow = "visible";

  const panels = PRO_METRICS.map((m) => proPanel(d.rows, d.systems, d.langs, m));
  const order = proOrder(panels);
  const rank = new Map(order.map((m, i) => [m, i]));
  panels.forEach((p) => p.rows.sort((a, b) => rank.get(a.model) - rank.get(b.model)));

  const grid = el("div", "pro-grid");
  const boxes = panels.map((p) => {
    const box = el("div", "pro-panel");
    box.append(el("h3", "pro-ptitle", p.title), el("div", "pro-cap", p.empty ? "" : p.caption));
    grid.append(box);
    return box;
  });
  chart.append(grid);

  // one label column width for all panels, so rows read alike side by side
  const ml = Math.max(56, labelWidth(chart, "series-lab", d.systems.map(sysName)) + 12);
  panels.forEach((p, i) => {
    const box = boxes[i];
    if (p.empty) box.append(el("div", "empty-state pro-empty", p.empty));
    else box.append(proSvg(chart, box, p, ml));
    if (p.missing.length) {
      const miss = el("p", "chart-missing");
      miss.innerHTML = "not shown: " + p.missing.map(([m, why]) => `<b>${sysName(m)}</b> (${why})`).join(", ");
      box.append(miss);
    }
    if (p.leftOut.length) {
      const why = "not every shown system has them";
      box.append(el("p", "chart-missing", p.leftOut.length > p.basket.length
        ? `left out of the mean: ${p.leftOut.length} of the ${p.leftOut.length + p.basket.length} languages (${why}); ` +
          `the mean uses ${p.basket.join(", ")}`
        : `left out of the mean (${why}): ${p.leftOut.join(", ")}`));
    }
  });
  if (PRO.pin) proFocus(PRO.pin);
}

function proSvg(chart, box, p, ml) {
  const vals = p.rows.flatMap((r) => [r.value, ...r.pts.map((q) => q.value)]);
  const { ticks, step } = proTicks(Math.max(p.ref, ...vals));
  const tmax = ticks[ticks.length - 1];
  const valW = labelWidth(chart, "axis-txt", p.rows.map((r) => fmtCI(r.value, r.hw)));
  const mr = valW + 14, mt = 24, mb = 44, rowH = 22;
  const W = Math.max(ml + mr + 140, box.clientWidth);
  const plotW = W - ml - mr;
  const y0 = mt, y1 = mt + p.rows.length * rowH, H = y1 + mb;
  const x = linMap(0, tmax, ml, ml + plotW);
  const svg = newSvg(W, H);
  const dec = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  p.rows.forEach((r, i) => rowBand(svg, i, ml, y0 + i * rowH + rowH / 2, plotW, rowH));

  const k = tickStride(x(step) - x(0), labelWidth(chart, "axis-txt", [tmax.toFixed(dec)]));
  ticks.forEach((t, i) => {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    if (i % k === 0) svg.append(stext("axis-txt", x(t), y1 + 15, t.toFixed(dec), { "text-anchor": "middle" }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, `${p.unit} — lower is better`, W));

  // the reference rule and its caption above the plot (kept inside the drawing)
  const xr = x(p.ref), note = p.ref === 1 ? PRO_CEIL_NOTE : PRO_PAIR_NOTE;
  svg.append(svgEl("line", { x1: xr, y1: y0 - 4, x2: xr, y2: y1, stroke: R_GREEN, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
  const nw = labelWidth(chart, "axis-txt", [note]);
  const right = xr + 4 + nw <= W;
  svg.append(stext("axis-txt", right ? xr + 4 : Math.max(nw, xr - 4), y0 - 9, note,
    { "text-anchor": right ? "start" : "end", fill: R_GREEN }));

  p.rows.forEach((r, i) => {
    const yi = y0 + i * rowH + rowH / 2;
    const c = proColor(r.model, r.n);
    const g = mark(svgEl("g", r.n < PRO_SMALL ? { opacity: 0.5 } : {}), r.model);

    // full-row hit band first, so the language dots on top stay individually hoverable
    const band = svgEl("rect", { x: ml, y: yi - rowH / 2, width: plotW, height: rowH, fill: "transparent" });
    proBind(band, r.model, r, c);
    g.append(band);

    let hi = r.value;
    if (r.langs) {
      g.append(svgEl("line", { x1: x(r.lo), y1: yi, x2: x(r.hi), y2: yi, stroke: R_RULE, "stroke-width": 2 }));
      r.pts.forEach((q) => {
        const dot = svgEl("circle", { cx: x(q.value), cy: yi, r: 3, fill: R_MID, opacity: 0.55 });
        proBind(dot, r.model, { model: r.model, title: p.title, lang: q.lang, value: q.value, hw: q.hw, n: q.n }, c);
        g.append(dot);
      });
      const mx = x(r.value);
      const dia = svgEl("path", { d: `M${mx} ${yi - 6} L${mx + 6} ${yi} L${mx} ${yi + 6} L${mx - 6} ${yi} Z`, fill: c, stroke: "#fafaf9", "stroke-width": 1 });
      dia.style.pointerEvents = "none";
      g.append(dia);
      hi = r.hi;
    } else {
      const dot = svgEl("circle", { cx: x(r.value), cy: yi, r: 4.5, fill: c });
      dot.style.pointerEvents = "none";
      g.append(dot);
    }
    g.append(stext("axis-txt", x(hi) + 9, yi, fmtCI(r.value, r.hw), { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT }));
    const lab = stext("series-lab", ml - 8, yi, sysName(r.model),
      { "text-anchor": "end", "dominant-baseline": "middle", fill: r.n < PRO_SMALL ? R_MUT : R_INK });
    const cn = condNote(r.model);
    if (cn) { const t = svgEl("title", {}); t.textContent = cn; lab.append(t); }
    g.append(lab);
    svg.append(g);
  });
  return svg;
}

function renderProLegend(d) {
  const keys = PRO.lang === "ALL"
    ? [{ glyph: "diamond", color: R_PRIMARY, label: "mean over the panel's shared languages" },
       { glyph: "faint", color: R_MID, label: "one language" }]
    : [{ glyph: "dot", color: R_PRIMARY, label: `the system in ${PRO.lang}` }];
  if (d.systems.some(isZyphra)) keys.push(LEGEND.zyphra);
  keys.push(LEGEND.real("real speech (split-half ceiling, or the real recording)"));
  legendKeys($("#pro-legend"), keys, d.systems);
}

bindChartResize("#pro-chart", prosodyShowing("distances"), () => !!(STATE.snap && STATE.snap.rows), () => drawProsody());

// the address: pdlang = the language (every language when absent)
urlState("prosody/distances", "pdlang", () => (PRO.lang === "ALL" ? null : PRO.lang),
  (v) => { const l = v || "ALL"; if (l !== PRO.lang) { PRO.lang = l; PRO.pin = null; } });

bindChartDrawer("#pro-chart", (sys) => {
  const lang = (PRO && PRO.lang && PRO.lang !== "ALL") ? PRO.lang : "en";
  const task = (typeof STATE !== "undefined" && STATE.task) || "clean";
  return [sys, task, lang];
});
