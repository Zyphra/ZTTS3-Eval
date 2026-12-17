/* ============================================================
   ZTTS3 · Eval — reliability views (the tufte_* plates, live)
   Interactive SVG twins of scripts/plots/tufte_p99 / _survival_overlay /
   _survival_smallmultiples / _slopegraph, in the Zyphra theme.
   Reads /api/reliability (build_reliability.py).
   Depends on app.js globals ($, $$, el, svgEl, apiGet)
   and the chart kit + R_* palette from
   chart_common.js.  Loaded after both.
   ============================================================ */
"use strict";

const BLOWUP = 40;        // catastrophic worst-case flag (tufte default)
const SLOPE_LIMIT = 12;   // slopegraph shows the N least-reliable (tufte --limit)

// view: the viewFor(ds) result drawn last (its series map a mark's data-s name to its system)
const REL = { data: null, ds: null, lang: null, type: "p99", hidden: new Set(),
  pin: null, focusNow: null, durAxis: "duration", durMetric: "fail_pct", view: null };

// ---- interactivity (chart_common kit, parametrized for this view) -----------
const relTipKit = makeTip("#rel-chart", "#rel-tip");
// edit counts are whole numbers; a p99 or CI end interpolated between two of them reads as
// one (a count, so not printed at its interval's decimals)
const relEdits = (v) => String(Math.round(v));

function recSummary(r, col) {
  return `<span class="sw" style="background:${col || R_PRIMARY}"></span><b>${r.lab}</b><br>` +
    `p99 <b>${relEdits(r.p99)}</b> edits · 95% CI [${relEdits(r.ci[0])}, ${relEdits(r.ci[1])}]<br>` +
    `<span class="meta">worst ${r.worst} · n ${r.n.toLocaleString()}` +
    `${r.langs && r.langs.length > 1 ? " · " + r.langs.length + " langs" : ""}</span>`;
}

// focus recolours + raises the primary paths (the owid line-chart idiom)
const _relFocus = makeFocus("#rel-chart", {
  dim: "0.1",
  emph: (e, on) => {
    if (on) {
      e.style.strokeWidth = "2.8";               // keep the series colour (sysColor)
      if (e.parentNode) e.parentNode.appendChild(e);   // raise to front
    } else { e.style.strokeWidth = ""; }
  },
  after: () => syncRelAction(),
});
function setRelFocus(name) { REL.focusNow = _relFocus(name); }
// the compare set rests the other systems; marks are keyed by the series' display name
cmpChart("#rel-chart", (s) => [REL.view && REL.view.kind === "model"
  ? ((REL.view.series.find((r) => r.name === s) || {}).model) : null]);

// A pinned system of a core set's dataset: one button under the chart opens its worst
// generations (the drawer on its cell of the picked language, worst first; on every
// language, its per-language breakdown, which is worst first)
function syncRelAction() {
  const box = $("#rel-action"), v = REL.view;
  const r = v && REL.pin ? v.series.find((s) => s.name === REL.pin) : null;
  const set = v ? modelsCoreSet(v) : null;
  if (!r || !r.model || r.real || isRealSpeech(r.model) || isBaseline(r.model) || !set) {
    box.hidden = true;
    box.innerHTML = "";
    return;
  }
  const lang = REL.lang || ALL_SET;
  const b = el("button", "rel-act", lang === ALL_SET
    ? `Open ${sysName(r.model)}'s languages, worst first`
    : `Open ${sysName(r.model)}'s worst ${lang} generations`);
  b.type = "button";
  b.onclick = () => openDrawer(r.model, set, lang, false, "worst");
  box.replaceChildren(b);
  box.hidden = false;
}

const relBind = makeBind(setRelFocus, relTipKit, REL, recSummary);
const hitPath = makeHit(relBind);

// re-assert focus after a fresh draw (keeps a pinned series highlighted)
function reapplyFocus() { if (REL.pin) setRelFocus(REL.pin); }

// ---------------------------------------------------------------------------
function ensureRel() {
  return ensureCache(REL, "/api/reliability", (d) => !!(d.datasets && d.datasets.length));
}

function curDataset() {
  return REL.data.datasets.find((d) => d.key === REL.ds) || REL.data.datasets[0];
}

// The series to draw: a model dataset restricted to REL.lang (per-language
// breakdown), else the dataset's aggregate. Returns a shallow "view" of the
// dataset with series + counts recomputed, so every plate redraws unchanged.
// Every series gets its display label `lab` (sysName of the raw `model`; GT sets keep
// their language / backend label), `col` (sysColor) and `real` (real-speech floor row).
function viewFor(ds) {
  let series = ds.series;
  if (ds.kind === "model" && REL.lang && ds.bylang && ds.bylang[REL.lang])
    series = ds.bylang[REL.lang];
  // the system scope (app.js sysShown) before any range or ranking is taken
  series = series.filter((r) => ds.kind !== "model" || sysShown(r.model));
  series = series.map((r) => Object.assign({}, r, relLabel(ds, r)));
  const langs = new Set();
  let utts = 0;
  series.forEach((r) => { (r.langs || []).forEach((l) => langs.add(l)); utts += r.n; });
  return Object.assign({}, ds, {
    series, n_series: series.length, n_langs: langs.size, n_utts: utts,
  });
}

function relLabel(ds, r) {
  if (ds.kind === "gt" || !r.model) return { lab: r.name, col: r.model ? sysColor(r.model) : R_PRIMARY, real: false };
  const real = isRealSpeech(r.model);
  // condition cross: "<system> · <prompt condition>"
  const ref = ds.key === "cross" ? r.name.slice(r.name.lastIndexOf(" · ")) : "";
  return { lab: sysName(r.model) + ref, col: sysColor(r.model), real };
}

// legend for the row/panel plates: marks + Zyphra / real speech when drawn + †◇‡
function relLegend(ds, keys) {
  if (ds.kind !== "gt" && ds.series.some((r) => isZyphra(r.model))) keys.push(LEGEND.zyphra);
  if (ds.series.some((r) => r.real)) keys.push({ glyph: "dot", color: R_GREEN, label: "real speech (the ASR floor, not ranked)" });
  legendKeys($("#rel-legend"), keys, ds.kind === "gt" ? [] : ds.series.map((r) => r.model).filter(Boolean));
}

window.renderReliability = async function () {
  const chart = $("#rel-chart");
  const ok = await ensureRel();
  if (!ok) {
    chart.querySelectorAll("svg, .rel-grid, .empty-state").forEach((n) => n.remove());
    chart.style.height = "auto";
    if (!chart.querySelector(".loading"))
      chart.append(el("div", "loading", "no reliability cache on disk — run build_reliability.py"));
    $("#rel-legend").innerHTML = ""; $("#rel-datasets").innerHTML = "";
    $("#rel-source").innerHTML = "";
    return;
  }
  chart.querySelectorAll(".loading").forEach((n) => n.remove());
  // a dataset the payload lacks (or none yet): the first (the TTS systems), then the core set's
  if (!REL.data.datasets.some((x) => x.key === REL.ds)) REL.ds = REL.data.datasets[0].key;
  const follow = followCoreSet(REL.ds, REL.data.datasets, modelsCoreSet);
  if (follow !== REL.ds) { REL.ds = follow; REL.hidden = new Set(); REL.pin = null; syncUrl(); }
  const ds = curDataset();
  // the language picked last in any view (app.js adoptLang), then a stale pick
  const al = adoptLang(REL.lang, Object.keys(ds.bylang || {}), null);
  if (al !== REL.lang) { REL.lang = al; REL.pin = null; syncUrl(); }
  if (REL.lang && !(ds.bylang && ds.bylang[REL.lang])) { REL.lang = null; syncUrl(); }   // stale pick
  const view = viewFor(ds);
  REL.view = view;
  renderRelDatasets();
  renderRelLangs(ds);
  bindRelTypeSeg();
  renderRelDurControls(view);
  updateRelHead(view);
  $("#rel-missing").hidden = true;   // only the duration plate names left-out series
  drawRel(view);
  const src = $("#rel-source");
  const basket = REL.lang ? `${REL.lang} only`
    : `the ${view.n_langs} languages every ${ds.unit || "system"} in the aggregate has`;
  const basis = ds.kind === "model"
    ? `per-system re-transcribed WER on ${basket} (real-speech floor shown), exact edit distance reconstructed per utterance`
    : "real speech through the ASR (the floor), exact edit distance reconstructed per utterance";
  const method = REL.type === "duration"
    ? " · expected duration = the real recording's trimmed duration, else text length ÷ the language's reference char rate;" +
      " failure = runaway or length cap (generation_report.json), empty transcript or WER > 50%"
    : "";
  if (src) src.innerHTML =
    `<span><b>Data:</b> ZTTS3-Eval · reliability.json · ${ds.label} · ${basis}${method}</span>` +
    `<span class="lic">CC BY</span>`;
  syncRelAction();
};

function renderRelDatasets() {
  const box = $("#rel-datasets");
  box.innerHTML = "";
  REL.data.datasets.forEach((d) => {
    const c = el("button", "lang-chip" + (d.key === REL.ds ? " on" : ""), d.label);
    c.onclick = () => {
      REL.ds = d.key; REL.lang = null; REL.hidden = new Set(); REL.pin = null;
      const set = modelsCoreSet(d);   // a core set: the board and the other views follow
      if (set) setCoreSet(set);
      syncUrl();
      window.renderReliability();
    };
    box.append(c);
  });
  revealChip(box);
}

// Per-language picker — only for model datasets carrying a breakdown. "All
// languages" is the aggregate; each chip restricts every plate to one language.
function renderRelLangs(ds) {
  const box = $("#rel-langs");
  if (!box) return;
  const langs = (ds.kind === "model" && ds.langs_list) ? ds.langs_list : [];
  if (langs.length < 2) { box.hidden = true; box.innerHTML = ""; return; }
  box.hidden = false;
  box.innerHTML = "";
  const chip = (key, label) => {
    const on = (REL.lang || "all") === key;
    const c = el("button", "lang-chip" + (on ? " on" : ""), label);
    c.onclick = () => {
      REL.lang = key === "all" ? null : key; REL.pin = null;
      pickLang(key === "all" ? "ALL" : key);
      syncUrl();
      window.renderReliability();
    };
    box.append(c);
  };
  chip("all", ds.all_label || allLangsLabel(ds.n_langs));
  langs.forEach((l) => chip(l, l));
  revealChip(box);
}

let _relSegBound = false;
function bindRelTypeSeg() {
  $$("#rel-type-seg button").forEach((b) => b.classList.toggle("on", b.dataset.rel === REL.type));
  if (_relSegBound) return;
  _relSegBound = true;
  $$("#rel-type-seg button").forEach((b) => {
    b.onclick = () => {
      REL.type = b.dataset.rel;
      $$("#rel-type-seg button").forEach((x) => x.classList.toggle("on", x === b));
      syncUrl();
      window.renderReliability();
    };
  });
}

let _relDurBound = false;
function renderRelDurControls(ds) {
  // the duration options sit on the mode row, after the mode seg; shown only in that mode
  const show = REL.type === "duration";
  $("#rel-dur-axis").hidden = !show;
  $("#rel-dur-metric").hidden = !show;
  if (!show) return;
  const hasRa = ds.series.some((r) => (r.by_duration && r.by_duration.bins || []).some((b) => b.runaway_pct != null));
  $$("#rel-dur-axis button").forEach((b) => b.classList.toggle("on", b.dataset.axis === REL.durAxis));
  $$("#rel-dur-metric button").forEach((b) => {
    const dis = b.dataset.dm === "runaway_pct" && !hasRa;
    b.disabled = dis;
    if (dis && REL.durMetric === "runaway_pct") REL.durMetric = "fail_pct";
    b.classList.toggle("on", b.dataset.dm === REL.durMetric);
  });
  if (_relDurBound) return;
  _relDurBound = true;
  $$("#rel-dur-axis button").forEach((b) => {
    b.onclick = () => { REL.durAxis = b.dataset.axis; syncUrl(); window.renderReliability(); };
  });
  $$("#rel-dur-metric button").forEach((b) => {
    b.onclick = () => { REL.durMetric = b.dataset.dm; syncUrl(); window.renderReliability(); };
  });
}

// the systems a dataset view ranks (the heading counts them): every series but real speech
// and reference baselines; null when its series are not systems
function relSystemCount(ds) {
  if ((ds.unit || (ds.kind === "model" ? "system" : "series")) !== "system") return null;
  return ds.series.filter((s) => !isRealSpeech(s.model || s.name) && !isBaseline(s.model || "")).length;
}

function updateRelHead(ds) {
  const unit = ds.unit || (ds.kind === "model" ? "system" : "series");
  const nSys = relSystemCount(ds);
  const nUnits = nSys == null ? ds.n_series : nSys;
  const withReal = nSys != null && ds.series.some((s) => s.real) ? " + real speech" : "";
  const stat = `${nUnits} ${unit}${nUnits !== 1 ? "s" : ""}${withReal} · ${ds.n_langs} language${ds.n_langs !== 1 ? "s" : ""} · ${ds.n_utts.toLocaleString()} utterances · exact edit distance`;
  const H = {
    p99: ["Reliability at the 99th percentile",
      `Dot = p99 edit distance, line = bootstrap 95% CI. ${stat}. Overlapping intervals aren't distinguishable; grey rows rest on fewer than ${SMALL_N} utterances.`],
    survival: [`How reliable is each ${unit}? — the tail is the whole story`,
      `P(edits ≥ k) on log–log axes; lower curve = more reliable. Best / least-reliable / most-catastrophic highlighted — click a legend chip to drop or restore a ${unit}. ${stat}.`],
    multiples: [`How reliable is each ${unit}?`,
      `Each panel: one ${unit} (dark line; orange = Zyphra, green = real speech) against all others (faint), ordered most → least reliable. Gold dot = a catastrophic worst case (≥ ${BLOWUP} edits). ${stat}.`],
    slope: ["The ranking, column by column",
      `% of utterances with at least k edits, at ${REL.data.ks.length} thresholds. Vertical order = ranking; crossings = rank changes. The ${Math.min(SLOPE_LIMIT, nUnits)} least-reliable ${unit}s shown.`],
    duration: [`Failure and edit rate against ${REL.durAxis === "duration" ? "expected duration" : "reference length"}`,
      `One dot = a ${unit}'s rate among its utterances in one ${REL.durAxis === "duration" ? "expected-duration" : "reference-length"} bin (bins under 10 utterances left out); ` +
      `the line joins its bins; bars on highlighted lines = bootstrap 95% CI. Bins use the text's length, never the generated audio's, ` +
      `so a runaway cannot move its own bin. A flat edit rate = errors grow linearly with length; a rising curve = collapse on long inputs. ` +
      `Best / least-reliable / most-catastrophic highlighted, dashed green = real speech; ◆ = speeches through the sentence harness (a different generation regime). ${stat}.`],
  };
  // a duration plate with nothing to draw (no length breakdown) keeps only the counts
  const field = REL.durAxis === "tokens" ? "by_tokens" : "by_duration";
  const empty = REL.type === "duration" && !ds.series.some((r) => r[field] && r[field].bins && r[field].bins.length);
  const [t, n] = H[REL.type] || H.p99;
  $("#rel-title").textContent = t;
  $("#rel-note").textContent = empty ? `${stat}.` : n;
}

// pick the emphasised series (tufte auto_highlight): best p99, worst p99,
// most-catastrophic worst — among the ranked systems. Returns Map name->color.
// Real speech stays green and Zyphra orange; the emphasis colours are blue / gold /
// ink, never orange (GT datasets: every series is real speech, so only emphasis).
function autoHighlight(series, ds) {
  const m = new Map();
  const sys = ds.kind !== "gt";
  if (sys) series.forEach((r) => { if (r.real || isZyphra(r.model)) m.set(r.name, r.col); });
  const pool = series.filter((r) => !m.has(r.name));
  if (!pool.length) return m;
  const byP99lo = pool.slice().sort((a, b) => a.p99 - b.p99);
  const byP99hi = pool.slice().sort((a, b) => b.p99 - a.p99);
  const byWorst = pool.slice().sort((a, b) => b.worst - a.worst);
  const add = (rec, col) => { if (rec && !m.has(rec.name)) m.set(rec.name, col); };
  add(byP99lo[0], R_BLUE);    // most reliable
  add(byP99hi[0], R_GOLD);    // least reliable
  add(byWorst[0], R_PRIMARY); // worst blow-up
  return m;
}

// the emphasis keys shared by the line plates (survival, slopegraph, duration): only
// the colours actually drawn (`emph` = autoHighlight's map)
function emphKeys(ds, emph) {
  const used = new Set(emph.values());
  const k = [[R_BLUE, "most reliable"], [R_GOLD, "least reliable"], [R_PRIMARY, "largest worst case"]]
    .filter(([c]) => used.has(c)).map(([color, label]) => ({ glyph: "line", color, label }));
  if (ds.kind !== "gt" && used.has(R_RED)) k.push({ glyph: "line", color: R_RED, label: "Zyphra system" });
  if (ds.kind !== "gt" && used.has(R_GREEN)) k.push({ glyph: "dashed", color: R_GREEN, label: "real speech" });
  return k;
}

function clearChart() {
  const chart = $("#rel-chart");
  chart.querySelectorAll("svg, .rel-grid, .empty-state").forEach((n) => n.remove());
  $("#rel-tip").hidden = true;
  chart.style.overflow = "visible";
  return chart;
}

function drawRel(ds) {
  if (REL.type === "p99") return drawP99(ds);
  if (REL.type === "survival") return drawSurvival(ds);
  if (REL.type === "multiples") return drawMultiples(ds);
  if (REL.type === "slope") return drawSlope(ds);
  if (REL.type === "duration") return drawDuration(ds);
}

// ---------------------------------------------------------------------------
// p99 · CI  (horizontal dot + bootstrap CI, sorted by p99)
// ---------------------------------------------------------------------------
function drawP99(ds) {
  const chart = clearChart();
  // systems ranked by p99; real speech is a green-marked last row, never ranked
  const rows = ds.series.filter((r) => !r.real).sort((a, b) => a.p99 - b.p99);
  const nSys = rows.length;
  rows.push(...ds.series.filter((r) => r.real));

  // value labels after each CI: the right margin holds the widest; the label column gives way
  // (names cut with an ellipsis, full name on hover) so the plot keeps MIN_PLOT_W on a phone
  const vals = rows.map((r) => (r.n < SMALL_N ? `${relEdits(r.p99)} (n=${r.n})` : relEdits(r.p99)));
  const mr = Math.max(24, labelWidth(chart, "axis-txt", vals) + 12), mt = 14, mb = 44, rowH = 22;
  const ml = Math.max(56, Math.min(labelWidth(chart, "series-lab", rows.map((r) => r.lab)) + 16,
                                   chart.clientWidth - mr - MIN_PLOT_W));
  const sep = rows.length > nSys ? 8 : 0;
  const W = chartWidth(chart, 360, ml + mr);
  const plotW = W - ml - mr;
  const H = mt + rows.length * rowH + sep + mb;
  const rowY = (i) => mt + i * rowH + (i >= nSys ? sep : 0) + rowH / 2;

  const xmax = Math.max(1, ...rows.map((r) => r.ci[1]));
  const step = niceStep(xmax);
  const tickMax = Math.ceil(xmax / step) * step;
  const ticks = [];
  for (let t = 0; t <= tickMax; t += step) ticks.push(t);
  const x = linMap(0, tickMax, ml, ml + plotW);

  const svg = newSvg(W, H);

  // faint vertical gridlines at ticks (owid: no frame; value=0 is the baseline)
  const y0 = mt, y1 = mt + rows.length * rowH + sep;
  // label every k-th tick when the labels would collide (narrow charts)
  const every = tickStride(x(step) - x(0), labelWidth(chart, "axis-txt", ticks.map(String)));
  ticks.forEach((t, i) => {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    if (i % every === 0) svg.append(stext("axis-txt", x(t), y1 + 15, String(t), { "text-anchor": "middle" }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6,
    "p99 edit distance — 99% of utterances are within this many edits (fewer = more reliable)", W));

  if (sep) svg.append(svgEl("line", { x1: 0, y1: rowY(nSys) - rowH / 2 - sep / 2, x2: W, y2: rowY(nSys) - rowH / 2 - sep / 2, stroke: R_RULE }));
  rows.forEach((r, idx) => {
    const yi = rowY(idx);
    rowBand(svg, idx, 0, yi, W, rowH);
    const small = r.n < SMALL_N;
    const g = mark(svgEl("g", small ? { opacity: 0.5 } : {}), r.name);
    const c = small ? R_MID : r.col;
    const [lo, hi] = r.ci;
    g.append(svgEl("line", { x1: x(lo), y1: yi, x2: x(hi), y2: yi, stroke: R_MID, "stroke-width": 2 }));
    g.append(svgEl("circle", { class: "dot", cx: x(r.p99), cy: yi, r: 4.5, fill: c }));
    const lab = stext("series-lab", ml - 8, yi, ellipsize(chart, "series-lab", r.lab, ml - 16), { "text-anchor": "end", "dominant-baseline": "middle", fill: r.real ? R_GREEN : R_INK });
    if (lab.textContent !== r.lab) { const tt = svgEl("title", {}); tt.textContent = r.lab; lab.append(tt); }
    g.append(lab);
    g.append(stext("axis-txt", x(hi) + 8, yi, vals[idx],
      { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT }));
    svg.append(g);
    // full-width transparent hit band so the whole row responds
    const band = svgEl("rect", { x: ml, y: yi - rowH / 2, width: plotW, height: rowH, fill: "transparent" });
    relBind(band, r.name, r, c);
    svg.append(band);
  });

  chart.append(svg);
  relLegend(ds, [{ glyph: "ci", color: R_PRIMARY, label: "p99 · bootstrap 95% CI" },
    { glyph: "dot", color: R_MID, label: `fewer than ${SMALL_N} utterances` }]);
  reapplyFocus();
}

// ---------------------------------------------------------------------------
// survival overlay  (log-log P(edits ≥ k), bundle + highlighted)
// ---------------------------------------------------------------------------
function drawSurvival(ds) {
  const chart = clearChart();
  const visible = ds.series.filter((r) => !REL.hidden.has(r.name));
  const emph = autoHighlight(visible, ds);

  // end labels sit right of the curves' ends: the right margin holds the longest one
  const H = 470, ml = 56, mt = 16, mb = 48;
  const mr = Math.max(130, labelWidth(chart, "series-lab", visible.filter((r) => emph.has(r.name)).map((r) => r.lab)) + 34);
  const W = chartWidth(chart, 360, ml + mr);
  const plotW = W - ml - mr, plotH = H - mt - mb;
  const svg = newSvg(W, H);

  if (!visible.length) {
    svg.append(stext("axis-lab", W / 2, H / 2, "all series hidden — restore one from the legend", { "text-anchor": "middle" }));
    chart.append(svg); renderRelLegendToggle(ds, emph); return;
  }

  const xmax = Math.max(2, ...visible.map((r) => r.k[r.k.length - 1] || 1));
  let ymin = Math.min(...visible.map((r) => Math.min(...r.s)));
  if (!isFinite(ymin) || ymin <= 0) ymin = 0.01;
  const x0 = 0.9, x1 = xmax * 1.15, y0 = ymin * 0.7, y1 = 120;
  const X = logMap(x0, x1, ml, ml + plotW);
  const Y = logMap(y0, y1, mt + plotH, mt);
  const xt = [1, 3, 10, 30, 100, 300, 1000].filter((t) => t >= x0 && t <= x1);
  const yt = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100].filter((t) => t >= y0 && t <= y1);

  // faint horizontal gridlines (owid) + y labels; the top tick carries the unit
  const ytop = yt[yt.length - 1];
  yt.forEach((t) => {
    svg.append(svgEl("line", { class: "gridline", x1: ml, y1: Y(t), x2: ml + plotW, y2: Y(t) }));
    svg.append(stext("axis-txt", ml - 8, Y(t) + 3, t === ytop ? t + "%" : "" + t, { "text-anchor": "end" }));
  });
  // log ticks crowd on narrow plots: skip a label that would run into the last one drawn
  const tickW = labelWidth(chart, "axis-txt", xt.map(String));
  let lastTx = -Infinity;
  xt.forEach((t) => {
    if (X(t) - lastTx < tickW + 8) return;
    lastTx = X(t);
    svg.append(stext("axis-txt", X(t), mt + plotH + 16, "" + t, { "text-anchor": "middle" }));
  });

  const pathFor = (r) => {
    let d = "";
    for (let j = 0; j < r.k.length; j++) {
      const v = r.s[j]; if (!(v > 0)) continue;
      d += `${d ? "L" : "M"}${X(r.k[j]).toFixed(1)} ${Y(v).toFixed(1)} `;
    }
    return d;
  };
  visible.forEach((r) => {
    if (emph.has(r.name)) return;
    const d = pathFor(r); if (!d) return;
    mark(svg.appendChild(svgEl("path", { class: "trace", d, stroke: R_BUNDLE, "stroke-width": 1.1 })), r.name, true);
    hitPath(svg, d, r.name, r, R_MID);
  });

  // each highlighted curve ends in a dot at its last plotted point (P > 0 on the log axis)
  // and its name, dodged so converging tails keep their labels apart
  const ends = [];
  emph.forEach((col, name) => {
    const r = visible.find((s) => s.name === name); if (!r) return;
    const d = pathFor(r);
    const attrs = { class: "trace", d, stroke: col };
    if (r.real) attrs["stroke-dasharray"] = "5 4";
    if (d) { mark(svg.appendChild(svgEl("path", attrs)), r.name, true); hitPath(svg, d, r.name, r, col); }
    let lastJ = r.k.length - 1;
    while (lastJ >= 0 && !(r.s[lastJ] > 0)) lastJ--;
    if (lastJ < 0) return;
    const ex = X(r.k[lastJ]), ey = Y(r.s[lastJ]);
    mark(svg.appendChild(svgEl("circle", { class: "dot", cx: ex, cy: ey, r: 3.4, fill: col })), r.name);
    ends.push({ x: ex, y: ey, text: r.lab, color: col, name: r.name });
  });
  drawEndLabels(svg, ends, mt + 6, mt + plotH);

  // owid: no frame, no rotated y-title — the y unit rides the top tick and the
  // metric (P(edits ≥ k)) is named in the subtitle above the chart
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, "edit distance k (edits in one utterance)", W));

  chart.append(svg);
  renderRelLegendToggle(ds, emph);
  reapplyFocus();
}

// legend: the emphasis keys (+ †◇‡), then every series as a toggle chip; the
// swatch shows its current draw colour. A real-speech chip is drawn with the dashed
// glyph and stands in for the "real speech" emphasis key (one entry, not two).
function renderRelLegendToggle(ds, emph) {
  const box = $("#rel-legend");
  const realChip = ds.series.some((r) => r.real);
  const keys = emphKeys(ds, emph).filter((k) => !(realChip && k.glyph === "dashed" && k.color === R_GREEN));
  legendKeys(box, keys, ds.kind === "gt" ? [] : ds.series.map((r) => r.model).filter(Boolean));
  ds.series.forEach((r) => {
    const hidden = REL.hidden.has(r.name);
    const col = emph.get(r.name) || R_MID;
    const item = el("div", "leg-item" + (hidden ? " off" : ""));
    let sw;
    if (r.real && col === R_GREEN) {
      sw = svgEl("svg", { width: 26, height: 12, viewBox: "0 0 26 12", "aria-hidden": "true" });
      LEGEND_GLYPH.dashed(sw, col);
    } else {
      sw = el("span", "swatch");
      sw.style.background = col; sw.style.color = col;
    }
    item.append(sw, el("span", "", r.lab));
    item.onclick = () => {
      if (hidden) REL.hidden.delete(r.name); else REL.hidden.add(r.name);
      window.renderReliability();
    };
    if (!hidden) {                                   // hover a chip → focus its curve
      item.addEventListener("mouseenter", () => setRelFocus(r.name));
      item.addEventListener("mouseleave", () => setRelFocus(REL.pin));
    }
    box.append(item);
  });
}

// ---------------------------------------------------------------------------
// small multiples  (one log-log panel per series, shared scale)
// ---------------------------------------------------------------------------
function drawMultiples(ds) {
  const chart = clearChart();
  chart.style.height = "auto";
  // order most → least reliable by P(edits ≥ 3); slope index of k=3; real speech last (not ranked)
  const k3 = REL.data.ks.indexOf(3) >= 0 ? REL.data.ks.indexOf(3) : 1;
  const models = ds.series.filter((r) => !r.real).sort((a, b) => a.slope[k3] - b.slope[k3])
    .concat(ds.series.filter((r) => r.real));
  const lineCol = (r) => (ds.kind === "gt" ? R_PRIMARY : r.col);

  const VW = 240, VH = 196, ml = 30, mr = 8, mt = 30, mb = 24;
  const plotW = VW - ml - mr, plotH = VH - mt - mb;
  const xmax = Math.max(2, ...ds.series.map((r) => r.worst || 1));
  let ymin = Math.min(...ds.series.map((r) => Math.min(...r.s)));
  if (!isFinite(ymin) || ymin <= 0) ymin = 0.01;
  const x0 = 0.9, x1 = xmax * 1.1, y0 = ymin * 0.7, y1 = 120;
  const X = logMap(x0, x1, ml, ml + plotW);
  const Y = logMap(y0, y1, mt + plotH, mt);
  const xt = [1, 10, 100, 1000].filter((t) => t >= x0 && t <= x1);
  const yt = [0.01, 0.1, 1, 10, 100].filter((t) => t >= y0 && t <= y1);

  const pathFor = (r) => {
    let d = "";
    for (let j = 0; j < r.k.length; j++) { const v = r.s[j]; if (!(v > 0)) continue; d += `${d ? "L" : "M"}${X(r.k[j]).toFixed(1)} ${Y(v).toFixed(1)} `; }
    return d;
  };
  const bundle = ds.series.map(pathFor).filter(Boolean);

  const grid = el("div", "rel-grid");
  models.forEach((r) => {
    const svg = svgEl("svg", { viewBox: `0 0 ${VW} ${VH}`, preserveAspectRatio: "xMidYMid meet" });
    svg.style.width = "100%"; svg.style.height = "auto";
    yt.forEach((t) => {
      svg.append(svgEl("line", { class: "gridline", x1: ml, y1: Y(t), x2: ml + plotW, y2: Y(t) }));
      svg.append(stext("axis-txt", ml - 4, Y(t) + 2.5, "" + t, { "text-anchor": "end", "font-size": "7" }));
    });
    xt.forEach((t) => svg.append(stext("axis-txt", X(t), mt + plotH + 11, "" + t, { "text-anchor": "middle", "font-size": "7" })));
    bundle.forEach((d) => svg.append(svgEl("path", { class: "trace", d, stroke: R_FAINT, "stroke-width": 1 })));
    const dm = pathFor(r);
    if (dm) mark(svg.appendChild(svgEl("path", Object.assign({ class: "trace", d: dm, stroke: lineCol(r), "stroke-width": 1.9 }, r.real ? { "stroke-dasharray": "5 4" } : {}))), r.name);
    if (r.worst >= BLOWUP) {
      const lastJ = r.k.length - 1;
      mark(svg.appendChild(svgEl("circle", { cx: X(r.k[lastJ]), cy: Y(r.s[lastJ]), r: 2.6, fill: R_GOLD })), r.name);
    }
    // owid: gridlines carry the panel, no enclosing frame
    svg.append(stext("series-lab", ml - 2, 13, r.lab, { fill: r.real ? R_GREEN : R_INK, "font-size": "11" }));
    svg.append(stext("axis-txt", ml - 2, 24, `p99 ${relEdits(r.p99)} · worst ${r.worst} · n ${r.n}`,
      { "font-size": "8", fill: r.worst >= BLOWUP ? R_GOLD : R_MUT }));
    // transparent hit rect: hover focuses this panel's series across the grid +
    // lifts the panel; click drills into the survival overlay pinned to it
    const hit = svgEl("rect", { x: 0, y: 0, width: VW, height: VH, fill: "transparent" });
    hit.style.cursor = "pointer";
    hit.addEventListener("mouseenter", () => { setRelFocus(r.name); svg.style.outline = `1px solid ${R_RULE}`; });
    hit.addEventListener("mouseleave", () => { setRelFocus(REL.pin); svg.style.outline = ""; });
    hit.addEventListener("click", () => {
      REL.pin = r.name; REL.hidden.delete(r.name); REL.type = "survival";
      window.renderReliability();
    });
    svg.append(hit);
    grid.append(svg);
  });
  chart.append(grid);
  relLegend(ds, [{ glyph: "line", color: R_PRIMARY, label: `this panel's ${ds.unit || (ds.kind === "model" ? "system" : "series")}` },
    { glyph: "line", color: R_FAINT, label: "all others" },
    { glyph: "dot", color: R_GOLD, label: `worst case ≥ ${BLOWUP} edits` }]);
  reapplyFocus();
}

// ---------------------------------------------------------------------------
// slopegraph  (P(edits ≥ k) at thresholds; ranking + crossings)
// ---------------------------------------------------------------------------
function drawSlope(ds) {
  const chart = clearChart();
  const KS = REL.data.ks;
  // the N least-reliable systems by p99 (tufte --limit), then layout order by 2nd column
  let pool = ds.series.filter((r) => !r.real).sort((a, b) => b.p99 - a.p99).slice(0, SLOPE_LIMIT);
  const emph = autoHighlight(pool, ds);
  const colFor = (r) => emph.get(r.name) || R_MID;
  const orderCol = Math.min(1, KS.length - 1);
  const models = pool.slice().sort((a, b) => a.slope[orderCol] - b.slope[orderCol]);

  const H = Math.max(460, models.length * 24 + 130);
  // a survival share (% of the system's n utterances): at its binomial interval's decimals
  const fmt = (v, r) => fmtCI(v, binomHw(v, r.n));
  // values sit centred on the end columns, so names go outside their half-width
  const vh = labelWidth(chart, "axis-txt", models.flatMap((r) => r.slope.map((v) => fmt(v, r)))) / 2;
  const lw = labelWidth(chart, "series-lab", models.map((r) => r.lab)) + vh + 16;   // names both ends
  const ml = Math.max(80, lw), mr = Math.max(80, lw), mt = 60, mb = 24;
  // the column headings ("≥ 10 edits") must not run into each other
  const headW = labelWidth(chart, "axis-lab", KS.map((k) => `≥ ${k} edits`));
  const W = chartWidth(chart, 360, ml + mr, (KS.length - 1) * (headW + 12));
  const plotW = W - ml - mr, plotH = H - mt - mb;
  const svg = newSvg(W, H);

  const floor = Math.min(...models.flatMap((r) => r.slope.filter((v) => v > 0))) || 0.01;
  const Lval = (v) => log10(Math.max(v, floor * 0.5));
  let tmin = Infinity, tmax = -Infinity;
  models.forEach((r) => r.slope.forEach((v) => { const l = Lval(v); if (l < tmin) tmin = l; if (l > tmax) tmax = l; }));
  const cx = (j) => ml + (KS.length === 1 ? plotW / 2 : (j / (KS.length - 1)) * plotW);
  const Yv = linMap(tmin, tmax, mt + plotH, mt);
  // each column's nodes (and the names beside them) dodged apart in pixels, order kept
  const cols = KS.map((_, j) => dodgeLabels(models.map((r) => Yv(Lval(r.slope[j]))), 15, mt, mt + plotH));
  const cy = (j, i) => cols[j][i];

  // column headers
  KS.forEach((k, j) => svg.append(stext("axis-lab", cx(j), mt - 18, `≥ ${k} edit${k > 1 ? "s" : ""}`, { "text-anchor": "middle", fill: R_INK })));

  models.forEach((r, i) => {
    const col = colFor(r);
    const acc = emph.has(r.name);
    let d = "";
    KS.forEach((_, j) => { d += `${j ? "L" : "M"}${cx(j).toFixed(1)} ${cy(j, i).toFixed(1)} `; });
    mark(svg.appendChild(svgEl("path", { class: "trace", d, stroke: col, "stroke-width": acc ? 2 : 1, opacity: acc ? 1 : 0.85 })), r.name, true);
    // value nodes with a white halo for legibility
    KS.forEach((_, j) => {
      const s = fmt(r.slope[j], r);
      const gx = cx(j), gy = cy(j, i);
      mark(svg.appendChild(svgEl("rect", { x: gx - vh - 2, y: gy - 6.5, width: 2 * vh + 4, height: 13, fill: "#f4f4f2", opacity: 0.85 })), r.name);
      mark(svg.appendChild(stext("axis-txt", gx, gy + 3, s, { "text-anchor": "middle", fill: col })), r.name);
    });
    // series names both ends
    mark(svg.appendChild(stext("series-lab", ml - vh - 8, cy(0, i), r.lab, { "text-anchor": "end", "dominant-baseline": "middle", fill: col })), r.name);
    mark(svg.appendChild(stext("series-lab", ml + plotW + vh + 8, cy(KS.length - 1, i), r.lab, { "text-anchor": "start", "dominant-baseline": "middle", fill: col })), r.name);
    hitPath(svg, d, r.name, r, col);
  });

  chart.append(svg);
  legendKeys($("#rel-legend"), emphKeys(ds, emph).concat([{ glyph: "line", color: R_MID, label: "other systems" }]),
    ds.kind === "gt" ? [] : pool.map((r) => r.model).filter(Boolean));
  reapplyFocus();
}

// ---------------------------------------------------------------------------
// vs duration / length  (failure & edit rate conditioned on reference length)
// ---------------------------------------------------------------------------
// metric → [axis title (unit + direction), top-tick unit]; every metric is lower = better
const DUR_METRIC_LABEL = {
  fail_pct: ["failure rate (%): runaway, length cap, empty or WER > 50% — lower is better", "%"],
  runaway_pct: ["runaway generation rate (%) — lower is better", "%"],
  p_ge5: ["P(edits ≥ 5) (%) — lower is better", "%"],
  edits_per_100tok: ["edit rate (edits / 100 reference tokens) — lower is better", ""],
};

function drawDuration(ds) {
  const chart = clearChart();
  const field = REL.durAxis === "tokens" ? "by_tokens" : "by_duration";
  const mKey = REL.durMetric;
  const hasBins = (r) => r[field] && r[field].bins && r[field].bins.length;
  const visible = ds.series.filter((r) => !REL.hidden.has(r.name) && hasBins(r));
  // highlight as the survival plate does: real speech green (dashed), Zyphra orange, blue / gold / ink
  const emph = autoHighlight(visible, ds);
  // a dataset with no length breakdown at all says why instead of an empty plot; partial
  // coverage is listed under the chart
  if (!ds.series.some(hasBins)) {
    $("#rel-missing").hidden = true;
    $("#rel-legend").innerHTML = "";
    chart.append(el("div", "empty-state",
      `No length breakdown for ${ds.label}: build_reliability.py bins utterances by expected duration and ` +
      "reference length only for the system sets, the duration ladder and the per-language real-speech sets."));
    return;
  }
  const missing = ds.series.filter((r) => !hasBins(r)).map((r) => `<b>${r.lab}</b> (no length breakdown)`);
  const miss = $("#rel-missing");
  miss.hidden = !missing.length;
  miss.innerHTML = missing.length ? "not shown: " + missing.join(", ") : "";

  // end labels sit right of the lines' last bins (drawEndLabels: 10px offset + leader)
  const H = 460, ml = 56, mt = 18, mb = 54;
  const mr = Math.max(140, labelWidth(chart, "series-lab", visible.filter((r) => emph.has(r.name)).map((r) => r.lab)) + 26);
  const W = chartWidth(chart, 380, ml + mr);
  const plotW = W - ml - mr, plotH = H - mt - mb;
  const svg = newSvg(W, H);

  if (!visible.length) {
    svg.append(stext("axis-lab", W / 2, H / 2, "all series hidden — restore one from the legend", { "text-anchor": "middle" }));
    chart.append(svg);
    renderRelLegendToggle(ds, emph);
    return;
  }

  // Ordered bin list present across visible series
  const canonical = (REL.durAxis === "tokens" ? REL.data.token_bins : REL.data.duration_bins) || [];
  const seenBins = new Set();
  visible.forEach((r) => r[field].bins.forEach((b) => { if (b[mKey] != null) seenBins.add(b.bin); }));
  const bins = canonical.filter((b) => seenBins.has(b));
  visible.forEach((r) => r[field].bins.forEach((b) => { if (seenBins.has(b.bin) && !bins.includes(b.bin)) bins.push(b.bin); }));
  if (!bins.length) {
    svg.append(stext("axis-lab", W / 2, H / 2, "no populated length bins for this metric", { "text-anchor": "middle" }));
    chart.append(svg);
    renderRelLegendToggle(ds, emph);
    return;
  }

  const allVals = [];
  visible.forEach((r) => r[field].bins.forEach((b) => { if (b[mKey] != null) allVals.push(b[mKey]); }));
  const rawMax = Math.max(1, ...allVals);
  const step = niceStep(rawMax);
  const yMax = Math.ceil(rawMax / step) * step;
  const X = (i) => ml + (bins.length === 1 ? plotW / 2 : (i / (bins.length - 1)) * plotW);
  const Y = linMap(0, yMax, mt + plotH, mt);
  const [mLabel, unit] = DUR_METRIC_LABEL[mKey] || [mKey, ""];

  for (let t = 0; t <= yMax; t += step) {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: ml, y1: Y(t), x2: ml + plotW, y2: Y(t) }));
    svg.append(stext("axis-txt", ml - 8, Y(t) + 3, t === yMax ? `${t}${unit}` : String(t), { "text-anchor": "end" }));
  }
  // label every k-th bin when the labels would collide (narrow charts)
  const every = tickStride(bins.length > 1 ? X(1) - X(0) : plotW, labelWidth(chart, "axis-txt", bins));
  bins.forEach((b, i) => {
    const isH = /harness/.test(b);
    if (isH && i > 0) {
      const sx = (X(i - 1) + X(i)) / 2;
      svg.append(svgEl("line", { x1: sx, y1: mt, x2: sx, y2: mt + plotH, stroke: R_RULE, "stroke-dasharray": "4 3" }));
    }
    if (i % every === 0) svg.append(stext("axis-txt", X(i), mt + plotH + 16, b, { "text-anchor": "middle", fill: R_MUT }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 8,
    `${REL.durAxis === "tokens" ? "reference length (tokens)" : "expected speaking duration"} · ${mLabel}`, W));

  const drawOne = (r, col, isEmph) => {
    const byBin = Object.fromEntries(r[field].bins.map((b) => [b.bin, b]));
    const pts = [];
    bins.forEach((bn, i) => {
      const b = byBin[bn];
      if (b && b[mKey] != null) pts.push({ i, b, x: X(i), y: Y(b[mKey]) });
    });
    if (!pts.length) return;
    const singlePts = pts.filter((p) => !p.b.harness);
    const harnessPts = pts.filter((p) => p.b.harness);
    const segPath = (arr) => arr.map((p, j) => `${j ? "L" : "M"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
    if (singlePts.length >= 2) {
      const d = segPath(singlePts);
      const attrs = { class: "trace", d, stroke: col, "stroke-width": isEmph ? 2.2 : 1.15 };
      if (r.real) attrs["stroke-dasharray"] = "5 4";
      mark(svg.appendChild(svgEl("path", attrs)), r.name, true);
      hitPath(svg, d, r.name, r, col);
    }
    if (harnessPts.length && singlePts.length) {
      // Dashed connector to sentence-harnessed speeches (different generation regime!)
      const dH = segPath([singlePts[singlePts.length - 1], ...harnessPts]);
      mark(svg.appendChild(svgEl("path", { class: "trace", d: dH, stroke: col, "stroke-width": isEmph ? 1.5 : 1, "stroke-dasharray": "3 3" })), r.name, true);
    }
    const slopeTxt = r[field].fail_slope_per_10 != null
      ? ` · slope ${r[field].fail_slope_per_10 >= 0 ? "+" : ""}${r[field].fail_slope_per_10.toFixed(2)} pp / 10${REL.durAxis === "tokens" ? "tok" : "s"}` : "";
    const colTxt = r[field].collapse_ratio != null ? ` · long/short ${r[field].collapse_ratio.toFixed(2)}×` : "";
    pts.forEach((p) => {
      const b = p.b;
      const ci = mKey === "fail_pct" ? b.fail_ci : mKey === "edits_per_100tok" ? b.rate_ci : null;
      if (isEmph && ci) {
        mark(svg.appendChild(svgEl("line", {
          x1: p.x, y1: Y(Math.min(yMax, ci[1])), x2: p.x, y2: Y(Math.max(0, ci[0])),
          stroke: col, "stroke-opacity": 0.4, "stroke-width": 1.6,
        })), r.name);
      }
      const dot = b.harness
        ? svgEl("path", { d: `M${p.x} ${p.y - 4.5} L${p.x + 4.5} ${p.y} L${p.x} ${p.y + 4.5} L${p.x - 4.5} ${p.y} Z`, fill: col })
        : svgEl("circle", { class: "dot", cx: p.x, cy: p.y, r: isEmph ? 3.5 : 2.3, fill: col });
      mark(svg.appendChild(dot), r.name);
      const bTipRec = {
        name: r.name,
        p99: b.p99,
        ci: ci || [0, 0],
        worst: r.worst,
        n: b.n,
        _customTip: `<span class="sw" style="background:${col}"></span><b>${r.lab}</b> · ${b.bin}${b.harness ? " (sentence harness)" : ""}<br>` +
          `fail <b>${fmtCI(b.fail_pct, ciHw(b.fail_ci) ?? binomHw(b.fail_pct, b.n))}%</b>` + (b.fail_ci ? ` [${fmtIv(b.fail_ci, ciHw(b.fail_ci), ", ")}]` : "") +
          (b.runaway_pct != null ? ` · runaway <b>${fmtCI(b.runaway_pct, binomHw(b.runaway_pct, b.n))}%</b>` : "") +
          `<br>edits/100 tok <b>${fmtCI(b.edits_per_100tok, ciHw(b.rate_ci), 1)}</b> · P(≥5) <b>${fmtCI(b.p_ge5, binomHw(b.p_ge5, b.n))}%</b> · p99 <b>${relEdits(b.p99)}</b>` +
          `<br><span class="meta">n ${b.n.toLocaleString()} · mean ${b.mean_x}${REL.durAxis === "tokens" ? " tok" : " s"}${slopeTxt}${colTxt}</span>`,
      };
      dot.style.cursor = "pointer";
      dot.addEventListener("mouseenter", (ev) => { setRelFocus(r.name); relTipKit.show(bTipRec._customTip, ev); });
      dot.addEventListener("mousemove", (ev) => relTipKit.show(bTipRec._customTip, ev));
      dot.addEventListener("mouseleave", () => { setRelFocus(REL.pin); if (!REL.pin) relTipKit.hide(); });
      dot.addEventListener("click", (ev) => { ev.stopPropagation(); REL.pin = REL.pin === r.name ? null : r.name; setRelFocus(REL.pin); if (!REL.pin) relTipKit.hide(); });
    });
    if (isEmph) {
      const last = pts[pts.length - 1];
      endLabels.push({ x: last.x, y: last.y, text: r.lab, color: col, name: r.name });
    }
  };

  const endLabels = [];
  visible.forEach((r) => { if (!emph.has(r.name)) drawOne(r, R_BUNDLE, false); });
  emph.forEach((col, name) => {
    const r = visible.find((s) => s.name === name);
    if (r) drawOne(r, col, true);
  });
  drawEndLabels(svg, endLabels, mt + 6, mt + plotH - 2);

  chart.append(svg);
  renderRelLegendToggle(ds, emph);
  reapplyFocus();
}

// redraw on resize while the reliability view is active
bindChartResize("#rel-chart", "reliability", () => !!REL.data, () => window.renderReliability());

// the address: rset = a view-local dataset (a core set's comes from the task), rlang,
// rtype = the plate, rdax / rdm = the vs-duration axis and metric
urlState("reliability", "rset",
  () => (REL.ds && !modelsCoreSet({ key: REL.ds }) ? REL.ds : null),
  (v) => {
    if (v === REL.ds || (v == null && REL.ds && modelsCoreSet({ key: REL.ds }))) return;
    REL.ds = v; REL.hidden = new Set(); REL.pin = null;
  });
urlState("reliability", "rlang", () => REL.lang, (v) => { if (v !== REL.lang) { REL.lang = v; REL.pin = null; } });
urlSeg("reliability", "rtype", "#rel-type-seg", "rel", REL, "type", "p99");
urlSeg("reliability", "rdax", "#rel-dur-axis", "axis", REL, "durAxis", "duration");
urlSeg("reliability", "rdm", "#rel-dur-metric", "dm", REL, "durMetric", "fail_pct");
