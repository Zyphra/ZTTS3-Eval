/* ============================================================
   ZTTS3 · Eval — index view (ECI-style composite scores)
   One row per system, ranked by the index, with its 90% bootstrap
   interval; the capability index or the prosody index (the same fit
   over prosody items only). Reads /api/capability_index (built by
   scripts/results_doc/build_capability_index.py; the prosody index
   is its `prosody` member, same shape).
   Depends on app.js globals ($, el, svgEl, STATE, sysName, sysColor, setLabel,
   labelWidth), the chart kit (stext, newSvg, linMap, mark,
   makeFocus, makeTip, makeBind, ensureCache, bindChartResize, R_*)
   from chart_common.js (loaded first), and scaling.js (ensureScaling,
   SCALE) for the same-recipe arms drawn in the "params" mode.
   ============================================================ */
"use strict";

// index: "capability" | "prosody" | "reading" | "all_languages" · mode: "rank" | "time" | "params"
const CI_VIEW = { data: null, pin: null, index: "capability", mode: "rank", overlays: null };

function ensureIndex() {
  return ensureCache(CI_VIEW, "/api/capability_index", (d) => !!(d.systems && d.systems.length));
}

// same-recipe scaling arms (scaling.json, assets/scaling_arms.json) shared with the scaling view's cache
async function ensureParamOverlays() {
  if (CI_VIEW.overlays === null)
    CI_VIEW.overlays = (await ensureScaling()) ? (SCALE.data.param_overlays || []) : [];
  return CI_VIEW.overlays;
}

// the payload of an index: {method, systems, …}; the prosody, reading and all-languages
// indices are members of the capability payload
const ciPayload = (k) => (k === "capability" ? CI_VIEW.data : CI_VIEW.data[k]);
const ciHas = (k) => { const p = ciPayload(k); return !!(p && p.systems && p.systems.length); };
const ciIndex = () => ciPayload(CI_VIEW.index);
const ciReading = () => CI_VIEW.index === "reading";

// what a system is scored on: core languages against those its developers declare (or
// "families only"), or, on the reading index, its reading items; "partial" = not scored
// on every one of them (greyed, off the frontier)
function ciLangs(s, m) {
  if (ciReading()) return `${s.n_items}/${m.n_items} reading items · ${s.families.length} families`;
  if (s.families_only) return `families only · ${s.family_items} family items`;
  const of = s.declared ? (t) => `${s.langs[t]}/${s.declared[t]} declared` : (t) => `${s.langs[t]}/${m.n_langs[t]}`;
  const core = `${of("clean")} ${setLabel("clean")} · ${of("in-the-wild")} ${setLabel("in-the-wild")} languages`;
  const ood = s.excluded ? ` · ${s.excluded} out-of-distribution scores left out` : "";
  return (s.family_items ? `${core} · ${s.family_items} family items` : core) + ood;
}
const ciCovers = (s, m, t) => s.langs[t] >= (s.declared ? s.declared[t] : m.n_langs[t]);
const ciPartial = (s, m) => (ciReading() ? s.n_items < m.n_items
  : !ciCovers(s, m, "clean") || !ciCovers(s, m, "in-the-wild"));
// ranked = scored on everything the index asks of it, or an anchor (pinned by definition)
const ciRanked = (s, m) => s.anchor || !ciPartial(s, m);
const ciEvery = (m) => (ciReading() ? "every reading item"
  : m.languages && m.languages.rule === "declared" ? "every declared language" : "every language");
const ciOr = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} or ${xs[xs.length - 1]}` : xs[0]);

// what a partial system lacks: by test set (languages short of what it declares) and by
// dimension (none of its scores fall there, from the breakdown's per-dimension groups)
function ciMissing(s, m) {
  if (ciReading()) return `${m.n_items - s.n_items} of ${m.n_items} reading items`;
  const decl = s.declared ? " declared" : "";
  const parts = SET_ORDER.flatMap((t) => {
    const want = s.declared ? s.declared[t] : m.n_langs[t], have = s.langs[t];
    if (have >= want) return [];
    return [have ? `${setLabel(t)}: ${want - have} of ${want}${decl} languages unscored`
      : `${setLabel(t)}: none of ${want}${decl} languages scored`];
  });
  if (s.breakdown && m.dimensions) {
    const has = new Set(s.breakdown.dimensions.filter((g) => g.n > 0).map((g) => g.key));
    const lack = m.dimensions.filter((k) => !has.has(k));
    if (lack.length) parts.push(`no ${ciOr(lack)} scores`);
  }
  return parts.join(" · ");
}

const ciDate = (s) => Date.parse(s.release + "T00:00:00Z");
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const ciDay = (t) => { const d = new Date(t); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; };

// The index at the decimals of its interval: the payload's CI is at method.ci_level (90%),
// rescaled to the 95% half-width every number on the site is printed by. An anchor is
// exact by definition (no interval): a whole number.
function ciIndexHw(s) {
  if (!s.ci) return null;
  const lvl = ciIndex().method.ci_level || 0.9;
  const z = lvl >= 0.949 && lvl <= 0.951 ? 1.96 : lvl >= 0.899 && lvl <= 0.901 ? 1.6449 : null;
  return z ? ciHw(s.ci) * 1.96 / z : null;
}
const ciIdx = (s) => fmtCI(s.index, ciIndexHw(s), s.anchor ? 0 : 1);

function ciSummary(s) {
  const m = ciIndex().method;
  const band = s.anchor ? "anchor — fixed by definition"
    : `${Math.round((m.ci_level || 0.9) * 100)}% CI [${fmtIv(s.ci, ciIndexHw(s), ", ")}]`;
  const rel = s.release
    ? `<br><span class="meta">released ${ciDay(ciDate(s))} — ${s.release_source}</span>` : "";
  const p = s.params;
  const size = p
    ? `<br><span class="meta">${fmtParams(p.total)} parameters${p.active ? ` (MoE, ${fmtParams(p.active)} active)` : ""} — ${p.source}</span>` : "";
  const miss = ciPartial(s, m)
    ? `<br><span class="meta">${ciRanked(s, m) ? "" : "not ranked — "}missing: ${ciMissing(s, m)}</span>` : "";
  return `<b>${sysName(s.name)}</b><br>index <b>${ciIdx(s)}</b> · ${band}<br>` +
    `<span class="meta">${ciLangs(s, m)} · ${s.n_items} scores</span>${miss}${rel}${size}` +
    (s.breakdown && CI_VIEW.pin !== s.name ? `<br><span class="meta">click for what decides the index</span>` : "");
}

const ciFocus = makeFocus("#ci-chart", { dim: "0.15", after: () => { drawBreakdown(); ciInterpPin(); } });
const ciTip = makeTip("#ci-chart", "#ci-tip");
cmpChart("#ci-chart");
const ciBind = makeBind(ciFocus, ciTip, CI_VIEW, ciSummary);

// ---- breakdown of the pinned system's index -------------------------------------
// Per group (dimension → metric, then test set), from build_capability_index.breakdown:
// `level` is where the group's scores alone would put the system, `weight` the group's
// share of the information the fit has about it, `points` = weight × level; the
// points add up to the index.
const ciSetLabel = (k) => (k === "families" ? "Reading families" : setLabel(k));
const ciMetricLabel = (k) => {
  const nat = ((ciIndex().method.metrics || {})[k] || {}).native;
  return nat ? `${nat.label}${nat.unit && nat.unit !== "%" ? ` ${nat.unit}` : ""}` : k;
};
const ciLevel = (v) => (v == null ? "—" : Math.abs(v) >= 1000 ? (v > 0 ? "> 999" : "< −999") : v.toFixed(1));
const ciPct = (w) => (w > 0 && w < 0.01 ? "<1%" : `${Math.round(w * 100)}%`);
let _ciBreakdownKey = null;

function drawBreakdown() {
  const box = $("#ci-breakdown");
  const s = CI_VIEW.pin && CI_VIEW.data && ciIndex().systems.find((x) => x.name === CI_VIEW.pin);
  const key = s && s.breakdown ? `${CI_VIEW.index}|${s.name}` : null;
  if (key === _ciBreakdownKey) return;
  _ciBreakdownKey = key;
  if (!key) { box.hidden = true; box.innerHTML = ""; return; }

  // points add up to the index: printed at its decimals; a group's level has no interval
  const pts = (v) => fmtCI(v, ciIndexHw(s), 1);
  const row = (cls, label, p) =>
    `<tr class="${cls}"><td>${label}</td><td>${p.n}</td>` +
    `<td class="wt">${ciPct(p.weight)}<span class="wbar"><i style="width:${(p.weight * 100).toFixed(1)}%"></i></span></td>` +
    `<td>${ciLevel(p.level)}</td><td>${pts(p.points)}</td></tr>`;
  const b = s.breakdown;
  const body = b.dimensions.map((g) =>
    row("grp", g.key.charAt(0).toUpperCase() + g.key.slice(1), g) +
    (g.metrics.length > 1 ? g.metrics.map((mm) => row("sub", ciMetricLabel(mm.key), mm)).join("") : "")).join("") +
    `<tr class="sep"><td colspan="5"></td></tr>` +
    b.sets.map((g) => row("grp", ciSetLabel(g.key), g)).join("");
  const m = ciIndex().method;
  const miss = ciPartial(s, m)
    ? `<p>${ciRanked(s, m) ? "<b>Missing</b>" : `<b>Not ranked</b> (not scored on ${ciEvery(m)}) — missing`}: ` +
      `${ciMissing(s, m)}.</p>` : "";
  box.innerHTML =
    `<div class="bd-head"><h3>${sysName(s.name)} <span class="dim">· ${CI_VIEW.index} index ${ciIdx(s)}</span></h3>` +
    `<button class="bd-close" title="unpin">×</button></div>` + miss +
    `<p><b>Level</b>: where that group's scores alone would put the system on this scale. ` +
    `<b>Weight</b>: how much of the placement the group decides — its share of the information the ` +
    `fit has about this system; items near the system's level and with steep slopes count most, so ` +
    `it is not the equal per-dimension weighting of the residuals. <b>Points</b> = weight × level; ` +
    `the dimensions add up to the index, and so do the two test sets.</p>` +
    `<table><thead><tr><th>group</th><th>scores</th><th>weight</th><th>level</th><th>points</th></tr></thead>` +
    `<tbody>${body}<tr class="total"><td>index</td><td>${s.n_items}</td><td class="wt">100%</td>` +
    `<td></td><td>${ciIdx(s)}</td></tr></tbody></table>`;
  box.hidden = false;
  box.querySelector(".bd-close").onclick = () => { CI_VIEW.pin = null; ciTip.hide(); ciFocus(null); };
}

let _ciSegBound = false;
function bindIndexSegs() {
  $$("#ci-index-seg button").forEach((b) => b.classList.toggle("on", b.dataset.index === CI_VIEW.index));
  $$("#ci-mode-seg button").forEach((b) => b.classList.toggle("on", b.dataset.mode === CI_VIEW.mode));
  if (_ciSegBound) return;
  _ciSegBound = true;
  $$("#ci-index-seg button").forEach((b) => {
    b.onclick = () => { CI_VIEW.index = b.dataset.index; syncUrl(); window.renderIndex(); };
  });
  $$("#ci-mode-seg button").forEach((b) => {
    b.onclick = () => { CI_VIEW.mode = b.dataset.mode; syncUrl(); window.renderIndex(); };
  });
}

window.renderIndex = async function () {
  bindIndexSegs();
  const chart = $("#ci-chart");
  const ok = await ensureIndex();
  if (!ok) {
    chart.querySelectorAll("svg").forEach((n) => n.remove());
    if (!chart.querySelector(".loading"))
      chart.append(el("div", "loading", "no index cache — run scripts/results_doc/build_capability_index.py"));
    $("#ci-source").innerHTML = "";
    return;
  }
  chart.querySelectorAll(".loading").forEach((n) => n.remove());
  // a payload built before the prosody or reading index existed: keep the button, say why it is off
  ["prosody", "reading", "all_languages"].forEach((k) => {
    const b = $(`#ci-index-seg button[data-index="${k}"]`);
    b.disabled = !ciHas(k);
    b.title = b.disabled ? `this payload has no ${k} index — rerun build_capability_index.py` : "";
    if (b.disabled && CI_VIEW.index === k) { CI_VIEW.index = "capability"; bindIndexSegs(); }
  });

  const d = ciIndex(), m = d.method, prosody = CI_VIEW.index === "prosody", reading = ciReading();
  const allLangs = CI_VIEW.index === "all_languages";
  const cap = CI_VIEW.data.method;
  $("#ci-title").textContent = prosody ? "Prosody index" : reading ? "Reading index"
    : allLangs ? "Capability index — all languages" : "Capability index";
  const ood = m.languages && m.languages.rule === "declared"
    ? `Each system is scored only on the languages its developers declare (model card, README or ` +
      `paper; for our own models, the languages of their training data: assets/system_languages.json): ` +
      `${m.languages.n_excluded} out-of-distribution scores are left out; the "all languages" index keeps them. `
    : allLangs ? `Every scored language counts, including the ones a system was never built for, so this ` +
      `index rewards breadth as well as quality. ` : "";
  const [hiA, loA] = Object.entries(m.anchors);
  const anchors = `Anchors: ${sysName(hiA[0])} = ${hiA[1]}, ${sysName(loA[0])} = ${loA[1]}. `;
  const dims = cap.dimensions.map((x, i) => (i ? x : x.charAt(0).toUpperCase() + x.slice(1)));
  const head = prosody
    ? `One prosody score per system, fit like the capability index but over ${m.n_items} prosody ` +
      `items only. Pace (rhythm pace, char/s, paired duration), pauses (rhythm pause, paired pause), ` +
      `pitch (pitch range, paired pitch range) and contour (MPM span) weigh equally; the paired ` +
      `metrics exist on In-The-Wild only, MPM on Clean only. ` + ood + anchors
    : reading
      ? `How well each system reads text, on the capability index's scale: Epoch's domain-specific ` +
        `index. The ${m.n_items} reading items (${Object.values(m.metrics).map((x) => x.native.label).join(", ")}; ` +
        `one per family and language) keep their difficulty and slope from the capability fit, and each ` +
        `system is refit on its reading scores alone. A system needs at least ${m.min_families} families ` +
        `scored between ${m.score_range[0] * 100}% and ${m.score_range[1] * 100}%. Neither anchor has reading ` +
        `scores; the scale is the capability index's. Languages a system does not declare are left out, ` +
        `as in the capability index. `
      : `One score per system, fit like Epoch's Capabilities Index: item response theory over ` +
        `${m.n_items} items — a metric × test set × language, or a reading family's grade × language ` +
        `(${m.n_family_items} of them) — each with its own difficulty and slope, so systems scored on ` +
        `different items share one scale. ${dims.slice(0, -1).join(", ")} and ${dims[dims.length - 1]} weigh ` +
        `equally; longform and oration WER count as intelligibility, emotion match as prosody. A system ` +
        `needs at least ${m.min_items} items; one scored on the reading families alone is tagged ` +
        `"families only", placed through the systems that have both. ` + ood + anchors;
  const every = reading ? "every reading item" : m.languages && m.languages.rule === "declared"
    ? "every language it declares" : "every language";
  const tail = {
    time: `Each system sits at its release date (source in the tooltip); the line is the frontier, ` +
      `the best system scored on ${every} released by then. Vertical line = 90% bootstrap interval.`,
    params: `Each system sits at its published model size (the LM / backbone the developer names; ` +
      `codecs excluded; source in the tooltip), log scale. The line is the size frontier: the best ` +
      `system scored on ${every} at or below that size. Mixture-of-experts models (ZONOS2, ` +
      `ZONOS3 Mini) sit at their total parameters; the active count is in the tooltip. ` +
      `Vertical line = 90% bootstrap interval.`,
    rank: `Line = 90% bootstrap interval (an arrowhead = it runs past the axis; hover for the full range). ` +
      `Systems not scored on ${every} are not ranked: they sit below the line, grey, with what they ` +
      `miss in the tooltip.`,
  };
  $("#ci-note").textContent = head + tail[CI_VIEW.mode];
  const src = reading
    ? `ZTTS3-Eval · reading families (families.json) · ${m.n_obs.toLocaleString()} scores · method: ` +
      `<a href="https://epoch.ai/data/eci-documentation/domain-specific-eci" target="_blank" rel="noopener">Epoch domain-specific index</a>`
    : `ZTTS3-Eval · ${setLabel("clean")} (${m.n_langs["clean"]} languages) + ${setLabel("in-the-wild")} (` +
      `${m.n_langs["in-the-wild"]} languages)${m.n_family_items ? ` + reading families (${m.n_family_items} items)` : ""} · ` +
      `${m.n_obs.toLocaleString()} scores · method: ` +
      `<a href="https://epoch.ai/data/eci-documentation/methodology" target="_blank" rel="noopener">Epoch Capabilities Index</a>`;
  $("#ci-source").innerHTML = `<span><b>Data:</b> ${src} · ${m.bootstrap} bootstrap refits</span><span class="lic">CC BY</span>`;
  if (CI_VIEW.mode === "params" && (await ensureParamOverlays()).length) {
    $("#ci-source").firstChild.insertAdjacentHTML("beforeend",
      " · same-recipe arms: scaling.json (assets/scaling_arms.json)");
  }
  drawIndexView(d);
  drawInterp(d);
};

function drawIndexView(d) {
  if (CI_VIEW.mode === "rank") drawIndex(d); else drawIndexScatter(d, CI_AXES[CI_VIEW.mode]);
}

function drawIndex(d) {
  const chart = $("#ci-chart"), m = d.method;
  chart.querySelectorAll("svg").forEach((n) => n.remove());
  $("#ci-legend").innerHTML = "";
  $("#ci-tip").hidden = true;
  // ranked systems first; below a separator, the ones not scored on everything the index
  // asks (grey, interval kept, not ranked)
  const sys = d.systems.filter((s) => sysShown(s.name));
  const ranked = sys.filter((s) => ciRanked(s, m)), unranked = sys.filter((s) => !ciRanked(s, m));
  const rows = ranked.concat(unranked);
  const fullTag = (s) => `${ciIdx(s)}${s.anchor ? "  anchor" : s.families_only ? "  families only" : ""}`;
  const every = ciEvery(m);
  const sepText = `not ranked: not scored on ${every}`;

  // the value column takes the full tags when they fit, else the bare index (anchor and
  // "families only" stay in the glyph and the tooltip); the name column gives way (names cut
  // with an ellipsis, full name on hover) so the plot keeps MIN_PLOT_W in a phone-wide box
  const cw = chart.clientWidth;
  const nameW = Math.min(260, Math.max(80, labelWidth(chart, "series-lab", rows.map((s) => sysName(s.name))) + 16));
  let tag = fullTag, mr = Math.max(60, labelWidth(chart, "axis-txt", rows.map(fullTag)) + 16);
  if (nameW + mr + MIN_PLOT_W > cw) {
    tag = ciIdx;
    mr = labelWidth(chart, "axis-txt", rows.map(tag)) + 16;
  }
  const ml = Math.max(56, Math.min(nameW, cw - mr - MIN_PLOT_W));
  const W = chartWidth(chart, 420, ml + mr);
  const mt = 30, mb = 46, rowH = 24;
  const sepH = ranked.length && unranked.length ? 24 : 0;
  const plotW = W - ml - mr;
  const H = mt + rows.length * rowH + sepH + mb;
  const rowY = (i) => mt + i * rowH + (i >= ranked.length ? sepH : 0) + rowH / 2;

  // the axis spans the point estimates, not the intervals: a system scored on one or
  // two languages has an interval wide enough to squeeze everyone else into a sliver,
  // so intervals past the axis are cut at the edge and marked with an arrowhead
  const step = 25;
  const t0 = Math.floor(Math.min(0, ...rows.map((s) => s.index)) / step) * step;
  const t1 = Math.ceil(Math.max(100, ...rows.map((s) => s.index)) / step) * step;
  const clamp = (v) => Math.min(t1, Math.max(t0, v));
  const lo = (s) => clamp(s.ci ? s.ci[0] : s.index), hi = (s) => clamp(s.ci ? s.ci[1] : s.index);
  const x = linMap(t0, t1, ml, ml + plotW);
  const gap = 0.006 * (t1 - t0);                  // white gap either side of the dot

  chart.style.overflow = "visible";               // the chart is as tall as it has rows
  const svg = newSvg(W, H);
  const y0 = mt, y1 = mt + rows.length * rowH + sepH;
  for (let t = t0; t <= t1; t += step) {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    svg.append(stext("axis-txt", x(t), y1 + 15, String(t), { "text-anchor": "middle" }));
  }
  // the two anchors: the scale is defined by them, so they get labelled rules (real speech
  // green, the system anchor a neutral rule); a label kept inside the drawing, one line
  // higher when it would run into the one left of it (narrow charts)
  let prevRight = -Infinity;
  Object.entries(m.anchors).sort((a, b) => a[1] - b[1]).forEach(([name, v]) => {
    const col = isRealSpeech(name) ? R_GREEN : R_MID;
    svg.append(svgEl("line", { x1: x(v), y1: y0, x2: x(v), y2: y1, stroke: col, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
    const lab = `${sysName(name)} = ${v}`, w = labelWidth(chart, "axis-txt", [lab]);
    const cx = Math.min(Math.max(x(v), w / 2 + 2), W - w / 2 - 2);
    const up = cx - w / 2 < prevRight + 8;
    if (!up) prevRight = cx + w / 2;
    svg.append(stext("axis-txt", cx, mt - (up ? 21 : 10), lab, { "text-anchor": "middle", fill: isRealSpeech(name) ? R_GREEN : R_MUT }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, `${CI_VIEW.index} index (higher = better)`, W));
  if (sepH) {
    const sy = mt + ranked.length * rowH;
    svg.append(svgEl("line", { x1: 0, y1: sy + 4, x2: W, y2: sy + 4, stroke: R_RULE }));
    svg.append(stext("axis-txt", 0, sy + 15, sepText, { "dominant-baseline": "middle", fill: R_MUT,
      stroke: "#f4f4f2", "stroke-width": 3, "stroke-linejoin": "round", "paint-order": "stroke" }));
  }

  rows.forEach((s, i) => {
    const yi = rowY(i);
    rowBand(svg, i, ml, yi, plotW, rowH);
    const grey = !ciRanked(s, m);
    const c = grey ? R_MID : sysColor(s.name);
    if (s.ci) {
      if (lo(s) < s.index - gap)
        mark(svg.appendChild(svgEl("line", { x1: x(lo(s)), y1: yi, x2: x(s.index - gap), y2: yi, stroke: R_RULE, "stroke-width": 1.4 })), s.name);
      if (hi(s) > s.index + gap)
        mark(svg.appendChild(svgEl("line", { x1: x(s.index + gap), y1: yi, x2: x(hi(s)), y2: yi, stroke: R_RULE, "stroke-width": 1.4 })), s.name);
      if (s.ci[0] < t0)
        mark(svg.appendChild(svgEl("path", { d: `M${x(t0)} ${yi} l6 -3.5 v7 Z`, fill: R_MID })), s.name);
      if (s.ci[1] > t1)
        mark(svg.appendChild(svgEl("path", { d: `M${x(t1)} ${yi} l-6 -3.5 v7 Z`, fill: R_MID })), s.name);
    }
    const cx = x(s.index);
    mark(svg.appendChild(s.anchor
      ? svgEl("path", { d: `M${cx} ${yi - 5} L${cx + 5} ${yi} L${cx} ${yi + 5} L${cx - 5} ${yi} Z`, fill: sysColor(s.name) })
      : svgEl("circle", { class: "dot", cx, cy: yi, r: 3.6, fill: c })), s.name);
    const name = sysName(s.name), shown = ellipsize(chart, "series-lab", name, ml - 16);
    const lab = stext("series-lab", ml - 8, yi, shown, { "text-anchor": "end", "dominant-baseline": "middle", fill: grey ? R_MUT : R_INK });
    if (shown !== name) { const tt = svgEl("title", {}); tt.textContent = name; lab.append(tt); }
    mark(svg.appendChild(lab), s.name);
    mark(svg.appendChild(stext("axis-txt", x(hi(s)) + 8, yi, tag(s), { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT })), s.name);
    const band = svgEl("rect", { x: ml, y: yi - rowH / 2, width: plotW, height: rowH, fill: "transparent" });
    ciBind(band, s.name, s);
    svg.append(band);
  });

  chart.append(svg);
  ciFocus(CI_VIEW.pin);

  const keys = [{ glyph: "ci", label: `index with its 90% interval, scored on ${every}` },
    { glyph: "dot", color: R_MID, label: sepText },
    { glyph: "diamond", label: "anchor — fixed by definition" },
    { glyph: "rule", color: R_MID, label: "the system anchor's level" }];
  if (rows.some((s) => isZyphra(s.name))) keys.push(LEGEND.zyphra);
  if (rows.some((s) => isRealSpeech(s.name))) keys.push(LEGEND.real("real speech (anchor)"));
  legendKeys($("#ci-legend"), keys, rows.map((s) => s.name));
  // why a system that beats an anchor on some columns can still sit below it
  const anc = Object.entries(m.anchors || {}).sort((a, b) => b[1] - a[1]);
  if (anc.length && !ciReading()) $("#ci-legend").append(el("span", "leg-key leg-cond",
    `Each system is placed from the items it was scored on; the anchors are pinned ` +
    `(${anc.map(([n, v]) => `${sysName(n)} ${v}`).join(", ")}), so a system can beat an anchor on ` +
    `some columns and still sit below it.`));
}

// x-axis specs of the scatter modes. `frontier` says who may set the frontier, which is
// the running best index in order of x (best released by then / best at or below that
// size); `scale` returns the x map plus [value, label] ticks for the plot's pixel span.
const fmtParams = (b) => (b >= 1 ? `${+b.toFixed(2)}B` : `${Math.round(b * 1000)}M`);
const CI_AXES = {
  time: {
    has: (s) => !!s.release,
    x: ciDate,
    frontier: (s, m) => !ciPartial(s, m),
    label: "public release date",
    scale(xs, r0, r1) {   // whole quarters around the release dates
      const a = new Date(Math.min(...xs)), b = new Date(Math.max(...xs));
      const q0 = Date.UTC(a.getUTCFullYear(), Math.floor(a.getUTCMonth() / 3) * 3, 1);
      const q1 = Date.UTC(b.getUTCFullYear(), Math.floor(b.getUTCMonth() / 3) * 3 + 3, 1);
      const ticks = [];
      for (let yy = a.getUTCFullYear(), mo = Math.floor(a.getUTCMonth() / 3) * 3; Date.UTC(yy, mo, 1) <= q1; mo += 3) {
        if (mo >= 12) { mo -= 12; yy += 1; }
        if (Date.UTC(yy, mo, 1) <= q1) ticks.push([Date.UTC(yy, mo, 1), `${MONTHS[mo]} ${yy}`]);
      }
      return { x: linMap(q0, q1, r0, r1), ticks };
    },
  },
  params: {
    has: (s) => !!s.params,
    x: (s) => s.params.total,
    frontier: (s, m) => !ciPartial(s, m),
    label: "parameters — published model size (log scale)",
    scale(xs, r0, r1) {   // log axis, ticks at 1 and 3 per decade
      const lo = Math.min(...xs) / 1.6, hi = Math.max(...xs) * 1.6;
      const ticks = [];
      for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
        [1, 3].forEach((k) => { const v = k * 10 ** e; if (v >= lo && v <= hi) ticks.push([v, fmtParams(v)]); });
      return { x: logMap(lo, hi, r0, r1), ticks };
    },
  },
};

// index against an x quantity (ECI's headline chart when x is the release date): one dot
// per system with its interval, and the frontier among systems scored on every language
function drawIndexScatter(d, ax) {
  const chart = $("#ci-chart"), m = d.method;
  chart.querySelectorAll("svg").forEach((n) => n.remove());
  $("#ci-tip").hidden = true;
  const pts = d.systems.filter((s) => sysShown(s.name) && ax.has(s)).sort((a, b) => ax.x(a) - ax.x(b) || b.index - a.index);
  const real = d.systems.find((s) => s.name === "real speech");

  const frontier = [];
  pts.filter((s) => ax.frontier(s, m)).forEach((s) => {
    if (!frontier.length || s.index > frontier[frontier.length - 1].index) frontier.push(s);
  });

  const ml = 48, mt = 24, mb = 46, H = 460;
  const mr = Math.max(60, labelWidth(chart, "series-lab", frontier.map((s) => sysName(s.name))) + 18);
  // a scatter needs room between its points for the frontier labels: on a phone it keeps
  // the desktop plot minimum and scrolls (edge fade) rather than crowding them
  const W = chartWidth(chart, 520, ml + mr, MIN_PLOT_W);
  const plotW = W - ml - mr, plotH = H - mt - mb;
  const { x, ticks } = ax.scale(pts.map(ax.x), ml, ml + plotW);
  // label every k-th tick when neighbouring labels would collide (narrow screens);
  // gridlines stay on every tick
  const tickPx = Math.min(...ticks.slice(1).map(([t], i) => x(t) - x(ticks[i][0])));
  const every = tickStride(tickPx, labelWidth(chart, "axis-txt", ticks.map(([, lab]) => lab)));
  const step = 25;
  const v0 = Math.floor(Math.min(0, ...pts.map((s) => s.index)) / step) * step;
  const v1 = Math.ceil(Math.max(100, ...pts.map((s) => s.index)) / step) * step;
  const y = linMap(v0, v1, mt + plotH, mt);
  const clamp = (v) => Math.min(v1, Math.max(v0, v));

  chart.style.overflow = "visible";
  const svg = newSvg(W, H);
  for (let v = v0; v <= v1; v += step) {
    svg.append(svgEl("line", { class: v === 0 ? "zero-line" : "gridline", x1: ml, y1: y(v), x2: ml + plotW, y2: y(v) }));
    svg.append(stext("axis-txt", ml - 8, y(v), String(v), { "text-anchor": "end", "dominant-baseline": "middle" }));
  }
  ticks.forEach(([t, lab], i) => {
    svg.append(svgEl("line", { class: "gridline", x1: x(t), y1: mt, x2: x(t), y2: mt + plotH }));
    if (i % every === 0) svg.append(stext("axis-txt", x(t), mt + plotH + 15, lab, { "text-anchor": "middle" }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, ax.label, W));
  if (real) {   // no date or size: the anchor is a level, not a point
    svg.append(svgEl("line", { x1: ml, y1: y(real.index), x2: ml + plotW, y2: y(real.index), stroke: R_GREEN, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
    svg.append(stext("axis-txt", ml + 4, y(real.index) - 6, `real speech = ${real.index}`, { fill: R_GREEN }));
  }

  // frontier as a step line, carried to the right edge
  let fd = "";
  frontier.forEach((s, i) => {
    fd += i ? `H${x(ax.x(s))}V${y(s.index)}` : `M${x(ax.x(s))} ${y(s.index)}`;
  });
  if (frontier.length) fd += `H${ml + plotW}`;
  svg.append(svgEl("path", { d: fd, fill: "none", stroke: R_PRIMARY, "stroke-width": 1.6, "stroke-opacity": 0.55 }));

  // systems sharing an x (variants of one checkpoint) fan out sideways
  const same = {};
  pts.forEach((s) => (same[ax.x(s)] ||= []).push(s));
  const pos = new Map(pts.map((s) => {
    const grp = same[ax.x(s)], k = grp.indexOf(s);
    return [s, { cx: x(ax.x(s)) + (k - (grp.length - 1) / 2) * 6, cy: y(s.index), half: ((grp.length - 1) / 2) * 6 }];
  }));
  // same-recipe parameter scaling arms (e.g. qwen3-0.6b -> qwen3-1.7b) as dashed lines, so
  // within-recipe scaling stands apart from the cross-vendor scatter
  let hasSameRecipe = false;
  if (CI_VIEW.mode === "params" && Array.isArray(CI_VIEW.overlays)) {
    const byName = new Map(pts.map((s) => [s.name, s]));
    CI_VIEW.overlays.forEach((ov) => {
      const members = (ov.systems || []).map((nm) => byName.get(nm)).filter(Boolean);
      if (members.length < 2) return;
      hasSameRecipe = true;
      const dArm = members.map((s, i) => {
        const p = pos.get(s);
        return `${i ? "L" : "M"}${p.cx} ${p.cy}`;
      }).join("");
      svg.append(svgEl("path", {
        d: dArm, fill: "none", stroke: R_BLUE, "stroke-width": 2.0,
        "stroke-dasharray": "5 3", "stroke-opacity": 0.85,
      }));
    });
  }
  pts.forEach((s) => {
    const { cx, cy } = pos.get(s);
    const col = ciPartial(s, m) && !isZyphra(s.name) ? R_MID : sysColor(s.name);
    if (s.ci)
      mark(svg.appendChild(svgEl("line", { x1: cx, y1: y(clamp(s.ci[0])), x2: cx, y2: y(clamp(s.ci[1])), stroke: col, "stroke-opacity": 0.3, "stroke-width": 1.4 })), s.name);
    mark(svg.appendChild(svgEl("circle", { cx, cy, r: 4.2, fill: col })), s.name);
  });

  // frontier labels: the candidate spot (right/left of the dot's group, above/below, then
  // further out) with the fewest collisions with the plot edge, dots and earlier labels;
  // the first collision-free one wins
  const boxes = [];
  const hits = (b) =>
    (b.x0 < ml || b.x1 > W - 2 ? 1 : 0) +
    pts.filter((o) => { const p = pos.get(o); return !(p.cx < b.x0 - 5 || p.cx > b.x1 + 5 || p.cy < b.y0 - 5 || p.cy > b.y1 + 5); }).length +
    boxes.filter((o) => !(b.x1 < o.x0 || b.x0 > o.x1 || b.y1 < o.y0 || b.y0 > o.y1)).length;
  frontier.forEach((s) => {
    const { cy, half } = pos.get(s), gx = x(ax.x(s)), w = labelWidth(chart, "series-lab", [sysName(s.name)]);
    const spots = [[gx + half + 8, cy - 9, "start"], [gx - half - 8, cy - 9, "end"],
                   [gx + half + 8, cy + 15, "start"], [gx - half - 8, cy + 15, "end"],
                   [gx - w / 2, cy - 14, "start"], [gx - w / 2, cy + 22, "start"],
                   [gx - w / 2, cy - 26, "start"], [gx - w / 2, cy + 34, "start"]];
    const boxOf = ([tx, ty, a]) => ({ x0: a === "end" ? tx - w : tx, x1: a === "end" ? tx : tx + w, y0: ty - 10, y1: ty + 3 });
    const scored = spots.map((c) => [hits(boxOf(c)), c]);
    const spot = (scored.find(([n]) => n === 0) || scored.reduce((a, b) => (b[0] < a[0] ? b : a)))[1];
    boxes.push(boxOf(spot));
    mark(svg.appendChild(stext("series-lab", spot[0], spot[1], sysName(s.name), { fill: R_INK, "text-anchor": spot[2] })), s.name);
  });
  pts.forEach((s) => {
    const { cx, cy } = pos.get(s);
    const hit = svgEl("circle", { cx, cy, r: 9, fill: "transparent" });
    ciBind(hit, s.name, s);
    svg.append(hit);
  });

  chart.append(svg);
  ciFocus(CI_VIEW.pin);

  const scope = ciReading() ? "every reading item" : "every language";
  const keys = [{ draw: (s) => s.append(svgEl("path", { d: "M2 10H11V3H24", fill: "none", stroke: R_PRIMARY, "stroke-opacity": 0.55, "stroke-width": 1.6 })),
    label: "frontier" }];
  if (hasSameRecipe) keys.push({ draw: (s) => s.append(svgEl("line", { x1: 2, y1: 6, x2: 24, y2: 6, stroke: R_BLUE, "stroke-width": 2, "stroke-dasharray": "5 3" })),
    label: "same-recipe scaling arm" });
  keys.push({ glyph: "dot", label: `scored on ${scope}` },
    { glyph: "dot", color: R_MID, label: ciReading() ? "some reading items only" : "some languages, or families only" });
  if (pts.some((s) => isZyphra(s.name))) keys.push(LEGEND.zyphra);
  if (real) keys.push(LEGEND.real("real speech (anchor level)"));
  legendKeys($("#ci-legend"), keys, pts.map((s) => s.name));
}

// ---- interpreting the index (Epoch's "Interpreting the ECI") ---------------------
// An index value on its own is abstract; these panels turn it back into scores. Every
// item (metric × test set × language) has a fitted curve, performance =
// sigmoid(slope · (index − difficulty)) on the index scale
// (build_capability_index.item_curves), mapped back to the metric's own unit by the
// inverse of its performance map (method.metrics[k].native.kind). One panel per
// measurement — a metric on a test set — over its languages.
const CI_NATIVE = {          // performance → the metric's own value
  loss_pct: (p) => 100 * (1 - p),
  pct: (p) => 100 * p,
  mos: (p) => 1 + 4 * p,
  one_minus: (p) => 1 - p,
  inv: (p) => 1 / p,
  inv_minus_one: (p) => 1 / p - 1,
};
const CI_PERF = {            // the metric's own value → performance (the builder's maps)
  loss_pct: (v) => 1 - Math.min(v, 100) / 100,
  pct: (v) => v / 100,
  mos: (v) => (v - 1) / 4,
  one_minus: (v) => 1 - Math.min(Math.max(v, 0), 1),
  inv: (v) => Math.min(1, 1 / v),
  inv_minus_one: (v) => 1 / (1 + v),
};
const CI_BOUNDS = { loss_pct: [0, 100], pct: [0, 100], mos: [1, 5], one_minus: [0, 1],
                    inv: [0, Infinity], inv_minus_one: [0, Infinity] };
const CI_MIN_SYS = 3;        // a measurement scored for fewer systems has no usable curve
const CI_SATS = [["all", "all"], ["low", "under 30%"], ["mid", "30–70%"], ["high", "over 70%"]];
const CI_SPAN90 = 2 * Math.log(9);   // index points from 10% to 90% of the scale = this / slope
const CI_INTERP = { dim: "all", sat: "all", lang: "all", pinDrawn: undefined };
const ciSig = (z) => 1 / (1 + Math.exp(-z));
const ciClampP = (p) => Math.min(1 - 1e-3, Math.max(1e-3, p));   // the fit's clip of y
const ciMedian = (xs) => quantile(xs.slice().sort((a, b) => a - b), 0.5);
const ciInterpTip = makeTip("#ci-interp-grid", "#ci-interp-tip");

// the measurements of one index: {key, metric, set, dim, nat, items, nSys, sat}; `sat` =
// the best system's share of the metric's scale (median over languages; real speech
// left out), Epoch's saturation level
function ciBenchmarks(d) {
  const m = d.method, by = new Map(), real = d.fit_systems.indexOf("real speech");
  d.items.forEach((it) => {
    const [metric, set, lang] = it.key.split("|");
    const key = `${metric}|${set}`;
    if (!by.has(key)) by.set(key, { key, metric, set, dim: m.metrics[metric].dimension,
                                   nat: m.metrics[metric].native, items: [] });
    by.get(key).items.push(Object.assign({ lang }, it));
  });
  const dimOrder = m.dimensions, metOrder = Object.keys(m.metrics);
  return Array.from(by.values()).map((b) => {
    const sys = new Set();
    b.items.forEach((it) => it.obs.forEach(([s]) => sys.add(s)));
    const perf = CI_PERF[b.nat.kind];
    const best = b.items.map((it) => Math.max(...it.obs.filter(([s]) => s !== real).map(([, v]) => perf(v))))
      .filter(Number.isFinite);
    return Object.assign(b, { nSys: sys.size, sat: best.length ? ciMedian(best) : null });
  }).sort((a, b) => dimOrder.indexOf(a.dim) - dimOrder.indexOf(b.dim)
    || metOrder.indexOf(a.metric) - metOrder.indexOf(b.metric) || b.set.localeCompare(a.set));
}

const ciSatOk = (b) => CI_INTERP.sat === "all" || (b.sat != null &&
  (CI_INTERP.sat === "low" ? b.sat < 0.3 : CI_INTERP.sat === "mid" ? b.sat >= 0.3 && b.sat <= 0.7 : b.sat > 0.7));
const ciBenchName = (b) => `${b.nat.label}${b.nat.unit && b.nat.unit !== "%" ? ` ${b.nat.unit}` : ""} · ${ciSetLabel(b.set)}`;
function ciFmtNative(nat, v) {
  if (!Number.isFinite(v)) return "—";
  const dp = nat.kind === "loss_pct" || nat.kind === "pct" ? 1 : 2;
  return v.toFixed(dp) + (nat.unit === "%" ? "%" : "");
}

// ticks every `step` over [lo, hi], labelled with the step's decimals (0.5 → "3.0", "3.5")
function ciTicks(lo, hi, step) {
  const dp = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const out = [];
  for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + step * 1e-9; t += step) out.push([t, t.toFixed(dp)]);
  return out;
}

function ciInterpPin() {
  if (CI_VIEW.data && CI_VIEW.pin !== CI_INTERP.pinDrawn && STATE.view === "index") drawInterp(ciIndex());
}

function drawInterp(d) {
  const box = $("#ci-interp");
  CI_INTERP.pinDrawn = CI_VIEW.pin;
  if (!d.items) { box.hidden = true; return; }    // a payload built before the item curves
  box.hidden = false;
  const m = d.method;
  if (CI_INTERP.dim !== "all" && !m.dimensions.includes(CI_INTERP.dim)) CI_INTERP.dim = "all";

  const all = ciBenchmarks(d);
  const thin = all.filter((b) => b.nSys < CI_MIN_SYS);
  const picked = all.filter((b) => b.nSys >= CI_MIN_SYS && (CI_INTERP.dim === "all" || b.dim === CI_INTERP.dim) && ciSatOk(b));
  const langs = [...new Set(picked.flatMap((b) => b.items.map((it) => it.lang)))].sort();
  // the language picked last in any view (app.js adoptLang), then a stale pick
  CI_INTERP.lang = adoptLang(CI_INTERP.lang, langs, "all");
  if (CI_INTERP.lang !== "all" && !langs.includes(CI_INTERP.lang)) CI_INTERP.lang = "all";
  const one = CI_INTERP.lang !== "all";
  const shown = picked.filter((b) => !one || b.items.some((it) => it.lang === CI_INTERP.lang));

  $("#ci-interp-note").textContent =
    `An index value on its own is an abstract number. These panels turn it back into scores: for each ` +
    `measurement (a metric on a test set), the curve is the score a system with a given index is expected ` +
    `to get — each language's fitted curve, mapped back to the metric's own unit — and every dot is a real ` +
    `(index, score) observation, one system in one language. Where a curve is steep, a little more ` +
    `capability changes the score a lot and the measurement saturates quickly; a shallow curve tells ` +
    `systems apart over a wider range. Where it is flat, near either end, a wide range of indices give ` +
    `about the same score, so those scores say little about which system is better. ` +
    (one ? `Showing ${CI_INTERP.lang}'s curves.` : `All languages: the line is the median of the languages' ` +
      `curves, the band their 10–90% range.`) + ` Midpoint = the index at which the curve is halfway ` +
      `along the metric's scale; saturation = the best system's score as a share of that scale (Epoch's ` +
      `saturation level). Hover a panel to read the expected score at any index.`;

  const seg = (sel, opts, cur, set) => {
    const box2 = $(sel);
    box2.innerHTML = "";
    opts.forEach(([k, label]) => {
      const b = el("button", k === cur ? "on" : "", label);
      b.type = "button";
      b.onclick = () => { set(k); drawInterp(ciIndex()); };
      box2.append(b);
    });
  };
  seg("#ci-interp-dim", [["all", "all dimensions"], ...m.dimensions.map((k) => [k, k])], CI_INTERP.dim, (k) => (CI_INTERP.dim = k));
  seg("#ci-interp-sat", CI_SATS.map(([k, l]) => [k, k === "all" ? "any saturation" : l]), CI_INTERP.sat, (k) => (CI_INTERP.sat = k));
  const lbox = $("#ci-interp-langs");
  lbox.innerHTML = "";
  ["all", ...langs].forEach((l) => {
    const c = el("button", "lang-chip" + (CI_INTERP.lang === l ? " on" : ""), l === "all" ? allLangsLabel(langs.length) : l);
    c.onclick = () => { CI_INTERP.lang = l; pickLang(l === "all" ? "ALL" : l); drawInterp(ciIndex()); };
    lbox.append(c);
  });
  revealChip(lbox);

  const grid = $("#ci-interp-grid");
  grid.querySelectorAll(".ci-interp-panel, .empty-state").forEach((n) => n.remove());
  $("#ci-interp-tip").hidden = true;
  if (!shown.length) grid.append(el("div", "empty-state", "no measurement matches these filters"));
  shown.forEach((b, k) => {
    const panel = el("div", "ci-interp-panel");
    grid.append(panel);
    drawInterpPanel(panel, b, one ? b.items.filter((it) => it.lang === CI_INTERP.lang) : b.items, d, k);
  });

  const miss = $("#ci-interp-missing");
  const parts = [];
  if (thin.length) parts.push(`${thin.map(ciBenchName).join(", ")} (scored for fewer than ${CI_MIN_SYS} systems: no curve to read)`);
  const absent = picked.filter((b) => !shown.includes(b));
  if (absent.length) parts.push(`${absent.map(ciBenchName).join(", ")} (not scored in ${CI_INTERP.lang})`);
  miss.hidden = !parts.length;
  miss.innerHTML = parts.length ? `<b>not shown:</b> ${parts.join("; ")}` : "";

  const keys = [];
  if (!one) keys.push({ draw: (s) => s.append(svgEl("rect", { x: 2, y: 2, width: 22, height: 8, fill: R_BUNDLE })),
    label: "10–90% of the languages' curves" });
  keys.push({ glyph: "line", label: one ? "expected score in this language" : "expected score, median over languages" });
  if (one) {
    keys.push({ glyph: "dot", label: "a system's score" });
    if (d.fit_systems.some(isZyphra)) keys.push(LEGEND.zyphra);
    if (d.fit_systems.some(isRealSpeech)) keys.push({ glyph: "dot", color: R_GREEN, label: "real speech" });
  } else {
    keys.push({ glyph: "faint", color: R_MID, label: "one system in one language" });
  }
  Object.entries(m.anchors).forEach(([n, v]) => keys.push(isRealSpeech(n)
    ? LEGEND.real(`real speech anchor = ${v}`) : { glyph: "rule", color: R_MID, label: `${sysName(n)} anchor = ${v}` }));
  if (CI_VIEW.pin) keys.push({ glyph: "tick", label: `${sysName(CI_VIEW.pin)} (pinned above)` });
  legendKeys($("#ci-interp-legend"), keys, one ? d.fit_systems : []);
}

function drawInterpPanel(panel, b, items, d, k) {
  const nat = b.nat, f = CI_NATIVE[nat.kind], [bLo, bHi] = CI_BOUNDS[nat.kind];
  const one = items.length === 1;
  const idxOf = d.fit_systems.map((n) => (d.systems.find((s) => s.name === n) || {}).index);
  const pinIx = CI_VIEW.pin ? d.fit_systems.indexOf(CI_VIEW.pin) : -1;
  const expected = (it, t) => f(ciClampP(ciSig(it.slope * (t - it.difficulty))));
  const at = (t) => {                      // [median, p10, p90] of the expected score at index t
    const v = items.map((it) => expected(it, t)).sort((a, c) => a - c);
    return [quantile(v, 0.5), quantile(v, 0.1), quantile(v, 0.9)];
  };

  const medD = ciMedian(items.map((it) => it.difficulty)), medS = ciMedian(items.map((it) => it.slope));
  const title = el("p", "ci-interp-ptitle", ciBenchName(b));
  title.append(el("span", "dim", ` — ${nat.lower ? "lower" : "higher"} is better`));
  panel.append(title);
  const real = d.fit_systems.indexOf("real speech"), perf = CI_PERF[nat.kind];
  const sat = one ? Math.max(...items[0].obs.filter(([s]) => s !== real).map(([, v]) => perf(v))) : b.sat;
  const cap = one
    ? `${items[0].lang} · ${items[0].obs.length} systems · `
    : `${items.length} languages · ${b.nSys} systems · `;
  panel.append(el("p", "ci-interp-cap",
    cap + `midpoint (${nat.label} ${ciFmtNative(nat, f(0.5))}) at index ${medD.toFixed(0)} · ` +
    `10→90% of the scale over ${(CI_SPAN90 / medS).toFixed(0)} index points` +
    (Number.isFinite(sat) ? ` · saturation ${Math.round(sat * 100)}%` : "")));

  const W = Math.max(260, panel.clientWidth), H = 220;
  const ml = 46, mr = 10, mt = 10, mb = 38;
  const plotW = W - ml - mr, plotH = H - mt - mb;
  const step = 25, sysIdx = d.systems.map((s) => s.index);
  const x0 = Math.floor(Math.min(0, ...sysIdx) / step) * step, x1 = Math.ceil(Math.max(100, ...sysIdx) / step) * step;
  const x = linMap(x0, x1, ml, ml + plotW);

  const N = 72, ts = Array.from({ length: N }, (_, j) => x0 + (j * (x1 - x0)) / (N - 1));
  const band = ts.map(at);
  const dots = items.flatMap((it) => it.obs.map(([s, v]) => ({ s, v, lang: it.lang, t: idxOf[s] })))
    .filter((p) => p.t != null && Number.isFinite(p.v));
  // y: the observations' core range (2–98%), stretched to the curve by at most half
  // its span on either side, inside the metric's natural bounds, then out to the next round
  // tick: the plot area ends at a labelled tick and the curve, band and dots are clipped
  // there (a curve leaving that range ends at the frame, never below the lowest label)
  const ov = dots.map((p) => p.v).sort((a, c) => a - c);
  let c0 = ov.length ? quantile(ov, ov.length >= 20 ? 0.02 : 0) : f(0.9), c1 = ov.length ? quantile(ov, ov.length >= 20 ? 0.98 : 1) : f(0.1);
  if (c0 > c1) [c0, c1] = [c1, c0];
  const span = c1 - c0 || Math.abs(c1) || 1;
  const med = band.map((q) => q[0]);
  let y0 = Math.max(Math.min(c0, ...med), c0 - span / 2, bLo), y1 = Math.min(Math.max(c1, ...med), c1 + span / 2, bHi);
  const pad = (y1 - y0) * 0.06 || 0.5;
  y0 = Math.max(bLo, y0 - pad); y1 = Math.min(bHi, y1 + pad);
  const yStep = niceStep(y1 - y0, 4, 0);
  y0 = Math.max(bLo, Math.floor(y0 / yStep + 1e-9) * yStep); y1 = Math.min(bHi, Math.ceil(y1 / yStep - 1e-9) * yStep);
  const y = linMap(y0, y1, mt + plotH, mt);

  const svg = newSvg(W, H);
  const clipId = `ci-clip-${k}`;
  const defs = svgEl("defs", {});
  const cp = svgEl("clipPath", { id: clipId });
  cp.append(svgEl("rect", { x: ml, y: mt, width: plotW, height: plotH }));
  defs.append(cp);
  svg.append(defs);

  ciTicks(y0, y1, yStep).forEach(([t, lab]) => {
    svg.append(svgEl("line", { class: "gridline", x1: ml, y1: y(t), x2: ml + plotW, y2: y(t) }));
    svg.append(stext("axis-txt", ml - 6, y(t), lab, { "text-anchor": "end", "dominant-baseline": "middle" }));
  });
  for (let t = x0; t <= x1; t += step)
    svg.append(stext("axis-txt", x(t), mt + plotH + 14, String(t), { "text-anchor": "middle" }));
  svg.append(stext("axis-lab", ml + plotW / 2, H - 4, `${CI_VIEW.index} index`, { "text-anchor": "middle" }));
  Object.entries(d.method.anchors).forEach(([n, v]) =>
    svg.append(svgEl("line", { x1: x(v), y1: mt, x2: x(v), y2: mt + plotH, stroke: isRealSpeech(n) ? R_GREEN : R_MID, "stroke-opacity": 0.7, "stroke-dasharray": "4 3" })));

  const plot = svgEl("g", { "clip-path": `url(#${clipId})` });
  // the hover layer sits under the marks, so dots keep their own tooltips
  const hover = svgEl("rect", { x: ml, y: mt, width: plotW, height: plotH, fill: "transparent" });
  plot.append(hover);
  if (!one) {
    const top = band.map((q, j) => `${j ? "L" : "M"}${x(ts[j]).toFixed(1)} ${y(q[2]).toFixed(1)}`).join("");
    const bot = band.map((q, j) => [x(ts[j]).toFixed(1), y(q[1]).toFixed(1)]).reverse().map(([a, c]) => `L${a} ${c}`).join("");
    plot.append(svgEl("path", { d: `${top}${bot}Z`, fill: R_BUNDLE, "fill-opacity": 0.7, "pointer-events": "none" }));
  }
  const pinned = pinIx >= 0 && idxOf[pinIx] != null;
  // the pinned system's dots last, so they sit on top
  dots.sort((a, c) => (a.s === pinIx) - (c.s === pinIx)).forEach((p) => {
    const isPin = p.s === pinIx;
    const name = d.fit_systems[p.s];
    const col = one || isPin ? sysColor(name) : R_MID;
    const dot = svgEl("circle", { cx: x(p.t), cy: y(Math.min(Math.max(p.v, y0), y1)), r: one || isPin ? 3.5 : 2.2,
                                  fill: col, "fill-opacity": one || isPin ? 1 : pinned ? 0.18 : 0.38 });
    const tip = () => `<b>${sysName(name)}</b> · ${p.lang}<br>` +
      `${nat.label} <b>${ciFmtNative(nat, p.v)}</b> at index ${p.t.toFixed(1)}<br>` +
      `<span class="meta">curve expects ${ciFmtNative(nat, expected(items.find((it) => it.lang === p.lang), p.t))}</span>`;
    dot.addEventListener("mouseenter", (ev) => ciInterpTip.show(tip(), ev));
    dot.addEventListener("mousemove", (ev) => ciInterpTip.show(tip(), ev));
    dot.addEventListener("mouseleave", () => ciInterpTip.hide());
    plot.append(dot);
  });
  plot.append(svgEl("path", { d: band.map((q, j) => `${j ? "L" : "M"}${x(ts[j]).toFixed(1)} ${y(q[0]).toFixed(1)}`).join(""),
                               fill: "none", stroke: R_PRIMARY, "stroke-width": 2, "pointer-events": "none" }));
  if (pinned) plot.append(svgEl("line", { x1: x(idxOf[pinIx]), y1: mt, x2: x(idxOf[pinIx]), y2: mt + plotH,
                                          stroke: R_PRIMARY, "stroke-width": 1.4, "pointer-events": "none" }));
  const cross = svgEl("line", { y1: mt, y2: mt + plotH, stroke: R_MUT, "stroke-width": 1, visibility: "hidden", "pointer-events": "none" });
  plot.append(cross);
  svg.append(plot);

  const read = (ev) => {
    const r = svg.getBoundingClientRect();
    const px = Math.min(ml + plotW, Math.max(ml, ev.clientX - r.left));
    const t = x0 + ((px - ml) / plotW) * (x1 - x0);
    cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
    const [mv, lo, hi] = at(t);
    ciInterpTip.show(`index <b>${t.toFixed(0)}</b> → expected ${nat.label} <b>${ciFmtNative(nat, mv)}</b>` +
      (one ? ` in ${items[0].lang}` : `<br><span class="meta">10–90% over ${items.length} languages: ` +
        `${ciFmtNative(nat, lo)} – ${ciFmtNative(nat, hi)}</span>`), ev);
  };
  hover.addEventListener("mousemove", read);
  hover.addEventListener("mouseenter", read);
  hover.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); ciInterpTip.hide(); });
  panel.append(svg);
}

bindChartResize("#ci-chart", "index", () => !!CI_VIEW.data, () => drawIndexView(ciIndex()));
bindChartResize("#ci-interp-grid", "index", () => !!(CI_VIEW.data && ciIndex().items), () => drawInterp(ciIndex()));

// the address: idx = the index (capability / prosody / reading / all languages), imode =
// ranking / over time / parameters; each left out at its default
urlSeg("index", "idx", "#ci-index-seg", "index", CI_VIEW, "index", "capability");
urlSeg("index", "imode", "#ci-mode-seg", "mode", CI_VIEW, "mode", "rank");

bindChartDrawer("#ci-chart", (sys) => {
  const task = (typeof STATE !== "undefined" && STATE.task) || "in-the-wild";
  const lang = (typeof STATE !== "undefined" && STATE.langs && STATE.langs.length === 1) ? STATE.langs[0] : "en";
  return [sys, task, lang];
});
