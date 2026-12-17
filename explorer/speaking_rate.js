/* ============================================================
   ZTTS3 · Eval — prosody view, "speaking rate" mode
   (scripts/prosody/speaking_rate_dist.py, live)
   Interactive SVG twins of the char/s distributional metric (durations =
   Silero VAD speech span at 16 kHz; only utterances the ASR heard with
   WER <= 20%), in the Zyphra theme. Reads /api/speaking_rate (built by
   scripts/results_doc/build_speaking_rate.py). Real-speech series (gt_*)
   are green rows on top, never ranked among the systems.
   Depends on globals from app.js ($, $$, el, svgEl, apiGet, sysName,
   sysColor, setLabel, SET_ORDER, allLangsLabel, prosodyShowing) and the
   chart kit + R_* palette + SMALL_N from chart_common.js (loaded first).
   ============================================================ */
"use strict";

// sort: row order of the distribution view — "pace" (fastest median first) or "dref"
// want: the language an applied address asks for (undefined: none pending; null: the default)
const SR = { data: null, panel: null, want: undefined, type: "dref", sort: "pace", pin: null };

// Panels are one per (test-set × language) — 50-odd of them, which is too many for a
// single chip row. Split it the way the reliability view splits dataset from language:
// pick the test set first, then the language within it.
function srSets() {
  const keys = [...new Set(SR.data.panels.map((p) => p.set))];
  const rank = (k) => (SET_ORDER.includes(k) ? SET_ORDER.indexOf(k) : SET_ORDER.length);
  return keys.sort((a, b) => rank(a) - rank(b)).map((k) => ({ key: k, label: setLabel(k) }));
}
function srPanelsIn(set) { return SR.data.panels.filter((p) => p.set === set); }
function srSetOf(key) {
  const p = SR.data.panels.find((x) => x.key === key);
  return p ? p.set : null;
}
// the panel of `set` to open when moving there from `fromKey`: the same language (the
// common move is comparing one language across sets), else English, else the first
function srPanelLike(set, fromKey) {
  const inSet = srPanelsIn(set);
  const lang = (SR.data.panels.find((p) => p.key === fromKey) || {}).lang;
  return inSet.find((p) => p.lang === lang) || inSet.find((p) => p.lang === "en") || inSet[0];
}

// nice 1-2-5 tick step (char/s distances are fractional, unlike edit counts)
function srNiceNum(x, round) {
  if (!(x > 0)) return 1;
  const exp = Math.floor(Math.log10(x)), f = x / Math.pow(10, exp);
  const nf = round ? (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10)
                   : (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10);
  return nf * Math.pow(10, exp);
}
function srTicks(lo, hi, n) {
  if (!(hi > lo)) return [lo || 0, (lo || 0) + 1];
  const step = srNiceNum((hi - lo) / (n || 5), true);
  const start = Math.floor(lo / step) * step;
  const ticks = [];
  for (let t = start; t <= hi + step * 0.5; t += step) ticks.push(+t.toFixed(6));
  return ticks;
}
const srFmt = (v, step) => (step && step < 1 ? v.toFixed(step < 0.1 ? 2 : 1) : String(Math.round(v)));

// ---- interactivity (chart_common kit, parametrized for this view) -----------
const srTipKit = makeTip("#sr-chart", "#sr-tip");

// Display label + focus key. A payload can hold two real-speech series: the gt_* system
// itself (split null) and the reference's split-half twin ("random 50/50" — the ceiling),
// so the twin needs its own label and key or the two read and highlight as one.
const srLabel = (r) => sysName(r.name) + (r.split ? " · reference half" : "");
const srKey = (r) => (r.split ? `${r.name}#half` : r.name);

// rows resting on fewer than SMALL_N scored utterances are grey at half opacity (real
// speech stays green: it is the reference, not a competitor)
const srSmall = (r) => r.n < SMALL_N && !isRealSpeech(r.name);
const srRowColor = (r) => (srSmall(r) ? R_MID : sysColor(r.name));
// real speech on top (the system, then its reference half), never ranked; then the
// systems of the system scope (app.js sysShown) in `cmp` order
function srOrder(series, cmp) {
  const real = series.filter((r) => isRealSpeech(r.name)).sort((a, b) => !!a.split - !!b.split);
  return real.concat(series.filter((r) => !isRealSpeech(r.name) && sysShown(r.name)).sort(cmp));
}
const srSystems = (p) => p.series.filter((r) => !isRealSpeech(r.name) && sysShown(r.name)).length;

// d ref and ×ceiling at the decimals of their 95% intervals (r.hw, r.hwX: srAnnotate)
function srSummary(r, col) {
  const xc = r.x_ceiling != null ? ` · ${fmtCI(r.x_ceiling, r.hwX)}× ceiling` : "";
  const head = `<span class="sw" style="background:${col || srRowColor(r)}"></span><b>${srLabel(r)}</b><br>`;
  if (!r.ci)    // an "all" macro row: no interval drawn, no single median
    return head + `d<sub>ref</sub> <b>${fmtCI(r.d_ref, r.hw)}</b> char/s · mean over ${r.n_langs} languages<br>` +
      `<span class="meta">${xc ? xc.slice(3) + " · " : ""}n ${r.n.toLocaleString()}</span>`;
  return head +
    `d<sub>ref</sub> <b>${fmtCI(r.d_ref, r.hw)}</b> char/s · 95% CI [${fmtIv(r.ci, r.hw, ", ")}]<br>` +
    `<span class="meta">median ${fmtCI(r.median, r.hwMed)} char/s${r.heard_pct != null ? ` · scored ${r.heard_pct}% (WER ≤ 20%)` : ""} · ` +
    `trunc ${r.truncation_pct}%${xc} · n ${r.n.toLocaleString()}</span>`;
}

// hw of the p-quantile of a series' per-utterance char/s: the normal-theory SE
// √(p(1−p)) / (φ(z_p)·√n) × SD, the SD taken from its interquartile range (IQR / 1.349)
const SR_Z = { 0.1: 1.2816, 0.25: 0.6745, 0.5: 0, 0.75: 0.6745, 0.9: 1.2816 };
function srQHw(r, P, p) {
  if (!r.q || !r.n) return null;
  const sd = (srQuantile(r.q, P, 0.75) - srQuantile(r.q, P, 0.25)) / 1.349;
  const z = SR_Z[p], phi = Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
  return sdHw(sd * Math.sqrt(p * (1 - p)) / phi, r.n);
}
// each language panel's series (and its real-speech reference): hw of d ref (its bootstrap
// CI), of ×ceiling (÷ the panel's ceiling) and of the median pace
function srAnnotate(d) {
  d.panels.forEach((p) => {
    p.series.forEach((r) => {
      r.hw = ciHw(r.ci);
      r.hwX = r.hw != null && p.ceiling > 0 ? r.hw / p.ceiling : null;
      r.hwMed = srQHw(r, d.P, 0.5);
    });
    if (p.ref) p.ref.hwMed = srQHw(p.ref, d.P, 0.5);
  });
}

// focus dims every other row
const setSrFocus = makeFocus("#sr-chart", { dim: "0.12" });
cmpChart("#sr-chart");

const srBind = makeBind(setSrFocus, srTipKit, SR, srSummary);
function srReapply() { if (SR.pin) setSrFocus(SR.pin); }

// ---------------------------------------------------------------------------
function ensureSr() {
  return ensureCache(SR, "/api/speaking_rate", (d) => !!(d.panels && d.panels.length), (d) => { srAnnotate(d); addSrMacroPanels(d); });
}
// the panel a set opens on: its "all" panel (the macro) when a system is scored on every
// language, else its English panel, else its first
function srDefaultPanel(set) {
  const ps = srPanelsIn(set);
  const agg = ps.find((x) => x.aggregate);
  return (agg && srSystems(agg) ? agg : null) || ps.find((x) => x.lang === "en") || ps[0];
}
// The set shown: the shared core set when the payload has it, else the current panel's,
// else the set with the most system series (a GT-only set would open on a one-row chart).
// Within it, the language the address asks for (SR.want), else the current panel's, else
// the set's default panel.
function srResolve() {
  const sets = srSets().map((s) => s.key);
  const nSys = (ps) => ps.reduce((n, p) => n + srSystems(p), 0);
  const set = sets.includes(coreSet()) ? coreSet() : srSetOf(SR.panel)
    || sets.reduce((a, b) => (nSys(srPanelsIn(b)) > nSys(srPanelsIn(a)) ? b : a), sets[0]);
  if (SR.want === undefined && srSetOf(SR.panel) === set) return;
  const lang = SR.want !== undefined ? SR.want : (SR.data.panels.find((p) => p.key === SR.panel) || {}).lang;
  const next = (lang != null && srPanelsIn(set).find((p) => p.lang === lang)) || srDefaultPanel(set);
  SR.want = undefined;
  if (next.key !== SR.panel) { SR.panel = next.key; SR.pin = null; }
  syncUrl();
}

// One "all" panel per test set: each system's d_ref (and ×ceiling) averaged over one
// language basket shared by every ranked system — a mean over a different language subset
// is a different quantity. Basket rule (as the prosody distances panels, prosody.js
// proBasket): candidates = systems with d ref in ≥ 1 language; basket = the languages
// every candidate has; while it has < SR_MIN_BASKET languages and more than one candidate
// remains, drop the candidate covering the fewest languages (ties: alphabetically first
// raw name) and recompute. Dropped systems are listed with their coverage (p.missing).
// Real speech is averaged over the same basket when it covers it. The panel carries no
// interval (per-language bootstrap intervals don't combine into one) and no distribution:
// char/s is only comparable within a language, so the pace strips stay per-language.
const SR_ALL = "all";
const SR_MIN_BASKET = 3;
function srBasket(cover) {
  let cands = Object.keys(cover).sort();
  const dropped = [];
  const common = () => (cands.length ? [...cover[cands[0]]].filter((l) => cands.every((m) => cover[m].has(l))) : []);
  let basket = common();
  while (basket.length < SR_MIN_BASKET && cands.length > 1) {
    const drop = cands.slice().sort((a, b) => cover[a].size - cover[b].size || a.localeCompare(b))[0];
    dropped.push(drop);
    cands = cands.filter((m) => m !== drop);
    basket = common();
  }
  return { cands, basket, dropped };
}
function addSrMacroPanels(d) {
  const sets = [];
  d.panels.forEach((p) => { if (!sets.includes(p.set)) sets.push(p.set); });
  sets.forEach((set) => {
    const ps = d.panels.filter((p) => p.set === set);
    const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
    // every series (by srKey) → its panels; candidates are the non-real-speech series
    const byKey = new Map();
    ps.forEach((p) => p.series.forEach((r) => {
      const k = srKey(r);
      if (!byKey.has(k)) byKey.set(k, new Map());
      byKey.get(k).set(p.lang, r);
    }));
    const cover = {};
    byKey.forEach((m, k) => { if (!isRealSpeech(m.values().next().value.name)) cover[k] = new Set(m.keys()); });
    const b = srBasket(cover);
    const basket = b.basket.length >= SR_MIN_BASKET ? b.basket : [];
    const inBasket = ps.filter((p) => basket.includes(p.lang));
    const series = [];
    byKey.forEach((m, k) => {
      if (!basket.length || (k in cover && !b.cands.includes(k))) return;
      const rs = basket.map((l) => m.get(l));
      if (rs.some((r) => !r)) return;   // real speech not heard in every basket language
      const r0 = rs[0], xcs = rs.map((r) => r.x_ceiling);
      series.push({
        name: r0.name, split: r0.split, seed: r0.seed, n_langs: basket.length,
        n: rs.reduce((s, r) => s + r.n, 0),
        d_ref: mean(rs.map((r) => r.d_ref)), hw: macroHw(rs.map((r) => r.hw)),
        x_ceiling: xcs.every((v) => v != null) ? mean(xcs) : null, hwX: macroHw(rs.map((r) => r.hwX)),
        ci: null,
      });
    });
    const covers = (k) => `covers ${cover[k].size}/${ps.length} languages`;
    const named = (k) => [byKey.get(k).values().next().value.name, covers(k)];
    const missing = (basket.length ? b.dropped : Object.keys(cover).sort()).map(named);
    // ranked systems scored on only part of the set: why the basket is smaller than it
    const partial = basket.length ? b.cands.filter((k) => cover[k].size < ps.length)
      .sort((a, c) => cover[a].size - cover[c].size || a.localeCompare(c)).map(named) : [];
    const agg = {
      key: `${set}|${SR_ALL}`, set, lang: SR_ALL, aggregate: true,
      n_all: ps.length, n_langs: basket.length, basket, missing, partial,
      ceiling: inBasket.length ? mean(inBasket.map((p) => p.ceiling)) : 0,
      ref: { n: inBasket.reduce((s, p) => s + p.ref.n, 0) }, series,
    };
    d.panels.splice(d.panels.indexOf(ps[0]), 0, agg);   // heads its set's chip row
  });
}

function curPanel() {
  return SR.data.panels.find((p) => p.key === SR.panel) || SR.data.panels[0];
}

window.renderSpeaking = async function () {
  const chart = $("#sr-chart");
  const ok = await ensureSr();
  if (!ok) {
    chart.querySelectorAll("svg").forEach((n) => n.remove());
    chart.style.height = "auto";
    if (!chart.querySelector(".loading"))
      chart.append(el("div", "loading", "no speaking-rate cache on disk — run build_speaking_rate.py"));
    $("#sr-legend").innerHTML = ""; $("#sr-panels").innerHTML = ""; $("#sr-sets").innerHTML = "";
    $("#sr-missing").hidden = true;
    $("#sr-source").innerHTML = "";
    return;
  }
  chart.querySelectorAll(".loading").forEach((n) => n.remove());
  srResolve();   // every set here is a core set: follow the shared one, keeping the language
  srAdoptLang();
  const p = curPanel();
  renderSrSets();
  renderSrPanels();
  bindSrTypeSeg(p);
  updateSrHead(p);
  drawSr(p);
  renderSrMissing(p);
  const src = $("#sr-source");
  if (src) src.innerHTML =
    `<span><b>Data:</b> ZTTS3-Eval · speaking_rate.json · ${setLabel(p.set)} · ` +
    (p.aggregate ? `mean over ${p.n_langs} languages (${p.basket.join(" ")})` : p.lang) + ` · characters per second over the Silero VAD speech span (WER ≤ 20% utterances), ` +
    `2-Wasserstein vs the real-speech distribution</span><span class="lic">CC BY</span>`;
};

// "not shown": on the "all" panel the systems the basket rule dropped (with their
// coverage), then why the mean leaves languages out; on a language panel the set's
// systems not scored in that language
function renderSrMissing(p) {
  const box = $("#sr-missing");
  const list = (xs) => xs.filter(([m]) => sysShown(m)).map(([m, why]) => `<b>${sysName(m)}</b> (${why})`).join(", ");
  const parts = [];
  if (p.aggregate) {
    if (p.missing.some(([m]) => sysShown(m))) parts.push("not shown: " + list(p.missing));
    if (p.n_langs && p.n_langs < p.n_all)
      parts.push(`left out of the mean: ${p.n_all - p.n_langs} of ${p.n_all} languages, not scored for every ranked system` +
        (p.partial.some(([m]) => sysShown(m)) ? " — " + list(p.partial) : ""));
  } else {
    const here = new Set(p.series.map((r) => r.name));
    const names = new Set();
    srPanelsIn(p.set).forEach((q) => { if (!q.aggregate) q.series.forEach((r) => names.add(r.name)); });
    const miss = [...names].filter((m) => !isRealSpeech(m) && !here.has(m) && sysShown(m)).sort().map((m) => [m, `not scored in ${p.lang}`]);
    if (miss.length) parts.push("not shown: " + list(miss));
  }
  box.hidden = !parts.length;
  box.innerHTML = parts.join(". ");
}

// Selecting a panel resets the per-chart series state, which is scoped to one panel; its
// language becomes the one every view opens on (app.js pickLang)
function pickSrPanel(key) {
  const p = SR.data.panels.find((q) => q.key === key);
  if (p) pickLang(p.aggregate ? "ALL" : p.lang);
  SR.panel = key; SR.pin = null;
  syncUrl();
  window.renderSpeaking();
}
// the language picked last in any view (app.js adoptLang): the current set's panel of it,
// its "all" panel for every language, when the set has one
function srAdoptLang() {
  const f = STATE.focusLang;
  if (f == null) return;
  const hit = srPanelsIn(srSetOf(SR.panel)).find((q) => (f === "ALL" ? q.aggregate : q.lang === f));
  if (hit && hit.key !== SR.panel) { SR.panel = hit.key; SR.pin = null; syncUrl(); }
}

function renderSrSets() {
  const box = $("#sr-sets");
  if (!box) return;
  const cur = srSetOf(SR.panel);
  box.innerHTML = "";
  srSets().forEach((s) => {
    const c = el("button", "lang-chip" + (s.key === cur ? " on" : ""), s.label);
    c.onclick = () => {
      const keep = srPanelLike(s.key, SR.panel);
      if (!keep) return;
      setCoreSet(s.key);   // the board and the other views follow
      pickSrPanel(keep.key);
    };
    box.append(c);
  });
  revealChip(box);
}

// Language picker for the active test set — chip is the bare language code, since
// the set is already named by the row above.
function renderSrPanels() {
  const box = $("#sr-panels"), row = $("#sr-panels-row");
  const inSet = srPanelsIn(srSetOf(SR.panel));
  if (inSet.length < 2) { row.hidden = true; box.innerHTML = ""; return; }
  row.hidden = false;
  box.innerHTML = "";
  inSet.forEach((p) => {
    const c = el("button", "lang-chip" + (p.key === SR.panel ? " on" : ""), p.aggregate ? allLangsLabel(p.n_all) : p.lang);
    c.onclick = () => pickSrPanel(p.key);
    box.append(c);
  });
  revealChip(box);
}

let _srSegBound = false;
function bindSrTypeSeg(p) {
  // an "all" panel has no distributions to draw (char/s is only comparable within a
  // language): the switch stays, its distribution half disabled, so the option is
  // visibly there one language-pick away. SR.type is kept for when a language returns.
  const shown = p.aggregate ? "dref" : SR.type;
  $$("#sr-type-seg button").forEach((b) => {
    const off = !!p.aggregate && b.dataset.sr === "dist";
    b.disabled = off;
    b.title = off ? "per language only: characters per second aren't comparable across languages — pick a language" : "";
    b.classList.toggle("on", b.dataset.sr === shown);
  });
  $$("#sr-sort-seg button").forEach((b) => b.classList.toggle("on", b.dataset.sort === SR.sort));
  $("#sr-sort-seg").hidden = shown !== "dist";   // row order only applies to the strips
  if (_srSegBound) return;
  _srSegBound = true;
  $$("#sr-type-seg button").forEach((b) => {
    b.onclick = () => { SR.type = b.dataset.sr; syncUrl(); window.renderSpeaking(); };
  });
  $$("#sr-sort-seg button").forEach((b) => {
    b.onclick = () => { SR.sort = b.dataset.sort; syncUrl(); window.renderSpeaking(); };
  });
}

function updateSrHead(p) {
  const nSys = srSystems(p);
  const systems = `${nSys} system${nSys !== 1 ? "s" : ""}`;
  const small = `Grey rows rest on fewer than ${SMALL_N} scored utterances.`;
  if (p.aggregate) {
    $("#sr-title").textContent = `Prosody — speaking rate, mean over ${p.n_langs} languages`;
    $("#sr-note").textContent =
      `Dot = d ref (2-Wasserstein between the system's and real speech's char/s distribution) averaged over ` +
      `the ${p.n_langs} languages every ranked system is scored on (systems covering too few languages to keep ` +
      `at least ${SR_MIN_BASKET} in common are dropped, fewest first, and listed under the chart); ` +
      `${systems} ranked; value = d ref (×ceiling). ` +
      `No interval: per-language bootstrap intervals don't combine into one. Lower = closer to the real ` +
      `pace; the green rule is the mean split-half ceiling. Real speech is shown on top, not ranked. ${small} ` +
      `Pace distributions are per language only.`;
    return;
  }
  const stat = `${systems} · ${p.lang} · real-speech reference n ${p.ref.n.toLocaleString()} · ` +
    `ceiling ${p.ceiling.toFixed(2)} char/s`;
  const H = {
    dref: ["Prosody — speaking rate against real speech",
      `Dot = d ref (2-Wasserstein between the system's and real speech's char/s distribution), ` +
      `line = bootstrap 95% CI, value = d ref (×ceiling). Lower = closer to the real pace; the green rule is ` +
      `the split-half ceiling, what real speech scores against itself at this n. Real speech is shown on top, ` +
      `not ranked. ${small} ${stat}.`],
    dist: ["Prosody — pace distributions against real speech",
      `One row per system: its distribution of speaking rate (characters per second of the VAD speech span) ` +
      `over the test set. The shaded ridge is the shape, the bar the middle half (p25–p75) with whiskers to ` +
      `p10 and p90, the white tick the median. The green band and line are real speech's middle half ` +
      `and median, and its shape is outlined faintly in every row. "vs real" is the median's difference ` +
      `from the real-speech median (+ = faster). ${small} ${stat}.`],
  };
  const [t, n] = H[SR.type] || H.dref;
  $("#sr-title").textContent = t;
  $("#sr-note").textContent = n;
}

function clearSrChart() {
  const chart = $("#sr-chart");
  chart.querySelectorAll("svg, .empty-state").forEach((n) => n.remove());
  $("#sr-tip").hidden = true;
  chart.style.overflow = "visible";
  return chart;
}

function drawSr(p) {
  if (p.aggregate && !p.n_langs) {   // the basket rule found no 3 languages in common
    clearSrChart().append(el("div", "empty-state", "too few languages in common to compare across languages"));
    $("#sr-legend").innerHTML = "";
    return;
  }
  if (SR.type === "dist" && !p.aggregate) return drawSrDist(p);
  return drawSrDref(p);
}

// ---------------------------------------------------------------------------
// d · CI  (horizontal dot + bootstrap CI, sorted by d_ref, ceiling rule)
// ---------------------------------------------------------------------------
function drawSrDref(p) {
  const chart = clearSrChart();
  const rows = srOrder(p.series, (a, b) => a.d_ref - b.d_ref);

  // one number per mark, the second quantity in parentheses
  const tagOf = (r) => (r.x_ceiling != null ? `${fmtCI(r.d_ref, r.hw)} (${fmtCI(r.x_ceiling, r.hwX)}×)` : fmtCI(r.d_ref, r.hw));
  const ml = Math.min(260, Math.max(64, labelWidth(chart, "series-lab", rows.map(srLabel)) + 16));
  const mr = Math.max(60, labelWidth(chart, "axis-txt", rows.map(tagOf)) + 16), mt = 20, mb = 46, rowH = 24;
  const W = chartWidth(chart, 360, ml + mr);
  const plotW = W - ml - mr;
  const H = mt + rows.length * rowH + mb;

  const span = (r) => r.ci || [r.d_ref, r.d_ref];   // "all" rows have no interval
  const xmax = Math.max(p.ceiling, ...rows.map((r) => span(r)[1])) * 1.04;
  const ticks = srTicks(0, xmax, 5);
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : 1;
  const tickMax = ticks[ticks.length - 1];
  // the ticks can stop short of xmax: map the full data range so CI ends stay in the plot
  const x = linMap(0, Math.max(tickMax, xmax), ml, ml + plotW);
  const gap = 0.006 * tickMax;

  const svg = newSvg(W, H);
  const y0 = mt, y1 = mt + rows.length * rowH;
  const yOf = (i) => mt + i * rowH + rowH / 2;
  rows.forEach((r, i) => rowBand(svg, i, ml, yOf(i), plotW, rowH));

  // faint vertical gridlines at ticks (owid: no frame; 0 is the baseline); every k-th
  // tick labelled when the labels would collide (narrow charts)
  const every = tickStride(ticks.length > 1 ? x(ticks[1]) - x(ticks[0]) : plotW,
    labelWidth(chart, "axis-txt", ticks.map((t) => srFmt(t, step))));
  ticks.forEach((t, i) => {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    if (i % every === 0) svg.append(stext("axis-txt", x(t), y1 + 16, srFmt(t, step), { "text-anchor": "middle" }));
  });

  // the real-speech ceiling (green, dashed): real speech against itself at finite n;
  // its caption runs right of the rule, or left of it when there is no room
  const xc = x(p.ceiling), cap = "real speech (split-half ceiling)";
  svg.append(svgEl("line", { x1: xc, y1: y0 - 4, x2: xc, y2: y1, stroke: R_GREEN, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
  const right = xc + 4 + labelWidth(chart, "axis-txt", [cap]) <= W;
  svg.append(stext("axis-txt", right ? xc + 4 : xc - 4, y0 - 8, cap, { "text-anchor": right ? "start" : "end", fill: R_GREEN }));

  svg.append(axisTitle(chart, ml + plotW / 2, H - 6,
    "d ref — 2-Wasserstein distance in char/s from the real-speech pace — lower is better", W));

  rows.forEach((r, idx) => {
    const yi = yOf(idx), c = srRowColor(r);
    const g = mark(svgEl("g", srSmall(r) ? { opacity: 0.5 } : {}), srKey(r));
    const [lo, hi] = span(r);
    if (lo < r.d_ref - gap)
      g.append(svgEl("line", { x1: x(lo), y1: yi, x2: x(r.d_ref - gap), y2: yi, stroke: R_MID, "stroke-width": 2 }));
    if (hi > r.d_ref + gap)
      g.append(svgEl("line", { x1: x(r.d_ref + gap), y1: yi, x2: x(hi), y2: yi, stroke: R_MID, "stroke-width": 2 }));
    g.append(svgEl("circle", { class: "dot", cx: x(r.d_ref), cy: yi, r: 4.5, fill: c }));
    g.append(srNameLabel(ml - 8, yi, r, srLabel(r)));
    g.append(stext("axis-txt", x(hi) + 8, yi, tagOf(r), { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT }));
    const band = svgEl("rect", { x: ml, y: yi - rowH / 2, width: plotW, height: rowH, fill: "transparent" });
    srBind(band, srKey(r), r, c);
    g.append(band);
    svg.append(g);
  });

  chart.append(svg);
  srLegend([p.aggregate ? { glyph: "dot", label: `d ref, mean over ${p.n_langs} languages` }
                        : { glyph: "ci", label: "d ref · bootstrap 95% CI" },
            LEGEND.real("real speech (split-half ceiling)")], rows);
  srReapply();
}

// a row's name in the label column (hover: its cloning-condition note)
function srNameLabel(x, y, r, text) {
  const lab = stext("series-lab", x, y, text,
    { "text-anchor": "end", "dominant-baseline": "middle", fill: srSmall(r) ? R_MUT : R_INK });
  const cn = condNote(r.name);
  if (cn) { const t = svgEl("title", {}); t.textContent = cn; lab.append(t); }
  return lab;
}

// a chart's own keys, then the ones every speaking-rate chart shares
function srLegend(keys, rows) {
  if (rows.some((r) => isRealSpeech(r.name))) keys.push({ glyph: "dot", color: R_GREEN, label: "real speech (not ranked)" });
  if (rows.some((r) => isZyphra(r.name))) keys.push(LEGEND.zyphra);
  if (rows.some(srSmall)) keys.push({ glyph: "dot", color: R_MID, label: `fewer than ${SMALL_N} scored utterances` });
  legendKeys($("#sr-legend"), keys, rows.map((r) => r.name));
}

// ---------------------------------------------------------------------------
// distribution  (pace strips: one row per system, shared char/s axis)
// ---------------------------------------------------------------------------
// Each payload series carries its quantile function `q` on the shared probability
// grid P (p2..p98). From it a row draws: a density ridge (the shape), a p10–p90
// whisker + p25–p75 bar + median tick (the summary), and the reference voice's
// ridge as a faint green outline (the comparison). One name per row, so nothing
// collides however many systems a panel has.

// quantile at probability p, interpolated on the grid
function srQuantile(q, P, p) {
  if (p <= P[0]) return q[0];
  if (p >= P[P.length - 1]) return q[q.length - 1];
  let j = 1;
  while (P[j] < p) j++;
  const t = (p - P[j - 1]) / (P[j] - P[j - 1]);
  return q[j - 1] + t * (q[j] - q[j - 1]);
}

// Density on the grid `xs` from the quantile function: each quantile step holds
// probability mass ΔP spread uniformly over its char/s span (at least one cell, so
// tied quantiles don't spike), then a Gaussian smooth. The p<2% / p>98% tails are
// not in the payload and are left out. Scaled to a peak of 1.
function srDensity(q, P, xs) {
  const n = xs.length, dx = xs[1] - xs[0], raw = new Float64Array(n);
  for (let j = 1; j < q.length; j++) {
    const m = P[j] - P[j - 1];
    const w = Math.max(q[j] - q[j - 1], dx);
    const lo = (q[j - 1] + q[j]) / 2 - w / 2, hi = lo + w;
    const i0 = Math.max(0, Math.floor((lo - xs[0]) / dx)), i1 = Math.min(n - 1, Math.ceil((hi - xs[0]) / dx));
    for (let i = i0; i <= i1; i++) {
      const c0 = xs[i] - dx / 2, ov = Math.min(hi, c0 + dx) - Math.max(lo, c0);
      if (ov > 0) raw[i] += m * ov / w;
    }
  }
  const sig = 2, rad = 3 * sig, out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0, ws = 0;
    for (let k = -rad; k <= rad; k++) {
      const g = Math.exp(-(k * k) / (2 * sig * sig));
      if (i + k >= 0 && i + k < n) s += raw[i + k] * g;
      ws += g;
    }
    out[i] = s / ws;
  }
  const mx = Math.max(...out) || 1;
  return Array.from(out, (v) => v / mx);
}

// the change of median pace against real speech, %: hw from both medians' hw
function srPaceHw(r, ref) {
  if (r.hwMed == null || ref.hwMed == null) return null;
  return 100 * Math.hypot(r.hwMed / ref.median, r.median * ref.hwMed / (ref.median * ref.median));
}
function srDistSummary(r, ref) {
  const P = SR.data.P, Q = (p) => fmtCI(srQuantile(r.q, P, p), srQHw(r, P, p));
  const dv = (r.median / ref.median - 1) * 100;
  const pace = Math.abs(dv) < 0.5 ? "same median pace as real speech"
    : `${fmtCI(Math.abs(dv), srPaceHw(r, ref))}% ${dv > 0 ? "faster" : "slower"} than real speech`;
  return srSummary(r, srRowColor(r)) +
    `<br><span class="meta">p10 ${Q(0.1)} · p25 ${Q(0.25)} · <b>p50 ${Q(0.5)}</b> · p75 ${Q(0.75)} · p90 ${Q(0.9)} char/s<br>${pace}</span>`;
}

function drawSrDist(p) {
  const chart = clearSrChart();
  const P = SR.data.P, ref = p.ref;
  const rows = srOrder(p.series, SR.sort === "dref"
    ? (a, b) => a.d_ref - b.d_ref
    : (a, b) => b.median - a.median);
  const REF = "real speech (reference)";

  const ml = Math.min(230, Math.max(120,
    labelWidth(chart, "series-lab", [...rows.map(srLabel), REF]) + 20));
  const cols = [["median", "char/s", 56], ["vs real", "", 74], ["d", "×ceil", 58]];
  const mr = cols.reduce((s, c) => s + c[2], 0) + 12;
  const W = chartWidth(chart, 520, ml + mr);
  const rowH = 30, mt = 58, mb = 46;
  const plotW = W - ml - mr;
  const nRows = rows.length + 1;                       // +1: the reference itself, on top
  const H = mt + nRows * rowH + mb;
  const y0 = mt, y1 = mt + nRows * rowH;

  // shared char/s axis over every row's p10..p90 (whiskers always on scale), padded.
  // The p2..p98 tails would let one extreme system squash every other row into the
  // middle third of the plot; ridges beyond the axis are clipped instead.
  const all = [ref.q].concat(rows.map((r) => r.q));
  const lo = Math.min(...all.map((q) => srQuantile(q, P, 0.1)));
  const hi = Math.max(...all.map((q) => srQuantile(q, P, 0.9)));
  const pad = (hi - lo) * 0.06 || 1;
  const xt = srTicks(lo - pad, hi + pad, 8).filter((t) => t >= lo - pad && t <= hi + pad);
  const x0 = lo - pad, x1 = hi + pad;
  const xstep = xt.length > 1 ? xt[1] - xt[0] : 1;
  const X = linMap(x0, x1, ml, ml + plotW);
  const NX = 220, xs = Array.from({ length: NX }, (_, i) => x0 + (x1 - x0) * i / (NX - 1));

  const svg = newSvg(W, H);
  const defs = svgEl("defs", {}), clip = svgEl("clipPath", { id: "sr-plot-clip" });
  clip.append(svgEl("rect", { x: ml, y: 0, width: plotW, height: H }));
  defs.append(clip); svg.append(defs);

  for (let i = 0; i < nRows; i++) rowBand(svg, i, 0, mt + i * rowH + rowH / 2, W, rowH);
  // reference middle half + median: the vertical yardstick through every row
  const r25 = srQuantile(ref.q, P, 0.25), r75 = srQuantile(ref.q, P, 0.75);
  svg.append(svgEl("rect", { x: X(r25), y: y0, width: X(r75) - X(r25), height: y1 - y0, fill: R_GREEN, opacity: 0.09 }));
  xt.forEach((t) => {
    svg.append(svgEl("line", { class: "gridline", x1: X(t), y1: y0, x2: X(t), y2: y1 }));
    svg.append(stext("axis-txt", X(t), y0 - 8, srFmt(t, xstep), { "text-anchor": "middle" }));
    svg.append(stext("axis-txt", X(t), y1 + 16, srFmt(t, xstep), { "text-anchor": "middle" }));
  });
  svg.append(svgEl("line", { x1: X(ref.median), y1: y0 - 2, x2: X(ref.median), y2: y1, stroke: R_GREEN, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
  svg.append(stext("axis-txt", X(ref.median), y0 - 24, `real-speech median ${ref.median}`, { "text-anchor": "middle", fill: R_GREEN }));
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6,
    "speaking rate (characters per second of the VAD speech span) — left = slower, right = faster", W));

  // right-hand column headers
  let cx = ml + plotW + 12;
  const colX = cols.map(([name, unit, w]) => {
    const xr = cx + w - 6;
    svg.append(stext("axis-txt", xr, y0 - 24, name, { "text-anchor": "end", "font-weight": 700 }));
    if (unit) svg.append(stext("axis-txt", xr, y0 - 10, unit, { "text-anchor": "end" }));
    cx += w;
    return xr;
  });

  const refDen = srDensity(ref.q, P, xs);
  const ridge = (den, yb, h) => {
    let d = `M${X(xs[0]).toFixed(1)} ${yb}`;
    den.forEach((v, i) => { d += ` L${X(xs[i]).toFixed(1)} ${(yb - v * h).toFixed(1)}`; });
    return d + ` L${X(xs[NX - 1]).toFixed(1)} ${yb}`;
  };

  const drawRow = (r, idx, isRef) => {
    const top = mt + idx * rowH, yb = top + rowH - 5, ym = top + rowH - 9;
    const col = isRef ? R_GREEN : srRowColor(r);
    const g = svgEl("g", !isRef && srSmall(r) ? { opacity: 0.5 } : {});
    if (!isRef) mark(g, srKey(r));
    // the reference's shape, faint, in every system row
    if (!isRef) g.append(svgEl("path", { d: ridge(refDen, yb, rowH - 9), fill: "none", stroke: R_GREEN, "stroke-width": 1, opacity: 0.45, "clip-path": "url(#sr-plot-clip)" }));
    g.append(svgEl("path", { d: ridge(isRef ? refDen : srDensity(r.q, P, xs), yb, rowH - 9),
      fill: col, "fill-opacity": 0.16, stroke: col, "stroke-opacity": 0.55, "stroke-width": 1, "clip-path": "url(#sr-plot-clip)" }));
    const q10 = srQuantile(r.q, P, 0.1), q25 = srQuantile(r.q, P, 0.25);
    const q75 = srQuantile(r.q, P, 0.75), q90 = srQuantile(r.q, P, 0.9);
    g.append(svgEl("line", { x1: X(q10), y1: ym, x2: X(q90), y2: ym, stroke: col, "stroke-width": 1.4 }));
    g.append(svgEl("rect", { x: X(q25), y: ym - 3.5, width: Math.max(1, X(q75) - X(q25)), height: 7, rx: 2, fill: col }));
    g.append(svgEl("line", { x1: X(r.median), y1: ym - 5, x2: X(r.median), y2: ym + 5, stroke: "#fafaf9", "stroke-width": 2 }));
    if (isRef) g.append(stext("series-lab", ml - 10, top + rowH / 2, REF, { "text-anchor": "end", "dominant-baseline": "middle", fill: R_GREEN }));
    else g.append(srNameLabel(ml - 10, top + rowH / 2, r, srLabel(r)));
    // numbers: median · vs real · d ×ceil
    const dv = (r.median / ref.median - 1) * 100;
    const vals = [fmtCI(r.median, r.hwMed),
      isRef ? "—" : `${dv > 0 ? "+" : dv < 0 ? "−" : "±"}${fmtCI(Math.abs(dv), srPaceHw(r, ref))}%`,
      isRef || r.x_ceiling == null ? "—" : `${fmtCI(r.x_ceiling, r.hwX)}×`];
    vals.forEach((v, k) => g.append(stext("axis-txt", colX[k], top + rowH / 2, v,
      { "text-anchor": "end", "dominant-baseline": "middle",
        fill: k === 1 && !isRef && Math.abs(dv) >= 5 ? R_INK : R_MUT, "font-weight": k === 1 && Math.abs(dv) >= 5 ? 700 : 400 })));
    if (!isRef) {
      const band = svgEl("rect", { x: 0, y: top, width: W, height: rowH, fill: "transparent" });
      srBind(band, srKey(r), null);
      band.addEventListener("mouseenter", (ev) => srTipKit.show(srDistSummary(r, ref), ev));
      band.addEventListener("mousemove", (ev) => srTipKit.show(srDistSummary(r, ref), ev));
      g.append(band);
    }
    svg.append(g);
  };
  drawRow(ref, 0, true);
  rows.forEach((r, i) => drawRow(r, i + 1, false));

  chart.append(svg);
  srDistLegend(rows);
  srReapply();
}

// the strip glyphs (the rows carry their own names), then the shared keys
function srDistLegend(rows) {
  const shape = (c, fill) => (s) => s.append(svgEl("path", { d: "M1 11 C7 11 8 2 13 2 C18 2 19 11 25 11",
    fill: fill ? c : "none", "fill-opacity": 0.16, stroke: c, "stroke-opacity": 0.6 }));
  srLegend([
    { draw: shape(R_PRIMARY, true), label: "distribution shape" },
    { draw: (s) => {
      s.append(svgEl("line", { x1: 1, y1: 6, x2: 25, y2: 6, stroke: R_PRIMARY, "stroke-width": 1.4 }));
      s.append(svgEl("rect", { x: 7, y: 2.5, width: 12, height: 7, rx: 2, fill: R_PRIMARY }));
      s.append(svgEl("line", { x1: 13, y1: 1, x2: 13, y2: 11, stroke: "#fafaf9", "stroke-width": 2 }));
    }, label: "p10 · p25–p75 · median · p90" },
    { draw: (s) => {
      s.append(svgEl("rect", { x: 6, y: 0, width: 14, height: 12, fill: R_GREEN, opacity: 0.18 }));
      s.append(svgEl("line", { x1: 13, y1: 0, x2: 13, y2: 12, stroke: R_GREEN, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
    }, label: "real speech: middle half · median" },
    { draw: shape(R_GREEN, false), label: "real-speech shape" },
  ], rows);
}

// redraw on resize while the prosody view shows its speaking-rate mode
bindChartResize("#sr-chart", prosodyShowing("speaking"), () => !!SR.data, () => window.renderSpeaking());

// the address: srlang = the panel's language ("all" = the macro panel; its set comes from
// the task), srtype = d / distribution, srsort = the strips' order
urlState("prosody/speaking", "srlang",
  () => {
    if (SR.want !== undefined) return SR.want;
    const p = SR.data && SR.data.panels.find((x) => x.key === SR.panel);
    return !p || p === srDefaultPanel(p.set) ? null : p.lang;
  },
  (v) => { SR.want = v; });
urlSeg("prosody/speaking", "srtype", "#sr-type-seg", "sr", SR, "type", "dref");
urlSeg("prosody/speaking", "srsort", "#sr-sort-seg", "sort", SR, "sort", "pace");

bindChartDrawer("#sr-chart", (sys) => {
  const p = (SR && SR.panel) || "clean/en";
  const [task, lang] = p.includes("/") ? p.split("/", 2) : ["clean", "en"];
  return [sys, task, lang === "ALL" ? "en" : lang];
});
