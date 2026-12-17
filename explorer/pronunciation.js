/* ============================================================
   ZTTS3 · Eval — pronunciation view
   Two tabs (PRON.mode). Overview: the pronunciation families side by side, small multiples like the
   prosody distances: one panel per measure (homograph pair accuracy per
   language, jōyō kanji readings, irregular words, regular and invented
   words, consonant clusters), one row per system, ● = pass@1 (%) with its
   95% CI; rows keep one order across panels (mean rank). Reads the
   families payload (/api/families, scripts/results_doc/build_families.py)
   through families.js ensureFam; a panel with no complete cell is left out.
   Homograph items: every homograph item of one language with each system's draw-1
   verdict and clip (/api/pron_items?lang=, scripts/results_doc/pron_items.py;
   static site: ${MEDIA_BASE}/pron/<lang>.json, clip urls are bucket keys).
   Depends on app.js globals ($, el, svgEl, STATE, sysName, sysColor,
   isZyphra, condNote, labelWidth, apiGet, STATIC_SITE, MEDIA_BASE), the
   chart kit (chart_common.js) and families.js (FAM, ensureFam, famWhy).
   ============================================================ */
"use strict";

const PRON_SMALL = 100;          // rows resting on fewer items are greyed
const PRON_PAGE = 40;            // item rows per page
// the panels, in order: [family, metric, language]
const PRON_PANELS = [
  ["homograph", "pair", "en"], ["homograph", "pair", "zh"], ["homograph", "pair", "ja"],
  ["joyo", "exact", "ja"], ["irregular", "acc", "en"],
  ["pseudoword", "pass", "en"], ["phoneseq", "pass", "en"],
];
const PRON_LANGS = ["en", "zh", "ja"];
// gop.txt instrument -> display name (scripts/score/score_gop.py)
const PRON_INST = { exc: "EXC", ctc: "GOP-SF-PC", kana: "kana reading", na: "not scoreable" };

// mode: "overview" (the measures side by side) | "items" (every homograph item)
const PRON = {
  mode: "overview",
  pin: null, lang: "en", sort: "fails", filter: "all", q: "", shown: PRON_PAGE,
  items: {},          // lang -> payload | {error}
  open: null,         // "<item id>|<column>" of the detail line shown
  audio: null, playing: null,
};

const pronTipKit = makeTip("#pron-chart", "#pron-tip");
const pronFocus = makeFocus("#pron-chart", { dim: "0.15" });
cmpChart("#pron-chart");

const pronEsc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pronColor = (m, n) => (n < PRON_SMALL ? R_MID : sysColor(m));

window.renderPronunciation = async function () {
  // the language picked last in any view (app.js adoptLang) for the homograph items
  const al = adoptLang(PRON.lang, PRON_LANGS);
  if (al !== PRON.lang) {
    pronStop();
    PRON.lang = al; PRON.shown = PRON_PAGE; PRON.open = null;
    syncUrl();
  }
  pronSyncControls();
  pronNote();
  // one tab at a time: the measures' panels, or the homograph items
  const items = PRON.mode === "items";
  $$("#pron-mode-seg button").forEach((b) => b.classList.toggle("on", b.dataset.pm === PRON.mode));
  $("#pron-chart").hidden = $("#pron-legend").hidden = items;
  $("#pron-items").hidden = !items;
  if (!items) pronStop();
  const ok = await ensureFam();
  if (STATE.view !== "pronunciation") return;
  if (!ok) {
    pronClear();
    $("#pron-chart").append(el("div", "loading", "no families cache — run scripts/results_doc/build_families.py"));
  } else if (!items) {
    drawPronPanels();
  }
  pronSource();
  if (items) renderPronItems();
};

function pronNote() {
  $("#pron-note").textContent =
    "One mark = one system on one measure: ● the share of items read the intended way (pass@1, %; the mean " +
    "over its draws for a system drawn more than once) with its 95% interval. Rows keep one order across " +
    `panels (mean rank); grey rows rest on fewer than ${PRON_SMALL} items. Verdicts come from EXC and, for ` +
    "Japanese, a kana transcription, both validated in the pronunciation instrument study " +
    "(docs/gop_dashboard.html). English words EXC has no human recordings of are not graded (NA): the only " +
    "other grader, a GOP-SF-PC forced choice, was never validated on them and leaned one way on some words " +
    "(com-/con- nouns heard as the verb). The homograph items tab lists every item with what each system said. Per-family detail " +
    "(pass@k, fail %, coverage) is in the families view. Click a panel row to open that system's items " +
    "on the measure: each item's verdict, the intended reading against what was heard, with the clip.";
}

function pronSource() {
  const gen = FAM.data ? `, ${pronEsc(FAM.data.generated)}` : "";
  $("#pron-source").innerHTML =
    `<span><b>Data:</b> ZTTS3-Eval · families.json (scripts/results_doc/build_families.py${gen}): pass@1 per ` +
    "complete folder (generated and scored over ≥ 98% of its items), 95% percentile intervals from an item " +
    "bootstrap (10,000 resamples) · homograph items: scripts/results_doc/pron_items.py, the draw-1 gop.txt " +
    "verdict of scripts/score/score_gop.py per item and system (homograph pairs: both members right).</span>" +
    `<span class="lic">CC BY</span>`;
}

// ---------------------------------------------------------------------------
// top: one panel per pronunciation measure
// ---------------------------------------------------------------------------
function pronClear() {
  const chart = $("#pron-chart");
  chart.querySelectorAll(":scope > :not(.bins-tip)").forEach((n) => n.remove());
  $("#pron-tip").hidden = true;
  chart.style.overflow = "visible";
}

// One panel's model: rows ({model, value, ci, n, k, fail}) and what is not shown and why.
function pronPanel([fk, mk, lang]) {
  const f = FAM.data.families.find((x) => x.key === fk);
  const m = f && f.metrics.find((x) => x.key === mk);
  if (!m) return null;
  const set = m.set || f.set;
  const title = `${f.title} · ${lang}`;
  const rows = f.cells.filter((c) => c.metric === mk && c.lang === lang && c.value != null && sysShown(c.system))
    .map((c) => ({ model: c.system, value: c.value, ci: c.ci, n: c.n || 0, nItems: famItems(f, c), k: c.k || 1, fail: c.fail_pct }));
  if (!rows.length) return null;
  const have = new Set(rows.map((r) => r.model));
  const missing = FAM.data.coverage
    .filter((c) => c.set === set && c.lang === lang && c.state !== "n/a" && !have.has(c.system) && sysShown(c.system));
  rows.forEach((r) => { r.tip = pronTip(r, title, m); });
  return { key: `${fk}-${mk}-${lang}`, title, label: m.label, rows, missing, set, lang };
}

// each number at the decimals of its 95% interval: the cell's CI, else binomial over its
// items (families.js famItems); fail % binomial over the item draws
function pronHw(r) { return ciHw(r.ci) ?? binomHw(r.value, r.nItems); }
function pronTip(r, title, m) {
  const hw = pronHw(r);
  const ci = r.ci ? ` [${fmtIv(r.ci, hw, ", ")}]` : "";
  const fail = r.fail != null ? ` · fail ${fmtCI(r.fail, binomHw(r.fail, (r.nItems || 0) * r.k), 1)}%` : "";
  return `<span class="sw" style="background:${pronColor(r.model, r.n)}"></span><b>${sysName(r.model)}</b> · ${pronEsc(title)}<br>` +
    `${pronEsc(m.label)} <b>${fmtCI(r.value, hw, 1)}%</b>${ci}<br>` +
    `<span class="meta">n ${r.n.toLocaleString()} · ${r.k} draw${r.k !== 1 ? "s" : ""}${fail}</span>`;
}

// shared order: mean rank (1 = highest pass@1) over the panels a system appears in; ties by name
function pronOrder(panels) {
  const sum = {}, cnt = {};
  panels.forEach((p) => {
    p.rows.slice().sort((a, b) => b.value - a.value || a.model.localeCompare(b.model))
      .forEach((r, i) => { sum[r.model] = (sum[r.model] || 0) + i + 1; cnt[r.model] = (cnt[r.model] || 0) + 1; });
  });
  return Object.keys(sum).sort((a, b) => sum[a] / cnt[a] - sum[b] / cnt[b] || a.localeCompare(b));
}

function drawPronPanels() {
  pronClear();
  const chart = $("#pron-chart");
  const panels = PRON_PANELS.map(pronPanel).filter(Boolean);
  if (!panels.length) {
    chart.append(el("div", "empty-state", "no pronunciation family has a complete folder yet"));
    $("#pron-legend").innerHTML = "";
    return;
  }
  const order = pronOrder(panels);
  const rank = new Map(order.map((m, i) => [m, i]));
  panels.forEach((p) => p.rows.sort((a, b) => rank.get(a.model) - rank.get(b.model)));

  const grid = el("div", "pro-grid");
  const boxes = panels.map((p) => {
    const box = el("div", "pro-panel");
    box.append(el("h3", "pro-ptitle", p.title), el("div", "pro-cap", `${p.label} · one dot per system`));
    grid.append(box);
    return box;
  });
  chart.append(grid);
  const ml = Math.max(56, labelWidth(chart, "series-lab", order.map(sysName)) + 12);
  panels.forEach((p, i) => {
    boxes[i].append(pronSvg(chart, boxes[i], p, ml));
    if (p.missing.length) {
      const miss = el("p", "chart-missing");
      famNotShown(miss, p.missing);
      boxes[i].append(miss);
    }
  });
  if (PRON.pin) pronFocus(PRON.pin);

  const keys = [{ glyph: "ci", color: R_PRIMARY, label: "pass@1 with its 95% interval" },
                { glyph: "ci", color: R_MID, label: `fewer than ${PRON_SMALL} items` }];
  if (order.some(isZyphra)) keys.push(LEGEND.zyphra);
  legendKeys($("#pron-legend"), keys, order);
}

function pronSvg(chart, box, p, ml) {
  const valW = labelWidth(chart, "axis-txt", ["100.0"]);
  const mr = valW + 14, mt = 8, mb = 44, rowH = 22;
  const W = Math.max(ml + mr + 110, box.clientWidth);
  const plotW = W - ml - mr;
  const y0 = mt, y1 = mt + p.rows.length * rowH, H = y1 + mb;
  const x = linMap(0, 100, ml, ml + plotW);
  const svg = newSvg(W, H);
  p.rows.forEach((r, i) => rowBand(svg, i, ml, y0 + i * rowH + rowH / 2, plotW, rowH));
  const k = tickStride(x(25) - x(0), labelWidth(chart, "axis-txt", ["100"]));
  [0, 25, 50, 75, 100].forEach((t, i) => {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    if (i % k === 0) svg.append(stext("axis-txt", x(t), y1 + 15, String(t), { "text-anchor": "middle" }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, `% ${p.label} — higher is better`, W));

  p.rows.forEach((r, i) => {
    const yi = y0 + i * rowH + rowH / 2;
    const c = pronColor(r.model, r.n);
    const g = mark(svgEl("g", r.n < PRON_SMALL ? { opacity: 0.5 } : {}), r.model);
    const band = svgEl("rect", { x: ml, y: yi - rowH / 2, width: plotW, height: rowH, fill: "transparent" });
    // a click opens the system's items on this measure (app.js openDrawer); hover focuses
    famOpenBind(band, r.model, r, (n) => pronFocus(n || PRON.pin), pronTipKit, PRON,
      () => { pronStop(); openDrawer(r.model, p.set, p.lang); });
    g.append(band);
    const hi = r.ci ? r.ci[1] : r.value;
    if (r.ci) {
      const ln = svgEl("line", { x1: x(r.ci[0]), y1: yi, x2: x(r.ci[1]), y2: yi, stroke: R_MID, "stroke-width": 2 });
      ln.style.pointerEvents = "none";
      g.append(ln);
    }
    const dot = svgEl("circle", { cx: x(r.value), cy: yi, r: 4.5, fill: c });
    dot.style.pointerEvents = "none";
    g.append(dot);
    g.append(stext("axis-txt", x(hi) + 8, yi, fmtCI(r.value, pronHw(r), 1), { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT }));
    const lab = stext("series-lab", ml - 8, yi, sysName(r.model),
      { "text-anchor": "end", "dominant-baseline": "middle", fill: r.n < PRON_SMALL ? R_MUT : R_INK });
    const cn = condNote(r.model);
    if (cn) { const t = svgEl("title", {}); t.textContent = cn; lab.append(t); }
    g.append(lab);
    svg.append(g);
  });
  return svg;
}

// ---------------------------------------------------------------------------
// below: the homograph items of one language
// ---------------------------------------------------------------------------
const pronSeg = (s) => s.split("/").map(encodeURIComponent).join("/");

// the language's payload, loaded once: {error} when it is not available. Clip urls are
// rebuilt from clip_base; on the static site they are bucket keys under MEDIA_BASE.
async function pronLoad(lang) {
  if (PRON.items[lang]) return PRON.items[lang];
  let d;
  try {
    if (STATIC_SITE) {
      const resp = await fetch(`${MEDIA_BASE}/pron/${pronSeg(lang)}.json`);
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      d = await resp.json();
    } else {
      d = await apiGet(`/api/pron_items?lang=${encodeURIComponent(lang)}`);
    }
  } catch (e) { return { error: String(e.message || e) }; }
  if (!d || d.error || !d.items) return { error: (d && d.error) || "no items" };
  pronPrepare(d);
  PRON.items[lang] = d;
  return d;
}

// clip urls; per item: k fails over n scoreable verdicts; column order: overall pass rate
function pronPrepare(d) {
  const base = d.clip_base || [];
  d.items.forEach((it) => {
    let n = 0, k = 0;
    it.r.forEach((v, j) => {
      if (!v) return;
      if (v[0] != null) { n++; if (v[0] === 0) k++; }
      if (v[4]) {
        const url = (base[j] || "") + v[4];
        v[4] = STATIC_SITE ? `${MEDIA_BASE}/${pronSeg(url)}` : url;
      }
    });
    it.n = n; it.k = k;
    it.q = (it.t[1] + " " + it.t.join("")).toLowerCase();
  });
  const rate = d.systems.map((_, j) => pronRate(d.items, j));
  d.cols = d.systems.map((_, j) => j)
    .sort((a, b) => (rate[b] == null ? -1 : rate[b]) - (rate[a] == null ? -1 : rate[a]) || d.systems[a].localeCompare(d.systems[b]));
}

function pronRate(items, j) {
  let n = 0, ok = 0;
  items.forEach((it) => { const v = it.r[j]; if (v && v[0] != null) { n++; ok += v[0]; } });
  return n ? (100 * ok) / n : null;
}
// how many of the listed items system j has a verdict on
const pronGraded = (items, j) => items.filter((it) => { const v = it.r[j]; return v && v[0] != null; }).length;

// item counts per language for the chips: the families coverage (any row of the set)
function pronCount(lang) {
  if (PRON.items[lang]) return PRON.items[lang].n_items;
  const c = FAM.data && FAM.data.coverage.find((x) => x.set === "homograph_clean" && x.lang === lang);
  return c ? c.n_items : null;
}

function renderPronLangs() {
  const box = $("#pron-langs");
  box.innerHTML = "";
  PRON_LANGS.forEach((l) => {
    const c = el("button", "lang-chip" + (PRON.lang === l ? " on" : ""), l);
    const n = pronCount(l);
    if (n != null) c.append(el("span", "fam-n", n.toLocaleString()));
    c.onclick = () => {
      if (PRON.lang === l) return;
      PRON.lang = l; PRON.shown = PRON_PAGE; PRON.open = null;
      pickLang(l);
      pronStop();
      syncUrl();
      renderPronItems();
    };
    box.append(c);
  });
  revealChip(box);
}

function bindPronControls() {
  const seg = (sel, key, attr) => $$(`${sel} button`).forEach((b) => {
    b.onclick = () => {
      PRON[key] = b.dataset[attr]; PRON.shown = PRON_PAGE; PRON.open = null;
      $$(`${sel} button`).forEach((x) => x.classList.toggle("on", x === b));
      syncUrl();
      drawPronTable();
    };
  });
  seg("#pron-sort-seg", "sort", "sort");
  seg("#pron-filter-seg", "filter", "filter");
  $$("#pron-mode-seg button").forEach((b) => {
    b.onclick = () => {
      if (PRON.mode === b.dataset.pm) return;
      PRON.mode = b.dataset.pm;
      syncUrl();
      window.renderPronunciation();
    };
  });
  let t = 0;
  $("#pron-search").addEventListener("input", (e) => {
    clearTimeout(t);
    t = setTimeout(() => {
      PRON.q = e.target.value.trim().toLowerCase(); PRON.shown = PRON_PAGE; PRON.open = null;
      syncUrl();
      drawPronTable();
    }, 150);
  });
}

// the item controls show PRON (an applied address sets it without a click)
function pronSyncControls() {
  $$("#pron-sort-seg button").forEach((b) => b.classList.toggle("on", b.dataset.sort === PRON.sort));
  $$("#pron-filter-seg button").forEach((b) => b.classList.toggle("on", b.dataset.filter === PRON.filter));
  const s = $("#pron-search");
  if (s.value.trim().toLowerCase() !== PRON.q) s.value = PRON.q;
}

// the address: prmode = the tab, prlang = the items' language, prsort, prfilter, prq = the
// word search; each left out at its default
function pronUrl(key, prop, dflt, valid) {
  urlState("pronunciation", key, () => (PRON[prop] === dflt ? null : PRON[prop]),
    (v) => {
      const x = v != null && valid(v) ? (prop === "q" ? v.trim().toLowerCase() : v) : dflt;
      if (x === PRON[prop]) return;
      if (prop === "lang") pronStop();
      PRON[prop] = x; PRON.shown = PRON_PAGE; PRON.open = null;
    });
}
urlSeg("pronunciation", "prmode", "#pron-mode-seg", "pm", PRON, "mode", "overview");
pronUrl("prlang", "lang", "en", (v) => PRON_LANGS.includes(v));
pronUrl("prsort", "sort", "fails", (v) => $$("#pron-sort-seg button").some((b) => b.dataset.sort === v));
pronUrl("prfilter", "filter", "all", (v) => $$("#pron-filter-seg button").some((b) => b.dataset.filter === v));
pronUrl("prq", "q", "", (v) => !!v.trim());

async function renderPronItems() {
  const ctl = $("#pron-item-controls"), table = $("#pron-table");
  if (STATIC_SITE && !MEDIA_BASE) {
    ctl.hidden = true;
    $("#pron-items-note").textContent = "";
    table.innerHTML = ""; $("#pron-items-legend").innerHTML = "";
    const miss = $("#pron-items-missing");
    miss.textContent = "Items and audio for this view are not published.";
    miss.hidden = false;
    return;
  }
  ctl.hidden = false;
  renderPronLangs();
  const lang = PRON.lang;
  if (!PRON.items[lang]) {
    table.innerHTML = "";
    table.append(el("div", "loading", `loading ${lang} items`));
  }
  const d = await pronLoad(lang);
  if (PRON.lang !== lang || STATE.view !== "pronunciation") return;
  renderPronLangs();
  if (d.error) {
    table.innerHTML = "";
    table.append(el("div", "empty-state", `no items for ${lang}: ${d.error}`));
    $("#pron-items-legend").innerHTML = ""; famNotShown($("#pron-items-missing"), []);
    return;
  }
  $("#pron-items-note").textContent =
    `Homographs · ${lang}: ${d.n_items.toLocaleString()} items, each a sentence asking for one reading of its ` +
    "homograph (bold; the intended reading under it). One mark = one system's draw-1 verdict: ● read as " +
    "intended, ✕ another reading, a faint dot = not scoreable by the instrument. Click a mark to play the clip and " +
    "see what the instrument heard. The header row is each system's pass rate over the items listed." +
    (d.items.some((it) => it.h)
      ? " “human” = how often the instrument hears the intended reading in real speech (held-out speakers, " +
        "assets/gop/bench_exc_loso_en_reading.json): a low number means a ✕ there may be the instrument's mistake."
      : "");
  famNotShown($("#pron-items-missing"), d.not_shown.filter((c) => sysShown(c.system)));
  drawPronTable();
}

// "0.69" (at the decimals of its interval) and "0.69 [0.61, 0.76], n 150" of a human accuracy [acc, lo, hi, n]
const pronHum = (h) => fmtCI(h[0], ciHw([h[1], h[2]]));
const pronHumLong = (h) => `${pronHum(h)} [${fmtIv([h[1], h[2]], ciHw([h[1], h[2]]), ", ")}], n ${h[3].toLocaleString()}`;

function pronFiltered(d) {
  let items = d.items;
  if (PRON.filter === "disagree") items = items.filter((it) => it.k > 0 && it.k < it.n);
  else if (PRON.filter === "allfail") items = items.filter((it) => it.n > 0 && it.k === it.n);
  if (PRON.q) items = items.filter((it) => it.q.includes(PRON.q));
  if (PRON.sort === "fails")
    items = items.slice().sort((a, b) => b.k - a.k || (b.n ? b.k / b.n : 0) - (a.n ? a.k / a.n : 0));
  else if (PRON.sort === "human")       // weakest instrument first: the intended reading's human accuracy
    items = items.slice().sort((a, b) => (a.h ? a.h[0] : 2) - (b.h ? b.h[0] : 2) || b.k - a.k);
  return items;
}

// "<reading> <label>" of a sense; en readings are IPA
function pronReading(d, wid) {
  const s = d.senses[wid];
  if (!s) return wid;
  const r = d.lang === "en" ? `/${s[0]}/` : s[0];
  return s[1] ? `${r} ${s[1]}` : r;
}

function drawPronTable() {
  const d = PRON.items[PRON.lang];
  const box = $("#pron-table");
  if (!d || d.error) return;
  pronStop();
  box.innerHTML = "";
  if (!d.systems.length) {
    box.append(el("div", "empty-state", `no system has a complete ${d.lang} folder yet`));
    $("#pron-items-legend").innerHTML = "";
    return;
  }
  const items = pronFiltered(d);
  // the systems of the scope (app.js sysShown), the compared ones first in compare order
  const shown = d.cols.filter((j) => sysShown(d.systems[j]));
  const first = STATE.compare.map((m) => d.systems.indexOf(m)).filter((j) => shown.includes(j));
  const cols = first.concat(shown.filter((j) => !first.includes(j)));
  PRON.cols = cols;
  const wrap = el("div", "pron-twrap");
  const tbl = el("table", "pron-table");
  const thead = el("thead");
  const h1 = el("tr"), h2 = el("tr", "pron-rate");
  h1.append(el("th", "pron-ihead", `${items.length.toLocaleString()} item${items.length !== 1 ? "s" : ""}`));
  h2.append(el("th", "pron-ihead", "pass rate"));
  cols.forEach((j) => {
    const th = el("th", "pron-sys");
    // long run names break after "_" (a header, not a code path)
    const nm = nameEl(d.systems[j]), parts = nm.textContent.split("_");
    nm.textContent = "";
    parts.forEach((p, i) => { if (i) nm.append("_", document.createElement("wbr")); nm.append(p); });
    th.append(nm);
    if (isCompared(d.systems[j])) {
      th.classList.add("cmp");
      th.prepend(el("b", "cmp-n", String(cmpIndex(d.systems[j]))), " ");
    }
    h1.append(th);
    const r = pronRate(items, j);
    h2.append(el("th", "pron-num", r == null ? "—" : `${fmtCI(r, binomHw(r, pronGraded(items, j)), 0)}%`));
  });
  h1.append(el("th", "pron-num", "fails"));
  h2.append(el("th"));
  thead.append(h1, h2);
  const tbody = el("tbody");
  items.slice(0, PRON.shown).forEach((it) => tbody.append(...pronRow(d, it, cols)));
  tbl.append(thead, tbody);
  wrap.append(tbl);
  box.append(wrap);
  if (!items.length) box.append(el("div", "empty-state pro-empty", "no item matches"));
  const left = items.length - PRON.shown;
  if (left > 0) {
    const more = el("button", "pron-more", `${Math.min(PRON_PAGE, left)} more`);
    more.append(el("span", "fam-n", `of ${left.toLocaleString()} left`));
    more.onclick = () => { PRON.shown += PRON_PAGE; drawPronTable(); };
    box.append(more);
  }
  legendKeys($("#pron-items-legend"), [
    { draw: (s) => s.append(svgEl("circle", { cx: 13, cy: 6, r: 4, fill: R_PRIMARY })), label: "read as intended" },
    { draw: (s) => s.append(stext("", 13, 10, "✕", { "text-anchor": "middle", fill: R_GOLD, "font-size": 12 })), label: "another reading" },
    { draw: (s) => s.append(svgEl("circle", { cx: 13, cy: 6, r: 4, fill: R_RULE })), label: "not scoreable" },
  ], d.systems);
}

function pronRow(d, it, cols) {
  const tr = el("tr");
  const th = el("th", "pron-item");
  const txt = el("span", "pron-text");
  txt.append(document.createTextNode(it.t[0]), el("b", null, it.t[1]), document.createTextNode(it.t[2]));
  const alt = it.alt.length ? " · also " + it.alt.map((w) => pronReading(d, w)).join(", ") : "";
  const reading = el("span", "pron-read", pronReading(d, it.w));
  reading.title = `intended ${it.w}${alt}`;
  th.title = it.id;
  th.append(txt, reading);
  if (it.h) {
    const hum = el("span", "pron-human", `human ${pronHum(it.h)}`);
    hum.title = `the instrument on real speech: the intended reading heard as intended ${pronHumLong(it.h)} ` +
      "(held-out speakers, 95% interval)";
    reading.append(hum);
  }
  tr.append(th);
  const rows = [tr];
  cols.forEach((j) => {
    const v = it.r[j];
    const td = el("td", "pron-c");
    const b = el("button", "pron-cell");
    const ok = v ? v[0] : undefined;
    b.append(el("span", "pron-m " + (ok === 1 ? "ok" : ok === 0 ? "bad" : "na"), ok === 0 ? "✕" : ""));
    b.title = `${sysName(d.systems[j])}: ` + (!v ? "no verdict" : ok == null ? "not scoreable" : ok ? "read as intended" : "another reading");
    if (!v) b.disabled = true;
    else b.onclick = () => pronClick(d, it, j, b, tr);
    if (PRON.open === `${it.id}|${j}`) b.classList.add("open");
    td.append(b);
    tr.append(td);
  });
  tr.append(el("td", "pron-num pron-fails", it.n ? `${it.k}/${it.n}` : "—"));
  if (PRON.open && PRON.open.startsWith(it.id + "|")) rows.push(pronDetail(d, it, +PRON.open.split("|")[1], cols.length));
  return rows;
}

// the line under a row: what the instrument heard against the intended reading
function pronDetail(d, it, j, ncol) {
  const v = it.r[j];
  const tr = el("tr", "pron-detail");
  const td = el("td");
  td.colSpan = ncol + 2;
  const [ok, inst, p, detail, url] = v;
  const pred = p == null ? it.w : p;      // null = the intended sense
  let heard;
  if (d.senses[pred]) heard = pronReading(d, pred);
  else if (/heard=(\S+)/.test(detail)) heard = detail.match(/heard=(\S+)/)[1];
  else heard = pred === "neither" ? "neither reading" : pred === "-" ? "—" : pred;
  td.append(el("b", null, sysName(d.systems[j])), document.createTextNode(ok == null
    ? " · not scoreable by the instrument"
    : ` · heard ${heard} vs intended ${pronReading(d, it.w)} · ${ok ? "read as intended" : "another reading"}`));
  const ev = [inst !== "na" && (PRON_INST[inst] || inst), detail && detail !== "-" && detail, !url && "no clip"].filter(Boolean);
  if (ev.length) td.append(el("span", "pron-ev", " · " + ev.join(" · ")));
  if (it.h || it.hw) {
    const hum = [it.hw && `“${it.t[1].toLowerCase()}” ${pronHumLong(it.hw)}`,
                 it.h && `this reading ${pronHumLong(it.h)}`].filter(Boolean);
    td.append(el("span", "pron-ev pron-hum-line", "the instrument on real speech (held-out speakers): " + hum.join(" · ")));
  }
  tr.append(td);
  return tr;
}

function pronClick(d, it, j, btn, tr) {
  const key = `${it.id}|${j}`;
  const url = it.r[j][4];
  if (PRON.playing === btn) { pronStop(); return; }   // a second click stops the clip
  pronStop();
  if (PRON.open !== key) {
    PRON.open = key;
    $$("#pron-table .pron-detail").forEach((n) => n.remove());
    $$("#pron-table .pron-cell.open").forEach((n) => n.classList.remove("open"));
    btn.classList.add("open");
    tr.after(pronDetail(d, it, j, PRON.cols.length));
  }
  if (!url) return;
  if (typeof stopAllAudio === "function") stopAllAudio();
  // one <audio> at a time: a fresh element per clip, its events touch only its own cell
  const a = new Audio(url);
  const done = () => {
    btn.classList.remove("playing");
    if (PRON.audio === a) { PRON.audio = null; PRON.playing = null; }
  };
  a.onended = done; a.onpause = done; a.onerror = done;
  PRON.audio = a; PRON.playing = btn;
  btn.classList.add("playing");
  a.play().catch(done);
}

function pronStop() {
  const a = PRON.audio, b = PRON.playing;
  PRON.audio = null; PRON.playing = null;
  if (a) { a.pause(); a.removeAttribute("src"); a.load(); }
  if (b) b.classList.remove("playing");
}

bindPronControls();
bindChartResize("#pron-chart", () => STATE.view === "pronunciation" && PRON.mode === "overview",
  () => !!FAM.data, () => drawPronPanels());
