/* ============================================================
   ZTTS3 · Eval — reading families (RESULTS_CONDITIONS.md Parts 1 and 3, and the
   families read from their scorers' per-item files: irregular … stylechan)
   Reads /api/families (scripts/results_doc/build_families.py). One family at a
   time: a row chart of its systems on one language and metric (● pass@1 or the
   mean with its 95% item-bootstrap CI; ○ pass@k and | pass^k when a system is
   drawn more than once; fail % in the right margin), plus the family's extra:
   the normalizer Δ chart (entityx, norm), the per-case table (normcase,
   instead of a chart), the per-class heat strip (nsw) and the per-item draw
   split of 3-draw families. The `discreteness` chip compares all-or-nothing
   mastery with draw noise across families; the `coverage` chip draws the
   folder-state matrix of every family set × language × system.
   Only complete folders carry numbers; every other folder a system runs is
   named under the chart with its state, never left as a silent gap.
   Depends on app.js globals ($, el, svgEl, STATE, sysName, sysColor, isZyphra,
   condNote, labelWidth, lerpColor) and the chart kit (chart_common.js).
   ============================================================ */
"use strict";

const F_SURF = "#fafaf9";           // --surface: the hollow marks' fill
const FAM_MIN_N = 100;              // rows resting on fewer items are greyed
const FAM_DISCRETENESS = "discreteness"; // 3-draw bimodality & pairwise order violation
const FAM_COVERAGE = "coverage";         // the last family chip: the folder-state matrix
// value-axis bounds per unit; a computed domain never leaves them
const FAM_BOUNDS = { "%": [0, 100], "×100": [0, 100], "0–5": [0, 5], "1–5": [1, 5] };

const FAM = { data: null, fam: null, lang: null, metric: null, pin: null, discMode: "hist" };
const FAM2 = { pin: null };         // the extra chart keeps its own pin

const famTipKit = makeTip("#fam-chart", "#fam-tip");
const famFocus = makeFocus("#fam-chart", { dim: "0.15" });
const famBind = makeBind((n) => famFocus(n), famTipKit, FAM, (r) => r.tip);
const famTipKit2 = makeTip("#fam-chart2", "#fam-tip2");
const famFocus2 = makeFocus("#fam-chart2", { dim: "0.15" });
const famBind2 = makeBind((n) => famFocus2(n), famTipKit2, FAM2, (r) => r.tip);
cmpChart("#fam-chart");
cmpChart("#fam-chart2");

// A mark that opens a system's items in the drawer (app.js openDrawer), the main sets'
// pattern: hover (or keyboard focus) focuses the system and shows `rec.tip`, a click / tap
// / Enter / Space opens the drawer. `focus`/`tip`/`state` are the chart's own (its pin is
// restored on leave).
function famOpenBind(elm, name, rec, focus, tip, state, open) {
  elm.style.cursor = "pointer";
  elm.setAttribute("tabindex", "0");
  elm.setAttribute("role", "button");
  elm.setAttribute("aria-label", `${sysName(name)} — open its items`);
  const go = () => { tip.hide(); focus(state.pin); open(); };
  elm.addEventListener("mouseenter", (ev) => { focus(name); if (rec && rec.tip) tip.show(rec.tip, ev); });
  elm.addEventListener("mousemove", (ev) => { if (rec && rec.tip) tip.show(rec.tip, ev); });
  elm.addEventListener("mouseleave", () => { focus(state.pin); tip.hide(); });
  elm.addEventListener("focus", () => focus(name));
  elm.addEventListener("blur", () => focus(state.pin));
  elm.addEventListener("click", (ev) => { ev.stopPropagation(); go(); });
  elm.addEventListener("keydown", (ev) => {
    if (ev.key !== "Enter" && ev.key !== " ") return;
    ev.preventDefault();
    go();
  });
}
const famOpen = (elm, name, rec, set, lang) =>
  famOpenBind(elm, name, rec, famFocus, famTipKit, FAM, () => openDrawer(name, set, lang));

const famEsc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const famFamily = () => FAM.data.families.find((f) => f.key === FAM.fam);
const famMetric = (f) => f.metrics.find((m) => m.key === FAM.metric) || f.metrics[0] || null;
// nsw form accuracy is graded in English only (RESULTS_CONDITIONS.md table 2)
const famLangs = (f, m) => (m && m.key === "form" ? ["en"] : f.langs);
const famCov = (pred) => FAM.data.coverage.filter(pred);
// the set a metric is graded on (stylechan: one set per condition)
const famSet = (f, m) => (m && m.set) || f.set;
const famSelf = () => FAM.fam === FAM_COVERAGE || FAM.fam === FAM_DISCRETENESS;

function famScored(f) {
  if (f.key === "normcase") return Object.keys(f.cases || {}).length;
  return new Set(f.cells.map((c) => c.system)).size;
}

// a value at the decimals of its 95% interval (hw); with none known, at the unit's former
// format (2 decimals on a MOS scale, else 1)
function famFmt(v, m, hw) {
  return fmtCI(v, hw, m.unit === "0–5" || m.unit === "1–5" ? 2 : 1);
}
// the items behind a cell: its n, else the folder's item count (coverage)
function famItems(f, r) {
  if (r.n != null) return r.n;
  const c = (FAM.data.coverage || []).find((x) => x.family === f.key && x.lang === r.lang && x.system === r.system);
  return c ? c.n_items : null;
}
// hw of a cell's value: its own 95% CI; without one (homograph item accuracy, the
// nonverbal means) a % share's binomial hw over the folder's items, MOS / similarity from
// the per-utterance SD (chart_common HW_SD, Clean); NVMOS and WER here: unknown
function famHw(f, r, m) {
  const h = ciHw(r.ci);
  if (h != null) return h;
  const n = famItems(f, r);
  if (m.binary) return binomHw(r.value, n);
  const key = { mos: "sota_mos", spk: "spk" }[m.key];
  return key && n ? hwFor(key, { task: "clean", n }) : null;
}
// fail % is a share of the item draws: binomial
const famFailHw = (f, r) => binomHw(r.fail_pct, (famItems(f, r) || 0) * (r.k || 1));
const famUnit = (m) => (m.unit === "%" ? "%" : "");
// discreteness estimates at the decimals of their own 95% CI (`dflt` when there is none);
// a share over the n items without one: binomial
const famCiFmt = (v, ci, dflt) => fmtCI(v, ciHw(ci), dflt);
const famSigned = (v, ci, dflt) => (v >= 0 ? "+" : "") + famCiFmt(v, ci, dflt);
const famShare = (v, n) => fmtCI(v, binomHw(v, n), 1);

// the reason a folder the system runs has no number
function famWhy(c) {
  if (c.state === "partial") return `partly generated ${c.n_wavs}/${c.n_items}`;
  if (c.state === "unscored") return "not scored";
  if (c.state === "missing") return "not generated";
  return "no value for this metric";
}

// ---------------------------------------------------------------------------
function ensureFam() {
  return ensureCache(FAM, "/api/families", (d) => !!(d.families && d.families.length));
}

// keep the picks valid: a family with scored systems first, its first metric, and
// the language with the most charted systems (ties: en first, then pill order)
function famDefaultFam() {
  const fams = FAM.data.families;
  return (fams.find((f) => famScored(f) > 0) || fams[0]).key;
}
function famDefaultLang(f) {
  const langs = famLangs(f, famMetric(f));
  const n = (l) => new Set(f.cells.filter((c) => c.lang === l && c.metric === FAM.metric).map((c) => c.system)).size;
  let best = null, bestN = 0;
  const order = langs.includes("en") ? ["en", ...langs.filter((l) => l !== "en")] : langs;
  order.forEach((l) => { const k = n(l); if (k > bestN) { best = l; bestN = k; } });
  return best || (f.key === "normcase" ? "en" : order[0]) || null;
}
function famPick() {
  if (!famSelf() && !FAM.data.families.some((f) => f.key === FAM.fam)) FAM.fam = famDefaultFam();
  if (famSelf()) return;
  const f = famFamily();
  if (!f.metrics.some((m) => m.key === FAM.metric)) FAM.metric = f.metrics.length ? f.metrics[0].key : null;
  // the language picked last in any view (app.js adoptLang), then a stale pick
  const al = adoptLang(FAM.lang, famLangs(f, famMetric(f)));
  if (al !== FAM.lang) { FAM.lang = al; FAM.pin = null; syncUrl(); }
  if (!famLangs(f, famMetric(f)).includes(FAM.lang)) FAM.lang = famDefaultLang(f);
}

window.renderFamilies = async function () {
  const chart = $("#fam-chart");
  const ok = await ensureFam();
  if (!ok) {
    famClear();
    chart.append(el("div", "loading", "no families cache — run scripts/results_doc/build_families.py"));
    $("#fam-families").innerHTML = ""; $("#fam-langs").hidden = true; $("#fam-metric-seg").hidden = true;
    $("#fam-question").textContent = ""; $("#fam-source").innerHTML = "";
    return;
  }
  famPick();
  famDraw();
};

function famDraw() {
  famClear();
  renderFamChips();
  renderFamLangs();
  renderFamMetrics();
  famHead();
  if (FAM.fam === FAM_COVERAGE) drawFamCoverage();
  else if (FAM.fam === FAM_DISCRETENESS) drawFamDiscreteness();
  else drawFamFamily();
  famSource();
}

function famClear() {
  const chart = $("#fam-chart");
  chart.querySelectorAll(":scope > :not(.bins-tip)").forEach((n) => n.remove());
  $("#fam-tip").hidden = true;
  chart.style.overflow = "visible";
  $("#fam-legend").innerHTML = "";
  $("#fam-legend2").innerHTML = "";
  famMissing($("#fam-missing"), []);
  const extra = $("#fam-extra");
  extra.hidden = true;
  $("#fam-chart2").querySelectorAll(":scope > :not(.bins-tip)").forEach((n) => n.remove());
  $("#fam-tip2").hidden = true;
  $("#fam-chart2").style.overflow = "visible";
  famMissing($("#fam-missing2"), []);
}

// ---- controls -------------------------------------------------------------
// the family chips, by what they measure; a family of the payload not listed here goes in
// a trailing "other" group
const FAM_GROUPS = [
  ["text normalization", ["entityx", "norm", "normcase", "nsw"]],
  ["pronunciation", ["homograph", "joyo", "irregular", "pseudoword", "phoneseq", "namepron"]],
  ["length and repetition", ["longform", "oration", "lengthsweep", "repetition"]],
  ["expression and prompts", ["emotion", "nonverbal", "punctprosody", "stylechan"]],
  ["across families", [FAM_DISCRETENESS, FAM_COVERAGE]],
];
function renderFamChips() {
  const box = $("#fam-families");
  box.innerHTML = "";
  const chip = (key, label, n, title) => {
    const c = el("button", "lang-chip" + (FAM.fam === key ? " on" : "") + (n === 0 ? " fam-none" : ""), label);
    if (n != null) c.append(el("span", "fam-n", String(n)));
    c.title = title;
    c.onclick = () => {
      FAM.fam = key; FAM.lang = null; FAM.metric = null; FAM.pin = null; FAM2.pin = null;
      famPick(); syncUrl(); famDraw();
    };
    return c;
  };
  const fams = new Map(FAM.data.families.map((f) => [f.key, f]));
  const listed = new Set(FAM_GROUPS.flatMap(([, keys]) => keys));
  const nDisc = (FAM.data.discreteness && FAM.data.discreteness.bimodality || []).length;
  FAM_GROUPS.concat([["other", FAM.data.families.map((f) => f.key).filter((k) => !listed.has(k))]])
    .forEach(([name, keys]) => {
      const chips = keys.map((k) => {
        if (k === FAM_DISCRETENESS)
          return nDisc > 0 ? chip(k, "draw consistency", nDisc, "all-or-nothing mastery vs draw noise over the 3-draw families, and order violations between paired systems") : null;
        if (k === FAM_COVERAGE) return chip(k, "coverage", null, "which folders are generated and scored");
        const f = fams.get(k);
        return f ? chip(k, f.title, famScored(f), `${f.question} (${f.key})`) : null;
      }).filter(Boolean);
      if (!chips.length) return;
      const g = el("div", "fam-group");
      const row = el("div", "bins-langs fam-group-chips");
      row.append(...chips);
      g.append(el("span", "fam-group-lab", name), row);
      box.append(g);
      revealChip(row);
    });
}

function renderFamLangs() {
  const box = $("#fam-langs");
  box.innerHTML = "";
  const f = famSelf() ? null : famFamily();
  const m = f && famMetric(f);
  const langs = f && f.key !== "normcase" ? famLangs(f, m) : [];
  box.hidden = langs.length < 2;
  if (box.hidden) return;
  langs.forEach((l) => {
    const n = new Set(f.cells.filter((c) => c.lang === l && c.metric === m.key).map((c) => c.system)).size;
    const c = el("button", "lang-chip" + (FAM.lang === l ? " on" : "") + (n ? "" : " fam-none"), l);
    c.append(el("span", "fam-n", String(n)));
    c.onclick = () => { FAM.lang = l; FAM.pin = null; pickLang(l); syncUrl(); famDraw(); };
    box.append(c);
  });
  revealChip(box);
}

function renderFamMetrics() {
  const seg = $("#fam-metric-seg");
  seg.innerHTML = "";
  if (FAM.fam === FAM_DISCRETENESS) {
    seg.hidden = false;
    [["hist", "draw split"], ["icc", "ICC ρ"], ["order", "order violations"]].forEach(([k, lab]) => {
      const b = el("button", k === FAM.discMode ? "on" : "", lab);
      b.onclick = () => { FAM.discMode = k; FAM.pin = null; syncUrl(); famDraw(); };
      seg.append(b);
    });
    revealChip(seg);
    return;
  }
  const f = FAM.fam === FAM_COVERAGE ? null : famFamily();
  seg.hidden = !f || f.metrics.length < 2;
  if (seg.hidden) return;
  f.metrics.forEach((m) => {
    const b = el("button", m.key === FAM.metric ? "on" : "", m.label);
    b.onclick = () => { FAM.metric = m.key; FAM.lang = null; FAM.pin = null; famPick(); syncUrl(); famDraw(); };
    seg.append(b);
  });
  revealChip(seg);
}

function famHead() {
  const note = $("#fam-note"), q = $("#fam-question");
  note.innerHTML = "";
  if (FAM.fam === FAM_COVERAGE) {
    note.textContent =
      "One square = one folder: a family set × language × system. Filled = generated and scored " +
      "over ≥ 98% of the set's items; outlined = generated, not (re)scored yet; hatched = partly " +
      "generated; faint = not generated; empty = the system does not run that set or language. " +
      "Only filled folders have numbers in the family charts; click a filled square to open its items.";
    q.hidden = true;
    return;
  }
  if (FAM.fam === FAM_DISCRETENESS) {
    note.textContent = {
      hist: "One bar = one system on one 3-draw family (pooled over its languages): the share of items " +
        "right in no draw, in some draws, and in every draw. Dashed ticks = where the never and every-draw " +
        "shares would sit if every item had the same pass rate (Binomial null). More mass outside the " +
        "ticks = errors stick to specific items rather than to draw noise.",
      icc: "One row = one system on one 3-draw family: ● intraclass correlation ρ of the per-item draws with " +
        "its 95% item-bootstrap interval. ρ = 0: every item equally likely right (draw noise); ρ = 1: each " +
        "item is right in every draw or in none.",
      order: "One row = one pair of systems on one family, weaker → stronger by pass@1: ● the share of " +
        "items the weaker system gets right more often among the items where the two differ, with its 95% " +
        "item-bootstrap interval. 0% = the stronger system is at least as good on every item. Pairs: same " +
        "recipe at two sizes, with vs without the text normalizer, then every other pair.",
    }[FAM.discMode];
    q.hidden = true;
    return;
  }
  const f = famFamily();
  if (f.scorer) {
    note.textContent =
      "One row = one system on the picked family, language and metric: ● the item mean with its 95% " +
      "interval (item bootstrap, 10,000 resamples), one draw per item. Items the scorer could not " +
      "measure are left out of n; fail % (when the scorer reports it) is the share of runaway, " +
      "truncated, empty or WER > 50% generations. Click a row to open that system's items: each " +
      "item's grade, what it asked for and what the scorer measured, with the clip.";
  } else {
    note.append(
      "One row = one system on the picked family, language and metric: ● the estimate with its 95% " +
      "interval (item bootstrap). Failure rule: a generation that is missing, runs away, stops at its " +
      "length cap or transcribes empty counts as wrong on a binary metric and as WER_CLIP 100; fail % " +
      "on the right is the share of such (item, draw) pairs. Up to 3 draws per item (pass@1 = mean " +
      "per-draw pass rate; a deterministic system has one). Differences under the pre-registered " +
      `${FAM.data.mde_points} points are not resolvable on binary metrics. `);
    note.append(
      `${f.key === "normcase" ? "Click a system's name" : "Click a row"} to open that system's items: ` +
      "each item's verdict, what it asked for and what the scorer heard, with the clip. ");
    // chart_common linkifyRepo links the file (the repository is private: members only)
    note.append("Per-table detail: ", el("code", null, "RESULTS_CONDITIONS.md"), " in the ZTTS3-Eval repository.");
  }
  q.hidden = false;
  q.innerHTML = "";
  q.append(el("b", null, f.title + ". "), f.question);
}

function famSource() {
  const d = FAM.data, src = $("#fam-source"), f = famSelf() ? null : famFamily();
  const body = FAM.fam === FAM_COVERAGE
    ? "folder states from results/&lt;system&gt;/&lt;set&gt;/&lt;lang&gt;: wavs/*.wav against the set's items, and the family's score file of draw 1 (≥ 98% = generated / scored)"
    : FAM.fam === FAM_DISCRETENESS
    ? "per-item draw outcomes of the complete 3-draw folders (utils/discreteness.py) · 95% intervals from an item bootstrap (4,000 resamples, seeded)"
    : f.scorer
    ? `per-item scores of ${famEsc(f.scorer)} (&lt;leaf&gt;/${famEsc(f.key)}.txt) · 95% percentile intervals from an item bootstrap (10,000 resamples) · only folders generated and scored over ≥ 98% of their items are drawn`
    : "the RESULTS_CONDITIONS.md tables re-read per item from each folder's score files, failure rule applied per folder · " +
      "95% percentile intervals from an item bootstrap (10,000 resamples) · only folders generated and scored over ≥ 98% of their items are drawn";
  src.innerHTML = `<span><b>Data:</b> ZTTS3-Eval · families.json (scripts/results_doc/build_families.py, ${famEsc(d.generated)}) · ${body}.</span>` +
    `<span class="lic">CC BY</span>`;
}

// "not shown: <system> (<reason>), …" under a chart; [] hides the line
function famMissing(box, items) {
  box.innerHTML = "";
  box.hidden = !items.length;
  if (!items.length) return;
  box.append(el("b", null, "not shown: "), items.map(([s, why]) => `${s} (${why})`).join(", "));
}

// "not shown: …" for coverage records ({system, state, n_wavs, n_items}): a system that
// was started but not finished is named with the reason; the systems never run on this
// set are only counted (their names on hover), so the line stays one line
function famNotShown(box, cov) {
  box.innerHTML = "";
  box.hidden = !cov.length;
  if (!cov.length) return;
  const started = cov.filter((c) => c.state !== "missing");
  const notRun = cov.filter((c) => c.state === "missing");
  box.append(el("b", null, "not shown: "), started.map((c) => `${sysName(c.system)} (${famWhy(c)})`).join(", "));
  if (notRun.length) {
    const more = el("span", "not-run", `${started.length ? "; " : ""}${notRun.length} ` +
      `${notRun.length === 1 ? "system" : "systems"} not run on this set`);
    more.title = notRun.map((c) => sysName(c.system)).join(", ");
    box.append(more);
  }
}

// ---- scales -----------------------------------------------------------------
function famNice(span) {
  const raw = Math.max(span, 1e-6) / 5, p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
// [lo, hi, step]: binary metrics end at 100 (every item right), error rates start at 0
function famDomain(vals, m) {
  const [b0, b1] = FAM_BOUNDS[m.unit] || [-Infinity, Infinity];
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (m.binary) hi = b1;
  if (!m.higher) lo = Math.max(b0, 0);
  const step = famNice(hi - lo || 1);
  lo = Math.max(b0, Math.floor(lo / step) * step);
  hi = Math.min(b1, Math.ceil(hi / step - 1e-9) * step);
  if (hi <= lo) hi = lo + step;
  return [lo, hi, step];
}
function famTicks(lo, hi, step) {
  const out = [];
  for (let i = 0; lo + i * step <= hi + step * 1e-6; i++) out.push(+(lo + i * step).toFixed(6));
  return out;
}
const famTickTxt = (t, step) => (step < 1 ? t.toFixed(step < 0.1 ? 2 : 1) : String(Math.round(t)));

// Row charts: a label column left of the marks, or, on a narrow chart, each system's
// name on its own line above its marks, so a phone keeps the plot instead of a label
// column wider than the screen. `off` = the marks' offset from the row top.
const FAM_STACK_W = 560;
function famRowLayout(chart, labels) {
  const lw = labelWidth(chart, "series-lab", labels);
  if (chart.clientWidth > 0 && chart.clientWidth < FAM_STACK_W)
    return { stack: true, ml: 10, rowH: 44, off: 31, floor: 300 };
  return { stack: false, ml: Math.max(80, lw + 20), rowH: 26, off: 13, floor: 420 };
}
// hover title: `title` (a condition note) or the label itself, which a stacked label
// longer than the phone needs, since it is cut at the edge
function famRowLabel(L, top, text, title) {
  const t = L.stack
    ? stext("series-lab", L.ml, top + 12, text, { "text-anchor": "start", "dominant-baseline": "middle", fill: R_INK })
    : stext("series-lab", L.ml - 10, top + L.off, text, { "text-anchor": "end", "dominant-baseline": "middle", fill: R_INK });
  const tt = svgEl("title", {});
  tt.textContent = title || text;
  t.append(tt);
  return t;
}

// ---- the family chart -------------------------------------------------------
function drawFamFamily() {
  const f = famFamily(), m = famMetric(f), chart = $("#fam-chart");
  if (f.key === "normcase") { drawFamCases(f); return; }
  const rows = f.cells.filter((c) => c.lang === FAM.lang && c.metric === m.key && sysShown(c.system))
    .sort((a, b) => (m.higher ? b.value - a.value : a.value - b.value) || a.system.localeCompare(b.system));
  const shown = new Set(rows.map((r) => r.system));
  famNotShown($("#fam-missing"), famCov((c) => c.family === f.key && c.set === famSet(f, m) && c.lang === FAM.lang
    && c.state !== "n/a" && !shown.has(c.system) && sysShown(c.system)));
  if (!rows.length) {
    chart.append(el("div", "empty-state", `No ${f.key} folder in ${FAM.lang} is generated and scored yet` +
      (f.metrics.length > 1 ? ` for ${m.label}.` : ".")));
  } else {
    drawFamRows(chart, f, m, rows);
  }
  if ((f.key === "entityx" || f.key === "norm") && FAM.lang === "en") drawFamPairs(f);
  else if (f.key === "nsw") drawFamClasses(f);
  else if (f.discreteness && f.discreteness.bimodality) {
    const bm = f.discreteness.bimodality.filter((b) => b.lang === FAM.lang && sysShown(b.system));
    if (bm.length) drawFamBimodInline(f, bm);
  }
}

function famRowTip(r, m) {
  const u = famUnit(m), ci = r.ci ? ` · 95% CI [${famFmt(r.ci[0], m, r.hw)}, ${famFmt(r.ci[1], m, r.hw)}]` : "";
  const multi = r.pass_at_k != null
    ? `<br>pass@${r.k} <b>${famFmt(r.pass_at_k, m, ciHw(r.pass_at_k_ci))}${u}</b> · pass^${r.k} <b>${famFmt(r.pass_all_k, m, ciHw(r.pass_all_k_ci))}${u}</b>` : "";
  const meta = [r.n != null ? `n ${r.n.toLocaleString()}` : null,
    r.k != null ? `${r.k} draw${r.k !== 1 ? "s" : ""}` : null,
    r.fail_pct != null ? `fail ${fmtCI(r.fail_pct, r.failHw, 1)}%` : null].filter(Boolean).join(" · ");
  const note = condNote(r.system);
  return `<span class="sw" style="background:${sysColor(r.system)}"></span><b>${famEsc(sysName(r.system))}</b> · ${r.lang}<br>` +
    `${m.label} <b>${famFmt(r.value, m, r.hw)}${u}</b>${ci}${multi}` +
    (meta ? `<br><span class="meta">${meta}</span>` : "") +
    (note ? `<br><span class="meta">${famEsc(note)}</span>` : "");
}

function drawFamRows(chart, f, m, rows) {
  // the real-speech reference: human NVMOS (nonverbal), or how often the paired human
  // recordings are told apart by the same acoustic test (stylechan whisper / shout)
  const ceil = m.key === "nvmos" && f.ceiling ? f.ceiling[FAM.lang] : m.ceiling != null ? m.ceiling : null;
  const ceilTxt = m.ceiling_label || (m.key === "nvmos" ? "real speech (human recordings)" : "real speech (human recordings, EARS)");
  const multi = rows.some((r) => r.pass_at_k != null);
  rows.forEach((r) => { r.hw = famHw(f, r, m); r.failHw = famFailHw(f, r); });
  const vals = [];
  rows.forEach((r) => {
    vals.push(r.value);
    if (r.ci) vals.push(r.ci[0], r.ci[1]);
    if (r.pass_at_k != null) vals.push(r.pass_at_k, r.pass_all_k);
  });
  if (ceil != null) vals.push(ceil);
  const [lo, hi, step] = famDomain(vals, m);

  const names = rows.map((r) => sysName(r.system));
  const fails = rows.map((r) => (r.fail_pct != null ? `fail ${fmtCI(r.fail_pct, r.failHw, 1)}%` : ""));
  const failW = labelWidth(chart, "axis-txt", fails.concat(["fail 0.0%"]));
  // the values sit in one right-aligned column (headed by the metric) before the fail column
  const valW = labelWidth(chart, "axis-txt", rows.map((r) => famFmt(r.value, m, r.hw) + famUnit(m)).concat([m.label]));
  const L = famRowLayout(chart, names), ml = L.ml, rowH = L.rowH;
  const mr = valW + failW + 34;
  // the column headings need a line above the first row
  const mt0 = ceil != null ? 30 : 12, mt = mt0 < 16 ? mt0 + 16 : mt0;
  const mdeH = m.binary ? 26 : 0, mb = 46 + mdeH;
  const W = chartWidth(chart, L.floor, ml + mr), plotW = W - ml - mr;
  const H = mt + rows.length * rowH + mb;
  const x = linMap(lo, hi, ml, ml + plotW);
  const y0 = mt, y1 = mt + rows.length * rowH;
  const svg = newSvg(W, H);
  const xv = W - 4 - failW - 12;   // the value column's right edge
  svg.append(stext("axis-txt", xv, mt - 6, m.label, { "text-anchor": "end", fill: R_MUT }));
  if (fails.some(Boolean)) svg.append(stext("axis-txt", W - 4, mt - 6, "fail", { "text-anchor": "end", fill: R_MUT }));

  const ticks = famTicks(lo, hi, step);
  const k = tickStride(x(lo + step) - x(lo), labelWidth(chart, "axis-txt", ticks.map((t) => famTickTxt(t, step))));
  ticks.forEach((t, i) => {
    svg.append(svgEl("line", { class: i === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    if (i % k === 0) svg.append(stext("axis-txt", x(t), y1 + 15, famTickTxt(t, step), { "text-anchor": "middle" }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6,
    `${m.label}${m.unit === "%" ? " (%)" : ` (${m.unit})`} — ${m.higher ? "higher" : "lower"} is better`, W));

  // the pre-registered minimum resolvable difference, as a length at the axis origin
  if (m.binary) {
    const by = y1 + 30, bx = x(lo), bx2 = x(lo + FAM.data.mde_points);
    svg.append(svgEl("path", { d: `M${bx} ${by - 5} V${by} H${bx2} V${by - 5}`, fill: "none", stroke: R_MUT, "stroke-width": 1.2 }));
    svg.append(stext("axis-txt", bx2 + 6, by - 2, `${FAM.data.mde_points}-point minimum resolvable difference`,
      { "text-anchor": "start", "dominant-baseline": "middle" }));
  }

  // the human recordings (nonverbal NVMOS): the real-speech reference
  if (ceil != null) {
    svg.append(svgEl("line", { x1: x(ceil), y1: y0 - 6, x2: x(ceil), y2: y1, stroke: R_GREEN, "stroke-width": 1.5, "stroke-dasharray": "5 4" }));
    // kept over the plot, clear of the column headings
    const lab = `${ceilTxt} ${famFmt(ceil, m, null)}${famUnit(m)}`, w = labelWidth(chart, "axis-txt", [lab]);
    svg.append(stext("axis-txt", Math.max(ml + w / 2, Math.min(x(ceil), ml + plotW - w / 2)), y0 - 12, lab,
      { "text-anchor": "middle", fill: R_GREEN }));
  }

  rows.forEach((r, i) => {
    const yi = mt + i * rowH + L.off;
    rowBand(svg, i, 0, mt + i * rowH + rowH / 2, W, rowH);
    const small = r.n != null && r.n < FAM_MIN_N;
    const col = small ? R_MID : sysColor(r.system);
    r.tip = famRowTip(r, m);
    const g = mark(svgEl("g", small ? { opacity: 0.5 } : {}), r.system);
    if (r.ci) g.append(svgEl("line", { x1: x(r.ci[0]), y1: yi, x2: x(r.ci[1]), y2: yi, stroke: R_MID, "stroke-width": 2 }));
    if (r.pass_all_k != null)
      g.append(svgEl("line", { x1: x(r.pass_all_k), y1: yi - 6, x2: x(r.pass_all_k), y2: yi + 6, stroke: col, "stroke-width": 2 }));
    if (r.pass_at_k != null)
      g.append(svgEl("circle", { cx: x(r.pass_at_k), cy: yi, r: 4.5, fill: F_SURF, stroke: col, "stroke-width": 1.5 }));
    g.append(svgEl("circle", { class: "dot", cx: x(r.value), cy: yi, r: 4.5, fill: col }));
    g.append(stext("axis-txt", xv, yi, famFmt(r.value, m, r.hw) + famUnit(m), { "text-anchor": "end", "dominant-baseline": "middle", fill: R_MUT }));
    if (fails[i]) g.append(stext("axis-txt", W - 4, yi, fails[i], { "text-anchor": "end", "dominant-baseline": "middle", fill: R_MUT }));
    g.append(famRowLabel(L, mt + i * rowH, names[i], condNote(r.system)));
    svg.append(g);
    const band = svgEl("rect", { x: 0, y: mt + i * rowH, width: W, height: rowH, fill: "transparent" });
    famOpen(band, r.system, r, famSet(f, m), FAM.lang);
    svg.append(band);
  });
  chart.append(svg);
  if (FAM.pin) famFocus(FAM.pin);

  const anyCi = rows.some((r) => r.ci);
  const keys = [{ glyph: anyCi ? "ci" : "dot", label: anyCi ? `${m.label} with its 95% interval` : `${m.label} (point value, no interval)` }];
  if (multi) keys.push({ glyph: "ring", label: "pass@k — right in at least one of the k draws" },
    { glyph: "tick", label: "pass^k — right in every draw" });
  if (rows.some((r) => isZyphra(r.system))) keys.push(LEGEND.zyphra);
  if (rows.some((r) => r.n != null && r.n < FAM_MIN_N))
    keys.push({ draw: (s) => s.append(svgEl("circle", { cx: 13, cy: 6, r: 4.5, fill: R_MID, opacity: 0.5 })),
      label: `fewer than ${FAM_MIN_N} items` });
  if (ceil != null)
    keys.push(LEGEND.real(m.key === "nvmos" ? "real speech: NVMOS of the human recordings"
      : "real speech: paired human recordings (EARS), the share the same test tells apart from neutral speech"));
  legendKeys($("#fam-legend"), keys, rows.map((r) => r.system));
}

// ---- extras -------------------------------------------------------------------
function famExtra(title, note) {
  $("#fam-extra").hidden = false;
  $("#fam-extra-title").textContent = title;
  $("#fam-extra-note").textContent = note;
  return $("#fam-chart2");
}

// entityx / norm: the same system with and without the NeMo text normalizer. A pair
// is a roster system `<x>_notn` / `<x>-notn_<y>` and its normalizer twin.
function drawFamPairs(f) {
  const chart = famExtra("With vs without the text normalizer",
    "One row = one pair: Δ pass@1 in points (with the NeMo normalizer − without), paired by item over " +
    "per-item draw means, 95% bootstrap CI; p = exact McNemar on draw 1." +
    (f.key === "norm" ? " Written channel." : ""));
  const rows = f.pairs.filter((p) => sysShown(p.tn) && sysShown(p.notn)).sort((a, b) => b.value - a.value);
  const roster = FAM.data.roster.map((s) => s.name);
  const missing = [];
  roster.forEach((notn) => {
    const tn = notn.replace(/[_-]notn(?=_|$)/, "");
    if (tn === notn || !roster.includes(tn) || !sysShown(tn) || !sysShown(notn)
      || rows.some((p) => p.tn === tn && p.notn === notn)) return;
    const why = [tn, notn].map((s) => famCov((c) => c.family === f.key && c.lang === "en" && c.system === s)[0])
      .filter((c) => c && c.state !== "complete").map((c) => `${sysName(c.system)} ${famWhy(c)}`);
    missing.push([`${sysName(tn)} − ${sysName(notn)}`, why.join(", ") || "no paired items"]);
  });
  famMissing($("#fam-missing2"), missing);
  if (!rows.length) { chart.append(el("div", "empty-state", "No pair has both folders generated and scored yet.")); return; }

  const labels = rows.map((p) => `${sysName(p.tn)} − ${sysName(p.notn)}`);
  const vtxt = rows.map((p) => `${p.value >= 0 ? "+" : ""}${fmtCI(p.value, ciHw(p.ci), 1)}`);
  const L = famRowLayout(chart, labels), ml = L.ml, rowH = L.rowH;
  const mr = labelWidth(chart, "axis-txt", vtxt) + 20;
  const mt = 12, mb = 46;
  const W = chartWidth(chart, L.floor, ml + mr), plotW = W - ml - mr;
  const H = mt + rows.length * rowH + mb;
  const vals = [0];
  rows.forEach((p) => vals.push(p.value, p.ci[0], p.ci[1]));
  const step = famNice(Math.max(...vals) - Math.min(...vals));
  const lo = Math.floor(Math.min(...vals) / step) * step, hi = Math.ceil(Math.max(...vals) / step) * step;
  const x = linMap(lo, hi, ml, ml + plotW);
  const y0 = mt, y1 = mt + rows.length * rowH;
  const svg = newSvg(W, H);
  const ticks = famTicks(lo, hi, step);
  const k = tickStride(x(lo + step) - x(lo), labelWidth(chart, "axis-txt", ticks.map((t) => famTickTxt(t, step))));
  ticks.forEach((t, i) => {
    svg.append(svgEl("line", { class: Math.abs(t) < 1e-9 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    if (i % k === 0) svg.append(stext("axis-txt", x(t), y1 + 15, famTickTxt(t, step), { "text-anchor": "middle" }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, "Δ pass@1 (points) — positive = the normalizer helps", W));
  rows.forEach((p, i) => {
    const yi = mt + i * rowH + L.off, key = `${p.tn}|${p.notn}`;
    rowBand(svg, i, 0, mt + i * rowH + rowH / 2, W, rowH);
    const col = sysColor(p.tn);
    p.tip = `<b>${famEsc(labels[i])}</b><br>Δ pass@1 <b>${vtxt[i]}</b> points · 95% CI [${fmtIv(p.ci, ciHw(p.ci), ", ")}]` +
      `<br><span class="meta">${p.p != null ? `McNemar p ${p.p < 0.001 ? p.p.toExponential(1) : p.p.toFixed(3)} · ` : ""}n ${(p.n || 0).toLocaleString()}</span>`;
    const g = mark(svgEl("g", {}), key);
    g.append(svgEl("line", { x1: x(p.ci[0]), y1: yi, x2: x(p.ci[1]), y2: yi, stroke: R_MID, "stroke-width": 2 }));
    g.append(svgEl("circle", { class: "dot", cx: x(p.value), cy: yi, r: 4.5, fill: col }));
    g.append(stext("axis-txt", x(Math.max(p.ci[1], p.value)) + 8, yi, vtxt[i], { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT }));
    g.append(famRowLabel(L, mt + i * rowH, labels[i]));
    svg.append(g);
    const band = svgEl("rect", { x: 0, y: mt + i * rowH, width: W, height: rowH, fill: "transparent" });
    famBind2(band, key, p);
    svg.append(band);
  });
  chart.append(svg);
  if (FAM2.pin) famFocus2(FAM2.pin);
  const keys = [{ glyph: "ci", label: "Δ pass@1 with its 95% interval" }];
  if (rows.some((p) => isZyphra(p.tn))) keys.push(LEGEND.zyphra);
  legendKeys($("#fam-legend2"), keys, rows.flatMap((p) => [p.tn, p.notn]));
}

// nsw: value accuracy per class, pooled over each system's languages (lerpColor 0–100)
function drawFamClasses(f) {
  const chart = famExtra("Value accuracy by class, pooled over languages",
    "One cell = one system on one of the 12 classes (or all), pooled over the languages it runs, " +
    "bootstrap within language. Colour: value accuracy on a 0–100 scale (orange = low, blue = high).");
  const systems = [], classes = [], by = {};
  f.classes.forEach((c) => {
    if (!sysShown(c.system)) return;
    if (!systems.includes(c.system)) systems.push(c.system);
    if (!classes.includes(c.class)) classes.push(c.class);
    by[`${c.system}|${c.class}`] = c;
  });
  // a system's pooled breakdown waits until none of its languages is partly generated or stale
  const missing = [];
  FAM.data.roster.forEach((s) => {
    if (systems.includes(s.name) || !sysShown(s.name)) return;
    const cs = famCov((c) => c.family === "nsw" && c.system === s.name && c.state !== "n/a");
    if (!cs.length) return;
    const done = cs.filter((c) => c.state === "complete").length;
    missing.push([sysName(s.name), `${done} of ${cs.length} languages complete`]);
  });
  famMissing($("#fam-missing2"), missing);
  if (!systems.length) { chart.append(el("div", "empty-state", "No system has every one of its nsw languages generated and scored yet.")); return; }
  const allOf = (s) => (by[`${s}|all`] || {}).value || 0;
  systems.sort((a, b) => allOf(b) - allOf(a));
  const names = systems.map(sysName);
  const ml = Math.max(80, labelWidth(chart, "series-lab", names) + 20);
  const cw = Math.max(40, Math.min(64, (chartWidth(chart, 420, ml) - ml - 8) / classes.length));
  const ch = 22, mt = 64, W = ml + classes.length * cw + 8, H = mt + systems.length * ch + 8;
  const svg = newSvg(W, H);
  classes.forEach((c, j) => {
    const cx = ml + j * cw + cw / 2;
    svg.append(stext("axis-txt", cx, mt - 8, c, { "text-anchor": "start", transform: `rotate(-40 ${cx} ${mt - 8})`,
      fill: c === "all" ? R_INK : R_MUT }));
  });
  systems.forEach((s, i) => {
    const y = mt + i * ch, g = mark(svgEl("g", {}), s);
    g.append(stext("series-lab", ml - 10, y + ch / 2, names[i], { "text-anchor": "end", "dominant-baseline": "middle", fill: R_INK }));
    classes.forEach((c, j) => {
      const r = by[`${s}|${c}`];
      if (!r) return;
      const x0 = ml + j * cw;
      const rect = svgEl("rect", { x: x0 + 1, y: y + 1, width: cw - 2, height: ch - 2, fill: lerpColor(r.value / 100) });
      if (c === "all") { rect.setAttribute("stroke", R_PRIMARY); rect.setAttribute("stroke-width", 1); }
      g.append(rect);
      const hw = ciHw(r.ci) ?? binomHw(r.value, r.n);
      g.append(stext("axis-txt", x0 + cw / 2, y + ch / 2, fmtCI(r.value, hw, 0), { "text-anchor": "middle", "dominant-baseline": "middle", fill: R_INK }));
      r.tip = `<b>${famEsc(names[i])}</b> · ${c}<br>value accuracy <b>${fmtCI(r.value, hw, 1)}%</b>` +
        (r.ci ? ` · 95% CI [${fmtIv(r.ci, hw, ", ")}]` : "") +
        `<br><span class="meta">n ${(r.n || 0).toLocaleString()} items</span>`;
      const hit = svgEl("rect", { x: x0, y, width: cw, height: ch, fill: "transparent" });
      famBind2(hit, s, r);
      g.append(hit);
    });
    svg.append(g);
  });
  chart.append(svg);
  if (FAM2.pin) famFocus2(FAM2.pin);
  legendKeys($("#fam-legend2"), [0, 0.5, 1].map((v) => ({
    draw: (s) => s.append(svgEl("rect", { x: 5, y: 1, width: 16, height: 10, fill: lerpColor(v) })),
    label: `${v * 100}%`,
  })).concat([{ draw: (s) => s.append(svgEl("rect", { x: 5, y: 1, width: 16, height: 10, fill: "none", stroke: R_PRIMARY })),
    label: "outlined = all classes" }]), systems);
}

// normcase: four reported failures, right (✓) or wrong (✗) in each draw — a table, not a chart
function drawFamCases(f) {
  const chart = $("#fam-chart");
  const systems = FAM.data.roster.map((s) => s.name).filter((s) => f.cases[s] && sysShown(s));
  const cases = [...new Set(systems.flatMap((s) => Object.keys(f.cases[s])))].sort();
  famNotShown($("#fam-missing"), famCov((c) => c.family === "normcase" && c.state !== "n/a" && !f.cases[c.system]
    && sysShown(c.system)));
  if (!systems.length) { chart.append(el("div", "empty-state", "No normcase folder is generated and scored yet.")); return; }
  const t = el("table", "fam-cases");
  const hr = el("tr");
  hr.append(el("th", null, "system"));
  cases.forEach((c, i) => { const th = el("th", null, `case ${i + 1}`); th.title = c; hr.append(th); });
  const head = el("thead");
  head.append(hr);
  t.append(head);
  const body = el("tbody");
  systems.forEach((s) => {
    const tr = el("tr");
    const th = el("th", null, sysName(s));
    th.title = (condNote(s) ? condNote(s) + " — " : "") + "open this system's items";
    th.style.cursor = "pointer";
    th.onclick = () => openDrawer(s, f.set, f.langs[0]);
    tr.append(th);
    cases.forEach((c) => {
      const td = el("td");
      (f.cases[s][c] || []).forEach((v) => td.append(el("span", v ? "ok" : "bad", v ? "✓" : "✗")));
      if (!f.cases[s][c]) td.textContent = "–";
      tr.append(td);
    });
    body.append(tr);
  });
  t.append(body);
  chart.append(t);
  const glyph = (ch, fill) => (s) => s.append(stext("", 13, 10, ch, { "text-anchor": "middle", fill }));
  legendKeys($("#fam-legend"), [
    { draw: glyph("✓", R_INK), label: "every graded token of the case read right in that draw (written channel)" },
    { draw: glyph("✗", R_MUT), label: "wrong in that draw (a failed generation counts wrong); one mark per draw" },
  ], systems);
}

// ---- discreteness (3-draw bimodality & pairwise order violations) -----------
function drawFamBimodBars(chart, rows, showFam, bindFn) {
  const sorted = rows.slice().sort((a, b) => (b.icc ?? -1) - (a.icc ?? -1) || a.system.localeCompare(b.system));
  const labels = sorted.map((r) => showFam ? `${sysName(r.system)} · ${r.family}` : sysName(r.system));
  const rlabs = sorted.map((r) => `ρ ${r.icc != null ? famCiFmt(r.icc, r.icc_ci, 2) : "—"} · Δbm ${famSigned(r.excess_bimodal, r.excess_bimodal_ci, 1)}`);
  const L = famRowLayout(chart, labels), ml = L.ml, rowH = Math.max(L.rowH, 26), barH = 14;
  const mr = Math.max(115, labelWidth(chart, "axis-txt", rlabs) + 18);
  const mt = 14, mb = 44;
  const W = chartWidth(chart, L.floor, ml + mr), plotW = W - ml - mr;
  const H = mt + sorted.length * rowH + mb;
  const x = linMap(0, 100, ml, ml + plotW);
  const y0 = mt, y1 = mt + sorted.length * rowH;
  const svg = newSvg(W, H);

  [0, 25, 50, 75, 100].forEach((t) => {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    svg.append(stext("axis-txt", x(t), y1 + 15, `${t}%`, { "text-anchor": "middle" }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, "share of items (%): right in no draw · some draws · every draw — more outside the ticks = more all-or-nothing", W));

  sorted.forEach((r, i) => {
    const yi = mt + i * rowH + L.off;
    rowBand(svg, i, 0, mt + i * rowH + rowH / 2, W, rowH);
    const key = `${r.system}|${r.family}|${r.lang}`;
    const pNever = r.hist[0] || 0;
    const pAlways = r.hist[r.hist.length - 1] || 0;
    const pSome = Math.max(0, 100 - pNever - pAlways);
    const pBar = (r.pass_at_1 || 0) / 100;
    const nullNever = 100 * Math.pow(1 - pBar, r.k);
    const nullAlwaysStart = 100 * (1 - Math.pow(pBar, r.k));
    const g = mark(svgEl("g", {}), key);
    let cur = 0;
    [[pNever, R_MID], [pSome, R_BUNDLE], [pAlways, sysColor(r.system)]].forEach(([w, fill]) => {
      if (w > 0) {
        g.append(svgEl("rect", { x: x(cur), y: yi - barH / 2, width: Math.max(0.5, x(cur + w) - x(cur)), height: barH, fill }));
        cur += w;
      }
    });
    // Binomial null tick markers showing where 0/k and k/k would sit under pure sampling noise
    [nullNever, nullAlwaysStart].forEach((nv) => {
      g.append(svgEl("line", { x1: x(nv), y1: yi - barH / 2 - 2, x2: x(nv), y2: yi + barH / 2 + 2,
        stroke: R_INK, "stroke-width": 1.3, "stroke-dasharray": "2 2" }));
    });
    g.append(famRowLabel(L, mt + i * rowH, labels[i], condNote(r.system)));
    g.append(stext("axis-txt", ml + plotW + 10, yi, rlabs[i], { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT }));
    svg.append(g);

    const hDetail = r.hist.map((v, j) => `${j}/${r.k}: ${famShare(v, r.n)}%`).join(" · ");
    r.tip = `<b>${famEsc(labels[i])}</b> (${r.lang}, k=${r.k}, n=${r.n.toLocaleString()})<br>` +
      `${hDetail}<br>` +
      `bimodal mass <b>${famCiFmt(r.bimodal_mass, r.bimodal_mass_ci, 1)}%</b> vs Binomial null ${r.null_bimodal.toFixed(1)}% ` +
      `(<b>${famSigned(r.excess_bimodal, r.excess_bimodal_ci, 1)} pp</b>)<br>` +
      `<span class="meta">ICC ρ <b>${r.icc != null ? famCiFmt(r.icc, r.icc_ci, 3) : "—"}</b>` +
      (r.icc_ci ? ` [${fmtIv(r.icc_ci, ciHw(r.icc_ci), ", ")}]` : "") +
      `${r.sarle_bc != null ? ` · Sarle BC ${r.sarle_bc.toFixed(3)}` : ""}</span>`;
    const band = svgEl("rect", { x: 0, y: mt + i * rowH, width: W, height: rowH, fill: "transparent" });
    bindFn(band, key, r);
    svg.append(band);
  });
  chart.append(svg);
}

// the draw-split bars' keys
function famBimodKeys(rows) {
  const bar = (fill) => (s) => s.append(svgEl("rect", { x: 4, y: 1, width: 18, height: 10, fill }));
  const keys = [
    { draw: bar(R_MID), label: "right in no draw (0/k)" },
    { draw: bar(R_BUNDLE), label: "right in some draws" },
    { draw: bar(R_PRIMARY), label: "right in every draw (k/k)" },
  ];
  if (rows.some((r) => isZyphra(r.system))) keys.push({ draw: bar(R_RED), label: "right in every draw, Zyphra system" });
  keys.push({ draw: (s) => s.append(svgEl("line", { x1: 13, y1: 0, x2: 13, y2: 12, stroke: R_INK, "stroke-width": 1.4, "stroke-dasharray": "2 2" })),
    label: "the same shares if every item had the system's mean pass rate (Binomial null)" });
  return keys;
}

function drawFamBimodInline(f, rows) {
  const chart = famExtra("Draw split — all-or-nothing items vs draw noise",
    "One bar = one system: the share of items right in no draw (grey), some draws (light) and every draw (ink; " +
    "orange = Zyphra). Dashed ticks = the same shares if every item had the system's mean pass rate. On the right: " +
    "ICC ρ (0 = draw noise, 1 = all-or-nothing) and Δbm = never + every-draw share above that null, in points.");
  drawFamBimodBars(chart, rows, false, famBind2);
  if (FAM2.pin) famFocus2(FAM2.pin);
  legendKeys($("#fam-legend2"), famBimodKeys(rows), rows.map((r) => r.system));
}

function drawFamDiscreteness() {
  const chart = $("#fam-chart"), disc = FAM.data.discreteness || {};
  const bRows = (disc.bimodality || []).filter((r) => sysShown(r.system));
  const oRows = (disc.order_violations || []).filter((r) => sysShown(r.system_a) && sysShown(r.system_b));
  // systems with no row: one draw per item gives no draw spread; else no complete 3-draw folder
  if (FAM.discMode !== "order") {
    const shown = new Set(bRows.map((r) => r.system));
    famMissing($("#fam-missing"), FAM.data.roster.filter((s) => !shown.has(s.name) && sysShown(s.name))
      .map((s) => [sysName(s.name), s.deterministic ? "one draw per item" : "no complete 3-draw folder"]));
  }

  if (FAM.discMode === "hist") {
    if (!bRows.length) { chart.append(el("div", "empty-state", "No multi-draw binary family folders yet.")); return; }
    drawFamBimodBars(chart, bRows, true, famBind);
    if (FAM.pin) famFocus(FAM.pin);
    legendKeys($("#fam-legend"), famBimodKeys(bRows), bRows.map((r) => r.system));
    return;
  }

  if (FAM.discMode === "icc") {
    const rows = bRows.filter((r) => r.icc != null).sort((a, b) => b.icc - a.icc);
    if (!rows.length) { chart.append(el("div", "empty-state", "No ICC estimates available.")); return; }
    const labels = rows.map((r) => `${sysName(r.system)} · ${r.family}`);
    const vtxt = rows.map((r) => famCiFmt(r.icc, r.icc_ci, 2) + (r.sarle_bc != null ? `  BC ${r.sarle_bc.toFixed(2)}` : ""));
    const L = famRowLayout(chart, labels), ml = L.ml, rowH = L.rowH;
    const mr = labelWidth(chart, "axis-txt", vtxt) + 22;
    const mt = 14, mb = 44;
    const W = chartWidth(chart, L.floor, ml + mr), plotW = W - ml - mr;
    const H = mt + rows.length * rowH + mb;
    const x = linMap(0, 1, ml, ml + plotW);
    const y0 = mt, y1 = mt + rows.length * rowH;
    const svg = newSvg(W, H);
    [0, 0.25, 0.5, 0.75, 1.0].forEach((t) => {
      svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
      svg.append(stext("axis-txt", x(t), y1 + 15, t.toFixed(2), { "text-anchor": "middle" }));
    });
    svg.append(axisTitle(chart, ml + plotW / 2, H - 6, "ICC ρ of the per-item draws — 0 = draw noise, 1 = each item right always or never", W));
    rows.forEach((r, i) => {
      const yi = mt + i * rowH + L.off, key = `${r.system}|${r.family}|${r.lang}`;
      rowBand(svg, i, 0, mt + i * rowH + rowH / 2, W, rowH);
      const col = sysColor(r.system);
      const g = mark(svgEl("g", {}), key);
      if (r.icc_ci) g.append(svgEl("line", { x1: x(Math.max(0, r.icc_ci[0])), y1: yi, x2: x(Math.min(1, r.icc_ci[1])), y2: yi, stroke: R_MID, "stroke-width": 2 }));
      g.append(svgEl("circle", { class: "dot", cx: x(Math.min(1, Math.max(0, r.icc))), cy: yi, r: 4.5, fill: col }));
      g.append(famRowLabel(L, mt + i * rowH, labels[i], condNote(r.system)));
      const endX = x(Math.min(1, Math.max(r.icc, r.icc_ci ? r.icc_ci[1] : r.icc)));
      g.append(stext("axis-txt", endX + 8, yi, vtxt[i], { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT }));
      svg.append(g);
      r.tip = `<b>${famEsc(labels[i])}</b> (${r.lang})<br>ICC ρ <b>${famCiFmt(r.icc, r.icc_ci, 3)}</b>` +
        (r.icc_ci ? ` · 95% CI [${fmtIv(r.icc_ci, ciHw(r.icc_ci), ", ")}]` : "") +
        `<br><span class="meta">bimodal mass ${famCiFmt(r.bimodal_mass, r.bimodal_mass_ci, 1)}% (null ${r.null_bimodal.toFixed(1)}%) · pass@1 ${famShare(r.pass_at_1, r.n)}% · n ${r.n.toLocaleString()}</span>`;
      const band = svgEl("rect", { x: 0, y: mt + i * rowH, width: W, height: rowH, fill: "transparent" });
      famBind(band, key, r);
      svg.append(band);
    });
    chart.append(svg);
    if (FAM.pin) famFocus(FAM.pin);
    const keys = [{ glyph: "ci", label: "ICC ρ with its 95% item-bootstrap interval" }];
    if (rows.some((r) => isZyphra(r.system))) keys.push(LEGEND.zyphra);
    legendKeys($("#fam-legend"), keys, rows.map((r) => r.system));
    return;
  }

  // Order violations view (scale pairs first, then normalizer pairs, then cross pairs)
  const rankKind = { scale: 0, normalizer: 1, cross: 2 };
  const rows = oRows.slice().sort((a, b) =>
    (rankKind[a.kind] - rankKind[b.kind]) || a.family.localeCompare(b.family) || (a.guttman_violation - b.guttman_violation));
  if (!rows.length) { chart.append(el("div", "empty-state", "No paired systems with complete folders yet.")); return; }
  const kindTxt = { scale: " · size pair", normalizer: " · normalizer pair", cross: "" };
  const labels = rows.map((r) => `${sysName(r.system_a)} → ${sysName(r.system_b)} · ${r.family}${kindTxt[r.kind]}`);
  const L = famRowLayout(chart, labels), ml = L.ml, rowH = L.rowH;
  // stacked rows (phones): the value column shows the violation alone (hard regressions and
  // Δ stay in the tooltip) so the drawing fits the box
  const vtxt = rows.map((r) => `${famCiFmt(r.guttman_violation, r.guttman_ci, 1)}%` + (L.stack ? ""
    : `  (hard ${famCiFmt(r.hard_regression, r.hard_regression_ci, 1)}%, Δ ${famSigned(r.delta_pass, r.delta_ci, 1)})`));
  const mr = Math.max(L.stack ? 40 : 170, labelWidth(chart, "axis-txt", vtxt) + 18);
  const mt = 14, mb = 44;
  const W = chartWidth(chart, L.floor, ml + mr), plotW = W - ml - mr;
  const H = mt + rows.length * rowH + mb;
  const xMax = Math.min(100, Math.max(50, Math.ceil(Math.max(...rows.map((r) => (r.guttman_ci ? r.guttman_ci[1] : r.guttman_violation))) / 10) * 10));
  const x = linMap(0, xMax, ml, ml + plotW);
  const y0 = mt, y1 = mt + rows.length * rowH;
  const svg = newSvg(W, H);
  for (let t = 0; t <= xMax; t += 10) {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    svg.append(stext("axis-txt", x(t), y1 + 15, `${t}%`, { "text-anchor": "middle" }));
  }
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, "order violation (%): weaker system ahead, among items where the two differ — lower is better", W));

  rows.forEach((r, i) => {
    const yi = mt + i * rowH + L.off, key = `${r.system_a}|${r.system_b}|${r.family}`;
    rowBand(svg, i, 0, mt + i * rowH + rowH / 2, W, rowH);
    const col = sysColor(r.system_b);
    const g = mark(svgEl("g", {}), key);
    if (r.guttman_ci) g.append(svgEl("line", { x1: x(r.guttman_ci[0]), y1: yi, x2: x(Math.min(xMax, r.guttman_ci[1])), y2: yi, stroke: R_MID, "stroke-width": 2 }));
    g.append(svgEl("circle", { class: "dot", cx: x(Math.min(xMax, r.guttman_violation)), cy: yi, r: 4.5, fill: col }));
    // a stacked name longer than the drawing is cut with an ellipsis (full name on hover)
    g.append(famRowLabel(L, mt + i * rowH, L.stack ? ellipsize(chart, "series-lab", labels[i], W - ml - 4) : labels[i], labels[i]));
    const endX = x(Math.min(xMax, Math.max(r.guttman_violation, r.guttman_ci ? r.guttman_ci[1] : r.guttman_violation)));
    g.append(stext("axis-txt", endX + 8, yi, vtxt[i], { "text-anchor": "start", "dominant-baseline": "middle", fill: R_MUT }));
    svg.append(g);
    r.tip = `<b>${famEsc(labels[i])}</b> (${r.kind} · ${r.lang})<br>` +
      `Guttman violation <b>${famCiFmt(r.guttman_violation, r.guttman_ci, 1)}%</b>` +
      (r.guttman_ci ? ` [${fmtIv(r.guttman_ci, ciHw(r.guttman_ci), ", ")}]` : "") +
      `<br>Δ pass@1 <b>${famSigned(r.delta_pass, r.delta_ci, 1)} pp</b> (${famShare(r.pass_a, r.n)}% → ${famShare(r.pass_b, r.n)}%)<br>` +
      `<span class="meta">hard regressions (A all-right, B all-wrong) ${famCiFmt(r.hard_regression, r.hard_regression_ci, 1)}% · soft ${famCiFmt(r.soft_regression, r.soft_regression_ci, 1)} pp · ` +
      `A>B ${r.n_a_beats_b} vs B>A ${r.n_b_beats_a} · n ${r.n.toLocaleString()}</span>`;
    const band = svgEl("rect", { x: 0, y: mt + i * rowH, width: W, height: rowH, fill: "transparent" });
    famBind(band, key, r);
    svg.append(band);
  });
  chart.append(svg);
  if (FAM.pin) famFocus(FAM.pin);
  const keys = [{ glyph: "ci", label: "order violation with its 95% interval" }];
  if (rows.some((r) => isZyphra(r.system_b))) keys.push({ glyph: "dot", color: R_RED, label: "the stronger system is a Zyphra system" });
  legendKeys($("#fam-legend"), keys, rows.flatMap((r) => [r.system_a, r.system_b]));
}

// ---- coverage matrix ----------------------------------------------------------
const FAM_COV_TEXT = { complete: "generated and scored", unscored: "generated, not scored", partial: "partly generated",
  missing: "not generated" };

function famCell(svg, state, x, y, s) {
  const a = { x: x + 0.6, y: y + 0.6, width: s - 1.2, height: s - 1.2 };
  if (state === "complete") return svg.appendChild(svgEl("rect", Object.assign(a, { fill: R_PRIMARY })));
  if (state === "unscored") return svg.appendChild(svgEl("rect", Object.assign(a, { fill: F_SURF, stroke: R_PRIMARY, "stroke-width": 1.2 })));
  if (state === "partial") return svg.appendChild(svgEl("rect", Object.assign(a, { fill: "url(#fam-hatch)", stroke: R_PRIMARY, "stroke-width": 1.2 })));
  if (state === "missing") return svg.appendChild(svgEl("rect", Object.assign(a, { fill: R_FAINT })));
  return null;
}

function famHatch(svg) {
  const defs = svgEl("defs", {});
  const p = svgEl("pattern", { id: "fam-hatch", patternUnits: "userSpaceOnUse", width: 4, height: 4, patternTransform: "rotate(45)" });
  p.append(svgEl("rect", { width: 4, height: 4, fill: F_SURF }));
  p.append(svgEl("line", { x1: 0, y1: 0, x2: 0, y2: 4, stroke: R_PRIMARY, "stroke-width": 1.6 }));
  defs.append(p);
  svg.append(defs);
}

function drawFamCoverage() {
  const chart = $("#fam-chart"), cov = FAM.data.coverage.filter((c) => sysShown(c.system));
  chart.style.overflowX = "auto";   // the matrix is wider than a desktop column; it scrolls
  const systems = FAM.data.roster.map((s) => s.name).filter((s) => sysShown(s));
  cov.forEach((c) => { if (!systems.includes(c.system)) systems.push(c.system); });
  const by = {};
  cov.forEach((c) => (by[`${c.system}|${c.set}|${c.lang}`] = c));
  // one column per family set × language; a family with several sets (stylechan) labels
  // its columns by set suffix
  const groups = FAM.data.families.map((f) => {
    const sets = [...new Set(cov.filter((c) => c.family === f.key).map((c) => c.set))];
    const cols = [];
    sets.forEach((st) => f.langs.forEach((l) => {
      if (cov.some((c) => c.set === st && c.lang === l))
        cols.push({ set: st, lang: l, lab: sets.length > 1 ? st.slice(st.indexOf("_") + 1) : l });
    }));
    return { key: f.key, cols };
  }).filter((g) => g.cols.length);

  const S = 14, P = 17, GAP = 12;
  const names = systems.map(sysName);
  const ml = labelWidth(chart, "series-lab", names) + 16;
  const mt = 110;
  let xc = ml;
  const cols = [];
  groups.forEach((g) => { g.x = xc; g.cols.forEach((c) => { cols.push(Object.assign({ x: xc }, c)); xc += P; }); xc += GAP; });
  const W = xc + 40, H = mt + systems.length * P + 8;
  const svg = newSvg(W, H);
  famHatch(svg);
  groups.forEach((g) => {
    const gx = g.x + S / 2;
    svg.append(stext("axis-lab", gx, mt - 50, g.key, { "text-anchor": "start", transform: `rotate(-40 ${gx} ${mt - 50})` }));
  });
  cols.forEach((c) => {
    const cx = c.x + S / 2;
    svg.append(c.lab.length > 3
      ? stext("axis-txt", cx, mt - 6, c.lab, { "text-anchor": "start", transform: `rotate(-90 ${cx} ${mt - 6})`, "dominant-baseline": "middle" })
      : stext("axis-txt", cx, mt - 8, c.lab, { "text-anchor": "middle" }));
  });
  systems.forEach((s, i) => {
    const y = mt + i * P, g = mark(svgEl("g", {}), s);
    const lab = stext("series-lab", ml - 10, y + S / 2, names[i], { "text-anchor": "end", "dominant-baseline": "middle", fill: R_INK });
    if (condNote(s)) { const t = svgEl("title", {}); t.textContent = condNote(s); lab.append(t); }
    g.append(lab);
    cols.forEach((c) => {
      const r = by[`${s}|${c.set}|${c.lang}`];
      if (!r || r.state === "n/a") return;
      const rect = famCell(g, r.state, c.x, y, S);
      const detail = r.state === "partial" ? `${r.n_wavs}/${r.n_items} generated`
        : r.state === "unscored" ? `generated ${r.n_wavs}/${r.n_items} · scored ${r.n_scored}/${r.n_items}`
        : r.state === "complete" ? `scored ${r.n_scored}/${r.n_items} · draws ${r.draws_have}/${r.draws_want}`
        : "not generated";
      r.tip = `<b>${famEsc(names[i])}</b> · ${r.set}/${r.lang}<br>${FAM_COV_TEXT[r.state]}<br><span class="meta">${detail}</span>`;
      if (r.state === "complete") {
        r.tip += `<br><span class="meta">click to open its items</span>`;
        famOpen(rect, s, r, r.set, r.lang);
      } else {
        famBind(rect, s, r);
      }
    });
    svg.append(g);
  });
  chart.append(svg);
  if (FAM.pin) famFocus(FAM.pin);

  legendKeys($("#fam-legend"), ["complete", "unscored", "partial", "missing"].map((st) =>
    ({ draw: (s) => famCell(s, st, 7, 0, 12), label: FAM_COV_TEXT[st] }))
    .concat([{ draw: () => {}, label: "empty = the system does not run this set or language" }]), systems);
}

// redraw on resize while the families view is active (rows are laid out to the width)
bindChartResize("#fam-chart", "families", () => !!FAM.data, famDraw);

// the address: fam = the family chip (incl. coverage / discreteness), famlang, fammetric,
// famdisc = the discreteness plate; each left out at its default. Before the payload
// loads, a pick is the one the address applied and is written back as is.
const famLive = () => !famSelf() && FAM.data.families.some((f) => f.key === FAM.fam);
urlState("families", "fam", () => (FAM.data && FAM.fam === famDefaultFam() ? null : FAM.fam),
  (v) => { if (v !== FAM.fam) { FAM.fam = v; FAM.pin = null; FAM2.pin = null; } });
urlState("families", "fammetric",
  () => (!FAM.data ? FAM.metric
    : famLive() && FAM.metric !== (famFamily().metrics[0] || {}).key ? FAM.metric : null),
  (v) => { FAM.metric = v; });
urlState("families", "famlang",
  () => (!FAM.data ? FAM.lang : famLive() && FAM.lang !== famDefaultLang(famFamily()) ? FAM.lang : null),
  (v) => { FAM.lang = v; });
urlState("families", "famdisc", () => (FAM.discMode === "hist" ? null : FAM.discMode),
  (v) => { FAM.discMode = ["icc", "order"].includes(v) ? v : "hist"; });
