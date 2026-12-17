/* ============================================================
   ZTTS3 · Eval — shared chart infrastructure ("chart kit")
   One copy of the interactivity/layout helpers the reliability,
   speaking-rate and MPM views all need: SVG text/scale helpers,
   the hover-to-focus (dim others) + pin + mouse-tooltip idiom,
   wide transparent hit overlays, a non-latching cache loader, the
   shared core-set follow rule and the resize-redraw binding. Each
   view parametrizes its look (dim opacity, focus emphasis) instead
   of cloning the kit.
   Depends on app.js globals: $, svgEl, apiGet, STATE, coreSet, SET_ORDER.
   Loaded after app.js, before the view scripts.
   ============================================================ */
"use strict";

// palette (zyphra theme — mirrors app.css :root); shared by all chart views.
// R_PRIMARY is the near-black data ink; R_RED the orange accent — Zyphra systems, and
// nothing else that names a system; R_GREEN real speech (reference rules, ceilings, its row).
const R_INK = "#111111", R_PRIMARY = "#161616", R_MUT = "#63635f",
      R_FAINT = "#e3e3df", R_RULE = "#d4d4d0", R_BUNDLE = "#dcdcd7",
      R_MID = "#9a9a95", R_RED = "#e7620f", R_GOLD = "#b7791f", R_BLUE = "#2684ff",
      R_GREEN = "#1f9d55";
const SMALL_N = 300;      // series below this are greyed (tufte default)

// ---- printed precision follows the 95% interval -------------------------------
// Every aggregate the site prints carries the decimals its 95% CI half-width hw supports:
// d = clamp(ceil(-log10 hw), 0, 3) (hw 0.47 → 8.2, hw 0.04 → 8.19, hw 2.3 → 8), per number;
// an interval shown with it uses the same d. Counts, ranks, axis ticks and one clip's own
// values are not estimates and keep their own formats.
function ciDecimals(hw) {
  return hw > 0 && isFinite(hw) ? Math.min(3, Math.max(0, Math.ceil(-Math.log10(hw) - 1e-9))) : null;
}
// 3 significant digits (at most 3 decimals): the last resort for a number with no known hw
const sigDecimals = (v) => {
  const a = Math.abs(+v);
  return a > 0 && isFinite(a) ? Math.min(3, Math.max(0, 2 - Math.floor(Math.log10(a)))) : 0;
};
// `v` at the decimals of half-width `hw`; with no hw at `dflt` decimals (a quantity whose
// sampling error is unknown keeps its view's format), else at 3 significant digits
function fmtCI(v, hw, dflt) {
  if (v == null || v === "" || isNaN(v)) return null;
  let d = ciDecimals(hw);
  if (d == null) d = dflt != null ? dflt : sigDecimals(v);
  return (+v).toFixed(d);
}
// half-width of an interval [lo, hi]
const ciHw = (ci) => (ci && ci[0] != null && ci[1] != null ? Math.abs(ci[1] - ci[0]) / 2 : null);
// "lo – hi" at the decimals of `hw` (default: the interval's own half-width)
function fmtIv(ci, hw = ciHw(ci), sep = " – ") {
  return ci && ci[0] != null && ci[1] != null ? `${fmtCI(ci[0], hw)}${sep}${fmtCI(ci[1], hw)}` : null;
}
// hw of a mean of n values with per-value SD `sd`
const sdHw = (sd, n) => (sd > 0 && n > 0 ? 1.96 * sd / Math.sqrt(n) : null);
// hw (in points) of a percentage share `pct` over n trials: the Wilson score interval's
// half-width, which stays honest at 0 % and 100 % where the normal approximation claims 0
function binomHw(pct, n) {
  if (pct == null || isNaN(pct) || !(n > 0)) return null;
  const p = pct / 100, z2 = 1.96 * 1.96;
  return 100 * 1.96 * Math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n);
}
// hw of the mean of the per-item values `xs` (nulls skipped): their own SD
function valuesHw(xs) {
  const v = xs.filter((x) => x != null && !isNaN(x)).map(Number);
  if (v.length < 2) return null;
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  return sdHw(Math.sqrt(v.reduce((a, b) => a + (b - m) * (b - m), 0) / (v.length - 1)), v.length);
}
// hw of an unweighted mean of independent estimates with half-widths `hws`
const macroHw = (hws) => (hws.length && hws.every((h) => h != null)
  ? Math.sqrt(hws.reduce((a, h) => a + h * h, 0)) / hws.length : null);

// The snapshot rows' (results_snapshot.json) own 95% intervals: WER_CLIP and SOTA-MOS.
const ROW_CI = {
  wer: (r) => (r.wer_ci && r.wer_ci.length >= 4 ? [r.wer_ci[2], r.wer_ci[3]] : null),
  sota_mos: (r) => (r.sota_mos_ci && r.sota_mos_ci[0] != null ? r.sota_mos_ci : null),
};
// The metrics without one: hw = 1.96·sd/√n from the row's n and the per-utterance SD
// below, measured 2026-12-07 on results/<system>/{in-the-wild,clean}/<lang>/ of the
// snapshot's systems (median over leaves of the per-leaf SD):
//   spk       spk_simi_scores.txt ×100, 904 leaves: in-the-wild 9.9 (p10–p90 7.4–12.8),
//             clean 5.8 (3.4–14.6)
//   spk_xutt  spk_simi_scores.xutt.txt ×100, 568 in-the-wild leaves: 11.0 (8.8–13.6)
//   spk_gap   spk − spk_xutt per utterance (the voice view's "prompt +x"), 569 leaves: 5.2
//             (4.3–6.3) — the two scores share the clip, so the gap is tighter than either
//   sota_mos  sota_mos_scores.txt: in-the-wild 0.29, clean 0.21 (rows normally carry a CI)
//   paired_*  scripts/prosody/paired_itw.py's measures, n capped at its 500-utterance
//             sample: paired_dur (median |log2 duration ratio|) bootstrap SE·√n 0.23 and
//             paired_pause (mean |Δ pauses|) SD 1.37 — en + de × zonos2_accurate,
//             qwen3-tts-1.7b, cosyvoice3, 240 pairs each, recomputed from the wavs;
//             paired_range (median |log2 range ratio|) SE·√n 0.43 — 6 languages × 4
//             systems, <leaf>/pitch_range.tsv vs results/_pitch_range_ref/*_target.tsv
//   tail50    a share of utterances: binomial
// A ×ceil distance is in units of the split-half noise floor, which shrinks with n as the
// distance's own noise does: its hw is a fixed number of ceiling units (`hw`), from
// bootstraps of scripts/prosody/common.boot_ci: pitch_range_x 0.6 (6 languages × 5
// systems: 0.41–0.91, larger far from 1×); rhythm_rate_x 0.22 and rhythm_x 0.27 from the
// split-half ceiling's bootstrap on 12 cached real-speech anchors (~/.cache/ztts3_eval/
// rhythm/*.npz; no per-utterance system cache exists), i.e. at 1× — lower bounds for a
// system far from it (the char/s payload's CIs grow ~1.5× from 1× to 6×).
// ALL / SEL macros: √(Σ hw_l²)/L over their language rows (`parts`, per-language n).
// mpm_span carries neither an interval nor an n: its hw is unknown (null).
const HW_SD = {
  spk: { sd: { "in-the-wild": 9.9, clean: 5.8 } },
  spk_xutt: { sd: 11.0 },
  spk_gap: { sd: 5.2, of: ["spk", "spk_xutt"] },
  sota_mos: { sd: { "in-the-wild": 0.29, clean: 0.21 } },
  paired_dur: { sd: 0.23, nCap: 500 },
  paired_pause: { sd: 1.37, nCap: 500 },
  paired_range: { sd: 0.43, nCap: 500 },
  tail50: { binom: true },
  pitch_range_x: { hw: 0.6 },
  rhythm_rate_x: { hw: 0.22 },
  rhythm_x: { hw: 0.27 },
};
// the core set a snapshot row belongs to (a flat real-speech row has task "")
const rowCoreSet = (r) => ((r.task || String(r.model).replace(/^gt_/, "")).startsWith("clean") ? "clean" : "in-the-wild");
// hw of snapshot row r's `key`: its own interval, else the macro of its `parts` (the
// language rows an ALL / SEL row averages), else HW_SD; null when unknown
function hwFor(key, r) {
  if (!r) return null;
  const own = ROW_CI[key] ? ciHw(ROW_CI[key](r)) : null;
  if (own > 0) return own;
  if (r.parts) {
    const of = (HW_SD[key] && HW_SD[key].of) || [key];
    const ps = r.parts.filter((p) => of.every((k) => p[k] != null));
    return ps.length ? macroHw(ps.map((p) => hwFor(key, p))) : null;
  }
  const s = HW_SD[key];
  if (!s) return null;
  if (s.hw != null) return s.hw;
  const n = s.nCap ? Math.min(r.n, s.nCap) : r.n;
  if (s.binom) return binomHw(r[key], n);
  return sdHw(typeof s.sd === "object" ? s.sd[rowCoreSet(r)] : s.sd, n);
}

// ---- scales -----------------------------------------------------------------
const log10 = (v) => Math.log10(v);
function logMap(d0, d1, r0, r1) {
  const a = log10(d0), b = log10(d1);
  return (v) => r0 + (log10(v) - a) / (b - a) * (r1 - r0);
}
function linMap(d0, d1, r0, r1) {
  return (v) => (d1 === d0 ? r0 : r0 + (v - d0) / (d1 - d0) * (r1 - r0));
}
// a round tick step — 1, 2 or 5 × 10^k, at least `min` — giving about `n` intervals over `span`
function niceStep(span, n = 5, min = 1) {
  const raw = span / n;
  if (!(raw > 0)) return min || 1;
  const mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
  return Math.max(min, (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag);
}

// ---- SVG helpers ------------------------------------------------------------
// An explicit `fill` (a real-speech label in R_GREEN, a Zyphra name in R_RED) is set as an
// inline style: the classes' CSS fill would otherwise win over the attribute.
function stext(cls, x, y, str, extra) {
  const a = { class: cls, x, y };
  if (extra) Object.assign(a, extra);
  const t = svgEl("text", a);
  if (extra && extra.fill) t.style.fill = extra.fill;
  t.textContent = str;
  return t;
}

function newSvg(W, H) {
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, preserveAspectRatio: "none" });
  svg.style.width = W + "px"; svg.style.height = H + "px";
  return svg;
}

// drawing width: the container's, but never so narrow that the plot area left between
// the label margins (`margins` = ml + mr) squeezes the axis into overlapping ticks, nor
// below `floor` while the container itself is at least that wide. A narrower container
// (a phone) drops the floor and the plot minimum shrinks to NARROW_PLOT_W, so most charts
// fit it (their tick labels thin out through tickStride); `plotMin` raises that minimum
// for a plot whose own labels need more (e.g. column headings). A drawing still wider
// than its box scrolls sideways behind an edge fade (syncScrollCue, app.css .scrolls-x).
const MIN_PLOT_W = 200, NARROW_PLOT_W = 120;
function chartWidth(chart, floor, margins, plotMin = 0) {
  const cw = chart.clientWidth;
  return cw < floor ? Math.max(cw, margins + Math.max(NARROW_PLOT_W, plotMin))
    : Math.max(cw, margins + Math.max(MIN_PLOT_W, plotMin));
}

// Evenly spaced tick labels `px` apart and up to `labelW` wide: label every k-th one so
// neighbours keep an 8px gap (k = 1 when they already fit). Narrow screens draw charts
// at their minimum width, where every label would collide.
function tickStride(px, labelW) {
  return Math.max(1, Math.ceil((labelW + 8) / Math.max(px, 1)));
}

// x-axis title under the plot: centred on `cx`, kept inside the visible part of the
// drawing — [0, W], or [0, the chart box's width] when the drawing is wider and scrolls
// sideways (phones), so the title reads without scrolling. A title wider than that breaks
// at the space nearest its middle onto two lines, the first one line (13px) higher; a line
// still wider than the visible part is condensed to fit it (textLength). Callers leave
// mb ≥ 44 so two lines clear the tick labels.
function axisTitle(chart, cx, y, str, W) {
  // the visible span [4, R]: a drawing that scrolls keeps clear of its right edge fade
  const V = Math.min(W, chart.clientWidth || W), R = V - (W > V ? 36 : 4);
  const width = (s) => labelWidth(chart, "axis-lab", [s]);
  let lines = [str];
  if (width(str) + 4 > R) {
    let cut = -1;
    for (let i = str.indexOf(" "); i >= 0; i = str.indexOf(" ", i + 1))
      if (cut < 0 || Math.abs(i - str.length / 2) < Math.abs(cut - str.length / 2)) cut = i;
    if (cut > 0) lines = [str.slice(0, cut).trim(), str.slice(cut + 1).trim()];
  }
  const g = svgEl("g", {});
  lines.forEach((s, i) => {
    const w = width(s), fit = R - 4;
    const x = w > fit ? 4 + fit / 2 : Math.min(Math.max(cx, w / 2 + 4), R - w / 2);
    const extra = { "text-anchor": "middle" };
    if (w > fit) Object.assign(extra, { textLength: fit, lengthAdjust: "spacingAndGlyphs" });
    g.append(stext("axis-lab", x, y - (lines.length - 1 - i) * 13, s, extra));
  });
  return g;
}

// A chip or pill row that scrolls sideways (app.css, narrow screens) is rebuilt on every
// pick, which resets it to the start: bring the active (.on) child back into view. No-op
// when the row fits (desktop) or is hidden.
function revealChip(box) {
  const on = box.querySelector(":scope > .on");
  if (!on || box.scrollWidth <= box.clientWidth) return;
  box.scrollLeft += on.getBoundingClientRect().left - box.getBoundingClientRect().left
    - (box.clientWidth - on.offsetWidth) / 2;
}

function mark(elm, name, emph) {
  elm.setAttribute("data-s", name);
  if (emph) elm.setAttribute("data-emph", "");
  return elm;
}

// ---- one look for every view: legend keys and row bands -----------------------
// A legend is a row of keys (`.bins-legend` > `.leg-key`): a 26×12 glyph and its label.
// `keys` are {glyph, color, label} (glyph: a LEGEND_GLYPH name) or {draw(svg), label};
// LEGEND.zyphra / LEGEND.real(label) are the two keys every system chart shares. With
// `models`, the cloning-condition legend (†◇‡) follows when one of them carries a marker.
const LEGEND_GLYPH = {
  dot: (s, c) => s.append(svgEl("circle", { cx: 13, cy: 6, r: 4.5, fill: c })),
  ring: (s, c) => s.append(svgEl("circle", { cx: 13, cy: 6, r: 4.5, fill: "none", stroke: c, "stroke-width": 1.6 })),
  diamond: (s, c) => s.append(svgEl("path", { d: "M13 0 L19 6 L13 12 L7 6 Z", fill: c })),
  faint: (s, c) => s.append(svgEl("circle", { cx: 13, cy: 6, r: 3, fill: c, opacity: 0.55 })),
  square: (s, c) => s.append(svgEl("rect", { x: 8.5, y: 1.5, width: 9, height: 9, fill: "none", stroke: c, "stroke-width": 1.4 })),
  ci: (s, c) => {
    s.append(svgEl("line", { x1: 2, y1: 6, x2: 24, y2: 6, stroke: R_MID, "stroke-width": 2 }));
    s.append(svgEl("circle", { cx: 13, cy: 6, r: 4.5, fill: c }));
  },
  line: (s, c) => s.append(svgEl("line", { x1: 2, y1: 6, x2: 24, y2: 6, stroke: c, "stroke-width": 2 })),
  dashed: (s, c) => s.append(svgEl("line", { x1: 2, y1: 6, x2: 24, y2: 6, stroke: c, "stroke-width": 1.6, "stroke-dasharray": "4 3" })),
  tick: (s, c) => s.append(svgEl("line", { x1: 13, y1: 1, x2: 13, y2: 11, stroke: c, "stroke-width": 2 })),
  rule: (s, c) => s.append(svgEl("line", { x1: 13, y1: 0, x2: 13, y2: 12, stroke: c, "stroke-width": 1.4, "stroke-dasharray": "4 3" })),
};
const LEGEND = {
  zyphra: { glyph: "dot", color: R_RED, label: "Zyphra system" },
  real: (label = "real speech") => ({ glyph: "rule", color: R_GREEN, label }),
};
function legendKeys(box, keys, models) {
  box.innerHTML = "";
  keys.forEach((k) => {
    const s = svgEl("svg", { width: 26, height: 12, viewBox: "0 0 26 12", "aria-hidden": "true" });
    if (k.draw) k.draw(s); else LEGEND_GLYPH[k.glyph](s, k.color || R_PRIMARY);
    const key = el("span", "leg-key");
    key.append(s, document.createTextNode(k.label));
    box.append(key);
  });
  const cond = models && condLegendFor(models);
  if (cond) box.append(el("span", "leg-key leg-cond", cond));
}

// the alternating band behind every other row of a row chart (row i, centred on yc)
function rowBand(svg, i, x, yc, w, rowH) {
  if (i % 2 === 1) svg.append(svgEl("rect", { x, y: yc - rowH / 2, width: w, height: rowH, fill: R_FAINT, opacity: 0.45 }));
}

// ---- interactivity: hover-to-focus (dim others) + pin + mouse tooltip -------
// Every element carrying series data gets data-s=<name>; the primary line paths
// also get data-emph so focus can emphasise + raise them (the owid line-chart
// idiom). Hit targets are wide transparent overlays so thin lines are easy to
// grab. Focus is applied by mutating the live SVG, not by re-rendering.

// tooltip at the mouse, inside chartSel's coordinate frame. It is centred above the
// pointer (CSS translate(-50%, -120%)) and the chart clips overflow, so keep it inside:
// clamp it sideways, and flip it below the pointer when there is no room above. On
// narrow screens the chart scrolls sideways (app.css), so the tip's absolute left is
// in scrolled-content coordinates: offset by scrollLeft and clamp to the visible part.
function makeTip(chartSel, tipSel) {
  return {
    show(html, ev) {
      const chart = $(chartSel), tip = $(tipSel), r = chart.getBoundingClientRect();
      tip.innerHTML = html;
      tip.hidden = false;
      const w = tip.offsetWidth, h = tip.offsetHeight;
      const x = ev.clientX - r.left, y = ev.clientY - r.top - 8;
      tip.style.left = chart.scrollLeft + Math.min(Math.max(x, w / 2 + 4), r.width - w / 2 - 4) + "px";
      tip.style.top = (y - 1.2 * h < 0 ? y + 1.2 * h + 24 : y) + "px";
    },
    hide() { $(tipSel).hidden = true; },
  };
}

// setFocus(name): dim every [data-s] except `name`, apply opts.emph to the
// [data-s][data-emph] primaries, run opts.after. A focus target absent from the
// current chart (e.g. a pin not among a plate's top-N) must not dim everything —
// it is treated as no focus. Returns the effective name. With no focus, a chart registered
// with cmpChart rests the systems outside the compare set (cmpRest).
//   opts: { dim: "0.1", emph(elm, focused), after(chart, name) }
function makeFocus(chartSel, opts) {
  opts = opts || {};
  return function setFocus(name) {
    const chart = $(chartSel);
    if (name) {
      let found = false;
      chart.querySelectorAll("[data-s]").forEach((e) => { if (e.getAttribute("data-s") === name) found = true; });
      if (!found) name = null;
    }
    // the focus and the drawing it was applied to: a redraw without a focus call leaves the
    // focus stale (installA11y then applies the compare rest)
    chart.dataset.focus = name || "";
    chart._focusMark = chart.querySelector("[data-s]");
    chart.querySelectorAll("[data-s]").forEach((e) => {
      const s = e.getAttribute("data-s");
      e.style.opacity = name ? (s === name ? "" : (opts.dim || "0.1")) : cmpRest(chart, s);
    });
    if (opts.emph) {
      chart.querySelectorAll("[data-s][data-emph]").forEach((e) => {
        opts.emph(e, !!(name && e.getAttribute("data-s") === name));
      });
    }
    if (opts.after) opts.after(chart, name);
    return name;
  };
}

// wire enter/move/leave/click on an element to focus `name` and show `rec`'s
// tip; click toggles the pin held in state.pin
function makeBind(focus, tip, state, summary) {
  return function bind(elm, name, rec, col) {
    elm.style.cursor = "pointer";
    elm.addEventListener("mouseenter", (ev) => { focus(name); if (rec) tip.show(summary(rec, col), ev); });
    elm.addEventListener("mousemove", (ev) => { if (rec) tip.show(summary(rec, col), ev); });
    elm.addEventListener("mouseleave", () => { focus(state.pin); if (!state.pin) tip.hide(); });
    elm.addEventListener("click", (ev) => {
      ev.stopPropagation();
      state.pin = state.pin === name ? null : name;
      focus(state.pin);
      if (!state.pin) tip.hide();
    });
  };
}

// a wide transparent overlay so a thin path/line is easy to hover
function makeHit(bind) {
  return function hit(svg, d, name, rec, col) {
    const h = svgEl("path", { d, fill: "none", stroke: "transparent", "stroke-width": "12", "pointer-events": "stroke" });
    bind(h, name, rec, col);
    svg.append(h);
  };
}

// ---- the compare set (app.js STATE.compare): charts dim the systems outside it -------------
// A chart opts in with cmpChart(selector, resolve): resolve(data-s name) -> the raw results/ ids
// the mark belongs to (default: the name split on "|", as families keys "a|b|family").
const CMP_DIM = "0.3";
const CMP_CHARTS = new Map();   // chart element id -> resolve
function cmpChart(sel, resolve = (s) => s.split("|")) { CMP_CHARTS.set(sel.replace(/^#/, ""), resolve); }
function cmpRest(chart, s) {
  const res = CMP_CHARTS.get(chart.id);
  if (!res || !STATE.compare.length || !STATE.cmpDim) return "";
  const ids = (res(s) || []).filter(Boolean);
  return !ids.length || ids.some((m) => STATE.compare.includes(m) || isBaseline(m) || isRealSpeech(m)) ? "" : CMP_DIM;
}
// is a focus (hover or pin) shown on `chart`'s current drawing?
const focusLive = (chart) => !!chart.dataset.focus && !!chart._focusMark && chart._focusMark.isConnected;

// ---- data loading -----------------------------------------------------------
// Fetch-and-cache a view's payload on state.data. Failure does NOT latch: a
// transient apiGet error (server briefly down, cache mid-rebuild) is retried on
// the next render instead of permanently showing "no cache on disk". Concurrent
// callers (two renders racing, two views sharing a payload) share one request.
//   ok(d)   -> truthy when the payload is usable (also gates the cached value)
//   init(d) -> optional one-time state setup after a fresh load
const _cacheInflight = new Map();   // url -> pending apiGet promise
async function ensureCache(state, url, ok, init) {
  if (state.data) return !!ok(state.data);
  let p = _cacheInflight.get(url);
  if (!p) {
    p = apiGet(url).finally(() => _cacheInflight.delete(url));
    _cacheInflight.set(url, p);
  }
  try {
    const d = await p;
    if (state.data) return !!ok(state.data);   // a concurrent caller already stored it
    if (!d || d.error || !ok(d)) return false;
    state.data = d;
    if (init) init(d);
    return true;
  } catch (e) { return false; }
}

// ---- the shared core set ------------------------------------------------------
// The dataset a view shows under the shared core set (app.js coreSet): `cur` (a key of
// `list`) when the view sits on a view-local dataset (coreOf → null) or already on the
// core set's, else the first dataset of `list` holding coreSet() — order `list` by
// preference — else `cur`. coreOf(d) names the core set a dataset holds, or null.
function followCoreSet(cur, list, coreOf, keyOf = (d) => d.key) {
  const want = coreSet();
  const at = list.find((d) => keyOf(d) === cur);
  if (!want || (at && (!coreOf(at) || coreOf(at) === want))) return cur;
  const hit = list.find((d) => coreOf(d) === want);
  return hit ? keyOf(hit) : cur;
}
// reliability / frequency datasets: "models" = the Clean systems, "models_<set>" another set's
function modelsCoreSet(d) {
  const set = d.key === "models" ? "clean" : d.key.startsWith("models_") ? d.key.slice(7) : null;
  return SET_ORDER.includes(set) ? set : null;
}

// A seg's pick in the address (app.js urlState): obj[prop], one of the `attr` values of
// the buttons under `sel`, left out at `dflt`; an unknown value applies as `dflt`.
function urlSeg(view, key, sel, attr, obj, prop, dflt) {
  urlState(view, key,
    () => (obj[prop] === dflt ? null : obj[prop]),
    (v) => { obj[prop] = $$(`${sel} button`).some((b) => b.dataset[attr] === v) ? v : dflt; });
}

// redraw on resize while the view is active: `view` is a STATE.view name, or a function
// saying whether the chart is showing (a view with several modes)
function bindChartResize(chartSel, view, hasData, redraw) {
  const target = $(chartSel);
  if (!target) return;
  const showing = typeof view === "function" ? view : () => STATE.view === view;
  let raf = 0;
  new ResizeObserver(() => {
    if (typeof STATE === "undefined" || !showing() || !hasData()) return;
    cancelAnimationFrame(raf);
    // the view may have changed before the frame: a hidden view must not redraw (it would
    // lay out against a zero-width box)
    raf = requestAnimationFrame(() => { if (showing()) redraw(); });
  }).observe(target);
}

// ---- accessibility: one mechanism for every view ------------------------------
// Views build their controls and charts freely; one observer keeps them labelled:
// - a toggle button (a `.seg` / `.rank-pills` pill, a `.lang-chip`, or any button that
//   carries `.on`) exposes aria-pressed = whether it is `.on`;
// - a chart <svg> gets role="img" and an aria-label naming its view heading, its panel
//   title and its axis titles; decorative svgs (aria-hidden, inside a button, link or
//   legend key, or carrying a role of their own) are left alone;
// - a chart box (.scope-chart) whose drawing is wider than itself gets `.scrolls-x` (the
//   app.css edge fade), `.scrolled` once moved off its start and `.at-end` at its end, and a
//   chart registered with cmpChart rests the systems outside the compare set;
// - a language chip showing a bare code gets the language's name as its title, and the
//   repository paths in the prose (LINKIFY_SEL) become links.
const TOGGLE_SEL = ".seg > button, .rank-pills > button, button.lang-chip, button.on";
function syncPressed(b) {
  const on = String(b.classList.contains("on"));
  if (b.getAttribute("aria-pressed") !== on) b.setAttribute("aria-pressed", on);
}

const PANEL_TITLE_SEL = "h3, h4, [class*='title']";
function chartLabel(svg) {
  const parts = [];
  const add = (s) => {
    s = (s || "").replace(/\s+/g, " ").trim();
    if (s && !parts.includes(s)) parts.push(s);
  };
  const sec = svg.closest("section, aside");
  const h = sec && sec.querySelector("h2");
  if (h) add(h.textContent);
  // the panel title: the nearest heading-like element before the svg's own branch
  for (let a = svg; a && a !== sec && a.parentElement; a = a.parentElement) {
    let t = null;
    for (let p = a.previousElementSibling; p && !t; p = p.previousElementSibling)
      t = p.matches(PANEL_TITLE_SEL) ? p : p.querySelector(PANEL_TITLE_SEL);
    if (t) { add(t.textContent); break; }
  }
  svg.querySelectorAll("text.axis-lab").forEach((t) => add(t.textContent));
  return parts.length ? parts.join(" — ") : "chart";
}
function labelChart(svg) {
  if (!svg.isConnected || svg.getAttribute("aria-hidden") === "true") return;
  if (svg.hasAttribute("role") && !svg.hasAttribute("data-autolabel")) return;
  if (svg.parentElement.closest("svg, button, a, .leg-key")) return;
  svg.setAttribute("role", "img");
  svg.setAttribute("data-autolabel", "");
  svg.setAttribute("aria-label", chartLabel(svg));
}

function syncScrollCue(box) {
  const over = box.scrollWidth > box.clientWidth + 1;
  box.classList.toggle("scrolls-x", over);
  box.classList.toggle("scrolled", over && box.scrollLeft > 1);
  box.classList.toggle("at-end", over && box.scrollLeft + box.clientWidth >= box.scrollWidth - 1);
  if (over && !box.hasAttribute("data-cue")) {
    box.setAttribute("data-cue", "");
    box.addEventListener("scroll", () => syncScrollCue(box), { passive: true });
  }
}

// Repository paths named in the prose (notes, ledes, source lines, "not shown" lines) link to
// the file on GitHub. Matched with matchAll / replace only: the /g regex is shared, and .test
// would carry its lastIndex from one call to the next.
const REPO_URL = "https://github.com/Zyphra/ZTTS3-Eval/blob/main/";
const REPO_PATH_RE = /\b(?:(?:scripts|utils|docs|assets|explorer|tests)\/[\w./-]+\.(?:py|md|html|json|sh)|RESULTS_[A-Z_]+\.md)\b/g;
const LINKIFY_SEL = ".bins-note, .chart-source, .panel-note, .lede, .chart-missing";
// every path in the text under `root` outside a link becomes one (idempotent: a linked
// path's text sits inside its <a>)
function linkifyRepo(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => (n.parentElement && n.parentElement.closest("a") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
  });
  const hits = [];
  for (let n = walker.nextNode(); n; n = walker.nextNode()) hits.push(n);
  hits.forEach((n) => {
    const s = n.nodeValue, ms = [...s.matchAll(REPO_PATH_RE)];
    if (!ms.length) return;
    const frag = document.createDocumentFragment();
    let at = 0;
    ms.forEach((m) => {
      if (m.index > at) frag.append(s.slice(at, m.index));
      const a = el("a", "repo-link", m[0]);
      a.href = REPO_URL + m[0];
      a.target = "_blank";
      a.rel = "noopener";
      frag.append(a);
      at = m.index + m[0].length;
    });
    if (at < s.length) frag.append(s.slice(at));
    n.replaceWith(frag);
  });
}
// a language chip showing a bare code gets the language's name on hover ("de" → German)
function langChipTitle(b) {
  if (b.title) return;
  const t = b.firstChild && b.firstChild.nodeType === 3 ? b.firstChild.nodeValue.trim() : "";
  if (!/^[a-z]{2,3}$/.test(t)) return;
  const nm = langName(t);
  if (nm !== t) b.title = nm;
}

(function installA11y() {
  const scan = (n) => {
    if (n.nodeType !== 1) return;
    if (n.matches(TOGGLE_SEL)) syncPressed(n);
    n.querySelectorAll(TOGGLE_SEL).forEach(syncPressed);
    if (n.localName === "svg") labelChart(n);
    n.querySelectorAll("svg").forEach(labelChart);
    if (n.matches("button.lang-chip")) langChipTitle(n);
    n.querySelectorAll("button.lang-chip").forEach(langChipTitle);
  };
  // the prose blocks whose text changed: their repository paths become links
  const prose = (n, out) => {
    if (n.nodeType !== 1) return;
    const host = n.closest(LINKIFY_SEL);
    if (host) out.add(host);
    else n.querySelectorAll(LINKIFY_SEL).forEach((x) => out.add(x));
  };
  const boxes = new Set();
  let raf = 0;
  new MutationObserver((muts) => {
    const texts = new Set();
    muts.forEach((m) => {
      if (m.type === "attributes") {
        const b = m.target;
        if (b.localName === "button" && (b.matches(TOGGLE_SEL) || b.hasAttribute("aria-pressed"))) syncPressed(b);
        return;
      }
      m.addedNodes.forEach(scan);
      prose(m.target, texts);
      m.addedNodes.forEach((n) => prose(n, texts));
      const box = m.target.closest && m.target.closest(".scope-chart");
      if (box) boxes.add(box);
    });
    texts.forEach(linkifyRepo);
    if (boxes.size && !raf) {
      raf = requestAnimationFrame(() => {
        raf = 0;
        boxes.forEach((box) => {
          syncScrollCue(box);
          // a drawn (or redrawn) chart without a live focus rests the systems outside the
          // compare set
          if (CMP_CHARTS.has(box.id) && !focusLive(box))
            box.querySelectorAll("[data-s]").forEach((e) => { e.style.opacity = cmpRest(box, e.getAttribute("data-s")); });
        });
        boxes.clear();
      });
    }
  }).observe(document.body, { subtree: true, childList: true, attributes: true, attributeFilter: ["class"] });
  scan(document.body);
  document.body.querySelectorAll(LINKIFY_SEL).forEach(linkifyRepo);
  // a window resize changes a chart box's width without touching its children
  window.addEventListener("resize", () => $$(".scope-chart.scrolls-x, .scope-chart[data-cue]").forEach(syncScrollCue));
})();

// ---- end labels that never overlap (reliability survival/slopegraph/duration, frequency) ----
// dodgeLabels(ys, gap, lo, hi): the wanted label centres `ys` moved apart so neighbours keep
// `gap` px, each run of colliding labels shifted as a block to its least-squares spot, inside
// [lo, hi] when they fit there (else from `lo` downwards). Returns the positions in input order.
function dodgeLabels(ys, gap, lo = -Infinity, hi = Infinity) {
  const order = ys.map((_, i) => i).sort((a, b) => ys[a] - ys[b]);
  const blocks = [];   // runs of labels stacked `gap` apart: {start (in order), n, top}
  const fit = (b) => {
    let s = 0;
    for (let k = 0; k < b.n; k++) s += ys[order[b.start + k]] - k * gap;
    b.top = Math.max(lo, Math.min(s / b.n, hi - (b.n - 1) * gap));
  };
  order.forEach((_, i) => {
    const b = { start: i, n: 1, top: 0 };
    fit(b); blocks.push(b);
    for (let p = blocks[blocks.length - 2]; p && p.top + p.n * gap > blocks[blocks.length - 1].top; p = blocks[blocks.length - 2]) {
      p.n += blocks.pop().n; fit(p);
    }
  });
  const out = new Array(ys.length);
  blocks.forEach((b) => { for (let k = 0; k < b.n; k++) out[order[b.start + k]] = b.top + k * gap; });
  return out;
}

// drawEndLabels(svg, labels, lo, hi): a `.series-lab` name right of each line end
// {x, y, text, color, name} (`name` = the series' data-s for focus), dodged within [lo, hi];
// a label moved off its line end gets a thin leader line back to it. A page-colour halo keeps
// a label legible where it crosses other lines.
function drawEndLabels(svg, labels, lo, hi) {
  const ys = untangleEndLabels(labels, dodgeLabels(labels.map((l) => l.y), 16, lo, hi), 16);   // a 12px label's box is 15px tall
  labels.forEach((l, i) => {
    if (Math.abs(ys[i] - l.y) > 1.5)
      mark(svg.appendChild(svgEl("line", { x1: l.x + 3, y1: l.y, x2: l.x + 8, y2: ys[i], stroke: l.color, "stroke-width": 0.8, opacity: 0.7 })), l.name);
    mark(svg.appendChild(stext("series-lab", l.x + 10, ys[i], l.text, {
      fill: l.color, "dominant-baseline": "middle",
      stroke: "#f4f4f2", "stroke-width": 3, "stroke-linejoin": "round", "paint-order": "stroke",
    })), l.name);
  });
}

// The slots dodgeLabels hands out keep the line ends' vertical order. Where ends sit at about
// one height but apart in x (survival tails all stop at the 1/n floor), that order can run a
// leader through another label or lay a label over another line's end dot. Each stack of
// slots is reassigned to the order of its labels with the fewest such collisions (every
// order of a stack of up to 7; a taller one starts from the labels by x and swaps neighbours).
const _endLabCtx = document.createElement("canvas").getContext("2d");
function untangleEndLabels(labels, ys, gap) {
  const n = labels.length;
  if (n < 2) return ys;
  _endLabCtx.font = `600 12px ${getComputedStyle(document.documentElement).getPropertyValue("--sans") || "sans-serif"}`;
  const w = labels.map((l) => _endLabCtx.measureText(l.text).width);
  const out = ys.slice(), half = gap / 2 - 0.5, DOT = 3.4;
  // the x span of label i's leader (x+3, y) → (x+8, out[i]) between heights a and b
  const leadX = (i, a, b) => {
    const l = labels[i], y0 = l.y, y1 = out[i];
    const lo = Math.max(Math.min(y0, y1), a), hi = Math.min(Math.max(y0, y1), b);
    if (lo > hi) return null;
    if (Math.abs(y1 - y0) < 1e-6) return [l.x + 3, l.x + 8];
    const at = (y) => l.x + 3 + 5 * (y - y0) / (y1 - y0);
    return [Math.min(at(lo), at(hi)), Math.max(at(lo), at(hi))];
  };
  const hasLead = (i) => Math.abs(out[i] - labels[i].y) > 1.5;
  // a leader through a label's text weighs most; a label over another line's end dot or two
  // crossing leaders less; the labels' total distance from their ends breaks ties
  const collisions = () => {
    let c = 0;
    for (let j = 0; j < n; j++) {
      const bx0 = labels[j].x + 10, bx1 = bx0 + w[j], by0 = out[j] - half, by1 = out[j] + half;
      for (let i = 0; i < n; i++) {
        if (i === j) continue;
        const l = labels[i];
        if (l.x + DOT >= bx0 && l.x - DOT <= bx1 && l.y + DOT >= by0 && l.y - DOT <= by1) c += 1;
        const s = hasLead(i) && leadX(i, by0, by1);
        if (s && s[1] >= bx0 && s[0] <= bx1) c += 2;
      }
    }
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      // two leaders cross when their x spans meet and their order flips between the ends
      if (!hasLead(i) || !hasLead(j) || labels[i].x + 8 < labels[j].x + 3 || labels[j].x + 8 < labels[i].x + 3) continue;
      if ((labels[i].y - labels[j].y) * (out[i] - out[j]) < 0) c += 1;
    }
    let d = 0;
    for (let i = 0; i < n; i++) d += Math.abs(out[i] - labels[i].y);
    return c + d * 1e-4;
  };
  let cost = collisions();
  if (cost < 1) return out;
  // stacks: runs of slots `gap` apart, top to bottom
  const bySlot = out.map((_, i) => i).sort((a, b) => out[a] - out[b]);
  const stacks = [];
  bySlot.forEach((i, k) => {
    if (k && out[i] - out[bySlot[k - 1]] <= gap + 0.5) stacks[stacks.length - 1].push(i);
    else stacks.push([i]);
  });
  const assign = (s, slots, cand) => cand.forEach((i, k) => { out[i] = slots[k]; });
  stacks.filter((s) => s.length > 1).forEach((s) => {
    const slots = s.map((i) => out[i]);
    let best = s.slice();
    const tryOrder = (cand) => {
      assign(s, slots, cand);
      const c = collisions();
      if (c < cost) { cost = c; best = cand.slice(); }
    };
    if (s.length <= 7) {
      // every order of a small stack (≤ 5040)
      const perm = (rest, acc) => {
        if (!rest.length) { tryOrder(acc); return; }
        rest.forEach((i, k) => perm(rest.slice(0, k).concat(rest.slice(k + 1)), acc.concat([i])));
      };
      perm(s, []);
    } else {
      // a tall stack: the labels by x (rightmost nearest ends below, or above), then
      // neighbouring swaps while they help
      const byX = s.slice().sort((a, b) => labels[a].x - labels[b].x);
      tryOrder(byX); tryOrder(byX.slice().reverse());
      for (let pass = 0; pass < s.length; pass++) {
        let improved = false;
        for (let k = 0; k + 1 < s.length; k++) {
          const cand = best.slice();
          [cand[k], cand[k + 1]] = [cand[k + 1], cand[k]];
          const before = cost;
          tryOrder(cand);
          if (cost < before) improved = true;
        }
        if (!improved) break;
      }
    }
    assign(s, slots, best);
  });
  return out;
}

// ellipsize(chart, cls, str, maxW): `str` as drawn in `chart` with class `cls`, cut to at most
// `maxW` px with a trailing ellipsis (unchanged when it fits). The caller keeps the full text
// in a <title> or the tooltip.
function ellipsize(chart, cls, str, maxW) {
  const probe = svgEl("svg", {});
  probe.style.cssText = "position:absolute;visibility:hidden;width:0;height:0";
  const t = svgEl("text", { class: cls });
  t.textContent = str;
  probe.append(t);
  chart.append(probe);
  let out = str;
  if (t.getComputedTextLength() > maxW) {
    let lo = 0, hi = str.length - 1;
    while (lo < hi) {
      const m = (lo + hi + 1) >> 1;
      t.textContent = str.slice(0, m).trimEnd() + "…";
      if (t.getComputedTextLength() <= maxW) lo = m; else hi = m - 1;
    }
    out = str.slice(0, lo).trimEnd() + "…";
  }
  probe.remove();
  return out;
}

// ---- universal click-to-drawer binding for any [data-s] mark in a chart --------------------
// Clicking any plotted point/bar/line/label with data-s="<system>" opens the per-item
// results and audio drawer for that (model, task, lang) pair.
function bindChartDrawer(chartSel, resolveTarget) {
  const chart = $(chartSel);
  if (!chart || chart._drawerBound) return;
  chart._drawerBound = true;
  chart.addEventListener("click", (ev) => {
    const elm = ev.target && ev.target.closest ? ev.target.closest("[data-s]") : null;
    if (!elm) return;
    const raw = elm.getAttribute("data-s");
    if (!raw || raw === "real" || raw === "gt" || raw === "__real__") return;
    const target = resolveTarget(raw);
    if (!target || !target[0] || !target[1] || !target[2]) return;
    if (typeof openDrawer === "function") openDrawer(target[0], target[1], target[2]);
  }, true);
}
