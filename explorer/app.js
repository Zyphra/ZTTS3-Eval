/* ============================================================
   ZTTS3 · Eval — explorer (vanilla js, no deps)
   Zyphra theme (see app.css)
   ============================================================ */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const el = (tag, cls, txt) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt != null) n.textContent = txt;
  return n;
};

const arr = (x) => (Array.isArray(x) ? x[0] : x);
// snapshot wer arrays are [mean, l50, clip] — use the clipped value (WER_CLIP)
const clip = (x) => (Array.isArray(x) ? (x.length >= 3 ? x[2] : x[0]) : x);
const fmt2 = (v) => (v == null || isNaN(v) ? null : (+v).toFixed(2));
const fmt1 = (v) => (v == null || isNaN(v) ? null : (+v).toFixed(1));

// `ci` is the 95% interval where one is on record — shown on panel boards, where the
// sampling error of the subsample is the whole reason to be careful with the number.
// `fmt(v, r)` prints row r's value at the decimals its 95% interval supports
// (chart_common.js hwFor / fmtCI); MPM span, whose error is unknown, keeps 2.
// `short` stands in for a long label where space is tight (the phone board's pills).
const estFmt = (key, dflt) => (v, r) => fmtCI(v, hwFor(key, r), dflt);
const METRICS = [
  { key: "wer",       label: "WER",   get: (r) => clip(r.wer),      fmt: estFmt("wer"), low: true,
    ci: (r) => ROW_CI.wer(r) },
  { key: "tail50",    label: "Tail>50%", get: (r) => r.tail50,     fmt: estFmt("tail50"), low: true  },
  { key: "spk_xutt",  label: "SPK held-out", short: "SPK ho", get: (r) => r.spk_xutt, fmt: estFmt("spk_xutt"), low: false },
  { key: "spk",       label: "SPK prompt", short: "SPK pr", get: (r) => r.spk,     fmt: estFmt("spk"), low: false },
  { key: "sota_mos", label: "MOS",   get: (r) => r.sota_mos,     fmt: estFmt("sota_mos"), low: false,
    ci: (r) => ROW_CI.sota_mos(r) },
  { key: "mpm_span",  label: "MPM (Clean only)", short: "MPM", get: (r) => r.mpm_span, fmt: estFmt("mpm_span", 2), low: true  },
  { key: "rhythm_rate_x", label: "Rhythm pace ×ceil", short: "Pace ×ceil", get: (r) => r.rhythm_rate_x, fmt: estFmt("rhythm_rate_x"), low: true },
  { key: "rhythm_x",  label: "Rhythm pause ×ceil", short: "Pause ×ceil", get: (r) => r.rhythm_x, fmt: estFmt("rhythm_x"), low: true },
  { key: "pitch_range_x", label: "Pitch range ×ceil", short: "Pitch ×ceil", get: (r) => r.pitch_range_x, fmt: estFmt("pitch_range_x"), low: true },
  { key: "paired_dur", label: "Dur |log2|", get: (r) => r.paired_dur, fmt: estFmt("paired_dur"), low: true },
  { key: "paired_pause", label: "Pause Δ", get: (r) => r.paired_pause, fmt: estFmt("paired_pause"), low: true },
  { key: "paired_range", label: "Range |log2|", get: (r) => r.paired_range, fmt: estFmt("paired_range"), low: true },
  { key: "n",         label: "N",     get: (r) => r.n,             fmt: (v) => (v == null ? null : String(v)), low: false, neutral: true },
];
const METRIC = Object.fromEntries(METRICS.map((m) => [m.key, m]));

const DEFAULT_VIEW = (typeof window !== "undefined" && window.ZTTS3_DEFAULT_VIEW) || "board";
const STATE = {
  snap: null,
  task: null,
  lang: null,
  metric: "wer",
  view: DEFAULT_VIEW,
  prosodyMode: "distances", // the prosody view's mode: distances | speaking | mpm
  sortKey: "wer",
  sortDir: null, // 'asc' | 'desc'
  filter: "",
  boardOpen: null, // phone board: the model whose row is expanded
  // grid colour range: `gridClip` trims that percent of the cells off EACH end of the
  // automatic range; `gridRange[metric]` = manual {lo, hi} (either null = automatic)
  gridClip: 0,
  gridRange: {},
  // grid row order: `key` = "name", "agg" (the aggregate column) or a language code;
  // `dir` null = the column's default (names A→Z, values better-first), like sortDir
  gridSort: { key: "name", dir: null },
  // the peer views' systems (sysShown): "models" (no training checkpoints), "checkpoints"
  // (only them) or "all"; references and compared systems always show
  scope: "models",
  // the compare set (setCompare): up to COMPARE_MAX raw results/ ids, the first the Δ
  // reference; `cmpDim` = charts rest the systems outside it (chart_common cmpRest)
  compare: [],
  cmpDim: true,
  // the language picked last in any view (pickLang / adoptLang)
  focusLang: null,
  // the grid's cells: "values" or "delta" (Δ vs the first compared system); its language
  // columns "alpha" (A→Z) or "hard" (worst mean first)
  gridMode: "values",
  gridCols: "alpha",
};
const COMPARE_MAX = 3;

// ---------------------------------------------------------------------------
// JSONP data loader
// Some content-inspection proxies pass <script> (application/javascript) intact
// but truncate large application/json responses. So we fetch data as JSONP via
// dynamic <script>, in small paginated chunks — the exact delivery path app.js
// itself uses successfully.
// ---------------------------------------------------------------------------
let _cbN = 0;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// GitHub Pages build (explorer/build_static.py) sets window.ZTTS3_STATIC: no server
// behind the page, so each aggregate route GET /api/<name> is a pre-rendered
// api/<name>.json beside index.html (relative: Pages serves under /<repo>/).
// window.ZTTS3_MEDIA, when set, is the R2 base holding the per-utterance drill-down
// (explorer/r2_media.py): utt/<model>/<board task>/<lang>.json + Opus audio.
const STATIC_SITE = !!window.ZTTS3_STATIC;
const MEDIA_BASE = window.ZTTS3_MEDIA || "";

// "/api/meta?x=1" → "api/meta.json?v=<build>": static files take no query of their own;
// the build id (build_static.build_id) keeps a browser from reusing a previous build's copy
async function staticGet(path) {
  const url = path.split("?")[0].replace(/^\//, "") + ".json" +
    (window.ZTTS3_BUILD ? `?v=${window.ZTTS3_BUILD}` : "");
  const resp = await fetch(url);
  if (!resp.ok) throw new Error("HTTP " + resp.status + " " + url);
  return resp.json();
}

function jsonp(path, timeoutMs = 20000) {
  return new Promise((resolve, reject) => {
    const cb = "__ztts3cb" + (++_cbN);
    const sep = path.includes("?") ? "&" : "?";
    const s = document.createElement("script");
    let done = false;
    const finish = (fn, arg) => { if (done) return; done = true; clearTimeout(to); try { delete window[cb]; } catch (e) { window[cb] = undefined; } s.remove(); fn(arg); };
    const to = setTimeout(() => finish(reject, new Error("timeout loading " + path)), timeoutMs);
    window[cb] = (data) => finish(resolve, data);
    s.onerror = () => finish(reject, new Error("network error loading " + path));
    // if the script loaded but never called our callback, it was truncated/blocked
    s.onload = () => setTimeout(() => finish(reject, new Error("response truncated or blocked: " + path)), 0);
    // the serve-time token (minted into index.html) unlocks the JSONP path —
    // without it the server answers plain JSON, which a <script> can't read
    s.src = path + sep + "cb=" + cb + "&t=" + encodeURIComponent(window.ZTTS3_TOKEN || "") + "&_=" + _cbN;
    document.head.appendChild(s);
  });
}

async function jsonpRetry(path, tries = 4) {
  let last;
  for (let i = 0; i <= tries; i++) {
    try { return await jsonp(path); }
    catch (e) { last = e; if (i < tries) await sleep(650); }
  }
  throw last;
}

// Primary loader: normal fetch + JSON. Pages are small (~4KB gzipped) so they
// sail through. If a body still arrives truncated (JSON.parse throws) we retry,
// then fall back to JSONP for that request — so a hostile proxy can't blank us.
let _bust = 0;
async function apiGet(path, tries = 3) {
  if (STATIC_SITE) return staticGet(path);
  for (let i = 0; i <= tries; i++) {
    try {
      const u = path + (path.includes("?") ? "&" : "?") + "_=" + (++_bust);
      const resp = await fetch(u, { cache: "no-store" });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      return JSON.parse(await resp.text()); // throws on a truncated body
    } catch (e) {
      if (i < tries) { await sleep(350); continue; }
      console.warn("plain JSON failed for", path, "→ JSONP fallback:", e.message);
      return jsonpRetry(path);
    }
  }
}

// fetch a large list endpoint as small pages, in parallel, and reassemble
async function pagedGet(baseUrl, total, page = 120) {
  const sep = baseUrl.includes("?") ? "&" : "?";
  const offs = [];
  for (let o = 0; o < total; o += page) offs.push(o);
  const parts = await Promise.all(offs.map((o) => apiGet(`${baseUrl}${sep}offset=${o}&limit=${page}`)));
  parts.sort((a, b) => (a.offset || 0) - (b.offset || 0));
  return parts.flatMap((p) => p.rows || []);
}

// ---------------------------------------------------------------------------
// boot
// ---------------------------------------------------------------------------
async function boot() {
  buildMetricSelect();
  bindConsole();
  bindDrawer();
  bindAddress();
  bindMethodNotes();
  // the view (and prosody mode) apply now, so the right section is marked while the
  // snapshot loads; the rest of the address (task, languages, …, the drawer) once it has
  applyAddress(addressParams());
  loadSnapshot();
}

function applySnapshot(snap) {
  try {
    STATE.snap = snap;
    linkMacroParts(snap.rows);
    initTaskLang();
    STATE.defaultTask = STATE.task;
    const want = applyAddress(addressParams());
    render();
    syncDrawer(want);
    syncUrl();
  } catch (e) {
    console.error("render failed after snapshot loaded:", e);
    $("#board-body").innerHTML =
      `<tr><td class="empty-state">snapshot loaded OK, but rendering threw:<br>` +
      `<small>${e.message}</small><br><br>open the browser console for the full stack trace.</td></tr>`;
  }
  syncMpmMode();
}

// Each ALL row gets `parts` = the language rows it averages (same model and task), so a
// metric without an interval of its own takes the macro of theirs (chart_common hwFor).
function linkMacroParts(rows) {
  const by = new Map();
  rows.forEach((r) => {
    if (r.set === ALL_SET) return;
    const k = `${r.model}|${r.task}`;
    if (!by.has(k)) by.set(k, []);
    by.get(k).push(r);
  });
  rows.forEach((r) => { if (r.set === ALL_SET) r.parts = by.get(`${r.model}|${r.task}`) || []; });
}

// The prosody view has three modes, each its own section under one head and the same
// mode seg (index.html .pro-mode-seg): distances (prosody.js), speaking rate
// (speaking_rate.js) and contour (MPM, mpm.js). STATE.view stays "prosody" in all three.
const PROSODY_MODES = { distances: "renderProsody", speaking: "renderSpeaking", mpm: "renderMPM" };
// bindChartResize predicate of a mode's chart: is the prosody view showing `mode`?
const prosodyShowing = (mode) => () => STATE.view === "prosody" && STATE.prosodyMode === mode;

// ---------------------------------------------------------------------------
// the address: the page state as #key=value pairs
// ---------------------------------------------------------------------------
// view, mode (the prosody view's), task, langs (left out for the default every-language
// pick; empty = none picked), sort (<column>[.asc|.desc]), metric (the grid's), q (the
// model filter) and the open drawer: dd = its model, ddtask = its task, ddlang = its
// levels bottom first ("ALL,en" = the language en drilled into from the all-languages
// breakdown). Defaults are left out. A view change and a drawer open / level push a
// history entry; every other change replaces the current one (syncUrl). Back / Forward
// and an edited hash re-apply the address (bindAddress).
const addressParams = () => new URLSearchParams(location.hash.slice(1));

// View-local state in the address. urlState(view, key, get, set): while `view` is shown
// (a STATE.view key, or "prosody/<mode>" for one prosody mode), key=get() is written
// (get returns a string, or null for the view's default: left out); applying an address
// calls set(value) with the key's value, or null when absent (= back to the default),
// before the view renders. A view calls syncUrl() after changing that state.
const URL_CORE_KEYS = ["view", "mode", "task", "langs", "sort", "metric", "q", "dd", "ddtask", "ddlang",
                       "sys", "cmp", "cmpdim"];
const URL_VIEW_STATE = [];
function urlState(view, key, get, set) {
  if (URL_CORE_KEYS.includes(key) || URL_VIEW_STATE.some((s) => s.key === key))
    throw new Error(`urlState: address key "${key}" is taken`);
  URL_VIEW_STATE.push({ view, key, get, set });
}
// the registered keys of the view shown
const urlViewState = () => URL_VIEW_STATE.filter((s) =>
  s.view === STATE.view || (STATE.view === "prosody" && s.view === `prosody/${STATE.prosodyMode}`));

// the address of the current state; `drawer` false leaves the drawer out (the page under it)
function stateHash(drawer = true) {
  const q = [["view", STATE.view]];
  if (STATE.view === "prosody") q.push(["mode", STATE.prosodyMode]);
  urlViewState().forEach((s) => { const v = s.get(); if (v != null) q.push([s.key, String(v)]); });
  if (STATE.scope !== "models") q.push(["sys", STATE.scope]);
  if (STATE.compare.length) q.push(["cmp", STATE.compare.join(",")]);
  if (!STATE.cmpDim) q.push(["cmpdim", "0"]);
  if (STATE.snap) {
    if (STATE.task !== STATE.defaultTask) q.push(["task", STATE.task]);
    if (STATE.langs.length !== langsForTask(STATE.task).length) q.push(["langs", STATE.langs.join(",")]);
    if (STATE.sortKey !== "wer" || STATE.sortDir) q.push(["sort", STATE.sortKey + (STATE.sortDir ? "." + STATE.sortDir : "")]);
    if (STATE.metric !== "wer") q.push(["metric", STATE.metric]);
    if (STATE.filter) q.push(["q", STATE.filter]);
    if (drawer && DD_STACK.length) {
      const top = DD_STACK[DD_STACK.length - 1];
      q.push(["dd", top.model], ["ddtask", top.task], ["ddlang", DD_STACK.map((l) => l.lang).join(",")]);
    }
  }
  return "#" + q.map(([k, v]) => `${k}=${encodeURIComponent(v).replace(/%2C/g, ",")}`).join("&");
}

// Write the page state into the address (replace, not a new history entry). Every view
// calls it after a state change it wants a reload or a shared link to keep. Before the
// snapshot it does nothing: the address still holds the state the snapshot will restore.
function syncUrl() {
  if (!STATE.snap) return;
  const h = stateHash();
  if (location.hash !== h) history.replaceState(history.state, "", h);
}

function markViewPill() {
  $$("#view-seg button").forEach((x) => x.classList.toggle("on", x.dataset.view === STATE.view));
}

// Apply an address to STATE and the console controls. An unknown view is the board (the
// next syncUrl rewrites the address); the pre-merge #view=speaking / #view=mpm links open
// those prosody modes. Before the snapshot only the view applies. Returns the drawer levels
// the address asks for: syncDrawer opens them once the page under the drawer is drawn.
function applyAddress(hp) {
  let view = hp.get("view") || DEFAULT_VIEW, mode = hp.get("mode");
  if (view === "speaking" || view === "mpm") { mode = view; view = "prosody"; }
  if (!$$("#view-seg button").some((b) => b.dataset.view === view && !b.hidden)) view = DEFAULT_VIEW;
  STATE.view = view;
  if (view === "prosody") STATE.prosodyMode = PROSODY_MODES[mode] ? mode : "distances";
  markViewPill();
  urlViewState().forEach((s) => s.set(hp.get(s.key)));
  // the system scope and the compare set: unknown model ids are kept (they match nothing)
  const sc = hp.get("sys");
  STATE.scope = sc === "checkpoints" || sc === "all" ? sc : "models";
  const cm = hp.get("cmp");
  STATE.compare = cm ? [...new Set(cm.split(",").filter((x) => /^[\w.+-]+$/.test(x)))].slice(0, COMPARE_MAX) : [];
  STATE.cmpDim = hp.get("cmpdim") !== "0";
  if (!STATE.snap) return [];
  const tasks = Array.from($("#sel-task").options, (o) => o.value);
  STATE.task = tasks.includes(hp.get("task")) ? hp.get("task") : STATE.defaultTask;
  $("#sel-task").value = STATE.task;
  const all = langsForTask(STATE.task), picked = hp.get("langs");
  STATE.langs = picked == null ? all.slice() : all.filter((l) => picked.split(",").includes(l));
  STATE.langsTask = STATE.task;
  drawLangPicker();
  const [key, dir] = (hp.get("sort") || "wer").split(".");
  STATE.sortKey = key === "model" || METRIC[key] ? key : "wer";
  STATE.sortDir = dir === "asc" || dir === "desc" ? dir : null;
  STATE.metric = METRIC[hp.get("metric")] ? hp.get("metric") : "wer";
  $("#sel-metric").value = STATE.metric;
  const q = hp.get("q") || "";
  STATE.filter = q.toLowerCase();
  $("#inp-filter").value = q;
  if (q) {   // phones: the filter field shows while it filters
    $("#console").classList.add("searching");
    $("#filter-toggle").setAttribute("aria-expanded", "true");
  }
  // the drawer: one model on one task; only an aggregate (ALL / SEL) has a level above it
  const dd = hp.get("dd"), levels = (hp.get("ddlang") || "").split(",").filter(Boolean).slice(-2);
  if (!dd || !levels.length) return [];
  if (levels.length === 2 && !isAggSet(levels[0])) levels.shift();
  const task = hp.get("ddtask") || STATE.task;
  return levels.map((lang) => ({ model: dd, task, lang }));
}

// Back / Forward and an edited hash: re-apply the address. The page re-renders only when
// its own state changed (stepping between drawer levels leaves the board as it is); a
// drawer closed by ✕ / Esc stepped back over its own entries (closeDrawer) and stays closed
// even when the entry it lands on came from a shared link with the drawer open.
let DD_CLOSING = false;
function bindAddress() {
  const onAddress = () => {
    const hp = addressParams();
    if (DD_CLOSING) { DD_CLOSING = false; ["dd", "ddtask", "ddlang"].forEach((k) => hp.delete(k)); }
    if (!STATE.snap) { applyAddress(hp); return; }
    if (location.hash === stateHash()) return;   // our own write, or already applied
    const page = stateHash(false);
    const want = applyAddress(hp);
    if (stateHash(false) !== page) render();
    syncDrawer(want);
    syncUrl();
  };
  window.addEventListener("popstate", onAddress);
  window.addEventListener("hashchange", onAddress);
}

// The core set every view shares, Clean or In-The-Wild: the source set of the board's
// task (a mini / delta panel counts as its source set), or null for another task. A view
// whose dataset chips include the two core sets opens on coreSet() and, when the user
// picks one of them, calls setCoreSet so the board and the other views follow.
function coreSet() {
  const base = (STATE.task || "").replace(/_(mini|delta)$/, "");
  return SET_ORDER.includes(base) ? base : null;
}
function setCoreSet(set) {
  if (!SET_ORDER.includes(set) || coreSet() === set) return;
  STATE.task = set;
  $("#sel-task").value = set;
  refreshLangPicker();
  syncUrl();
}

// The contour (MPM) mode is measured on Clean only; while no system has MPM data it
// would show the real-speech row alone, so its mode button hides until one does. A deep
// link to the hidden mode falls back to the distances mode.
async function syncMpmMode() {
  if (typeof ensureMpm !== "function") return;
  const ok = await ensureMpm();
  const any = ok && MPM.data.systems.some((s) => !isRealSpeech(s.model));
  $$('.pro-mode-seg button[data-pmode="mpm"]').forEach((b) => { b.hidden = !any; });
  if (!any && STATE.prosodyMode === "mpm") {
    STATE.prosodyMode = "distances";
    if (STATE.view === "prosody") render();
  }
}

async function loadSnapshot() {
  $("#board-body").innerHTML = `<tr><td class="empty-state loading">acquiring snapshot</td></tr>`;
  try {
    const meta = await apiGet("/api/meta");                 // tiny: total + option lists
    // the static site ships the rows whole (Pages gzips them); the server pages them for proxies
    const rows = STATIC_SITE ? (await apiGet("/api/snapshot")).rows
                             : await pagedGet("/api/rows", meta.total, 120);
    applySnapshot({ rows, models: meta.models, tasks: meta.tasks, sets: meta.sets,
                    panels: meta.panels || {}, conditions: meta.conditions || {},
                    condMarker: meta.cond_marker || {}, condLegend: meta.cond_legend || "",
                    charLangs: meta.char_langs || [] });
  } catch (e) {
    console.error("snapshot load failed:", e);
    $("#board-body").innerHTML =
      `<tr><td class="empty-state">couldn't load snapshot from <b>${location.origin}</b><br>` +
      `<small>${e.message}</small><br><br>` +
      `<button id="retry-snap" style="font:inherit;color:var(--bg);background:var(--primary);border:0;border-radius:4px;padding:5px 12px;cursor:pointer">retry</button></td></tr>`;
    const rb = document.getElementById("retry-snap");
    if (rb) rb.onclick = () => loadSnapshot();
  }
}

// Reference rows (mirror of rd_common.is_reference): gt_* (the real recordings),
// whisper_* (ASR diagnostics) and codec_* (the real recordings through an audio codec).
// They are shown as marked rows, never ranked and never part of the gauge ranges. GT and
// Whisper are flat (results/<model>/<set>/, task ""); codec_* nest like systems
// (results/codec_<id>/<task>/<set>/), so their rows carry their real task.
function isFlatBaseline(model) { return /^(?:gt|whisper)_/.test(model); }
function isBaseline(model) { return /^(?:gt|whisper|codec)_/.test(model); }
function gtTaskOf(model) { return model.replace(/^(?:gt|whisper)_/, ""); }
// The join is exact on both sides, and both halves matter:
//   - task === "" — a flat baseline also carries real per-panel rows (build_results.py
//     restricts its full leaf to each panel's items and weights). Matching on the
//     model name alone would replay every one of them onto the full-task board.
//   - gtTaskOf === task, not a prefix — `gt_in-the-wild` is a different data
//     family, not a `clean` variant, and prefix-matching renders its in-the-wild
//     numbers as the FLEURS-R floor.
// A panel board therefore never sees the flat row: the full-set floor is a different
// item set and would misstate every "vs GT" read (see explorer/README.md).
function isBaselineFor(r, task) {
  return isFlatBaseline(r.model) && r.task === "" && gtTaskOf(r.model) === task;
}

// ---------------------------------------------------------------------------
// coreset panels (scripts/coreset/, docs/coreset.md)
// A panel task is a weighted subsample of a full task. Its board cells are the
// weighted estimates built by build_results.py, not plain leaf means, and the two
// kinds mean different things: `mini` estimates the full-set level, `delta` only
// resolves differences between systems. Both need saying on screen — a panel score
// read as if it were a full-set score is the one way to misuse these boards.
// ---------------------------------------------------------------------------
function panelOf(task) { return (STATE.snap.panels || {})[task] || null; }

function panelLabel(task) {
  const p = panelOf(task);
  if (!p) return setLabel(task);
  return `${setLabel(p.source_task || task)} ${p.kind} · k=${p.k_actual}`;
}

function panelNote(task) {
  const p = panelOf(task);
  if (!p) return null;
  const src = p.source_task ? setLabel(p.source_task) : "the full set";
  const prov = `${p.k_actual} items over ${p.langs} langs · selector ${p.selector} · seed ${p.seed}`;
  const docs = `minimum detectable difference and the leave-family-out validation:
                <code>RESULTS_CORESET.md</code>`;
  // Almost every row here is derived, not run. Say so on screen: a panel board that
  // looks like a cheap benchmark but is actually the expensive one restricted would
  // misrepresent both the cost and the independence of what's on it.
  const derived = `Rows are the system's <b>full ${src} leaf restricted</b> to the
           panel's items and weights — the same generations, scored on the panel's
           population. Only rows tagged <span class="pill">run</span> were generated
           on the panel task itself, so the rest are what the panel <em>would</em>
           have reported, not an independent trial of it.`;
  // The board is showing either the panel's own estimate (macro over its languages,
  // what score_panel.py reports), a mean over a picked subset of its languages, or one
  // language's slice. Those mean very different things, so the note says which.
  const scope = scopeSet();
  const all = scope === ALL_SET;
  const what = all
    ? `Showing the <b>panel estimate</b>: each system's weighted mean per language,
       macro-averaged over all ${p.langs} — the number
       <code>scripts/coreset/score_panel.py</code> reports, with its bootstrap CI.
       Pick fewer languages to see the slices behind it.`
    : scope === SEL_SET
      ? `Showing the <b>mean over ${STATE.langs.length} picked languages</b> of the
         panel's per-language estimates — not the panel estimate, which averages all
         ${p.langs}, and without an interval. Pick every language for the estimate the
         panel was built to deliver.`
      : `Showing <b>one language's slice</b> of the panel — roughly
         ${Math.round(p.k_actual / p.langs)} items, so read it as an indication and
         pick every language for the estimate the panel was built to deliver.`;
  if (p.kind === "delta") {
    return [`<b>Delta panel.</b> Discriminative subsample of <b>${src}</b>: read
             <em>differences between systems</em> only. The level shown is not an estimate
             of the ${src} score — the items are chosen for their power to separate
             checkpoints, which biases the level by construction. Its power is in the
             <em>paired aggregate over all ${p.k_actual} items</em>${all ? "" : `, not in
             per-language cells: spread over ${p.langs} languages, one language holds
             only a handful of items, few enough that systems routinely tie`}. Use
             <code>scripts/coreset/score_panel.py</code> for the paired read.
             ${docs}<br>${what}<br>${derived}`, prov];
  }
  return [`<b>Mini panel.</b> Weighted estimate of the <b>${src}</b> score, using the
           panel estimator (Σ w·y over the selected items), not a plain mean — so it
           carries sampling error, hence the interval under each cell. Resolves
           tiers, not the frontier. ${docs}<br>${what}<br>${derived}`, prov];
}

function tasksAvailable() {
  const t = STATE.snap.tasks.slice();
  if (t.length) return t;
  // Baseline-only snapshot (no TTS-model generations scored yet): fall back to
  // the tasks implied by the baseline model names so GT/Whisper are still
  // browsable instead of the board coming up empty.
  const s = new Set();
  STATE.snap.rows.forEach((r) => { if (isFlatBaseline(r.model)) s.add(gtTaskOf(r.model)); });
  return Array.from(s).sort();
}
// The reserved set name build_results.py gives a macro-averaged row: on a panel it is the
// panel estimate over all its languages, which IS the panel's score; on a full set it is
// the unweighted macro over the set's language basket (RESULTS_CURRENT.md's headline
// number). It is the default scope: one number per system first, the per-language cells
// one pick away.
const ALL_SET = "ALL";
// The set name of a row this page aggregates itself (aggregateRows): the mean over a
// picked subset of the languages.
const SEL_SET = "SEL";
// the task's languages (without ALL), sorted
function langsForTask(task) {
  const s = new Set();
  STATE.snap.rows.forEach((r) => { if (r.task === task) s.add(r.set); });
  if (!s.size) STATE.snap.sets.forEach((x) => s.add(x));
  s.delete(ALL_SET);
  return Array.from(s).sort();
}

// The set the board and grid aggregate to for the picked languages (STATE.langs): one
// language is its own rows; every language is build_results' ALL macro (with its
// interval), when the task has it; any other subset is SEL, the mean this page computes.
function scopeSet() {
  const n = STATE.langs.length;
  if (n === 1) return STATE.langs[0];
  const every = n === langsForTask(STATE.task).length;
  return every && STATE.snap.rows.some((r) => r.task === STATE.task && r.set === ALL_SET) ? ALL_SET : SEL_SET;
}
function scopeLabel() {
  const s = scopeSet();
  if (!STATE.langs.length) return "no language";
  return s === ALL_SET ? "ALL langs" : s === SEL_SET ? `${STATE.langs.length} langs` : s;
}

function initTaskLang() {
  const tasks = orderTasks(tasksAvailable());
  // open on the full set with the most systems on it, references and training checkpoints
  // aside (a task holding only the GT baseline would open on a one-row board); a panel only
  // when no full set has a system
  const count = {}, seen = new Set();
  STATE.snap.rows.forEach((r) => {
    const k = `${r.task}|${r.model}`;
    if (isBaseline(r.model) || isCheckpoint(r.model) || seen.has(k)) return;
    seen.add(k); count[r.task] = (count[r.task] || 0) + 1;
  });
  const pick = (list) => list.slice().sort((a, b) => (count[b] || 0) - (count[a] || 0)).find((t) => count[t]);
  STATE.task = pick(tasks.filter((t) => !panelOf(t))) || pick(tasks) || tasks[0];
  const taskSel = $("#sel-task");
  taskSel.innerHTML = "";
  tasks.forEach((t) => taskSel.append(new Option(panelLabel(t), t)));
  taskSel.value = STATE.task;
  refreshLangPicker();
}

// Full tasks first in SET_ORDER (Clean, then In-The-Wild; any other task after them), then
// the panels: every `_mini` before every `_delta`, each in its full task's order.
function orderTasks(tasks) {
  const base = (t) => t.replace(/_(mini|delta)$/, "");
  const kind = (t) => (/_mini$/.test(t) ? 1 : /_delta$/.test(t) ? 2 : 0);
  const rank = (t) => { const i = SET_ORDER.indexOf(base(t)); return i < 0 ? SET_ORDER.length : i; };
  return tasks.slice().sort((a, b) => kind(a) - kind(b) || rank(a) - rank(b) || base(a).localeCompare(base(b)));
}

// ---------------------------------------------------------------------------
// language picker: the set of languages the board and grid show and aggregate
// ---------------------------------------------------------------------------
// A task switch keeps the picked languages the new task has, and "every language" stays
// every language. Switching INTO a panel snaps to all of its languages: a subset would
// open on a mean the panel was not built to estimate.
function refreshLangPicker() {
  const langs = langsForTask(STATE.task);
  const prev = STATE.langs || [];
  const wasEvery = !STATE.langsTask || prev.length === langsForTask(STATE.langsTask).length;
  const keep = prev.filter((l) => langs.includes(l));
  STATE.langs = wasEvery || !keep.length || panelOf(STATE.task) ? langs.slice() : keep;
  STATE.langsTask = STATE.task;
  drawLangPicker();
}

// languages in which every system of the task (baselines aside) is scored
function commonLangs(task) {
  const have = {}, systems = new Set();
  STATE.snap.rows.forEach((r) => {
    if (r.task !== task || r.set === ALL_SET || isBaseline(r.model)) return;
    systems.add(r.model);
    (have[r.set] ||= new Set()).add(r.model);
  });
  return langsForTask(task).filter((l) => have[l] && have[l].size === systems.size);
}

// The metrics a task carries: those any system (baselines aside) has in any of its
// languages (MPM is Clean only, the paired distances In-The-Wild only, ...).
function taskMetrics(task) {
  const rs = STATE.snap.rows.filter((r) => r.task === task && r.set !== ALL_SET && !isBaseline(r.model));
  return METRICS.filter((m) => !m.neutral && rs.some((r) => { const v = m.get(r); return v != null && !isNaN(v); }));
}

// languages in which every system of the task (baselines aside) has every metric the task
// carries, so an aggregate over them fills every column for every system. Stricter than
// commonLangs: a metric scored only on well-heard utterances (the ×ceil prosody factors
// need ≥ 100 at WER ≤ 20%) drops the languages a system mostly garbles.
function fullLangs(task) {
  const ms = taskMetrics(task), by = new Map(), systems = new Set();
  STATE.snap.rows.forEach((r) => {
    if (r.task !== task || r.set === ALL_SET || isBaseline(r.model)) return;
    systems.add(r.model);
    by.set(`${r.model}|${r.set}`, r);
  });
  return langsForTask(task).filter((l) => Array.from(systems).every((s) => {
    const r = by.get(`${s}|${l}`);
    return r && ms.every((m) => { const v = m.get(r); return v != null && !isNaN(v); });
  }));
}

function setLangs(picked) {
  STATE.langs = langsForTask(STATE.task).filter((l) => picked.includes(l));
  // the board feeds the shared language choice (pickLang) but never adopts it: its
  // picker holds several languages
  if (STATE.langs.length === 1) pickLang(STATE.langs[0]);
  else if (STATE.langs.length === langsForTask(STATE.task).length) pickLang("ALL");
  drawLangPicker();
  resetTableScroll();
  render();
}

function drawLangPicker() {
  const langs = langsForTask(STATE.task), on = new Set(STATE.langs);
  const btn = $("#lang-btn");
  btn.textContent = scopeLabel();
  btn.title = STATE.langs.length > 1 && STATE.langs.length < langs.length ? STATE.langs.join(" ") : "";
  const grid = $("#lang-grid");
  grid.innerHTML = "";
  langs.forEach((l) => {
    const c = el("button", "lang-chip" + (on.has(l) ? " on" : ""), l);
    c.type = "button";
    c.setAttribute("aria-pressed", String(on.has(l)));
    c.onclick = () => setLangs(on.has(l) ? STATE.langs.filter((x) => x !== l) : STATE.langs.concat(l));
    c.ondblclick = () => setLangs([l]);
    grid.append(c);
  });
  const common = commonLangs(STATE.task);
  const cb = $("#lang-common");
  cb.textContent = `every system (${common.length})`;
  cb.disabled = !common.length;
  cb.title = "the languages every system on this task is scored in, so each row averages the same ones";
  const full = fullLangs(STATE.task);
  const fb = $("#lang-full");
  fb.textContent = `fully scored (${full.length})`;
  fb.disabled = !full.length;
  fb.title = "the languages where every system on this task has every metric the task carries (" +
    taskMetrics(STATE.task).map((m) => m.label).join(", ") + "), so the average fills every column";
  $("#lang-count").textContent = `${STATE.langs.length} of ${langs.length}`;
}

function bindLangPicker() {
  const btn = $("#lang-btn"), pop = $("#lang-pop");
  // the console's backdrop-filter makes it the containing block of fixed descendants:
  // the popover lives on <body> so its fixed position is the window's
  document.body.append(pop);
  // fixed-positioned under the button, kept inside the window
  const place = () => {
    const r = btn.getBoundingClientRect();
    pop.style.top = `${r.bottom + 6}px`;
    pop.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - pop.offsetWidth - 8))}px`;
  };
  const open = (yes) => {
    pop.hidden = !yes;
    btn.setAttribute("aria-expanded", String(yes));
    if (yes) place();
  };
  btn.onclick = (e) => { e.stopPropagation(); open(pop.hidden); };
  pop.onclick = (e) => e.stopPropagation();
  document.addEventListener("click", () => { if (!pop.hidden) open(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !pop.hidden) open(false); });
  window.addEventListener("scroll", () => { if (!pop.hidden) open(false); }, { passive: true });
  window.addEventListener("resize", () => { if (!pop.hidden) place(); });
  pop.querySelectorAll("[data-preset]").forEach((b) => {
    b.onclick = () => setLangs({ all: langsForTask(STATE.task), none: [], common: commonLangs(STATE.task),
                                 full: fullLangs(STATE.task) }[b.dataset.preset]);
  });
}

// ---------------------------------------------------------------------------
// console (filter bar) wiring
// ---------------------------------------------------------------------------
// the grid's heatmap metric (the board shows every metric as a column); picking one
// also makes it the board's sort, as the old pill row did
function buildMetricSelect() {
  const sel = $("#sel-metric");
  METRICS.forEach((m) => sel.append(new Option(m.label, m.key)));
  sel.value = STATE.metric;
  sel.onchange = () => {
    STATE.metric = sel.value;
    STATE.sortKey = sel.value;
    STATE.sortDir = null;
    STATE.gridSort.dir = null;
    GRID_PENDING.lo = GRID_PENDING.hi = null;   // a refused bound belonged to the old metric
    render();
  };
}

// The grid offers the metrics some row of the board's task (a system or a reference, in
// any of the task's languages) has a value for; the others stay listed, disabled, saying
// why. A task switch that strands the picked metric falls back to WER.
function syncMetricSelect() {
  const task = STATE.task, have = new Set(["wer"]);
  STATE.snap.rows.forEach((r) => {
    if (r.task !== task && !isBaselineFor(r, task)) return;
    METRICS.forEach((m) => {
      if (have.has(m.key)) return;
      const v = m.get(r);
      if (v != null && !isNaN(v)) have.add(m.key);
    });
  });
  const sel = $("#sel-metric");
  Array.from(sel.options).forEach((o) => {
    const off = !have.has(o.value);
    o.disabled = off;
    o.textContent = METRIC[o.value].label + (off ? " — not on this task" : "");
  });
  if (!have.has(STATE.metric)) {
    // the board's sort followed the pick (buildMetricSelect): it falls back with it
    if (STATE.sortKey === STATE.metric) { STATE.sortKey = "wer"; STATE.sortDir = null; }
    STATE.metric = "wer";
    STATE.gridSort.dir = null;
    GRID_PENDING.lo = GRID_PENDING.hi = null;
    syncUrl();
  }
  sel.value = STATE.metric;
}

function bindConsole() {
  $("#sel-task").onchange = (e) => { STATE.task = e.target.value; refreshLangPicker(); resetTableScroll(); render(); };
  $$("#scope-seg button[data-scope]").forEach((b) => {
    b.onclick = () => { STATE.scope = b.dataset.scope; resetTableScroll(); render(); };
  });
  bindLangPicker();
  $("#inp-filter").oninput = (e) => { STATE.filter = e.target.value.toLowerCase(); render(); };
  // phones: the filter field sits behind a search button (app.css). Closing it clears
  // the filter, so the board is never filtered by text that is out of sight.
  $("#filter-toggle").onclick = () => {
    const open = !$("#console").classList.contains("searching");
    $("#console").classList.toggle("searching", open);
    $("#filter-toggle").setAttribute("aria-expanded", String(open));
    const inp = $("#inp-filter");
    if (open) inp.focus();
    else if (inp.value) { inp.value = ""; STATE.filter = ""; render(); }
  };
  // a view change is a history entry (Back returns to the previous view); the clips of
  // the view left stop
  $$("#view-seg button").forEach((b) => {
    b.onclick = () => {
      if (STATE.view === b.dataset.view) return;
      STATE.view = b.dataset.view;
      markViewPill();
      history.pushState(null, "", stateHash());
      stopAllAudio();
      if (typeof pronStop === "function") pronStop();
      render();
    };
  });
  $$(".pro-mode-seg button").forEach((b) => {
    b.onclick = () => { STATE.prosodyMode = b.dataset.pmode; render(); };
  });
  bindGridTools();
  // the compare bar (syncCompareBar draws its chips and the add list)
  $("#cmp-add").onchange = (e) => {
    const v = e.target.value;
    e.target.value = "";
    if (v) toggleCompare(v);
  };
  $("#cmp-dim").onclick = () => { STATE.cmpDim = !STATE.cmpDim; syncUrl(); render(); };
  $("#cmp-clear").onclick = () => setCompare([]);
}

// a new task, language pick or system scope starts the board and grid at their top row
function resetTableScroll() {
  $(".board-wrap").scrollTop = 0;
  $("#grid-scroll").scrollTop = 0;
}

// The system scope seg: its checkpoint count, hidden while the snapshot has none (the
// scope then is "models") and in the views that group their systems themselves.
function syncScopeSeg() {
  const box = $("#scope-ctl");
  const ck = new Set();
  if (STATE.snap) STATE.snap.rows.forEach((r) => { if (isCheckpoint(r.model)) ck.add(r.model); });
  $("#scope-n").textContent = ck.size;
  if (!ck.size) STATE.scope = "models";
  box.hidden = !ck.size || ["scaling", "fleurs", "listen"].includes(STATE.view);
  $$("#scope-seg button[data-scope]").forEach((b) => b.classList.toggle("on", b.dataset.scope === STATE.scope));
}

// A typed colour bound waits here ({text, badInput}) until renderGrid checks it against
// the metric's possible values and the other bound: valid → applied, else it stays in its
// field marked invalid (`err`) and the range in use is unchanged.
const GRID_PENDING = { lo: null, hi: null };

function bindGridTools() {
  $("#grid-clip").oninput = (e) => { STATE.gridClip = Number(e.target.value); renderGrid(); };
  // `change`, not `input`: a half-typed number ("1.", "-") must not rescale the grid
  ["lo", "hi"].forEach((which) => {
    $(`#grid-${which}`).onchange = (e) => {
      GRID_PENDING[which] = { text: e.target.value.trim(), badInput: e.target.validity.badInput };
      renderGrid();
    };
  });
  $("#grid-auto").onclick = () => {
    delete STATE.gridRange[STATE.metric];
    STATE.gridClip = 0;
    GRID_PENDING.lo = GRID_PENDING.hi = null;
    renderGrid();
  };
  // values / Δ vs the first compared system; language columns A→Z / hardest first
  $$("#grid-mode-seg button").forEach((b) => {
    b.onclick = () => { STATE.gridMode = b.dataset.gm; syncUrl(); renderGrid(); };
  });
  $$("#grid-cols-seg button").forEach((b) => {
    b.onclick = () => { STATE.gridCols = b.dataset.gc; syncUrl(); renderGrid(); };
  });
}

// Linear-interpolated quantile of a pre-sorted array, q in [0, 1].
function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q, i = Math.floor(pos), f = pos - i;
  return i + 1 < sorted.length ? sorted[i] + (sorted[i + 1] - sorted[i]) * f : sorted[i];
}

// ---------------------------------------------------------------------------
// data selection
// ---------------------------------------------------------------------------
// the board's rows for the task and picked languages, before the model filter
function boardScopeRows() {
  const { task } = STATE, set = scopeSet();
  const rows = set === SEL_SET ? aggregateRows(task, STATE.langs)
    : STATE.snap.rows.filter((r) => r.set === set && (r.task === task || isBaselineFor(r, task)));
  return rows.filter((r) => sysShown(r.model));
}
// the model filter (board and grid): the raw results/ id or the displayed name
function matchesFilter(model) {
  const f = STATE.filter;
  return !f || model.toLowerCase().includes(f) || sysName(model).toLowerCase().includes(f);
}
// a filtered board or grid that came up empty: the message names the filter and the
// scope it was applied to, with an action that clears it
function filterEmptyMsg() {
  const box = el("div", "empty-state");
  const n = STATE.langs.length, all = langsForTask(STATE.task).length;
  const langs = n === all ? allLangsLabel(n) : n === 1 ? STATE.langs[0] : `${n} picked languages`;
  const typed = $("#inp-filter").value.trim() || STATE.filter;
  box.append(`no system matches “${typed}” on ${panelLabel(STATE.task)} / ${langs} `);
  const clear = el("button", "empty-clear", "clear filter");
  clear.type = "button";
  clear.onclick = () => {
    STATE.filter = "";
    $("#inp-filter").value = "";
    render();
    syncUrl();
    $("#inp-filter").focus();
  };
  box.append(clear);
  return box;
}

// Every system's mean over `langs` (baselines included), as rows of set SEL: a metric
// only where the system has it in every one of the languages (a mean over a different
// subset is a different quantity; the k/N tag says how many it has), N summed, no
// interval. Over every language it equals build_results' ALL macro.
const AGG_KEYS = METRICS.filter((m) => m.key !== "n").map((m) => m.key);
function aggregateRows(task, langs) {
  const by = new Map();
  STATE.snap.rows.forEach((r) => {
    if ((r.task !== task && !isBaselineFor(r, task)) || !langs.includes(r.set)) return;
    if (!by.has(r.model)) by.set(r.model, {});
    by.get(r.model)[r.set] = r;
  });
  const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
  return Array.from(by, ([model, sets]) => {
    const rs = langs.map((l) => sets[l]).filter(Boolean);
    const out = { model, task: rs[0].task, set: SEL_SET, n: rs.reduce((a, r) => a + (r.n || 0), 0),
                  macro: { langs: rs.length, of: langs.length }, parts: rs };
    if (rs.length === langs.length) {
      AGG_KEYS.forEach((k) => {
        const vs = rs.map((r) => r[k]);
        if (vs.some((v) => v == null || (Array.isArray(v) && v.some((x) => x == null)))) return;
        out[k] = Array.isArray(vs[0]) ? vs[0].map((_, i) => mean(vs.map((v) => v[i]))) : mean(vs);
      });
    }
    return out;
  });
}

function modelTag(model) {
  if (model.startsWith("gt_")) return ["ref", "GT"];
  if (model.startsWith("whisper_")) return ["ref", "ASR"];
  if (model.startsWith("codec_")) return ["ref", "CODEC"];
  if (model.startsWith("zonos2")) return ["zonos", "Z2"];
  if (model.startsWith("zonos3")) return ["zonos", "Z3"];
  if (model.startsWith("omni_")) return ["", "OMNI"];
  if (model.startsWith("fal")) return ["", "FAL"];
  if (/^(elevenlabs|cartesia|inworld|gemini)_|^qwen-audio-/.test(model)) return ["", "API"];
  return ["", ""];
}
// Pretty display names for results dirs whose on-disk name is not the public
// model name (kept in sync with scripts/results_doc/gen_md.py MODEL_LABEL).
const MODEL_NAMES = {
  "zonos2_stability": "zonos2-stability",
};
function cleanName(model) {
  const ck = ckptLabel(model);
  if (ck) return ck;
  if (MODEL_NAMES[model]) return MODEL_NAMES[model];
  if (model.startsWith("codec_")) return "codec:" + model.slice(6).replace(/_/g, "-");
  return model.replace(/^omni_/, "").replace(/^gt_/, "gt:");
}
// The cloning-condition marker of a system (rd_common.COND_MARKER: † no transcript,
// ◇ x-vector only, ‡ preset voice), "" when unmarked; condNote is its provenance line.
function condMark(model) {
  const c = STATE.snap && STATE.snap.conditions && STATE.snap.conditions[model];
  return (c && STATE.snap.condMarker[c[0]]) || "";
}
function condNote(model) {
  const c = STATE.snap && STATE.snap.conditions && STATE.snap.conditions[model];
  return c ? `${c[0]}: ${c[1]}` : "";
}
// a system's display name with its condition marker (hover: the provenance note)
function nameEl(model) {
  const nm = el("span", "nm", sysName(model));
  const note = condNote(model);
  if (note) nm.title = note;
  return nm;
}

// ---------------------------------------------------------------------------
// one display convention for every view (charts, tables, legends, chips)
// ---------------------------------------------------------------------------
// Payloads carry raw results/ names (`omni_qwen3-tts-0.6b`, `gt_in-the-wild`, …); views
// name, colour and order through these, never their own label maps.
const REAL_SPEECH = "real speech";
const isRealSpeech = (model) => model.startsWith("gt_") || model === REAL_SPEECH;
const isZyphra = (model) => model.startsWith("zonos");
// Training checkpoints: intermediate steps of a Zyphra training run (zonos3-final-step096800_reference,
// zonos3-mini-step60k_embedding) and the rate30 post-training variants. The peer views hide them
// unless the system scope asks for them (sysShown).
const CKPT_RE = /^(zonos3-[a-z0-9]+)-step(\d+)(k?)_([a-z]+)$/;
const isCheckpoint = (model) => CKPT_RE.test(model) || model.startsWith("zonos3-rate30-");
// "zonos3-final · 96.8k reference" / "zonos3-mini · 60k embedding"; null when `model` has no step
function ckptLabel(model) {
  const m = CKPT_RE.exec(model);
  if (!m) return null;
  const step = m[3] ? `${+m[2]}k` : `${(+m[2] / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  return `${m[1]} · ${step} ${m[4]}`;
}
// Is `model` drawn under the system scope (STATE.scope)? References and compared systems always are.
function sysShown(model) {
  if (!model || isBaseline(model) || isRealSpeech(model) || STATE.compare.includes(model)) return true;
  return STATE.scope === "all" || (STATE.scope === "checkpoints") === isCheckpoint(model);
}

// ---- the compare set (STATE.compare): up to COMPARE_MAX systems every view highlights;
// the first is the Δ reference of the board and grid ------------------------------------
const isCompared = (model) => STATE.compare.includes(model);
const cmpIndex = (model) => STATE.compare.indexOf(model) + 1;   // 1..3, 0 = not compared
function setCompare(list) {
  STATE.compare = [...new Set(list)].slice(0, COMPARE_MAX);
  syncUrl(); render();
}
function toggleCompare(model) {
  if (isCompared(model)) setCompare(STATE.compare.filter((m) => m !== model));
  else if (STATE.compare.length < COMPARE_MAX) setCompare(STATE.compare.concat([model]));
}

// The compare bar: one chip per member (its name makes it the Δ reference, ✕ removes it),
// the systems to add (checkpoints grouped last), "dim others" and "clear". Hidden on the
// scaling and FLEURS-102 views, whose systems are not the snapshot's.
function syncCompareBar() {
  $("#cmp-ctl").hidden = ["scaling", "fleurs"].includes(STATE.view);
  const chips = $("#cmp-chips");
  chips.innerHTML = "";
  STATE.compare.forEach((m, i) => {
    const c = el("span", "cmp-chip");
    const nm = el("button", "cmp-name", sysName(m));
    nm.type = "button";
    nm.title = i ? "use as the Δ reference" : "the Δ reference";
    nm.onclick = () => { if (i) setCompare([m, ...STATE.compare.filter((x) => x !== m)]); };
    const x = el("button", "cmp-x", "✕");
    x.type = "button";
    x.setAttribute("aria-label", `remove ${sysName(m)}`);
    x.onclick = () => setCompare(STATE.compare.filter((y) => y !== m));
    c.append(el("b", "cmp-n", String(i + 1)), nm, x);
    chips.append(c);
  });
  const sel = $("#cmp-add");
  sel.innerHTML = "";
  sel.append(new Option("+ add system", ""));
  if (STATE.snap) {
    const byName = (a, b) => sysName(a).localeCompare(sysName(b), undefined, { numeric: true, sensitivity: "base" });
    const models = [...new Set(STATE.snap.rows.map((r) => r.model))]
      .filter((m) => !isBaseline(m) && !isCompared(m)).sort(byName);
    models.filter((m) => !isCheckpoint(m)).forEach((m) => sel.append(new Option(sysName(m), m)));
    const ck = models.filter(isCheckpoint);
    if (ck.length) {
      const g = document.createElement("optgroup");
      g.label = "checkpoints";
      ck.forEach((m) => g.append(new Option(sysName(m), m)));
      sel.append(g);
    }
  }
  sel.value = "";
  sel.disabled = STATE.compare.length >= COMPARE_MAX;
  $("#cmp-dim").hidden = $("#cmp-clear").hidden = !STATE.compare.length;
  $("#cmp-dim").classList.toggle("on", STATE.cmpDim);
}

// A board row's compare toggle ("+", or the member's number); a reference row gets a
// spacer of the same width so the names line up.
function cmpToggleEl(model) {
  if (isBaseline(model)) return el("span", "cmp-toggle-sp");
  const on = isCompared(model), full = !on && STATE.compare.length >= COMPARE_MAX;
  const b = el("button", "cmp-toggle" + (on ? " on" : ""), on ? String(cmpIndex(model)) : "+");
  b.type = "button";
  b.dataset.model = model;
  b.setAttribute("aria-label", `${on ? "remove" : "add"} ${sysName(model)} ${on ? "from" : "to"} compare`);
  b.disabled = full;
  b.title = full ? "compare holds 3 systems" : on ? "remove from compare" : "add to compare";
  b.onclick = (e) => {
    e.stopPropagation();
    toggleCompare(model);
    // the board is rebuilt: keep keyboard focus on the toggle that was used
    const again = $(`#board-body .cmp-toggle[data-model="${CSS.escape(model)}"]`);
    if (again) again.focus();
  };
  return b;
}

// the drawer's compare button for `model` (hidden for a reference)
function syncDdCompare(model) {
  const b = $("#dd-cmp");
  b.hidden = isBaseline(model);
  if (b.hidden) return;
  const on = isCompared(model), full = !on && STATE.compare.length >= COMPARE_MAX;
  b.textContent = on ? `✓ compared (${cmpIndex(model)})` : "+ compare";
  b.classList.toggle("on", on);
  b.disabled = full;
  b.title = full ? "compare holds 3 systems" : on ? "remove from compare" : "add to compare";
  b.onclick = () => { toggleCompare(model); syncDdCompare(model); };
}
// display name: "real speech" for every ground-truth baseline (the set says which), the
// cleaned name plus its cloning-condition marker otherwise
function sysName(model) {
  return isRealSpeech(model) ? REAL_SPEECH : cleanName(model) + condMark(model);
}
// mark colour: real speech green, Zyphra orange, references (codec / ASR) grey, others ink
function sysColor(model) {
  return isRealSpeech(model) ? R_GREEN : isZyphra(model) ? R_RED : isBaseline(model) ? R_MID : R_PRIMARY;
}
// the two core sets: their name everywhere, Clean first
const SET_ORDER = ["clean", "in-the-wild"];
const SET_LABEL = { clean: "Clean (FLEURS-R)", "in-the-wild": "In-The-Wild (YODAS3)",
                    fleurs_multilingual_102: "FLEURS-102", fleurs_r_matched: "FLEURS-102 · FLEURS-R prompts" };
const setLabel = (task) => SET_LABEL[task] || task;
// the first chip of every language row
const allLangsLabel = (n) => `all ${n} languages`;
// a language code's English name ("de" → "German"), the code itself when unknown
const LANG_NAMES = typeof Intl !== "undefined" && Intl.DisplayNames ? new Intl.DisplayNames(["en"], { type: "language" }) : null;
function langName(code) {
  try { return (LANG_NAMES && LANG_NAMES.of(code)) || code; } catch (e) { return code; }
}
// The language picked last in any view: a code, or "ALL" for every language (null: none yet).
// A view with a language row opens on it when its data has it (adoptLang).
function pickLang(code) { STATE.focusLang = code; }
// `cur` moved to STATE.focusLang when the view can show it: that code if `avail` holds it, the
// view's every-language value `allVal` for "ALL" (allVal undefined = the view has none), else cur
function adoptLang(cur, avail, allVal) {
  const f = STATE.focusLang;
  if (f == null) return cur;
  if (f === "ALL") return allVal === undefined ? cur : allVal;
  return avail.includes(f) ? f : cur;
}
// the cloning-condition legend line when one of `models` carries a marker, else ""
function condLegendFor(models) {
  const legend = STATE.snap && STATE.snap.condLegend;
  return legend && models.some((m) => condMark(m)) ? legend : "";
}

// ---------------------------------------------------------------------------
// render dispatch
// ---------------------------------------------------------------------------
function render() {
  syncScopeSeg();
  syncCompareBar();
  const v = STATE.view;
  $("#board-view").classList.toggle("hidden", v !== "board");
  $("#grid-view").classList.toggle("hidden", v !== "grid");
  $("#listen-view").classList.toggle("hidden", v !== "listen");
  $("#rel-view").classList.toggle("hidden", v !== "reliability");
  // the prosody view shows the section of its mode (PROSODY_MODES)
  const pm = v === "prosody" ? STATE.prosodyMode : null;
  $("#prosody-view").classList.toggle("hidden", pm !== "distances");
  $("#sr-view").classList.toggle("hidden", pm !== "speaking");
  $("#mpm-view").classList.toggle("hidden", pm !== "mpm");
  $$(".pro-mode-seg button").forEach((b) => b.classList.toggle("on", b.dataset.pmode === STATE.prosodyMode));
  $("#ci-view").classList.toggle("hidden", v !== "index");
  $("#voice-view").classList.toggle("hidden", v !== "voice");
  $("#fam-view").classList.toggle("hidden", v !== "families");
  $("#scale-view").classList.toggle("hidden", v !== "scaling");
  // the FLEURS-102 section is on fleurs102.html only
  const fl = $("#fleurs-view");
  if (fl) fl.classList.toggle("hidden", v !== "fleurs");
  $("#pron-view").classList.toggle("hidden", v !== "pronunciation");
  // board/grid: app layout — the page stops scrolling and only the table box does
  // (app.css body.app-layout); the chart views keep ordinary page scrolling
  document.body.classList.toggle("app-layout", v === "board" || v === "grid");
  // phones: the view row scrolls sideways — keep the active pill (a deep link may open
  // on one past the fold) in view
  revealChip($("#view-seg"));
  // task/langs/metric/filter controls don't apply to the chart views (each carries its
  // own selectors), and the board shows every metric as a sortable column, so the
  // metric picker is the grid's alone; board and grid both show the picked languages
  const selfSel = ["reliability", "index", "voice", "prosody",
                   "pronunciation", "families", "scaling", "fleurs", "listen"].includes(v);
  const hide = { "sel-metric": v === "board" };
  [$("#sel-task"), $("#lang-btn"), $("#inp-filter"), $("#sel-metric")].forEach((elm) => {
    const c = elm.closest(".ctl");
    if (c) c.style.display = selfSel || hide[elm.id] ? "none" : "";
  });
  $("#filter-toggle").hidden = selfSel;
  // before the self-selecting views return early — those ignore STATE.task, so a
  // panel note left over from the board would caption data it has nothing to do with
  renderPanelNote();
  const views = { reliability: "renderReliability",
                  index: "renderIndex", voice: "renderVoice", prosody: PROSODY_MODES[STATE.prosodyMode],
                  pronunciation: "renderPronunciation", families: "renderFamilies",
                  scaling: "renderScaling", fleurs: "renderFleurs", listen: "renderListen" };
  if (views[v]) {
    syncUrl();
    if (window[views[v]]) window[views[v]]();
    return;
  }
  syncUrl();
  if (v === "board") renderBoard(); else renderGrid();
}

// ---- the methodology disclosures (index.html details.method): one open state for every
// view, kept across reloads ---------------------------------------------------------------
const METHOD_KEY = "ztts3.method";
function methodOpen() {
  try { return localStorage.getItem(METHOD_KEY) === "1"; } catch (e) { return false; }
}
function bindMethodNotes() {
  const open = methodOpen();
  $$("details.method").forEach((x) => { x.open = open; });
  // toggle does not bubble: listen in the capture phase
  document.addEventListener("toggle", (e) => {
    const t = e.target;
    if (!(t instanceof HTMLDetailsElement) || !t.classList.contains("method")) return;
    const o = t.open;
    try { localStorage.setItem(METHOD_KEY, o ? "1" : "0"); } catch (err) { /* private mode: this page only */ }
    $$("details.method").forEach((x) => { if (x.open !== o) x.open = o; });
  }, true);
}

function renderPanelNote() {
  const box = $("#panel-note");
  if (!box) return;
  const note = panelNote(STATE.task);
  const show = note && (STATE.view === "board" || STATE.view === "grid");
  box.classList.toggle("hidden", !show);
  if (!show) return;
  const [body, prov] = note;
  const p = panelOf(STATE.task);
  box.className = `panel-note ${p.kind}`;
  const lede = p.kind === "delta"
    ? "Delta panel — read differences between systems, not levels."
    : `Panel estimate from ${p.k_actual} weighted items — the interval under each value is its sampling error.`;
  box.innerHTML = `<p class="lede">${lede}</p><details class="method"><summary>Methodology</summary>` +
    `<p>${body}</p><p class="prov">${prov}</p></details>`;
  box.querySelector("details").open = methodOpen();
}

// ---------------------------------------------------------------------------
// leaderboard
// ---------------------------------------------------------------------------
function renderBoard() {
  // the columns, gauge ranges and empty message come from the unfiltered scope, so a
  // filter that matches nothing keeps the full header and says what it filtered
  const scope = boardScopeRows();
  const rows = scope.filter((r) => matchesFilter(r.model));

  // only show metric columns that have data for this view (e.g. WERn/MOS are
  // only present on some tasks) — keeps WER always, drops dead "—" columns
  const cols = METRICS.filter((m) =>
    m.key === "wer" || scope.some((r) => { const v = m.get(r); return v != null && !isNaN(v); }));
  // if the active sort column got hidden, fall back to WER
  if (STATE.sortKey !== "model" && !cols.some((m) => m.key === STATE.sortKey)) {
    STATE.sortKey = "wer"; STATE.sortDir = null;
  }
  // the direction applied: the metric's better end first (names A→Z) until the user flips it
  const sm = METRIC[STATE.sortKey];
  const dir = STATE.sortDir || sortDefaultDir(STATE.sortKey);
  const arrow = dir === "asc" ? "▲" : "▼";

  // header: every column heading is a sort button; the sorted one carries aria-sort
  const head = $("#board-head");
  head.innerHTML = "";
  const tr = el("tr");
  const sortTh = (key, label, cls, title) => {
    const th = el("th", cls);
    const b = el("button", "sort-btn", label);
    b.type = "button";
    b.dataset.sort = key;
    b.title = `sort by ${title}`;
    if (STATE.sortKey === key) {
      th.setAttribute("aria-sort", dir === "asc" ? "ascending" : "descending");
      b.append(el("span", "arr", arrow));
    }
    b.onclick = () => setSort(key);
    th.append(b);
    return th;
  };
  tr.append(sortTh("model", "model", "lead", "name"));
  // each metric heading says which end is better (N is a count, not a score)
  cols.forEach((m) => {
    const th = sortTh(m.key, m.label, "", m.label);
    if (!m.neutral) th.append(el("span", "dir", m.low ? "lower = better" : "higher = better"));
    tr.append(th);
  });
  head.append(tr);

  // per-column min/max for gauges (exclude baselines + nulls so gauges reflect real models)
  const ranges = {};
  cols.forEach((m) => {
    const vals = scope.filter((r) => !isBaseline(r.model))
      .map((r) => m.get(r)).filter((v) => v != null && !isNaN(v));
    ranges[m.key] = vals.length ? [Math.min(...vals), Math.max(...vals)] : [0, 1];
  });

  // sort; by model: the displayed name, the references (real speech, ASR, codec) first
  const sgn = dir === "asc" ? 1 : -1;
  const byName = (a, b) => sysName(a.model).localeCompare(sysName(b.model), undefined, { numeric: true, sensitivity: "base" });
  const sorted = rows.slice().sort((a, b) => {
    if (STATE.sortKey === "model") {
      const ra = isBaseline(a.model), rb = isBaseline(b.model);
      return ra !== rb ? (ra ? -1 : 1) : ra ? byName(a, b) : byName(a, b) * sgn;
    }
    // a row without the value last; ties (and two rows without it) by name, so the order
    // never depends on the snapshot's row order
    const va = sm.get(a), vb = sm.get(b);
    const na = va == null || isNaN(va), nb = vb == null || isNaN(vb);
    if (na || nb) return na && nb ? byName(a, b) : na ? 1 : -1;
    return (va - vb) * sgn || byName(a, b);
  });
  const counts = itemCounts(STATE.task);
  // the compare set's first member: each cell shows its Δ against that system's row in
  // place of the gauge (taken from the unfiltered scope, so the filter never drops it)
  const ref = STATE.compare[0];
  const refRow = ref ? scope.find((r) => r.model === ref) : null;

  renderBoardList(sorted, cols, ranges, arrow, refRow);
  const legend = $("#board-cond");
  legend.hidden = !sorted.some((r) => condMark(r.model));
  legend.textContent = legend.hidden ? "" : STATE.snap.condLegend;
  const dn = $("#board-dlt");
  dn.hidden = !ref;
  dn.textContent = !ref ? ""
    : refRow ? `Δ under each value: difference from ① ${sysName(ref)} on this set (blue = better, gold = worse). ` +
      "The intervals are not paired, so a small Δ can be noise."
    : `① ${sysName(ref)} has no row on ${panelLabel(STATE.task)} — no Δ shown.`;
  const body = $("#board-body");
  body.innerHTML = "";
  if (!sorted.length) {
    const td = el("td", "empty-cell");
    td.colSpan = cols.length + 1;
    if (!STATE.langs.length) td.append(el("div", "empty-state", "no language picked — pick at least one under langs"));
    else if (scope.length) td.append(filterEmptyMsg());
    else td.append(el("div", "empty-state", `no rows for ${panelLabel(STATE.task)} / ${scopeLabel()}`));
    const row = el("tr", "empty-row");
    row.append(td);
    body.append(row);
    return;
  }

  sorted.forEach((r, i) => {
    const row = el("tr");
    if (isBaseline(r.model)) row.classList.add("gt");
    if (isCompared(r.model)) row.classList.add("cmp");
    row.style.animationDelay = `${Math.min(i * 22, 600)}ms`;

    const lead = el("td", "lead");
    const wrap = el("div", "model-name");
    wrap.append(cmpToggleEl(r.model));
    const [tag, extra] = rowTags(r);
    if (tag) wrap.append(tag);
    const nm = nameEl(r.model);
    // the name column truncates on narrow windows (app.css): the full name on hover
    if (!nm.title) nm.title = sysName(r.model);
    wrap.append(nm, ...extra);
    lead.append(wrap);
    row.append(lead);

    cols.forEach((m) => {
      const td = el("td");
      const v = m.get(r);
      const cell = el("div", "cell");
      const vs = m.fmt(v, r);
      cell.append(el("span", "v" + (vs == null ? " na" : ""), vs == null ? "—" : vs));
      // On a panel board the cell is an estimate from a subsample, so it carries its
      // interval: without it the extra digits read as precision the panel doesn't have.
      const ci = cellCi(r, m);
      if (ci) cell.append(ci);
      if (vs != null && !m.neutral) cell.append(refRow ? dltEl(m, r, refRow) : gaugeEl(m, v, ranges[m.key]));
      if (m.key === "n") { const miss = missingItems(r, STATE.task, counts); if (miss) cell.append(missingTag(r, miss)); }
      const note = aggNote(r, m, vs);
      if (note) td.title = note;
      td.append(cell);
      row.append(td);
    });

    // a focusable row: Enter / Space open the drawer like a click
    const open = () => openDrawer(r.model, STATE.task, r.set);
    row.tabIndex = 0;
    row.onclick = open;
    row.onkeydown = (e) => {
      if (e.target !== row || (e.key !== "Enter" && e.key !== " ")) return;
      e.preventDefault();
      open();
    };
    body.append(row);
  });
}

// Hover text of an aggregate board cell: which languages the number averages ("" for a
// language cell). The prosody distances say how the prosody view's panels differ.
function aggNote(r, m, vs) {
  if (r.set !== ALL_SET && r.set !== SEL_SET) return "";
  const k = r.panel ? r.panel.langs : r.macro ? r.macro.langs : null;
  if (m.key === "n") return `items summed over ${k == null ? "its" : k} language${k === 1 ? "" : "s"}`;
  const of = r.panel ? r.panel.langs : r.macro ? r.macro.of : langsForTask(STATE.task).length;
  const basket = r.panel ? `panel estimate: macro over its ${of} languages`
    : r.set === SEL_SET ? `mean over the ${of} picked languages` : `macro over all ${of} languages`;
  let s = vs == null
    ? (r.macro && r.macro.langs < r.macro.of
      ? `no ${m.label}: scored on ${r.macro.langs} of the ${r.macro.of} languages`
      : `no ${m.label}: it needs a value in each of the ${of} languages`)
    : `${m.label} ${vs} — ${basket}, each language counted once`;
  if (/^paired_|_x$/.test(m.key))
    s += "\nThe prosody view's “all languages” panels average only the languages every shown system has, so their numbers differ.";
  return s;
}

// N per language for the missing-items tag: every system's N on `task`, and real
// speech's N, which holds every item of the set (its full leaf, or its panel restriction).
function itemCounts(task) {
  const sys = new Map(), ref = new Map();
  STATE.snap.rows.forEach((r) => {
    if (r.set === ALL_SET || r.set === SEL_SET || r.n == null) return;
    if (isRealSpeech(r.model)) { if (r.task === task || isBaselineFor(r, task)) ref.set(r.set, r.n); }
    else if (r.task === task) sys.set(`${r.model}|${r.set}`, r.n);
  });
  return { sys, ref };
}
// The items a row misses in its scope (ALL: every language of the task, SEL: the picked
// ones, else its own), against real speech's N per language: {missing, of, langs:
// [[lang, n, of]]}, or null when it misses none. Only the languages the system is scored
// on count: a language it lacks altogether is the k/N langs tag's.
function missingItems(r, task, counts) {
  if (isBaseline(r.model)) return null;
  const langs = r.set === ALL_SET ? langsForTask(task) : r.set === SEL_SET ? STATE.langs : [r.set];
  let missing = 0, of = 0;
  const short = [];
  langs.forEach((l) => {
    const n = counts.sys.get(`${r.model}|${l}`), want = counts.ref.get(l);
    if (n == null || want == null) return;
    of += want;
    if (n < want) { missing += want - n; short.push([l, n, want]); }
  });
  return missing ? { missing, of, langs: short } : null;
}
function missingTag(r, miss) {
  const t = el("span", "tag thin", `${miss.missing.toLocaleString()} missing`);
  const within = r.macro && r.macro.langs < r.macro.of ? ` (in the ${r.macro.langs} languages it is scored on)` : "";
  t.title = `${(miss.of - miss.missing).toLocaleString()} of the ${miss.of.toLocaleString()} items scored${within}: ` +
    `real speech has every item; missing per language: ` +
    miss.langs.map(([l, n, of]) => `${l} ${of - n} (${n.toLocaleString()}/${of.toLocaleString()})`).join(", ");
  return t;
}

// The tags beside a model name: its family tag (before the name) and the row's
// provenance tags (after it).
function rowTags(r) {
  const [tcls, tlab] = modelTag(r.model);
  const extra = [];
  // On a panel board almost every row is the full-set leaf restricted to the
  // panel, so the rare thing worth marking is a row that was actually generated
  // on the panel task; and a leaf that misses part of the panel is estimating a
  // slightly different population, so it says how much it covers.
  if (r.panel) {
    if (!r.panel.backfilled) {
      const t = el("span", "tag run", "run");
      t.title = "generated and scored on the panel task itself";
      extra.push(t);
    }
    if (r.panel.coverage != null && r.panel.coverage < 0.999) {
      const t = el("span", "tag thin", `${Math.round(r.panel.coverage * 100)}%`);
      t.title = `leaf covers ${(r.panel.coverage * 100).toFixed(1)}% of this language's panel weight; weights renormalised over what it has`;
      extra.push(t);
    }
  }
  // a full-set macro needs every language: a system scored on fewer says how many
  if (r.macro && r.macro.langs < r.macro.of) {
    const t = el("span", "tag thin", `${r.macro.langs}/${r.macro.of} langs`);
    t.title = `scored on ${r.macro.langs} of the set's ${r.macro.of} languages: no macro, ` +
      `a mean over a different language subset is a different quantity`;
    extra.push(t);
  }
  return [tlab ? el("span", `tag ${tcls}`, tlab) : null, extra];
}

// a panel board's 95% interval for metric `m` of row `r` at the value's decimals, or null
// (full sets, no value)
function cellCi(r, m) {
  const ci = r.panel && m.ci ? m.ci(r) : null;
  return ci && m.get(r) != null ? el("span", "ci", fmtIv(ci, hwFor(m.key, r))) : null;
}

// the bar under a board value: its place in the column's range over the real models,
// full = best (orange / amber for the bottom / middle third). The range leaves the
// references out, so real speech (or a codec) can sit past either end of it: the fill is
// clamped to its track.
function gaugeEl(m, v, [lo, hi]) {
  const g = el("div", "gauge");
  const bar = el("i");
  const unit = (x) => Math.min(1, Math.max(0, x));
  let t = hi > lo ? unit((v - lo) / (hi - lo)) : 1;   // 0..1
  if (m.low) t = 1 - t;                             // 1 = best
  bar.style.width = `${Math.max(4, t * 100)}%`;
  if (t < 0.34) bar.classList.add("bad");
  else if (t < 0.67) bar.classList.add("warn");
  g.append(bar);
  return g;
}

// metric m's signed difference d at row r's decimals: "+1.2" / "−1.2", "±0.0" when it
// prints as zero; `better` = d points the metric's better way (null for a zero)
function fmtDelta(m, d, r) {
  const mag = m.fmt(Math.abs(d), r);
  if (!/[1-9]/.test(mag)) return { text: `±${mag}`, better: null };
  return { text: (d > 0 ? "+" : "−") + mag, better: m.low ? d < 0 : d > 0 };
}
// A board value's Δ against the compare set's first member (`refRow`): blue better, gold
// worse, grey when it prints as zero; "ref" on that member's own row. A plain difference:
// the two intervals are not paired.
function dltEl(m, r, refRow) {
  if (r.model === refRow.model) return el("span", "dlt ref", "ref");
  const v = m.get(r), rv = m.get(refRow);
  if (v == null || isNaN(v) || rv == null || isNaN(rv)) return el("span", "dlt", "—");
  const { text, better } = fmtDelta(m, v - rv, r);
  return el("span", "dlt " + (better == null ? "same" : better ? "better" : "worse"), text);
}

// Phone board (app.css, ≤ 720px wide): a ranked list in place of the table. The
// "rank by" pills pick the sort; the ranking metric gets the big number and gauge,
// the next two peek under the name, and a tap opens every metric plus the drawer.
function renderBoardList(sorted, cols, ranges, arrow, refRow) {
  const pills = $("#rank-pills");
  pills.innerHTML = "";
  cols.forEach((m) => {
    const on = STATE.sortKey === m.key;
    const b = el("button", on ? "on" : "", (m.short || m.label) + (on ? ` ${arrow}` : ""));
    b.type = "button";
    b.title = m.label;
    b.dataset.sort = m.key;
    b.onclick = () => setSort(m.key);
    pills.append(b);
  });
  revealChip(pills);

  const list = $("#board-list");
  list.innerHTML = "";
  const pm = METRIC[STATE.sortKey] || METRIC.wer;   // sorted by name: WER still headlines
  const peek = cols.filter((m) => m !== pm).slice(0, 2);
  const more = cols.length - 1 - peek.length;
  const lab = (m) => (m.short || m.label).toLowerCase();
  let rank = 0;
  sorted.forEach((r, i) => {
    const li = el("li", "bl-row" + (isBaseline(r.model) ? " gt" : "") + (isCompared(r.model) ? " cmp" : ""));
    li.style.animationDelay = `${Math.min(i * 22, 600)}ms`;
    const main = el("button", "bl-main");
    main.type = "button";
    main.setAttribute("aria-expanded", "false");
    const v = pm.get(r), vs = pm.fmt(v, r);
    // a reference (GT, Whisper) or a row without the metric holds no place in the ranking
    const ranked = vs != null && !isBaseline(r.model);
    main.append(el("span", "bl-rank", ranked ? String(++rank).padStart(2, "0") : ""));

    const id = el("span", "bl-id");
    const name = el("span", "bl-name");
    const [tag, extra] = rowTags(r);
    if (isCompared(r.model)) name.append(el("b", "cmp-n", String(cmpIndex(r.model))), " ");
    if (tag) name.append(tag);
    name.append(nameEl(r.model), ...extra);
    const sub = el("span", "bl-sub");
    // whole items that wrap, never an ellipsis that would cut a value off
    peek.forEach((m) => sub.append(el("span", "", `${lab(m)} ${m.fmt(m.get(r), r) ?? "—"}`)));
    if (more > 0) sub.append(el("span", "", `+${more}`));
    id.append(name, sub);

    const score = el("span", "bl-score");
    score.append(el("span", "bl-v" + (vs == null ? " na" : ""), vs ?? "—"));
    const ci = cellCi(r, pm);
    if (ci) score.append(ci);
    if (vs != null && !pm.neutral) score.append(refRow ? dltEl(pm, r, refRow) : gaugeEl(pm, v, ranges[pm.key]));
    main.append(id, score);
    main.onclick = () => toggleBoardItem(li, r, cols, pm);
    li.append(main);
    if (STATE.boardOpen === r.model) {
      main.setAttribute("aria-expanded", "true");
      li.append(boardItemDetail(r, cols, pm));
    }
    list.append(li);
  });
}

// one row open at a time; toggled in place, not by re-rendering (which would replay
// every row's reveal animation)
function toggleBoardItem(li, r, cols, pm) {
  const open = STATE.boardOpen !== r.model;
  $$("#board-list .bl-detail").forEach((n) => n.remove());
  $$("#board-list .bl-main").forEach((b) => b.setAttribute("aria-expanded", "false"));
  STATE.boardOpen = open ? r.model : null;
  if (!open) return;
  li.querySelector(".bl-main").setAttribute("aria-expanded", "true");
  li.append(boardItemDetail(r, cols, pm));
}

function boardItemDetail(r, cols, pm) {
  const d = el("div", "bl-detail");
  const grid = el("div", "bl-metrics");
  cols.forEach((m) => {
    const c = el("div", m === pm ? "on" : "");
    const k = el("span", "k", m.label);
    const vs = m.fmt(m.get(r), r);
    c.append(k, el("b", vs == null ? "na" : "", vs ?? "—"));
    if (m.key === "n") { const miss = missingItems(r, STATE.task, itemCounts(STATE.task)); if (miss) c.append(missingTag(r, miss)); }
    const ci = cellCi(r, m);
    if (ci) c.append(ci);
    grid.append(c);
  });
  // the drawer: an aggregate row (ALL, or the mean over the picked languages) drills into
  // the languages it averages, a language row into its utterances
  const go = el("button", "bl-drill",
    r.set === ALL_SET || r.set === SEL_SET ? "Per-language breakdown →" : "Utterances →");
  go.type = "button";
  go.onclick = () => openDrawer(r.model, STATE.task, r.set);
  d.append(grid, go);
  // phones: the compare toggle the table's lead cell carries on a desktop
  if (!isBaseline(r.model)) {
    const on = isCompared(r.model);
    const cb = el("button", "bl-cmp" + (on ? " on" : ""), on ? "Remove from compare" : "Add to compare");
    cb.type = "button";
    if (!on && STATE.compare.length >= COMPARE_MAX) { cb.disabled = true; cb.title = "compare holds 3 systems"; }
    cb.onclick = () => toggleCompare(r.model);
    d.append(cb);
  }
  return d;
}

// a column's sort direction until the user flips it: the metric's better end first, names A→Z
function sortDefaultDir(key) {
  const m = METRIC[key];
  return key === "model" || (m && m.low) ? "asc" : "desc";
}

// STATE.sortDir holds a direction only while it differs from the column's default (null
// = default), so the address carries a direction only once the user flipped it
function setSort(key) {
  if (STATE.sortKey === key) {
    const def = sortDefaultDir(key);
    const flipped = (STATE.sortDir || def) === "asc" ? "desc" : "asc";
    STATE.sortDir = flipped === def ? null : flipped;
  } else {
    STATE.sortKey = key;
    STATE.sortDir = null;
  }
  // the sort controls are rebuilt: keep keyboard focus on the one that was used
  const used = document.activeElement && document.activeElement.dataset
    ? document.activeElement.dataset.sort : null;
  const box = used ? document.activeElement.parentElement.closest("#board-head, #rank-pills") : null;
  renderBoard();
  if (box) { const b = box.querySelector(`[data-sort="${used}"]`); if (b) b.focus(); }
  syncUrl();
}

// ---------------------------------------------------------------------------
// heatmap grid
// ---------------------------------------------------------------------------
function lerpColor(t) {
  // t: 0=worst .. .5=neutral .. 1=best — a zyphra orange↔blue diverging scale,
  // pale enough for dark text to read on top (worse=orange, best=blue). The neutral
  // stop is the surface white, so it stays distinct from empty (--bg) cells.
  const stops = [[243, 190, 156], [250, 250, 249], [176, 208, 250]];
  const seg = t < 0.5 ? 0 : 1;
  const f = t < 0.5 ? t / 0.5 : (t - 0.5) / 0.5;
  const a = stops[seg], b = stops[seg + 1];
  const c = a.map((x, i) => Math.round(x + (b[i] - x) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function renderGrid() {
  syncMetricSelect();   // may fall back to WER: before the metric is read
  const m = METRIC[STATE.metric];
  const scroll = $("#grid-scroll");
  scroll.innerHTML = "";

  const task = STATE.task;
  // models with a row in a picked language (+ matching gt), of the system scope
  const modelSet = new Set();
  STATE.snap.rows.forEach((r) => {
    if ((r.task === task || isBaselineFor(r, task)) && STATE.langs.includes(r.set) && sysShown(r.model)) modelSet.add(r.model);
  });
  // the colour range and the column order are taken over every model of the scope, so the
  // filter never recolours a cell or moves a column
  const allModels = Array.from(modelSet);

  // index value by model|set
  const scope = scopeSet();
  const aggCol = STATE.langs.length > 1 ? scope : null;
  const idx = {};
  STATE.snap.rows.forEach((r) => { idx[`${r.model}|${r.task}|${r.set}`] = r; });
  const sel = aggCol === SEL_SET ? new Map(aggregateRows(task, STATE.langs).map((r) => [r.model, r])) : null;
  const lookup = (model, set) => {
    if (set === SEL_SET) return sel.get(model);
    const r = idx[`${model}|${task}|${set}`];
    // Fall back to the flat leaf only for the baseline's OWN full task. On a panel
    // board a missing panel row means build_results.py dropped it for coverage —
    // substituting the full-set floor there would score a different item set.
    if (r || !isFlatBaseline(model) || gtTaskOf(model) !== task) return r;
    return idx[`${model}||${set}`];
  };
  const val = (mo, l) => { const r = lookup(mo, l), v = r ? m.get(r) : null; return v == null || isNaN(v) ? null : v; };
  const isAgg = (l) => l === ALL_SET || l === SEL_SET;

  // Δ mode (STATE.gridMode): each cell the difference from the compare set's first member
  // in that column (its own row keeps its values), when that system has rows here
  const ref = STATE.compare[0];
  const delta = STATE.gridMode === "delta" && !!ref && modelSet.has(ref);
  const dOf = (mo, l) => {
    if (mo === ref) return 0;
    const v = val(mo, l), rv = val(ref, l);
    return v == null || rv == null ? null : v - rv;
  };

  // columns: the aggregate of the picked languages (ALL, or SEL for a subset; none for a
  // single language), then each picked language — A→Z, or hardest first: by the mean over
  // the shown systems (references aside), worst first, languages without a value last
  const order = STATE.langs.slice();
  if (STATE.gridCols === "hard") {
    const sys = allModels.filter((mo) => !isBaseline(mo));
    const meanOf = new Map(order.map((l) => {
      const vs = sys.map((mo) => val(mo, l)).filter((v) => v != null);
      return [l, vs.length ? vs.reduce((a, b) => a + b, 0) / vs.length : null];
    }));
    order.sort((a, b) => {
      const x = meanOf.get(a), y = meanOf.get(b);
      if (x == null || y == null) return x == null && y == null ? a.localeCompare(b) : x == null ? 1 : -1;
      return (m.low ? y - x : x - y) || a.localeCompare(b);
    });
  }
  const langs = (aggCol ? [aggCol] : []).concat(order);

  // row order (STATE.gridSort): the references (real speech, ASR, codec) first, by name,
  // as on the board's name sort; then the systems by name or by one column's value (its Δ
  // in Δ mode, the reference row counting 0), the metric's better end first until flipped,
  // a system without a value there last
  const colKey = (l) => (isAgg(l) ? "agg" : l);
  const gs = STATE.gridSort;
  if (gs.key !== "name" && !langs.some((l) => colKey(l) === gs.key)) {
    gs.key = "name"; gs.dir = null;   // that column is no longer shown
    syncUrl();
  }
  const dir = gs.dir || gridSortDefault(gs.key, m);
  const sgn = dir === "asc" ? 1 : -1;
  const sortCol = langs.find((l) => colKey(l) === gs.key);
  const byName = (a, b) => sysName(a).localeCompare(sysName(b), undefined, { numeric: true, sensitivity: "base" });
  const models = allModels.filter(matchesFilter);
  const sortVal = new Map();
  if (sortCol) models.forEach((mo) => sortVal.set(mo, delta ? dOf(mo, sortCol) : val(mo, sortCol)));
  models.sort((a, b) => {
    const ra = isBaseline(a), rb = isBaseline(b);
    if (ra !== rb) return ra ? -1 : 1;
    if (ra) return byName(a, b);
    if (!sortCol) return byName(a, b) * sgn;
    const va = sortVal.get(a), vb = sortVal.get(b);
    if (va == null || vb == null) return va == null && vb == null ? byName(a, b) : va == null ? 1 : -1;
    return (va - vb) * sgn || byName(a, b);
  });

  // value range across grid: exclude baselines so the colour scale reflects the
  // spread among real models (GT/Whisper shouldn't compress it), and exclude the
  // ALL column — it is a macro-average of the very cells beside it, so letting it
  // set the scale would compress the per-language spread the heatmap exists to show.
  // But if only baselines are present, calibrate over them — otherwise the range
  // collapses and every cell clamps to a colour extreme.
  const collect = (skipBaseline) => {
    const out = [];
    allModels.forEach((mo) => langs.forEach((l) => {
      if (isAgg(l) || (skipBaseline && isBaseline(mo))) return;
      const v = val(mo, l);
      if (v != null) out.push(v);
    }));
    return out;
  };
  let vals = collect(true);
  if (!vals.length) vals = collect(false);
  vals.sort((a, b) => a - b);
  const clip = STATE.gridClip / 100;
  const autoLo = vals.length ? quantile(vals, clip) : 0;
  const autoHi = vals.length ? quantile(vals, 1 - clip) : 1;
  const man = gridBounds(m, autoLo, autoHi);   // applies the typed bounds that are valid
  let lo = man.lo != null ? man.lo : autoLo;
  let hi = man.hi != null ? man.hi : autoHi;
  // a kept manual bound that the automatic other end has since crossed (the clip, task or
  // languages changed): the automatic range is used, and the knob says so
  const crossed = !(hi > lo);
  if (crossed) { lo = autoLo; hi = autoHi; }
  // values outside [lo, hi] clamp to the colour extremes (see the cell loop)
  const norm = (v) => { let t = hi > lo ? (v - lo) / (hi - lo) : 1; return m.low ? 1 - t : t; };
  syncGridTools(m, autoLo, autoHi, man, crossed);
  // Δ colours: ±D, the (1 − clip) quantile of |Δ| over the systems' language cells, spans
  // the scale; the typed bounds are values, so they rest while Δ is shown
  let D = 0;
  if (delta) {
    const ds = [];
    allModels.forEach((mo) => {
      if (isBaseline(mo) || mo === ref) return;
      order.forEach((l) => { const d = dOf(mo, l); if (d != null) ds.push(Math.abs(d)); });
    });
    ds.sort((a, b) => a - b);
    D = ds.length ? quantile(ds, 1 - clip) : 0;
    $("#grid-lo").disabled = $("#grid-hi").disabled = $("#grid-auto").disabled = true;
  } else {
    $("#grid-lo").disabled = $("#grid-hi").disabled = false;
  }
  const tDelta = (d) => 0.5 + 0.5 * Math.max(-1, Math.min(1, D > 0 ? d / D : 0)) * (m.low ? -1 : 1);
  syncGridSegs(ref, modelSet.has(ref), delta);

  // headings: every one is a sort button (the corner one sorts by name); the sorted one
  // carries aria-sort and the arrow
  const tbl = el("table", "heat");
  const thead = el("thead"); const htr = el("tr");
  const sortTh = (key, label, cls, what) => {
    const th = el("th", cls);
    const b = el("button", "sort-btn", label);
    b.type = "button";
    b.dataset.sort = key;
    b.title = `sort by ${what}`;
    if (gs.key === key) {
      th.setAttribute("aria-sort", dir === "asc" ? "ascending" : "descending");
      b.append(el("span", "arr", dir === "asc" ? "▲" : "▼"));
    }
    b.onclick = () => setGridSort(key);
    th.append(b);
    return th;
  };
  htr.append(sortTh("name", "system", "", "system name"));
  langs.forEach((l) => htr.append(sortTh(colKey(l), l, isAgg(l) ? "all" : "",
    `${delta ? "Δ " : ""}${m.label} ${l === ALL_SET ? "over all languages" : l === SEL_SET ? "over the picked languages" : "in " + l}`)));
  thead.append(htr); tbl.append(thead);

  const tbody = el("tbody");
  models.forEach((mo) => {
    const tr = el("tr");
    const th = el("th", "", sysName(mo));
    th.title = sysName(mo);   // phones cut the name column short (app.css)
    if (isCompared(mo)) {
      tr.classList.add("cmp");
      th.prepend(el("b", "cmp-n", String(cmpIndex(mo))), " ");
    }
    const open = () => openDrawer(mo, task, aggCol || STATE.langs[0]);   // the per-language breakdown
    th.tabIndex = 0;
    th.onclick = open;
    th.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } };
    tr.append(th);
    langs.forEach((l) => {
      const r = lookup(mo, l);
      const v = val(mo, l);
      const td = el("td", isAgg(l) ? "all" : "");
      if (v == null) {
        td.classList.add("empty"); td.textContent = "·";
        tr.append(td);
        return;
      }
      const vs = m.fmt(v, r);
      const where = l === ALL_SET
        ? `${r.panel ? "panel estimate" : "macro"} over all ${r.panel ? r.panel.langs : STATE.langs.length} languages`
        : l === SEL_SET ? `mean over the ${STATE.langs.length} picked languages` : l;
      td.title = `${sysName(mo)} · ${where}\n${m.label} = ${vs}  (n=${r.n})`;
      td.onclick = () => openDrawer(mo, task, l);
      if (!delta) {
        td.style.background = lerpColor(Math.max(0, Math.min(1, norm(v))));
        td.textContent = vs;
      } else if (mo === ref) {
        td.classList.add("ref");
        td.textContent = vs;
      } else {
        const d = dOf(mo, l);
        if (d == null) {
          td.classList.add("empty");
          td.textContent = "—";
          td.title += `\n${sysName(ref)} has no ${m.label} here: no Δ`;
        } else {
          const { text } = fmtDelta(m, d, r);
          td.style.background = lerpColor(tDelta(d));
          td.textContent = text;
          td.title += `\nΔ ${text} vs ${sysName(ref)}`;
        }
      }
      tr.append(td);
    });
    tbody.append(tr);
  });
  if (!models.length) {
    const td = el("td", "empty-cell");
    td.colSpan = langs.length + 1;
    td.append(allModels.length ? filterEmptyMsg()
      : el("div", "empty-state", STATE.langs.length ? `no rows for ${panelLabel(task)} / ${scopeLabel()}`
        : "no language picked — pick at least one under langs"));
    const row = el("tr", "empty-row");
    row.append(td);
    tbody.append(row);
  }
  tbl.append(tbody);
  scroll.append(tbl);

  const legend = $("#grid-legend");
  legend.innerHTML = "";
  const bar = el("div", "legend-bar");
  bar.style.background = `linear-gradient(90deg, ${lerpColor(0)}, ${lerpColor(0.5)}, ${lerpColor(1)})`;
  if (delta) {
    legend.append(el("span", "legend-end legend-metric", `Δ ${m.label} vs ${sysName(ref)}`), el("span", "", "worse"),
      el("span", "legend-end", `${m.low ? "+" : "−"}${gridR4(D)}`), bar,
      el("span", "legend-end", `${m.low ? "−" : "+"}${gridR4(D)}`), el("span", "", "better"));
    return;
  }
  // the bar runs worse → better, so for lower-is-better metrics the left end is `hi`
  const [worseV, betterV] = m.low ? [hi, lo] : [lo, hi];
  legend.append(el("span", "legend-end legend-metric", m.label));
  legend.append(el("span", "", `worse`));
  legend.append(el("span", "legend-end", `${m.low ? "≥" : "≤"} ${gridR4(worseV)}`));
  legend.append(bar);
  legend.append(el("span", "legend-end", `${m.low ? "≤" : "≥"} ${gridR4(betterV)}`));
  legend.append(el("span", "", "better"));
}

// the grid's mode seg (values / Δ vs ①: Δ needs a compared system with rows on the set) and
// its column-order seg
function syncGridSegs(ref, refHere, delta) {
  $$("#grid-mode-seg button").forEach((b) => {
    b.classList.toggle("on", b.dataset.gm === (delta ? "delta" : "values"));
    if (b.dataset.gm !== "delta") return;
    b.disabled = !refHere;
    b.title = !ref ? "pick a system to compare first"
      : !refHere ? `${sysName(ref)} has no row on ${panelLabel(STATE.task)}`
      : `each cell's difference from ① ${sysName(ref)}`;
  });
  $$("#grid-cols-seg button").forEach((b) => b.classList.toggle("on", b.dataset.gc === STATE.gridCols));
}

// a value column sorts the metric's better end first, the name column A→Z
const gridSortDefault = (key, m) => (key === "name" || m.low ? "asc" : "desc");

// a heading click: that column, better-first; again flips (STATE.gridSort.dir holds a
// direction only while it differs from the default, like the board's sortDir)
function setGridSort(key) {
  const gs = STATE.gridSort, def = gridSortDefault(key, METRIC[STATE.metric]);
  if (gs.key === key) {
    const flipped = (gs.dir || def) === "asc" ? "desc" : "asc";
    gs.dir = flipped === def ? null : flipped;
  } else {
    gs.key = key;
    gs.dir = null;
  }
  // the headings are rebuilt: keep keyboard focus on the one that was used
  const a = document.activeElement;
  const refocus = a && a.closest && a.closest("#grid-scroll thead");
  renderGrid();
  if (refocus) { const b = $(`#grid-scroll thead [data-sort="${CSS.escape(key)}"]`); if (b) b.focus(); }
  syncUrl();
}

// the grid's cells (gmode=delta: Δ vs the first compared system) and column order
// (gcols=hard: hardest first), each left out at its default
urlState("grid", "gmode", () => (STATE.gridMode === "delta" ? "delta" : null),
  (v) => { STATE.gridMode = v === "delta" ? "delta" : "values"; });
urlState("grid", "gcols", () => (STATE.gridCols === "hard" ? "hard" : null),
  (v) => { STATE.gridCols = v === "hard" ? "hard" : "alpha"; });

// the grid's sort in the address: gsort=<column>[.asc|.desc], left out for the name order
urlState("grid", "gsort",
  () => {
    const { key, dir } = STATE.gridSort;
    return key === "name" && !dir ? null : key + (dir ? "." + dir : "");
  },
  (v) => {
    const s = v || "name", i = s.lastIndexOf("."), d = i > 0 ? s.slice(i + 1) : "";
    const ok = d === "asc" || d === "desc";
    STATE.gridSort = { key: ok ? s.slice(0, i) : s, dir: ok ? d : null };
  });

// The values a metric can take: a typed colour bound outside them is refused. Similarity
// is a cosine ×100; the MPM span is a difference that can dip below 0; the rest are
// percentages, a 1–5 MOS, or factors and distances ≥ 0.
const GRID_DOMAIN = { wer: [0, 100], tail50: [0, 100], spk: [-100, 100], spk_xutt: [-100, 100],
                      sota_mos: [1, 5], mpm_span: [-Infinity, Infinity] };
const gridDomain = (m) => GRID_DOMAIN[m.key] || [0, Infinity];
const gridR4 = (v) => String(Number(v.toPrecision(4)));

// Check the typed bounds (GRID_PENDING) of metric `m`: a number inside its possible values
// that keeps min below max (the other bound manual, else automatic) is applied; any other
// entry keeps its `err` and stays pending. Re-checked on every draw, so fixing the other
// bound lets a refused one apply. Returns the manual {lo, hi} in force.
function gridBounds(m, autoLo, autoHi) {
  const [dlo, dhi] = gridDomain(m);
  let man = STATE.gridRange[m.key] || { lo: null, hi: null };
  ["lo", "hi"].forEach((which) => {
    const p = GRID_PENDING[which];
    if (!p) return;
    const v = Number(p.text);
    const other = which === "lo" ? (man.hi ?? autoHi) : (man.lo ?? autoLo);
    p.err = p.badInput ? "not a number"
      : p.text === "" ? null
      : !isFinite(v) ? "not a number"
      : v < dlo || v > dhi ? (dhi === Infinity ? `${m.label} cannot be below ${dlo}` : `${m.label} runs ${dlo}–${dhi}`)
      : which === "lo" && !(v < other) ? `min must be below max (${gridR4(other)})`
      : which === "hi" && !(v > other) ? `max must be above min (${gridR4(other)})`
      : null;
    if (p.err) return;
    man = { ...man, [which]: p.text === "" ? null : v };
    GRID_PENDING[which] = null;
  });
  if (man.lo == null && man.hi == null) delete STATE.gridRange[m.key];
  else STATE.gridRange[m.key] = man;
  return man;
}

// Reflect the range in the (static) knob: the clip slider, and the min/max fields — a
// manual bound shows as its value, an automatic one as the placeholder, a refused entry
// stays as typed, marked invalid, with the reason beside the fields.
function syncGridTools(m, autoLo, autoHi, man, crossed) {
  $("#grid-clip").value = STATE.gridClip;
  $("#grid-clip-val").textContent = STATE.gridClip ? `p${STATE.gridClip}–p${100 - STATE.gridClip}` : "min–max";
  const [dlo, dhi] = gridDomain(m);
  const msgs = [];
  [["lo", autoLo], ["hi", autoHi]].forEach(([which, av]) => {
    const inp = $(`#grid-${which}`), p = GRID_PENDING[which];
    if (p) msgs.push(p.err);
    else if (document.activeElement !== inp) inp.value = man[which] != null ? gridR4(man[which]) : "";
    inp.placeholder = gridR4(av);
    if (dlo === -Infinity) inp.removeAttribute("min"); else inp.min = dlo;
    if (dhi === Infinity) inp.removeAttribute("max"); else inp.max = dhi;
    if (p || (crossed && man[which] != null)) inp.setAttribute("aria-invalid", "true");
    else inp.removeAttribute("aria-invalid");
  });
  if (!msgs.length && crossed && (man.lo != null || man.hi != null)) msgs.push("min and max cross: automatic range in use");
  $("#grid-range-msg").textContent = msgs.join(" · ");
  $("#grid-auto").disabled = !STATE.gridClip && man.lo == null && man.hi == null && !GRID_PENDING.lo && !GRID_PENDING.hi;
}

// ---------------------------------------------------------------------------
// drawer / drill-down
// ---------------------------------------------------------------------------
let DD_ROWS = [];
// The open drawer's family-set descriptor (scripts/results_doc/set_items: grade, kind,
// unit, higher, expect, heard, note, title, set), null for a core-set cell; its seg pick
// (pass: all | fails | passes; value: items | worst), the grade chip's colour rule, and
// a counter so a slow load never paints over a drawer opened after it.
let DD_SET = null;
let DD_MODE = "all";
let DD_CLASS = null;
let DD_PAIRS = null;   // pairwise family sets: the rows grouped into pairs (ddPairs)
let DD_TOKEN = 0;
// The drawer's levels, bottom first ({model, task, lang}): an aggregate's per-language
// breakdown, then the language drilled into. ← / Esc step back one, ✕ closes all; the
// element that opened the drawer gets the focus back.
let DD_STACK = [];
let DD_OPENER = null;
const isAggSet = (l) => l === ALL_SET || l === SEL_SET;

function bindDrawer() {
  const d = $("#drawer");
  d.inert = true;
  $("#dd-close").onclick = closeDrawer;
  $("#dd-back").onclick = ddBack;
  $("#scrim").onclick = closeDrawer;
  document.addEventListener("keydown", (e) => {
    if (d.classList.contains("hidden")) return;
    if (e.key === "Escape") { e.preventDefault(); ddBack(); }
    else if (e.key === "Tab") ddTrapTab(e);
  });
  // modal: focus never rests behind the drawer while it is open
  document.addEventListener("focusin", (e) => {
    if (!d.classList.contains("hidden") && !d.contains(e.target)) d.focus({ preventScroll: true });
  });
  $("#dd-filter").oninput = (e) => filterUtt(e.target.value.toLowerCase());
}

// Tab and Shift+Tab cycle through the drawer's own controls
function ddTrapTab(e) {
  const d = $("#drawer");
  const f = $$('button, [href], input, select, textarea, audio[controls], [tabindex]:not([tabindex="-1"])', d)
    .filter((x) => !x.disabled && x.getClientRects().length);
  const a = document.activeElement;
  if (!f.length) { e.preventDefault(); d.focus(); return; }
  const first = f[0], last = f[f.length - 1];
  if (e.shiftKey && (a === first || a === d || !d.contains(a))) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && (a === last || !d.contains(a))) { e.preventDefault(); first.focus(); }
}

// Show the drawer (the top level is being drawn into it) with its back button.
function ddShow() {
  const d = $("#drawer");
  if (d.classList.contains("hidden")) {
    const a = document.activeElement;
    DD_OPENER = a && a !== document.body && !d.contains(a) ? a : null;
  }
  d.classList.remove("hidden");
  d.inert = false;
  d.setAttribute("aria-hidden", "false");
  $("#scrim").classList.remove("hidden");
  const up = DD_STACK[DD_STACK.length - 2], back = $("#dd-back");
  back.hidden = !up;
  if (up) {
    back.textContent = "← " + (up.lang === ALL_SET ? "all languages" : `${STATE.langs.length} picked languages`);
    back.title = "back to the per-language breakdown (Esc)";
  }
  d.focus({ preventScroll: true });
}

// Hide the drawer and forget its levels (no history step: closeDrawer / the address do that).
function hideDrawer() {
  const d = $("#drawer");
  DD_STACK = [];
  if (d.classList.contains("hidden")) return;
  ++DD_TOKEN;   // a load still in flight paints nothing
  resetAudio();
  d.classList.add("hidden");
  d.inert = true;
  d.setAttribute("aria-hidden", "true");
  $("#scrim").classList.add("hidden");
  const back = DD_OPENER;
  DD_OPENER = null;
  if (back && back.isConnected) back.focus({ preventScroll: true });
}

// Open the drawer on the levels an address asks for (none: closed), unless it shows them.
function syncDrawer(want) {
  const key = (s) => s.map((l) => `${l.model}|${l.task}|${l.lang}`).join(",");
  if (key(want) === key(DD_STACK)) return;
  if (!want.length) { hideDrawer(); return; }
  DD_STACK = want;
  const t = want[want.length - 1];
  openDrawer(t.model, t.task, t.lang, true);
}

// ← / Esc: one level back; at the top level it closes. A level this page pushed is left
// with history.back() (bindAddress redraws the one below); a level that came with the
// address (a reload, a shared link) is replaced, so Back still leaves the page as before.
function ddBack() {
  if (DD_STACK.length < 2) { closeDrawer(); return; }
  if (((history.state && history.state.dd) || 0) > 0) { history.back(); return; }
  DD_STACK = DD_STACK.slice(0, -1);
  const t = DD_STACK[DD_STACK.length - 1];
  openDrawer(t.model, t.task, t.lang, true);
  syncUrl();
}

// The published drill-down: one JSON per board cell on R2, audio keys relative to it.
// Any failure (no media configured, cell not exported, network/CORS) is "not published".
async function loadPublishedUtterances(model, task, lang) {
  const none = { error: "per-utterance rows are not published for this cell", rows: [], total: 0 };
  if (!MEDIA_BASE) return none;
  const seg = (s) => s.split("/").map(encodeURIComponent).join("/");
  let resp;
  try { resp = await fetch(`${MEDIA_BASE}/utt/${seg(model)}/${seg(task)}/${seg(lang)}.json`); }
  catch (e) { return none; }
  if (!resp.ok) return none;
  const d = await resp.json();
  const urls = ["gen_url", "prompt_url", "target_url", "partner_url", "partner_prompt_url"];
  for (const r of d.rows || []) urls.forEach((k) => { if (r[k]) r[k] = `${MEDIA_BASE}/${seg(r[k])}`; });
  return d;
}

// The local server's drill-down: the first page, then the rest in parallel.
async function loadServerUtterances(base) {
  const first = await apiGet(`${base}&offset=0&limit=120`);
  if (first.error || !first.total) return first;
  let rows = first.rows || [];
  const offs = [];
  for (let o = rows.length; o < first.total; o += 120) offs.push(o);
  if (offs.length) {
    const more = await Promise.all(offs.map((o) => apiGet(`${base}&offset=${o}&limit=120`)));
    more.sort((a, b) => (a.offset || 0) - (b.offset || 0));
    more.forEach((p) => { rows = rows.concat(p.rows || []); });
  }
  return { total: first.total, rows, set: first.set };
}

// One board cell's per-utterance rows ({total, rows, set} or {error}): on the static site the
// whole cell from R2, keyed by the board task; else the local server's pages. Flat baselines
// live in results/<model>/<lang>/ dirs (empty task on disk); codec_* baselines live in nested
// results/codec_<id>/<task>/<lang>/ dirs. On a panel board the server restricts the leaf to
// the panel's items and attaches each item's weight, so the drawer shows the same population
// the board scored — for the baselines that means filtering their full-set leaf down to the panel.
function loadCell(model, task, lang, subset = null) {
  if (STATIC_SITE) return loadPublishedUtterances(model, task, lang);
  const diskTask = isFlatBaseline(model) ? "" : task;
  const pn = panelOf(task) ? `&panel=${encodeURIComponent(task)}` : "";
  const sb = subset ? `&subset=${encodeURIComponent(subset)}` : "";
  return loadServerUtterances(`/api/utterances?model=${encodeURIComponent(model)}` +
    `&task=${encodeURIComponent(diskTask)}&lang=${encodeURIComponent(lang)}${pn}${sb}`);
}

// Open a drawer level: a language picked in an aggregate's breakdown is a level above it,
// anything else starts over. Each open is a history entry (state.dd counts the drawer's
// own entries, which closeDrawer steps back over). `restore` draws DD_STACK's top level as
// it is, without a history step (the address and ← do that). `mode` "worst" opens a core
// cell's utterances worst first.
const _ddEsc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[c]));
function openDrawer(model, task, lang, restore = false, mode = null, subset = null) {
  if (!restore) {
    const top = DD_STACK[DD_STACK.length - 1];
    const drill = top && isAggSet(top.lang) && !isAggSet(lang) && top.model === model && top.task === task;
    const depth = DD_STACK.length ? (history.state && history.state.dd) || 0 : 0;
    DD_STACK = drill ? [top, { model, task, lang }] : [{ model, task, lang }];
    history.pushState({ dd: depth + 1 }, "", stateHash());
  }
  resetAudio();   // the drawer body is about to be rebuilt — drop retained players
  const mosRow = mosRefRow(task, lang);
  MOS_REF = mosRow ? mosRow.sota_mos : null;
  MOS_REF_HW = hwFor("sota_mos", mosRow);
  DD_CHAR = ddCharLang(lang);
  DD_CER = DD_CHAR || FLEURS_SETS.has(task);
  DD_MOS = !FLEURS_SETS.has(task);
  const tok = ++DD_TOKEN;
  DD_SET = null;
  ddSeg(null);
  ddShow();
  $("#dd-title").textContent = sysName(model);
  syncDdCompare(model);
  const pmeta = panelOf(task);
  const scope = lang === ALL_SET ? "all languages" : lang === SEL_SET ? `${STATE.langs.length} picked languages` : lang;
  $("#dd-meta").innerHTML = `<b>${panelLabel(task)}</b> · <b>${scope}</b>`
    + (pmeta ? ` · <span class="pill">${pmeta.kind} panel</span>` : "")
    + (subset ? ` · <span class="pill">subset: ${_ddEsc(subset)}</span> <button type="button" id="dd-clear-sub" class="dd-clear-sub">show all</button>` : "");
  const clrSub = $("#dd-clear-sub");
  if (clrSub) clrSub.onclick = () => openDrawer(model, task, lang, false, mode, null);
  $("#dd-filter").value = "";
  $("#dd-filter").placeholder = "filter uid / text…";
  $("#dd-stats").innerHTML = "";
  $("#dd-body").innerHTML = `<div class="loading">loading utterances</div>`;

  // An aggregate row (ALL, or the mean over the picked languages) is not a leaf: there
  // is no single dir on disk to list, and its thousands of items would be an unreadable
  // wall anyway. Its real drill-down is the breakdown it averages — which languages
  // carry the number — from the snapshot rows already loaded. Clicking one opens it.
  if (lang === ALL_SET || lang === SEL_SET) return openAggregateDrawer(model, task, lang);

  loadCell(model, task, lang, subset).then((res) => {
    if (tok !== DD_TOKEN) return;   // another drawer was opened meanwhile
    if (res.error || !res.total) {
      $("#dd-body").innerHTML = STATIC_SITE
        ? `<div class="empty-state">${res.error || "per-utterance rows are not published for this cell"}</div>`
        : `<div class="empty-state">no per-utterance data on disk for this cell.<br><small>${res.error || ""}</small></div>`;
      return;
    }
    const rows = res.rows || [];
    DD_ROWS = rows;
    DD_SET = res.set || null;
    DD_PAIRS = DD_SET && DD_SET.pairs ? ddPairs(rows) : null;
    DD_MODE = DD_SET ? (DD_SET.kind === "pass" ? "all" : "items") : (mode === "worst" ? "worst" : "items");
    if (DD_SET) ddSetMeta(DD_SET, lang);
    if (subset) {
      const mEl = $("#dd-meta");
      if (mEl && !$("#dd-clear-sub")) {
        const subLbl = subset.includes(":") ? subset.split(":").slice(1).join(":") : subset;
        mEl.insertAdjacentHTML("beforeend",
          ` · <span class="pill">subset: ${_ddEsc(subLbl)} (${rows.length})</span> ` +
          `<button type="button" id="dd-clear-sub" class="dd-clear-sub">show all</button>`);
        const clr = $("#dd-clear-sub");
        if (clr) clr.onclick = () => openDrawer(model, task, lang, false, mode, null);
      }
    }
    renderStats(rows);
    renderUtt(rows);
    ddSeg(DD_SET, rows);
  }).catch((e) => {
    $("#dd-body").innerHTML = `<div class="empty-state">failed to load utterances<br><small>${e.message}</small></div>`;
  });
}

// Drill-down for an aggregate row: the per-language pieces it averages (every language
// for ALL, the picked ones for SEL), worst first. This is the honest view of an
// aggregate — it shows how much of the number one bad language is carrying, which a
// single figure hides.
function openAggregateDrawer(model, task, set) {
  const m = METRIC[STATE.metric === "n" ? "wer" : STATE.metric];
  // a flat baseline's full-set rows carry task ""; on a panel (or codec_*) it has real task rows
  const t = isFlatBaseline(model) && !panelOf(task) ? "" : task;
  const langs = set === ALL_SET ? langsForTask(task) : STATE.langs;
  const agg = set === ALL_SET
    ? STATE.snap.rows.find((r) => r.model === model && r.task === t && r.set === ALL_SET)
    : aggregateRows(task, langs).find((r) => r.model === model);
  $("#dd-filter").placeholder = "filter language (code or name)…";
  const parts = STATE.snap.rows
    .filter((r) => r.model === model && r.task === t && langs.includes(r.set))
    .map((r) => ({ row: r, v: m.get(r) }))
    .filter((p) => p.v != null && !isNaN(p.v))
    .sort((a, b) => (m.low ? b.v - a.v : a.v - b.v) || a.row.set.localeCompare(b.row.set));   // worst first

  const stats = [
    ["langs", parts.length],
    ["items", agg && agg.n != null ? agg.n : "—"],
    [m.label, agg ? (m.fmt(m.get(agg), agg) ?? "—") : "—"],
  ];
  const ci = agg && m.ci ? m.ci(agg) : null;
  if (ci) stats.push(["95% CI", fmtIv(ci, hwFor(m.key, agg))]);
  const box = $("#dd-stats");
  box.innerHTML = "";
  stats.forEach(([k, v]) => {
    const s = el("div", "s");
    s.innerHTML = `<b>${v == null ? "—" : v}</b><span>${k}</span>`;
    box.append(s);
  });

  DD_ROWS = [];
  if (!parts.length) {
    $("#dd-body").innerHTML = `<div class="empty-state">no per-language rows behind this estimate.</div>`;
    return;
  }
  // The bar grows with how bad the language is for this system: from its best language
  // (shortest) to its worst (longest), so the languages that drag the estimate stand out
  // (within this system's own spread, not a cross-system comparison). Bar and chip share
  // the colour: the best, middle or worst third of that spread.
  const best = parts[parts.length - 1], worst = parts[0];
  const span = worst.v - best.v;   // negative for a higher-is-better metric
  const note = el("p", "dd-note", `bar: how far each language sits from this system's best `
    + `(${best.row.set}, ${m.fmt(best.v, best.row)}) toward its worst (${worst.row.set}, ${m.fmt(worst.v, worst.row)}) on ${m.label}; `
    + "the longest bars are the languages that drag the estimate most");
  const counts = itemCounts(task);
  ddList(parts, ({ row, v }) => {
    const t = span ? (v - best.v) / span : 0;
    const cls = t > 2 / 3 ? "bad" : t > 1 / 3 ? "warn" : "good";
    const wrap = el("div", "utt");
    const line = el("div", "utt-row dd-agg");
    const id = el("div", "utt-id");
    const nm = langName(row.set);
    id.append(el("span", "", nm !== row.set ? `${row.set} · ${nm}` : row.set));
    const miss = missingItems(row, task, counts);
    id.append(el("span", "txt", `${row.n} items` + (miss ? ` · ${miss.missing} missing` : "") +
      (row.panel && row.panel.coverage < 0.999
        ? ` · covers ${Math.round(row.panel.coverage * 100)}% of the panel weight` : "")));
    line.append(id);
    const g = el("div", "gauge dd-gauge");
    const bar = el("i", cls);
    bar.style.width = `${Math.max(3, t * 100)}%`;
    g.append(bar);
    g.title = `${row.set}: ${Math.round(t * 100)}% of the way from this system's best language `
      + `(${best.row.set}) to its worst (${worst.row.set}) on ${m.label}`;
    line.append(g);
    const vs = m.fmt(v, row) ?? "—";
    line.append(chip(m.label, vs, cls));
    line.append(el("span", "caret", "▸"));
    ddRowAction(line, () => openDrawer(model, task, row.set));
    line.setAttribute("aria-label", `${row.set}: ${m.label} ${vs} — open its utterances`);
    wrap.append(line);
    return wrap;
  }, { search: ({ row }) => `${row.set} ${langName(row.set)}`.toLowerCase(), noun: "languages", lead: [note] });
}

// ✕, the scrim, Esc at the top level: close every level, stepping back over the drawer's
// own history entries so Back afterwards leaves the page as it was before the drawer.
function closeDrawer() {
  const n = (history.state && history.state.dd) || 0;
  hideDrawer();
  if (n > 0) { DD_CLOSING = true; history.go(-n); }
  else syncUrl();
}

// Weighted when the rows carry panel weights (`w`), plain otherwise — so the drawer
// summary reproduces the board cell instead of quietly disagreeing with it.
function mean(rows, f) {
  let sy = 0, sw = 0;
  rows.forEach((r) => {
    const v = f(r);
    if (v == null || isNaN(v)) return;
    const w = r.w == null ? 1 : r.w;
    sy += w * v; sw += w;
  });
  return sw ? sy / sw : null;
}

// the board row of the drawer level shown (a language cell), or null
function ddCellRow() {
  const top = DD_STACK[DD_STACK.length - 1];
  if (!top || isAggSet(top.lang)) return null;
  return STATE.snap.rows.find((r) => r.model === top.model && r.set === top.lang
    && (r.task === top.task || isBaselineFor(r, top.task))) || null;
}

function renderStats(rows) {
  if (DD_SET) return renderSetStats(rows, DD_SET);
  const weighted = rows.some((r) => r.w != null);
  // The headline is the board cell the user clicked (the published value, at the board's
  // decimals), so the two never disagree; the mean of the per-utterance rows is in the
  // hover, and shown beside it only when it prints differently at its own decimals. The
  // per-utt .wer is a raw 0..1+ fraction (runaway ASR loops exceed 1.0), clipped at 1.0
  // like the board's WER_CLIP (utils/per_uid.py); the chips below keep the raw values.
  const cell = ddCellRow();
  const stat = (label, key, f, tip = null) => {
    const u = mean(rows, f), m = METRIC[key], b = cell ? m.get(cell) : null;
    const us = ddMeanFmt(rows, f);
    if (b == null || isNaN(b)) return [[label, us, tip]];
    const bs = m.fmt(b, cell), ci = m.ci ? m.ci(cell) : null;
    const um = u == null ? "" : `mean of the ${rows.length.toLocaleString()} per-utterance rows below: ${us}`;
    const board = `the board's value: ${bs}` + (ci ? ` (95% CI ${fmtIv(ci, hwFor(key, cell))})` : "");
    const out = [[label, bs, [tip, board, um].filter(Boolean).join("\n")]];
    if (u != null && us !== bs) out.push([`${label} · utts`, us, `${um} (${board})`]);
    return out;
  };
  const stats = [
    ["utts", rows.length],
    ...stat(weighted ? `${ddER()}·w` : ddER(), "wer", ddWerPct, ddCerNote()),
    ...(DD_MOS ? stat(weighted ? "MOS·w" : "MOS", "sota_mos", (r) => r.sota_mos) : []),
    ...stat(weighted ? "SPK·w" : "SPK", "spk", (r) => r.spk),
  ];
  // in-the-wild: similarity to a held-out real recording of the same speaker
  if (rows.some((r) => r.spk_xutt != null))
    stats.push(...stat(weighted ? "SPK·ho·w" : "SPK·ho", "spk_xutt", (r) => r.spk_xutt));
  ddStatsBox(stats);
}

// the drawer's per-utterance clipped WER in %
const ddWerPct = (r) => (r.wer == null ? null : Math.min(r.wer, 1) * 100);
// The mean of f over the drawer's rows (weighted by panel `w` where present), at the
// decimals of its 95% interval from the rows' own spread; a share of verdicts, at the
// decimals of its binomial interval.
const ddMeanFmt = (rows, f) => fmtCI(mean(rows, f), valuesHw(rows.map(f)));
const ddPct = (xs) => (xs.length ? fmtCI(100 * xs.filter(Boolean).length / xs.length,
  binomHw(100 * xs.filter(Boolean).length / xs.length, xs.length)) + "%" : null);
// WER / MOS / SPK means of a family set's rows, when some row carries them
function ddScoreStats(rows, stats) {
  const has = (f) => rows.some((r) => r[f] != null);
  if (has("wer")) stats.push([ddER(), ddMeanFmt(rows, ddWerPct)]);
  if (has("sota_mos")) stats.push(["MOS", ddMeanFmt(rows, (r) => r.sota_mos)]);
  if (has("spk")) stats.push(["SPK", ddMeanFmt(rows, (r) => r.spk)]);
  if (has("spk_xutt")) stats.push(["SPK·ho", ddMeanFmt(rows, (r) => r.spk_xutt)]);
}

// the drawer's summary strip: [label, value, hover note]
function ddStatsBox(stats) {
  const box = $("#dd-stats");
  box.innerHTML = "";
  stats.forEach(([k, v, tip]) => {
    const s = el("div", "s");
    s.append(el("b", null, v == null ? "—" : String(v)), el("span", null, k));
    if (tip) s.title = tip;
    box.append(s);
  });
}

// A family set's summary: its items, the grade over the graded ones, then WER / MOS /
// SPK only when some row carries them (a family scored without them shows none).
function renderSetStats(rows, d) {
  if (DD_PAIRS) return renderPairStats(DD_PAIRS, d);
  const its = rows.map((r) => r.item).filter(Boolean);
  const stats = [["items", rows.length.toLocaleString()]];
  const pct = ddPct;
  if (d.kind === "pass") {
    const graded = its.filter((it) => it.ok != null);
    const units = its.filter((it) => Array.isArray(it.units));
    if (units.length) {
      // a family grading several units per item (norm: spans) rates units, as its chart
      const us = units.flatMap((it) => it.units).filter((v) => v != null);
      stats.push([`${d.grade} · per unit`, pct(us),
        `pass rate over the ${us.length.toLocaleString()} graded units (an item passes only when every unit does)`]);
      stats.push(["items all right", pct(graded.map((it) => it.ok)), "items whose every graded unit is right"]);
    } else {
      // pass@1 as the families view reads it: the pass rate over every graded draw verdict
      const verdicts = its.flatMap((it) => it.draws || [it.ok]).filter((v) => v != null);
      const k = its.reduce((a, it) => Math.max(a, it.draws ? it.draws.length : 1), 1);
      stats.push([`${d.grade} · pass@1`, pct(verdicts),
        k > 1 ? `pass rate over the graded verdicts of the ${k} draws on disk` : "pass rate over the graded items"]);
    }
    stats.push(["graded", graded.length.toLocaleString(),
      `items the scorer could grade (${(rows.length - graded.length).toLocaleString()} not graded)`]);
  } else {
    const vals = its.map((it) => it.value).filter(ddNum);
    stats.push([d.grade + (d.unit && d.unit !== "%" ? ` (${d.unit})` : ""),
      vals.length ? ddVal(vals.reduce((a, b) => a + +b, 0) / vals.length, d, valuesHw(vals)) : null,
      `mean over the ${vals.length.toLocaleString()} graded items — ${d.higher ? "higher" : "lower"} is better`]);
    stats.push(["graded", vals.length.toLocaleString(), "items the scorer could grade"]);
  }
  ddScoreStats(rows, stats);
  ddStatsBox(stats);
}

const ddNum = (v) => v != null && v !== "" && !isNaN(v);
// a value-kind grade for its unit: one item's value in the unit's format; a mean over
// items (`hw` given) at the decimals of its interval
function ddVal(v, d, hw) {
  if (!ddNum(v)) return null;
  const pct = d.unit === "%";
  const dp = pct ? 1 : d.unit === "0–5" || d.unit === "1–5" || Math.abs(v) < 10 ? 2 : 1;
  return fmtCI(v, hw, dp) + (pct ? "%" : "");
}

// the meta line of a family set: its title (and set, when the family has several) · the
// language · the descriptor's note
function ddSetMeta(d, lang) {
  const m = $("#dd-meta");
  m.innerHTML = "";
  m.append(el("b", null, d.title));
  if (d.set !== `${d.family}_clean`) m.append(" · ", el("b", null, d.set));
  m.append(" · ", el("b", null, lang));
  if (d.note) m.append(" · ", d.note);
}

// The drawer's seg: a family set's pass kind filters by verdict, its value kind orders the
// items; a core-set cell (`d` null, its `rows` given) orders its utterances, item order or
// worst first. No rows: hidden (while loading, an aggregate's breakdown).
function ddSeg(d, rows) {
  const seg = $("#dd-seg");
  seg.innerHTML = "";
  seg.hidden = !d && !rows;
  // the tools take their own row under the title while the seg shows (app.css .drawer.set)
  $("#drawer").classList.toggle("set", !seg.hidden);
  if (seg.hidden) return;
  const its = rows.map((r) => r.item || {});
  const pr = DD_PAIRS;
  const opts = pr
    ? [["all", `all ${pr.length.toLocaleString()}`],
       ["fails", `fails ${pr.filter((p) => p.ok === 0).length.toLocaleString()}`],
       ["passes", `passes ${pr.filter((p) => p.ok === 1).length.toLocaleString()}`]]
    : d && d.kind === "pass"
    ? [["all", `all ${rows.length.toLocaleString()}`],
       ["fails", `fails ${its.filter(ddFailed).length.toLocaleString()}`],
       ["passes", `passes ${its.filter((it) => !ddFailed(it) && it.ok != null && it.ok).length.toLocaleString()}`]]
    : [["items", "item order"], ["worst", "worst first"]];
  opts.forEach(([k, lab]) => {
    const b = el("button", k === DD_MODE ? "on" : "", lab);
    b.type = "button";
    b.onclick = () => {
      if (DD_MODE === k) return;
      DD_MODE = k;
      $$("button", seg).forEach((x) => x.classList.toggle("on", x === b));
      if (d && d.kind === "pass") filterUtt($("#dd-filter").value.toLowerCase());
      else { resetAudio(); renderUtt(DD_ROWS); }
    };
    seg.append(b);
  });
}

function werClass(v) {
  if (v == null) return "";
  if (v <= 5) return "good";
  if (v <= 15) return "warn";
  return "bad";
}

// Per-clip MOS is coloured against the real recordings of the same cell (the GT
// baseline's MOS on the cell's language, else its macro): in-the-wild prompts are noisy
// (GT MOS ≈ 2.7 on YODAS3), so absolute thresholds would paint every clip red. Without a
// reference, fixed bands.
let MOS_REF = null, MOS_REF_HW = null;
function mosRefRow(task, lang) {
  const gt = (set) => STATE.snap.rows.find((r) => /^gt_/.test(r.model) && r.set === set
    && (isBaselineFor(r, task) || r.task === task) && r.sota_mos != null);
  return gt(lang) || gt(ALL_SET) || null;
}
function mosClass(v, ref) {
  if (v == null) return "";
  if (ref != null) return v >= ref - 0.1 ? "good" : v >= ref - 0.4 ? "warn" : "bad";
  return v >= 3.5 ? "good" : v >= 2.8 ? "warn" : "bad";
}
function spkClass(v) { if (v == null) return ""; if (v >= 75) return "good"; if (v >= 60) return "warn"; return "bad"; }

// Character-scored languages (utils/text_norm.CHAR_LANGS: no spaces between words) carry
// a CER in their per-utterance `.wer`; the drawer names it so and diffs characters.
let DD_CHAR = false;
function ddCharLang(lang) {
  const cl = (STATE.snap && STATE.snap.charLangs) || [];
  return lang != null && (cl.includes(lang) || cl.includes(String(lang).split("_")[0]));
}
// The OmniVoice FLEURS-102 protocol's sets (fleurs102.html): scored by CER in every language (their
// `.wer` carries a CER whatever the language, while the diff stays in words where the language has
// them, DD_CHAR) and without SOTA-MOS. DD_CER: the open leaf's error rate is a CER; DD_MOS: the
// drawer shows MOS.
const FLEURS_SETS = new Set(["fleurs_multilingual_102", "fleurs_r_matched"]);
let DD_CER = false, DD_MOS = true;
const ddER = () => (DD_CER ? "CER" : "WER");
const ddCerNote = () => (DD_CHAR ? "character error rate: this language is scored on characters"
  : DD_CER ? "character error rate: this set is scored on characters" : null);
// the per-utterance error-rate chip (`wer` a 0..1+ fraction)
function ddErChip(wer) {
  const v = wer == null ? null : wer * 100;
  const c = chip(ddER(), v == null ? "—" : v.toFixed(1), werClass(v));
  if (DD_CER) c.title = ddCerNote();
  return c;
}

function renderUtt(rows) {
  if (DD_SET) return renderSetUtt(rows, DD_SET);
  const ho = rows.some((r) => r.spk_xutt != null);
  // In-The-Wild rows carry the YODAS3 video they were cut from: the filter finds it too
  const src = rows.some((r) => r.source);
  $("#dd-filter").placeholder = src ? "filter uid / source video / text…" : "filter uid / text…";
  // the seg's order: as generated, or the worst (highest raw WER) first
  const list = DD_MODE === "worst" ? rows.slice().sort((a, b) => (b.wer ?? -1) - (a.wer ?? -1)) : rows;
  ddList(list, (r) => ddUttNode(r, ho),
    { search: (r) => `${r.uid} ${r.source || ""} ${r.target_text || r.ref_text || ""}`.toLowerCase() });
}

function ddUttNode(r, ho) {
  const wrap = el("div", "utt");
  const row = el("div", "utt-row");
  const id = el("div", "utt-id");
  const uid = el("span", "", r.uid);
  if (r.source) {
    const s = el("span", "src", r.source.length > 12 ? r.source.slice(0, 12) + "…" : r.source);
    s.title = r.source_note || r.source;
    uid.append(s);
  }
  id.append(uid);
  id.append(el("span", "txt", r.target_text || r.ref_text || ""));
  row.append(id);

  row.append(ddErChip(r.wer));
  if (DD_MOS) {
    const mos = chip("MOS", fmt2(r.sota_mos) || "—", mosClass(r.sota_mos, MOS_REF));
    if (MOS_REF != null) mos.title = `real recordings of this cell: MOS ${fmtCI(MOS_REF, MOS_REF_HW)}`;
    row.append(mos);
  }
  row.append(chip("SPK", fmt1(r.spk) || "—", spkClass(r.spk)));
  if (ho) {
    const c = chip("HO", fmt1(r.spk_xutt) || "—", spkClass(r.spk_xutt));
    c.title = "speaker similarity to a held-out real recording of the same speaker";
    row.append(c);
  }
  row.append(el("span", "caret", "▸"));

  const detail = el("div", "utt-detail");
  ddExpander(row, wrap, () => buildDetail(detail, r));

  wrap.append(row, detail);
  return wrap;
}

// A clickable drawer row: focusable, and Enter / Space do what a click does.
function ddRowAction(row, fn) {
  row.tabIndex = 0;
  row.setAttribute("role", "button");
  row.onclick = fn;
  row.onkeydown = (e) => {
    if (e.target !== row || (e.key !== "Enter" && e.key !== " ")) return;
    e.preventDefault();
    fn();
  };
}
// A row that opens its detail below: builds it on the first open, tracks aria-expanded.
function ddExpander(row, wrap, build) {
  let built = false;
  row.setAttribute("aria-expanded", "false");
  ddRowAction(row, () => {
    const open = wrap.classList.toggle("open");
    row.setAttribute("aria-expanded", String(open));
    if (open && !built) { build(); built = true; }
  });
}

function chip(lab, val, cls) {
  const c = el("div", "chip " + cls);
  c.append(el("span", "lab", lab));
  c.append(document.createTextNode(val));
  return c;
}

function buildDetail(detail, r) {
  if (DD_SET && r.item) buildVerdict(detail, r.item, DD_SET);
  if (DD_SET && DD_SET.family === "duet" && r.item && Array.isArray(r.item.turns)) {
    buildDuetDetail(detail, r);
    return;
  }
  // WER diff
  if (r.ref_text != null && r.hyp_text != null) {
    const d = el("div", "txt-block");
    d.append(el("div", "lab", `asr diff · ref → hyp · ${DD_CHAR ? "as scored, in characters"
      : DD_CER ? "scored on characters, shown in words" : "as scored, in words"}`));
    d.append(renderDiff(r.ref_text, r.hyp_text, DD_CHAR, r.ref_tok, r.hyp_tok));
    detail.append(d);
  } else if (r.target_text) {
    const d = el("div", "txt-block");
    d.append(el("div", "lab", "target text"));
    const p = el("p");
    p.append(ddItemText(r.target_text, r.item && r.item.focus, null));
    d.append(p);
    detail.append(d);
  }

  // prompt text
  if (r.prompt_text) {
    const p = el("div", "txt-block");
    p.append(el("div", "lab", "prompt transcript (reference voice)"));
    p.append(el("p", "", r.prompt_text));
    detail.append(p);
  }
  // In-The-Wild: where the item was cut from
  if (r.source_note) {
    const p = el("div", "txt-block");
    p.append(el("div", "lab", "source (prompt and target are two segments of one video)"));
    p.append(el("p", "", r.source_note));
    detail.append(p);
  }

  const extras = [];
  // panel weight: this item's share of its language's estimate (weights sum to 1
  // within a language, so 1/k is "average pull")
  if (r.w != null) extras.push(`<span class="emo-tag">panel w: ${(+r.w).toFixed(4)}</span>`);
  if (r.pause_alpha != null) extras.push(`<span class="emo-tag">pause α: ${(+r.pause_alpha).toFixed(3)}</span>`);
  if (r.ins != null) extras.push(`<span class="emo-tag">ins ${(r.ins * 100).toFixed(1)} · del ${(r.del * 100).toFixed(1)} · sub ${(r.sub * 100).toFixed(1)} % of the reference ${DD_CER ? "characters" : "words"}</span>`);
  if (extras.length) {
    const e = el("div", "txt-block");
    e.innerHTML = `<div class="lab">measures</div><div style="display:flex;gap:8px;flex-wrap:wrap">${extras.join("")}</div>`;
    detail.append(e);
  }

  // players
  const players = el("div", "players");
  if (r.gen_url) players.append(makePlayer(r.gen_url, "gen", "◣ generated"));
  if (r.prompt_url) players.append(makePlayer(r.prompt_url, "prompt", "◢ reference prompt"));
  if (r.target_url) players.append(makePlayer(r.target_url, "target", "◆ held-out recording (real)"));
  detail.append(players);
}

// Two-speaker dialogue detail: full generated player (with click-to-seek per turn),
// turn-by-turn script + speaker attribution + cosines, both reference voice players
// side-by-side, and a collapsible ASR diff below.
function buildDuetDetail(detail, r) {
  const it = r.item;
  let genPlayer = null;
  if (r.gen_url) {
    const gwrap = el("div", "duet-gen");
    genPlayer = makePlayer(r.gen_url, "gen", "◣ generated dialogue");
    gwrap.append(genPlayer);
    detail.append(gwrap);
  }

  // turn-by-turn dialogue table
  const tb = el("div", "txt-block");
  tb.append(el("div", "lab", `dialogue turns (${it.turns.length}) · click a timestamp to play that turn`));
  const tbl = el("table", "duet-turns");
  const thead = el("thead");
  const htr = el("tr");
  ["#", "spk", "turn text", "heard", "cos S1 / S2", "span"].forEach((h) => htr.append(el("th", null, h)));
  thead.append(htr);
  tbl.append(thead);
  const tbody = el("tbody");
  it.turns.forEach((t) => {
    const tr = el("tr", t.ok === 0 ? "duet-bad" : "");
    tr.append(el("td", "duet-idx", String(t.idx)));
    const spkTd = el("td");
    spkTd.append(el("span", `duet-spk s${t.speaker}`, `S${t.speaker}`));
    tr.append(spkTd);
    tr.append(el("td", "duet-txt", t.text || "—"));
    const hd = el("td", "duet-hd");
    if (t.heard != null) {
      hd.append(el("span", `duet-v ${t.ok ? "ok" : "bad"}`, `${t.ok ? "✓" : "✕"} S${t.heard}`));
    } else {
      hd.append(el("span", "duet-v na", "·"));
    }
    tr.append(hd);
    const cosTxt = Array.isArray(t.cos) && t.cos.length >= 2
      ? `${(+t.cos[0]).toFixed(2)} / ${(+t.cos[1]).toFixed(2)}` : "—";
    tr.append(el("td", "duet-cos", cosTxt));
    const spTd = el("td", "duet-span");
    if (Array.isArray(t.span) && t.span.length >= 2 && genPlayer && genPlayer._playSpan) {
      const btn = el("button", "duet-play", `▶ ${(+t.span[0]).toFixed(1)}–${(+t.span[1]).toFixed(1)}s`);
      btn.type = "button";
      btn.title = `Play turn ${t.idx} (${(+t.span[0]).toFixed(2)}s – ${(+t.span[1]).toFixed(2)}s)`;
      btn.onclick = () => genPlayer._playSpan(+t.span[0], +t.span[1]);
      spTd.append(btn);
    } else if (Array.isArray(t.span) && t.span.length >= 2) {
      spTd.textContent = `${(+t.span[0]).toFixed(1)}–${(+t.span[1]).toFixed(1)}s`;
    } else {
      spTd.textContent = "—";
    }
    tr.append(spTd);
    tbody.append(tr);
  });
  tbl.append(tbody);
  tb.append(tbl);
  detail.append(tb);

  // both reference voices side-by-side
  const voices = (it.voices || []).filter((v) => v.url || v.text);
  if (voices.length) {
    const vb = el("div", "txt-block");
    vb.append(el("div", "lab", "reference voices (speaker 1 & speaker 2)"));
    const grid = el("div", "duet-voices");
    voices.forEach((v) => {
      const card = el("div", `duet-voice s${v.speaker}`);
      if (v.url) {
        const kind = v.speaker === 2 ? "spk2" : "spk1";
        card.append(makePlayer(v.url, kind, `◢ speaker ${v.speaker}${v.id ? ` · ${v.id}` : ""}`));
      }
      if (v.text) card.append(el("p", "duet-vtxt", v.text));
      grid.append(card);
    });
    vb.append(grid);
    detail.append(vb);
  }

  // collapsible ASR diff + measures so WER / intactness failures remain inspectable
  if (r.ref_text != null && r.hyp_text != null) {
    const det = el("details", "duet-diff");
    const sum = el("summary", null, `asr diff · WER ${r.wer != null ? (Math.min(r.wer, 1) * 100).toFixed(1) + "%" : "—"}`);
    det.append(sum);
    det.append(renderDiff(r.ref_text, r.hyp_text, DD_CHAR, r.ref_tok, r.hyp_tok));
    if (r.ins != null) {
      const m = el("div", "duet-measures");
      m.innerHTML = `<span class="emo-tag">ins ${(r.ins * 100).toFixed(1)} · del ${(r.del * 100).toFixed(1)} · sub ${(r.sub * 100).toFixed(1)} %</span>`;
      det.append(m);
    }
    detail.append(det);
  }
}

// ---- the drawer list ----------------------------------------------------------
// Entries are data (utterance rows, pairs, an aggregate's languages): the text filter and
// the verdict seg select on the entries, never on rendered nodes. Only the first DD_PAGE
// matches are rendered, the next page whenever the list's end nears the drawer's bottom.
// A node is built once per entry and kept, so an open item (and its players) survives a
// filter change.
const DD_PAGE = 100;
let DD_LIST = null;

// `make(entry)` → its node; `search(entry)` → its lowercase filter text; `ok(entry)` →
// "0" fail / "1" pass / "" not graded (pass-graded sets); `noun`: what an entry is, for
// the empty line; `lead`: nodes kept above the list (a note).
function ddList(items, make, { search, ok = null, noun = "utterances", lead = [] }) {
  if (DD_LIST) DD_LIST.io.disconnect();
  const body = $("#dd-body");
  const box = el("div", "dd-list");
  body.replaceChildren(...lead, box);
  const L = { items, make, ok, noun, box, keys: items.map(search), nodes: new Map(),
    shown: [], n: 0, sentinel: el("div", "dd-more") };
  L.io = new IntersectionObserver((es) => { if (DD_LIST === L && es.some((e) => e.isIntersecting)) ddMore(); },
    { root: body, rootMargin: "0px 0px 800px 0px" });
  // keyboard: focus reaching the last rendered rows loads the next page at once, so Tab
  // walks on instead of wrapping to the drawer's first control before a scroll frame
  box.addEventListener("focusin", (e) => {
    if (DD_LIST !== L || L.n >= L.shown.length) return;
    const w = e.target.closest(".utt");
    for (let k = L.n - 1; k >= Math.max(0, L.n - 5); k--)
      if (L.nodes.get(L.shown[k]) === w) { ddMore(); return; }
  });
  DD_LIST = L;
  filterUtt($("#dd-filter").value.toLowerCase());
}

// render the next page of matches, then re-arm the sentinel (observing again reports its
// current state, so a page that still ends inside the margin loads the next one)
function ddMore() {
  const L = DD_LIST;
  const end = Math.min(L.shown.length, L.n + DD_PAGE);
  const frag = document.createDocumentFragment();
  for (; L.n < end; L.n++) {
    const i = L.shown[L.n];
    let node = L.nodes.get(i);
    if (!node) { node = L.make(L.items[i]); L.nodes.set(i, node); }
    frag.append(node);
  }
  L.box.insertBefore(frag, L.sentinel);
  L.io.unobserve(L.sentinel);
  if (L.n < L.shown.length) L.io.observe(L.sentinel);
  else L.sentinel.remove();
}

// the text filter (lowercase `q`) and, on a pass-graded family set, the verdict seg
function filterUtt(q) {
  const L = DD_LIST;
  if (!L || !L.box.isConnected) return;   // the list belongs to a drawer since replaced
  const mode = DD_SET && DD_SET.kind === "pass" && L.ok ? DD_MODE : "all";
  const want = mode === "fails" ? "0" : "1";
  L.shown = [];
  L.keys.forEach((k, i) => {
    if ((!q || k.includes(q)) && (mode === "all" || L.ok(L.items[i]) === want)) L.shown.push(i);
  });
  L.n = 0;
  L.box.parentNode.scrollTop = 0;
  if (!L.shown.length) {
    const what = mode === "fails" ? "fails" : mode === "passes" ? "passes" : L.noun;
    const raw = $("#dd-filter").value;
    L.box.replaceChildren(el("div", "dd-none", q ? `no ${what} match “${raw}”` : `no ${what}`));
    return;
  }
  L.box.replaceChildren(L.sentinel);
  ddMore();
}

// ---- family-set rows (scripts/results_doc/set_items) --------------------------
// The grade chip's colour: pass kind ✓ green / ✕ red / · not graded; value kind an
// error-rate % in the WER bands, any other unit against this leaf's own items (best /
// middle / worst third in the grade's direction).
function ddGrader(rows, d) {
  if (d.kind === "pass")
    return { cls: (it) => (it.ok == null ? "" : it.ok ? "good" : "bad"), note: "" };
  if (d.unit === "%" && !d.higher)
    return { cls: (it) => (ddNum(it.value) ? werClass(+it.value) : ""), note: "colour: ≤ 5% green, ≤ 15% amber, else red" };
  const s = rows.map((r) => r.item && r.item.value).filter(ddNum).map(Number).sort((a, b) => a - b);
  const lo = s.length ? quantile(s, 1 / 3) : 0, hi = s.length ? quantile(s, 2 / 3) : 0;
  return {
    cls: (it) => {
      if (!ddNum(it.value)) return "";
      const v = +it.value;
      return d.higher ? (v >= hi ? "good" : v <= lo ? "bad" : "warn") : (v <= lo ? "good" : v >= hi ? "bad" : "warn");
    },
    note: "colour: the best, middle or worst third of this system's items",
  };
}

// an item that counts as wrong: graded 0, or a generation that failed (the failure rule)
const ddFailed = (it) => !!it.failed || (it.ok != null && !it.ok);

// `text` with the graded span `focus` ([start, end) in code points) in bold; in a row
// (cls "txt") a focus deep into a long text is shown from a little before it
// `lead`: how many characters before the focus a row keeps (pair rows share the line with
// the member label, so they keep fewer)
function ddItemText(text, focus, cls, lead = 24) {
  const s = el("span", cls);
  if (!text) return s;
  if (cls) s.title = text;
  if (!Array.isArray(focus) || !(focus[1] > focus[0])) { s.textContent = text; return s; }
  const cp = Array.from(text), a = focus[0], b = Math.min(focus[1], cp.length);
  let from = 0;
  if (cls && a > lead + 16) {
    from = cp.lastIndexOf(" ", a - lead);
    from = from < 0 ? a - lead : from + 1;
  }
  s.append((from ? "…" : "") + cp.slice(from, a).join(""), el("b", "focus", cp.slice(a, b).join("")),
    cp.slice(b).join(""));
  return s;
}

// a pass-graded item's verdict in every draw on disk, draw 1 first
function ddDraws(it) {
  const s = el("span", "dd-draws");
  if (!it.draws) return s;
  const word = (v) => (v == null ? "not graded" : v ? "pass" : "fail");
  it.draws.forEach((v) => s.append(el("i", v == null ? "" : v ? "ok" : "bad", v == null ? "·" : v ? "✓" : "✕")));
  s.title = `verdict in each draw on disk, draw 1 first: ${it.draws.map(word).join(", ")}`;
  return s;
}

function renderSetUtt(rows, d) {
  DD_CLASS = ddGrader(rows, d);
  if (DD_PAIRS) return renderPairUtt(DD_PAIRS, d);
  const has = (f) => rows.some((r) => r[f] != null);
  const cols = { wer: has("wer"), mos: has("sota_mos"), spk: has("spk"), ho: has("spk_xutt") };
  const draws = rows.some((r) => r.item && r.item.draws);
  let order = rows;
  if (d.kind === "value" && DD_MODE === "worst") {
    const v = (r) => (r.item && ddNum(r.item.value) ? +r.item.value : null);
    order = rows.slice().sort((a, b) => {
      const x = v(a), y = v(b);
      if (x == null || y == null) return (x == null) - (y == null);
      return d.higher ? x - y : y - x;
    });
  }
  ddList(order, (r) => ddSetNode(r, d, cols, draws), {
    search: (r) => {
      const it = r.item || {};
      return [r.uid, r.target_text || r.ref_text || "", it.expect, it.heard, it.failed, ...(it.tags || [])]
        .filter((x) => x != null).join(" ").toLowerCase();
    },
    ok: (r) => { const it = r.item || {}; return ddFailed(it) ? "0" : it.ok == null ? "" : "1"; },
    noun: "items",
  });
}

function ddSetNode(r, d, cols, draws) {
  const it = r.item || {};
  const text = r.target_text || r.ref_text || "";
  const wrap = el("div", "utt");

  const row = el("div", "utt-row");
  const id = el("div", "utt-id");
  const head = el("span", "", r.uid);
  // a failed generation (missing, runaway, …) is graded as the failure value
  if (it.failed) head.append(" ", el("span", "pill dd-failed", `failed: ${it.failed}`));
  id.append(head);
  id.append(ddItemText(text, r.target_text ? it.focus : null, "txt"));
  row.append(id);

  let g;
  if (d.kind === "pass") {
    const us = Array.isArray(it.units) ? it.units.filter((v) => v != null) : null;
    const mk = it.ok == null ? "·" : it.ok ? "✓" : "✕";
    g = chip(d.grade, us && us.length > 1 ? `${mk} ${us.filter(Boolean).length}/${us.length}` : mk, DD_CLASS.cls(it));
    g.title = `${d.grade}: ` + (it.ok == null ? "not graded (the scorer could not grade this item)" : it.ok ? "pass" : "fail")
      + (us && us.length > 1 ? ` — ${us.filter(Boolean).length} of its ${us.length} graded units right` : "");
  } else {
    g = chip(d.grade, ddVal(it.value, d) || "—", DD_CLASS.cls(it));
    g.title = `${d.grade}${d.unit ? ` (${d.unit})` : ""} — ${d.higher ? "higher" : "lower"} is better; ${DD_CLASS.note}`;
  }
  g.classList.add("grade");
  row.append(g);
  if (draws) row.append(ddDraws(it));
  if (cols.wer) row.append(ddErChip(r.wer));
  if (cols.mos) row.append(chip("MOS", fmt2(r.sota_mos) || "—", mosClass(r.sota_mos, MOS_REF)));
  if (cols.spk) row.append(chip("SPK", fmt1(r.spk) || "—", spkClass(r.spk)));
  if (cols.ho) row.append(chip("HO", fmt1(r.spk_xutt) || "—", spkClass(r.spk_xutt)));
  row.append(el("span", "caret", "▸"));

  const detail = el("div", "utt-detail");
  ddExpander(row, wrap, () => buildDetail(detail, r));
  wrap.append(row, detail);
  return wrap;
}

// "<expect label> → <heard label>": what the item asked for, what the scorer heard
// (coloured by the verdict), the scorer's evidence and the item's tags; an item with
// neither (a WER family) keeps only the evidence and tags, under "scorer"
function buildVerdict(detail, it, d) {
  const b = el("div", "txt-block verdict");
  const pair = it.expect != null || it.heard != null;
  b.append(el("div", "lab", pair ? `${d.expect || "expected"} → ${d.heard || "heard"}` : "scorer"));
  if (pair) {
    const p = el("p", "vd");
    p.append(el("span", "vd-x", it.expect != null ? String(it.expect) : "—"), el("span", "vd-arrow", "→"),
      el("span", "vd-h " + (DD_CLASS ? DD_CLASS.cls(it) : ""), it.heard != null ? String(it.heard) : "—"));
    b.append(p);
  }
  if (it.failed)
    b.append(el("p", "vd-fail", `generation failed: ${it.failed} — graded as the failure value (wrong, or WER_CLIP 100)`));
  if (it.evidence != null && it.evidence !== "") b.append(el("p", "vd-ev", String(it.evidence)));
  if (it.tags && it.tags.length) {
    const t = el("div", "vd-tags");
    it.tags.forEach((x) => t.append(el("span", "pill", String(x))));
    b.append(t);
  }
  detail.append(b);
}

// ---- pairwise family sets (descriptor `pairs`) ---------------------------------
// One pair = the leaf rows sharing `item.pair` (a stylechan item is its own pair, its
// `item.partner` — the same system's neutral take, outside the leaf — the second member).
// A pair's verdict per draw follows the report's rule: right when every graded member is
// right; a draw with an ungraded member (or a pair missing a member) is not graded, and
// a pair with an ungraded draw is left out of the pair grade.
function ddPairs(rows) {
  const by = new Map();
  rows.forEach((r) => {
    const it = r.item || {};
    const key = it.pair != null ? String(it.pair) : r.uid;
    if (!by.has(key)) by.set(key, []);
    by.get(key).push(r);
  });
  const nat = (a, b) => a.uid.localeCompare(b.uid, undefined, { numeric: true });
  const pairs = [];
  by.forEach((rs, id) => {
    rs.sort(nat);
    const members = rs.map((r) => ({
      label: (r.item && r.item.member) || r.uid, uid: r.uid, text: r.target_text || r.ref_text || "",
      focus: r.target_text && r.item ? r.item.focus : null, item: r.item || {}, row: r,
      measures: (r.item && r.item.measures) || {}, gen: r.gen_url, prompt: r.prompt_url,
    }));
    const p0 = rs[0];
    const partner = p0.item && p0.item.partner;
    if (partner) members.push({
      label: partner.member || "partner", uid: null, text: members[0].text, focus: members[0].focus,
      item: null, row: null, measures: partner.measures || {}, gen: p0.partner_url, prompt: p0.partner_prompt_url,
    });
    // graded members: those in the leaf (a partner's verdict is the leaf item's own)
    const graded = members.filter((m) => m.item);
    const whole = members.length >= 2;
    const dr = (it) => (it.draws ? it.draws : [ddFailed(it) ? 0 : it.ok]);
    const k = graded.reduce((a, m) => Math.max(a, dr(m.item).length), 1);
    const draws = [];
    for (let i = 0; i < k; i++) {
      const vs = graded.map((m) => dr(m.item)[i]);
      draws.push(!whole || vs.some((v) => v == null) ? null : vs.every(Boolean) ? 1 : 0);
    }
    const ok = graded.some((m) => m.item.failed) ? 0 : draws[0];
    pairs.push({ id, members, draws, ok: ok == null ? null : ok ? 1 : 0 });
  });
  return pairs;
}

function renderPairStats(pairs, d) {
  const pct = ddPct;
  const graded = pairs.filter((p) => p.draws.every((v) => v != null));
  const verdicts = graded.flatMap((p) => p.draws);
  const k = pairs.reduce((a, p) => Math.max(a, p.draws.length), 1);
  const stats = [["pairs", pairs.length.toLocaleString()],
    [`${d.pairs.grade} · pass@1`, pct(verdicts),
      `pass rate over pairs${k > 1 ? ` and the ${k} draws on disk` : ""}: a pair is right in a draw when every member is; `
      + "a pair with an ungraded member in any draw is left out"],
    ["pairs graded", graded.length.toLocaleString(), `${(pairs.length - graded.length).toLocaleString()} pairs left out`]];
  if (d.family === "homograph") {
    const its = pairs.flatMap((p) => p.members.filter((m) => m.item).map((m) => m.item));
    const vs = its.flatMap((it) => it.draws || [it.ok]).filter((v) => v != null);
    stats.push([`${d.grade} · per item`, pct(vs), `pass rate over the graded verdicts of the ${its.length.toLocaleString()} items`]);
  }
  const rows = pairs.flatMap((p) => p.members.filter((m) => m.row).map((m) => m.row));
  ddScoreStats(rows, stats);
  ddStatsBox(stats);
}

const ddMark = (v) => (v == null ? "·" : v ? "✓" : "✕");
const ddMarkCls = (v) => (v == null ? "" : v ? "good" : "bad");
const ddOwn = (it) => (ddFailed(it) ? 0 : it.ok);

function renderPairUtt(pairs, d) {
  const own = d.family === "homograph";   // members graded on their own
  const draws = pairs.some((p) => p.draws.length > 1);
  ddList(pairs, (p) => ddPairNode(p, d, own, draws), {
    search: (p) => [p.id, ...p.members.flatMap((m) => [m.uid, m.label, m.text,
      ...(m.item ? [m.item.expect, m.item.heard, m.item.failed, ...(m.item.tags || [])] : [])])]
      .filter((x) => x != null).join(" ").toLowerCase(),
    ok: (p) => (p.ok == null ? "" : String(p.ok)),
    noun: "pairs",
  });
}

function ddPairNode(p, d, own, draws) {
  const wrap = el("div", "utt pair");
  const row = el("div", "utt-row");
  const id = el("div", "utt-id");
  const head = el("span", "", p.id);
  const failed = p.members.find((m) => m.item && m.item.failed);
  if (failed) head.append(" ", el("span", "pill dd-failed", `failed: ${failed.item.failed}`));
  id.append(head);
  const sameText = p.members.length === 2 && p.members[0].text && p.members[0].text === p.members[1].text;
  if (sameText) {
    const m0 = p.members[0], it0 = m0.item || {};
    const ln1 = el("span", "txt pm");
    ln1.append(el("span", "pm-lab", m0.label));
    if (it0.heard) ln1.append(" · ", el("span", "pm-heard " + ddMarkCls(p.ok), String(it0.heard)));
    ln1.title = it0.expect || m0.label;
    id.append(ln1);
    const subTxt = (d.family === "instruct" && it0.expect) ? it0.expect : m0.text;
    const ln2 = el("span", "txt pm pm-sub", subTxt);
    ln2.title = m0.text;
    id.append(ln2);
  } else {
    p.members.forEach((m) => {
      const ln = el("span", "txt pm");
      if (own && m.item) ln.append(el("i", "pm-mk " + ddMarkCls(ddOwn(m.item)), ddMark(ddOwn(m.item))), " ");
      ln.append(el("span", "pm-lab", m.label), " — ", ddItemText(m.text, m.focus, "pm-t", 1));
      ln.title = `${m.label} — ${m.text}`;
      id.append(ln);
    });
  }
  row.append(id);
  const g = chip("pair", ddMark(p.ok), ddMarkCls(p.ok));
  g.classList.add("grade");
  g.title = `${d.pairs.grade}: ` + (p.ok == null ? "not graded (a member could not be graded)" : p.ok ? "every member right" : "a member is wrong");
  row.append(g);
  if (draws) row.append(ddDraws({ draws: p.draws }));
  row.append(el("span", "caret", "▸"));
  const detail = el("div", "utt-detail");
  ddExpander(row, wrap, () => buildPairDetail(detail, p, d));
  wrap.append(row, detail);
  return wrap;
}

function buildPairDetail(detail, p, d) {
  const ms = p.members;
  const its = ms.filter((m) => m.item).map((m) => m.item);
  const sameText = ms.length === 2 && ms[0].text && ms[0].text === ms[1].text;
  const sharedPrompt = sameText && ((ms[0].prompt && !ms[1].prompt) || (ms[0].prompt && ms[0].prompt === ms[1].prompt)) ? ms[0].prompt : null;
  // expect → heard per member when the members ask for different things (homograph)
  const perMember = new Set(its.map((it) => it.expect)).size > 1;
  if (sameText) {
    const it0 = its[0] || {};
    const topBox = el("div", "pair-shared-head");
    if (!perMember && (it0.expect != null || it0.heard != null)) {
      if (it0.expect != null) topBox.append(el("div", "pair-instr", String(it0.expect)));
      if (it0.heard != null) {
        const resLn = el("div", "pair-measured");
        resLn.append(el("span", "vd-h " + ddMarkCls(p.ok), String(it0.heard)));
        if (it0.evidence) resLn.append(" ", el("span", "pair-ev", `(${it0.evidence})`));
        topBox.append(resLn);
      }
    }
    const st = el("p", "pair-shared-txt");
    st.append(ddItemText(ms[0].text, ms[0].focus, null));
    topBox.append(st);
    detail.append(topBox);
  }
  const cols = el("div", "pair-cols");
  ms.forEach((m) => {
    const c = el("div", "pair-col");
    const lab = el("div", "lab", m.label);
    if (m.item && d.family === "homograph") lab.prepend(el("i", "pm-mk " + ddMarkCls(ddOwn(m.item)), ddMark(ddOwn(m.item)) + " "));
    c.append(lab);
    if (!sameText) {
      const t = el("p", "pair-txt");
      t.append(ddItemText(m.text, m.focus, null));
      c.append(t);
    }
    if (perMember && m.item && (m.item.expect != null || m.item.heard != null)) {
      const b = el("div", "txt-block verdict");
      b.append(el("div", "lab", `${d.expect || "expected"} → ${d.heard || "heard"}`));
      const v = el("p", "vd");
      v.append(el("span", "vd-x", m.item.expect != null ? String(m.item.expect) : "—"), el("span", "vd-arrow", "→"),
        el("span", "vd-h " + DD_CLASS.cls(m.item), m.item.heard != null ? String(m.item.heard) : "—"));
      b.append(v);
      if (m.item.evidence) b.append(el("p", "vd-ev", String(m.item.evidence)));
      c.append(b);
    }
    if (m.item && m.item.failed) c.append(el("p", "vd-fail", `generation failed: ${m.item.failed}`));
    if (m.row) {
      const r = m.row, chips = el("div", "pair-chips");
      if (r.wer != null) chips.append(ddErChip(r.wer));
      if (r.sota_mos != null) chips.append(chip("MOS", fmt2(r.sota_mos), mosClass(r.sota_mos, MOS_REF)));
      if (r.spk != null) chips.append(chip("SPK", fmt1(r.spk), spkClass(r.spk)));
      if (chips.childNodes.length) c.append(chips);
    }
    const pl = el("div", "players");
    if (m.gen) pl.append(makePlayer(m.gen, "gen", "◣ generated"));
    else pl.append(el("p", "vd-ev", "clip not on disk"));
    if (m.prompt && !sharedPrompt) pl.append(makePlayer(m.prompt, "prompt", "◢ reference prompt"));
    c.append(pl);
    cols.append(c);
  });
  detail.append(cols);
  if (sharedPrompt) {
    const sp = el("div", "pair-shared-prompt");
    sp.append(makePlayer(sharedPrompt, "prompt", "◢ reference prompt (shared)"));
    detail.append(sp);
  }

  // the measures side by side: rows = measure names, columns = members
  const names = [];
  ms.forEach((m) => Object.keys(m.measures).forEach((k) => { if (!names.includes(k)) names.push(k); }));
  if (names.length) {
    const b = el("div", "txt-block");
    b.append(el("div", "lab", "measures"));
    const tb = el("table", "pair-tab");
    const hr = el("tr");
    hr.append(el("th", null, ""));
    ms.forEach((m) => hr.append(el("th", null, m.label)));
    tb.append(hr);
    names.forEach((k) => {
      const tr = el("tr");
      tr.append(el("th", null, k));
      ms.forEach((m) => tr.append(el("td", null, m.measures[k] == null ? "—" : String(m.measures[k]))));
      tb.append(tr);
    });
    b.append(tb);
    detail.append(b);
  }

  // the pair's rule, the measured delta and the tags
  const b = el("div", "txt-block verdict");
  const it0 = its[0] || {};
  if (!sameText && !perMember && (it0.expect != null || it0.heard != null)) {
    b.append(el("div", "lab", `${d.expect || "rule"} → ${d.heard || "measured"}`));
    const v = el("p", "vd");
    v.append(el("span", "vd-x", it0.expect != null ? String(it0.expect) : "—"), el("span", "vd-arrow", "→"),
      el("span", "vd-h " + ddMarkCls(p.ok), it0.heard != null ? String(it0.heard) : "—"));
    b.append(v);
    if (it0.evidence) b.append(el("p", "vd-ev", String(it0.evidence)));
  } else b.append(el("div", "lab", `${d.pairs.grade}: ${p.ok == null ? "not graded" : p.ok ? "every member right" : "a member is wrong"}`));
  if (d.pairs.note) b.append(el("p", "vd-ev", d.pairs.note));
  const tags = [...new Set(its.flatMap((it) => it.tags || []))];
  if (tags.length) {
    const t = el("div", "vd-tags");
    tags.forEach((x) => t.append(el("span", "pill", String(x))));
    b.append(t);
  }
  detail.append(b);
}

// token-level diff (edit distance) ---------------------------------------------
// The tokens are the ones the WER scorer compared (`ref_tok`/`hyp_tok`: serve.py runs
// utils/text_norm.prepare — punctuation dropped, numbers spelled out, zh/yue folded to
// simplified; words, or single characters on a character-scored language), aligned by
// edit distance as jiwer does, so the diff agrees with the ins/del/sub measures.
const DD_APOS = /['‘’ʼʹ′`]/g;

// the displayed tokens of a text, cut as prepare() cuts it: a word keeps its apostrophes
// (prepare deletes them), other punctuation breaks; on a character-scored language each
// character is a token and a Latin run one. `sp`: the token followed whitespace.
function ddTokens(s, chars) {
  s = s || "";
  const out = [];
  for (const m of s.matchAll(chars ? /[A-Za-z]+|[^\s\p{P}]/gu : /(?:[^\s\p{P}]|['‘’ʼʹ′`])+/gu)) {
    if (!chars && !m[0].replace(DD_APOS, "")) continue;
    out.push({ w: m[0], sp: !chars || (m.index > 0 && /\s/.test(s[m.index - 1])) });
  }
  return out;
}

// one side of the diff: the displayed tokens keyed by the scored ones (`tok`, the
// space-joined prepare() output); where the two cut differently (a number spelled out,
// …) the scored tokens are shown themselves. Without `tok` (a published row from before
// it existed) the key is the displayed token, case- and apostrophe-folded.
function ddSide(raw, tok, chars) {
  const shown = ddTokens(raw, chars);
  if (tok == null) return shown.map((t) => ({ ...t, k: t.w.toLowerCase().replace(DD_APOS, "") }));
  const ks = tok.split(" ").filter(Boolean);
  if (ks.length === shown.length) return shown.map((t, i) => ({ ...t, k: ks[i] }));
  return ks.map((k) => ({ w: k, k, sp: !chars }));
}

function diffTokens(ref, hyp, chars = false, refTok = null, hypTok = null) {
  const a = ddSide(ref, refTok, chars), b = ddSide(hyp, hypTok, chars);
  const n = a.length, m = b.length, W = m + 1;
  const d = new Int32Array((n + 1) * W);   // d[i*W+j]: edit distance of a[i:] to b[j:]
  for (let j = 0; j <= m; j++) d[n * W + j] = m - j;
  for (let i = n - 1; i >= 0; i--) {
    d[i * W + m] = n - i;
    for (let j = m - 1; j >= 0; j--)
      d[i * W + j] = a[i].k === b[j].k ? d[(i + 1) * W + j + 1]
        : 1 + Math.min(d[(i + 1) * W + j + 1], d[(i + 1) * W + j], d[i * W + j + 1]);
  }
  const out = [];
  let i = 0, j = 0;
  while (i < n || j < m) {
    const here = d[i * W + j];
    if (i < n && j < m && a[i].k === b[j].k && here === d[(i + 1) * W + j + 1]) { out.push({ t: "ok", ...b[j] }); i++; j++; }
    else if (i < n && j < m && here === 1 + d[(i + 1) * W + j + 1]) { out.push({ t: "sub", w: b[j].w, d: a[i].w, sp: b[j].sp }); i++; j++; }
    else if (i < n && here === 1 + d[(i + 1) * W + j]) { out.push({ t: "del", ...a[i] }); i++; }
    else { out.push({ t: "ins", ...b[j] }); j++; }
  }
  return out;
}

function renderDiff(ref, hyp, chars = false, refTok = null, hypTok = null) {
  const wrap = el("div", "diff");
  diffTokens(ref, hyp, chars, refTok, hypTok).forEach((op, k) => {
    let s;
    if (op.t === "ok") s = el("span", "ok", op.w);
    else if (op.t === "sub") { s = el("span", "sub", op.w); s.title = `was: ${op.d}`; }
    else if (op.t === "ins") s = el("span", "ins", op.w);
    else s = el("span", "del", op.w);
    if (k && (!chars || op.sp)) wrap.append(" ");
    wrap.append(s);
  });
  return wrap;
}

// ---------------------------------------------------------------------------
// custom audio players (waveform + range-streamed playback)
// ---------------------------------------------------------------------------
// decoded-peak LRU: bounded so browsing many large leaves in one session doesn't
// retain a peaks entry (and its full wav fetch+decode promise) per wav forever
const peakCache = new Map();
const PEAK_CACHE_MAX = 100;
let CURRENT_AUDIO = null;
const ALL_AUDIO = new Set();

function fmtTime(s) {
  if (!isFinite(s)) return "0:00";
  const m = Math.floor(s / 60), ss = Math.floor(s % 60);
  return `${m}:${String(ss).padStart(2, "0")}`;
}

function loadPeaks(url, n) {
  if (peakCache.has(url)) {
    const hit = peakCache.get(url);
    peakCache.delete(url); peakCache.set(url, hit);   // LRU refresh
    return hit;
  }
  const p = (async () => {
    const buf = await fetch(url).then((r) => r.arrayBuffer());
    const AC = window.AudioContext || window.webkitAudioContext;
    const ctx = new AC();
    const audio = await ctx.decodeAudioData(buf);
    const data = audio.getChannelData(0);
    const block = Math.max(1, Math.floor(data.length / n));
    const peaks = [];
    for (let k = 0; k < n; k++) {
      let mx = 0; const start = k * block;
      for (let j = 0; j < block; j += 32) { const v = Math.abs(data[start + j] || 0); if (v > mx) mx = v; }
      peaks.push(mx);
    }
    const dur = audio.duration;
    ctx.close();
    return { peaks, dur };
  })().catch(() => null);
  peakCache.set(url, p);
  while (peakCache.size > PEAK_CACHE_MAX) peakCache.delete(peakCache.keys().next().value);
  return p;
}

function makePlayer(url, kind, title) {
  const root = el("div", "player " + kind);
  const head = el("div", "player-head");
  head.append(el("span", "", title));
  const tEl = el("span", "", "0:00");
  head.append(tEl);
  root.append(head);

  const prow = el("div", "player-row");
  const btn = el("button", "play-btn"); btn.innerHTML = "<span>▶</span>";
  const wave = el("div", "wave");
  const canvas = el("canvas");
  wave.append(canvas);
  prow.append(btn, wave);
  root.append(prow);

  const audio = new Audio();
  audio.preload = "none";
  audio.src = url;
  ALL_AUDIO.add(audio);

  // gen = orange, prompt/spk1 = blue, spk2 = violet, held-out real recording = green
  const accent = kind === "gen" ? "#e7620f" : kind === "target" ? "#1f9d55" : kind === "spk2" ? "#8b5cf6" : "#2684ff";
  let peaks = null, dur = 0, stopAt = null;

  function draw() {
    const r = wave.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(2, r.width * dpr);
    canvas.height = Math.max(2, r.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const W = canvas.width, H = canvas.height, mid = H / 2;
    const prog = dur ? audio.currentTime / dur : 0;
    if (!peaks) {
      ctx.strokeStyle = "rgba(99,99,95,.5)";   // muted baseline
      ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(W, mid); ctx.stroke();
      return;
    }
    const bw = W / peaks.length;
    for (let k = 0; k < peaks.length; k++) {
      const h = Math.max(dpr, peaks[k] * H * 0.92);
      const x = k * bw;
      const played = k / peaks.length <= prog;
      ctx.fillStyle = played ? accent : "rgba(212,212,208,.95)";   // grey unplayed
      ctx.fillRect(x, mid - h / 2, Math.max(dpr, bw - dpr), h);
    }
  }

  loadPeaks(url, 110).then((res) => {
    if (res) { peaks = res.peaks; dur = res.dur; tEl.textContent = fmtTime(dur); }
    draw();
  });

  btn.onclick = () => {
    stopAt = null;
    if (audio.paused) {
      if (CURRENT_AUDIO && CURRENT_AUDIO !== audio) stopAllAudio();
      audio.play(); CURRENT_AUDIO = audio;
      btn.classList.add("playing"); btn.innerHTML = "<span>❚❚</span>";
    } else {
      audio.pause();
    }
  };
  wave.onclick = (e) => {
    if (!dur) return;
    stopAt = null;
    const r = wave.getBoundingClientRect();
    audio.currentTime = ((e.clientX - r.left) / r.width) * dur;
    draw();
  };
  root._playSpan = (startSec, endSec) => {
    if (CURRENT_AUDIO && CURRENT_AUDIO !== audio) stopAllAudio();
    stopAt = endSec > startSec ? endSec : null;
    const go = () => {
      audio.currentTime = Math.max(0, startSec);
      audio.play(); CURRENT_AUDIO = audio;
      btn.classList.add("playing"); btn.innerHTML = "<span>❚❚</span>";
      draw();
    };
    if (audio.readyState >= 1) go();
    else {
      audio.addEventListener("loadedmetadata", go, { once: true });
      audio.load();
    }
  };
  audio.ontimeupdate = () => {
    if (stopAt != null && audio.currentTime >= stopAt) {
      stopAt = null;
      audio.pause();
    }
    tEl.textContent = `${fmtTime(audio.currentTime)} / ${fmtTime(dur || audio.duration)}`;
    draw();
  };
  audio.onpause = () => { btn.classList.remove("playing"); btn.innerHTML = "<span>▶</span>"; };
  audio.onended = () => { btn.classList.remove("playing"); btn.innerHTML = "<span>▶</span>"; draw(); };
  audio.onloadedmetadata = () => { if (!dur) { dur = audio.duration; tEl.textContent = fmtTime(dur); } };

  // redraw on resize for crispness
  new ResizeObserver(() => draw()).observe(wave);
  return root;
}

function stopAllAudio() {
  ALL_AUDIO.forEach((a) => { try { a.pause(); a.currentTime = 0; } catch (e) {} });
  CURRENT_AUDIO = null;
}

// Drop every retained Audio element. The drawer rebuilds its DOM wholesale
// (innerHTML = ""), which would otherwise leave each expanded utterance's Audio
// (and its buffered media) alive in ALL_AUDIO forever.
function resetAudio() {
  stopAllAudio();
  ALL_AUDIO.clear();
}

// ---------------------------------------------------------------------------
// SVG helpers shared by the chart views (chart_common.js and the view files)
// ---------------------------------------------------------------------------
const NSVG = "http://www.w3.org/2000/svg";
const svgEl = (tag, attrs) => {
  const n = document.createElementNS(NSVG, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  return n;
};
// Widest rendered width of `texts` set in chart text class `cls` (series-lab, axis-txt …)
// inside `chart`. Label margins are sized from this, not a per-character guess, so they
// fit whatever font the theme sets. Returns 0 while `chart` is not laid out.
function labelWidth(chart, cls, texts) {
  if (!texts.length) return 0;
  const probe = svgEl("svg", {});
  probe.style.cssText = "position:absolute;visibility:hidden;width:0;height:0";
  texts.forEach((s) => { const t = svgEl("text", { class: cls }); t.textContent = s; probe.append(t); });
  chart.append(probe);
  const w = Math.max(...Array.from(probe.children, (t) => t.getComputedTextLength()));
  probe.remove();
  return Math.ceil(w);
}

boot();
