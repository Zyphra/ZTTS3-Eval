/* ============================================================
   ZTTS3 · Eval — FLEURS-Multilingual-102 beside OmniVoice's paper
   Reads /api/fleurs102 (fleurs102.json, scripts/results_doc/build_fleurs102.py).
   On fleurs102.html only. Modes:
     - chart    : one row per language: the CER of real speech and OmniVoice (the paper's
                  Table 10) and of the picked system, on a log axis
     - table    : the same numbers with the system's SIM-o
     - restored : the system's FLEURS-R arm against the original prompts, identical pairs
   A language's row opens its sentences in the drill-down drawer (app.js openDrawer), the
   listening panel of every board cell: the leaf results/<system>/<set>/<lang>/ of the
   original prompts (fleurs_multilingual_102) or, in the FLEURS-R table, of the FLEURS-R
   prompts (fleurs_r_matched).
   Depends on app.js globals ($, $$, el, svgEl, sysName, sysColor, labelWidth, syncUrl,
   urlState, openDrawer, REAL_SPEECH) and chart_common.js.
   ============================================================ */
"use strict";

const FLEURS = {
  data: null,
  sys: null,       // the system shown (a results/ id)
  mode: "chart",   // "chart" | "table" | "restored"
  sort: "gap",     // "gap" | "cer" | "lang"
};
// the two arms' leaf sets (results/<system>/<set>/<lang>/)
const FL_SET = "fleurs_multilingual_102", FL_SET_R = "fleurs_r_matched";

const flEsc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
// the paper's precision: CER % at 2 decimals, SIM-o at 3
const flCer = (v) => (v == null ? "—" : (+v).toFixed(2));
const flSim = (v) => (v == null ? "—" : (+v).toFixed(3));
// a difference with its sign; one that prints as zero reads ±0
function flDelta(v, dec = 2) {
  const s = Math.abs(v).toFixed(dec);
  return (/[1-9]/.test(s) ? (v > 0 ? "+" : "−") : "±") + s;
}
const flArrow = (a, b, fmt, dec) => `${fmt(a)} → ${fmt(b)} <span class="meta">(${flDelta(b - a, dec)})</span>`;
const FL_PAPER = "OmniVoice (paper)";
const FL_REAL = `${REAL_SPEECH} (paper)`;
const FL_TICKS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500];

function ensureFleurs() {
  return ensureCache(FLEURS, "/api/fleurs102", (d) => !!(d && d.systems && d.systems.length));
}
const flSystem = (d) => d.systems.find((s) => s.system === FLEURS.sys) || d.systems[0];

let _flBound = false;
function flBindControls() {
  $$("#fl-mode-seg button").forEach((b) => b.classList.toggle("on", b.dataset.fm === FLEURS.mode));
  $$("#fl-sort-seg button").forEach((b) => b.classList.toggle("on", b.dataset.fs === FLEURS.sort));
  if (_flBound) return;
  _flBound = true;
  $$("#fl-mode-seg button").forEach((b) => {
    b.onclick = () => { FLEURS.mode = b.dataset.fm; syncUrl(); window.renderFleurs(); };
  });
  $$("#fl-sort-seg button").forEach((b) => {
    b.onclick = () => { FLEURS.sort = b.dataset.fs; syncUrl(); window.renderFleurs(); };
  });
}

// one chip per system with a full run; the runs not shown, with why, under them
function flDrawSystems(d) {
  const box = $("#fl-systems");
  box.innerHTML = "";
  d.systems.forEach((s) => {
    const on = s.system === FLEURS.sys;
    const b = el("button", "lang-chip" + (on ? " on" : ""), sysName(s.system));
    b.type = "button";
    b.title = s.system;
    b.setAttribute("aria-pressed", String(on));
    b.onclick = () => {
      if (FLEURS.sys === s.system) return;
      FLEURS.sys = s.system;
      syncUrl();
      window.renderFleurs();
    };
    box.append(b);
  });
  revealChip(box);
  let miss = $("#fl-systems-missing");
  if (!miss) { miss = el("p", "chart-missing"); miss.id = "fl-systems-missing"; box.after(miss); }
  miss.hidden = !d.not_shown.length;
  miss.textContent = d.not_shown.length
    ? `not shown: ${d.not_shown.map((n) => `${sysName(n.system)} (${n.reason})`).join(", ")}` : "";
}

// the rows of the chart and table: every language, the paper's two CERs beside the system's
function flRows(d, s) {
  return d.languages.map((l) => {
    const r = s.langs[l.id];
    return { id: l.id, name: l.name, gt: l.gt_cer, ov: l.omnivoice_cer, z: r.cer, sim: r.sim_o,
             hit: r.hit_max_tokens, gap: r.cer - l.omnivoice_cer };
  });
}
function flSort(rows, cerKey) {
  const by = {
    gap: (a, b) => b.gap - a.gap,
    cer: (a, b) => b[cerKey] - a[cerKey],
    lang: (a, b) => a.name.localeCompare(b.name),
  }[FLEURS.sort];
  return rows.slice().sort((a, b) => by(a, b) || a.name.localeCompare(b.name));
}
// the chart box keeps its tooltip; everything else is redrawn
function flClear(chart) {
  Array.from(chart.children).forEach((c) => { if (c.id !== "fl-tip") c.remove(); });
}

window.renderFleurs = async function () {
  flBindControls();
  const chart = $("#fl-chart");
  if (!(await ensureFleurs())) {
    flClear(chart);
    chart.append(el("div", "loading", "No FLEURS-102 run available."));
    $("#fl-summary").innerHTML = $("#fl-source").innerHTML = $("#fl-legend").innerHTML = "";
    return;
  }
  const d = FLEURS.data;
  if (!d.systems.some((s) => s.system === FLEURS.sys)) FLEURS.sys = d.systems[0].system;
  const s = flSystem(d);
  flDrawSystems(d);
  $("#fl-legend").innerHTML = "";
  if (FLEURS.mode === "restored") flRenderRestored(chart, d, s);
  else flRenderPaper(chart, d, s);
  const src = d.paper.source;
  $("#fl-source").innerHTML =
    `<span><b>Data:</b> fleurs102.json (scripts/results_doc/build_fleurs102.py): the FLEURS-102 reports of each ` +
    `system's results/ folder; ${flEsc(FL_REAL)} and ${flEsc(FL_PAPER)} from assets/fleurs102_omnivoice_paper.json — ` +
    `<a href="${flEsc(src.url)}" target="_blank" rel="noopener">arXiv ${flEsc(src.arxiv)}</a>, Tables 4 and 10 · ` +
    `sentences: the drawer's per-utterance rows of each leaf (serve.py /api/utterances)</span>`;
};

// A table's rows open their language's sentences in the drawer: `set(td)` names the leaf set a
// clicked cell belongs to.
function flRowsClick(wrap, rows, system, set) {
  wrap.querySelectorAll("tbody tr").forEach((tr, i) => {
    tr.style.cursor = "pointer";
    tr.title = `${rows[i].name}: every sentence, with its clip and prompt`;
    tr.onclick = (ev) => openDrawer(system, set(ev.target.closest("td")), rows[i].id);
  });
}

// ---- against the paper: the averages, then per language --------------------------------
function flRenderPaper(chart, d, s) {
  const p = s.protocol, sm = s.summary, a = d.paper.averages, nm = sysName(s.system);
  const rows = flRows(d, s);
  const wins = rows.filter((r) => r.gap < 0).length, losses = rows.filter((r) => r.gap > 0).length;
  const gaps = rows.map((r) => r.gap).sort((x, y) => x - y), mid = gaps.length >> 1;
  const median = gaps.length % 2 ? gaps[mid] : (gaps[mid - 1] + gaps[mid]) / 2;
  $("#fl-title").textContent = `FLEURS-Multilingual-102 — ${nm} against OmniVoice`;
  $("#fl-lede").textContent =
    `${nm} has the lower CER in ${wins} of ${rows.length} languages and the higher in ${losses}; ` +
    `the median gap is ${flDelta(median)} points.`;
  $("#fl-note").textContent =
    `FLEURS-Multilingual-102 (${p.dataset}): ${sm.n_items.toLocaleString("en")} target sentences in ` +
    `${sm.n_languages} languages, each said in the voice of one of five prompt recordings of its language. ` +
    `CER: the paper's scorer (omnivoice/eval/wer/fleurs.py at ${p.scorer_commit.slice(0, 7)}) with ${p.asr_model}, ` +
    `ASR batch ${p.asr_batch_size}; SIM-o: ${p.sim_scorer}, against the prompt. Averages are means over languages, ` +
    `as in the paper (its Table 10 reproduces Table 4). ${FL_REAL} and ${FL_PAPER} are the paper's numbers; the ` +
    `paper gives OmniVoice's SIM-o only as an average. ` + (p.generator === "omnivoice"
      ? `${nm} is OmniVoice itself, run here from the ${p.prompt_mode}, unseeded as that tool is: its rows check ` +
        "the paper's numbers and add the per-language SIM-o the paper leaves out."
      : `OmniVoice clones from the prompt audio and its transcript, ${nm} from the ${p.prompt_mode}. Seed ` +
        `${p.seed}; ${p.hit_max_tokens} output${p.hit_max_tokens === 1 ? "" : "s"} reached the ${p.max_tokens}-frame ` +
        `cap and ${p.hit_max_tokens === 1 ? "is" : "are"} scored as generated.`);

  // the averages: the two published rows and the system; the better system value marked
  const entries = [
    { name: FL_REAL, col: R_GREEN, ref: true, sim_o: null, ...a.ground_truth },
    { name: FL_PAPER, col: R_PRIMARY, ...a.omnivoice },
    { name: nm, col: sysColor(s.system), ...sm },
  ];
  const cols = [
    { key: "sim_o", label: "SIM-o", dir: "higher = better", fmt: flSim, hi: true },
    { key: "cer", label: "CER %", dir: "lower = better", fmt: flCer, hi: false },
    { key: "langs_cer_le5", label: "languages, CER ≤ 5%", dir: "more = better", fmt: String, hi: true },
    { key: "langs_cer_le10", label: "languages, CER ≤ 10%", dir: "more = better", fmt: String, hi: true },
  ];
  const best = (c) => {
    const v = entries.filter((e) => !e.ref && e[c.key] != null).map((e) => e[c.key]);
    return c.hi ? Math.max(...v) : Math.min(...v);
  };
  $("#fl-summary").innerHTML =
    `<div class="board-wrap"><table class="board static-tbl"><thead><tr><th class="lead">mean over 102 languages</th>` +
    cols.map((c) => `<th>${c.label}<span class="dir">${c.dir}</span></th>`).join("") + `</tr></thead><tbody>` +
    entries.map((e) => `<tr><td class="lead" style="color:${e.col}">${flEsc(e.name)}</td>` +
      cols.map((c) => `<td${!e.ref && e[c.key] === best(c) ? ' class="best"' : ""}>${e[c.key] == null ? "—" : c.fmt(e[c.key])}</td>`).join("") +
      `</tr>`).join("") + `</tbody></table></div>`;

  const sorted = flSort(rows, "z");
  if (FLEURS.mode === "table") flDrawTable(chart, sorted, s.system, nm);
  else flDrawChart(chart, sorted, s, nm);
}

function flTip(r, s, nm) {
  const sw = (c) => `<span class="sw" style="background:${c}"></span>`;
  return `<b>${flEsc(r.name)}</b> · ${r.id}<br>` +
    `${sw(R_GREEN)}${flEsc(FL_REAL)} ${flCer(r.gt)}<br>` +
    `${sw(R_PRIMARY)}${flEsc(FL_PAPER)} ${flCer(r.ov)}<br>` +
    `${sw(sysColor(s.system))}${flEsc(nm)} ${flCer(r.z)} (${flDelta(r.gap)}), SIM-o ${flSim(r.sim)}` +
    (r.hit ? `<br>${r.hit} output${r.hit === 1 ? "" : "s"} at the frame cap` : "") +
    `<br><span class="meta">click for every sentence, with its clip and prompt</span>`;
}

function flDrawChart(chart, rows, s, nm) {
  flClear(chart);
  const tip = makeTip("#fl-chart", "#fl-tip");
  const ml = labelWidth(chart, "axis-txt", rows.map((r) => r.name)) + 16, mr = 84, mt = 34, mb = 52, rowH = 15;
  const W = chartWidth(chart, 640, ml + mr);
  const yEnd = mt + rows.length * rowH, H = yEnd + mb;
  const vals = rows.flatMap((r) => [r.gt, r.ov, r.z]).filter((v) => v > 0);
  const lo = Math.min(0.5, ...vals), hi = Math.max(100, ...vals);
  const x = logMap(lo, hi, ml, W - mr);
  const col = sysColor(s.system);
  const svg = newSvg(W, H);
  FL_TICKS.filter((t) => t >= lo && t <= hi).forEach((t) => {
    svg.append(svgEl("line", { class: "gridline", x1: x(t), y1: mt, x2: x(t), y2: yEnd }));
    [mt - 8, yEnd + 15].forEach((y) => svg.append(stext("axis-txt", x(t), y, String(t), { "text-anchor": "middle" })));
  });
  svg.append(stext("axis-lab", W - mr + 24, mt - 8, "Δ CER", {}));
  rows.forEach((r, i) => {
    const y = mt + i * rowH + rowH / 2;
    rowBand(svg, i, 0, y, W, rowH);
    svg.append(stext("axis-txt", ml - 10, y, r.name, { "text-anchor": "end", "dominant-baseline": "middle", fill: R_INK }));
    svg.append(svgEl("line", { x1: x(r.ov), y1: y, x2: x(r.z), y2: y, stroke: R_MID, "stroke-width": 1.4 }));
    svg.append(svgEl("line", { x1: x(r.gt), y1: y - 5, x2: x(r.gt), y2: y + 5, stroke: R_GREEN, "stroke-width": 2 }));
    svg.append(svgEl("circle", { cx: x(r.ov), cy: y, r: 3.2, fill: R_PRIMARY }));
    svg.append(svgEl("circle", { cx: x(r.z), cy: y, r: 3.4, fill: col }));
    // the system's lead over OmniVoice in ink, its deficit muted
    svg.append(stext("axis-txt", W - mr + 24, y, flDelta(r.gap), {
      "dominant-baseline": "middle", fill: r.gap < 0 ? R_INK : R_MUT, ...(r.gap < 0 ? { "font-weight": "600" } : {}),
    }));
    const hit = svgEl("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, fill: "transparent" });
    hit.addEventListener("mousemove", (ev) => tip.show(flTip(r, s, nm), ev));
    hit.addEventListener("mouseleave", () => tip.hide());
    hit.addEventListener("click", () => { tip.hide(); openDrawer(s.system, FL_SET, r.id); });
    hit.style.cursor = "pointer";
    svg.append(hit);
  });
  svg.append(axisTitle(chart, (ml + W - mr) / 2, H - 8, "CER % (log scale) — lower is better", W));
  chart.append(svg);
  legendKeys($("#fl-legend"), [
    { glyph: "tick", color: R_GREEN, label: FL_REAL },
    { glyph: "dot", color: R_PRIMARY, label: FL_PAPER },
    { glyph: "dot", color: col, label: nm },
    { glyph: "line", color: R_MID, label: "the gap; Δ CER at right, bold where it favours the system" },
  ], [s.system]);
}

function flDrawTable(chart, rows, system, nm) {
  flClear(chart);
  const wrap = el("div", "board-wrap");
  wrap.innerHTML =
    `<table class="board static-tbl"><thead><tr><th class="lead">language</th>` +
    `<th>${flEsc(FL_REAL)}<span class="dir">CER %</span></th><th>${flEsc(FL_PAPER)}<span class="dir">CER %</span></th>` +
    `<th>${flEsc(nm)}<span class="dir">CER %</span></th><th>Δ CER<span class="dir">${flEsc(nm)} − OmniVoice</span></th>` +
    `<th>${flEsc(nm)}<span class="dir">SIM-o</span></th></tr></thead><tbody>` +
    rows.map((r) => `<tr><td class="lead">${flEsc(r.name)} <span class="meta">${r.id}</span></td>` +
      `<td>${flCer(r.gt)}</td><td${r.ov < r.z ? ' class="best"' : ""}>${flCer(r.ov)}</td>` +
      `<td${r.z < r.ov ? ' class="best"' : ""}>${flCer(r.z)}</td><td>${flDelta(r.gap)}</td><td>${flSim(r.sim)}</td></tr>`).join("") +
    `</tbody></table>`;
  flRowsClick(wrap, rows, system, () => FL_SET);
  chart.append(wrap);
  const note = el("p", "bins-note", `Shaded: the lower CER of OmniVoice and ${nm} in each language. ` +
    "Click a row for its sentences.");
  note.style.marginTop = "10px";
  chart.append(note);
}

// ---- the FLEURS-R arm: the same pairs with restored prompts -----------------------------
function flRenderRestored(chart, d, s) {
  const nm = sysName(s.system), R = s.restored;
  $("#fl-title").textContent = `FLEURS-R prompts — ${nm}, original against restored prompts`;
  flClear(chart);
  if (!R) {
    $("#fl-lede").textContent = "";
    $("#fl-note").textContent = "";
    $("#fl-summary").innerHTML = "";
    chart.append(el("div", "empty-state", `${nm} has no FLEURS-R run.`));
    return;
  }
  const cov = R.coverage, all = R.scopes.all_matches;
  $("#fl-lede").textContent =
    `On the same ${all.n_items.toLocaleString("en")} pairs, FLEURS-R prompts move CER from ${flCer(all.original.cer)}% ` +
    `to ${flCer(all.restored.cer)}% and similarity to the original speaker from ${flSim(all.original.sim_fixed_original)} ` +
    `to ${flSim(all.restored.sim_fixed_original)}.`;
  const rates = Object.entries(cov.prompt_sample_rates).map(([k, n]) => `${k.replace("->", " → ")} Hz (${n})`).join(", ");
  $("#fl-note").textContent =
    `The FLEURS-102 pairs with each prompt swapped for its FLEURS-R recording (${R.dataset}), matched by file name: ` +
    `${cov.matched_prompts} of ${cov.release_prompts} prompts, ${cov.paired_items.toLocaleString("en")} pairs in ` +
    `${cov.paired_languages} languages; the other ${cov.excluded_items} pairs have no FLEURS-R prompt. FLEURS-R is ` +
    `the same recording passed through speech restoration (sample rates ${rates}), so the swap measures restoration ` +
    `as a whole. "Complete languages" keeps the ${cov.complete_languages} languages with all five prompts. ` +
    `SIM-o vs the original prompt scores the FLEURS-R arm's output against the original recording, so both arms ` +
    `share one reference. * A partial language's original CER is its original audio re-decoded in the FLEURS-R ` +
    `run's ASR batches.`;

  const scopeRow = (label, sc) => `<tr><td class="lead">${label} <span class="meta">${sc.n_items.toLocaleString("en")} pairs · ` +
    `${sc.n_languages} languages</span></td>` +
    `<td>${flArrow(sc.original.cer, sc.restored.cer, flCer, 2)}</td>` +
    `<td>${flArrow(sc.original.sim_o, sc.restored.sim_o, flSim, 3)}</td>` +
    `<td>${flArrow(sc.original.sim_fixed_original, sc.restored.sim_fixed_original, flSim, 3)}</td>` +
    `<td>${sc.original.langs_cer_le5} → ${sc.restored.langs_cer_le5}</td>` +
    `<td>${sc.original.langs_cer_le10} → ${sc.restored.langs_cer_le10}</td></tr>`;
  $("#fl-summary").innerHTML =
    `<div class="board-wrap"><table class="board static-tbl"><thead><tr><th class="lead">original → FLEURS-R prompts</th>` +
    `<th>CER %<span class="dir">lower = better</span></th><th>SIM-o, own prompt<span class="dir">higher = better</span></th>` +
    `<th>SIM-o vs original prompt<span class="dir">higher = better</span></th>` +
    `<th>languages, CER ≤ 5%<span class="dir">more = better</span></th><th>languages, CER ≤ 10%<span class="dir">more = better</span></th>` +
    `</tr></thead><tbody>${scopeRow("all matches", all)}${scopeRow("complete languages", R.scopes.complete_languages)}` +
    `</tbody></table></div>`;

  const names = new Map(d.languages.map((l) => [l.id, l.name]));
  const rows = flSort(Object.entries(R.langs).map(([id, r]) => ({ id, name: names.get(id), ...r,
    gap: r.cer_restored - r.cer_original })), "cer_original");
  const wrap = el("div", "board-wrap");
  wrap.innerHTML =
    `<table class="board static-tbl"><thead><tr><th class="lead">language</th><th>prompts</th><th>pairs</th>` +
    `<th>original<span class="dir">CER %</span></th><th>FLEURS-R<span class="dir">CER %</span></th>` +
    `<th>Δ CER<span class="dir">FLEURS-R − original</span></th><th>original<span class="dir">SIM-o</span></th>` +
    `<th>FLEURS-R<span class="dir">SIM-o, own prompt</span></th><th>FLEURS-R<span class="dir">SIM-o vs original prompt</span></th>` +
    `</tr></thead><tbody>` +
    rows.map((r) => `<tr><td class="lead">${flEsc(r.name)} <span class="meta">${r.id}</span></td>` +
      `<td>${r.complete ? `${r.prompts}/5` : `<span class="meta">${r.prompts}/5</span>`}</td><td>${r.items}</td>` +
      `<td data-arm="o"${r.cer_original < r.cer_restored ? ' class="best"' : ""}>${flCer(r.cer_original)}${r.original_redecoded ? "*" : ""}</td>` +
      `<td${r.cer_restored < r.cer_original ? ' class="best"' : ""}>${flCer(r.cer_restored)}</td>` +
      `<td>${flDelta(r.gap)}</td><td data-arm="o">${flSim(r.sim_o_original)}</td><td>${flSim(r.sim_o_restored)}</td>` +
      `<td>${flSim(r.sim_fixed_restored)}</td></tr>`).join("") +
    `</tbody></table>`;
  // the original columns open the original prompts' sentences, the rest the FLEURS-R prompts'
  flRowsClick(wrap, rows, s.system, (td) => (td && td.dataset.arm === "o" ? FL_SET : FL_SET_R));
  chart.append(wrap);
  const note = el("p", "bins-note", "Shaded: the lower CER of the two prompts in each language. " +
    "* original audio re-decoded in the FLEURS-R run's ASR batches. Click a row for its sentences with FLEURS-R " +
    "prompts, an original column for them with the original prompts.");
  note.style.marginTop = "10px";
  chart.append(note);
  if (cov.languages_without_prompts.length)
    chart.append(el("p", "chart-missing",
      `not shown: ${cov.languages_without_prompts.map((id) => `${names.get(id)} (no FLEURS-R prompt)`).join(", ")}`));
}

bindChartResize("#fl-chart", "fleurs", () => !!FLEURS.data && FLEURS.mode === "chart", () => window.renderFleurs());

// the address: flsys = the system (left out for the first), flmode = per language / table /
// FLEURS-R prompts, flsort = the row order; each left out at its default
urlState("fleurs", "flsys", () => (FLEURS.data && FLEURS.sys !== FLEURS.data.systems[0].system ? FLEURS.sys : null),
  (v) => { FLEURS.sys = v; });
urlSeg("fleurs", "flmode", "#fl-mode-seg", "fm", FLEURS, "mode", "chart");
urlSeg("fleurs", "flsort", "#fl-sort-seg", "fs", FLEURS, "sort", "gap");
