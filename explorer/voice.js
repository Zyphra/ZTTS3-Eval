/* ============================================================
   ZTTS3 · Eval — voice view (in-the-wild)
   Modes:
     - overview : one dumbbell row per system, sorted by similarity to a
                  HELD-OUT real recording of the speaker (filled dot), with
                  the similarity to the PROMPT clip it was cloned from
                  (hollow ring) at the other end: a clone far closer to its
                  prompt than to the speaker copies the recording, not the
                  voice. The green rule is the ceiling, two real recordings
                  of one speaker (the gt_in-the-wild row). Reads
                  STATE.snap.rows (results_snapshot.json).
     - rarity   : Q1 (common) → Q5 (rare) prompt-speaker quintiles on three
                  axes (training-corpus MECT-B2 rarity, within-language
                  k-NN rarity, acoustic extremity), from /api/voice_rarity
                  (scripts/results_doc/build_voice_rarity.py).
   Depends on app.js globals ($, $$, el, svgEl, STATE, sysName, sysColor, setLabel,
   condNote, labelWidth) and the chart kit + R_* palette from
   chart_common.js (loaded first).
   ============================================================ */
"use strict";

const VO_TASK = "in-the-wild", VO_GT = "gt_in-the-wild";
const VO_BG = "#f4f4f2";        // hollow ring fill = page background (app.css --bg)
const VO_SMALL = 100;           // rows resting on fewer items are greyed
const VO_GAP_FLAG = 5;          // prompt − held-out gap (points) flagged in orange
const VO_GAP_NOTE = "closer to the prompt recording than to the speaker";

// lang: "ALL" (the macro rows) or one ITW language
const VOICE = {
  lang: "ALL",
  mode: "overview",    // "overview" | "rarity"
  axis: "train_q",     // "train_q" | "knn_q" | "ac_q"
  metric: "spk_xutt",  // "spk_xutt" | "spk" | "gap" | "wer"
  sort: "heldout",     // overview row order: "heldout" (similarity) | "gap" (prompt − held-out)
  hidden: new Set(),
  pin: null,
};
const VOICE_RAR = { data: null };

const voTipKit = makeTip("#voice-chart", "#voice-tip");
const voFocus = makeFocus("#voice-chart", {
  dim: "0.15",
  emph: (e, on) => {
    if (VOICE.mode !== "rarity") return;
    if (on) {
      e.style.strokeWidth = "2.8";
      if (e.parentNode) e.parentNode.appendChild(e);
    } else {
      e.style.strokeWidth = "";
    }
  },
});
const voBind = makeBind((name) => voFocus(name || VOICE.pin), voTipKit, VOICE,
  (r, col) => (r._tip != null ? r._tip : voSummary(r, col)));
const voHit = makeHit(voBind);
cmpChart("#voice-chart");

// sysColor marks (Zyphra orange, the rest ink); rows on few items greyed
function voColor(r) {
  return r.n < VO_SMALL ? R_MID : sysColor(r.model);
}
// a signed gap at the decimals of its 95% interval
const voSigned = (v, hw) => (v < 0 ? "−" : "+") + fmtCI(Math.abs(v), hw);
const voEsc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function voSummary(r, col) {
  const gap = r.spk - r.spk_xutt;
  const scope = VOICE.lang === "ALL"
    ? (r.macro ? `macro over ${r.macro.langs} languages` : "all languages") : VOICE.lang;
  return `<span class="sw" style="background:${col || voColor(r)}"></span>` +
    `<b>${voEsc(sysName(r.model))}</b> · ${scope}<br>` +
    `held-out recording <b>${fmtCI(r.spk_xutt, hwFor("spk_xutt", r))}</b> · prompt clip <b>${fmtCI(r.spk, hwFor("spk", r))}</b><br>` +
    `prompt ${voSigned(gap, hwFor("spk_gap", r))} points${gap > VO_GAP_FLAG ? ` — ${VO_GAP_NOTE}` : ""}<br>` +
    `<span class="meta">n ${r.n.toLocaleString()} utterances</span>`;
}

function ensureVoiceRarity() {
  return ensureCache(VOICE_RAR, "/api/voice_rarity",
    (d) => !!(d && d.axes && d.axes.length && (d.series?.length || Object.keys(d.bylang || {}).length)),
    (d) => {
      if (!d.axes.some((a) => a.key === VOICE.axis)) VOICE.axis = d.axes[0].key;
    });
}

// the ITW rows, the languages they cover (alphabetical) and each system's language count
function voData() {
  const rows = STATE.snap.rows.filter((r) => r.task === VO_TASK && sysShown(r.model));
  const langs = [...new Set(rows.filter((r) => r.set !== "ALL").map((r) => r.set))].sort();
  const cover = {};
  rows.forEach((r) => { if (r.set !== "ALL") cover[r.model] = (cover[r.model] || 0) + 1; });
  const systems = Object.keys(cover).sort();
  return { rows, langs, cover, systems };
}

let _voBound = false;
function bindVoiceControls() {
  $$("#voice-mode-seg button").forEach((b) => b.classList.toggle("on", b.dataset.vm === VOICE.mode));
  $("#voice-rarity-axis").hidden = $("#voice-rarity-metric").hidden = VOICE.mode !== "rarity";
  $("#voice-sort-seg").hidden = VOICE.mode === "rarity";
  $$("#voice-sort-seg button").forEach((b) => b.classList.toggle("on", b.dataset.vs === VOICE.sort));
  $$("#voice-rarity-axis button").forEach((b) => b.classList.toggle("on", b.dataset.ax === VOICE.axis));
  $$("#voice-rarity-metric button").forEach((b) => b.classList.toggle("on", b.dataset.vm === VOICE.metric));
  if (_voBound) return;
  _voBound = true;
  $$("#voice-mode-seg button").forEach((b) => {
    b.onclick = () => { VOICE.mode = b.dataset.vm; VOICE.pin = null; syncUrl(); window.renderVoice(); };
  });
  $$("#voice-rarity-axis button").forEach((b) => {
    b.onclick = () => { VOICE.axis = b.dataset.ax; VOICE.pin = null; syncUrl(); window.renderVoice(); };
  });
  $$("#voice-rarity-metric button").forEach((b) => {
    b.onclick = () => { VOICE.metric = b.dataset.vm; VOICE.pin = null; syncUrl(); window.renderVoice(); };
  });
  $$("#voice-sort-seg button").forEach((b) => {
    b.onclick = () => { VOICE.sort = b.dataset.vs; syncUrl(); window.renderVoice(); };
  });
}

window.renderVoice = async function () {
  const d = voData();
  // the language picked last in any view (app.js adoptLang), then a stale pick
  const adopt = (langs) => {
    const al = adoptLang(VOICE.lang, langs, "ALL");
    if (al !== VOICE.lang) { VOICE.lang = al; VOICE.pin = null; syncUrl(); }
  };
  adopt(d.langs);
  if (VOICE.lang !== "ALL" && !d.langs.includes(VOICE.lang)) { VOICE.lang = "ALL"; syncUrl(); }   // stale pick
  bindVoiceControls();
  if (VOICE.mode === "rarity") {
    // the pills are exactly the rarity readout's languages (its macro is over those
    // only); a pick it has no readout for falls back to the macro
    const vr = (await ensureVoiceRarity()) ? VOICE_RAR.data : null;
    if (VOICE.mode !== "rarity") return;   // switched away while the payload loaded
    const langs = vr ? voRarityLangs(vr) : d.langs;
    adopt(langs);
    if (VOICE.lang !== "ALL" && !langs.includes(VOICE.lang)) { VOICE.lang = "ALL"; syncUrl(); }
    renderVoiceLangs(langs, vr ? vr.meta.n_langs : langs.length);
    await renderVoiceRarity();
    return;
  }
  renderVoiceLangs(d.langs, d.langs.length);
  $("#voice-title").textContent = "Voice — the speaker, or only the prompt recording?";
  $("#voice-note").textContent =
    "One row per system. Filled dot = mean speaker similarity of the clones to a held-out recording " +
    "of the same speaker (a different real clip); hollow ring = similarity to the prompt clip they were " +
    `cloned from; the line joins the two. "prompt +x" = how much closer the clones are to the prompt ` +
    `than to the speaker. Green rule = two real recordings of one speaker. Grey rows rest on fewer than ${VO_SMALL} utterances.`;
  renderVoiceLegend(drawVoice(d));
  $("#voice-source").innerHTML =
    `<span><b>Data:</b> ZTTS3-Eval · results_snapshot.json · ${setLabel(VO_TASK)} · MECT-B2 speaker similarity ×100, ` +
    `mean over utterances; prompt = the clip the clone was conditioned on, held-out = a different real recording ` +
    `of the same speaker; "all languages" = macro over languages. Point estimates.</span><span class="lic">CC BY</span>`;
};

function renderVoiceLangs(langs, nAll) {
  const box = $("#voice-langs");
  box.innerHTML = "";
  const chip = (key, label) => {
    const c = el("button", "lang-chip" + (VOICE.lang === key ? " on" : ""), label);
    c.onclick = () => { VOICE.lang = key; VOICE.pin = null; pickLang(key); syncUrl(); window.renderVoice(); };
    box.append(c);
  };
  chip("ALL", allLangsLabel(nAll));
  langs.forEach((l) => chip(l, l));
  revealChip(box);
}

// the languages the rarity payload has a per-language readout for (alphabetical)
function voRarityLangs(vr) {
  return Object.keys(vr.bylang || {}).filter((l) => vr.bylang[l] && vr.bylang[l].length).sort();
}

// ---------------------------------------------------------------------------
// Mode 1: prompt vs held-out dumbbells
// ---------------------------------------------------------------------------
function drawVoice(d) {
  d = d || voData();
  const chart = $("#voice-chart");
  chart.querySelectorAll("svg, .empty-state, .loading").forEach((n) => n.remove());
  $("#voice-tip").hidden = true;
  chart.style.overflow = "visible";

  const lang = VOICE.lang;
  const here = d.rows.filter((r) => r.set === lang);
  // rows: the closest to the held-out speaker first, or the widest prompt gap first
  const gapOf = (r) => r.spk - r.spk_xutt;
  const rows = here.filter((r) => r.spk_xutt != null && r.spk != null)
    .sort(VOICE.sort === "gap" ? (a, b) => gapOf(b) - gapOf(a) || a.model.localeCompare(b.model)
      : (a, b) => b.spk_xutt - a.spk_xutt || a.model.localeCompare(b.model));
  const gt = STATE.snap.rows.find((r) => r.model === VO_GT && r.task === "" && r.set === lang);
  const ceil = gt && gt.spk_xutt != null ? gt.spk_xutt : null;

  // every ITW system missing from this scope is named with its reason
  const shown = new Set(rows.map((r) => r.model));
  const missing = d.systems.filter((m) => !shown.has(m)).map((m) => {
    let why;
    if (lang === "ALL") why = `covers ${d.cover[m]}/${d.langs.length} languages — pick a language`;
    else why = here.some((r) => r.model === m) ? `no held-out score in ${lang}` : `no ${lang} results`;
    return `<b>${voEsc(sysName(m))}</b> (${why})`;
  });
  if (ceil == null) missing.push(`<b>real-speech reference</b> (no ${VO_GT} row for ${lang === "ALL" ? "all" : lang})`);
  const miss = $("#voice-missing");
  miss.hidden = !missing.length;
  miss.innerHTML = missing.length ? "not shown: " + missing.join(", ") : "";

  if (!rows.length) {
    chart.append(el("div", "empty-state", `no system has a held-out similarity for ${lang === "ALL" ? "all languages" : lang}`));
    return rows;
  }

  // a narrow chart (a phone) drops the gap texts' "prompt" word for a column heading
  const narrow = chart.clientWidth < 480;
  const names = rows.map((r) => sysName(r.model));
  const gapTxt = rows.map((r) => `${narrow ? "" : "prompt "}${voSigned(r.spk - r.spk_xutt, hwFor("spk_gap", r))}`);
  const ml = Math.max(56, labelWidth(chart, "series-lab", names) + 16);
  const mr = labelWidth(chart, "axis-txt", gapTxt.concat([narrow ? "+00.0" : "prompt +00.0"])) + 20;
  const mt = narrow ? 44 : 30, mb = 44, rowH = 24;
  const W = chartWidth(chart, 360, ml + mr);
  const plotW = W - ml - mr;
  const y0 = mt, y1 = mt + rows.length * rowH;
  const H = y1 + mb;
  const x = linMap(0, 100, ml, ml + plotW);
  const svg = newSvg(W, H);
  if (narrow) svg.append(stext("axis-txt", W - 4, 14, "prompt gap", { "text-anchor": "end", fill: R_MUT }));

  const k = tickStride(x(10) - x(0), labelWidth(chart, "axis-txt", ["100"]));
  for (let t = 0; t <= 100; t += 10) {
    svg.append(svgEl("line", { class: t === 0 ? "zero-line" : "gridline", x1: x(t), y1: y0, x2: x(t), y2: y1 }));
    if ((t / 10) % k === 0) svg.append(stext("axis-txt", x(t), y1 + 15, String(t), { "text-anchor": "middle" }));
  }
  svg.append(axisTitle(chart, ml + plotW / 2, H - 6, "speaker similarity ×100 (MECT-B2) — higher is better", W));

  // the ceiling: its label sits above the plot, left of the rule when it would run off the right
  if (ceil != null) {
    const xc = x(ceil);
    svg.append(svgEl("line", { x1: xc, y1: y0 - 6, x2: xc, y2: y1, stroke: R_GREEN, "stroke-width": 1.4, "stroke-dasharray": "4 3" }));
    const lab = `real speech (two recordings of one speaker) ${fmtCI(ceil, hwFor("spk_xutt", gt))}`;
    const w = labelWidth(chart, "axis-txt", [lab]);
    const right = xc + w + 4 > W;
    svg.append(stext("axis-txt", right ? Math.max(w, xc + 4) : xc - 4, y0 - 12, lab,
      { "text-anchor": right ? "end" : "start", fill: R_GREEN }));
  }

  rows.forEach((r, i) => {
    const yi = y0 + i * rowH + rowH / 2;
    const c = voColor(r);
    const small = r.n < VO_SMALL;
    const g = svgEl("g", small ? { opacity: 0.5 } : {});
    const xh = x(r.spk_xutt), xp = x(r.spk);
    const gap = r.spk - r.spk_xutt;
    rowBand(svg, i, ml, yi, plotW, rowH);

    g.append(svgEl("line", { x1: xh, y1: yi, x2: xp, y2: yi, stroke: R_MID, "stroke-width": 2 }));
    g.append(svgEl("circle", { cx: xp, cy: yi, r: 4.5, fill: VO_BG, stroke: c, "stroke-width": 1.6 }));
    g.append(svgEl("circle", { cx: xh, cy: yi, r: 4.5, fill: c }));
    // the held-out value on the filled dot's outer side
    const left = xh <= xp;
    g.append(stext("axis-txt", left ? xh - 9 : xh + 9, yi, fmtCI(r.spk_xutt, hwFor("spk_xutt", r)),
      { "text-anchor": left ? "end" : "start", "dominant-baseline": "middle", fill: R_MUT }));

    const lab = stext("series-lab", ml - 8, yi, names[i], { "text-anchor": "end", "dominant-baseline": "middle", fill: small ? R_MUT : R_INK });
    const note = condNote(r.model);
    if (note) { const t = svgEl("title", {}); t.textContent = note; lab.append(t); }
    g.append(lab);

    const gx = stext("axis-txt", W - 4, yi, gapTxt[i],
      { "text-anchor": "end", "dominant-baseline": "middle", fill: gap > VO_GAP_FLAG ? R_RED : R_MUT });
    if (gap > VO_GAP_FLAG) { const t = svgEl("title", {}); t.textContent = VO_GAP_NOTE; gx.append(t); }
    g.append(gx);
    svg.append(mark(g, r.model));

    // whole-row hit band over the plot (label and gap text keep their own titles)
    const band = svgEl("rect", { x: ml, y: yi - rowH / 2, width: plotW, height: rowH, fill: "transparent" });
    voBind(band, r.model, r, c);
    svg.append(band);
  });

  chart.append(svg);
  if (VOICE.pin) voFocus(VOICE.pin);
  return rows;
}

// glyph keys; the cloning-condition legend only when a shown row carries a marker
function renderVoiceLegend(rows) {
  legendKeys($("#voice-legend"), [
    { glyph: "dot", label: "held-out recording of the speaker" },
    { glyph: "ring", label: "the prompt clip" },
    LEGEND.zyphra,
    LEGEND.real("real speech: two recordings of one speaker"),
  ], rows.map((r) => r.model));
}

// ---------------------------------------------------------------------------
// Mode 2: by prompt-speaker rarity quintile
// ---------------------------------------------------------------------------
const VR_METRIC_META = {
  spk_xutt: { label: "held-out speaker similarity ×100 (MECT-B2) — higher is better", short: "held-out sim", unit: "", higher: true },
  spk: { label: "prompt speaker similarity ×100 (MECT-B2) — higher is better", short: "prompt sim", unit: "", higher: true },
  gap: { label: "prompt − held-out similarity (points) — lower is better", short: "prompt − held-out", unit: " pts", higher: false },
  wer: { label: "WER_CLIP (%) — lower is better", short: "WER", unit: "%", higher: false },
};
const VR_AXIS_NOTE = {
  train_q: "MECT-B2 cosine distance of the prompt to its 50 nearest segments of the training subsample (Q1 = the most common training voices, Q5 = the rarest)",
  knn_q: "within-language MECT-B2 k-NN cosine distance across prompts (Q1 = typical voice, Q5 = most unusual voice)",
  ac_q: "within-language acoustic extremity of the prompt's F0 median, pitch IQR and speaking rate (Q1 = typical, Q5 = extreme)",
};

// every system (and the reference) the rarity scope leaves out, with its reason
function voRarityMissing(vr, lang, shown) {
  const cover = {};
  Object.values(vr.bylang || {}).forEach((rs) => rs.forEach((r) => {
    if (sysShown(r.model)) cover[r.model] = (cover[r.model] || 0) + 1;
  }));
  const missing = Object.keys(cover).sort().filter((m) => !shown.has(m)).map((m) => {
    const why = lang === "ALL" ? `covers ${cover[m]}/${vr.meta.n_langs} languages — pick a language`
      : `no rarity readout in ${lang}`;
    return `<b>${voEsc(sysName(m))}</b> (${why})`;
  });
  if (!shown.has(VO_GT)) missing.push(`<b>real-speech reference</b> (none for ${lang === "ALL" ? "all" : lang})`);
  const miss = $("#voice-missing");
  miss.hidden = !missing.length;
  miss.innerHTML = missing.length ? "not shown: " + missing.join(", ") : "";
}

async function renderVoiceRarity() {
  const chart = $("#voice-chart");
  chart.querySelectorAll("svg, .empty-state, .loading").forEach((n) => n.remove());
  $("#voice-tip").hidden = true;
  $("#voice-missing").hidden = true;
  $("#voice-legend").innerHTML = "";

  const ok = await ensureVoiceRarity();
  if (!ok) {
    chart.append(el("div", "empty-state", "No speaker-rarity data available."));
    $("#voice-source").innerHTML = "";
    return;
  }
  const vr = VOICE_RAR.data;
  if (!vr.axes.some((a) => a.key === VOICE.axis)) {
    VOICE.axis = vr.axes[0].key;
    bindVoiceControls();
  }
  const lang = VOICE.lang;
  const series = ((lang === "ALL" ? vr.series : (vr.bylang && vr.bylang[lang])) || []).filter((r) => sysShown(r.model));
  const gtObj = (vr.gt && (lang === "ALL" ? vr.gt.ALL : vr.gt[lang])) || null;
  const mKey = VOICE.metric;
  const mMeta = VR_METRIC_META[mKey] || VR_METRIC_META.spk_xutt;
  const scope = lang === "ALL" ? `macro over ${vr.meta.n_langs} ${setLabel(VO_TASK)} languages` : lang;
  const qLabs = vr.quintiles;

  $("#voice-title").textContent = "Voice cloning across speaker rarity";
  $("#voice-note").textContent =
    `Prompts split into quintiles of ${VR_AXIS_NOTE[VOICE.axis] || VOICE.axis} (${scope}). ` +
    `One dot = a system's mean ${mMeta.short} over the prompts of one quintile; the line joins its quintiles; ` +
    `bars on highlighted lines = bootstrap 95% CI. Orange = Zyphra systems, blue / gold = best / worst other system at Q5, ` +
    `dashed green = real speech (two recordings of one speaker). Click a legend chip to toggle a system.`;

  const allSeries = series.slice();
  if (gtObj && gtObj[VOICE.axis] && gtObj[VOICE.axis].bins.some((b) => b[mKey] != null)) {
    allSeries.push({ model: VO_GT, n: gtObj[VOICE.axis].bins.reduce((s, b) => s + (b.n || 0), 0),
                     n_langs: lang === "ALL" ? vr.meta.n_langs : 1, axes: gtObj, _gt: true });
  }
  voRarityMissing(vr, lang, new Set(allSeries.map((r) => r.model)));
  const visible = allSeries.filter((r) => !VOICE.hidden.has(r.model));
  const voName = (r) => sysName(r.model);

  // real speech green, Zyphra systems orange, then the best / worst other system at Q5
  const emph = new Map();
  visible.forEach((r) => {
    if (isRealSpeech(r.model) || isZyphra(r.model)) emph.set(r.model, sysColor(r.model));
  });
  const scoreOf = (r) => {
    const b = ((r.axes[VOICE.axis] || {}).bins || [])[4];
    return b && b[mKey] != null ? b[mKey] : (mMeta.higher ? -1e9 : 1e9);
  };
  const rest = visible.filter((r) => !emph.has(r.model))
    .sort((a, b) => (mMeta.higher ? scoreOf(b) - scoreOf(a) : scoreOf(a) - scoreOf(b)));
  if (rest.length) emph.set(rest[0].model, R_BLUE);
  if (rest.length > 1) emph.set(rest[rest.length - 1].model, R_GOLD);

  const H = 440, ml = 56, mt = 18, mb = 54;
  const mr = Math.max(148, labelWidth(chart, "series-lab", visible.filter((r) => emph.has(r.model)).map(voName)) + 16);
  const W = chartWidth(chart, 400, ml + mr);
  const plotW = W - ml - mr, plotH = H - mt - mb;
  const svg = newSvg(W, H);

  if (!visible.length) {
    svg.append(stext("axis-lab", W / 2, H / 2,
      allSeries.length ? "all series hidden — restore one from the legend" : `no rarity readout for ${lang === "ALL" ? "all languages" : lang}`,
      { "text-anchor": "middle" }));
    chart.append(svg);
    renderVoiceRarityLegend(allSeries, emph, voName);
    return;
  }

  const vals = [];
  visible.forEach((r) => ((r.axes[VOICE.axis] || {}).bins || []).forEach((b) => {
    if (b[mKey] != null) vals.push(b[mKey]);
  }));
  if (!vals.length) {
    svg.append(stext("axis-lab", W / 2, H / 2, `no ${mMeta.short} values for this selection`, { "text-anchor": "middle" }));
    chart.append(svg);
    renderVoiceRarityLegend(allSeries, emph, voName);
    return;
  }

  const rawMin = Math.min(...vals), rawMax = Math.max(...vals);
  const span = Math.max(5, rawMax - rawMin);
  const step = niceStep(span);
  const isSim = mKey === "spk_xutt" || mKey === "spk";
  const yLo = mKey === "wer" ? 0
    : Math.max(isSim ? 0 : -Infinity, Math.floor((rawMin - span * 0.1) / step) * step);
  const yHi = isSim
    ? Math.min(100, Math.ceil((rawMax + span * 0.1) / step) * step)
    : Math.ceil((rawMax + span * 0.1) / step) * step;

  const X = (i) => ml + (i / 4) * plotW;
  const Y = linMap(yLo, yHi, mt + plotH, mt);

  // owid: no rotated y-title — the unit rides the top tick, the metric is the x-axis title
  for (let t = yLo; t <= yHi + 1e-6; t += step) {
    svg.append(svgEl("line", { class: Math.abs(t) < 1e-6 ? "zero-line" : "gridline", x1: ml, y1: Y(t), x2: ml + plotW, y2: Y(t) }));
    svg.append(stext("axis-txt", ml - 8, Y(t) + 3,
      Math.abs(t - yHi) < 1e-6 ? `${Math.round(t)}${mMeta.unit}` : String(Math.round(t)), { "text-anchor": "end" }));
  }
  qLabs.forEach((ql, i) => {
    svg.append(stext("axis-txt", X(i), mt + plotH + 16, ql, { "text-anchor": "middle" }));
  });
  svg.append(axisTitle(chart, ml + plotW / 2, H - 8, `${mMeta.label}, by prompt-speaker rarity quintile`, W));

  const drawOne = (r, col, isEmph) => {
    const ax = r.axes[VOICE.axis];
    if (!ax || !ax.bins) return;
    const pts = [];
    ax.bins.forEach((b, i) => {
      if (b[mKey] != null) pts.push({ i, b, x: X(i), y: Y(b[mKey]) });
    });
    if (!pts.length) return;
    const dPath = pts.map((p, j) => `${j ? "L" : "M"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
    const attrs = { class: "trace", d: dPath, stroke: col, "stroke-width": isEmph ? 2.2 : 1.15 };
    if (r._gt) attrs["stroke-dasharray"] = "5 4";
    mark(svg.appendChild(svgEl("path", attrs)), r.model, true);

    // Q5 − Q1 of two independent bins: hw = √(hw_Q1² + hw_Q5²); each bin at its own CI
    const binHw = (b) => ciHw(b[mKey + "_ci"]);
    const dq = (ax.delta_q5_q1 || {})[mKey];
    const ends = ax.bins.filter((b) => b[mKey] != null);
    const dqHw = ends.length > 1 && binHw(ends[0]) != null && binHw(ends[ends.length - 1]) != null
      ? Math.hypot(binHw(ends[0]), binHw(ends[ends.length - 1])) : null;
    const dqTxt = dq != null ? `Q5 − Q1: <b>${dq >= 0 ? "+" : ""}${fmtCI(dq, dqHw, 1)}${mMeta.unit}</b>` : "";
    const disp = voName(r);
    const first = pts[0], last = pts[pts.length - 1];
    const baseTip = `<span class="sw" style="background:${col}"></span><b>${voEsc(disp)}</b> · ${voEsc(scope)}<br>` +
      `${qLabs[first.i]} <b>${fmtCI(first.b[mKey], binHw(first.b), 1)}${mMeta.unit}</b> → ${qLabs[last.i]} <b>${fmtCI(last.b[mKey], binHw(last.b), 1)}${mMeta.unit}</b>` +
      (dqTxt ? `<br>${dqTxt}` : "") +
      `<br><span class="meta">n ${r.n.toLocaleString()} utterances</span>`;
    voHit(svg, dPath, r.model, Object.assign({}, r, { _tip: baseTip }), col);

    pts.forEach((p) => {
      const ci = p.b[mKey + "_ci"];
      if (isEmph && ci) {
        mark(svg.appendChild(svgEl("line", {
          x1: p.x, y1: Y(Math.min(yHi, ci[1])), x2: p.x, y2: Y(Math.max(yLo, ci[0])),
          stroke: col, "stroke-opacity": 0.4, "stroke-width": 1.6,
        })), r.model);
      }
      const dot = mark(svg.appendChild(svgEl("circle", {
        class: "dot", cx: p.x, cy: p.y, r: isEmph ? 3.5 : 2.3, fill: col,
      })), r.model);
      const bTip = `<span class="sw" style="background:${col}"></span><b>${voEsc(disp)}</b> · ${voEsc(qLabs[p.i])}<br>` +
        `${mMeta.short} <b>${fmtCI(p.b[mKey], ciHw(ci), 1)}${mMeta.unit}</b>` +
        (ci ? ` · 95% CI [${fmtIv(ci, ciHw(ci), ", ")}]` : "") +
        (dqTxt ? `<br>${dqTxt}` : "") +
        `<br><span class="meta">n ${(p.b.n || 0).toLocaleString()} · mean rarity ${p.b.mean_rarity != null ? p.b.mean_rarity.toFixed(3) : "—"}</span>`;
      voBind(dot, r.model, Object.assign({}, r, { _tip: bTip }), col);
    });
    if (isEmph) endLabels.push({ x: last.x + 8, y: last.y + 3, disp, col, model: r.model });
  };

  const endLabels = [];
  visible.forEach((r) => { if (!emph.has(r.model)) drawOne(r, R_BUNDLE, false); });
  emph.forEach((col, model) => {
    const r = visible.find((s) => s.model === model);
    if (r) drawOne(r, col, true);
  });
  // end-of-line labels: keep 12px between neighbours so converging lines stay readable
  endLabels.sort((a, b) => a.y - b.y);
  endLabels.forEach((l, i) => { if (i && l.y - endLabels[i - 1].y < 12) l.y = endLabels[i - 1].y + 12; });
  for (let i = endLabels.length - 1; i >= 0; i--)   // …and never below the plot
    endLabels[i].y = Math.min(endLabels[i].y, i === endLabels.length - 1 ? mt + plotH - 2 : endLabels[i + 1].y - 12);
  endLabels.forEach((l) => mark(svg.appendChild(stext("series-lab", l.x, l.y, l.disp, { fill: l.col })), l.model));

  chart.append(svg);
  renderVoiceRarityLegend(allSeries, emph, voName);
  if (VOICE.pin) voFocus(VOICE.pin);

  const tb = (vr.meta && vr.meta.train_bank) || {};
  const bankNote = tb.available
    ? `training rarity against ${(tb.n_sampled || 0).toLocaleString()} MECT-B2 embeddings sampled across the training subsample`
    : "no training-rarity axis (training embeddings unavailable)";
  $("#voice-source").innerHTML =
    `<span><b>Data:</b> ZTTS3-Eval · voice_rarity.json (${voEsc(vr.generated)}) · ${voEsc(bankNote)} · ` +
    `quintiles within each language over ${(vr.meta.n_prompts || 0).toLocaleString()} prompts; "all languages" = macro over ` +
    `the ${vr.meta.n_langs} languages every shown system covers · seeded bootstrap 95% CIs.</span>` +
    `<span class="lic">CC BY</span>`;
}

function renderVoiceRarityLegend(allSeries, emph, voName) {
  const box = $("#voice-legend");
  box.innerHTML = "";
  allSeries.forEach((r) => {
    const hidden = VOICE.hidden.has(r.model);
    const col = emph.get(r.model) || R_MID;
    const item = el("div", "leg-item" + (hidden ? " off" : ""));
    const sw = el("span", "swatch");
    sw.style.background = col; sw.style.color = col;
    item.append(sw, el("span", "", voName(r)));
    item.onclick = () => {
      if (hidden) VOICE.hidden.delete(r.model); else VOICE.hidden.add(r.model);
      window.renderVoice();
    };
    if (!hidden) {
      item.addEventListener("mouseenter", () => voFocus(r.model));
      item.addEventListener("mouseleave", () => voFocus(VOICE.pin));
    }
    box.append(item);
  });
  const cond = condLegendFor(allSeries.map((r) => r.model));
  if (cond) box.append(el("span", "leg-key leg-cond", cond));
}

bindChartResize("#voice-chart", "voice", () => !!(STATE.snap && STATE.snap.rows), () => window.renderVoice());

// the address: vmode = overview / rarity, vsort = the overview's row order, vlang (the
// macro rows when absent), vaxis / vmetric = the rarity plate's axis and metric
urlSeg("voice", "vmode", "#voice-mode-seg", "vm", VOICE, "mode", "overview");
urlSeg("voice", "vsort", "#voice-sort-seg", "vs", VOICE, "sort", "heldout");
urlState("voice", "vlang", () => (VOICE.lang === "ALL" ? null : VOICE.lang),
  (v) => { const l = v || "ALL"; if (l !== VOICE.lang) { VOICE.lang = l; VOICE.pin = null; } });
urlSeg("voice", "vaxis", "#voice-rarity-axis", "ax", VOICE, "axis", "train_q");
urlSeg("voice", "vmetric", "#voice-rarity-metric", "vm", VOICE, "metric", "spk_xutt");

bindChartDrawer("#voice-chart", (sys) => {
  const lang = (VOICE && VOICE.lang && VOICE.lang !== "ALL") ? VOICE.lang : "en";
  return [sys, "in-the-wild", lang];
});
