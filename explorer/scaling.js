/* ============================================================
   ZTTS3 · Eval — same-recipe scaling trajectories & codec floors
   Reads /api/scaling (scaling.json, scripts/results_doc/build_scaling.py).
   Modes:
     - multiples : Tufte small multiples grouped by domain (≥2 measured pts)
     - table     : arm-to-arm delta table + pairwise Guttman order violations
     - quanta    : per-skill acquisition staircase of the quanta probes (build_quanta.py)
     - codec     : unified GT -> all measured codecs -> TTS models per slice
   Depends on app.js globals ($, $$, el, svgEl, cleanName, labelWidth) and
   chart_common.js.
   ============================================================ */
"use strict";


const SC_Q_STATE = {
  source: "gen",      // "gen" | "probe"
  status: "rising",   // "rising" | "active" | "stuck" | "before" | "all"
  family: "all",
};

// Map any scaling metric key + system to [task, lang] for openDrawer(system, task, lang)
function scMetricTarget(key, system) {
  if (!key) return ["in-the-wild", "en"];
  const k = String(key);
  if (k.startsWith("clean_mini_")) return ["clean_mini", "en"];
  if (k.startsWith("itw_mini_")) return ["in-the-wild_mini", "en"];
  const famMap = {
    fam_nsw_hard_en: "nsw_hard_clean",
    fam_repetition_hard_en: "repetition_hard_clean",
    fam_norm_hard_en: "norm_hard_clean",
    fam_homograph_hard_en: "homograph_hard_clean",
    fam_irregular_hard_en: "irregular_hard_clean",
    fam_norm_tail_en: "norm_tail_clean",
    fam_nsw_units_en: "nsw_units_clean",
    fam_nsw_magnitude_en: "nsw_magnitude_clean",
    fam_nsw_money_en: "nsw_money_clean",
    fam_lengthsweep_hard_en: "lengthsweep_hard_clean",
    fam_lengthsweep_hard_voice_en: "lengthsweep_hard_clean",
    fam_stream_intact_en: "stream_clean",
    fam_stream_long_joins_pm_en: "stream_clean",
    fam_duet_pass_en: "duet_clean",
    fam_duet_turn_attr_en: "duet_clean",
    fam_pauses_pass_en: "pauses_clean",
    fam_pauses_mark_hit_en: "pauses_clean",
    fam_pauses_control_en: "pauses_clean",
    fam_instruct_en: "instruct_clean",
    fam_instruct_v2_en: "instruct_v2_clean",
    fam_instruct_v2_cloned_en: "instruct_v2_clean",
    fam_instruct_v2_vd_en: "instruct_v2_clean",
    fam_punctprosody_v2_en: "punctprosody_v2_clean",
    fam_punctprosody_v2_comma_en: "punctprosody_v2_clean",
    fam_pseudoword_v2_en: "pseudoword_v2_clean",
    fam_reading_en_mean: "nsw_clean",
    fam_disc_en_mean: "nsw_clean",
    pair_homograph_delta_cb0_win: "homograph_clean",
    pair_homograph_acc_cb0_win: "homograph_clean",
    pair_irregular_delta_cb0_win: "irregular_clean",
    pair_irregular_acc_cb0_win: "irregular_clean",
    pair_norm_delta_cb0_win: "norm_clean",
    pair_norm_acc_cb0_win: "norm_clean",
    pair_magnitude_delta_cb0_win: "nsw_magnitude_clean",
    pair_magnitude_acc_cb0_win: "nsw_magnitude_clean",
    pair_unit_delta_cb0_win: "nsw_units_clean",
    pair_unit_acc_cb0_win: "nsw_units_clean",
  };
  if (famMap[k]) return [famMap[k], "en"];
  const discM = k.match(/^fam_([a-z0-9_]+)_disc_en$/);
  if (discM) return [`${discM[1]}_clean`, "en"];
  const isFinalStep = typeof system === "string" && system.startsWith("zonos3-final-step");
  if (k.startsWith("clean_")) return [isFinalStep ? "clean_mini" : "clean", "en"];
  return [isFinalStep ? "in-the-wild_mini" : "in-the-wild", "en"];
}

const SCALE = {
  data: null,
  examples: null,
  exTrend: "all",     // "all" | "improved" | "flat" | "regressed"
  armId: null,
  mode: "multiples",  // "multiples" | "examples" | "table" | "quanta" | "codec"
  codecSlice: 0,
};

const scEsc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const SC_ARM_PILL = {
  qwen3_tts_params: "Qwen3 0.6B → 1.7B",
  zonos3_train_steps: "Zonos3 steps (15k→60k)",
  zonos3_rl_posttrain: "Zonos3 post-train (RL)",
  zonos3_mini_cond: "Zonos3 Mini cond.",
};
const scArmPill = (a) => SC_ARM_PILL[a.id] || a.label;
const scShortPt = (s) => String(s || "")
  .replace(/\s*\((ref|release)\)$/i, "")
  .replace("R4-Win-Shortfix", "R4-SF")
  .replace("Mini base", "Mini");

const SC_GROUPS = [
  { key: "board", label: "Board & capability indices", groups: new Set(["index", "board"]) },
  { key: "tail", label: "Frequency frontier & reliability", groups: new Set(["frequency", "reliability"]) },
  { key: "voice", label: "Voice rarity & reading families", groups: new Set(["voice", "families", "discreteness", "families_disc"]) },
  { key: "lik", label: "Teacher-forced likelihood & probes (EN)", groups: new Set(["likelihood", "probes", "quanta"]) },
];

// an arm is offered only once it has a scored checkpoint
const scMeasured = (a) => !!(a.points && a.points.some((p) => p.metrics && Object.values(p.metrics).some((v) => v != null)));
function scVisibleArms(d) {
  return (d.arms || []).filter(scMeasured);
}

// a core set (or its _mini panel) by setLabel: "Clean (FLEURS-R) mini"
const scSetLabel = (t) => setLabel(t.replace(/_mini$/, "")) + (t.endsWith("_mini") ? " mini" : "");
// one chip per (set, language) slice of the codec floors, Clean first
function scCodecSlices(floors) {
  const byKey = new Map();
  (floors || []).forEach((f) => {
    const key = `${f.task}|${f.lang}`;
    if (!byKey.has(key)) {
      byKey.set(key, { key, task: f.task, lang: f.lang, label: `${scSetLabel(f.task)} · ${f.lang}`, codecs: [] });
    }
    byKey.get(key).codecs.push(f);
  });
  const setIdx = (t) => { const i = SET_ORDER.indexOf(t); return i < 0 ? 99 : i; };
  return Array.from(byKey.values()).sort((a, b) => setIdx(a.task) - setIdx(b.task) || a.lang.localeCompare(b.lang));
}

function ensureScaling() {
  return ensureCache(SCALE, "/api/scaling", (d) => !!(d && d.arms && d.arms.length));
}
const SCALE_EX_CACHE = { data: null };
function ensureScalingExamples() {
  return ensureCache(SCALE_EX_CACHE, "/api/scaling_examples", (d) => !!(d && Array.isArray(d.examples)));
}
// the arm the view opens on: the first visible one
const scDefaultArm = (d) => (scVisibleArms(d)[0] || d.arms[0]).id;

let _scBound = false;
function bindScaleControls() {
  $$("#scale-mode-seg button").forEach((b) => b.classList.toggle("on", b.dataset.sm === SCALE.mode));
  if (_scBound) return;
  _scBound = true;
  $$("#scale-mode-seg button").forEach((b) => {
    b.onclick = () => { SCALE.mode = b.dataset.sm; syncUrl(); window.renderScaling(); };
  });
}

function drawScalePills(d) {
  const box = $("#scale-arms");
  box.innerHTML = "";
  box.hidden = false;
  let miss = $("#scale-arms-missing");
  if (!miss) { miss = el("p", "chart-missing"); miss.id = "scale-arms-missing"; box.after(miss); }
  const unmeasured = SCALE.mode === "codec" ? [] : (d.arms || []).filter((a) => !scMeasured(a));
  miss.hidden = !unmeasured.length;
  miss.innerHTML = "";
  if (unmeasured.length)
    miss.append(el("b", null, "not shown: "), unmeasured.map((a) => `${a.label} (no scored checkpoint yet)`).join(", "));
  if (SCALE.mode === "codec") {
    const slices = scCodecSlices(d.codec_floors || []);
    box.hidden = !slices.length;
    slices.forEach((sl, idx) => {
      const on = idx === Math.min(SCALE.codecSlice, slices.length - 1);
      const b = el("button", "lang-chip" + (on ? " on" : ""), sl.label);
      b.type = "button";
      b.title = `${sl.codecs.length} measured codec${sl.codecs.length === 1 ? "" : "s"} on ${sl.task}/${sl.lang}`;
      b.setAttribute("aria-pressed", String(on));
      b.onclick = () => {
        if (SCALE.codecSlice === idx) return;
        SCALE.codecSlice = idx;
        syncUrl();
        window.renderScaling();
      };
      box.append(b);
    });
    revealChip(box);
    return;
  }
  const vis = scVisibleArms(d);
  if (vis.length <= 1) { box.hidden = true; return; }
  vis.forEach((a) => {
    const on = a.id === SCALE.armId;
    const b = el("button", "lang-chip" + (on ? " on" : ""), scArmPill(a));
    b.type = "button";
    b.title = a.label;
    b.setAttribute("aria-pressed", String(on));
    b.onclick = () => {
      if (SCALE.armId === a.id) return;
      SCALE.armId = a.id;
      syncUrl();
      window.renderScaling();
    };
    box.append(b);
  });
  revealChip(box);
}

// A value at the decimals of its 95% interval where one is known: the indices' 90% CIs
// (point.extra, build_capability_index CI_LEVEL) rescaled to 95%, and the board metrics
// through the snapshot's In-The-Wild ALL row of the point's system (chart_common hwFor).
// The other metrics carry no interval here and print with their unit's decimals (SC_DEC;
// "" is an index on a 0–100 scale except the ICC, a 0–1 correlation).
const SC_DEC = { "": 1, "%": 2, "×100": 1, "1–5": 2, log10: 3, pp: 2, edits: 1, "pp/10s": 2, pts: 1, nats: 3, skills: 0 };
const scDec = (m) => (m.key === "disc_icc_mean" ? 3 : SC_DEC[m.unit] != null ? SC_DEC[m.unit] : 2);
const SC_CI_KEY = { capability_index: "capability_ci", prosody_index: "prosody_ci", reading_index: "reading_ci" };
const SC_ROW_KEY = { itw_wer: "wer", itw_spk_xutt: "spk_xutt", itw_mos: "sota_mos" };
function scPointHw(p, m) {
  if (!p) return null;
  if (SC_CI_KEY[m.key]) {
    const ci = p.extra && p.extra[SC_CI_KEY[m.key]];
    return ci ? ciHw(ci) * 1.96 / 1.6449 : null;
  }
  const k = SC_ROW_KEY[m.key];
  if (!k || !STATE.snap) return null;
  return hwFor(k, STATE.snap.rows.find((r) => r.model === p.system && r.task === "in-the-wild" && r.set === "ALL"));
}
function fmtScVal(v, m, hw) {
  if (v == null || isNaN(v)) return "—";
  return fmtCI(v, hw, scDec(m));
}

// a difference that prints as zero at its decimals (or is 0): "±0.0 … unchanged", never a
// signed zero that reads as a direction
const scZero = (dObj, m, hw) => dObj.delta === 0 || !/[1-9]/.test(fmtCI(Math.abs(dObj.delta), hw, scDec(m)));
// a difference: explicit sign (+/−, ± for one that prints as zero), at the decimals of hw
// (√ of the two ends' hw²), else the metric's; its unit (a % difference is in pp)
function fmtScDelta(dObj, m, hw) {
  if (!dObj || dObj.delta == null) return "—";
  const sign = scZero(dObj, m, hw) ? "±" : dObj.delta > 0 ? "+" : "−";
  const unit = m.unit === "%" ? "pp" : ["", "×100", "1–5"].includes(m.unit) ? "" : m.unit;
  return `${sign}${fmtCI(Math.abs(dObj.delta), hw, scDec(m))}${unit ? " " + unit : ""}`;
}
// hw of an arm's last − first checkpoint on m
function scDeltaHw(arm, m) {
  const pts = arm.points.filter((p) => p.metrics[m.key] != null);
  if (pts.length < 2) return null;
  const a = scPointHw(pts[0], m), b = scPointHw(pts[pts.length - 1], m);
  return a != null && b != null ? Math.hypot(a, b) : null;
}

window.renderScaling = async function () {
  bindScaleControls();
  const chart = $("#scale-chart");
  const ok = await ensureScaling();
  if (!ok) {
    chart.innerHTML = `<div class="loading">No scaling data available.</div>`;
    $("#scale-source").innerHTML = "";
    return;
  }
  const d = SCALE.data;
  if (!scVisibleArms(d).some((a) => a.id === SCALE.armId)) SCALE.armId = scDefaultArm(d);
  drawScalePills(d);
  const vis = scVisibleArms(d);
  const arm = vis.find((a) => a.id === SCALE.armId) || vis[0] || d.arms[0];
  const slices = scCodecSlices(d.codec_floors || []);
  const curSlice = slices[Math.min(SCALE.codecSlice, Math.max(0, slices.length - 1))];
  chart.style.overflow = "visible";
  $("#scale-legend").innerHTML = "";

  if (SCALE.mode === "codec") {
    $("#scale-title").textContent = curSlice
      ? `Codec floor — ${curSlice.label}`
      : "Codec floor — neural audio tokenizer resynthesis";
    $("#scale-note").textContent =
      "Real speech vs encode → decode codec round-trips (no TTS LM) vs full TTS models on the exact same benchmark slice. " +
      "Separates irreducible tokenizer distortion from language-model errors.";
    drawScaleCodec(chart, slices);
  } else if (arm.status === "planned" || !arm.points.length) {
    $("#scale-title").textContent = `Scaling — ${arm.label}`;
    $("#scale-note").textContent = arm.notes || "Controlled same-recipe trajectory.";
    chart.innerHTML = `<div class="empty-state"><b>${scEsc(arm.label)}</b> — no scored points yet.</div>`;
  } else if (SCALE.mode === "quanta") {
    $("#scale-title").textContent = `Quanta probes — ${arm.label}`;
    $("#scale-note").textContent = "One row per narrow skill (a minimal-pair probe set: the same sentence read right and wrong by Kokoro, " +
      "scored teacher-forced). Cell = share of its pairs whose correct reading the checkpoint finds likelier, over equal-length " +
      "windows from the target's start (first codebook); " +
      "rows ordered by when the skill switches on.";
    drawScaleQuanta(chart, arm);
  } else if (SCALE.mode === "examples") {
    $("#scale-title").textContent = `Scaling examples — ${arm.label}`;
    $("#scale-note").textContent =
      "One concrete early-vs-late audio example for each generation set on the overview: an improvement flip where the set improved, " +
      "a regression flip where it worsened, or a persistent failure where it stayed flat.";
    drawScaleExamples(chart);
  } else if (SCALE.mode === "multiples") {
    $("#scale-title").textContent = `Scaling — ${arm.label}`;
    $("#scale-note").textContent = `${arm.recipe}. ${arm.notes || ""} Each card: one metric along the arm; dot = one checkpoint; badge = last − first point, "better"/"worse" by the metric's direction.`;
    drawScaleMultiples(chart, arm, d.metric_catalog || []);
  } else {
    $("#scale-title").textContent = `Scaling — ${arm.label}`;
    $("#scale-note").textContent = `${arm.recipe}. Same-recipe metrics across ${arm.points.length} checkpoints (hover headers for full system IDs); last column = last − first checkpoint, "better"/"worse" by the metric's direction.`;
    drawScaleTable(chart, arm, d.metric_catalog || []);
  }

  $("#scale-source").innerHTML =
    `<span><b>Data:</b> scaling.json (build_scaling.py): the arms of assets/scaling_arms.json joined with the capability_index, results_snapshot, frequency, reliability, voice_rarity, families, likelihood and quanta payloads</span>` +
    `<span class="lic">CC BY</span>`;
};

// "+1.23 pp better" / "−0.40 worse" / "±0.0 unchanged": the metric's direction decides the word
const scDeltaText = (dObj, m, hw) => (!dObj || dObj.delta == null ? "" :
  `${fmtScDelta(dObj, m, hw)} ${scZero(dObj, m, hw) ? "unchanged" : dObj.improved ? "better" : "worse"}`);
const scDeltaCol = (dObj, m, hw) => (dObj && dObj.delta != null && !scZero(dObj, m, hw) && dObj.improved ? R_INK : R_MUT);

// missing-data line: "not shown: <label> (<reason>), …"
function scNotShown(names, reason) {
  return el("p", "chart-missing", `not shown: ${names.map((n) => `${n} (${reason})`).join(", ")}`);
}

function drawScaleMultiples(chart, arm, catalog) {
  chart.innerHTML = "";
  // one checkpoint read across every card: hovering a card's plot draws a cursor at the
  // nearest checkpoint in each card that has it (scCursor)
  const cursorEl = el("p", "scale-cursor", SC_CURSOR_HINT);
  chart.append(cursorEl);
  const cards = [];
  const scoredCount = (m) => arm.points.filter((p) => p.metrics && p.metrics[m.key] != null).length;
  const active = catalog.filter((m) => scoredCount(m) >= 2);
  const singleOnly = catalog.filter((m) => scoredCount(m) === 1);
  if (!active.length) {
    chart.innerHTML = `<div class="empty-state">No metrics scored on at least two points of this arm yet.</div>`;
    return;
  }

  SC_GROUPS.forEach((grp) => {
    const items = active.filter((m) => grp.groups.has(m.group));
    if (!items.length) return;
    const sec = el("div", "scale-group");
    if (active.length > 6) sec.append(el("div", "scale-group-head", grp.label));
    const grid = el("div", "scale-grid");

    items.forEach((m) => {
      const pts = arm.points.map((p, idx) => ({
        idx, label: p.label, system: p.system, val: p.metrics[m.key],
      })).filter((p) => p.val != null);
      const dObj = arm.deltas && arm.deltas[m.key];

      const card = el("div", "scale-card");
      const head = el("div", "scale-card-head");
      const title = el("span", "scale-card-title", m.label);
      const hw = scDeltaHw(arm, m);
      const badge = el("span", "scale-card-delta", scDeltaText(dObj, m, hw));
      badge.style.color = scDeltaCol(dObj, m, hw);
      head.append(title, badge);
      card.append(head);

      const subTxt = `${m.unit ? m.unit + " · " : ""}${m.low ? "lower is better" : "higher is better"}${pts.length < arm.points.length ? ` · ${pts.length}/${arm.points.length} checkpoints` : ""}`;
      card.append(el("div", "scale-card-sub", subTxt));

      const W = 216, H = 76, ml = 24, mr = 24, mt = 18, mb = 20;
      const vals = pts.map((p) => p.val);
      const vmin = Math.min(...vals), vmax = Math.max(...vals);
      const pad = Math.max(Math.abs(vmax - vmin) * 0.3, Math.abs(vmax) * 0.03, 0.05);
      const y0 = vmin - pad, y1 = vmax + pad;
      const x = linMap(0, Math.max(1, pts.length - 1), ml, W - mr);
      const y = linMap(y0, y1, H - mb, mt);
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "xMidYMid meet" });

      const lineCol = arm.points.every((p) => p.system.startsWith("zonos")) ? R_RED : R_PRIMARY;
      if (pts.length > 1) {
        const pathD = pts.map((p, i) => `${i ? "L" : "M"}${x(i)} ${y(p.val)}`).join("");
        svg.append(svgEl("path", { d: pathD, fill: "none", stroke: lineCol, "stroke-width": 2.1 }));
      }
      const dense = pts.length > 2;
      pts.forEach((p, i) => {
        const cx = x(i), cy = y(p.val);
        const isEnd = i === 0 || i === pts.length - 1;
        const dot = svgEl("circle", { cx, cy, r: isEnd ? 3.8 : 3.0, fill: sysColor(p.system) });
        const tt = svgEl("title", {});
        const pv = fmtScVal(p.val, m, scPointHw(arm.points[p.idx], m));
        tt.textContent = `${p.label} (${sysName(p.system)}): ${pv}${m.unit ? " " + m.unit : ""}`;
        dot.append(tt);
        svg.append(dot);
        if (!dense || isEnd) {
          svg.append(stext("axis-txt", cx, cy - 8, pv, {
            "text-anchor": i === 0 && dense ? "start" : i === pts.length - 1 && dense ? "end" : "middle",
            fill: R_INK, "font-weight": "500",
          }));
        }
        const showX = !dense || isEnd || (pts.length >= 5 && i === Math.floor(pts.length / 2));
        if (showX) {
          svg.append(stext("axis-txt", cx, H - 4, dense ? scShortPt(p.label) : p.label, {
            "text-anchor": i === 0 && dense ? "start" : i === pts.length - 1 && dense ? "end" : "middle",
            fill: R_MUT,
          }));
        }
      });
      // the cursor's hit area: the plot, a little wider than its outer points
      const hit = svgEl("rect", { x: ml - 8, y: 0, width: W - ml - mr + 16, height: H, fill: "transparent" });
      const nearest = (ev) => {
        const pt = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(svg.getScreenCTM().inverse());
        let j = 0;
        pts.forEach((p, i) => { if (Math.abs(x(i) - pt.x) < Math.abs(x(j) - pt.x)) j = i; });
        return pts[j];
      };
      hit.style.cursor = "pointer";
      hit.addEventListener("mousemove", (ev) => scCursor(cards, nearest(ev).system, cursorEl));
      hit.addEventListener("click", (ev) => {
        const p = nearest(ev);
        scCursor(cards, p.system, cursorEl);
        const [task, lang] = scMetricTarget(m.key, p.system);
        if (typeof openDrawer === "function") openDrawer(p.system, task, lang);
      });
      hit.addEventListener("mouseleave", () => scCursor(cards, null, cursorEl));
      svg.append(hit);
      cards.push({ svg, pts, x, y, m, arm, W, H, ml, mr, mt, mb });
      card.append(svg);
      grid.append(card);
    });
    sec.append(grid);
    chart.append(sec);
  });

  if (singleOnly.length)
    chart.append(scNotShown(singleOnly.map((m) => m.label), "scored on one checkpoint only"));
  const leg = $("#scale-legend");
  const models = arm.points.map((p) => p.system);
  legendKeys(leg, [
    ...(models.some(isZyphra) ? [LEGEND.zyphra] : []),
    ...(models.some((s) => !isZyphra(s)) ? [{ glyph: "dot", color: R_PRIMARY, label: "other system" }] : []),
    { glyph: "line", color: R_MID, label: "one checkpoint per dot, in arm order (hover: system)" },
  ], models);

  if (arm.order_violations && arm.order_violations.length) {
    const vBox = el("div", "");
    vBox.style.marginTop = "22px";
    const rows = arm.order_violations.map((v) =>
      `<tr><td class="lead">${scEsc(v.family)} (${scEsc(v.lang)})</td><td>${fmtCI(v.pass_a, binomHw(v.pass_a, v.n), 1)}% → ${fmtCI(v.pass_b, binomHw(v.pass_b, v.n), 1)}% (${v.delta_pass > 0 ? "+" : v.delta_pass < 0 ? "−" : "±"}${fmtCI(Math.abs(v.delta_pass), ciHw(v.delta_ci), 1)} pp)</td>` +
      `<td><b>${fmtCI(v.guttman_violation, ciHw(v.guttman_ci), 1)}%</b></td><td>${fmtCI(v.hard_regression, ciHw(v.hard_regression_ci), 2)}%</td><td>n=${v.n}</td></tr>`
    ).join("");
    vBox.innerHTML =
      `<h3 class="fam-sub">Discreteness / order violations along ${scEsc(arm.label)}</h3>` +
      `<p class="bins-note">Share of discordant items where the base point succeeded and the upgraded point failed (0% under strict nesting).</p>` +
      `<div class="board-wrap"><table class="board static-tbl"><thead><tr>` +
      `<th class="lead">family</th><th>pass@1 transition</th><th>Guttman viol.</th><th>hard regression</th><th>items</th>` +
      `</tr></thead><tbody>${rows}</tbody></table></div>`;
    chart.append(vBox);
  }
}

// The overview's checkpoint cursor: `system` (null clears) marked in every card that holds
// it — a dashed rule at its x, a ring on its point and its value at the top — and named in
// the line above the cards (`cursorEl`).
const SC_CURSOR_HINT = "Hover a card to read every metric at one checkpoint · click any point to inspect items & audio.";
function scCursor(cards, system, cursorEl) {
  let point = null;
  cards.forEach((c) => {
    c.svg.querySelectorAll("g.sc-cur").forEach((n) => n.remove());
    if (!system) return;
    const j = c.pts.findIndex((p) => p.system === system);
    if (j < 0) return;
    const p = c.pts[j], cx = c.x(j);
    if (!point) point = p;
    const g = svgEl("g", { class: "sc-cur", "pointer-events": "none" });
    g.append(svgEl("line", { x1: cx, y1: c.mt - 4, x2: cx, y2: c.H - c.mb, stroke: R_RULE, "stroke-dasharray": "2 2" }));
    g.append(svgEl("circle", { cx, cy: c.y(p.val), r: 5.2, fill: "none", stroke: R_INK, "stroke-width": 1.4 }));
    g.append(stext("axis-txt", cx, 10, fmtScVal(p.val, c.m, scPointHw(c.arm.points[p.idx], c.m)),
      { "text-anchor": cx < c.W / 2 ? "start" : "end", fill: R_INK, "font-weight": "600" }));
    // under the hit area, so the pointer keeps reaching it
    c.svg.insertBefore(g, c.svg.lastChild);
  });
  cursorEl.textContent = point ? `${point.label} · ${sysName(system)}` : SC_CURSOR_HINT;
}

function drawScaleTable(chart, arm, catalog) {
  chart.innerHTML = "";
  const scoredCount = (m) => arm.points.filter((p) => p.metrics && p.metrics[m.key] != null).length;
  const active = catalog.filter((m) => scoredCount(m) >= 2);
  const singleOnly = catalog.filter((m) => scoredCount(m) === 1);
  if (!active.length) {
    chart.innerHTML = `<div class="empty-state">No overlapping scored metrics across checkpoints yet.</div>`;
    return;
  }
  const colSpan = arm.points.length + 2;
  const hdrs = arm.points.map((p) => `<th title="${scEsc(p.system)}">${scEsc(p.label)}<br><span class="meta">${scEsc(sysName(p.system))}</span></th>`).join("");
  const rows = [];
  SC_GROUPS.forEach((grp) => {
    const items = active.filter((m) => grp.groups.has(m.group));
    if (!items.length) return;
    if (active.length > 6) rows.push(`<tr class="tbl-grp"><td colspan="${colSpan}">${scEsc(grp.label)}</td></tr>`);
    items.forEach((m) => {
      const cells = arm.points.map((p) => {
        const v = fmtScVal(p.metrics[m.key], m, scPointHw(p, m));
        if (p.metrics[m.key] == null) return `<td>${v}</td>`;
        const [task, lang] = scMetricTarget(m.key, p.system);
        return `<td class="sc-cell-link" data-sys="${scEsc(p.system)}" data-task="${scEsc(task)}" data-lang="${scEsc(lang)}" title="Inspect items &amp; audio for ${scEsc(p.label)} (${scEsc(task)}/${scEsc(lang)})">${v}</td>`;
      }).join("");
      const dObj = arm.deltas && arm.deltas[m.key];
      const hw = scDeltaHw(arm, m);
      const dStyle = dObj ? `style="color:${scDeltaCol(dObj, m, hw)};font-weight:600"` : "";
      rows.push(
        `<tr><td class="lead">${scEsc(m.label)}</td>${cells}<td ${dStyle}>${scDeltaText(dObj, m, hw) || "—"}</td></tr>`
      );
    });
  });
  const cond = condLegendFor(arm.points.map((p) => p.system));
  chart.innerHTML =
    `<div class="board-wrap"><table class="board static-tbl"><thead><tr>` +
    `<th class="lead">metric</th>${hdrs}<th>Δ (last − first)</th>` +
    `</tr></thead><tbody>${rows.join("")}</tbody></table></div>` +
    (cond ? `<p class="bins-note">${scEsc(cond)}</p>` : "") +
    (singleOnly.length
      ? scNotShown(singleOnly.map((m) => m.label), "scored on one checkpoint only").outerHTML
      : "");
  chart.querySelectorAll("td.sc-cell-link").forEach((td) => {
    td.onclick = () => {
      if (typeof openDrawer === "function") openDrawer(td.dataset.sys, td.dataset.task, td.dataset.lang);
    };
  });
}

// ---- quanta: one row per narrow skill, its pair accuracy at each checkpoint ----------
const SC_Q_STATUS = {
  acquired: "acquired", acquiring: "acquiring", flat: "flat", not_acquired: "not acquired", acquired_before: "before window",
};
const SC_Q_ORDER = Object.keys(SC_Q_STATUS);
const scKStep = (s) => (s >= 1000 ? `${+(s / 1000).toFixed(1)}k` : String(Math.round(s)));

// One staircase: a row per skill (`rows`: {id, title, family, skill?, status, fit, curve: [{step, acc, acc_ci, margin?}]}),
// a cell per checkpoint of `steps` (blank where the row has none), the fitted t50 as a bar. `unit` names what a
// row's accuracy counts ("pairs", "items"); `agg` ({rows: [{step, mean_acc, acquired_n}], acquiredAt}) adds the
// mean-over-skills and acquired-count rows.
function scStaircase(chart, rows, steps, unit, agg) {
  const T = steps.length;
  const ml = 260, mr = 240, mt = 30, rowH = 17, gap = 12;
  const W = chartWidth(chart, 760, ml + mr, T * 26);
  const cw = (W - ml - mr) / T;
  const H = mt + rows.length * rowH + (agg ? gap + 2 * rowH : 0) + 6;
  const svg = newSvg(W, H);
  const stride = tickStride(cw, 34);
  steps.forEach((s, t) => {
    if (t % stride && t !== T - 1) return;
    svg.append(stext("axis-txt", ml + (t + 0.5) * cw, mt - 9, scKStep(s), { "text-anchor": "middle", fill: R_MUT }));
  });
  svg.append(stext("axis-txt", ml - 8, mt - 9, "skill  \\  training step", { "text-anchor": "end", fill: R_MUT }));
  // a step's x: log-linear between the neighbouring checkpoints' cell centres, clamped to the window
  const xOf = (s) => {
    if (s <= steps[0]) return ml + 0.5 * cw;
    if (s >= steps[T - 1]) return ml + (T - 0.5) * cw;
    let k = 0;
    while (steps[k + 1] < s) k++;
    const f = Math.log(s / steps[k]) / Math.log(steps[k + 1] / steps[k]);
    return ml + (k + f + 0.5) * cw;
  };
  const cell = (t, y, acc, tip) => {
    const r = svgEl("rect", { x: ml + t * cw + 0.5, y: y + 0.5, width: Math.max(1, cw - 1), height: rowH - 1, fill: lerpColor(acc) });
    const tt = svgEl("title", {});
    tt.textContent = tip;
    r.append(tt);
    svg.append(r);
  };
  rows.forEach((q, i) => {
    const y = mt + i * rowH;
    const n = q.n_pairs || q.n_items;
    const lab = stext("axis-txt", ml - 8, y + rowH - 5, q.title, { "text-anchor": "end", fill: R_INK });
    const lt = svgEl("title", {});
    lt.textContent = `${q.id} (${q.family}, ${n} ${unit})` + (q.skill ? `: ${q.skill}` : "");
    lab.append(lt);
    svg.append(lab);
    q.curve.forEach((c) => {
      const t = steps.indexOf(c.step);
      if (t < 0) return;
      const hw = c.acc_ci ? 100 * ciHw(c.acc_ci) : null;
      cell(t, y, c.acc, `${q.title} at step ${c.step.toLocaleString()}: ${fmtCI(100 * c.acc, hw, 0)}% of ${n} ${unit}` +
        (c.acc_ci ? ` [95% CI ${fmtIv(c.acc_ci.map((v) => 100 * v), hw)}]` : "") +
        (c.margin != null ? `; mean margin ${c.margin.toFixed(2)} nats` : ""));
    });
    let side = SC_Q_STATUS[q.status] || q.status;
    if (q.fit) {
      const yc = y + rowH / 2, t50 = q.fit.t50, ci = q.fit.t50_ci;
      const tip = svgEl("title", {});
      tip.textContent = `${q.title}: t50 ${scKStep(t50)}` + (ci ? `, 95% CI ${scKStep(ci[0])}–${scKStep(ci[1])}` : "") +
        `; 10–90% rise over ${q.fit.width_decades} decades of steps`;
      const g = svgEl("g", {});
      g.append(tip);
      if (ci) g.append(svgEl("line", { x1: xOf(ci[0]), x2: xOf(ci[1]), y1: yc, y2: yc, stroke: R_INK, "stroke-width": 1 }));
      // the bar only where the fit puts t50 inside the window; a t50 past either end is named in the side label
      const inside = t50 >= steps[0] && t50 <= steps[T - 1];
      if (inside) g.append(svgEl("line", { x1: xOf(t50), x2: xOf(t50), y1: y + 2, y2: y + rowH - 2, stroke: R_INK, "stroke-width": 2.4 }));
      svg.append(g);
      side += ` · t50 ${scKStep(t50)}${inside ? "" : t50 > steps[T - 1] ? " (past window)" : " (before window)"}`;
    }
    svg.append(stext("axis-txt", W - mr + 8, y + rowH - 5, side, { fill: q.status === "acquired" || q.status === "acquiring" ? R_INK : R_MUT }));
  });
  if (agg) {
    // the aggregate: mean accuracy over the skills, and how many are at or above the acquired line
    const ya = mt + rows.length * rowH + gap;
    svg.append(svgEl("line", { x1: ml, x2: W - mr, y1: ya - gap / 2, y2: ya - gap / 2, stroke: R_RULE }));
    svg.append(stext("axis-txt", ml - 8, ya + rowH - 5, "mean over skills", { "text-anchor": "end", fill: R_INK, "font-weight": "600" }));
    svg.append(stext("axis-txt", ml - 8, ya + 2 * rowH - 5, `acquired (≥ ${Math.round(100 * agg.acquiredAt)}%)`, { "text-anchor": "end", fill: R_INK }));
    agg.rows.forEach((a) => {
      const t = steps.indexOf(a.step);
      if (t < 0) return;
      cell(t, ya, a.mean_acc, `mean over ${rows.length} skills at step ${a.step.toLocaleString()}: ${(100 * a.mean_acc).toFixed(1)}%`);
      svg.append(stext("axis-txt", ml + (t + 0.5) * cw, ya + 2 * rowH - 5, String(a.acquired_n), { "text-anchor": "middle", fill: R_INK }));
    });
  }
  return svg;
}

const scStatusSort = (a, b) => {
  const last = (q) => { const c = q.curve[q.curve.length - 1]; return c ? c.acc : 0; };
  return SC_Q_ORDER.indexOf(a.status) - SC_Q_ORDER.indexOf(b.status)
    || (a.fit && b.fit ? a.fit.t50 - b.fit.t50 : 0) || last(b) - last(a);
};

function scSparkline(q, steps, stepToSys, onOpenStep) {
  const W = 210, H = 40, ml = 6, mr = 6, mt = 5, mb = 5;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "q-spark" });
  const xOf = (s) => {
    if (steps.length <= 1 || s <= steps[0]) return ml;
    if (s >= steps[steps.length - 1]) return W - mr;
    const f = Math.log(s / steps[0]) / Math.log(steps[steps.length - 1] / steps[0]);
    return ml + f * (W - ml - mr);
  };
  const yOf = (acc) => H - mb - Math.max(0, Math.min(1, acc)) * (H - mt - mb);
  // 50% chance and 85% mastery guide lines
  svg.append(svgEl("line", { x1: ml, x2: W - mr, y1: yOf(0.5), y2: yOf(0.5), stroke: R_RULE, "stroke-dasharray": "2 2" }));
  svg.append(svgEl("line", { x1: ml, x2: W - mr, y1: yOf(0.85), y2: yOf(0.85), stroke: "#c8dccf", "stroke-dasharray": "2 2" }));
  // t50 marker if inside window
  if (q.fit && q.fit.t50 >= steps[0] && q.fit.t50 <= steps[steps.length - 1]) {
    const xt = xOf(q.fit.t50);
    svg.append(svgEl("line", { x1: xt, x2: xt, y1: mt, y2: H - mb, stroke: R_INK, "stroke-width": 1.3, "stroke-dasharray": "1.5 1.5", opacity: "0.7" }));
  }
  const curve = (q.curve || []).filter((c) => c.acc != null);
  const col = q.status === "acquired" ? "#1d6f42"
    : q.status === "acquiring" ? "#1f5aa6"
    : q.status === "acquired_before" ? "#6d8b9e"
    : "#9a6b3b";
  if (curve.length > 1) {
    const d = curve.map((c, i) => `${i ? "L" : "M"}${xOf(c.step).toFixed(1)} ${yOf(c.acc).toFixed(1)}`).join(" ");
    svg.append(svgEl("path", { d, fill: "none", stroke: col, "stroke-width": 1.9 }));
  }
  curve.forEach((c, i) => {
    const isEnd = i === 0 || i === curve.length - 1;
    const dot = svgEl("circle", {
      cx: xOf(c.step).toFixed(1),
      cy: yOf(c.acc).toFixed(1),
      r: isEnd ? 3.1 : 2.1,
      fill: col,
      style: onOpenStep ? "cursor:pointer" : "",
    });
    const tt = svgEl("title", {});
    tt.textContent = `step ${scKStep(c.step)}: ${(100 * c.acc).toFixed(1)}%` + (onOpenStep ? " — click to inspect audio & items" : "");
    dot.append(tt);
    if (onOpenStep && stepToSys.get(c.step)) {
      dot.addEventListener("click", (ev) => {
        ev.stopPropagation();
        onOpenStep(stepToSys.get(c.step));
      });
    }
    svg.append(dot);
  });
  return svg;
}

function scQuantaDelta(q) {
  const curve = (q.curve || []).filter((c) => c.acc != null);
  if (!curve.length) return { first: null, last: null, delta: 0, lastStep: null };
  const first = curve[0].acc, last = curve[curve.length - 1].acc;
  return { first, last, delta: last - first, lastStep: curve[curve.length - 1].step };
}

function drawScaleQuanta(chart, arm) {
  chart.innerHTML = "";
  const Q = arm.quanta;
  if (!Q || ((!Q.quanta || !Q.quanta.length) && (!Q.generation || !Q.generation.length))) {
    chart.innerHTML = `<div class="empty-state">No quanta probes scored on this arm yet.</div>`;
    return;
  }
  const steps = Q.points.map((p) => p.step);
  const stepToSys = new Map(Q.points.map((p) => [p.step, p.system]));
  const hasGen = !!(Q.generation && Q.generation.length);
  const hasProbe = !!(Q.quanta && Q.quanta.length);
  if (SC_Q_STATE.source === "gen" && !hasGen) SC_Q_STATE.source = "probe";
  if (SC_Q_STATE.source === "probe" && !hasProbe) SC_Q_STATE.source = "gen";

  const rawRows = SC_Q_STATE.source === "gen" ? Q.generation : Q.quanta;
  const unit = SC_Q_STATE.source === "gen" ? "items" : "pairs";
  const acquiredAt = (Q.rules && Q.rules.acquired_at) || 0.85;

  // Status counts for KPI cards
  const cAcq = rawRows.filter((r) => r.status === "acquired").length;
  const cRise = rawRows.filter((r) => r.status === "acquiring").length;
  const cStuck = rawRows.filter((r) => r.status === "flat" || r.status === "not_acquired").length;
  const cBefore = rawRows.filter((r) => r.status === "acquired_before").length;

  // Controls: Source toggle + Status filter + Family filter
  const ctrl = el("div", "q-controls");
  if (hasGen && hasProbe) {
    const srcSeg = el("div", "seg");
    [
      ["gen", `Generated skills (${Q.generation.length})`],
      ["probe", `Teacher-forced probes (${Q.quanta.length})`],
    ].forEach(([id, label]) => {
      const b = el("button", SC_Q_STATE.source === id ? "on" : "", label);
      b.type = "button";
      b.onclick = () => { SC_Q_STATE.source = id; SC_Q_STATE.family = "all"; drawScaleQuanta(chart, arm); };
      srcSeg.append(b);
    });
    ctrl.append(srcSeg);
  }

  const stSeg = el("div", "seg");
  [
    ["rising", `Rising & acquired (${cAcq + cRise})`],
    ["active", `All in-window (${rawRows.length - cBefore})`],
    ["stuck", `Flat / not acquired (${cStuck})`],
    ["before", `Already mastered (${cBefore})`],
    ["all", `All (${rawRows.length})`],
  ].forEach(([id, label]) => {
    const b = el("button", SC_Q_STATE.status === id ? "on" : "", label);
    b.type = "button";
    b.onclick = () => { SC_Q_STATE.status = id; drawScaleQuanta(chart, arm); };
    stSeg.append(b);
  });
  ctrl.append(stSeg);
  chart.append(ctrl);

  // KPI cards (clicking any card filters to that bucket)
  const kpi = el("div", "q-kpi-grid");
  const addKpi = (title, num, sub, statusKey, cls) => {
    const card = el("button", `q-kpi ${cls}` + (SC_Q_STATE.status === statusKey ? " on" : ""));
    card.type = "button";
    card.innerHTML = `<span class="q-kpi-num">${num}</span><span class="q-kpi-title">${title}</span><span class="q-kpi-sub">${sub}</span>`;
    card.onclick = () => { SC_Q_STATE.status = statusKey; drawScaleQuanta(chart, arm); };
    kpi.append(card);
  };
  addKpi("Acquired in window", cAcq, `crossed ≥${Math.round(100 * acquiredAt)}% during run`, "rising", "kpi-acq");
  addKpi("Acquiring (rising)", cRise, "significant upward trend", "rising", "kpi-rise");
  addKpi("Flat / not acquired", cStuck, "no breakthrough yet", "stuck", "kpi-stuck");
  addKpi("Already mastered", cBefore, `≥${Math.round(100 * acquiredAt)}% at step ${scKStep(steps[0])}`, "before", "kpi-before");
  chart.append(kpi);

  // Family filter pills
  const fams = [...new Set(rawRows.map((r) => r.family || "other"))].sort();
  if (fams.length > 1) {
    const fbar = el("div", "bins-langs q-fams");
    ["all", ...fams].forEach((f) => {
      const label = f === "all" ? "all families" : f.replace(/_clean$/, "");
      const b = el("button", "lang-chip" + (SC_Q_STATE.family === f ? " on" : ""), label);
      b.type = "button";
      b.onclick = () => { SC_Q_STATE.family = f; drawScaleQuanta(chart, arm); };
      fbar.append(b);
    });
    chart.append(fbar);
  }

  // Filter + sort rows (rising/acquired by largest gain & earliest t50)
  const filtered = rawRows.filter((r) => {
    if (SC_Q_STATE.family !== "all" && (r.family || "other") !== SC_Q_STATE.family) return false;
    if (SC_Q_STATE.status === "rising") return r.status === "acquired" || r.status === "acquiring";
    if (SC_Q_STATE.status === "active") return r.status !== "acquired_before";
    if (SC_Q_STATE.status === "stuck") return r.status === "flat" || r.status === "not_acquired";
    if (SC_Q_STATE.status === "before") return r.status === "acquired_before";
    return true;
  }).sort((a, b) => {
    const ord = SC_Q_ORDER.indexOf(a.status) - SC_Q_ORDER.indexOf(b.status);
    if (ord) return ord;
    const da = scQuantaDelta(a).delta, db = scQuantaDelta(b).delta;
    return db - da;
  });

  if (!filtered.length) {
    chart.append(el("div", "empty-state", "No skills in this filter bucket."));
    return;
  }

  // Structured Acquisition Table
  const wrap = el("div", "board-wrap");
  const tbl = el("table", "board q-tbl");
  tbl.innerHTML =
    `<thead><tr>` +
    `<th class="lead">Skill</th>` +
    `<th>Start → End</th>` +
    `<th>Learning curve (${scKStep(steps[0])} → ${scKStep(steps[steps.length - 1])})</th>` +
    `<th>Status / t50</th>` +
    `</tr></thead>`;
  const tb = el("tbody", "");

  filtered.forEach((q) => {
    const { first, last, delta, lastStep } = scQuantaDelta(q);
    const n = q.n_items || q.n_pairs || 0;
    const famClean = (q.family || "").replace(/_clean$/, "");
    // Resolve drill-down target (task, lang) for audio & item inspection
    const drillTask = SC_Q_STATE.source === "gen"
      ? q.family
      : (q.family === "numbers" ? "nsw_clean" : q.family === "abbreviations" ? "norm_clean" : q.family === "counts" ? "repetition_clean" : "irregular_clean");
    const lastSys = stepToSys.get(lastStep) || arm.points[arm.points.length - 1].system;
    const idRest = (q.id && q.family && q.id.startsWith(q.family + ":")) ? q.id.slice(q.family.length + 1) : null;
    const subFilter = SC_Q_STATE.source === "gen" ? (idRest || q.subclass || null) : null;
    const openFor = (sys) => {
      if (typeof openDrawer === "function" && drillTask) openDrawer(sys, drillTask, "en", false, null, subFilter);
    };

    const tr = el("tr", "q-row");
    tr.title = `Click to inspect specific ${unit} & audio (${drillTask}/en)`;
    tr.onclick = () => openFor(lastSys);

    const tdSkill = el("td", "lead q-skill-cell");
    const titleLine = el("div", "q-skill-title");
    titleLine.append(el("span", "q-name", q.title), el("span", "q-fam-tag", famClean), el("span", "q-n", `${n} ${unit}`));
    tdSkill.append(titleLine);
    if (q.skill) tdSkill.append(el("div", "q-skill-desc", q.skill));

    const tdProg = el("td", "q-prog-cell");
    const fStr = first != null ? `${Math.round(100 * first)}%` : "—";
    const lStr = last != null ? `${Math.round(100 * last)}%` : "—";
    const dPP = Math.round(100 * delta);
    const dCls = dPP >= 10 ? "q-gain-up" : dPP <= -5 ? "q-gain-dn" : "q-gain-flat";
    const dTxt = `${dPP > 0 ? "+" : ""}${dPP} pp`;
    tdProg.innerHTML = `<span class="q-ends">${fStr} → <b>${lStr}</b></span> <span class="q-gain ${dCls}">${dTxt}</span>`;

    const tdCurve = el("td", "q-curve-cell");
    tdCurve.append(scSparkline(q, steps, stepToSys, openFor));

    const tdStat = el("td", "q-stat-cell");
    const stLab = SC_Q_STATUS[q.status] || q.status;
    const t50 = q.fit && q.fit.t50 != null ? ` · t50 ${scKStep(q.fit.t50)}` : "";
    tdStat.innerHTML = `<span class="q-badge q-st-${q.status}">${scEsc(stLab)}</span><span class="q-t50">${scEsc(t50)}</span>`;

    tr.append(tdSkill, tdProg, tdCurve, tdStat);
    tb.append(tr);
  });

  tbl.append(tb);
  wrap.append(tbl);
  chart.append(wrap);

  chart.append(el("p", "bins-note",
    `Dashed lines in each curve mark 50% (chance) and ${Math.round(100 * acquiredAt)}% (mastery); vertical dotted line marks fitted t50. ` +
    `Click any skill row (or any checkpoint dot on its curve) to open the per-item results and audio drawer.`));
}

function drawScaleCodec(chart, slices) {
  chart.innerHTML = "";
  if (!slices.length) {
    chart.innerHTML = `<div class="empty-state">No codec-resynthesis baselines measured yet.</div>`;
    return;
  }

  const sl = slices[Math.min(SCALE.codecSlice, slices.length - 1)];
  const first = sl.codecs[0];
  const entries = [];
  // each entry's 95% half-widths from its snapshot row on this slice (chart_common hwFor)
  const rowOf = (model) => STATE.snap.rows.find((r) => r.set === sl.lang && (model
    ? r.model === model && r.task === sl.task
    : isRealSpeech(r.model) && (r.task === sl.task || isBaselineFor(r, sl.task))));
  const hwOf = (row, spkKey) => ({ wer: hwFor("wer", row), spk: hwFor(spkKey, row), mos: hwFor("sota_mos", row) });
  if (first.gt_wer != null || first.gt_mos != null) {
    entries.push({ name: REAL_SPEECH, kind: "gt", wer: first.gt_wer, spk: first.gt_spk_xutt, mos: first.gt_mos, col: R_GREEN,
      hw: hwOf(rowOf(null), "spk_xutt") });
  }
  sl.codecs.forEach((f) => {
    entries.push({
      name: sysName(f.model),
      model: f.model,
      kind: "codec",
      wer: f.wer,
      spk: f.spk_xutt != null ? f.spk_xutt : f.spk,
      mos: f.sota_mos,
      col: sysColor(f.model),
      hw: hwOf(rowOf(f.model), f.spk_xutt != null ? "spk_xutt" : "spk"),
    });
  });
  (first.peer_models || []).forEach((p) => {
    entries.push({
      name: sysName(p.model),
      model: p.model,
      kind: "tts",
      wer: p.wer,
      spk: p.spk_xutt != null ? p.spk_xutt : p.spk,
      mos: p.sota_mos,
      col: sysColor(p.model),
      hw: hwOf(rowOf(p.model), p.spk_xutt != null ? "spk_xutt" : "spk"),
    });
  });

  const ml = Math.min(220, Math.max(145, labelWidth(chart, "series-lab", entries.map((e) => e.name)) + 20));
  const mr = 24, mt = 32, mb = 50, rowH = 25;
  const H = mt + entries.length * rowH + mb;
  const W = chartWidth(chart, 560, ml + mr);
  const metrics = [
    { key: "wer", label: "WER %", low: true },
    ...(entries.some((e) => e.spk != null) ? [{ key: "spk", label: `${sl.task.startsWith("in-the-wild") ? "SPK held-out" : "SPK"} ×100`, low: false }] : []),
    ...(entries.some((e) => e.mos != null) ? [{ key: "mos", label: "SOTA-MOS (1–5)", low: false }] : []),
  ];
  const gap = 36;
  const panelW = Math.floor((W - ml - mr - gap * (metrics.length - 1)) / metrics.length);
  const svg = newSvg(W, H);

  // Subtle divider between reference rows (GT + codecs) and TTS models
  const nRef = entries.filter((e) => e.kind !== "tts").length;
  if (nRef > 0 && nRef < entries.length) {
    const sepY = mt + nRef * rowH;
    svg.append(svgEl("line", { x1: ml, y1: sepY, x2: W - mr, y2: sepY, stroke: R_RULE, "stroke-dasharray": "3 3" }));
  }

  entries.forEach((e, i) => {
    const yi = mt + i * rowH + rowH / 2;
    rowBand(svg, i, ml, yi, W - mr - ml, rowH);
    svg.append(stext("series-lab", ml - 12, yi, e.name, {
      "text-anchor": "end", "dominant-baseline": "middle", fill: e.kind === "tts" ? R_INK : e.col,
      ...(e.kind !== "tts" ? { "font-weight": "600" } : {}),
    }));
  });

  metrics.forEach((m, mi) => {
    const ox = ml + mi * (panelW + gap);
    const vals = entries.map((e) => e[m.key]).filter((v) => v != null);
    if (!vals.length) return;
    const lo = m.key === "wer" ? 0 : Math.floor((Math.min(...vals) - 0.2) * 10) / 10;
    const hi = Math.ceil((Math.max(...vals) + (m.key === "wer" ? 2 : 0.2)) * 10) / 10;
    const x = linMap(lo, hi, ox + 6, ox + panelW - 38);

    svg.append(stext("series-lab", ox + panelW / 2, mt - 12, m.label, { "text-anchor": "middle", fill: R_INK }));
    svg.append(stext("axis-lab", ox + panelW / 2, mt + entries.length * rowH + 34,
      m.low ? "lower is better" : "higher is better", { "text-anchor": "middle" }));
    [lo, (lo + hi) / 2, hi].forEach((t) => {
      svg.append(svgEl("line", { class: "gridline", x1: x(t), y1: mt, x2: x(t), y2: mt + entries.length * rowH }));
      svg.append(stext("axis-txt", x(t), mt + entries.length * rowH + 15, t.toFixed(m.key === "mos" ? 1 : 0), { "text-anchor": "middle" }));
    });
    entries.filter((e) => e.kind !== "tts").forEach((ref) => {
      const rv = ref[m.key];
      if (rv != null) {
        svg.append(svgEl("line", {
          x1: x(rv), y1: mt, x2: x(rv), y2: mt + entries.length * rowH,
          stroke: ref.col, "stroke-dasharray": "3 3", "stroke-opacity": 0.55,
        }));
      }
    });

    entries.forEach((e, i) => {
      const v = e[m.key];
      if (v == null) return;
      const yi = mt + i * rowH + rowH / 2;
      if (e.kind !== "tts") {
        svg.append(svgEl("path", {
          d: `M${x(v)} ${yi - 4.5} L${x(v) + 4.5} ${yi} L${x(v)} ${yi + 4.5} L${x(v) - 4.5} ${yi} Z`,
          fill: e.col,
        }));
      } else {
        svg.append(svgEl("circle", { cx: x(v), cy: yi, r: 3.4, fill: e.col }));
      }
      svg.append(stext("axis-txt", x(v) + 7, yi, fmtCI(v, e.hw[m.key], m.key === "mos" ? 2 : 1), {
        "dominant-baseline": "middle", fill: e.col,
      }));
    });
  });

  chart.append(svg);
  const leg = $("#scale-legend");
  const models = entries.filter((e) => e.model).map((e) => e.model);
  legendKeys(leg, [
    ...(entries.some((e) => e.kind === "gt") ? [{ glyph: "diamond", color: R_GREEN, label: `${REAL_SPEECH} (dashed rule)` }] : []),
    { glyph: "diamond", color: R_MID, label: "codec round-trip, no TTS LM (dashed rule)" },
    ...(models.some(isZyphra) ? [LEGEND.zyphra] : []),
    { glyph: "dot", color: R_PRIMARY, label: "TTS system" },
  ], models);
  const gaps = metrics.flatMap((m) => entries.filter((e) => e[m.key] == null).map((e) => `${e.name} in ${m.label}`));
  if (gaps.length) chart.append(scNotShown(gaps, "not measured"));
  const specLines = sl.codecs.map((f) => {
    const bits = [
      f.frame_rate_hz ? `${f.frame_rate_hz} Hz` : "",
      f.num_codebooks ? `${f.num_codebooks} cb` : "",
      f.bitrate_kbps ? `${f.bitrate_kbps} kbps` : "",
      f.median_snr_db != null ? `SNR ${f.median_snr_db} dB` : "",
    ].filter(Boolean).join(" · ");
    return `${sysName(f.model)} (${bits})`;
  }).join("  |  ");
  const cap = el("p", "bins-note", `${sl.label} (n=${first.n || "—"}): ${specLines}. Diamond + dashed rule = a reference (green: ${REAL_SPEECH}; grey: codec round-trip); dot = one TTS system on the same slice.`);
  cap.style.marginTop = "10px";
  chart.append(cap);
}

// ---------------------------------------------------------------------------
// Examples tab: one concrete early-vs-late audio example per overview set
// ---------------------------------------------------------------------------
function scAudioUrl(relPath) {
  if (!relPath) return null;
  if (window.ZTTS3_STATIC && window.ZTTS3_MEDIA) return `${window.ZTTS3_MEDIA}/${relPath}`;
  return "/api/audio?path=" + encodeURIComponent(relPath);
}

async function drawScaleExamples(chart) {
  chart.innerHTML = `<div class="loading">Loading scaling examples…</div>`;
  const ok = await ensureScalingExamples();
  chart.innerHTML = "";
  if (!ok || !SCALE_EX_CACHE.data.examples.length) {
    chart.append(el("div", "empty-state", "No scaling examples available."));
    return;
  }
  const all = SCALE_EX_CACHE.data.examples;
  const counts = { all: all.length, improved: 0, flat: 0, regressed: 0 };
  all.forEach((e) => { if (counts[e.trend] != null) counts[e.trend]++; });

  // trend filter bar
  const bar = el("div", "sc-ex-bar");
  const seg = el("div", "seg");
  [
    ["all", `all (${counts.all})`],
    ["improved", `improved (${counts.improved})`],
    ["flat", `flat (${counts.flat})`],
    ["regressed", `regressed (${counts.regressed})`],
  ].forEach(([k, lab]) => {
    const b = el("button", k === SCALE.exTrend ? "on" : "", lab);
    b.type = "button";
    b.onclick = () => {
      if (SCALE.exTrend === k) return;
      SCALE.exTrend = k;
      drawScaleExamples(chart);
    };
    seg.append(b);
  });
  bar.append(seg);
  chart.append(bar);

  const shown = SCALE.exTrend === "all" ? all : all.filter((e) => e.trend === SCALE.exTrend);
  if (!shown.length) {
    chart.append(el("div", "empty-state", `No ${SCALE.exTrend} sets.`));
    return;
  }

  const list = el("div", "sc-ex-list");
  shown.forEach((ex) => {
    const card = el("article", `sc-ex-card ${ex.trend}`);

    // header: set title, metric movement, trend pill, open-drawer button
    const head = el("div", "sc-ex-head");
    const left = el("div", "sc-ex-hleft");
    left.append(el("h3", "sc-ex-title", ex.metric_label));
    left.append(el("span", "pill sc-ex-uid", ex.uid));
    if (ex.reason) left.append(el("span", "sc-ex-reason", ex.reason));

    const right = el("div", "sc-ex-hright");
    const u = ex.unit === "%" ? "%" : ex.unit ? ` ${ex.unit}` : "";
    const du = ex.unit === "%" ? "pp" : u;
    const sign = ex.delta > 0 ? "+" : ex.delta < 0 ? "−" : "±";
    const arrow = ex.trend === "improved" ? "↑" : ex.trend === "regressed" ? "↓" : "→";
    const scoreTxt = `${ex.early.metric_val}${u} → ${ex.late.metric_val}${u} (${sign}${Math.abs(ex.delta).toFixed(1)}${du})`;
    right.append(el("span", `sc-ex-badge ${ex.trend}`, `${arrow} ${ex.trend} · ${scoreTxt}`));
    const openBtn = el("button", "sc-ex-open", "open full set ↗");
    openBtn.type = "button";
    openBtn.onclick = () => openDrawer(ex.late.system, ex.task, ex.lang);
    right.append(openBtn);
    head.append(left, right);
    card.append(head);

    // target text (with focus span highlighted; collapsible if very long)
    if (ex.text) {
      const tbox = el("div", "sc-ex-text");
      if (ex.text.length > 340) {
        tbox.append(ddItemText(ex.text.slice(0, 320) + "…", ex.focus && ex.focus[1] <= 320 ? ex.focus : null, null));
        const more = el("details", "sc-ex-more");
        more.append(el("summary", null, `full text (${ex.text.length} chars)`));
        more.append(el("p", null, ex.text));
        tbox.append(more);
      } else {
        tbox.append(ddItemText(ex.text, ex.focus, null));
      }
      if (ex.late.expect || ex.early.expect) {
        tbox.append(el("div", "sc-ex-exp", `expected: ${ex.late.expect || ex.early.expect}`));
      }
      card.append(tbox);
    }

    // side-by-side early vs late comparison
    const pair = el("div", "sc-ex-pair");
    [["early", ex.early], ["late", ex.late]].forEach(([which, side]) => {
      const col = el("div", `sc-ex-col ${which}`);
      const chead = el("div", "sc-ex-chead");
      chead.append(el("span", "sc-ex-step", `${which === "early" ? "Early" : "Late"} · ${side.label}`));
      if (ex.kind === "pass") {
        const pass = !!side.ok;
        const unitStr = side.units_total > 1 ? ` ${side.units_right}/${side.units_total}` : "";
        chead.append(el("span", `sc-ex-v ${pass ? "ok" : "bad"}`, `${pass ? "✓ pass" : "✕ fail"}${unitStr}`));
      } else if (side.value != null) {
        chead.append(el("span", "sc-ex-v", `${ex.grade}: ${Number(side.value).toFixed(1)}%`));
      }
      if (side.wer != null) chead.append(el("span", "sc-ex-wer", `WER ${side.wer}%`));
      col.append(chead);

      if (side.heard) {
        col.append(el("div", "sc-ex-heard", `heard: ${side.heard}`));
      }
      if (side.evidence) {
        col.append(el("div", "sc-ex-ev", side.evidence));
      }
      const url = scAudioUrl(side.gen_wav);
      if (url) {
        const pwrap = el("div", "sc-ex-player");
        pwrap.append(makePlayer(url, "gen", `◣ ${which} · ${side.label}`));
        col.append(pwrap);
      }
      pair.append(col);
    });
    card.append(pair);

    // optional collapsible reference voice prompt(s)
    if ((ex.voices && ex.voices.length) || ex.prompt_wav) {
      const ref = el("details", "sc-ex-ref");
      ref.append(el("summary", null, ex.voices ? "reference voices (speaker 1 & speaker 2)" : "reference voice prompt"));
      const rgrid = el("div", ex.voices ? "duet-voices" : "sc-ex-ref-one");
      if (ex.voices) {
        ex.voices.forEach((v) => {
          const vc = el("div", `duet-voice s${v.speaker}`);
          const vu = scAudioUrl(v.wav);
          if (vu) vc.append(makePlayer(vu, v.speaker === 2 ? "spk2" : "spk1", `◢ speaker ${v.speaker}${v.id ? ` · ${v.id}` : ""}`));
          if (v.text) vc.append(el("p", "duet-vtxt", v.text));
          rgrid.append(vc);
        });
      } else if (ex.prompt_wav) {
        const pu = scAudioUrl(ex.prompt_wav);
        if (pu) rgrid.append(makePlayer(pu, "prompt", "◢ reference prompt"));
        if (ex.prompt_text) rgrid.append(el("p", "duet-vtxt", ex.prompt_text));
      }
      ref.append(rgrid);
      card.append(ref);
    }

    list.append(card);
  });
  chart.append(list);
}

bindChartResize("#scale-chart", "scaling", () => !!SCALE.data, () => window.renderScaling());

// the address: sarm = the arm, smode = overview / table / quanta / codec floor, sslice = the codec
// floor's slice (its index); each left out at its default
urlState("scaling", "sarm", () => (SCALE.data && SCALE.armId === scDefaultArm(SCALE.data) ? null : SCALE.armId),
  (v) => { SCALE.armId = v; });
urlSeg("scaling", "smode", "#scale-mode-seg", "sm", SCALE, "mode", "multiples");
urlState("scaling", "sslice", () => (SCALE.codecSlice ? String(SCALE.codecSlice) : null),
  (v) => { SCALE.codecSlice = /^\d+$/.test(v || "") ? +v : 0; });
