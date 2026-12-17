/* ============================================================
   ZTTS3 · Eval — listen view: the same sentence from each compared system
   One article per sentence of a set and language that every system of the compare set
   (app.js STATE.compare) generated: each member's clip with its WER / CER, SOTA-MOS and
   speaker similarity, beside the prompt the systems cloned and, on In-The-Wild, a held-out
   recording of the same speaker. Each member's rows are its board cell's per-utterance
   rows (app.js loadCell: serve.py /api/utterances; static site: utt/<model>/<task>/<lang>.json
   on the media bucket).
   Depends on app.js globals ($, $$, el, STATE, ALL_SET, sysName, nameEl, panelLabel,
   orderTasks, tasksAvailable, langName, pickLang, adoptLang, loadCell, makePlayer,
   resetAudio, chip, renderDiff, ddWerPct, ddCharLang, mosRefRow, werClass, mosClass,
   spkClass, fmt1, fmt2, STATIC_SITE, MEDIA_BASE, urlState, syncUrl) and chart_common.js
   (urlSeg, revealChip).
   ============================================================ */
"use strict";

const LISTEN_PAGE = 20;   // sentences per page
// task / lang: explicit picks only (null = the default); sort: spread | ref | order; q: the
// lowercase search; cache: the joined rows of the last load ({key, task, lang, items})
const LISTEN = { task: null, lang: null, sort: "spread", q: "", shown: LISTEN_PAGE, token: 0, cache: null };

// the address: lstask, lslang (explicit picks), lssort; each left out at its default
urlState("listen", "lstask", () => LISTEN.task, (v) => { LISTEN.task = v || null; });
urlState("listen", "lslang", () => LISTEN.lang, (v) => { LISTEN.lang = v || null; });
urlSeg("listen", "lssort", "#listen-sort-seg", "ls", LISTEN, "sort", "spread");

// The players of a sentence are built when it nears the viewport: each one fetches and
// decodes its clip for the waveform.
const LS_IO = new IntersectionObserver((es) => es.forEach((e) => {
  if (!e.isIntersecting) return;
  LS_IO.unobserve(e.target);
  e.target._build();
}), { rootMargin: "400px 0px" });

function bindListenControls() {
  $$("#listen-sort-seg button").forEach((b) => {
    b.onclick = () => {
      if (LISTEN.sort === b.dataset.ls) return;
      LISTEN.sort = b.dataset.ls; LISTEN.shown = LISTEN_PAGE;
      syncUrl();
      listenDraw();
    };
  });
  let t = 0;
  $("#listen-search").addEventListener("input", (e) => {
    clearTimeout(t);
    t = setTimeout(() => {
      LISTEN.q = e.target.value.trim().toLowerCase(); LISTEN.shown = LISTEN_PAGE;
      listenDraw();
    }, 150);
  });
}

// a row of chips: `keys`, the one at `cur` on, `label(key)` its text, `pick(key)` on click
function listenChips(box, keys, cur, label, pick, title) {
  box.innerHTML = "";
  keys.forEach((k) => {
    const c = el("button", "lang-chip" + (k === cur ? " on" : ""), label(k));
    c.type = "button";
    if (title) c.title = title(k);
    c.onclick = () => { if (k !== cur) pick(k); };
    box.append(c);
  });
  revealChip(box);
}

// `text` in place of the list; `controls` false hides the set / language / sort rows too
function listenMessage(text, controls) {
  $$("#listen-view .rel-controls").forEach((x) => { x.hidden = !controls; });
  const msg = $("#listen-msg");
  msg.textContent = text;
  msg.hidden = false;
  LS_IO.disconnect();
  resetAudio();
  $("#listen-list").innerHTML = "";
}

window.renderListen = async function () {
  $$("#listen-sort-seg button").forEach((b) => b.classList.toggle("on", b.dataset.ls === LISTEN.sort));
  const s = $("#listen-search");
  if (s.value.trim().toLowerCase() !== LISTEN.q) s.value = LISTEN.q;
  const cmp = STATE.compare;
  if (cmp.length < 2)
    return listenMessage("Pick two or three systems to compare — “+ add system” above, or “+ compare” in any system's drawer.", false);
  if (STATIC_SITE && !MEDIA_BASE) return listenMessage("Audio for this view is not published.", false);

  // the sets where every compared system has a language row, and their common languages
  const langsOf = (m, t) => new Set(STATE.snap.rows.filter((r) => r.model === m && r.task === t && r.set !== ALL_SET).map((r) => r.set));
  const sets = orderTasks(tasksAvailable()).filter((t) => cmp.every((m) => langsOf(m, t).size));
  if (!sets.length) return listenMessage(`No set has every compared system: ${cmp.map(sysName).join(", ")}`, false);
  const task = sets.includes(LISTEN.task) ? LISTEN.task : sets.includes(STATE.task) ? STATE.task : sets[0];
  const per = cmp.map((m) => langsOf(m, task));
  const langs = [...per[0]].filter((l) => per.every((x) => x.has(l))).sort();
  $$("#listen-view .rel-controls").forEach((x) => { x.hidden = false; });
  listenChips($("#listen-sets"), sets, task, panelLabel, (t) => {
    LISTEN.task = t; LISTEN.lang = null; LISTEN.shown = LISTEN_PAGE;
    syncUrl();
    window.renderListen();
  });
  if (!langs.length) {
    $("#listen-langs").innerHTML = "";
    return listenMessage(`No language of ${panelLabel(task)} has every compared system.`, true);
  }
  const lang = langs.includes(LISTEN.lang) ? LISTEN.lang
    : adoptLang(null, langs) || (langs.includes("en") ? "en" : langs[0]);
  listenChips($("#listen-langs"), langs, lang, (l) => l, (l) => {
    pickLang(l);
    LISTEN.lang = l; LISTEN.shown = LISTEN_PAGE;
    syncUrl();
    window.renderListen();
  }, langName);
  $("#listen-msg").hidden = true;

  const key = `${task}|${lang}|${cmp.join(",")}`;
  if (!LISTEN.cache || LISTEN.cache.key !== key) {
    const tok = ++LISTEN.token;
    LS_IO.disconnect();
    resetAudio();
    $("#listen-list").innerHTML = `<div class="loading">loading utterances</div>`;
    const res = await Promise.all(cmp.map((m) => loadCell(m, task, lang).catch((e) => ({ error: String(e.message || e) }))));
    if (tok !== LISTEN.token || STATE.view !== "listen") return;   // a newer pick, or the view was left
    const bad = res.findIndex((x) => x.error || !x.total);
    if (bad >= 0) {
      LISTEN.cache = null;
      return listenMessage(`${sysName(cmp[bad])}: per-utterance rows are not available for ${panelLabel(task)} · ${lang}`, true);
    }
    // the first member's sentences, in its order, that every member generated
    const maps = res.map((x) => new Map((x.rows || []).map((r) => [r.uid, r])));
    const items = [];
    (res[0].rows || []).forEach((r) => {
      if (maps.every((mp) => mp.has(r.uid))) items.push({ uid: r.uid, i: items.length, rows: maps.map((mp) => mp.get(r.uid)) });
    });
    LISTEN.cache = { key, task, lang, items };
  }
  listenDraw();
};

// the cached sentences, searched and sorted, a page at a time
function listenDraw() {
  const c = LISTEN.cache;
  if (!c) return;
  const text = (it) => it.rows[0].target_text || it.rows[0].ref_text || "";
  let items = c.items;
  if (LISTEN.q) items = items.filter((it) => `${it.uid} ${text(it)}`.toLowerCase().includes(LISTEN.q));
  if (LISTEN.sort === "spread") {
    // the members' WER range on the sentence (a missing WER counts 0); ties keep item order
    const spread = (it) => { const ws = it.rows.map((r) => ddWerPct(r) ?? 0); return Math.max(...ws) - Math.min(...ws); };
    items = items.map((it) => [spread(it), it]).sort((a, b) => b[0] - a[0] || a[1].i - b[1].i).map((x) => x[1]);
  } else if (LISTEN.sort === "ref") {
    items = items.slice().sort((a, b) => (ddWerPct(b.rows[0]) ?? -1) - (ddWerPct(a.rows[0]) ?? -1) || a.i - b.i);
  }
  LS_IO.disconnect();
  resetAudio();
  const list = $("#listen-list");
  list.innerHTML = "";
  list.append(el("p", "listen-count", `${c.items.length.toLocaleString()} sentences that every compared system generated` +
    (LISTEN.q ? ` · ${items.length.toLocaleString()} match “${LISTEN.q}”` : "")));
  if (!items.length) { list.append(el("div", "empty-state", "no sentence matches")); return; }
  const chars = ddCharLang(c.lang);
  const mosRow = mosRefRow(c.task, c.lang);
  const mosRef = mosRow ? mosRow.sota_mos : null;
  const page = (from, to) => items.slice(from, to).forEach((it) => list.append(listenItem(it, chars, mosRef)));
  page(0, LISTEN.shown);
  // the next page is appended: the players already built keep playing
  const more = () => {
    const left = items.length - LISTEN.shown;
    if (left <= 0) return;
    const b = el("button", "ls-more", `${Math.min(LISTEN_PAGE, left)} more`);
    b.type = "button";
    b.append(el("span", "fam-n", `of ${left.toLocaleString()} left`));
    b.onclick = () => {
      b.remove();
      page(LISTEN.shown, LISTEN.shown + LISTEN_PAGE);
      LISTEN.shown += LISTEN_PAGE;
      more();
    };
    list.append(b);
  };
  more();
}

// one sentence: its text, each member's clip and scores, the references, what the ASR heard
function listenItem(it, chars, mosRef) {
  const r0 = it.rows[0];
  const art = el("article", "ls-item");
  const head = el("header", "ls-head");
  head.append(el("span", "ls-uid", it.uid), el("p", "ls-text", r0.target_text || r0.ref_text || ""));
  art.append(head);
  const players = el("div", "ls-players");
  players._build = () => {
    STATE.compare.forEach((m, i) => {
      const r = it.rows[i];
      const box = el("div", "ls-sys");
      const h = el("div", "ls-sys-head");
      h.append(el("b", "cmp-n", String(i + 1)), nameEl(m));
      const w = ddWerPct(r);
      if (w != null) h.append(chip(chars ? "CER" : "WER", fmt1(w), werClass(w)));
      if (r.sota_mos != null) h.append(chip("MOS", fmt2(r.sota_mos), mosClass(r.sota_mos, mosRef)));
      if (r.spk != null) h.append(chip("SPK", fmt1(r.spk), spkClass(r.spk)));
      box.append(h);
      box.append(r.gen_url ? makePlayer(r.gen_url, "gen", "generated") : el("p", "ls-none", "clip not on disk"));
      players.append(box);
    });
    if (r0.prompt_url || r0.target_url) {
      const box = el("div", "ls-sys ls-ref");
      box.append(el("div", "ls-sys-head k", "the speaker"));
      if (r0.prompt_url) box.append(makePlayer(r0.prompt_url, "prompt", "reference prompt"));
      if (r0.target_url) box.append(makePlayer(r0.target_url, "target", "held-out recording (real)"));
      players.append(box);
    }
  };
  LS_IO.observe(players);
  art.append(players);
  // the ASR transcripts against the target, one per member, built on the first open
  if (it.rows.some((r) => r.ref_text != null && r.hyp_text != null)) {
    const hyp = el("details", "ls-hyp");
    hyp.append(el("summary", null, "what the ASR heard"));
    let built = false;
    hyp.addEventListener("toggle", () => {
      if (!hyp.open || built) return;
      built = true;
      STATE.compare.forEach((m, i) => {
        const r = it.rows[i];
        if (r.ref_text == null || r.hyp_text == null) return;
        const b = el("div", "txt-block");
        const lab = el("div", "lab");
        lab.append(el("b", "cmp-n", String(i + 1)), " ", sysName(m));
        b.append(lab, renderDiff(r.ref_text, r.hyp_text, chars, r.ref_tok, r.hyp_tok));
        hyp.append(b);
      });
    });
    art.append(hyp);
  }
  return art;
}

bindListenControls();
