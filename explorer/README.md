# ZTTS3 · Eval — reliability explorer

A zero-dependency web UI for browsing the ZTTS3-Eval TTS benchmark, styled after
[zyphra.com](https://www.zyphra.com/) (warm off-white ground, Inter throughout with
light-weight headings, JetBrains Mono for the small uppercase labels, black active
pills, one orange accent, faint horizontal gridlines). A sortable model × language leaderboard (and
heatmap) built from the existing aggregate snapshot, with drill-down into
per-utterance rows where you can **listen** to the generated audio against the
reference prompt and read the WER ref→hyp diff.

## Run

```bash
python explorer/serve.py            # serves http://localhost:8000 (loopback only)
# options:
python explorer/serve.py --port 8080 --root .
python explorer/serve.py --host 0.0.0.0   # expose on the network (serves results/ + data/)
# results/<system> symlinked into a shared store: also allow files resolving there
python explorer/serve.py --allow-root /path/to/shared/results
```

Then open <http://localhost:8000>. Stdlib only — no `pip install`, no `uv` needed.
Run it from the repo root (so `results/` and `data/` resolve), or pass `--root`.

### Condition-cross listening room

For listening to the condition cross (`data/<family>_<refcond>/`, scored in
[`RESULTS_CONDITIONS.md`](../RESULTS_CONDITIONS.md)):

```bash
python3 explorer/listen_cross.py --port 18768
# In a second terminal, optionally create a public temporary URL:
cloudflared tunnel --url http://127.0.0.1:18768 --no-autoupdate --protocol http2
```

One page per item: the same speaker saying the same text. The top row plays
**what the model heard** — the prompt under each reference condition (`clean`
is the original recording, `tel`/`gsm`/`short`/`room` the same recording
through that condition, `xling` a clean prompt in another language). Only
`vbsent` and `emotionx` have the non-clean conditions; every other family is
clean only. Below it, a matrix of **what it produced**: rows are
systems, columns the reference condition. Each cell carries the headline grade (entity match for
`entityx`, value match for `nsw` (`nsw_eval.items.jsonl`), reading match for `norm` / `normcase` — every non-standard word read as an
accepted reading, from `norm_eval.json` — emotion match for `emotion` / `emotionx` — the emotion emotion2vec+ heard, with WER
beside it — WER otherwise), speaker similarity as-heard and against the clean
original, and SOTA-MOS; clicking it plays the recording and shows the ASR
transcript, diffed against the written target for the WER families, plus an
`emotion: happy (heard: sad ✗)` chip for the emotion families. A generation that ran away
(`utils/runaway.py`: audio far longer than its text) is marked `runaway` in its
cell and leads its chips with `runaway generation: 26.6 s for ~7.6 s of text`,
so a "嗯" transcript reads as the model not stopping rather than as an ASR
slip. The category picker reads
each item's provenance `category` (`semiotic_class` for `norm`), and
`norm` / `normcase` items show their accepted and listed-wrong readings under the
target, `nsw` items their written form and class. Under the
target, `names` items show name type, origin, native-script name and IPA,
`homograph` items the gold sense and pronunciation (ARPAbet, IPA), `emotion`
items the target emotion and intensity — gold for listening, since names and
heteronyms are still graded by WER only. `oration` speech windows (~4–5k
characters) scroll inside the card.

The focus-cell filter picks one (system, reference) cell and keeps
only its errors or correct items (graded by emotion match for `emotion`), or
orders items worst-first, by the as-heard − clean-ref similarity gap, or by
SOTA-MOS — so "every item ZONOS2 got wrong from a GSM prompt" is one
selection. `←`/`→` move between items,
`↑`/`↓` between systems, `1`–`5` between reference conditions, `space` plays/pauses;
the URL hash names the item, so a link reopens it. Systems are discovered from
`results/*/<family>_<ref>/`, and the server re-reads the tree every
`--refresh` seconds (default 600): audio and scores that land while it runs
appear on the next page load, no restart. A family whose sets exist but have no
generations yet still lists its items with their prompts in every condition;
`/effects` leaves such a slice off until there is something to compare.

**`/effects` — what each condition costs.** The same server's second page
answers the question the cross was built for. Every condition is compared with
the same system on its clean prompt, *item by item*, so constant
offsets (utterance length, normalisation style, written-vs-spoken formatting)
cancel. Four heatmaps (rows systems, columns the prompt conditions) — identity against the clean original, identity as
conventionally scored (against the prompt heard), intelligibility (Δ WER_CLIP,
or Δ match rate for the match families) and Δ SOTA-MOS — plus, in slices with emotion
scores, a fifth: **Emotion — emotion2vec+ match** (Δ match rate, higher is
better). Under `xling` the identity panels are left empty: the same uttid is
another speaker's prompt there, so a similarity difference would compare two
speakers. Each cell is the paired mean
difference with a 95% paired bootstrap interval (2,000 resamples, seeded per
cell); hatched = the interval includes 0. The two identity panels side by side
are the point: a degraded prompt lowers similarity to the clean original even
where the conventional (as-heard) score does not. Click a cell for a dot plot of every item behind it (identical
items collapse into an "unchanged" block), click a dot to hear baseline and
condition side by side, `←`/`→` to step through changed items worst first.
"All slices" pools identity and quality (resampling within slice);
intelligibility is never pooled, and emotion appears only within the `emotion`
slices. A WER cell equals the difference of two `WER_CLIP` values in
`RESULTS_CONDITIONS.md`.

It reads the same leaf files as the table (nothing is recomputed) and serves
only `/`, `/effects`, `/api/data` (gzip) and the enumerated prompt and
generation audio, through the allowlist handler shared with the alphanumeric room
(`explorer/allowlist_http.py`). The quick-tunnel URL is **public and
unauthenticated**: anyone holding it can play those prompts and recordings.
Stop cloudflared to close access.

### Focused alphanumeric listening room

For side-by-side listening to the retained alphanumeric-entity original and
telephony audio:

```bash
python3 explorer/listen_cross.py --port 18766
# In a second terminal, optionally create a public temporary URL:
cloudflared tunnel --url http://127.0.0.1:18766 --no-autoupdate --protocol http2
```

Open `http://127.0.0.1:18766` or the URL printed by cloudflared. The standalone
page compares ZONOS2, Qwen3-TTS 1.7B and Kokoro on 720 shared items, with raw or
preprocessed text. **Original audio is the default and primary condition**;
codec-only telephony at 0% loss is secondary (not original audio). The 3/5/10%
conditions are explicitly optional stress tests. Recognition-result filters
apply only to the selected condition and are disabled where item results are
unavailable; a stress mismatch never silently filters original recordings.
Audio is unchanged; only one player runs at a time.

It reads the 7 October 2026 alphanumeric-entity artifacts under `assets/phase0/`
(they were produced by leaf §4.1 of the retired TTS evaluation protocol v2.0, which
is not part of this repository) and their WAVs
under `results/_phase2/`. Metadata and availability are loaded at startup;
restart to refresh them. **Every condition carries its own saved transcript and
exact-match decision** — original audio, codec-only telephony and each stress
level — for both conditioning arms, so a miss on the original audio is the
synthesis while a miss that appears only under the channel is the channel. The
recognition-result filters therefore work on every condition, including the
primary one. These are single-generation pilot observations, not release
verdicts or human listening judgments.

Unlike the general explorer, this server exposes only its page, `/api/data`,
and an explicit allowlist of the selected evaluation audio. There are no
directory listings or arbitrary file routes. A Cloudflare quick-tunnel URL is
**public and unauthenticated**: anyone with it can access those prompts,
transcripts and recordings. Stop cloudflared to close access; the temporary
URL changes when a new tunnel is created.

### Pronunciation listening tool

A local judging tool for the `homograph` pronunciation grades ([`docs/pronunciation_gop.md`](../docs/pronunciation_gop.md)), not part of the site:
every item across the four systems and five reference conditions, the generated audio next to human recordings of the word
(open-licence corpora only), each instrument's evidence (EXC typicality bars, GOP-SF-PC per-phone percentiles, the CTC forced
choice), the ASR transcript, and the Kokoro single-phone edits with a per-phone percentile strip. You can record what you hear;
those listener labels are ground truth on TTS audio, and the "listener labels vs instruments" panel compares them with the
instruments' decisions.

```bash
.venv/bin/python scripts/results_doc/build_gop_explorer_assets.py     # once: human clips + phone-edit scores (~35 MB)
.venv/bin/python explorer/gop_explorer.py --port 18770                # read-only
.venv/bin/python explorer/gop_explorer.py --port 18770 --judge        # also record labels; prints a token
cloudflared tunnel --url http://127.0.0.1:18770 --no-autoupdate --protocol http2
```

Labels go to `assets/gop/listening_labels.json` through one `POST /api/label`, which needs the printed token (page URL
`...#token=<token>` stores it in the browser and strips it from the address bar), accepts only keys the server enumerated at
startup and only values legal for that item, and writes atomically. Without `--judge` the route does not exist. Anyone holding
the token can write labels, so do not share a `--judge` tunnel URL more widely than the token. Human clips from VoxBlink2 and
Emilia (CC-BY-NC) are never exported. Unlike `listen_cross.py`, audio roots are taken from each file's resolved path, so it also
works from a worktree whose `results/` leaves are symlinks into another checkout.

The pronunciation instrument study (`docs/gop_dashboard.html`, built by `scripts/results_doc/build_gop_dashboard.py`) is a
standalone presentation, opened as a file, and not on the site either. Per-system pronunciation results are the explorer's
**pronunciation** view.

## What it reads (nothing is recomputed)

- **Leaderboard / heatmap / reliability / voice / prosody (distances, speaking rate, MPM contour) /
  pronunciation / indices / families / scaling:** the data snapshot, resolved live-first then published (see
  [Sharing](#sharing)) — `results_snapshot.json`, `reliability.json`,
  `speaking_rate.json`, `mpm_dist.json`, `capability_index.json`, `families.json`
  (`scripts/results_doc/build_families.py`), `voice_rarity.json`
  (`scripts/results_doc/build_voice_rarity.py`), `scaling.json`
  (`scripts/results_doc/build_scaling.py`), and `panels.json`
  (coreset panel provenance). Codec-resynthesis leaves (`results/codec_<id>/<task>/<lang>/`)
  appear as `CODEC` reference rows alongside `GT` real speech: nested like systems, never
  ranked. The board columns are WER, tail rate (`Tail>50%`,
  from `WER_TAIL50`), speaker similarity — **SPK held-out** (ITW, against the real
  recording; `spk_simi_scores.xutt.txt`) and **SPK prompt** (`spk_simi_scores.txt`) —
  SOTA-MOS, **MPM (Clean only)**, the rhythm **pace** and **pause** factors and the
  **pitch range** factor (each as a multiple of the real-speech split-half ceiling,
  from `rhythm_<set>_<lang>.csv` / `pitch_range_<set>_<lang>.csv`; scored on each
  file's Silero VAD speech span and only on the utterances the ASR heard with
  WER ≤ 20%, with the share kept in the CSVs' `heard_pct`), and, on the
  In-The-Wild set, the paired prosody columns (`Dur |log2|`, `Pause Δ`,
  `Range |log2|`, from `paired_itw_<lang>.csv`).
- **FLEURS-102 page** (`fleurs102.html`): `explorer/snapshot/fleurs102.json`, written by
  `scripts/results_doc/build_fleurs102.py --media-root <checkout holding results/>` from each
  system's FLEURS-Multilingual-102 reports (`results/<system>/fleurs_multilingual_102/`, and
  `fleurs_r_matched/` + `fleurs102_comparison/` for the FLEURS-R arm) and the OmniVoice paper's
  Table 4 averages and Table 10 per-language CERs (`assets/fleurs102_omnivoice_paper.json`,
  arXiv 2604.00688v3). Real speech and OmniVoice are the paper's numbers, not re-run. Its
  sentences open in the drill-down drawer like any board cell: each language is a leaf
  `results/<system>/{fleurs_multilingual_102,fleurs_r_matched}/<lang>/` whose `wav.scp`,
  `wav_res_ref_text.wer` (the item's CER, the scored reference and transcript) and
  `spk_simi_scores.txt` (SIM-o ×100) the FLEURS-102 adapter's `report` step writes, with the
  sets' `data/<set>/<lang>/` lists.
- **Reliability views** are the interactive twins of the `scripts/plots/tufte_*` plates
  (p99 + bootstrap CI, survival overlay, small multiples, slopegraph), rendered as
  native SVG from `reliability.json` — built by
  `scripts/results_doc/build_reliability.py`, which reuses `scripts/plots/tufte_common.py`
  so the edit counts match the plates exactly.
- **Speaking-rate views** are the interactive twin of `scripts/prosody/speaking_rate_dist.py`
  (d ref · bootstrap CI ranking, and per-system pace distributions drawn from the char/s
  quantile functions), rendered from
  `speaking_rate.json` — built by `scripts/results_doc/build_speaking_rate.py`, which
  reuses the metric itself so the char/s, W2 distances and split-half ceiling match.
  Durations are each file's Silero VAD speech span (16 kHz), and only the utterances
  the ASR heard with WER ≤ 20% are scored (the tooltip shows the share kept).
  One panel per (test-set, language): char/s is only comparable within a language.
- **Per-utterance (joined by `uid`):** the leaf result dir —
  `results/<model>/<task>/<lang>/` for model generations, or the flat
  `results/<model>/<lang>/` for the GT/whisper baselines (e.g. `gt_clean/en`) —
  reading `wav.scp`, `wav_res_ref_text.wer`, `sota_mos_scores.txt`,
  `spk_simi_scores.txt`, `spk_simi_scores.xutt.txt` (in-the-wild: similarity to a
  held-out real recording of the speaker), and optionally `pause_metadata.tsv`.
- **Targets / reference voice:** `data/<task>/<lang>/` — `text`, `prompt_text`,
  `prompt_wav.scp`, `target_wav.scp` (the held-out recording, in-the-wild)
- **Audio:** streamed from `results/.../wavs/*.wav` (generated) and
  `data/.../waveform/*.wav` (reference) via `/api/audio` with HTTP Range support.
- **Pronunciation items:** each system's `results/<model>/homograph_clean/<lang>/` leaf (`gop.txt` verdicts and
  `wavs/`) against `data/homograph_clean/<lang>/provenance.json`, joined per language by
  `scripts/results_doc/pron_items.py`; a leaf generated or scored on fewer than 98% of the current items is listed, not shown.
- **Family-set items:** a family leaf's drawer (`/api/utterances?task=<set>`) also carries, per item, what it asked
  for, what the scorer heard and the verdict, read from the family's own scorer files by
  `scripts/results_doc/set_items/` (one adapter per family; the report's failure rule applied as
  `build_conditions.py` applies it; the verdict in every draw on disk), and the set's descriptor (`set`).

## Sharing

The explorer's data snapshot lives in two directories with distinct roles, so a
fresh clone renders without any of the heavy private inputs:

- **`scripts/results_doc/_cache/`** — gitignored *build scratch*. The `build_*`
  scripts write here; it mixes large derived intermediates and host-specific paths
  and is rebuilt from the full `results/` tree and the `data/` manifests. Never committed.
- **`explorer/snapshot/`** — the **committed**, portable payload: only the small
  aggregate JSONs the views need (`results_snapshot.json`, `reliability.json`,
  `frequency.json`, `speaking_rate.json`, `mpm_dist.json`, `capability_index.json`,
  `families.json`, `voice_rarity.json`, `likelihood.json`, `scaling.json`, `panels.json`; no host paths). This is what ships with the
  repo — the full allowlist is `PUBLISHED` in
  `scripts/results_doc/publish_snapshot.py`.

`scripts/results_doc/publish_snapshot.py` copies the curated allowlist from scratch
into the committed snapshot — an explicit, reviewable step (the last stage of
`run.sh`), so scratch is never committed by accident and the shipped data only
changes when someone publishes. `publish_snapshot.py --check` verifies they're in
sync (CI / pre-commit). `serve.py` resolves each file to the **newer** of the
scratch copy and the published copy (so an old or aborted build's scratch file
can't shadow a freshly pulled snapshot) — the same server serves fresh data
locally and the shipped snapshot on a clone, with no `.gitignore` special-casing.
`/api/meta` reports each file's chosen source + mtime under `snapshot_files`, and
the server warns on stderr when the set mixes live and published vintages (e.g.
after a partial rebuild).

Per-utterance **drill-down + audio** read the local `results/` and `data/` trees
live (mostly un-shipped: multi-GB wavs, absolute-path `.scp`), so playback works
only where those exist — the origin host or a tunnel to it, not a bare clone. The
aggregate views work everywhere.

### Static site (GitHub Pages)

`.github/workflows/pages.yml` runs `explorer/build_static.py --out _site` on every
push/PR: the page and scripts verbatim plus each aggregate route pre-rendered as
`api/<name>.json` by `serve.py`'s own builders, marked `window.ZTTS3_STATIC` so the
client reads those files instead of the API. It deploys from `main` only while the
repository is public (a Team-plan Pages site is world-readable even from a private repo);
making the repo public triggers the deploy. The local listening tools and the
pronunciation instrument presentation are not on the site.

The static drill-down and the pronunciation items come from Cloudflare R2
(`explorer/r2_media.py`): `export` writes the rows of every board cell and of every family
leaf the families view charts as `utt/<model>/<board task or set>/<lang>.json`, the
pronunciation view's items as `pron/<lang>.json`, and every referenced wav as 64 kbps
mono Ogg Opus (Safari ≥ 18.4)
into a private bucket, resumably (`--prune` leaves the bucket holding exactly that);
`publish` (at release) sets CORS for the Pages origin, enables the bucket's
Cloudflare-managed public URL (`https://pub-<bucket id>.r2.dev`), and sets the
`ZTTS3_MEDIA_URL` repository variable that the build passes as `--media-url`. Without
it the drawer reports the cell as not published and the pronunciation view's item table
says its items are not published. Credentials: `.env.example`.
Before release, `r2_media.py stage --port 28440` previews exactly that site with the
still-private bucket from one loopback origin
(`http://localhost:28440/ZTTS3-Eval/index.html`, e.g. over `ssh -L 28440:localhost:28440`).

## API

| route | returns |
|---|---|
| `GET /api/snapshot` | aggregate rows + sorted `models`/`tasks`/`sets` |
| `GET /api/meta` | row count + the option lists + `panels` (coreset provenance) + `snapshot_files` (per-file data vintage) |
| `GET /api/rows?offset=&limit=` | paginated snapshot rows — what the client actually loads the board from |
| `GET /api/utterances?model=&task=&lang=[&panel=]` | per-utterance rows joined by uid (`spk_xutt` and `target_url` on in-the-wild); `panel` restricts to that panel's items and attaches each weight `w`; on a family set (`task=<set>`) each row also carries `item` (verdict, draws, expected vs heard, evidence, tags, focus span, failure) and the response the set's descriptor `set` |
| `GET /api/audio?path=<repo-relative .wav>` | wav stream (206 on `Range:`, 416 past EOF) |
| `GET /api/reliability` | survival / p99 / slopegraph / duration-conditioned failure payload (tufte plates + length bins) |
| `GET /api/speaking_rate` | per-(set,lang) char/s d_ref + CI + quantile function per system |
| `GET /api/mpm_dist` | per-language MPM spans + per-system means, by raw system id (prosody view, contour mode) |
| `GET /api/capability_index` | per-system ECI-style capability index over declared languages + 90% bootstrap CI + coverage (core languages scored and `declared`, out-of-distribution scores `excluded`, family items, `families_only`) + item curves; the prosody, reading and every-language indices are its `prosody`, `reading` and `all_languages` members, same shape (indices view) |
| `GET /api/families` | family cells (the reading families and the item-bank families), normalizer pairs, cases, classes, 3-draw discreteness and folder coverage (families view) |
| `GET /api/voice_rarity` | prompt-speaker rarity quintiles (training MECT-B2, within-lang k-NN, acoustic extremity) stratifying `spk_xutt`, `spk`, gap and WER (voice view) |
| `GET /api/fleurs102` | per system: FLEURS-Multilingual-102 averages and per-language CER / SIM-o with the run's protocol, its FLEURS-R arm (coverage, the all-matches and complete-languages scopes, per language); the paper's real-speech and OmniVoice averages and per-language CERs (fleurs-102 page) |
| `GET /api/pron_items?lang=en\|zh\|ja` | one language's homograph items: the text, the intended reading, each shown system's verdict, instrument evidence and clip (`/api/audio` URLs), and the leaves not shown with their state (pronunciation view) |

`/api/audio` only serves `.wav` and refuses any path that escapes `--root` (after
resolving symlinks) unless it resolves under an `--allow-root` dir; the
`model`/`task`/`lang`/`panel` query parameters are each constrained to a single
plain path component.

Any API route also answers as JSONP (`?cb=<name>`) for content-inspection proxies
that mangle large `application/json` bodies — gated on a per-process random token
(`?t=`) minted into `index.html` at serve time, so a foreign origin can't read the
data via `<script src>`.

## UI notes

- The console's first row holds the **views**, grouped — *compare* (board, grid, indices,
  listen), *analyze* (reliability, voice, prosody), *reading* (pronunciation,
  families), *research* (scaling) — and the **systems** scope; its second row
  the board's task, **langs**, **metric** and filter, then the **compare** bar. Each view
  has a deep link, `#view=<key>`; the prosody view adds
  `&mode=distances|speaking|mpm`, and the pre-merge `#view=speaking` / `#view=mpm` links
  open those modes. The board opens on
  the full task with the most systems (references and training checkpoints aside; today
  in-the-wild), panels after it. The board
  has no metric dropdown (every metric is a column, its heading saying which end is
  better; click a header to sort); the metric
  dropdown drives the grid's heatmap and sets the board's sort. Gauges are normalized
  across the visible real models (GT rows excluded from scaling and tagged `GT`); N has
  none. System
  names carry their cloning-condition marker (`rd_common.COND_MARKER`: † no transcript,
  ◇ x-vector only, ‡ preset voice; hover for the provenance) with the legend under the
  board. Each view opens on a one-line summary; its methodology sits behind a
  **Methodology** disclosure whose open state every view shares (kept across reloads).
- **systems** scope (`&sys=checkpoints|all`): training checkpoints
  (`zonos3-<run>-step<N>_<cond>`, the rate30 variants) are named
  `zonos3-large · 96.8k reference` and hidden from every peer view until the scope asks
  for them; references and compared systems always show. Likelihood and scaling group
  their own systems and ignore it.
- **compare** set (`&cmp=a,b,c`): up to three systems, added from the console's list, a
  board row's `+`, or any drawer's **+ compare**. The board and grid mark their rows,
  every chart rests the other systems at low opacity while nothing is hovered (`dim
  others`, `&cmpdim=0` turns it off), and the homograph item table puts their columns
  first. The first member is the **Δ reference**: the board shows each value's plain
  difference from it (blue better, gold worse; the intervals are not paired, so a small
  Δ can be noise), the grid's **Δ vs ①** mode (`&gmode=delta`) colours each cell by that
  difference. Clicking a member's name makes it the reference.
- A language picked in one view (or one / every language on the board) is the one the
  other views open on when their data has it.
- **langs** picks the set of languages the board and grid show and average: a popover of
  language chips (click toggles, double-click keeps only that one) with **all**, **none**,
  **every system** (the languages every system on the task is scored in, so every row
  averages the same ones) and **fully scored** (the languages where every system has
  every metric the task carries, so the average fills every column — stricter, because
  the ×ceil prosody factors only exist where a system has ≥ 100 utterances heard at
  WER ≤ 20%). A task switch keeps the picked languages the new task has; switching into a
  panel picks all of its languages.
  - **every language** (the default) is the `ALL` row: the unweighted macro over the
    set's language basket, built by `build_results.py` from the same rows as
    `RESULTS_CURRENT.md`'s headline macros, so the two never disagree; on a panel task it
    is the weighted panel estimate, with its interval.
  - **a subset** is the mean over the picked languages, computed in the page
    (`aggregateRows`), with no interval; over every language it reproduces the `ALL`
    row exactly.
  - **one language** is that language's rows, and a row opens its utterances.
  - Either aggregate needs the system scored in every averaged language: a system scored
    on fewer stays with a `k/N langs` tag and no numbers. Clicking an aggregate row lists
    the per-language pieces, worst first. The grid shows the aggregate column (`ALL` or
    `SEL`) followed by the picked languages; clicking a model name opens its breakdown.
- **board** and **grid** use an app layout: the masthead and console stay put, the page
  does not scroll, and the table fills the rest of the window and scrolls on its own
  with its column headings pinned (the grid also pins the model column and corner
  cell). The chart views scroll as ordinary pages.
- **grid** view: model × language heatmap for the active metric (orange = worse, blue =
  better). The colour range defaults to the min–max of the per-language cells of real
  models (baselines and the ALL column excluded); the **colour range** knob beside the legend, under the grid,
  clips that range to percentiles (`clip` p5–p95 etc., against outliers) or pins an
  exact `min`/`max` per metric (`auto` resets). Cells outside the range take the end
  colour; the legend prints the range's end values. **hardest first** (`&gcols=hard`)
  orders the language columns by the shown systems' mean, worst first.
- **listen** view (`listen.js`): the sentences of a set and language that every compared
  system generated, each member's clip with its WER / CER, SOTA-MOS and speaker
  similarity beside the prompt and (in-the-wild) the held-out real recording; sorted by
  the members' WER spread, member ①'s WER or item order (`&lstask`, `&lslang`,
  `&lssort`).
- **indices** view: one score per system, fit like Epoch's Capabilities Index (item
  response theory; `scripts/results_doc/build_capability_index.py`), ranked with its 90%
  bootstrap interval. **capability** fits every metric × set × language item of both
  sets plus the reading families' headline grades × language (`families.json`): five
  dimensions weigh equally — intelligibility (with longform and oration WER), voice,
  quality, prosody (with emotion match) and reading (entityx, norm, homograph, joyo,
  nsw). A system needs ≥ 4 items; one scored on the families alone (kokoro, zonos2, the
  zonos3-rl systems) is tagged **families only** and placed through the three systems
  scored on both. **reading** is Epoch's domain-specific index: the reading items keep
  the capability fit's difficulty and slope, each system is refit on its reading scores
  alone (≥ 2 families scored within 5–95%), on the capability scale. **prosody** fits the
  prosody metrics only (pace, pauses, pitch and contour weighing equally). All three score
  a system only on the languages its developers declare (model card, README or paper; for
  our own models, the languages of their training data — `assets/system_languages.json`,
  cited per system): a language it was never built for is out of distribution and would
  measure breadth, not quality. **all languages** is the capability fit over every scored
  language, out-of-distribution ones included. All anchor real
  speech = 100 and `zonos2_accurate` = 50 (the reading index inherits the capability
  scale: neither anchor has reading scores), and the ranking, over-time and parameters
  modes all work on each. Grey rows are not scored on every language they declare (on the
  reading index: every reading item; on all languages: every language); their index is
  still on the common scale, with a wider
  interval. The axis spans the point estimates, so an interval running past it is cut at
  the edge with an arrowhead (the tooltip has the full range). **over time** plots the
  same index against each system's release date (`rd_common.RELEASES`, source in
  the tooltip), with the frontier: the best system scored on every language it declares,
  released by then. Zyphra systems are orange; real speech is the dashed level at 100. **parameters** plots
  the index against each system's published model size (`rd_common.PARAMS`: the LM /
  backbone the developer names, codecs excluded; log scale) with the size frontier, the
  best system scored on every language at or below that size. Mixture-of-experts models
  sit at their total parameters; the active count is in the tooltip. Clicking a system (any
  mode) pins it and opens its **breakdown** under the chart: per dimension (with its
  metrics) and per test set, the level that group's scores alone would place it at, the
  group's weight (its share of the information the fit has about the system, which is not
  the equal per-dimension residual weighting), and points = weight × level, which add up
  to the index. Under it, **Interpreting the index** (Epoch's "Interpreting the ECI")
  turns index values back into scores: one panel per measurement (a metric on a test
  set) with the fitted curve of each language item, `sigmoid(slope · (index −
  difficulty))` mapped back to the metric's own unit (`items` and
  `method.metrics[k].native` in `capability_index.json`, written by `item_curves`), the
  median over languages with its 10–90% band, and every (index, score) observation as
  a dot. Filters: dimension, saturation (the best system's score as a share of the
  scale: under 30%, 30–70%, over 70%) and language; hover reads the expected score at
  any index, and a pinned system's dots and index are marked in every panel.
  Measurements scored for fewer than 3 systems (today the Clean set, GT only) have no
  usable curve and are listed under the panels.
- **coreset panels** (`clean_mini`, `clean_delta`, and the in-the-wild twins —
  see [../docs/coreset.md](../docs/coreset.md)) appear as ordinary tasks, captioned
  in the picker with their kind and size. They are *not* ordinary boards:
  - Cells are the **weighted** panel estimator, `Σ w·y` over the language's selected
    items — not the leaf's `.wer` footer, which is an unweighted mean over the same
    items and so a different (wrong) estimator. `build_results.py` re-aggregates
    panel leaves from the per-uid score files to get this right; the per-language
    cells macro-average to exactly what `scripts/coreset/score_panel.py` reports.
  - WER and MOS cells carry their **95% bootstrap CI** underneath, because a
    subsample's sampling error is the point.
  - **Every row that can be derived is**. A panel is a weighted subset of its source
    task, so for any system already scored on the full task the panel estimate is that
    leaf restricted to the panel's uids — same generations, same texts, same prompts,
    which is how `scripts/coreset/validate.py` computed them offline. Without this
    backfill a panel board shows only the two or three systems someone re-ran on the
    panel task. This also covers the **GT / Whisper floors**, which are only ever
    scored on the full task: the full-set floor belongs to a different item set and
    would misstate every "vs GT" read.
    - Rows generated on the panel task itself are tagged `run`; everything else is
      derived, i.e. what the panel *would* have said, not an independent trial of it.
      On the two systems that have both, the two agree to 0.02 pt macro WER_CLIP.
    - A leaf missing part of the panel renormalises the weights over what it has, so
      it estimates a slightly different population; the covered share is shown as an
      orange `%` tag, and anything under `MIN_PANEL_COVERAGE` (90%) is dropped and
      listed on stderr rather than quietly averaged.
  - A scope note sits above the board: `mini` estimates the full-set level, `delta`
    resolves *differences only* and its level is biased by construction. Note the
    delta panels put k=200 across 35 languages, so a per-language delta cell rests on
    3–9 items and systems routinely tie on it — the delta panel's power is in the
    paired aggregate (`score_panel.py`), not in these cells.
  - The drawer follows suit — it shows only the panel's utterances (for a baseline,
    its full leaf filtered down), weights its summary, and prints each item's `w`.
    A derived mini row needs a leaf on disk: `results/<model>/<task>_mini` is then a
    symlink to the system's own `<task>` dir. That alias is for browsing only;
    `utils.benchmark.is_panel_alias` makes scoring and `build_results.py` skip it (the
    row stays derived), so delete the symlink before generating a real panel run.
- **reliability** view: the `tufte_*` plates live — pick a dataset (TTS systems, read
  speech or in the wild, listed first and opened by default; then the English duration
  ladder from single-request sentences/longform to harnessed speeches; then the GT sets
  FLEURS-R / YODAS3 / ASR-backend; then the condition cross) and a chart type (p99 · CI,
  survival overlay, small multiples, slopegraph, and **vs duration** — failure rate,
  runaway rate, P(edits ≥ 5) and normalized edits/100 tokens conditioned on unconfounded
  expected speaking duration or reference token count). The **All N languages** chip aggregates over the task's
  languages that at least two systems produced, restricted to the systems that cover all
  of them; each language chip holds every system that ran it. In the survival overlay,
  click a legend chip to drop or restore a language; best / least-reliable /
  most-catastrophic are auto-highlighted. Pinning a system of a core set offers its
  worst generations: its drawer on the picked language, worst first.
- **voice** view (`voice.js`, in-the-wild): one dumbbell per system — speaker similarity
  to a held-out real recording of the speaker (filled) and to the prompt clip (ring); the
  gap is how much the clone matches the prompt recording rather than the speaker. The
  green rule is two real recordings of one speaker (the GT row's held-out similarity).
  Rows sort by held-out similarity or by the prompt gap (`&vsort=gap`). Systems without
  the metric in the picked scope are listed under the chart.
- **prosody** view: one view, three modes on a seg under its head (each mode its own
  section, `#prosody-view`, `#sr-view`, `#mpm-view`, shown one at a time with the same
  head and seg). Real speech is green throughout and never ranked among the systems.
  - **distances** (`prosody.js`, in-the-wild): six panels — pace, pauses and pitch range
    as multiples of the real-speech split-half ceiling, and the paired duration,
    pause-count and pitch-range distances to the held-out recording — in one shared
    system order. On **all N languages** each ◆ is the mean over the panel's basket (the
    languages every shown system has; while it holds fewer than 3, the system with the
    fewest languages is dropped and listed); a language chip shows one dot per system.
  - **speaking rate** (`speaking_rate.js`): `scripts/prosody/speaking_rate_dist.py` live —
    pick the set (Clean (FLEURS-R), In-The-Wild (YODAS3)), then the language within it,
    then a chart type. Switching set keeps the current language where that set has it.
    **d · CI** ranks systems by how far their char/s distribution (over Silero VAD speech
    spans, WER ≤ 20% utterances) sits from real speech, value = d ref (×ceiling); the
    green rule is the split-half ceiling (real speech against itself at finite n).
    **distribution** gives each system one row on a shared char/s axis: a density ridge
    (estimated from its quantiles) for the shape, a p25–p75 bar with p10/p90 whiskers and
    a median tick, real speech's middle half and median as a green band and line through
    every row (its shape outlined faintly in each), and median char/s, % vs the
    real-speech median and d ×ceil on the right. Rows sort fastest-first or closest-first
    (by d ref). The axis spans every row's p10–p90, so one extreme system cannot squash
    the rest; ridge tails beyond it are clipped. The real-speech series and its split-half
    twin (`real speech · reference half`) sit on top. NB char/s is never comparable
    across languages, so each panel is a single language. The mode opens on the set with
    the most system series (its **all N languages** chip when a system is scored on every
    language, else English); that chip ranks systems by d ref averaged over the set's
    languages (only systems scored on every one), with no interval, and greys out
    **distribution** (tooltip says why) until a language is picked.
  - **contour (MPM)** (`mpm.js`, Clean only): MPM span ranks systems against
    per-language anchors; 0 is real speech (green rule) and 1 the contour-scrambled
    floor. The mode button hides while no system has MPM data. The chart is one row per
    system, so it sizes its own SVG (`newSvg`, inline width/height) — a bare `<svg>`
    inside `.scope-chart` is pinned to 440px by CSS, which a viewBox honours by scaling
    the whole drawing, text and all, down to fit.
- **families** view (`families.js`): one chip per family, grouped by what it measures and
  named by its title — the reading families of
  `RESULTS_CONDITIONS.md` (Part 1 and Part 3) plus `irregular`, `pseudoword`, `phoneseq`,
  `repetition`, `lengthsweep`, `punctprosody` and `stylechan`, read from their scorers'
  per-item files — as a row chart per family, language and metric with 95% item-bootstrap
  intervals, pass@k / pass^k, the failure share, the human ceiling where one exists, the
  normalizer Δ chart (entityx, norm), the per-case table (normcase), the class strip
  (nsw), a **discreteness** view (3-draw families: `0/3..3/3` split vs the i.i.d.
  Binomial null, ICC ρ with bootstrap CI, Sarle's BC, and order violations between
  paired systems such as `qwen3-0.6b → qwen3-1.7b`), and a **coverage** matrix of every
  family folder (one column per set × language). Only folders generated and scored on
  ≥ 98% of their items (pairs for punctprosody) are charted; the rest are listed with
  their state. Clicking a system's row (or a filled coverage square, or a normcase system)
  opens its items in the drawer, as a board cell does (rows are reachable by Tab and open
  with Enter): the set's grade, the verdict per
  item (✓ / ✕, or the value) with its draws, what the item asked for against what the
  scorer heard, and the clip; a seg keeps all / fails / passes (or orders by the worst).
- **scaling** view (`scaling.js`): same-recipe scaling arms (`assets/scaling_arms.json`,
  including `qwen3_tts_params`, `zonos3_train_steps` 15k→60k, `zonos3_rl_posttrain`
  60k→R2-GRPO (Mini)→R4-Win→R4-Win-Shortfix, and conditioning ablations) as Tufte small-multiple
  sparklines, arm-to-arm delta tables + Guttman order violations, a quanta staircase (one row per
  narrow skill of the quanta probe set: its pair accuracy at each checkpoint, fitted switch step
  and acquisition status, from `quanta.json`), and GT → codec floor → TTS dot comparisons.
  Hovering a sparkline card marks the same checkpoint in every card.
- **fleurs-102** page (`fleurs102.html`, `fleurs102.js`; linked from the view row as
  *fleurs-102 ↗*): a system's FLEURS-Multilingual-102 run beside OmniVoice's published
  numbers. The averages table (SIM-o, mean CER, languages with CER ≤ 5% / ≤ 10%) heads
  three modes (`&flmode=`): **per language**, one row per language with real speech's and
  OmniVoice's CER from the paper and the system's on a log axis, the gap to OmniVoice at the
  right (hover a row for every value and the system's SIM-o); **table**, the same numbers;
  **FLEURS-R prompts** (`restored`), the same pairs with each prompt swapped for its FLEURS-R
  recording, original → FLEURS-R on the all-matches and complete-languages scopes and per
  language. Rows sort by the gap, by CER or by name (`&flsort=gap|cer|lang`); a chip per
  system picks the run (`&flsys=`). A row opens that language's sentences in the drawer, as a
  board cell does (the FLEURS-R table's original columns: the original prompts' sentences,
  its other cells: the FLEURS-R prompts'); the drawer names the error rate CER in every
  language of these sets and shows no MOS, which the protocol does not score (app.js
  `FLEURS_SETS`). The static site does not publish these sentences.
- **pronunciation** view (`pronunciation.js`): two tabs (`&prmode=items`) — the
  pronunciation families side by side (homograph pair accuracy per language, Jōyō kanji
  readings, irregular words, regular and invented words, consonant clusters; from
  `families.json`, one shared system order), or every homograph item of a language with
  each system's verdict: click a cell to hear that system's reading and see what the
  instrument heard against the intended reading. A panel row opens that system's items
  of the set in the drawer.
- Click any row/cell to open the drill-down drawer; expand an utterance for the
  ASR diff, prompt transcript, extra measures, and the waveform players (generated,
  prompt and, in-the-wild, the held-out real recording, whose similarity is the `HO`
  chip). A cell's utterances list in item order or worst first. MOS chips are coloured
  against the real recordings' MOS of the same cell (the GT row), since in-the-wild
  prompts are noisy.

Files: `serve.py` (server) · `index.html` · `app.css` (Zyphra theme) ·
`app.js` (board/grid/drawer) · `chart_common.js` (shared chart kit:
tooltip/focus/hit/loader/resize + SVG helpers) · `reliability.js` (reliability
views) · `voice.js` · `prosody.js` (prosody view: distances) · `speaking_rate.js` (prosody view: speaking rate) ·
`families.js` · `scaling.js`
(same-recipe scaling arms & codec floors) · `fleurs102.html` + `fleurs102.js` (the fleurs-102 page) ·
`pronunciation.js` · `listen.js` (the compare set's clips) · `mpm.js` (prosody view: contour) · `capability.js`
(capability-index views) · `build_static.py` (static site) · `r2_media.py` (R2 media).
