// Nyaya Search page. Renders the SearchResponse and AskResponse JSON contracts
// (contracts/schema.json). On submit it calls POST /search and shows the ranked
// passages at once, then POST /ask and renders the checked answer beside them.
// Plain DOM only: response text is always set with textContent, never parsed as HTML.
"use strict";

const $ = (id) => document.getElementById(id);

function el(tag, props, children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "text") node.textContent = value;
    else if (key === "className") node.className = value;
    else if (key === "onclick") node.addEventListener("click", value);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children || []) {
    if (child === null || child === undefined || child === false) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// PDF text keeps the printed line breaks and has no blank lines between paragraphs.
// Join a break into a space only inside running text: keep it after a short line
// (a heading, the bench, the end of a paragraph) and before a numbered paragraph or
// "(i)"-style item. One character for one, so character offsets still hold.
const PARA_START = /^\s*(\d+(\.\d+)*\.\s|\(([a-z]{1,4}|\d{1,3})\)\s|HELD\b|\[)/i;

function reflow(text) {
  const lines = (text || "").split("\n");
  let out = lines[0];
  for (let i = 1; i < lines.length; i++) {
    const prev = lines[i - 1].trim();
    const next = lines[i];
    const join = prev.length >= 33 && next.trim() !== "" && !PARA_START.test(next);
    out += (join ? " " : "\n") + next;
  }
  return out;
}

// --- theme -------------------------------------------------------------------------------

function currentTheme() {
  const set = document.documentElement.dataset.theme;
  if (set === "light" || set === "dark") return set;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function syncThemeToggle() {
  $("theme-toggle").setAttribute("aria-pressed", String(currentTheme() === "dark"));
}

function toggleTheme() {
  const next = currentTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("nyaya-theme", next); } catch (_) { /* private mode */ }
  syncThemeToggle();
}

// --- notices and health ------------------------------------------------------------------

function renderNotices(notices) {
  const list = $("notice-list");
  clear(list);
  for (const n of notices || []) list.append(el("li", { text: n }));
}

// llm.stream on the server (from /health): write the answer through
// POST /ask/stream, showing draft sentences until the checked answer replaces them.
let streamAnswers = false;

async function loadNotices() {
  try {
    const r = await fetch("/health");
    if (!r.ok) return;
    const h = await r.json();
    streamAnswers = h.stream === true;
    renderNotices(h.notices);
    if (h.active_version) {
      $("index-version").textContent = "Index " + h.active_version;
      $("index-version").hidden = false;
    }
  } catch (_) {
    // The page still works; each response carries its notices.
  }
}

// --- passage and citation details ----------------------------------------------------------

const ZONE_LABELS = {
  issue: "Issue for consideration (editorial summary)",
  editorial: "Headnote (editorial summary)",
  judgment: null,
};

const OPINION_LABELS = { dissenting: "Dissenting opinion", concurring: "Concurring opinion" };

function judgmentLink(ref) {
  return "/judgment/" + encodeURIComponent(ref.judgment_id) +
    "?highlight=" + encodeURIComponent(ref.chunk_id);
}

function plural(list, one, many) {
  return (list.length === 1 ? one : many) + " " + list.join(", ");
}

// "[2025] 1 S.C.R. 230, 2025 INSC 31, para 13, p. 236"
function citationText(ref) {
  const parts = [ref.scr_citation];
  if (ref.neutral_citation) parts.push(ref.neutral_citation);
  if (ref.paras && ref.paras.length) parts.push(plural(ref.paras, "para", "paras"));
  if (ref.pages && ref.pages.length) parts.push(plural(ref.pages, "p.", "pp."));
  return parts.filter(Boolean).join(", ");
}

// The line a lawyer pastes into a brief: "Case v. State, [2025] 1 S.C.R. 230, para 13, p. 236".
function citationLine(ref) {
  return ref.case_name + ", " + citationText(ref);
}

function refTags(ref) {
  return [ZONE_LABELS[ref.zone], OPINION_LABELS[ref.opinion_type]]
    .filter(Boolean)
    .map((l) => el("span", { className: "tag", text: l }));
}

function refDetails(ref) {
  return el("span", { className: "ref" }, [
    el("a", { href: judgmentLink(ref), className: "case-name", text: ref.case_name }),
    el("span", { className: "cite-text", text: ", " + citationText(ref) }),
    ...refTags(ref),
  ]);
}

// "Copy citation": shown only where the clipboard is available (https or localhost).
function copyButton(getText, label) {
  if (!navigator.clipboard || !window.isSecureContext) return null;
  const name = label || "Copy citation";
  const b = el("button", { type: "button", className: "text-button", text: name });
  b.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(getText());
      b.textContent = "Copied";
    } catch (_) {
      b.textContent = "Copy failed";
    }
    setTimeout(() => { b.textContent = name; }, 1600);
  });
  return b;
}

// A verified citation, set as a sidenote: the reference, the quote, the stamp.
function renderCitation(c) {
  return el("li", { className: "citation" }, [
    el("span", { className: "ref" }, [
      el("span", { className: "label", text: c.passage_label }),
      el("a", { href: judgmentLink(c), className: "case-name", text: c.case_name }),
      el("span", { className: "cite-text", text: ", " + citationText(c) }),
      ...refTags(c),
    ]),
    el("blockquote", { text: "“" + c.quote + "”" }),
    el("div", { className: "citation-foot" }, [
      el("span", { className: "stamp", text: "Quote checked", title: "Code found this quote word for word in the cited passage" }),
      copyButton(() => citationLine(c)),
    ]),
  ]);
}

// A plain list of PassageRefs (no text): used when /search gave no passages.
function renderPassages(passages, refusedNote) {
  return el("ol", { className: "passages" }, passages.map((p) =>
    el("li", { className: "passage" + (refusedNote ? " not-answer" : "") }, [
      refDetails(p),
      refusedNote ? el("span", { className: "tag warn", text: "Does not answer the question" }) : null,
    ])));
}

// --- tabs (narrow screens) -----------------------------------------------------------------

function selectTab(name) {
  document.querySelector(".results-grid").dataset.tab = name;
  $("tab-answer").setAttribute("aria-selected", String(name === "answer"));
  $("tab-sources").setAttribute("aria-selected", String(name === "sources"));
}

const tabsShown = () => getComputedStyle(document.querySelector(".tabs")).display !== "none";

// --- sources (POST /search) ----------------------------------------------------------------

const sources = new Map(); // chunk_id -> { card, textEl, text, toggle }

function formatDate(iso) {
  if (!iso) return null;
  const d = new Date(iso + "T00:00:00");
  if (isNaN(d)) return iso;
  return d.toLocaleDateString("en-IN", { day: "numeric", month: "short", year: "numeric" });
}

// Qwen3-Reranker probabilities saturate: a clear question's top passages can all
// score 0.999x, so showing the probability gives every card "1.00" and a full bar.
// The bar instead compares log-odds with the best passage in this result set:
// 1 for the best, less for weaker ones, 0 at or below p = 0.5.
function relevanceShare(score, top) {
  const logit = (p) => {
    const q = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
    return Math.log(q / (1 - q));
  };
  const best = logit(top);
  if (!(best > 0)) return 0;
  return Math.max(0, Math.min(1, logit(score) / best));
}

function scoreView(p, ctx) {
  const score = p.rerank_score;
  if (score === null || score === undefined) return null;
  const pct = relevanceShare(score, ctx.topScore) * 100;
  const bar = el("span", { className: "score-bar", "aria-hidden": "true" }, [el("span")]);
  bar.firstChild.style.width = pct.toFixed(0) + "%";
  const prob = "reranker probability " + score.toFixed(4);
  return el("span", {
    className: "score",
    title: capitalise(prob) + ". The bar compares log-odds with the top passage in this list.",
  }, [
    bar,
    "rank " + p.rank + " of " + ctx.count,
    el("span", { className: "visually-hidden", text: ", " + prob }),
  ]);
}

function sourceCard(p, ctx) {
  const text = reflow(p.text);
  const textEl = el("div", { className: "source-text", text });
  const card = el("li", { className: "source", id: "src-" + p.rank, tabindex: "-1" });
  const toggle = el("button", {
    type: "button",
    className: "text-button",
    text: "Show full passage",
    "aria-expanded": "false",
    onclick: () => setOpen(card, !card.classList.contains("open")),
  });
  card.append(
    el("div", { className: "source-head" }, [
      el("span", { className: "rank", text: String(p.rank) }),
      el("span", { className: "source-title" }, [
        el("a", { href: judgmentLink(p), text: p.case_name }),
      ]),
      el("span", { className: "cited-as", hidden: true }),
    ]),
    el("p", { className: "source-meta" }, [
      el("span", { text: citationText(p) }),
      p.decision_date ? el("span", { text: formatDate(p.decision_date) }) : null,
      ...refTags(p),
      scoreView(p, ctx),
    ]),
    textEl,
    el("div", { className: "source-actions" }, [
      toggle,
      el("a", { href: judgmentLink(p), text: "Open in judgment" }),
      copyButton(() => citationLine(p)),
    ]),
  );
  sources.set(p.chunk_id, { card, textEl, text, toggle });
  return card;
}

function setOpen(card, open) {
  card.classList.toggle("open", open);
  for (const s of sources.values()) {
    if (s.card === card) {
      s.toggle.textContent = open ? "Show less" : "Show full passage";
      s.toggle.setAttribute("aria-expanded", String(open));
    }
  }
}

function searchBanner(data) {
  if (data.status === "refused" && data.passages.length) {
    return "No passage scored above the refusal threshold. These are the nearest passages; " +
      "they may not answer the question.";
  }
  if (data.status === "refused") return "No passage matched the question.";
  if (data.status === "no_match_with_filters") {
    return "No judgment matches the filters: " + describeFilters(data.filters_applied || {}) + ".";
  }
  if (data.status === "error") return data.passages_note || "The passage search failed.";
  return data.passages_note ? capitalise(data.passages_note) + "." : null;
}

function capitalise(s) {
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

function setSourceCount(n) {
  $("tab-sources-count").textContent = n ? "(" + n + ")" : "";
}

function renderSources(data) {
  const box = $("sources");
  clear(box);
  sources.clear();
  const n = data.passages.length;
  const secs = data.timings_ms && data.timings_ms.total ? " in " + seconds(data.timings_ms.total) : "";
  $("sources-meta").textContent = n ? n + " passage" + (n === 1 ? "" : "s") + secs : "";
  setSourceCount(n);
  const banner = searchBanner(data);
  if (banner) box.append(el("p", { className: "status-banner", text: banner }));
  const scores = data.passages.map((p) => p.rerank_score).filter((x) => typeof x === "number");
  const ctx = { count: n, topScore: scores.length ? Math.max(...scores) : null };
  if (n) box.append(el("ol", { className: "sources" }, data.passages.map((p) => sourceCard(p, ctx))));
}

// Mark `quote` inside a passage's text. The match ignores case, punctuation and
// spacing, as the code check normalises them; no match leaves the text plain.
function quotePattern(quote) {
  const words = (quote || "").match(/[\p{L}\p{N}]+/gu);
  if (!words || words.length < 3) return null;
  return new RegExp(words.join("[^\\p{L}\\p{N}]+"), "iu");
}

function unmarkAll() {
  for (const s of sources.values()) {
    if (s.textEl.querySelector("mark")) s.textEl.textContent = s.text;
    s.card.classList.remove("flash");
  }
}

function markQuote(s, quote) {
  const re = quotePattern(quote);
  const m = re ? re.exec(s.text) : null;
  if (!m) return null;
  clear(s.textEl);
  const mark = el("mark", { text: m[0] });
  s.textEl.append(s.text.slice(0, m.index), mark, s.text.slice(m.index + m[0].length));
  return mark;
}

function focusSource(chunkId, quote) {
  const s = sources.get(chunkId);
  if (!s) return false;
  if (tabsShown()) selectTab("sources");
  unmarkAll();
  setOpen(s.card, true);
  const mark = markQuote(s, quote);
  s.card.classList.add("flash");
  s.card.focus({ preventScroll: true });
  (mark || s.card).scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
  setTimeout(() => s.card.classList.remove("flash"), 1800);
  return true;
}

// After /ask: mark the cited cards, or every card when the answer is a refusal.
function annotateSources(data) {
  const cited = new Map();
  for (const s of data.answer || []) {
    for (const c of s.citations) {
      if (!cited.has(c.chunk_id)) cited.set(c.chunk_id, new Set());
      cited.get(c.chunk_id).add(c.passage_label);
    }
  }
  for (const [chunkId, s] of sources) {
    const badge = s.card.querySelector(".cited-as");
    const labels = cited.get(chunkId);
    s.card.classList.toggle("cited", !!labels);
    badge.hidden = !labels;
    badge.textContent = labels ? "Cited as " + [...labels].join(", ") : "";
    const refused = data.status === "refused";
    s.card.classList.toggle("not-answer", refused);
    const meta = s.card.querySelector(".source-meta");
    if (refused && !meta.querySelector(".tag.warn")) {
      meta.append(el("span", { className: "tag warn", text: "Does not answer the question" }));
    }
  }
}

// --- answer parts --------------------------------------------------------------------------

// Each sentence is a row: the sentence with its passage chips, and beside it (on
// wide screens) or under it the citations that support it.
function renderAnswer(sentences) {
  return el("ol", { className: "answer" }, sentences.map((s) => {
    const chips = s.citations.map((c) => el("button", {
      type: "button",
      className: "chip",
      text: c.passage_label,
      title: "Show this passage in the sources",
      "aria-label": "Show passage " + c.passage_label + " in the sources",
      onclick: () => {
        if (!focusSource(c.chunk_id, c.quote)) location.href = judgmentLink(c);
      },
    }));
    return el("li", { className: "sentence" }, [
      el("p", { className: "sentence-text" }, [s.sentence, el("span", { className: "sentence-cites" }, chips)]),
      el("ul", { className: "citations", "aria-label": "Citations for this sentence" }, s.citations.map(renderCitation)),
    ]);
  }));
}

function renderGaps(gaps) {
  if (!gaps || !gaps.length) return null;
  return el("div", { className: "gaps" }, [
    el("h3", { text: "Not covered by the passages" }),
    ...gaps.map((g) => el("p", { text: g })),
  ]);
}

const REASONS = {
  unknown_label: "cites a passage label that was not retrieved",
  quote_not_found: "the quote does not appear in the cited passage",
  quote_length: "the quote is not 8 to 40 words long",
  uncited_case_name: "names a case that is not among the passages",
  no_citation: "has no citation",
};

// Unverified sentences show only the sentence, the labels the model gave and the
// reason. They never show case names, citations or quotes.
function renderUnverified(items) {
  if (!items || !items.length) return null;
  const n = items.length;
  return el("details", { className: "unverified" }, [
    el("summary", { text: "Show " + n + " sentence" + (n === 1 ? "" : "s") + " that failed the check" }),
    el("p", { className: "hint", text: "These sentences failed the citation check. Do not rely on them." }),
    el("ul", {}, items.map((u) =>
      el("li", {}, [
        el("p", { text: u.sentence }),
        el("p", { className: "why" }, [
          "Labels: " + (u.labels.length ? u.labels.join(", ") : "none") + ". ",
          "Not verified: " + (REASONS[u.reason] || u.reason) + ".",
        ]),
      ]))),
  ]);
}

function seconds(ms) {
  return (ms / 1000).toFixed(ms < 10000 ? 1 : 0) + " s";
}

function renderTimings(data) {
  const t = data.timings_ms || {};
  const v = data.versions || {};
  const parts = Object.entries(t).map(([k, ms]) => el("span", { text: k + " " + Math.round(ms) + " ms" }));
  if (v.index_version) parts.push(el("span", { text: "index " + v.index_version }));
  if (v.llm_model) parts.push(el("span", { text: "model " + v.llm_model }));
  const out = [];
  if (v.reranker_fallback_used) {
    out.push(el("p", { className: "note", text: "The fallback reranker was used, so the passage order may be less precise." }));
  }
  out.push(el("details", { className: "run-info" }, [
    el("summary", { text: t.total ? "Answered in " + seconds(t.total) : "Run details" }),
    el("p", { className: "timings" }, parts),
  ]));
  return out;
}

function describeFilters(f) {
  const out = [];
  if (f.year_from || f.year_to) out.push("years " + (f.year_from || "any") + "–" + (f.year_to || "any"));
  if (f.judge) out.push("judge " + f.judge);
  if (f.act) out.push("Act " + f.act);
  if (f.outcome) out.push("outcome " + f.outcome);
  for (const [k, v] of Object.entries(f)) {
    if (!["year_from", "year_to", "judge", "act", "outcome"].includes(k)) out.push(k + " " + v);
  }
  return out.join("; ");
}

// --- one /ask response ---------------------------------------------------------------------

function title(text) {
  return el("h3", { className: "state-title", text });
}

// `haveSources`: the passages are already on the page (from /search), so the
// answer panel does not list them again.
function renderResponse(data, haveSources) {
  const out = [];
  switch (data.status) {
    case "answered":
      out.push(renderAnswer(data.answer));
      out.push(renderGaps(data.gaps));
      out.push(renderUnverified(data.unverified));
      break;
    case "refused":
      out.push(title("No judgment in the index answers this"));
      out.push(el("p", { className: "state-body", text:
        "The retrieved passages do not support an answer, so none is given." +
        (haveSources && data.nearest_passages.length ? " The nearest passages are listed under Sources." : "") +
        " Try naming the Act, the section or the legal test you have in mind." }));
      out.push(renderGaps(data.gaps));
      out.push(renderUnverified(data.unverified));
      if (!haveSources && data.nearest_passages.length) {
        out.push(el("h3", { className: "subhead", text: "Nearest passages" }));
        out.push(renderPassages(data.nearest_passages, true));
      }
      break;
    case "passages":
      out.push(title(data.route === "citation_lookup" ? "Judgment found by citation" : "Passages only"));
      if (data.passages_note && data.route !== "citation_lookup") {
        out.push(el("p", { className: "note", text: capitalise(data.passages_note) + "." }));
      }
      out.push(el("p", { className: "state-body", text: data.route === "citation_lookup"
        ? "Its issue and headnote passages are listed under Sources."
        : "No written answer for this question; the passages are listed under Sources." }));
      if (!haveSources) out.push(renderPassages(data.passages, false));
      break;
    case "no_match_with_filters":
      out.push(title("No judgment matches the filters"));
      out.push(el("p", { className: "state-body", text: "Filters: " + describeFilters(data.filters_applied || {}) +
        ". Widen the years or clear a filter, then search again." }));
      break;
    default:
      out.push(title("The answer could not be written"));
      out.push(el("p", { className: "error", text: data.passages_note || (data.notices || [])[0] || "The request failed." }));
  }
  out.push(...renderTimings(data));
  return out;
}

// --- waiting: the real stages -----------------------------------------------------------------

const STAGES = {
  rewrite: { idle: "Turn your question into a legal question", running: "Turning your question into a legal question" },
  search: { idle: "Find passages", running: "Finding passages" },
  answer: { idle: "Write the answer and check each quote", running: "Writing the answer and checking each quote" },
};

function renderPending(keys) {
  return el("div", { className: "pending" }, [
    el("ol", { className: "stages", id: "stages" }, keys.map((k) =>
      el("li", { className: "stage", "data-stage": k }, [
        el("span", { text: STAGES[k].idle }), " ", el("span", { className: "stage-time" }),
      ]))),
    ...[1, 2, 3, 4, 5].map(() => el("div", { className: "skeleton" })),
  ]);
}

function stageItem(key) {
  const list = $("stages");
  return list ? list.querySelector('[data-stage="' + key + '"]') : null;
}

// state: "running" | "done"; note: shown in place of the label when done.
function setStage(key, state, note) {
  const li = stageItem(key);
  if (!li) return;
  li.className = "stage " + state;
  li.firstChild.textContent = state === "running" ? STAGES[key].running : (note || STAGES[key].idle);
  if (state === "done") li.lastChild.textContent = "";
}

// --- form ------------------------------------------------------------------------------

function readFilters() {
  const f = {};
  for (const key of ["year_from", "year_to"]) {
    const v = $(key).value.trim();
    if (v) f[key] = parseInt(v, 10);
  }
  for (const key of ["judge", "act", "outcome"]) {
    const v = $(key).value.trim();
    if (v) f[key] = v;
  }
  return Object.keys(f).length ? f : null;
}

function updateFilterCount() {
  const n = Object.keys(readFilters() || {}).length;
  $("filter-count").textContent = String(n);
  $("filter-count").hidden = n === 0;
}

function showError(message) {
  const p = $("form-error");
  p.textContent = message;
  p.hidden = !message;
}

function errorMessage(status, body) {
  if (body && Array.isArray(body.detail)) {
    return body.detail.map((d) => d.msg).join("; ");
  }
  if (body && typeof body.detail === "string") return body.detail;
  return "The server returned " + status + ".";
}

let progressTimer = null;

// Busy state: the button, the status line, and the elapsed time on the running stage.
function setBusy(busy, label, stage) {
  $("submit").disabled = busy;
  $("progress").hidden = !busy;
  clearInterval(progressTimer);
  if (busy) {
    const start = Date.now();
    const tick = () => {
      const s = Math.floor((Date.now() - start) / 1000);
      $("progress-text").textContent = label + (s ? ", " + s + " s" : "");
      const li = stage ? stageItem(stage) : null;
      if (li) li.lastChild.textContent = s ? s + " s" : "";
    };
    tick();
    progressTimer = setInterval(tick, 500);
  }
}

// POST a JSON body; returns { data } or { error }.
async function post(path, body, signal) {
  try {
    const r = await fetch(path, {
      method: "POST",
      headers: { "content-type": "application/json", accept: "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    let data = null;
    try { data = await r.json(); } catch (_) { data = null; }
    if (!r.ok || !data) return { error: errorMessage(r.status, data) };
    return { data };
  } catch (e) {
    if (e && e.name === "AbortError") return { aborted: true };
    return { error: "Could not reach the server. Check the connection and search again." };
  }
}

// --- stream, then replace (POST /ask/stream) -------------------------------------------
// The server sends one JSON event per line: "draft" (an unchecked sentence),
// "reset" (drop the drafts), then "final" with the same AskResponse as /ask.
// Drafts are shown as text only, marked as unchecked, and the checked answer
// replaces them entirely. Any failure returns { failed } so the page falls back to /ask.

function renderDrafts(drafts) {
  const box = $("answer");
  clear(box);
  if (!drafts.length) {
    // a reset: the answer is being written again without streaming
    box.append(renderPending(["answer"]));
    setStage("answer", "running");
    return;
  }
  box.append(el("div", { className: "draft", "aria-busy": "true" }, [
    el("p", { className: "draft-note", text: "Draft. Checking quotes…" }),
    el("ol", { className: "draft-sentences" }, drafts.map((s) => el("li", { text: s }))),
  ]));
}

async function askStream(body, signal) {
  let r;
  try {
    r = await fetch("/ask/stream", {
      method: "POST",
      headers: { "content-type": "application/json", accept: "application/x-ndjson" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (e) {
    return e && e.name === "AbortError" ? { aborted: true } : { failed: true };
  }
  if (!r.ok || !r.body) return { failed: true };
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  const drafts = [];
  let buffered = "";
  let final = null;
  const handle = (text) => {
    if (!text.trim()) return;
    const event = JSON.parse(text);
    if (event.type === "draft" && typeof event.sentence === "string") {
      drafts.push(event.sentence);
      renderDrafts(drafts);
    } else if (event.type === "reset") {
      drafts.length = 0;
      renderDrafts(drafts);
    } else if (event.type === "final") {
      final = event.response;
    }
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffered += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffered.indexOf("\n")) >= 0) {
        handle(buffered.slice(0, nl));
        buffered = buffered.slice(nl + 1);
      }
    }
    handle(buffered + decoder.decode());
  } catch (e) {
    return e && e.name === "AbortError" ? { aborted: true } : { failed: true };
  }
  return final ? { data: final } : { failed: true };
}

let inflight = null;

// --- plain language ("I'm not a lawyer") -------------------------------------------------
// On: /rewrite turns the question into a legal research question first, and
// /search and /ask run on that. Off by default. The URL's plain=1 wins over the
// choice remembered in this browser, so a shared link repeats the same search.

let plainMode = false;
let keepWordsOnce = false; // "Search your exact words instead": skip one rewrite

function setPlain(on, remember) {
  plainMode = on;
  $("plain-toggle").setAttribute("aria-checked", String(on));
  if (remember) {
    try { localStorage.setItem("nyaya-plain", on ? "1" : "0"); } catch (_) { /* private mode */ }
  }
}

function initialPlain() {
  const p = new URLSearchParams(location.search).get("plain");
  if (p === "1" || p === "0") return p === "1";
  try { return localStorage.getItem("nyaya-plain") === "1"; } catch (_) { return false; }
}

// `rescued`: the server rewrote the question once because the words as typed
// matched no passage well enough (rewrite before refusal), not plain-language mode.
function renderSearchedAs(rw, rescued) {
  const box = $("searched-as");
  clear(box);
  if (!rw) {
    box.hidden = true;
    return;
  }
  const lines = [];
  if (rescued) {
    lines.push(el("p", { className: "searched-line", text:
      "No passage matched your words closely enough, so the question was rewritten once and searched again." }));
  }
  if (rw.rewritten) {
    lines.push(el("p", { className: "searched-line" }, [
      el("span", { className: "searched-label", text: "Searched as " }),
      el("q", { text: rw.legal_question }),
    ]));
    const again = el("button", { type: "button", className: "text-button", text: "Search your exact words instead" });
    again.addEventListener("click", () => {
      keepWordsOnce = true;
      $("ask-form").requestSubmit();
    });
    lines.push(el("p", { className: "searched-actions" }, [again]));
  } else {
    lines.push(el("p", { className: "searched-line", text: "Searched as you wrote it" + (rw.note ? ": " + rw.note : "") + "." }));
  }
  if (!rescued) {
    lines.push(el("p", { className: "searched-note", text:
      "This shows what Supreme Court judgments say. It does not tell you what applies to your situation; for that, ask a lawyer." }));
  }
  box.append(...lines);
  box.hidden = false;
}

// --- the question box grows with its text ------------------------------------------------

const growsBySelf = typeof CSS !== "undefined" && CSS.supports && CSS.supports("field-sizing", "content");

function autoGrow() {
  if (growsBySelf) return;
  const t = $("question");
  t.style.height = "auto";
  const max = Math.round(window.innerHeight * 0.4);
  t.style.height = Math.min(t.scrollHeight + 2, max) + "px";
}

function setQuestion(text) {
  $("question").value = text;
  autoGrow();
}

function showQuestion(question, filters) {
  document.body.classList.add("has-results");
  autoGrow();
  $("results").hidden = false;
  $("question-title").textContent = question;
  document.title = question + " — Nyaya Search";
  $("applied-filters").textContent = filters ? "Filters: " + describeFilters(filters) : "";
  $("applied-filters").hidden = !filters;
  selectTab("answer");
}

async function onSubmit(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  const body = { question };
  const filters = readFilters();
  if (filters) body.filters = filters;
  const rewriteFirst = plainMode && !keepWordsOnce;
  // Already rewritten (plain language), or the reader asked for their exact
  // words: the server must not rewrite it again before a refusal.
  if (rewriteFirst || keepWordsOnce) body.allow_rewrite = false;
  keepWordsOnce = false;

  if (inflight) inflight.abort();
  const controller = new AbortController();
  inflight = controller;
  const url = new URL(location.href);
  url.searchParams.set("q", question);
  if (plainMode) url.searchParams.set("plain", "1");
  else url.searchParams.delete("plain");
  history.replaceState(null, "", url);

  showError("");
  showQuestion(question, filters);
  renderSearchedAs(null);
  clear($("answer"));
  clear($("sources"));
  sources.clear();
  $("sources-meta").textContent = "";
  setSourceCount(0);
  $("sources").append(el("div", { className: "pending" }, [1, 2, 3].map(() => el("div", { className: "skeleton" }))));
  $("answer").append(renderPending(rewriteFirst ? ["rewrite", "search", "answer"] : ["search", "answer"]));

  try {
    // 0. plain language: the legal research question to search with (one LLM call)
    if (rewriteFirst) {
      setStage("rewrite", "running");
      setBusy(true, "Rewriting your question", "rewrite");
      const rw = await post("/rewrite", { question }, controller.signal);
      if (rw.aborted) return;
      const result = rw.data || { question, legal_question: question, rewritten: false, note: "kept your words (" + rw.error + ")" };
      body.question = result.legal_question;
      renderSearchedAs(result);
      setStage("rewrite", "done", result.rewritten ? "Rewrote it as a legal question" : "Kept your words");
    }
    // 1. the ranked passages, no LLM
    setStage("search", "running");
    setBusy(true, "Finding passages", "search");
    const s = await post("/search", body, controller.signal);
    if (s.aborted) return;
    if (s.data) {
      renderNotices(s.data.notices);
      renderSources(s.data);
      if (s.data.searched_as) {
        // rewrite before refusal: the passages (and the answer) are for this question
        renderSearchedAs({ rewritten: true, legal_question: s.data.searched_as }, true);
      }
      const n = s.data.passages.length;
      setStage("search", "done", n ? "Found " + n + " passage" + (n === 1 ? "" : "s") : "No passages found");
    } else {
      clear($("sources"));
      $("sources").append(el("p", { className: "status-banner", text: s.error }));
      setStage("search", "done", "Passage search failed");
    }
    // 2. the written answer, checked quote by quote
    setStage("answer", "running");
    setBusy(true, "Writing a checked answer", "answer");
    let a = null;
    await healthReady;
    if (streamAnswers) {
      a = await askStream(body, controller.signal);
      if (a.aborted) return;
      if (a.failed) {
        // drop any drafts and write the answer without streaming
        clear($("answer"));
        $("answer").append(renderPending(["answer"]));
        setStage("answer", "running");
        a = null;
      }
    }
    if (!a) a = await post("/ask", body, controller.signal);
    if (a.aborted) return;
    clear($("answer"));
    if (!a.data) {
      $("answer").append(title("The answer could not be written"), el("p", { className: "error", text: a.error }));
      return;
    }
    renderNotices(a.data.notices);
    if (a.data.searched_as && !(s.data && s.data.searched_as)) {
      // /search did not report it (it failed or timed out): /ask rewrote the question
      renderSearchedAs({ rewritten: true, legal_question: a.data.searched_as }, true);
    }
    const haveSources = sources.size > 0;
    $("answer").append(...renderResponse(a.data, haveSources).filter(Boolean));
    annotateSources(a.data);
  } finally {
    if (inflight === controller) {
      inflight = null;
      setBusy(false);
    }
  }
}

function clearFilters() {
  for (const key of ["year_from", "year_to", "judge", "act", "outcome"]) $(key).value = "";
  updateFilterCount();
}

// --- judgment view (/judgment/{path}?highlight=chunk_id) --------------------------------

function fact(term, value) {
  if (!value) return [];
  return [el("dt", { text: term }), el("dd", { text: value })];
}

// The cases this judgment cites (`cited` from GET /judgment), grouped by how the
// court treated them, in printed order. A case loaded in this index links to it
// in the reader; the others are plain text.
function citedItem(c) {
  const label = c.case_name || (c.target_path && c.target_title) || c.citation;
  const name = c.target_path
    ? el("a", { href: "/judgment/" + encodeURIComponent(c.target_path), text: label })
    : el("span", { className: "cited-name", text: label });
  const rest = [];
  if (label !== c.citation && c.citation) rest.push(c.citation);
  if (c.para) rest.push("para " + c.para);
  return el("li", null, [name, rest.length ? el("span", { className: "cited-cite", text: rest.join(", ") }) : null]);
}

function citedSection(cited) {
  if (!cited || !cited.length) return null;
  const groups = new Map();
  for (const c of cited) {
    const key = c.treatment || "other";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(c);
  }
  const linked = cited.filter((c) => c.target_path).length;
  const summary = "Cases cited (" + cited.length + (linked ? ", " + linked + " in this collection" : "") + ")";
  const body = [];
  for (const [treatment, items] of groups) {
    body.push(
      el("h2", { className: "cited-treatment", text: treatment.charAt(0).toUpperCase() + treatment.slice(1) }),
      el("ul", { className: "cited-list" }, items.map(citedItem)),
    );
  }
  return el("details", { className: "cited" }, [el("summary", { text: summary }), ...body]);
}

async function showJudgment() {
  $("ask-view").hidden = true;
  $("judgment-view").hidden = false;
  // Back to the results the reader came from, when they came from this site.
  if (document.referrer && new URL(document.referrer).origin === location.origin && history.length > 1) {
    $("back-link").textContent = "Back to results";
    $("back-link").addEventListener("click", (e) => { e.preventDefault(); history.back(); });
  }
  const box = $("judgment");
  let r = null;
  let j = null;
  try {
    // Same URL as this page, told apart only by Accept, and the HTML response has no
    // "Vary: Accept": skip the HTTP cache or the browser may hand back the page itself.
    r = await fetch(location.pathname + location.search, {
      headers: { accept: "application/json" },
      cache: "no-store",
    });
    j = await r.json();
  } catch (_) {
    j = null;
  }
  if (!r || !r.ok || !j) {
    box.append(el("p", { className: "error", text: r ? errorMessage(r.status, j) : "Could not reach the server." }));
    return;
  }
  document.title = j.title + " — Nyaya Search";
  box.append(
    el("h1", { className: "judgment-title", text: j.title }),
    el("dl", { className: "facts" }, [
      ...fact("Reported", j.scr_citation),
      ...fact("Neutral citation", j.neutral_citation),
      ...fact("Decided", formatDate(j.decision_date)),
      ...fact("Bench", (j.judges || []).join(", ")),
      ...fact("Author", j.author_judge),
      ...fact("Disposal", j.disposal),
    ]),
  );
  const cited = citedSection(j.cited);
  if (cited) box.append(cited);
  if (!j.clean_text) {
    box.append(el("p", { className: "note", text: "No PDF text is available for this judgment." }));
    return;
  }
  const text = reflow(j.clean_text);
  const h = j.highlight;
  const body = el("div", { className: "judgment-text" });
  if (h && h.char_end > h.char_start && h.char_end <= text.length) {
    const mark = el("mark", { id: "highlight", tabindex: "-1", text: text.slice(h.char_start, h.char_end) });
    body.append(text.slice(0, h.char_start), mark, text.slice(h.char_end));
    const go = () => {
      mark.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
      mark.focus({ preventScroll: true });
    };
    box.append(
      el("div", { className: "judgment-tools" }, [
        el("button", { type: "button", className: "primary", text: "Go to the cited passage", onclick: go }),
        copyButton(() => j.title + ", " + [j.scr_citation, j.neutral_citation].filter(Boolean).join(", ")),
      ]),
      body,
    );
    mark.scrollIntoView({ block: "center" });
  } else {
    body.textContent = text;
    box.append(
      el("div", { className: "judgment-tools" }, [
        copyButton(() => j.title + ", " + [j.scr_citation, j.neutral_citation].filter(Boolean).join(", ")),
      ]),
      body,
    );
  }
}

// --- start -----------------------------------------------------------------------------

syncThemeToggle();
$("theme-toggle").addEventListener("click", toggleTheme);
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", syncThemeToggle);
const healthReady = loadNotices();
if (location.pathname.startsWith("/judgment/")) {
  showJudgment();
} else {
  const form = $("ask-form");
  form.addEventListener("submit", onSubmit);
  setPlain(initialPlain(), false);
  $("plain-toggle").addEventListener("click", () => setPlain(!plainMode, true));
  $("question").addEventListener("input", autoGrow);
  window.addEventListener("resize", autoGrow);
  $("question").addEventListener("keydown", (e) => {
    // Enter submits; Shift+Enter adds a line.
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      form.requestSubmit();
    }
  });
  for (const id of ["year_from", "year_to", "judge", "act", "outcome"]) {
    $(id).addEventListener("input", updateFilterCount);
  }
  $("clear-filters").addEventListener("click", clearFilters);
  $("tab-answer").addEventListener("click", () => selectTab("answer"));
  $("tab-sources").addEventListener("click", () => selectTab("sources"));
  for (const b of document.querySelectorAll(".example")) {
    b.addEventListener("click", () => {
      setQuestion(b.dataset.q);
      form.requestSubmit();
    });
  }
  const q = new URLSearchParams(location.search).get("q");
  if (q) {
    setQuestion(q);
    form.requestSubmit();
  }
  autoGrow();
}
