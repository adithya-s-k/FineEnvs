// Wide SEC rollout viewer. Data from widesec.viz.build: data/index.json, data/ep/<key>.json, data/task/<id>.json.
"use strict";

const DATA = "data";
const MODEL_ORDER = ["gemini-3.1-pro", "kimi-k3", "gemini-3.8-flash", "qwen3.5-397b", "deepseek-v4-pro", "qwen3.5-27b",
  "qwen3.5-4b", "qwen3.5-2b", "claude-haiku-5.5", "claude-opus-5.5-low", "claude-sonnet-5.5", "gpt-6-luna"];
const MODEL_NAME = { "gemini-3.1-pro": "Gemini 3.1 Pro", "kimi-k3": "Kimi-K3", "gemini-3.8-flash": "Gemini 3.8 Flash",
  "qwen3.5-397b": "Qwen3.5-397B", "deepseek-v4-pro": "DeepSeek-V4-Pro", "qwen3.5-27b": "Qwen3.5-27B",
  "qwen3.5-4b": "Qwen3.5-4B", "qwen3.5-2b": "Qwen3.5-2B", "claude-opus-5.5-low": "Claude Opus 5.5",
  "claude-sonnet-5.5": "Claude Sonnet 5.5", "claude-haiku-5.5": "Claude Haiku 5.5", "gpt-6-luna": "GPT-6 Luna" };
const DESIGN_ORDER = ["solo", "solo_long", "independent", "team2", "team3", "team", "team8", "boss2", "boss3", "boss", "closed_book"];
const DESIGN_NAME = { solo: "Solo, 40 calls", solo_long: "Solo, 160 calls", independent: "Independent ×4, vote",
  boss: "Boss + 3 workers", boss2: "Boss + 1 worker", boss3: "Boss + 2 workers", team: "Board team ×4",
  team2: "Board team ×2", team3: "Board team ×3", team8: "Board team ×8",
  closed_book: "Closed book (memory)" };
const TIERS = ["easy", "medium", "hard"];
const TOOL_CAT = { company_search: "search", full_text_search: "search", list_filings: "search", open_filing: "read",
  read_chunk: "read", find_in_filing: "read", set_cells: "write", read_table: "table", post: "post",
  read_board: "board", submit: "submit" };
const CAT_NAME = { search: "search / list", read: "open / read / find", write: "set_cells", table: "read_table",
  post: "post to board", board: "read_board", submit: "submit", bad: "malformed call" };
const REASON = {
  ok: ["ok", "Correct: the value matches the gold and the cited chunk (or the chunk next to it) is from this company's filing, was shown to the team, and contains the value."],
  wrong_value: ["bad", "Wrong value: money must be within 1% with the right sign, percentages within 0.5 points, text equal after normalising."],
  no_citation: ["warn", "Right value, but no chunk was cited."],
  citation_not_seen: ["warn", "Right value, but the cited chunk was never shown to the team (a guessed or made-up id)."],
  citation_unknown: ["warn", "Right value, but the cited chunk id does not exist."],
  citation_other_company: ["warn", "Right value, but the cited chunk is from another company's filing."],
  citation_lacks_value: ["warn", "Right value, but neither the cited chunk nor the chunks next to it print it."],
  not_a_gold_row: ["bad", "This row is not one of the requested companies: every cell in it counts against precision."],
  duplicate_row: ["bad", "A second row for a company already in the table: its cells count against precision."],
  missing: ["none", "Not written: counts against recall."],
  neutral: ["none", "Written, but there is no grounded gold for this cell, so it is not graded."],
};
const SHORT = { ok: "correct", wrong_value: "wrong value", no_citation: "no citation", citation_not_seen: "unseen citation",
  citation_unknown: "unknown chunk", citation_other_company: "other company's chunk",
  citation_lacks_value: "chunk lacks value", not_a_gold_row: "not requested", duplicate_row: "duplicate row",
  missing: "missing", neutral: "not graded" };

const cache = {};
// files are stored gzipped (<name>.json.gz) and inflated here; a plain .json is used when there is no .gz
async function load(path) {
  if (!cache[path]) cache[path] = (async () => {
    const gz = await fetch(`${DATA}/${path}.gz`);
    if (gz.ok && typeof DecompressionStream !== "undefined") {
      const text = await new Response(gz.body.pipeThrough(new DecompressionStream("gzip"))).text();
      return JSON.parse(text);
    }
    const r = await fetch(`${DATA}/${path}`);
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  })();
  return cache[path];
}
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const mname = m => MODEL_NAME[m] || m;
const dname = d => DESIGN_NAME[d] || d;
const f2 = x => (x == null || Number.isNaN(x)) ? "–" : x.toFixed(2);
const sortBy = (arr, order) => [...arr].sort((a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99) || String(a).localeCompare(b));
const app = () => $("#app");
let STATE = {};

function fmtGold(v, kind) {
  if (v == null) return "–";
  if (kind === "money" && typeof v === "number") {
    const s = (v < 0 ? "-$" : "$") + Math.abs(v).toLocaleString("en-US");
    const a = Math.abs(v);
    const c = a >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : a >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : "";
    return c ? `${s} <span class="sub">(${c})</span>` : s;
  }
  if (kind === "percent" && typeof v === "number") return `${v.toFixed(2)}%`;
  return esc(v);
}

// strings that a filing might print for a value: 14160120 -> 14,160,120 / 14,160 / 14.2 / (14,160)
function valueNeedles(v) {
  if (typeof v !== "number") return v ? [String(v)] : [];
  const a = Math.abs(v), out = new Set();
  for (const scale of [1, 1e3, 1e6, 1e9]) {
    const x = a / scale;
    if (x < 1) continue;
    out.add(Math.round(x).toLocaleString("en-US"));
    if (scale > 1 && x < 10000) { out.add(x.toFixed(1)); out.add(x.toFixed(2)); }
  }
  if (Number.isInteger(a) && a < 1000) out.add(String(a));
  return [...out].filter(s => s.replace(/[^0-9]/g, "").length >= 2);
}
function highlight(text, needles) {
  let h = esc(text);
  const ns = [...new Set(needles)].filter(Boolean).sort((a, b) => b.length - a.length);
  if (!ns.length) return h;
  const re = new RegExp(`(?<![0-9.,])(${ns.map(n => esc(n).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})(?![0-9]|,[0-9]|\\.[0-9])`, "gi");
  return h.replace(re, "<mark>$1</mark>");
}
function parseAgentNumber(s) {
  if (s == null) return null;
  let t = String(s).toLowerCase().replace(/[$,\s]/g, "");
  const neg = /^\(.*\)$/.test(t) || t.includes("-");
  t = t.replace(/[()\-+]/g, "");
  const m = t.match(/^([0-9]*\.?[0-9]+)(billion|million|thousand|bn|b|m|k)?/);
  if (!m) return null;
  const mult = { billion: 1e9, bn: 1e9, b: 1e9, million: 1e6, m: 1e6, thousand: 1e3, k: 1e3 }[m[2]] || 1;
  const v = parseFloat(m[1]) * mult;
  return neg ? -v : v;
}

const runOf = e => e.run || "v1";
const RUN_NAME = { "v1": "Benchmark v1 (2026-12-03)", "swarm-v1": "Swarm sizes 1-4, fixed env (2026-12-04)" };
function currentRun(idx) {
  const runs = [...new Set(idx.episodes.map(runOf))];
  const q = new URLSearchParams(location.hash.split("?")[1] || "");
  return q.get("run") && runs.includes(q.get("run")) ? q.get("run") : (runs.includes("swarm-v1") ? "swarm-v1" : "v1");
}

// ---------------- routing ----------------
window.addEventListener("hashchange", route);
document.addEventListener("DOMContentLoaded", route);
async function route() {
  const h = location.hash.replace(/^#\/?/, "").split("?")[0];
  const [view, key, tab, extra] = h.split("/").map(decodeURIComponent);
  try {
    const idx = await load("index.json");
    $("#topinfo").textContent = `${idx.tasks.length} tasks · ${idx.episodes.length} episodes in ${new Set(idx.episodes.map(runOf)).size} runs`;
    if (view === "ep" && key) await episodeView(idx, key, tab || "table", extra);
    else overview(idx);
  } catch (e) {
    app().innerHTML = `<p class="pad">Could not load data: ${esc(e.message)}</p>`;
  }
}

// ---------------- overview ----------------
function overview(idx0) {
  const q = new URLSearchParams(location.hash.split("?")[1] || "");
  const runs = [...new Set(idx0.episodes.map(runOf))].sort();
  const run = currentRun(idx0);
  const idx = { ...idx0, episodes: idx0.episodes.filter(e => runOf(e) === run) };
  if ((q.get("by") || "") === "task") return taskMatrix(idx0, idx, q, run, runs);
  const models = sortBy([...new Set(idx.episodes.map(e => e.model))], MODEL_ORDER);
  const designs = sortBy([...new Set(idx.episodes.map(e => e.design))], DESIGN_ORDER);
  const by = q.get("by") || "models";
  const design = q.get("design") || (designs.includes("team") ? "team" : designs[0]);
  const model = q.get("model") || (models.includes("gemini-3.8-flash") ? "gemini-3.8-flash" : models[0]);
  const tier = q.get("tier") || "all";
  const cols = by === "models" ? models.filter(m => idx.episodes.some(e => e.model === m && e.design === design))
    : designs.filter(d => idx.episodes.some(e => e.model === model && e.design === d));
  const pick = c => e => by === "models" ? (e.model === c && e.design === design) : (e.design === c && e.model === model);
  const tasks = idx.tasks.filter(t => tier === "all" || t.tier === tier);
  const set = (k, v) => { q.set(k, v); location.hash = `#/?${q}`; };
  const opt = (vals, cur, name) => vals.map(v => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(name(v))}</option>`).join("");
  const shade = f => f == null ? "" : `background: rgba(var(--f1), ${(0.03 + 0.32 * f).toFixed(2)})`;
  let rows = "";
  const colMeans = cols.map(() => []);
  for (const t of tasks) {
    let tds = "";
    cols.forEach((c, ci) => {
      const eps = idx.episodes.filter(e => e.task_id === t.id && pick(c)(e)).sort((a, b) => a.seed - b.seed);
      if (!eps.length) { tds += `<td class="f1 muted">–</td>`; return; }
      const mean = eps.reduce((s, e) => s + e.f1, 0) / eps.length;
      colMeans[ci].push(mean);
      const links = eps.length > 1 ? ` <span class="sub">${eps.map(e => `<a href="#/ep/${encodeURIComponent(e.key)}">s${e.seed}</a>`).join(" ")}</span>` : "";
      tds += `<td class="f1" style="${shade(mean)}"><a href="#/ep/${encodeURIComponent(eps[0].key)}" title="${esc(mname(eps[0].model))} · ${esc(dname(eps[0].design))} · ${t.id}: F1 ${f2(mean)}">${f2(mean)}</a>${links}</td>`;
    });
    rows += `<tr><td class="mono"><a href="#/ep/${encodeURIComponent((idx.episodes.find(e => e.task_id === t.id && cols.some(c => pick(c)(e))) || {}).key || "")}">${t.id}</a></td>
      <td>${t.tier}</td><td class="num">${t.rows}×${t.columns.length}</td><td class="req" title="${esc(t.request)}">${esc(t.request)}</td>${tds}</tr>`;
  }
  const means = colMeans.map(a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : null);
  app().innerHTML = `
    <h1>Cell F1 per task</h1>
    <p class="muted">Each cell is one episode (mean over seeds when there are several). Open one to see the request, the gold table, what every agent did, the board and how each cell was graded.</p>
    <div class="controls">
      ${runSelect(runs, run)}
      <label class="ctl">Compare <select id="by"><option value="models" ${by === "models" ? "selected" : ""}>models</option><option value="designs" ${by === "designs" ? "selected" : ""}>designs</option><option value="task">one task: models × configs</option></select></label>
      ${by === "models" ? `<label class="ctl">design <select id="design">${opt(designs, design, dname)}</select></label>`
        : `<label class="ctl">model <select id="model">${opt(models, model, mname)}</select></label>`}
      <label class="ctl">tier <select id="tier">${opt(["all", ...TIERS], tier, x => x)}</select></label>
    </div>
    <div class="scroll"><table class="matrix">
      <thead><tr><th>Task</th><th>Tier</th><th class="num">Rows×cols</th><th class="req">Request</th>${cols.map(c => `<th class="num">${esc(by === "models" ? mname(c) : dname(c))}</th>`).join("")}</tr></thead>
      <tbody>${rows}<tr class="mean"><td colspan="3">Mean</td><td class="req"></td>${means.map(m => `<td class="f1">${f2(m)}</td>`).join("")}</tr></tbody>
    </table></div>`;
  $("#by").onchange = e => set("by", e.target.value);
  $("#run").onchange = e => set("run", e.target.value);
  $("#tier").onchange = e => set("tier", e.target.value);
  if ($("#design")) $("#design").onchange = e => set("design", e.target.value);
  if ($("#model")) $("#model").onchange = e => set("model", e.target.value);
}

function runSelect(runs, run) {
  return `<label class="ctl">run <select id="run">${runs.map(r => `<option value="${r}" ${r === run ? "selected" : ""}>${esc(RUN_NAME[r] || r)}</option>`).join("")}</select></label>`;
}

// one task, every model (rows) under every swarm config (columns)
function taskMatrix(idx0, idx, q, run, runs) {
  const tasks = idx.tasks.filter(t => idx.episodes.some(e => e.task_id === t.id));
  const tid = q.get("task") && tasks.some(t => t.id === q.get("task")) ? q.get("task") : (tasks[0] || {}).id;
  const eps = idx.episodes.filter(e => e.task_id === tid);
  const models = sortBy([...new Set(eps.map(e => e.model))], MODEL_ORDER);
  const designs = sortBy([...new Set(eps.map(e => e.design))], DESIGN_ORDER);
  const t = idx.tasks.find(x => x.id === tid) || {};
  const set = (k, v) => { q.set(k, v); location.hash = `#/?${q}`; };
  const shade = f => f == null ? "" : `background: rgba(var(--f1), ${(0.03 + 0.32 * f).toFixed(2)})`;
  const cell = (m, d) => {
    const es = eps.filter(e => e.model === m && e.design === d).sort((a, b) => a.seed - b.seed);
    if (!es.length) return `<td class="f1 muted">–</td>`;
    const e = es[0];
    return `<td class="f1" style="${shade(e.f1)}"><a href="#/ep/${encodeURIComponent(e.key)}/interaction" title="${esc(mname(m))} · ${esc(dname(d))}: F1 ${f2(e.f1)}, ${e.calls} calls, ${e.posts} posts">${f2(e.f1)}</a><div class="sub">${e.posts ? `${e.posts} posts` : e.agents > 1 ? "no posts" : ""}</div></td>`;
  };
  app().innerHTML = `
    <h1>One task across models and swarm configurations</h1>
    <p class="muted">Each cell is one episode of this task: cell F1, and how many board posts the team made. Open one to replay who did what, in parallel, and how every cell was graded.</p>
    <div class="controls">
      ${runSelect(runs, run)}
      <label class="ctl">Compare <select id="by"><option value="models">models</option><option value="designs">designs</option><option value="task" selected>one task: models × configs</option></select></label>
      <label class="ctl">task <select id="task">${tasks.map(x => `<option value="${x.id}" ${x.id === tid ? "selected" : ""}>${x.id} · ${x.tier}</option>`).join("")}</select></label>
    </div>
    <div class="req">${esc(t.request || "")}</div>
    <p class="muted">${t.rows || "?"} companies × ${(t.columns || []).length} columns = ${t.cells || "?"} gold cells</p>
    <div class="scroll"><table class="matrix"><thead><tr><th>Model</th>${designs.map(d => `<th class="num">${esc(dname(d))}</th>`).join("")}</tr></thead>
      <tbody>${models.map(m => `<tr><td>${esc(mname(m))}</td>${designs.map(d => cell(m, d)).join("")}</tr>`).join("")}</tbody></table></div>`;
  $("#by").onchange = e => set("by", e.target.value);
  $("#run").onchange = e => set("run", e.target.value);
  $("#task").onchange = e => set("task", e.target.value);
}

// ---------------- episode ----------------
async function episodeView(idx, key, tab, extra) {
  const meta = idx.episodes.find(e => e.key === key);
  if (!meta) { app().innerHTML = `<p class="pad">No episode ${esc(key)}.</p>`; return; }
  const [ep, task] = await Promise.all([load(`ep/${key}.json`), load(`task/${meta.task_id}.json`)]);
  STATE = { ep, task, key, meta };
  const s = ep.score;
  const calls = ep.agents.reduce((n, a) => n + a.steps.filter(x => x.k === "call").length, 0);
  const tok = s.usage ? (s.usage.prompt || 0) + (s.usage.completion || 0) : 0;
  const sib = idx.episodes.filter(e => e.task_id === meta.task_id && runOf(e) === runOf(meta));
  const sibModels = sortBy([...new Set(sib.map(e => e.model))], MODEL_ORDER);
  const sibDesigns = sortBy([...new Set(sib.filter(e => e.model === meta.model).map(e => e.design))], DESIGN_ORDER);
  const seeds = sib.filter(e => e.model === meta.model && e.design === meta.design).map(e => e.seed).sort();
  const goKey = (m, d, sd) => { const e = sib.find(x => x.model === m && x.design === d && (sd == null || x.seed === sd)) || sib.find(x => x.model === m); if (e) location.hash = `#/ep/${encodeURIComponent(e.key)}/${tab}`; };
  const tierIdx = idx.tasks.filter(t => t.tier === meta.tier).map(t => t.id);
  const tabs = [["task", "Task & gold"], ["table", "Graded table"], ["interaction", "Interaction"], ["timeline", "Timeline"], ["board", `Board (${ep.board.length})`], ["transcript", "Transcripts"]];
  const reward = s.malformed ? `${f2(s.reward)} = F1 ${f2(s.f1)} − 0.1 (malformed calls: ${s.malformed})` : `${f2(s.reward)} = cell F1`;
  app().innerHTML = `
    <div class="crumbs"><a href="#/?run=${runOf(meta)}">Overview</a> / ${esc(RUN_NAME[runOf(meta)] || runOf(meta))} / ${meta.tier} / <a class="mono" href="#/?run=${runOf(meta)}&by=task&task=${meta.task_id}">${meta.task_id}</a></div>
    <h1>${esc(mname(meta.model))} · ${esc(dname(meta.design))} · <span class="mono">${meta.task_id}</span></h1>
    <div class="controls">
      <label class="ctl">model <select id="sm">${sibModels.map(m => `<option value="${m}" ${m === meta.model ? "selected" : ""}>${esc(mname(m))}</option>`).join("")}</select></label>
      <label class="ctl">design <select id="sd">${sibDesigns.map(d => `<option value="${d}" ${d === meta.design ? "selected" : ""}>${esc(dname(d))}</option>`).join("")}</select></label>
      ${seeds.length > 1 ? `<label class="ctl">seed <select id="ss">${seeds.map(x => `<option ${x === meta.seed ? "selected" : ""}>${x}</option>`).join("")}</select></label>` : ""}
      <label class="ctl">task <select id="st">${tierIdx.map(t => `<option ${t === meta.task_id ? "selected" : ""}>${t}</option>`).join("")}</select></label>
    </div>
    <p class="summary">Reward <b>${reward}</b>. Precision ${f2(s.precision)} (${s.correct} correct of ${s.predicted} written), recall ${f2(s.recall)} (${s.correct} of ${s.gold} gold cells)${s.extra_rows ? `, ${s.extra_rows} extra row${s.extra_rows > 1 ? "s" : ""}` : ""}${s.missing_rows ? `, ${s.missing_rows} requested compan${s.missing_rows > 1 ? "ies" : "y"} missing` : ""}.</p>
    <p class="muted">${ep.agents.length} agent${ep.agents.length > 1 ? "s" : ""}, ${calls} tool calls, ${ep.board.length} board posts, ${ep.seen_n} chunks shown to the team, ${(tok / 1e6).toFixed(2)}M tokens${s.wall_s ? `, ${Math.round(s.wall_s)} s` : ""}${ep.timed ? "" : " · no wall clock in this run: the timeline is by step"}.</p>
    <nav class="tabs">${tabs.map(([k, n]) => `<a href="#/ep/${encodeURIComponent(key)}/${k}" class="${k === tab ? "on" : ""}">${n}</a>`).join("")}</nav>
    <section id="pane"></section>`;
  $("#sm").onchange = e => goKey(e.target.value, meta.design, meta.seed);
  $("#sd").onchange = e => goKey(meta.model, e.target.value, meta.seed);
  if ($("#ss")) $("#ss").onchange = e => goKey(meta.model, meta.design, +e.target.value);
  $("#st").onchange = e => { const same = idx.episodes.filter(y => runOf(y) === runOf(meta) && y.task_id === e.target.value); const x = same.find(y => y.model === meta.model && y.design === meta.design) || same[0]; if (x) location.hash = `#/ep/${encodeURIComponent(x.key)}/${tab}`; };
  const pane = $("#pane");
  if (tab === "task") taskPane(pane);
  else if (tab === "timeline") timelinePane(pane);
  else if (tab === "interaction") interactionPane(pane, extra);
  else if (tab === "board") boardPane(pane);
  else if (tab === "transcript") transcriptPane(pane, extra);
  else tablePane(pane, extra);
}

function goldIndex(task) {
  const g = {};
  for (const r of task.rows) for (const [c, v] of Object.entries(r.cells)) g[`${r.cik}|${c}`] = { ...v, row: r };
  return g;
}

// ---- task & gold ----
function taskPane(pane) {
  const { task } = STATE;
  const spec = task.spec || {};
  const specBits = [];
  if (spec.type) specBits.push(["how rows are chosen", { named: "named companies", filter: "every company matching a filter", event: "companies with an 8-K event" }[spec.type] || spec.type]);
  for (const [k, v] of Object.entries(spec)) if (!["type", "ciks", "columns"].includes(k) && v != null && v !== "") specBits.push([k, typeof v === "object" ? JSON.stringify(v) : v]);
  pane.innerHTML = `
    <h2>Request the agents received</h2>
    <div class="req">${esc(task.request)}</div>
    ${task.template ? `<p class="muted">Canonical wording before the LLM rewrite: ${esc(task.template)}</p>` : ""}
    <dl class="kv">${specBits.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}
      <dt>gold</dt><dd>${task.rows.length} companies × ${task.columns.length} columns = ${task.rows.reduce((n, r) => n + Object.keys(r.cells).length, 0)} graded cells, from the SEC's XBRL data for the exact filing, each value checked to be printed next to its label in that filing</dd></dl>
    <h2>Columns</h2>
    <table><thead><tr><th>id</th><th>Asked as</th><th>Kind</th></tr></thead><tbody>
      ${task.columns.map(c => `<tr><td class="mono">${c.id}</td><td>${esc(c.title)}</td><td>${c.kind}</td></tr>`).join("")}</tbody></table>
    <h2>Gold table</h2>
    <p class="muted">Click a value to see where the filing prints it.</p>
    <div class="scroll"><table class="grid"><thead><tr><th>Company</th>${task.columns.map(c => `<th>${c.id}</th>`).join("")}</tr></thead><tbody>
      ${task.rows.map(r => `<tr><td class="rowh">${esc(r.name)}<div class="sub mono">${esc(r.ticker || "")} · CIK ${r.cik}</div></td>${task.columns.map(c => {
        const g = r.cells[c.id];
        if (!g) return `<td class="muted">not graded</td>`;
        const alts = (g.alts || []).filter(a => a !== g.gold);
        return `<td class="cell" data-cik="${r.cik}" data-col="${c.id}"><span class="val">${fmtGold(g.gold, g.kind)}</span>${alts.length ? `<div class="sub">also accepted: ${alts.map(a => fmtGold(a, g.kind)).join(", ")}</div>` : ""}</td>`;
      }).join("")}</tr>`).join("")}
    </tbody></table></div>
    <div id="gdetail"></div>`;
  pane.querySelectorAll("td.cell").forEach(td => td.onclick = () => {
    pane.querySelectorAll("td.cell.sel").forEach(x => x.classList.remove("sel"));
    td.classList.add("sel");
    const g = goldIndex(task)[`${td.dataset.cik}|${td.dataset.col}`];
    const cid = (g.evidence || [])[0];
    const ch = cid && task.chunks[cid];
    $("#gdetail").innerHTML = `<div class="detail"><b>${esc(g.row.name)} · ${td.dataset.col}</b>: ${fmtGold(g.gold, g.kind)}
      <div class="sub">filing ${esc(g.accn)} · printed in ${g.evidence_n} chunk${g.evidence_n === 1 ? "" : "s"} of it</div>
      ${ch ? `<h3>First chunk that prints it <span class="tag">${esc(cid)}</span></h3><div class="chunk"><pre>${highlight(ch.text, [...valueNeedles(g.gold), ...(g.alts || []).flatMap(valueNeedles)])}</pre></div>` : ""}</div>`;
  });
}

// ---- graded table ----
function cellStatus(ep, task) {
  const gold = goldIndex(task);
  const graded = {};
  for (const pc of ep.per_cell) if (pc.cik != null && gold[`${pc.cik}|${pc.column}`]) graded[`${pc.cik}|${pc.column}`] = pc;
  const extra = ep.per_cell.filter(pc => pc.reason === "not_a_gold_row" || pc.reason === "duplicate_row");
  const written = {};  // neutral cells: written but not graded
  for (const r of ep.table) for (const [c, v] of Object.entries(r.cells)) if (r.cik != null) written[`${r.cik}|${c}`] = { ...v, row: r.label };
  return { gold, graded, extra, written };
}

function tablePane(pane, sel) {
  const { ep, task } = STATE;
  const { gold, graded, extra, written } = cellStatus(ep, task);
  const counts = {};
  for (const k of Object.keys(gold)) { const r = graded[k] ? graded[k].reason : "missing"; counts[r] = (counts[r] || 0) + 1; }
  for (const pc of extra) counts[pc.reason] = (counts[pc.reason] || 0) + 1;
  const order = ["ok", "wrong_value", "citation_lacks_value", "citation_not_seen", "citation_other_company", "citation_unknown", "no_citation", "missing", "not_a_gold_row", "duplicate_row"];
  const cell = (r, c) => {
    const k = `${r.cik}|${c.id}`, g = gold[k];
    if (!g) {
      const w = written[k];
      return `<td class="muted">${w ? `${esc(w.value)}<div class="st none">not graded</div>` : "–"}</td>`;
    }
    const pc = graded[k];
    const reason = pc ? pc.reason : "missing";
    const cls = REASON[reason][0];
    return `<td class="cell ${sel === k ? "sel" : ""}" data-k="${k}"><span class="val">${pc ? esc(pc.value) : "<span class='muted'>–</span>"}</span>
      <div class="st ${cls}">${cls === "ok" ? "✓" : cls === "none" ? "○" : "✗"} ${SHORT[reason]}${pc && pc.agent && ep.agents.length > 1 ? ` · ${pc.agent}` : ""}</div></td>`;
  };
  pane.innerHTML = `
    <p class="muted">Every requested cell with what the team wrote and how it was graded. F1 = 2PR/(P+R): precision is correct over written, recall is correct over gold. Click a cell for the gold value, the cited text and the step that wrote it.</p>
    <div class="legend">${order.filter(r => counts[r]).map(r => `<span><span class="st ${REASON[r][0]}">${REASON[r][0] === "ok" ? "✓" : REASON[r][0] === "none" ? "○" : "✗"}</span> ${SHORT[r]} <b>${counts[r]}</b></span>`).join("")}</div>
    <div class="scroll" style="margin-top:10px"><table class="grid"><thead><tr><th>Company</th>${task.columns.map(c => `<th>${c.id}</th>`).join("")}</tr></thead><tbody>
      ${task.rows.map(r => `<tr><td class="rowh">${esc(r.name)}<div class="sub mono">${esc(r.ticker || "")}${ep.gold_seen && Object.keys(r.cells).every(c => !ep.gold_seen[`${r.cik}|${c}`]) ? " · gold text never shown" : ""}</div></td>${task.columns.map(c => cell(r, c)).join("")}</tr>`).join("")}
    </tbody></table></div>
    ${extra.length ? `<h2>Rows that are not requested companies (${extra.length} cells, all count against precision)</h2>
      <table><thead><tr><th>Row label</th><th>Column</th><th>Value</th><th>Why</th><th>Agent</th></tr></thead><tbody>
      ${extra.map(pc => `<tr><td>${esc(pc.row)}</td><td class="mono">${pc.column}</td><td>${esc(pc.value)}</td><td>${SHORT[pc.reason]}</td><td>${esc(pc.agent || "")}</td></tr>`).join("")}</tbody></table>` : ""}
    <div id="cdetail"></div>`;
  const show = k => {
    pane.querySelectorAll("td.cell.sel").forEach(x => x.classList.remove("sel"));
    const td = pane.querySelector(`td.cell[data-k="${k}"]`);
    if (td) td.classList.add("sel");
    $("#cdetail").innerHTML = cellDetail(k, gold[k], graded[k]);
    history.replaceState(null, "", `#/ep/${encodeURIComponent(STATE.key)}/table/${encodeURIComponent(k)}`);
  };
  pane.querySelectorAll("td.cell").forEach(td => td.onclick = () => { show(td.dataset.k); $("#cdetail").scrollIntoView({ block: "nearest", behavior: "smooth" }); });
  if (sel && gold[sel]) show(sel);
}

function findWriteStep(agentName, company, column) {
  const ag = STATE.ep.agents.find(a => a.name === agentName);
  if (!ag) return null;
  let hit = null;
  ag.steps.forEach((s, i) => {
    if (s.k === "call" && s.name === "set_cells" && s.args && Array.isArray(s.args.cells) &&
        s.args.cells.some(c => c && c.column === column && String(c.company || "").toLowerCase() === String(company).toLowerCase())) hit = i;
  });
  return hit;
}

function cellDetail(k, g, pc) {
  const { task, ep } = STATE;
  const reason = pc ? pc.reason : "missing";
  const needles = [...valueNeedles(g.gold), ...(g.alts || []).flatMap(valueNeedles)];
  const agentNum = pc ? parseAgentNumber(pc.value) : null;
  const agentNeedles = agentNum != null ? valueNeedles(agentNum) : pc ? [pc.value] : [];
  const cited = pc && pc.chunk_id ? task.chunks[pc.chunk_id] : null;
  let citedHtml = "";
  if (pc && pc.chunk_id) {
    const nb = cited ? Object.entries(task.chunks).filter(([id, c]) => c.accn === cited.accn && Math.abs(c.i - cited.i) <= 1).sort((a, b) => a[1].i - b[1].i) : [];
    citedHtml = `<h3>Cited chunk <span class="tag">${esc(pc.chunk_id)}</span>${cited ? ` <span class="tag">${esc(cited.company)} · ${esc(cited.form)} filed ${esc(cited.filed)}</span>` : ""}</h3>
      ${cited ? nb.map(([id, c]) => `<div class="sub">${id === pc.chunk_id ? "cited chunk" : c.i < cited.i ? "chunk before (also accepted)" : "chunk after (also accepted)"} · ${esc(id)}</div><div class="chunk"><pre>${highlight(c.text, [...needles, ...agentNeedles])}</pre></div>`).join("")
        : `<p class="muted">No such chunk in the corpus.</p>`}`;
  }
  const ev = (g.evidence || [])[0];
  const evc = ev && task.chunks[ev];
  const step = pc && pc.agent ? findWriteStep(pc.agent, pc.row, pc.column) : null;
  const seenGold = ep.gold_seen ? ep.gold_seen[k] : null;
  return `<div class="detail">
    <b>${esc(g.row.name)} · ${esc(k.split("|")[1])}</b>
    <div class="cols2" style="margin-top:6px">
      <dl class="kv">
        <dt>gold</dt><dd>${fmtGold(g.gold, g.kind)}${(g.alts || []).filter(a => a !== g.gold).length ? `<div class="sub">also accepted: ${(g.alts || []).filter(a => a !== g.gold).map(a => fmtGold(a, g.kind)).join(", ")}</div>` : ""}</dd>
        <dt>written</dt><dd>${pc ? esc(pc.value) : "<span class='muted'>nothing</span>"}${agentNum != null && g.kind === "money" ? ` <span class="sub">read as ${fmtGold(agentNum, "money")}</span>` : ""}</dd>
        <dt>by</dt><dd>${pc && pc.agent ? `${esc(pc.agent)}${step != null ? ` · <a href="#/ep/${encodeURIComponent(STATE.key)}/transcript/${pc.agent}:${step}">step ${step + 1}</a>` : ""}` : "–"}</dd>
      </dl>
      <dl class="kv">
        <dt>grade</dt><dd><span class="st ${REASON[reason][0]}">${SHORT[reason]}</span>. ${esc(REASON[reason][1])}</dd>
        <dt>gold text</dt><dd>${seenGold == null ? "–" : seenGold ? "was shown to the team" : "was never shown to the team"} <span class="sub">(${g.evidence_n} chunk${g.evidence_n === 1 ? "" : "s"} print it)</span></dd>
      </dl>
    </div>
    ${citedHtml}
    ${evc && ev !== (pc && pc.chunk_id) ? `<h3>Where the gold is printed <span class="tag">${esc(ev)}</span></h3><div class="chunk"><pre>${highlight(evc.text, needles)}</pre></div>` : ""}
  </div>`;
}

// ---- timeline ----
function catOf(s) { return s.malformed || !TOOL_CAT[s.name] ? "bad" : TOOL_CAT[s.name]; }
function sig(s, max = 160) {
  if (!s.args || typeof s.args !== "object") return `${s.name}(${esc(String(s.args ?? "")).slice(0, max)})`;
  if (s.name === "set_cells" && Array.isArray(s.args.cells)) return `set_cells(${s.args.cells.length} cell${s.args.cells.length === 1 ? "" : "s"})`;
  const a = Object.entries(s.args).filter(([, v]) => v !== "" && v != null && !(v === 1 && true)).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
  return `${s.name}(${a.length > max ? a.slice(0, max) + "…" : a})`;
}

// ---- events: every tool call of every agent on one clock ----
// Timed runs (recorded since 2026-12-03): a call starts when the model's reply arrived (or when the previous call of
// the same reply finished) and ends when its result came back; the gap before it is the model writing that reply.
// Untimed runs (v1): agents are assumed to move in lockstep, one call per step.
function buildEvents(ep) {
  if (STATE.events) return STATE.events;
  const timed = !!ep.timed;
  const evs = [];
  let T0 = Infinity;
  ep.agents.forEach((a, ai) => {
    let prevEnd = timed ? (a.t_start ?? null) : null, say = null, k = 0;
    a.steps.forEach((s, i) => {
      if (s.k === "say") { say = s.text; return; }
      if (s.k !== "call") return;
      let start, end, think = null;
      if (timed) {
        const t0 = s.t0 ?? s.t;
        start = Math.max(t0 ?? 0, prevEnd ?? -Infinity);
        end = Math.max(s.t ?? start, start);
        if (prevEnd != null && t0 != null && t0 > prevEnd) think = [prevEnd, t0];
        T0 = Math.min(T0, a.t_start ?? Infinity, think ? think[0] : start);
      } else { start = k; end = k + 1; }
      evs.push({ agent: a.name, ai, i, s, k, start, end, think, say, cat: catOf(s) });
      say = null; prevEnd = end; k++;
    });
  });
  if (timed && Number.isFinite(T0)) for (const e of evs) { e.start -= T0; e.end -= T0; if (e.think) e.think = [e.think[0] - T0, e.think[1] - T0]; }
  evs.sort((a, b) => a.start - b.start || a.ai - b.ai || a.k - b.k);
  const T = Math.max(1, ...evs.map(e => e.end));
  // board deliveries: when each message was posted and when each teammate's read_board returned it
  const posted = {}, readAt = {};
  for (const e of evs) {
    if (e.s.name === "post" && e.s.post != null) posted[e.s.post] = e;
    for (const m of e.s.read || []) { readAt[m] = readAt[m] || {}; if (!(e.agent in readAt[m])) readAt[m][e.agent] = e; }
  }
  STATE.events = { evs, T, timed, posted, readAt };
  return STATE.events;
}
const fmtT = (t, timed) => timed ? `${t < 0 ? "-" : ""}${Math.abs(t) < 100 ? Math.abs(t).toFixed(1) : Math.round(Math.abs(t))} s` : `step ${Math.floor(t) + 1}`;

function agentStateAt(ev, name, t) {
  const mine = ev.evs.filter(e => e.agent === name);
  const cur = mine.find(e => e.start <= t && t < e.end);
  const done = mine.filter(e => e.end <= t);
  const last = done[done.length - 1];
  const next = mine.find(e => e.start > t);
  let doing;
  if (cur) doing = `<span class="dot" style="background:var(--c-${cur.cat})"></span>${esc(sig(cur.s, 90))}`;
  else if (last && last.s.name === "submit") doing = `<span class="muted">submitted, waiting for the team</span>`;
  else if (!last && next) doing = `<span class="muted">${ev.timed ? "model writing its first step" : "starting"}</span>`;
  else if (next) doing = `<span class="muted">${ev.timed ? "model writing its next step" : "between steps"}</span>`;
  else doing = `<span class="muted">finished (${esc((STATE.ep.agents.find(a => a.name === name) || {}).end || "")})</span>`;
  let cells = 0;
  for (const e of done) if (e.s.name === "set_cells" && e.s.args && Array.isArray(e.s.args.cells)) cells += e.s.args.cells.length;
  const unread = STATE.ep.board.filter(b => b.sender !== name && ev.posted[b.i] && ev.posted[b.i].end <= t && !(ev.readAt[b.i] && ev.readAt[b.i][name] && ev.readAt[b.i][name].end <= t)).length;
  return { doing, calls: done.length + (cur ? 1 : 0), cells, unread, cur };
}

function overwritesBy(ev, t) {
  const owner = {};
  let n = 0;
  for (const e of ev.evs) {
    if (e.end > t || e.s.name !== "set_cells" || !e.s.args || !Array.isArray(e.s.args.cells)) continue;
    for (const c of e.s.args.cells) {
      if (!c) continue;
      const key = `${String(c.company || "").toLowerCase()}|${c.column}`;
      if (owner[key] && owner[key] !== e.agent) n++;
      owner[key] = e.agent;
    }
  }
  return { n, cells: Object.keys(owner).length };
}

// ---- timeline (Gantt) ----
function timelinePane(pane) {
  const { ep } = STATE;
  const ev = buildEvents(ep);
  const names = ep.agents.map(a => a.name);
  const perLane = Math.max(...names.map(n => ev.evs.filter(e => e.agent === n).length));
  const W = Math.max(720, Math.min(2600, ev.timed ? Math.max(pane.clientWidth - 2, perLane * 9 + 92) : perLane * 14 + 120));
  const L = 76, R = 16, LH = 46, TOP = 26, H = TOP + names.length * LH + 16;
  const X = t => L + (W - L - R) * t / ev.T;
  const pos = {};
  let marks = "", edges = "";
  names.forEach((n, li) => {
    const y = TOP + li * LH, mid = y + 15;
    const a = ep.agents[li];
    marks += `<text class="lane-label" x="8" y="${y + 18}">${n}</text><text class="axis" x="8" y="${y + 31}">${esc(a.end || "")}</text>`;
    marks += `<line x1="${L}" x2="${W - R}" y1="${mid}" y2="${mid}" stroke="var(--line)"/>`;
    for (const e of ev.evs.filter(e => e.agent === n)) {
      const x0 = X(e.start), x1 = X(e.end);
      if (e.think) marks += `<line x1="${X(e.think[0]).toFixed(1)}" x2="${X(e.think[1]).toFixed(1)}" y1="${mid}" y2="${mid}" stroke="var(--muted)" stroke-width="3" stroke-opacity="0.35"/>`;
      const w = ev.timed ? Math.max(2.5, x1 - x0) : Math.max(3, Math.min(10, x1 - x0 - 2));
      const h = e.cat === "write" ? 22 : e.cat === "submit" ? 26 : 16;
      const x = ev.timed ? x0 : (x0 + x1) / 2 - w / 2;
      pos[`${n}:${e.i}`] = [ev.timed ? x1 : x + w / 2, mid];
      marks += `<rect class="call" data-a="${n}" data-i="${e.i}" x="${x.toFixed(1)}" y="${mid - h / 2}" width="${w.toFixed(1)}" height="${h}" rx="1.5" fill="var(--c-${e.cat})"/>`;
    }
  });
  for (const b of ep.board) {
    const p = ev.posted[b.i];
    const from = p && pos[`${p.agent}:${p.i}`];
    if (!from) continue;
    for (const [an, re] of Object.entries(ev.readAt[b.i] || {})) {
      const to = pos[`${an}:${re.i}`];
      if (!to) continue;
      const my = (from[1] + to[1]) / 2;
      edges += `<path d="M${from[0]},${from[1]} C${from[0]},${my} ${to[0]},${my} ${to[0]},${to[1]}" fill="none" stroke="var(--c-post)" stroke-opacity="0.55" stroke-width="1"/>`;
    }
  }
  const ticks = [];
  for (let k = 0; k <= 6; k++) ticks.push(`<text class="axis" x="${L + (W - L - R) * k / 6}" y="14" text-anchor="${k === 0 ? "start" : k === 6 ? "end" : "middle"}">${fmtT(ev.T * k / 6 - (ev.timed ? 0 : 1), ev.timed).replace("step 0", "step 1")}</text>`);
  const cats = ["search", "read", "write", "table", "post", "board", "submit", "bad"];
  pane.innerHTML = `
    <p class="muted">${ev.timed ? "One lane per agent on one wall clock. A bar is a tool call from when the model issued it to when its result came back; the grey line before it is the model writing that step. Lanes run in parallel." : "One lane per agent, one mark per tool call in order. This run recorded no wall clock, so lanes are aligned by step and only the order within a lane is exact."} Orange curves join a board post to the read_board call that delivered it. Hover for what every agent is doing at that moment; click a mark for the call and its output, or the background to open the interaction view there.</p>
    <div class="legend">${cats.map(c => `<span><i style="background:var(--c-${c})"></i>${CAT_NAME[c]}</span>`).join("")}${ev.timed ? `<span><i style="background:var(--muted);opacity:.35;height:3px"></i>model writing</span>` : ""}<span><i style="background:none;border-top:2px solid var(--c-post);height:0;border-radius:0;width:14px"></i>post → read</span></div>
    <div class="tl" style="margin-top:8px"><svg id="tlsvg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${ticks.join("")}${edges}${marks}<line id="cursor" x1="0" x2="0" y1="18" y2="${H - 6}" stroke="var(--fg)" stroke-width="1" stroke-dasharray="3 3" visibility="hidden"/></svg></div>
    <div id="tdetail"></div><div class="tip" id="tip"></div>`;
  const tip = $("#tip"), svg = $("#tlsvg"), cur = $("#cursor");
  const tAt = e => { const r = svg.getBoundingClientRect(); return Math.max(0, Math.min(ev.T, (e.clientX - r.left - L) / (W - L - R) * ev.T)); };
  svg.onmousemove = e => {
    const t = tAt(e), px = L + (W - L - R) * t / ev.T;
    cur.setAttribute("x1", px); cur.setAttribute("x2", px); cur.setAttribute("visibility", "visible");
    const hit = e.target.closest && e.target.closest("rect.call");
    let text;
    if (hit) {
      const s = ep.agents.find(a => a.name === hit.dataset.a).steps[+hit.dataset.i];
      const evx = ev.evs.find(x => x.agent === hit.dataset.a && x.i === +hit.dataset.i);
      text = `${hit.dataset.a} · step ${+hit.dataset.i + 1}${ev.timed ? ` · ${fmtT(evx.start, true)} → ${fmtT(evx.end, true)}` : ""}\n${sig(s, 220).replace(/&quot;/g, '"')}`;
    } else {
      text = `${fmtT(t, ev.timed)}\n` + names.map(n => `${n}: ${agentStateAt(ev, n, t).doing.replace(/<[^>]+>/g, "").replace(/&quot;/g, '"')}`).join("\n");
    }
    tip.style.display = "block"; tip.textContent = text;
    tip.style.left = Math.min(e.clientX + 12, innerWidth - 540) + "px"; tip.style.top = e.clientY + 14 + "px";
  };
  svg.onmouseleave = () => { tip.style.display = "none"; cur.setAttribute("visibility", "hidden"); };
  svg.onclick = e => {
    const hit = e.target.closest && e.target.closest("rect.call");
    if (!hit) { location.hash = `#/ep/${encodeURIComponent(STATE.key)}/interaction/${tAt(e).toFixed(2)}`; return; }
    pane.querySelectorAll("rect.call.sel").forEach(x => x.classList.remove("sel"));
    hit.classList.add("sel");
    const s = ep.agents.find(a => a.name === hit.dataset.a).steps[+hit.dataset.i];
    $("#tdetail").innerHTML = `<div class="detail"><div class="sub">${hit.dataset.a} · step ${+hit.dataset.i + 1} · <a href="#/ep/${encodeURIComponent(STATE.key)}/transcript/${hit.dataset.a}:${hit.dataset.i}">open in transcript</a></div>${stepHtml(s, +hit.dataset.i, true)}</div>`;
  };
  const rows = ep.agents.map(a => {
    const mine = ev.evs.filter(e => e.agent === a.name);
    const n = c => mine.filter(x => x.cat === c).length;
    const cells = mine.filter(x => x.s.name === "set_cells").reduce((m, x) => m + ((x.s.args && Array.isArray(x.s.args.cells)) ? x.s.args.cells.length : 0), 0);
    const ok = ep.per_cell.filter(pc => pc.agent === a.name && pc.ok).length;
    const wr = ep.per_cell.filter(pc => pc.agent === a.name).length;
    const busy = ev.timed ? mine.reduce((s, e) => s + (e.end - e.start), 0) : null;
    const think = ev.timed ? mine.reduce((s, e) => s + (e.think ? e.think[1] - e.think[0] : 0), 0) : null;
    return `<tr><td>${a.name}</td><td class="num">${mine.length}</td>${["search", "read", "write", "post", "board"].map(c => `<td class="num">${n(c)}</td>`).join("")}<td class="num">${cells}</td><td class="num">${ok} / ${wr}</td>${ev.timed ? `<td class="num">${think.toFixed(0)} s / ${busy.toFixed(0)} s</td>` : ""}<td>${esc(a.end || "")}</td></tr>`;
  }).join("");
  pane.insertAdjacentHTML("beforeend", `<h2>Who did what</h2><div class="scroll"><table><thead><tr><th>Agent</th><th class="num">Calls</th><th class="num">Search</th><th class="num">Read</th><th class="num">set_cells</th><th class="num">Posts</th><th class="num">Board reads</th><th class="num">Cells written</th><th class="num">In final table: correct / graded</th>${ev.timed ? `<th class="num">Model / tool time</th>` : ""}<th>Ended by</th></tr></thead><tbody>${rows}</tbody></table></div>`);
}

// ---- interaction: playback of the whole team ----
let PLAY = null;
window.addEventListener("hashchange", () => { if (PLAY) { clearInterval(PLAY); PLAY = null; } });

function eventCard(e) {
  const s = e.s, ep = STATE.ep, ev = STATE.events;
  let body = "";
  if (s.name === "post" && s.args) {
    body = `<div class="ia-msg">${s.post != null ? `<span class="mono sub">[${s.post}]</span> ` : ""}${esc(String(s.args.message || "")).slice(0, 600)}</div>`;
    const rd = s.post != null ? Object.entries(ev.readAt[s.post] || {}) : [];
    body += `<div class="sub">${rd.length ? "delivered to " + rd.map(([n, r]) => `${n} at ${fmtT(r.end, ev.timed)}`).join(", ") : "no recorded delivery"}</div>`;
  } else if (s.name === "read_board") {
    const got = (s.read || []).map(i => ep.board.find(b => b.i === i)).filter(Boolean);
    body = s.src === "folded" ? `<div class="sub">output not kept in this run</div>` : got.length
      ? got.map(b => `<div class="ia-msg in"><span class="mono sub">[${b.i}] ${esc(b.sender)}</span> ${esc(b.text.slice(0, 220))}${b.text.length > 220 ? "…" : ""}</div>`).join("")
      : `<div class="sub">no new messages</div>`;
  } else if (s.name === "set_cells" && s.args && Array.isArray(s.args.cells)) {
    const cs = s.args.cells.filter(Boolean);
    body = `<div class="sub">${cs.slice(0, 4).map(c => `${esc(c.company)} · ${esc(c.column)} = ${esc(c.value)}`).join("<br>")}${cs.length > 4 ? `<br>+${cs.length - 4} more` : ""}</div>`;
  } else if (s.name !== "submit") {
    const first = (s.out || "").split("\n")[0];
    body = `<div class="sub ia-out">${esc(first.slice(0, 140))}</div>`;
  }
  const dur = ev.timed ? ` · ${(e.end - e.start).toFixed(1)} s${e.think ? `, model ${(e.think[1] - e.think[0]).toFixed(1)} s before` : ""}` : "";
  return `${e.say ? `<div class="ia-say">${esc(e.say.slice(0, 260))}${e.say.length > 260 ? "…" : ""}</div>` : ""}
    <div class="sig"><span class="dot" style="background:var(--c-${e.cat})"></span><span class="fn">${esc(s.name)}</span>${s.name === "set_cells" || s.name === "post" || s.name === "read_board" || s.name === "submit" ? (s.name === "set_cells" ? `<span class="an">(${(s.args && s.args.cells || []).length} cells)</span>` : "") : esc(sig(s, 110).slice(s.name.length)).replace(/&amp;quot;/g, "&quot;")}</div>
    ${body}
    <div class="sub"><a href="#/ep/${encodeURIComponent(STATE.key)}/transcript/${e.agent}:${e.i}">step ${e.i + 1}</a>${dur}${s.unread ? ` · told ${s.unread} unread` : ""}</div>`;
}

function interactionPane(pane, extra) {
  const { ep } = STATE;
  const ev = buildEvents(ep);
  const names = ep.agents.map(a => a.name);
  const N = names.length;
  const onlyComms = new URLSearchParams(location.hash.split("?")[1] || "").get("all") !== "1";
  const COMMS = new Set(["post", "read_board", "read_table", "set_cells", "submit"]);
  const shown = ev.evs.filter(e => !onlyComms || COMMS.has(e.s.name) || e.cat === "bad");
  const cols = `68px repeat(${N}, minmax(190px, 1fr))`;
  const row = e => `<div class="ia-row" data-t="${e.start}" style="grid-template-columns:${cols}">
      <div class="ia-time mono">${fmtT(e.start, ev.timed)}</div>
      ${names.map((n, j) => j === e.ai ? `<div class="ia-card ia-${e.cat}"><div class="ia-who">${n}</div>${eventCard(e)}</div>` : `<div class="ia-empty"></div>`).join("")}</div>`;
  pane.innerHTML = `
    <p class="muted">${ev.timed ? "The whole team on one wall clock." : "This run recorded no wall clock: agents are shown moving in lockstep, one call per step, so the order across agents is approximate (runs recorded since 2026-12-03 are exact)."} Drag the slider or press play to see what every agent was doing, what had been posted and who had read it at each moment. The log below lists the calls side by side, one column per agent.</p>
    <div class="ia-controls">
      <button id="iaplay" type="button">Play</button>
      <input id="iat" type="range" min="0" max="${ev.T}" step="${ev.timed ? (ev.T / 600).toFixed(3) : 1}" value="0">
      <span id="iatl" class="mono">${fmtT(0, ev.timed)}</span>
    </div>
    <div id="iastate"></div>
    <div class="controls" style="margin-top:14px"><b>Event log</b>
      <label class="ctl"><input type="checkbox" id="iaall" ${onlyComms ? "" : "checked"}> show every call (default: board, table and submit only)</label></div>
    <div class="ia-log">
      <div class="ia-row ia-head" style="grid-template-columns:${cols}"><div class="ia-time">${ev.timed ? "time" : "step"}</div>${names.map(n => `<div>${n}</div>`).join("")}</div>
      ${shown.map(row).join("")}
    </div>`;
  const slider = $("#iat");
  const render = t => {
    $("#iatl").textContent = fmtT(t, ev.timed);
    const st = names.map(n => ({ n, ...agentStateAt(ev, n, t) }));
    const ow = overwritesBy(ev, t);
    const posted = ep.board.filter(b => ev.posted[b.i] && ev.posted[b.i].end <= t);
    $("#iastate").innerHTML = `
      <div class="ia-agents" style="grid-template-columns:repeat(${Math.min(N, 4)}, minmax(0, 1fr))">${st.map(a => `<div class="ia-agent"><div class="ia-who">${a.n}</div><div class="sig">${a.doing}</div>
        <div class="sub">${a.calls} calls · ${a.cells} cells written${a.unread ? ` · <b>${a.unread} unread</b>` : ""}</div></div>`).join("")}</div>
      <div class="sub" style="margin:6px 0 2px">${ow.cells} cells in the table so far${ow.n ? `, ${ow.n} overwritten by a different agent` : ""}. Board: ${posted.length} of ${ep.board.length} messages posted.</div>
      ${posted.length ? `<div class="ia-board">${posted.map(b => {
        const reads = names.filter(n => n !== b.sender).map(n => { const r = ev.readAt[b.i] && ev.readAt[b.i][n]; return r && r.end <= t ? `<span class="ok-mark">${n} ✓</span>` : `<span class="muted">${n} –</span>`; }).join(" ");
        return `<div class="ia-bmsg"><span class="mono sub">[${b.i}] ${esc(b.sender)} · ${fmtT(ev.posted[b.i].end, ev.timed)}</span> ${esc(b.text.slice(0, 200))}${b.text.length > 200 ? "…" : ""}<div class="sub">read: ${reads}</div></div>`;
      }).join("")}</div>` : ""}`;
    pane.querySelectorAll(".ia-log .ia-row[data-t]").forEach(r => r.classList.toggle("future", +r.dataset.t > t));
    const nowRow = [...pane.querySelectorAll(".ia-log .ia-row[data-t]")].filter(r => +r.dataset.t <= t).pop();
    pane.querySelectorAll(".ia-row.now").forEach(r => r.classList.remove("now"));
    if (nowRow) nowRow.classList.add("now");
  };
  slider.oninput = () => render(+slider.value);
  $("#iaplay").onclick = () => {
    if (PLAY) { clearInterval(PLAY); PLAY = null; $("#iaplay").textContent = "Play"; return; }
    if (+slider.value >= ev.T) slider.value = 0;
    $("#iaplay").textContent = "Pause";
    PLAY = setInterval(() => {
      const v = Math.min(ev.T, +slider.value + ev.T / 400);
      slider.value = v; render(v);
      if (v >= ev.T) { clearInterval(PLAY); PLAY = null; $("#iaplay").textContent = "Play"; }
    }, 60);
  };
  $("#iaall").onchange = e => { location.hash = `#/ep/${encodeURIComponent(STATE.key)}/interaction${e.target.checked ? "?all=1" : ""}`; };
  pane.querySelectorAll(".ia-log .ia-row[data-t]").forEach(r => r.onclick = ev2 => {
    if (ev2.target.closest("a")) return;
    slider.value = r.dataset.t; render(+r.dataset.t);
  });
  const t0 = extra != null && extra !== "" && !Number.isNaN(+extra.split("?")[0]) ? +extra.split("?")[0] : ev.T;
  slider.value = t0; render(t0);
}

// ---- board ----
function boardPane(pane) {
  const { ep } = STATE;
  if (!ep.board.length) { pane.innerHTML = `<p class="muted">${ep.agents.length > 1 ? "Nobody posted on the board in this episode." : "A single agent has no board."}</p>`; return; }
  const postAt = {};
  for (const a of ep.agents) a.steps.forEach((s, i) => { if (s.k === "call" && s.post != null) postAt[s.post] = [a.name, i]; });
  const names = ep.agents.map(a => a.name);
  const lost = ep.agents.reduce((n, a) => n + a.steps.filter(s => s.k === "call" && s.name === "read_board" && s.src === "folded").length, 0);
  pane.innerHTML = `<p class="muted">Messages in the order they were posted. A teammate receives a message when it calls read_board; tool results also tell an agent how many unread messages wait.${lost ? ` In this run ${lost} read_board result${lost > 1 ? "s were" : " was"} later folded out of the agent's context and not kept, so some reads below are missing (runs recorded since 2026-12-03 keep every output).` : ""}</p>` +
    ep.board.map(b => {
      const p = postAt[b.i];
      const readers = (b.read_by || []);
      const notRead = names.filter(n => n !== b.sender && !readers.some(r => r[0] === n));
      return `<div class="msg"><div><div class="who">${esc(b.sender)}</div><div class="meta mono">[${b.i}]${p ? ` · <a href="#/ep/${encodeURIComponent(STATE.key)}/transcript/${p[0]}:${p[1]}">step ${p[1] + 1}</a>` : ""}</div></div>
        <div><div class="text">${esc(b.text)}</div><div class="meta">${readers.length ? "read by " + readers.map(([n, i]) => `<a href="#/ep/${encodeURIComponent(STATE.key)}/transcript/${n}:${i}">${n} (step ${i + 1})</a>`).join(", ") : "no recorded read"}${notRead.length ? ` · not read by ${notRead.join(", ")}` : ""}</div></div></div>`;
    }).join("");
}

// ---- transcripts ----
function stepHtml(s, i, open = false) {
  if (s.k === "say") return `<div class="say">${esc(s.text)}</div>`;
  if (s.k === "note") return `<div class="note">${esc(s.text)}</div>`;
  const cat = catOf(s);
  let body = "";
  if (s.name === "set_cells" && s.args && Array.isArray(s.args.cells)) {
    body = `<table class="cells"><tbody>${s.args.cells.map(c => `<tr><td>${esc(c && c.company)}</td><td class="mono">${esc(c && c.column)}</td><td>${esc(c && c.value)}</td><td class="mono sub">${esc(c && c.chunk_id)}</td></tr>`).join("")}</tbody></table>`;
  } else if (s.name === "post" && s.args) {
    body = `<div class="say" style="border-left:3px solid var(--c-post);padding-left:10px">${esc(s.args.message)}</div>`;
  }
  const srcNote = { recomputed: " · output recomputed (it was folded out of the agent's context later)", unfolded: " · later folded out of the agent's context", folded: " · output folded out of context and not recoverable" }[s.src] || "";
  const lines = (s.out || "").split("\n");
  const preview = lines.slice(0, 1).join(" ").slice(0, 140);
  return `<div class="sig"><span class="dot" style="background:var(--c-${cat})"></span>${s.name === "set_cells" || s.name === "post" ? `<span class="fn">${esc(s.name)}</span>` : `<span class="fn">${esc(s.name)}</span>${esc(sig(s, 600).slice(s.name.length)).replace(/&amp;quot;/g, "&quot;")}`}${s.malformed ? ' <span class="st bad">malformed</span>' : ""}</div>
    ${body}
    <details ${open ? "open" : ""}><summary>result · ${lines.length} line${lines.length === 1 ? "" : "s"}${srcNote}${open ? "" : ` · ${esc(preview)}`}</summary><pre>${esc(s.out || "")}${s.clipped ? "\n…(clipped)" : ""}</pre></details>`;
}

function transcriptPane(pane, extra) {
  const { ep } = STATE;
  let [agent, si] = (extra || "").split(":");
  if (!ep.agents.some(a => a.name === agent)) agent = ep.agents[0].name;
  const a = ep.agents.find(x => x.name === agent);
  const u = a.usage || {};
  pane.innerHTML = `
    <div class="agents">${ep.agents.map(x => `<a href="#/ep/${encodeURIComponent(STATE.key)}/transcript/${x.name}" class="${x.name === agent ? "on" : ""}">${x.name}</a>`).join("")}</div>
    <p class="muted">${a.steps.filter(s => s.k === "call").length} tool calls · ended by ${esc(a.end || "–")}${a.folds ? ` · ${a.folds} old tool results folded out of its context` : ""} · ${((u.prompt || 0) / 1e6).toFixed(2)}M prompt / ${((u.completion || 0) / 1e3).toFixed(1)}k completion tokens${(a.errors || []).length ? ` · errors: ${esc(a.errors.join("; "))}` : ""}</p>
    <details><summary>system prompt</summary><pre>${esc(a.system)}</pre></details>
    <details><summary>request (first user message)</summary><pre>${esc(STATE.task.request)}</pre></details>
    <div style="margin-top:8px">${a.steps.map((s, i) => `<div class="step" id="s-${i}"><div class="n">${i + 1}</div><div>${stepHtml(s, i)}</div></div>`).join("")}</div>`;
  if (si != null && si !== "") {
    const el = $(`#s-${si}`);
    if (el) { el.classList.add("target"); const d = el.querySelector("details"); if (d) d.open = true; setTimeout(() => el.scrollIntoView({ block: "center" }), 30); }
  }
}
