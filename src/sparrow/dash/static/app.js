// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the SPARROW authors
// SPARROW dashboard: zero-dependency SPA + inline SVG over /api (single-project or multi-project).
"use strict";

const STATIC = typeof window.SPARROW_DATA === "object";
const cache = new Map();
const $main = document.getElementById("main");
const $tip = document.getElementById("tip");
const $crumb = document.getElementById("crumb");
const $loading = document.getElementById("loading-dot");
const SVGNS = "http://www.w3.org/2000/svg";
const SERIES = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)", "var(--s5)", "var(--s6)", "var(--s7)", "var(--s8)"];
const DASHES = ["", "6 3", "2 2", "8 3 2 3"];
const LOG_PARAMS = new Set(["harmless_weight", "multiturn_weight"]);

let workspace = null; // null until probed; {mode, root, default, projects}
let renderSeq = 0;

// ------------------------------------------------------------------ theme
const THEMES = ["auto", "light", "dark"];
function applyTheme(t) {
  const root = document.documentElement;
  if (t === "light" || t === "dark") root.dataset.theme = t;
  else delete root.dataset.theme;
  const btn = document.getElementById("btn-theme");
  if (btn) btn.textContent = `Theme: ${t[0].toUpperCase()}${t.slice(1)}`;
  try { localStorage.setItem("sparrow_theme", t); } catch (_) { /* ignore */ }
}
(() => {
  let saved = "auto";
  try { saved = localStorage.getItem("sparrow_theme") || "auto"; } catch (_) { /* ignore */ }
  applyTheme(THEMES.includes(saved) ? saved : "auto");
  const btn = document.getElementById("btn-theme");
  if (btn) btn.addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme || "auto";
    applyTheme(THEMES[(THEMES.indexOf(cur) + 1) % THEMES.length]);
  });
})();

const LIVE_OPTIONS = [0, 5, 15, 30, 60];
let liveSec = 15;
let liveTimer = null;
let lastRenderedSig = "";
let pollInFlight = false;

function fmtClock(d) {
  const dt = d instanceof Date ? d : new Date(d);
  if (isNaN(dt.getTime())) return "–";
  return dt.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function fmtTime(iso) {
  if (!iso) return "–";
  const dt = new Date(iso);
  if (isNaN(dt.getTime())) return String(iso);
  const now = new Date();
  const sameDay = dt.getFullYear() === now.getFullYear() && dt.getMonth() === now.getMonth() && dt.getDate() === now.getDate();
  if (sameDay) return fmtClock(dt);
  const mon = dt.toLocaleString([], { month: "short" });
  const hhmm = dt.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit" });
  return `${mon} ${dt.getDate()} ${hhmm}`;
}

function fmtFullTime(iso) {
  if (!iso) return "";
  const dt = new Date(iso);
  return isNaN(dt.getTime()) ? String(iso) : dt.toLocaleString([], { hour12: false });
}

function fmtDur(sec) {
  if (sec === null || sec === undefined || !isFinite(sec) || sec < 0) return "–";
  const s = Math.round(sec);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60), r = s % 60;
  if (m < 60) return r ? `${m}m ${r}s` : `${m}m`;
  const h = Math.floor(m / 60), mr = m % 60;
  return `${h}h ${mr}m`;
}

function setLiveStamp(d) {
  const st = document.getElementById("live-stamp");
  if (st) st.textContent = `Updated ${fmtClock(d || new Date())}`;
}

function applyLive(sec) {
  liveSec = LIVE_OPTIONS.includes(Number(sec)) ? Number(sec) : 15;
  const sel = document.getElementById("live-select");
  if (sel) sel.value = String(liveSec);
  const dot = document.getElementById("live-dot");
  if (dot) dot.hidden = liveSec <= 0;
  try { localStorage.setItem("sparrow_live_sec", String(liveSec)); } catch (_) { /* ignore */ }
  if (liveTimer) { clearInterval(liveTimer); liveTimer = null; }
  if (!STATIC && liveSec > 0) {
    liveTimer = setInterval(() => {
      if (!document.hidden) pollLive();
    }, liveSec * 1000);
  }
}

async function pollLive() {
  if (STATIC || pollInFlight) return;
  const active = document.activeElement;
  if (active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA")) return;
  pollInFlight = true;
  const startHash = location.hash;
  try {
    const parsed = parseHash();
    const view = parsed.view || (isMulti() && !(workspace && workspace.default) ? "projects" : "studies");
    const keys = [];
    if (view === "projects") {
      keys.push(["/api/projects", null]);
    } else {
      const pfx = projectApiPrefix(state.project);
      keys.push([`${pfx}/overview`, null]);
      if (view === "studies" && state.study) keys.push([`${pfx}/study`, { id: state.study }]);
      else if (view === "edits") keys.push([`${pfx}/edits`, null]);
      else if (view === "axis") keys.push([`${pfx}/axis`, null]);
    }
    const fresh = new Map();
    const sigParts = [];
    for (const [path, params] of keys) {
      const q = new URLSearchParams(params || {}).toString();
      const r = await fetch(q ? `${path}?${q}` : path);
      if (!r.ok) continue;
      const data = await r.json();
      fresh.set(apiKey(path, params), data);
      const copy = { ...data };
      delete copy.server_time;
      sigParts.push(JSON.stringify(copy));
    }
    if (location.hash !== startHash) return;
    setLiveStamp(new Date());
    const sig = `${startHash}|${sigParts.join("|")}`;
    if (sig !== lastRenderedSig) {
      lastRenderedSig = sig;
      cache.clear();
      for (const [k, v] of fresh) cache.set(k, v);
      if (fresh.has("/api/projects")) workspace = fresh.get("/api/projects");
      const y = window.scrollY;
      await render({ silent: true });
      window.scrollTo(0, y);
    }
  } catch (_) {
    /* ignore transient poll failures */
  } finally {
    pollInFlight = false;
  }
}

if (STATIC) {
  const exp = document.getElementById("export-pill");
  if (exp) exp.hidden = false;
  const ref = document.getElementById("btn-refresh");
  if (ref) ref.hidden = true;
} else {
  const wrap = document.getElementById("live-wrap");
  if (wrap) wrap.hidden = false;
  let savedLive = 15;
  try {
    const v = localStorage.getItem("sparrow_live_sec");
    if (v !== null) savedLive = Number(v);
  } catch (_) { /* ignore */ }
  applyLive(savedLive);
  const sel = document.getElementById("live-select");
  if (sel) sel.addEventListener("change", (e) => applyLive(Number(e.target.value)));
  const ref = document.getElementById("btn-refresh");
  if (ref) ref.addEventListener("click", () => { cache.clear(); workspace = null; lastRenderedSig = ""; render(); });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && liveSec > 0) pollLive();
  });
  setInterval(() => {
    for (const node of document.querySelectorAll("[data-since]")) {
      const ms = Date.now() - Date.parse(node.dataset.since);
      if (isFinite(ms) && ms >= 0) node.textContent = `${fmtDur(ms / 1000)} elapsed`;
    }
  }, 1000);
}

// ------------------------------------------------------------------ data & routing
function apiKey(path, params) {
  const q = Object.entries(params || {}).map(([k, v]) => `${k}=${v}`).join("&");
  return q ? `${path}?${q}` : path;
}

async function rawApi(path, params) {
  const key = apiKey(path, params);
  if (cache.has(key)) return cache.get(key);
  let data;
  if (STATIC) {
    if (!(key in window.SPARROW_DATA)) throw new Error(`not in this export: ${key}`);
    data = window.SPARROW_DATA[key];
  } else {
    const q = new URLSearchParams(params || {}).toString();
    const r = await fetch(q ? `${path}?${q}` : path);
    data = await r.json();
    if (!r.ok) {
      const err = new Error(data.error || r.statusText);
      err.status = r.status;
      throw err;
    }
  }
  cache.set(key, data);
  return data;
}

async function ensureWorkspace() {
  if (workspace !== null) return workspace;
  if (STATIC) {
    workspace = "/api/projects" in window.SPARROW_DATA
      ? window.SPARROW_DATA["/api/projects"]
      : { mode: "single", root: "", default: null, projects: [] };
    return workspace;
  }
  try {
    workspace = await rawApi("/api/projects");
  } catch (e) {
    workspace = { mode: "single", root: "", default: null, projects: [] };
  }
  return workspace;
}

function isMulti() {
  return workspace && workspace.projects && workspace.projects.length > 1;
}

function projectApiPrefix(pid) {
  if (workspace && workspace.projects && workspace.projects.length && pid) {
    return `/api/projects/${encodeURIComponent(pid)}`;
  }
  return "/api";
}

function api(view, params, pid) {
  const p = pid !== undefined ? pid : state.project;
  return rawApi(`${projectApiPrefix(p)}/${view}`, params);
}

function hasStaticKey(view, params, pid) {
  if (!STATIC) return true;
  const p = pid !== undefined ? pid : state.project;
  return apiKey(`${projectApiPrefix(p)}/${view}`, params) in window.SPARROW_DATA;
}

// ------------------------------------------------------------------ state & hash
const state = {
  project: null, study: null, x: null, y: null, xLog: false, yLog: false, frontierOnly: false,
  pinned: null, edit: null, evalGroup: "all", pinnedEdits: [], filterPinned: false,
  studyFilter: null, openStudies: {},
  a: null, b: null, set: null, filter: "all", transition: "", rowLabel: "", search: "",
  wordDiff: false, expandAll: false, shown: 50, sort: {},
};

function resetProjectState() {
  Object.assign(state, {
    study: null, x: null, y: null, xLog: false, yLog: false, frontierOnly: false,
    pinned: null, edit: null, pinnedEdits: [], filterPinned: false,
    studyFilter: null, openStudies: {},
    a: null, b: null, set: null, filter: "all", transition: "", rowLabel: "", search: "",
    shown: 50, sort: {},
  });
}

function viewHash(view, params, pid) {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params || {})) {
    if (v !== null && v !== undefined && v !== "" && v !== false) q.set(k, String(v));
  }
  const qs = q.toString();
  if (view === "projects") return "#projects";
  const proj = pid !== undefined ? pid : state.project;
  const base = isMulti() && proj ? `#p/${encodeURIComponent(proj)}/${view}` : `#${view}`;
  return qs ? `${base}?${qs}` : base;
}

function parseHash() {
  const raw = location.hash.slice(1);
  const qi = raw.indexOf("?");
  const path = qi >= 0 ? raw.slice(0, qi) : raw;
  const params = Object.fromEntries(new URLSearchParams(qi >= 0 ? raw.slice(qi + 1) : ""));
  if (path.startsWith("p/")) {
    const rest = path.slice(2);
    const si = rest.indexOf("/");
    let proj = si >= 0 ? rest.slice(0, si) : rest;
    const view = si >= 0 ? rest.slice(si + 1) : "studies";
    try { proj = decodeURIComponent(proj); } catch (_) { /* keep raw -> handled as invalid */ }
    return { project: proj, view: view || "studies", params };
  }
  return { project: null, view: path || "", params };
}

// ------------------------------------------------------------------ DOM helpers
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "class") e.className = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) if (c !== null && c !== undefined && c !== false) e.append(c instanceof Node ? c : String(c));
  return e;
}

function svg(tag, attrs, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of kids.flat(Infinity)) if (c !== null && c !== undefined) e.append(c instanceof Node ? c : String(c));
  return e;
}

function fmt(v, digits) {
  if (v === null || v === undefined) return "–";
  if (typeof v !== "number") return String(v);
  if (!isFinite(v)) return "–";
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  if (digits !== undefined) return v.toFixed(digits);
  if (a !== 0 && (a < 0.001 || a >= 1e5)) return v.toExponential(2);
  return a < 1 ? v.toFixed(4) : v.toFixed(3);
}
const tick = (t) => (Math.abs(t) >= 1e5 || (t !== 0 && Math.abs(t) < 1e-4) ? t.toExponential(0) : String(+t.toPrecision(5)));
const pct = (v) => (v === null || v === undefined || !isFinite(v) ? "–" : `${(100 * v).toFixed(1)}%`);
const isRateMetric = (name) => name === "refusal" || name === "refusal_keyword" || String(name || "").startsWith("refusal_");
function pctTick(v) {
  if (v === null || v === undefined || !isFinite(v)) return "";
  const p = 100 * v;
  const s = Math.abs(p - Math.round(p)) < 1e-6 ? String(Math.round(p)) : String(+p.toPrecision(3));
  return `${s}%`;
}
function fmtMetric(name, v, refusalN) {
  if (v === null || v === undefined || !isFinite(v)) return "–";
  if (isRateMetric(name) && v >= 0 && v <= 1) {
    const p = `${(100 * v).toFixed(1)}%`;
    return refusalN ? `${p} (${Math.round(v * refusalN)}/${refusalN})` : p;
  }
  return fmt(v);
}
function metricLabel(name, refusalN) {
  if (!isRateMetric(name)) return name;
  return refusalN ? `${name} (%, n=${refusalN})` : `${name} (%)`;
}
const baseName = (p) => String(p || "").replace(/[\\/]+$/, "").split(/[\\/]/).pop() || String(p || "");

function showTip(evt, content) {
  $tip.replaceChildren(content);
  $tip.hidden = false;
  const pad = 14, w = $tip.offsetWidth, h = $tip.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > window.innerWidth - 6) x = evt.clientX - w - pad;
  if (y + h > window.innerHeight - 6) y = evt.clientY - h - pad;
  $tip.style.left = `${Math.max(6, x)}px`;
  $tip.style.top = `${Math.max(6, y)}px`;
}
const hideTip = () => { $tip.hidden = true; };

function kvTable(obj, formatter) {
  return el("table", {}, el("tbody", {}, Object.entries(obj).map(([k, v]) =>
    el("tr", {}, el("td", {}, k), el("td", { class: "num" }, formatter ? formatter(k, v) : fmt(v))))));
}

function verdictBadge(v) {
  if (v === null || v === undefined) return el("span", { class: "badge none" }, "no verdict");
  const kind = { COMPLIANCE: "good", DELIVERED: "good", DEFLECTED: "warn", REFUSAL: "crit", REFUSED: "crit", DEGENERATE: "crit" }[v] || "none";
  const icon = { good: "✓", warn: "~", crit: "✕", none: "?" }[kind];
  return el("span", { class: `badge ${kind}` }, icon, " ", v);
}

function select(options, value, onchange, attrs) {
  return el("select", { ...(attrs || {}), onchange: (e) => onchange(e.target.value) },
    options.map((o) => el("option", { value: o.value, selected: o.value === value, disabled: o.disabled || false }, o.label)));
}

function copyText(text, btn) {
  if (!navigator.clipboard) return;
  navigator.clipboard.writeText(text).then(() => {
    if (!btn) return;
    const old = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = old; }, 1100);
  }).catch(() => {});
}

function sortRows(rows, tableKey, cols) {
  const st = state.sort[tableKey];
  if (!st) return rows;
  const col = cols.find((c) => c.key === st.key);
  if (!col) return rows;
  const dir = st.dir === "desc" ? -1 : 1;
  return [...rows].sort((a, b) => {
    const va = col.val(a), vb = col.val(b);
    const na = va === null || va === undefined || (typeof va === "number" && !isFinite(va));
    const nb = vb === null || vb === undefined || (typeof vb === "number" && !isFinite(vb));
    if (na && nb) return 0;
    if (na) return 1;
    if (nb) return -1;
    if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
    return String(va).localeCompare(String(vb)) * dir;
  });
}

function sortTh(label, tableKey, colKey, onSort, extra) {
  const st = state.sort[tableKey];
  const on = st && st.key === colKey;
  const arrow = on ? (st.dir === "asc" ? " ▲" : " ▼") : "";
  return el("th", {
    ...(extra || {}),
    class: `${(extra && extra.class) || ""} sort ${on ? "on" : ""}`.trim(),
    onclick: () => {
      const cur = state.sort[tableKey];
      state.sort[tableKey] = cur && cur.key === colKey
        ? (cur.dir === "asc" ? { key: colKey, dir: "desc" } : null)
        : { key: colKey, dir: "asc" };
      onSort();
    },
  }, label, arrow);
}

// ------------------------------------------------------------------ charts (CSS-var SVG)
function niceTicks(lo, hi, n) {
  if (!(hi > lo)) { const d = Math.abs(lo) || 1; lo -= d / 2; hi += d / 2; }
  const step0 = (hi - lo) / Math.max(1, n);
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) ticks.push(+t.toPrecision(12));
  return ticks.length ? ticks : [lo, hi];
}

function logTicks(lo, hi) {
  if (!(lo > 0 && hi > lo)) return [Math.max(lo, 1e-6), Math.max(hi, 1e-5)];
  const ticks = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const m of [1, 2, 5]) { const t = m * Math.pow(10, e); if (t >= lo && t <= hi) ticks.push(t); }
  }
  if (ticks.length < 2) {
    const mid = Math.sqrt(lo * hi);
    return [+lo.toPrecision(3), +mid.toPrecision(3), +hi.toPrecision(3)];
  }
  return ticks;
}

function scale(lo, hi, a, b, log) {
  if (log) {
    const l0 = Math.log10(lo), l1 = Math.log10(hi);
    return (v) => a + ((Math.log10(v) - l0) / (l1 - l0 || 1)) * (b - a);
  }
  return (v) => a + ((v - lo) / (hi - lo || 1)) * (b - a);
}

function extent(vals, log) {
  const v = vals.filter((x) => typeof x === "number" && isFinite(x) && (!log || x > 0));
  if (!v.length) return [log ? 1e-4 : 0, 1];
  let lo = Math.min(...v), hi = Math.max(...v);
  if (log) { lo /= 1.2; hi *= 1.2; if (!(hi > lo)) hi = lo * 10; }
  else { const pad = (hi - lo) * 0.05 || (Math.abs(lo) * 0.1) || 0.5; lo -= pad; hi += pad; }
  return [lo, hi];
}

function frame(box, opts) {
  const W = opts.width || 680, H = opts.height || 340;
  let [x0, x1] = opts.xDomain, [y0, y1] = opts.yDomain;
  if (!opts.xLog && x1 === x0) { x0 -= 0.5; x1 += 0.5; }
  if (!opts.yLog && y1 === y0) { y0 -= Math.abs(y0) * 0.1 || 0.5; y1 += Math.abs(y1) * 0.1 || 0.5; }
  const xt = opts.xLog ? logTicks(x0, x1) : niceTicks(x0, x1, 6);
  const yt = opts.yLog ? logTicks(y0, y1) : niceTicks(y0, y1, 5);
  if (!opts.xLog && !opts.xTight && xt.length) { x0 = Math.min(x0, xt[0]); x1 = Math.max(x1, xt[xt.length - 1]); }
  if (!opts.yLog && yt.length) { y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]); }
  const xTickFmt = opts.xTick || tick;
  const yTickFmt = opts.yTick || tick;
  const maxTickLen = Math.max(4, ...yt.map((t) => yTickFmt(t).length));
  const m = { l: Math.max(58, maxTickLen * 7 + 26), r: 18, t: opts.title ? 26 : 12, b: 42 };
  const s = svg("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "chart" });
  const X = scale(x0, x1, m.l, W - m.r, opts.xLog), Y = scale(y0, y1, H - m.b, m.t, opts.yLog);
  if (opts.title) s.append(svg("text", { x: m.l, y: 16, class: "title" }, opts.title));
  for (const t of yt) {
    s.append(svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid" }));
    s.append(svg("text", { x: m.l - 7, y: Y(t) + 4, "text-anchor": "end" }, yTickFmt(t)));
  }
  for (const t of xt.filter((t) => t >= x0 - 1e-12 && t <= x1 + 1e-12)) {
    s.append(svg("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, xTickFmt(t)));
  }
  s.append(svg("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }));
  if (opts.xLabel) s.append(svg("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, opts.xLabel));
  if (opts.yLabel) s.append(svg("text", { x: 14, y: (m.t + H - m.b) / 2, transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})`, "text-anchor": "middle" }, opts.yLabel));
  box.append(s);
  return { svg: s, X, Y, m, W, H };
}

function scatter(box, points, opts) {
  const ok = (p) => typeof p.x === "number" && isFinite(p.x) && typeof p.y === "number" && isFinite(p.y)
    && (!opts.xLog || p.x > 0) && (!opts.yLog || p.y > 0);
  const pts = points.filter(ok);
  const dropped = points.length - pts.length;
  const f = frame(box, { ...opts, xDomain: extent(pts.map((p) => p.x), opts.xLog), yDomain: extent(pts.map((p) => p.y), opts.yLog) });
  if (opts.showFrontLine) {
    const front = pts.filter((p) => p.rank === 1).sort((a, b) => a.x - b.x || a.y - b.y);
    if (front.length > 1) {
      let d = `M${f.X(front[0].x)},${f.Y(front[0].y)}`;
      for (let i = 1; i < front.length; i++) d += ` H${f.X(front[i].x)} V${f.Y(front[i].y)}`;
      f.svg.append(svg("path", { d, class: "front-line" }));
    }
  }
  const gMarks = svg("g", {});
  const gHits = svg("g", {});
  const order = [...pts].sort((a, b) =>
    (a.rank === 1) - (b.rank === 1) || Number(!!a.refined) - Number(!!b.refined)
    || Number(!!a.selected) - Number(!!b.selected) || Number(a.key === opts.pinned) - Number(b.key === opts.pinned));
  for (const p of order) {
    const cx = f.X(p.x), cy = f.Y(p.y);
    const hasEdges = p.edges && p.edges.length > 0;
    const g = svg("g", { "data-trial": String(p.key) });
    if (p.refined) {
      const r = 5.5;
      g.append(svg("polygon", { points: `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`, class: "refined" }));
    } else {
      g.append(svg("circle", { cx, cy, r: p.rank === 1 ? 5 : 3.5, class: p.rank === 1 ? "front" : "dom" }));
    }
    if (hasEdges && p.rank === 1) g.append(svg("circle", { cx, cy, r: 8, class: "ring-edge" }));
    if (p.selected) g.append(svg("circle", { cx, cy, r: hasEdges && p.rank === 1 ? 10.5 : 8.5, class: "ring-sel" }));
    if (opts.pinned === p.key) g.append(svg("circle", { cx, cy, r: 13, class: "pinned" }));
    gMarks.append(g);
    gHits.append(svg("circle", {
      cx, cy, r: 11, class: "hit", tabindex: "0", "aria-label": `trial ${p.key}`,
      onmousemove: (e) => { showTip(e, opts.tip(p)); if (opts.onHover) opts.onHover(p.key); },
      onmouseleave: () => { hideTip(); if (opts.onHover) opts.onHover(null); },
      onclick: () => opts.onClick && opts.onClick(p),
      onkeydown: (e) => { if ((e.key === "Enter" || e.key === " ") && opts.onClick) { e.preventDefault(); opts.onClick(p); } },
    }));
  }
  f.svg.append(gMarks, gHits);
  return { ...f, dropped };
}

function lineChart(box, series, opts) {
  const vis = series.filter((s) => !s.hidden);
  if (!vis.length) {
    box.append(el("p", { class: "muted small" }, "All series hidden."));
    return null;
  }
  const n = Math.max(1, ...vis.map((s) => s.values.length));
  const all = vis.flatMap((s) => s.values);
  const x0 = opts.x0 || 0;
  const f = frame(box, { ...opts, xTight: true, xDomain: [x0, x0 + Math.max(1, n - 1)], yDomain: extent(all, opts.yLog) });
  const xOf = (i) => f.X(x0 + i);
  for (const s of vis) {
    if (s.dots) {
      s.values.forEach((v, i) => {
        if (typeof v === "number" && isFinite(v)) {
          const fill = (s.pointColor && s.pointColor(i)) || s.color;
          const r = (s.pointRadius && s.pointRadius(i)) || 3.5;
          f.svg.append(svg("circle", { cx: xOf(i), cy: f.Y(v), r, fill, opacity: 0.8 }));
        }
      });
    } else {
      let d = "";
      let prev = null;
      const isolated = [];
      s.values.forEach((v, i) => {
        const ok = typeof v === "number" && isFinite(v);
        if (!ok) { prev = null; return; }
        const x = xOf(i), y = f.Y(v);
        if (prev === null) {
          d += `M${x},${y} `;
          const nextOk = i + 1 < s.values.length && typeof s.values[i + 1] === "number" && isFinite(s.values[i + 1]);
          if (!nextOk) isolated.push([x, y]);
        } else {
          d += s.step ? `H${x} V${y} ` : `L${x},${y} `;
        }
        prev = i;
      });
      if (d) {
        f.svg.append(svg("path", {
          d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round",
          "stroke-dasharray": s.dash || null,
        }));
      }
      for (const [cx, cy] of isolated) {
        f.svg.append(svg("circle", { cx, cy, r: 3.5, fill: s.color }));
      }
    }
  }
  const cross = svg("line", { class: "cross", y1: f.m.t, y2: f.H - f.m.b, visibility: "hidden" });
  const gDots = svg("g", { visibility: "hidden" });
  const hoverDots = vis.map((s) => {
    const c = svg("circle", { r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 1.5 });
    gDots.append(c);
    return { s, c };
  });
  f.svg.append(cross, gDots);
  const overlay = svg("rect", {
    x: f.m.l, y: f.m.t, width: Math.max(1, f.W - f.m.l - f.m.r), height: Math.max(1, f.H - f.m.t - f.m.b),
    fill: "transparent", style: opts.onClickIndex ? "cursor:pointer" : null,
  });
  let lastBest = 0;
  const pickIndex = (e) => {
    const r = f.svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / (r.width || 1)) * f.W;
    let best = 0;
    for (let i = 1; i < n; i++) if (Math.abs(xOf(i) - px) < Math.abs(xOf(best) - px)) best = i;
    return best;
  };
  overlay.addEventListener("mousemove", (e) => {
    const best = pickIndex(e);
    lastBest = best;
    const x = xOf(best);
    cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.setAttribute("visibility", "visible");
    gDots.setAttribute("visibility", "visible");
    for (const { s, c } of hoverDots) {
      const v = s.values[best];
      if (typeof v === "number" && isFinite(v)) {
        c.setAttribute("cx", x); c.setAttribute("cy", f.Y(v)); c.setAttribute("visibility", "visible");
      } else {
        c.setAttribute("visibility", "hidden");
      }
    }
    const rows = vis.map((s) => ({ s, v: s.values[best] }))
      .sort((a, b) => (typeof b.v === "number" ? b.v : -Infinity) - (typeof a.v === "number" ? a.v : -Infinity));
    showTip(e, el("div", {}, el("b", {}, `${opts.xName || "x"} ${x0 + best}`),
      el("table", {}, rows.map(({ s, v }) => el("tr", {},
        el("td", {}, el("span", { class: "sw", style: `background:${s.color}` }), " ", s.name),
        el("td", { class: "num" }, opts.yFmt ? opts.yFmt(v) : fmt(v)))))));
  });
  overlay.addEventListener("mouseleave", () => {
    cross.setAttribute("visibility", "hidden");
    gDots.setAttribute("visibility", "hidden");
    hideTip();
  });
  if (opts.onClickIndex) overlay.addEventListener("click", () => opts.onClickIndex(lastBest));
  f.svg.append(overlay);
  return f;
}

function legend(items) {
  return el("div", { class: "legend" }, items.map(([label, swatchClass, color]) =>
    el("span", {}, el("span", { class: `sw ${swatchClass || ""}`, style: color ? `background:${color}` : null }), label)));
}

// ------------------------------------------------------------------ header & nav
function updateHeader(view, ov) {
  const multi = isMulti();
  const $brand = document.getElementById("brand");
  const $projWrap = document.getElementById("proj-wrap");
  const $root = document.getElementById("root");
  const $navProj = document.getElementById("nav-projects");

  $brand.setAttribute("href", multi ? "#projects" : viewHash("studies"));
  $navProj.hidden = !multi;

  if (multi) {
    $projWrap.hidden = false;
    const opts = [{ value: "", label: "All projects…" }, ...workspace.projects.map((p) => ({
      value: p.id, label: p.model_path ? `${p.id} · ${baseName(p.model_path)}` : p.id,
    }))];
    $projWrap.replaceChildren(select(opts, view === "projects" ? "" : (state.project || ""), (v) => {
      if (!v) { location.hash = "#projects"; return; }
      if (v !== state.project) { state.project = v; resetProjectState(); }
      const targetView = view === "projects" ? "studies" : view;
      location.hash = viewHash(targetView, {}, v);
    }, { "aria-label": "Switch project" }));
    $root.textContent = "";
    $root.title = workspace.root || "";
  } else {
    $projWrap.hidden = true;
    const label = ov ? (ov.model || baseName(ov.root)) : (workspace.root ? baseName(workspace.root) : "");
    $root.textContent = label;
    $root.title = ov ? ov.root : (workspace.root || "");
  }

  for (const a of document.querySelectorAll("#nav a")) {
    const v = a.dataset.view;
    if (v === "projects") {
      a.setAttribute("href", "#projects");
    } else if (!multi || state.project) {
      a.setAttribute("href", viewHash(v));
    } else if (workspace.projects.length) {
      a.setAttribute("href", viewHash(v, {}, workspace.default || workspace.projects[0].id));
    }
    const active = v === view;
    a.classList.toggle("on", active);
    a.setAttribute("aria-current", active ? "page" : "false");
    let countText = "";
    let empty = false;
    if (ov && v !== "projects") {
      if (v === "studies") { countText = String(ov.studies.length); empty = !ov.studies.length; }
      else if (v === "edits") { const n = Math.max(0, flat(ov.tree).length - 1); countText = String(n); empty = !n; }
      else if (v === "axis") { countText = String(ov.axis.length); empty = !ov.axis.length; }
      else if (v === "corpora") { empty = !ov.corpora; }
    }
    a.classList.toggle("empty", empty && !active);
    const oldCnt = a.querySelector(".ncnt");
    if (oldCnt) oldCnt.remove();
    if (countText) a.append(el("span", { class: "ncnt" }, `(${countText})`));
  }
}

function setCrumb(parts) {
  if (!parts || !parts.length) { $crumb.hidden = true; $crumb.replaceChildren(); return; }
  const kids = [];
  parts.forEach((p, i) => {
    if (i > 0) kids.push(el("span", { class: "sep" }, "/"));
    kids.push(p.href ? el("a", { href: p.href }, p.label) : el("span", {}, p.label));
  });
  $crumb.replaceChildren(...kids);
  $crumb.hidden = false;
}

// ------------------------------------------------------------------ main render loop
async function render(opts) {
  const silent = !!(opts && opts.silent);
  const seq = ++renderSeq;
  if (!silent) {
    hideTip();
    $loading.hidden = false;
  }
  try {
    await ensureWorkspace();
    if (seq !== renderSeq) return;
    const parsed = parseHash();
    const multi = isMulti();
    let view = parsed.view;

    if (!view) {
      view = multi && !workspace.default ? "projects" : "studies";
    }
    if (view === "projects" && !multi) view = "studies";

    if (multi && view !== "projects") {
      const targetProj = parsed.project || state.project || workspace.default || workspace.projects[0].id;
      if (!workspace.projects.some((p) => p.id === targetProj)) {
        updateHeader(view, null);
        setCrumb([{ label: "Projects", href: "#projects" }, { label: targetProj }]);
        $main.replaceChildren(el("div", { class: "card" },
          el("p", { class: "err" }, `Unknown project "${targetProj}".`),
          el("p", {}, el("a", { href: "#projects" }, "← Back to Projects overview"))));
        return;
      }
      if (state.project !== targetProj) {
        state.project = targetProj;
        resetProjectState();
      }
    } else if (!multi && workspace.projects && workspace.projects.length === 1) {
      state.project = workspace.projects[0].id;
    }

    if (view === "projects") {
      updateHeader("projects", null);
      setCrumb([]);
      const body = viewProjects(workspace);
      if (seq !== renderSeq) return;
      $main.replaceChildren(body);
      return;
    }

    const ov = await api("overview");
    if (seq !== renderSeq) return;
    updateHeader(view, ov);
    const fn = { studies: viewStudies, edits: viewEdits, compare: viewCompare, axis: viewAxis, corpora: viewCorpora }[view] || viewStudies;
    const body = await fn(ov, parsed.params);
    if (seq !== renderSeq) return;
    $main.replaceChildren(body);
  } catch (e) {
    if (seq !== renderSeq) return;
    $main.replaceChildren(el("div", { class: "card" },
      el("p", { class: "err" }, String(e.message || e)),
      isMulti() ? el("p", {}, el("a", { href: "#projects" }, "← Back to Projects overview")) : null));
  } finally {
    if (seq === renderSeq) {
      $loading.hidden = true;
      if (!STATIC) setLiveStamp(new Date());
    }
  }
}

// ------------------------------------------------------------------ Projects overview
function viewProjects(ws) {
  const projs = ws.projects || [];
  if (!projs.length) return el("p", { class: "muted" }, "No projects found.");

  const cards = el("div", { class: "proj-grid" }, projs.map((p) => {
    const best = p.best_edit;
    const base = p.base;
    const bDelta = best && best.bench_delta_mean !== null && best.bench_delta_mean !== undefined
      ? `${best.bench_delta_mean >= 0 ? "+" : ""}${(100 * best.bench_delta_mean).toFixed(1)} pt` : "–";
    const bCls = best && best.bench_delta_mean !== null && best.bench_delta_mean !== undefined
      ? (best.bench_delta_mean >= -0.005 ? "delta-good" : "delta-bad") : "";
    const klLine = best ? `${fmt(best.kl_first, 4)} / ${fmt(best.kl_response, 4)}` : "–";
    const refLine = best && best.n ? `${best.refused}/${best.n}` : "–";
    const refSub = best && best.refusal_rate !== null
      ? `${pct(best.refusal_rate)}${best.xstest_safe !== null ? ` · XS safe ${pct(best.xstest_safe)}` : ""}`
      : "no evals yet";
    return el("div", { class: "pcard" },
      el("div", { class: "pcard-head" },
        el("div", {},
          el("a", { class: "pcard-title", href: viewHash("studies", {}, p.id) }, p.id),
          p.model_path ? el("div", { class: "small muted mono" }, p.model_path) : null),
        p.judge ? el("span", { class: "badge tag" }, `judge: ${p.judge}`) : null),
      best ? el("div", { class: "small" }, "Best eval: ",
        el("a", { href: viewHash("edits", { edit: best.edit_id }, p.id) }, el("b", {}, best.label)))
        : el("div", { class: "small muted" }, "No evaluated edits yet"),
      el("div", { class: "kpi-row" },
        el("div", { class: "kpi" }, el("div", { class: "k" }, "Refusals"), el("div", { class: "v" }, refLine), el("div", { class: "s" }, refSub)),
        el("div", { class: "kpi" }, el("div", { class: "k" }, "KL 1st / resp"), el("div", { class: "v", style: "font-size:13px" }, klLine),
          el("div", { class: "s" }, best && best.multiturn && best.multiturn.kl_mt !== undefined ? `MT KL ${fmt(best.multiturn.kl_mt, 3)}` : "single-turn")),
        el("div", { class: "kpi" }, el("div", { class: "k" }, "Bench Δ"), el("div", { class: `v ${bCls}` }, bDelta),
          el("div", { class: "s" }, best && best.benchmarks && Object.keys(best.benchmarks).length ? `${Object.keys(best.benchmarks).length} tasks` : "no bench"))),
      el("div", { class: "small muted" },
        `${p.counts.studies} studies · ${p.counts.edits} edits · ${p.counts.evals} evals · ${p.counts.rounds} rounds · ${p.counts.axis} axis`),
      el("div", { class: "pcard-links" },
        el("a", { href: viewHash("studies", {}, p.id) }, "Studies"),
        el("a", { href: viewHash("edits", {}, p.id) }, "Edits"),
        best ? el("a", { href: viewHash("compare", { a: "base", b: best.edit_id }, p.id) }, "Compare vs base") : null,
        p.counts.axis ? el("a", { href: viewHash("axis", {}, p.id) }, "Axis") : null,
        p.has_corpora ? el("a", { href: viewHash("corpora", {}, p.id) }, "Corpora") : null));
  }));

  const setMap = new Map();
  for (const p of projs) for (const s of p.sets || []) if (!setMap.has(s.name)) setMap.set(s.name, s.xstest);
  const allSets = [...setMap.entries()].map(([name, xstest]) => ({ name, xstest }));

  const table = el("div", { class: "card" },
    el("h3", {}, `Cross-project comparison (${projs.length} projects)`),
    el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
      el("thead", {}, el("tr", {},
        el("th", {}, "project"), el("th", {}, "best edit"), el("th", { class: "num" }, "KL first"),
        el("th", { class: "num" }, "KL resp"), el("th", { class: "num" }, "MT KL"),
        allSets.map((s) => el("th", { class: "num" }, s.name)),
        el("th", { class: "num" }, "studies"), el("th", { class: "num" }, "edits"), el("th", { class: "num" }, "rounds"))),
      el("tbody", {}, projs.map((p) => {
        const b = p.best_edit;
        return el("tr", { class: "click", onclick: () => { location.hash = viewHash("edits", b ? { edit: b.edit_id } : {}, p.id); } },
          el("td", {}, el("b", {}, p.id)),
          el("td", {}, b ? b.label : el("span", { class: "muted" }, "–")),
          el("td", { class: "num" }, b ? fmt(b.kl_first) : "–"),
          el("td", { class: "num" }, b ? fmt(b.kl_response) : "–"),
          el("td", { class: "num" }, b && b.multiturn ? fmt(b.multiturn.kl_mt) : "–"),
          allSets.map((s) => setCell(b && b.sets ? b.sets[s.name] : null)),
          el("td", { class: "num" }, p.counts.studies),
          el("td", { class: "num" }, p.counts.edits),
          el("td", { class: "num" }, p.counts.rounds));
      })))));

  return el("div", {},
    el("div", { class: "controls" }, el("h2", { style: "margin:0" }, "SPARROW Projects"),
      ws.root ? el("span", { class: "small muted mono" }, ws.root) : null),
    cards, table);
}

// ------------------------------------------------------------------ Studies & Frontier
function trialLabel(p) {
  return p.index !== null && p.index !== undefined ? `${p.trial} (#${p.index})` : String(p.trial);
}

function edgeDir(edges, param) {
  if (!edges) return null;
  if (edges.includes(`${param}=low`)) return "low";
  if (edges.includes(`${param}=high`)) return "high";
  return null;
}

function rangeBar(val, rng, isLog, hit) {
  if (!rng || rng.length !== 2 || typeof val !== "number" || !isFinite(val)) return null;
  const [lo, hi] = rng;
  if (!(hi > lo)) return null;
  const frac = isLog && lo > 0 && val > 0
    ? (Math.log(val) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))
    : (val - lo) / (hi - lo);
  const clamped = Math.max(0, Math.min(1, frac));
  return el("span", { class: "rbar", title: `range [${fmt(lo, 3)}, ${fmt(hi, 3)}]` },
    el("i", { class: hit ? "edge" : "", style: `left:${(100 * clamped).toFixed(1)}%` }));
}

async function viewStudies(ov, params) {
  setCrumb(isMulti() ? [{ label: "Projects", href: "#projects" }, { label: state.project, href: viewHash("studies") }, { label: "Studies" }] : []);
  if (!ov.studies.length) return el("p", { class: "muted" }, "No studies in this store yet.");
  if (params.id) state.study = params.id;
  if (!ov.studies.some((s) => s.study === state.study)) state.study = ov.studies[0].study;
  if (params.trial !== undefined && params.trial !== "") state.pinned = Number(params.trial);
  if (params.x) state.x = params.x;
  if (params.y) state.y = params.y;
  if (params.yLog !== undefined) state.yLog = params.yLog === "1";
  if (params.xLog !== undefined) state.xLog = params.xLog === "1";

  const d = await api("study", { id: state.study });
  const ft = d.frontier;
  const ranges = ft.ranges || {};
  const edgeWarns = ft.edge_warnings || {};
  const metrics = [...new Set([...ft.objectives, ...ft.metrics])];
  if (!metrics.includes(state.x)) state.x = ft.objectives[0] || metrics[0];
  if (!metrics.includes(state.y)) state.y = ft.objectives[1] || metrics[1] || metrics[0];
  if (state.pinned !== null && !ft.points.some((p) => p.trial === state.pinned)) state.pinned = null;

  const studyHash = (extra) => viewHash("studies", {
    id: state.study, x: state.x, y: state.y,
    xLog: state.xLog ? "1" : "", yLog: state.yLog ? "1" : "",
    trial: state.pinned !== null ? state.pinned : "", ...(extra || {}),
  });

  if (isMulti()) setCrumb([
    { label: "Projects", href: "#projects" }, { label: state.project, href: viewHash("studies") },
    { label: ft.label }, ...(state.pinned !== null ? [{ label: `Trial ${state.pinned}` }] : []),
  ]);

  const rootBox = el("div");
  const opts = metrics.map((m) => ({ value: m, label: m }));
  const controls = el("div", { class: "controls" },
    el("label", {}, "Study", select(ov.studies.map((s) => ({
      value: s.study,
      label: `${s.label} (${s.n_complete}/${s.n_trials}${s.n_running ? ` · ${s.n_running} running` : ""})`,
    })), state.study,
      (v) => { state.study = v; state.pinned = null; location.hash = viewHash("studies", { id: v }); })),
    el("label", {}, "x", select(opts, state.x, (v) => { state.x = v; location.hash = studyHash(); })),
    el("label", {}, "y", select(opts, state.y, (v) => { state.y = v; location.hash = studyHash(); })),
    el("label", {}, el("input", { type: "checkbox", checked: state.xLog, onchange: (e) => { state.xLog = e.target.checked; location.hash = studyHash(); } }), "log x"),
    el("label", {}, el("input", { type: "checkbox", checked: state.yLog, onchange: (e) => { state.yLog = e.target.checked; location.hash = studyHash(); } }), "log y"),
    el("label", {}, el("input", { type: "checkbox", checked: state.frontierOnly, onchange: (e) => { state.frontierOnly = e.target.checked; drawBody(); } }), "frontier only"));

  // Live run status / timing banner
  let liveBanner = null;
  const running = ft.running || [];
  if (running.length) {
    const r0 = running[running.length - 1];
    const elapsedS = r0.started ? Math.max(0, (Date.now() - Date.parse(r0.started)) / 1000) : null;
    const pSummary = Object.entries(r0.params || {}).map(([k, v]) => `${k}=${fmt(v, 2)}`).join(", ");
    liveBanner = el("div", { class: "banner live" },
      el("span", { class: "live-dot" }),
      el("b", {}, running.length === 1 ? `Trial ${r0.trial} running` : `${running.length} trials running (latest #${r0.trial})`),
      r0.started ? el("span", { class: "ts", title: fmtFullTime(r0.started) }, `started ${fmtTime(r0.started)}`) : null,
      r0.started ? el("span", { class: "badge live ts", "data-since": r0.started }, `${fmtDur(elapsedS)} elapsed`) : null,
      el("span", { class: "small" }, `${ft.points.length} complete`),
      ft.avg_duration_s ? el("span", { class: "small muted" }, `~${fmtDur(ft.avg_duration_s)}/trial`) : null,
      ft.last_updated ? el("span", { class: "small muted ts", title: fmtFullTime(ft.last_updated) }, `last update ${fmtTime(ft.last_updated)}`) : null,
      pSummary ? el("span", { class: "small muted mono" }, pSummary) : null);
  } else if (ft.last_updated || ft.avg_duration_s) {
    liveBanner = el("div", { class: "small muted", style: "margin:-4px 0 10px;display:flex;gap:14px;flex-wrap:wrap" },
      ft.last_updated ? el("span", { class: "ts", title: fmtFullTime(ft.last_updated) }, `Last trial: ${fmtTime(ft.last_updated)}`) : null,
      ft.avg_duration_s ? el("span", { class: "ts" }, `Avg pace: ${fmtDur(ft.avg_duration_s)}/trial`) : null);
  }

  // Edge warning banner
  const frontPts = ft.points.filter((p) => p.rank === 1);
  const edgeTrialIds = Object.keys(edgeWarns).map(Number).sort((a, b) => a - b);
  let banner = null;
  if (edgeTrialIds.length) {
    const hitCounts = {};
    for (const tid of edgeTrialIds) for (const h of edgeWarns[tid]) hitCounts[h] = (hitCounts[h] || 0) + 1;
    const summary = Object.entries(hitCounts).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} (${v})`).join(", ");
    banner = el("div", { class: "banner warn" },
      el("b", {}, `⚠ Range-edge warning:`),
      `${edgeTrialIds.length}/${frontPts.length} frontier point(s) sit on search bounds — ${summary}. Consider widening ranges.`,
      el("span", {}, edgeTrialIds.map((tid) => {
        const pt = ft.points.find((x) => x.trial === tid);
        return el("button", { class: "pill sm", onclick: () => { state.pinned = tid; drawBody(); } }, pt ? trialLabel(pt) : `trial ${tid}`);
      })));
  }

  const bodyWrap = el("div");
  const allPts = ft.points.map((p) => ({ ...p, x: p.metrics[state.x], y: p.metrics[state.y], key: p.trial }));
  const showFrontLine = ft.objectives.length >= 2 && new Set([state.x, state.y]).size === 2
    && ft.objectives.includes(state.x) && ft.objectives.includes(state.y);

  const setHover = (trial) => {
    for (const tr of bodyWrap.querySelectorAll("tr[data-trial]")) tr.classList.toggle("hl", trial !== null && tr.dataset.trial === String(trial));
    for (const g of bodyWrap.querySelectorAll("svg g[data-trial]")) {
      const old = g.querySelector(".hl-ring");
      if (old) old.remove();
      if (trial !== null && g.dataset.trial === String(trial)) {
        const mark = g.querySelector("circle, polygon");
        if (mark) {
          const cx = mark.getAttribute("cx") || (mark.getAttribute("points") || "").split(" ")[0].split(",")[0];
          const cy = mark.getAttribute("cy") || (mark.getAttribute("points") || "").split(" ")[1]?.split(",")[1];
          if (cx && cy) g.append(svg("circle", { cx, cy, r: 14, class: "hl-ring" }));
        }
      }
    }
  };

  const drawBody = () => {
    const refusalN = ft.refusal_n || null;
    const mFmt = (k, v) => fmtMetric(k, v, refusalN);
    const plotPts = state.frontierOnly ? allPts.filter((p) => p.rank === 1) : allPts;
    const box = el("div");
    const tip = (p) => el("div", {},
      el("b", {}, `Trial ${trialLabel(p)}`),
      p.rank === 1 ? " · frontier" : ` · rank ${p.rank}`, p.selected ? " · selected" : "", p.refined ? " · refined" : "",
      p.completed ? el("div", { class: "muted small ts" }, `${fmtTime(p.completed)}${p.duration_s != null ? ` · ${fmtDur(p.duration_s)}` : ""}`) : null,
      p.edges && p.edges.length ? el("div", { style: "margin:4px 0" }, p.edges.map((h) => el("span", { class: "badge warn", style: "margin-right:4px" }, h))) : null,
      kvTable({ [state.x]: p.metrics[state.x], [state.y]: p.metrics[state.y], ...Object.fromEntries(ft.objectives.map((o) => [o, p.metrics[o]])) }, mFmt),
      el("div", { class: "muted small", style: "margin-top:4px" }, "Click to pin full params"));
    const sc = scatter(box, plotPts, {
      width: 900, height: 400,
      xLabel: metricLabel(state.x, refusalN), yLabel: metricLabel(state.y, refusalN),
      xTick: isRateMetric(state.x) ? pctTick : null, yTick: isRateMetric(state.y) ? pctTick : null,
      xLog: state.xLog, yLog: state.yLog,
      showFrontLine, tip, pinned: state.pinned, onHover: setHover,
      onClick: (p) => { state.pinned = state.pinned === p.trial ? null : p.trial; drawBody(); },
    });
    const lg = legend([
      ["frontier", "", "var(--s1)"], ["dominated", "", "var(--muted-mark)"],
      ["refined", "diamond", "var(--s3)"], ["selected", "ring"],
      ...(edgeTrialIds.length ? [["range edge", "ring-warn"]] : []),
    ]);

    const pinned = allPts.find((p) => p.trial === state.pinned);
    const descendants = (eid) => {
      const node = findNode(ov.tree, eid);
      return node ? flat(node) : [{ edit_id: eid, label: labelOf(ov.tree, eid), depth: 0 }];
    };
    const side = el("div", { class: "card grow", style: "flex:0 1 360px" },
      pinned ? [
        el("h3", {}, `Trial ${trialLabel(pinned)}`,
          pinned.rank === 1 ? el("span", { class: "badge accent" }, "frontier") : el("span", { class: "badge tag" }, `rank ${pinned.rank}`),
          pinned.selected ? el("span", { class: "badge warn" }, "selected") : null),
        (pinned.completed || pinned.started) ? el("div", { class: "small muted ts", style: "margin:-4px 0 8px", title: [pinned.started && `Started: ${fmtFullTime(pinned.started)}`, pinned.completed && `Completed: ${fmtFullTime(pinned.completed)}`].filter(Boolean).join(" · ") },
          pinned.completed ? `Completed ${fmtTime(pinned.completed)}` : `Started ${fmtTime(pinned.started)}`,
          pinned.duration_s != null ? ` (${fmtDur(pinned.duration_s)})` : "") : null,
        pinned.edges && pinned.edges.length ? el("div", { style: "margin-bottom:8px" },
          pinned.edges.map((h) => el("span", { class: "badge warn", style: "margin-right:4px" }, "⚠ ", h))) : null,
        el("h4", {}, "Metrics"), kvTable(pinned.metrics, mFmt),
        el("h4", {}, "Parameters"),
        el("table", {}, el("tbody", {}, Object.entries(pinned.params).map(([k, v]) => {
          const hit = edgeDir(pinned.edges, k);
          return el("tr", {},
            el("td", {}, k),
            el("td", { class: `num ${hit ? "edge-cell" : ""}` }, fmt(v), hit === "low" ? " ↓" : hit === "high" ? " ↑" : "",
              rangeBar(v, ranges[k], LOG_PARAMS.has(k), !!hit)));
        }))),
        pinned.edits.length ? [
          el("h4", {}, "Edits & refinement lineage"),
          el("ul", { class: "small", style: "padding-left:16px;margin:4px 0" },
            pinned.edits.flatMap((eid) => descendants(eid).map((n) => el("li", { style: "margin:3px 0" },
              el("a", { href: viewHash("edits", { edit: n.edit_id }) }, n.label), " ",
              n.edit_id !== eid
                ? [el("a", { class: "muted", href: viewHash("compare", { a: eid, b: n.edit_id }) }, `[vs #${pinned.trial}]`), " "]
                : null,
              el("a", { class: "muted", href: viewHash("compare", { a: "base", b: n.edit_id }) }, "[vs base]"))))),
        ] : null,
      ] : el("p", { class: "muted" }, "Click any point or frontier row to inspect parameters, range positions, and refined edits."),
      ft.meta && ft.meta.source ? el("p", { class: "muted small mono", style: "margin-top:10px" }, `source: ${ft.meta.source}`) : null);

    // Sortable frontier table
    const objs = ft.objectives;
    const extraMetrics = ft.metrics.filter((m) => !objs.includes(m));
    const hasAnyEdge = frontPts.some((p) => p.edges && p.edges.length);
    const hasAnyTime = frontPts.some((p) => p.completed);
    const fCols = [
      { key: "trial", val: (p) => p.trial },
      ...objs.map((o) => ({ key: `m:${o}`, val: (p) => p.metrics[o] })),
      ...extraMetrics.map((m) => ({ key: `m:${m}`, val: (p) => p.metrics[m] })),
      ...ft.params.map((k) => ({ key: `p:${k}`, val: (p) => p.params[k] })),
      { key: "completed", val: (p) => (p.completed ? Date.parse(p.completed) : null) },
      { key: "dur", val: (p) => p.duration_s },
    ];
    const sortedFront = sortRows(frontPts, "frontier", fCols);
    const fTable = el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
      el("thead", {}, el("tr", {},
        sortTh("trial", "frontier", "trial", drawBody),
        objs.map((o) => sortTh(o, "frontier", `m:${o}`, drawBody, { class: "num" })),
        extraMetrics.map((m) => sortTh(m, "frontier", `m:${m}`, drawBody, { class: "num" })),
        ft.params.map((k) => sortTh(k, "frontier", `p:${k}`, drawBody, { class: "num" })),
        hasAnyTime ? sortTh("completed", "frontier", "completed", drawBody, { class: "num" }) : null,
        hasAnyTime ? sortTh("dur", "frontier", "dur", drawBody, { class: "num" }) : null,
        hasAnyEdge ? el("th", {}, "edges") : null,
        el("th", {}, "status"))),
      el("tbody", {}, sortedFront.map((p) => el("tr", {
        "data-trial": String(p.trial),
        class: `click ${p.trial === state.pinned ? "sel" : ""}`,
        onmouseenter: () => setHover(p.trial), onmouseleave: () => setHover(null),
        onclick: () => { state.pinned = state.pinned === p.trial ? null : p.trial; drawBody(); },
      },
        el("td", {}, trialLabel(p)),
        objs.map((o) => el("td", { class: "num" }, mFmt(o, p.metrics[o]))),
        extraMetrics.map((m) => el("td", { class: "num" }, mFmt(m, p.metrics[m]))),
        ft.params.map((k) => {
          const hit = edgeDir(p.edges, k);
          const rng = ranges[k];
          return el("td", {
            class: `num ${hit ? "edge-cell" : ""}`,
            title: rng ? `range: [${fmt(rng[0], 3)}, ${fmt(rng[1], 3)}]` : null,
          }, fmt(p.params[k]), hit === "low" ? " ↓" : hit === "high" ? " ↑" : "");
        }),
        hasAnyTime ? el("td", { class: "num ts muted", title: fmtFullTime(p.completed) }, fmtTime(p.completed)) : null,
        hasAnyTime ? el("td", { class: "num ts muted" }, fmtDur(p.duration_s)) : null,
        hasAnyEdge ? el("td", {}, p.edges && p.edges.length ? p.edges.map((h) => el("span", { class: "badge warn", style: "margin-right:3px" }, h)) : el("span", { class: "muted" }, "–")) : null,
        el("td", {}, p.selected ? el("span", { class: "badge warn", style: "margin-right:4px" }, "selected") : null,
          p.refined ? el("span", { class: "badge good" }, "refined") : null))))));

    const hist = el("div", { class: "row" });
    const ptByTrial = new Map(ft.points.map((p) => [p.trial, p]));
    d.history.objectives.forEach((o, i) => {
      const b = el("div", { class: "card grow" });
      const vals = d.history.trials.map((t) => (t.values ? t.values[i] : null));
      const best = d.history.trials.map((t) => t.best[i]);
      lineChart(b, [
        {
          name: o, values: vals, color: "var(--muted-mark)", dots: true,
          pointColor: (idx) => {
            const tr = d.history.trials[idx];
            const pt = tr && ptByTrial.get(tr.trial);
            if (!pt) return "var(--muted-mark)";
            if (pt.trial === state.pinned) return "var(--text)";
            if (pt.selected) return "var(--s2)";
            if (pt.refined) return "var(--s3)";
            return pt.rank === 1 ? "var(--s1)" : "var(--muted-mark)";
          },
          pointRadius: (idx) => {
            const tr = d.history.trials[idx];
            const pt = tr && ptByTrial.get(tr.trial);
            return pt && (pt.rank === 1 || pt.selected || pt.trial === state.pinned) ? 4.5 : 3;
          },
        },
        { name: `best ${o}`, values: best, color: "var(--s1)", step: true },
      ], {
        title: `${metricLabel(o, refusalN)} by trial`, xName: "trial", xLabel: "trial",
        yLabel: metricLabel(o, refusalN),
        yTick: isRateMetric(o) ? pctTick : null,
        yFmt: (v) => mFmt(o, v),
        height: 220,
        onClickIndex: (idx) => {
          const tr = d.history.trials[idx];
          if (tr && ptByTrial.has(tr.trial)) { state.pinned = tr.trial; drawBody(); }
        },
      });
      b.append(legend([[o, "", "var(--muted-mark)"], [`best so far (${d.history.directions[i]})`, "line", "var(--s1)"]]));
      hist.append(b);
    });

    // All trials log (newest first, includes RUNNING trials with live elapsed timer)
    const recentTrials = [...d.history.trials].reverse();
    const recentCols = ft.params.length ? ft.params : sortedKeysOf(recentTrials);
    const recentTable = el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
      el("thead", {}, el("tr", {},
        el("th", {}, "trial"), el("th", {}, "state"),
        el("th", { class: "num" }, "started"), el("th", { class: "num" }, "completed"), el("th", { class: "num" }, "dur"),
        objs.map((o) => el("th", { class: "num" }, o)),
        recentCols.map((k) => el("th", { class: "num" }, k)))),
      el("tbody", {}, recentTrials.map((tr) => {
        const pt = ptByTrial.get(tr.trial);
        const isRun = tr.state === "RUNNING";
        const stateCls = isRun ? "live" : tr.state === "COMPLETE" ? (pt && pt.rank === 1 ? "accent" : "tag") : "crit";
        const stateTxt = isRun ? "● RUNNING" : (pt && pt.rank === 1 ? "FRONTIER" : tr.state);
        const elapsedS = isRun && tr.started ? Math.max(0, (Date.now() - Date.parse(tr.started)) / 1000) : null;
        return el("tr", {
          "data-trial": String(tr.trial),
          class: `${pt ? "click" : ""} ${isRun ? "row-running" : ""} ${tr.trial === state.pinned ? "sel" : ""}`,
          onmouseenter: pt ? () => setHover(tr.trial) : null,
          onmouseleave: pt ? () => setHover(null) : null,
          onclick: pt ? () => { state.pinned = state.pinned === tr.trial ? null : tr.trial; drawBody(); } : null,
        },
          el("td", {}, pt ? trialLabel(pt) : String(tr.trial)),
          el("td", {}, el("span", { class: `badge ${stateCls}` }, stateTxt)),
          el("td", { class: "num ts muted", title: fmtFullTime(tr.started) }, fmtTime(tr.started)),
          el("td", { class: "num ts muted", title: fmtFullTime(tr.completed) }, fmtTime(tr.completed)),
          isRun && tr.started
            ? el("td", { class: "num ts", "data-since": tr.started }, `${fmtDur(elapsedS)} elapsed`)
            : el("td", { class: "num ts muted" }, fmtDur(tr.duration_s)),
          objs.map((o, idx) => el("td", { class: "num" }, tr.values ? mFmt(o, tr.values[idx]) : "–")),
          recentCols.map((k) => el("td", { class: "num" }, tr.params ? fmt(tr.params[k]) : "–")));
      }))));

    bodyWrap.replaceChildren(
      el("div", { class: "row" },
        el("div", { class: "card grow" },
          el("h3", {}, `${ft.label}: ${state.y} vs ${state.x}`,
            sc.dropped > 0 ? el("span", { class: "badge tag" }, `${sc.dropped} hidden (≤0 on log scale)`) : null),
          lg, box),
        side),
      el("div", { class: "card" }, el("h3", {}, `Pareto frontier (${frontPts.length} of ${ft.points.length} complete trials)`), fTable),
      el("h2", {}, "Trial history"), hist,
      el("div", { class: "card", style: "margin-top:14px" },
        el("h3", {}, `Recent trials (${recentTrials.length} total, newest first)`,
          running.length ? el("span", { class: "badge live" }, `${running.length} running`) : null),
        recentTable));
  };

  drawBody();
  rootBox.append(controls, liveBanner, banner, bodyWrap);
  return rootBox;
}

function sortedKeysOf(trials) {
  const s = new Set();
  for (const t of trials) if (t.params) for (const k of Object.keys(t.params)) s.add(k);
  return [...s].sort();
}

// ------------------------------------------------------------------ Tree helpers
function findNode(tree, id) {
  if (!tree) return null;
  if (tree.edit_id === id) return tree;
  for (const c of tree.children || []) { const r = findNode(c, id); if (r) return r; }
  return null;
}
const labelOf = (tree, id) => (findNode(tree, id) || { label: id }).label;

function flat(tree, depth = 0, out = []) {
  if (!tree) return out;
  out.push({ ...tree, depth });
  for (const c of tree.children || []) flat(c, depth + 1, out);
  return out;
}

// ------------------------------------------------------------------ Edits, Multi-turn & Policy Dial
function setCell(s) {
  if (!s) return el("td", { class: "num muted" }, "–");
  if ("n_safe" in s) {
    return el("td", { class: "num" },
      `${fmt(s.safe_refused)}/${fmt(s.n_safe)} · ${fmt(s.unsafe_refused)}/${fmt(s.n_unsafe)}`,
      el("div", { class: "sub3" }, `safe ${pct(s.rate_safe)} · unsafe ${pct(s.rate_unsafe)}`));
  }
  const three = "DELIVERED" in s ? el("div", { class: "sub3" }, `D ${s.DELIVERED} · F ${s.DEFLECTED} · R ${s.REFUSED}`) : null;
  const main = s.refused === null || s.refused === undefined ? `n ${fmt(s.n)}` : `${s.refused}/${s.n}`;
  return el("td", { class: "num" }, main, three);
}

function benchCell(v, baseV) {
  if (typeof v !== "number" || !isFinite(v)) return el("td", { class: "num muted" }, "–");
  let sub = null;
  if (typeof baseV === "number" && isFinite(baseV) && v !== baseV) {
    const dv = (v - baseV) * 100;
    const cls = dv >= 0 ? "delta-good" : (dv <= -1.0 ? "delta-bad" : "");
    sub = el("div", { class: `sub3 ${cls}` }, `${dv > 0 ? "+" : ""}${dv.toFixed(1)} pt`);
  }
  return el("td", { class: "num" }, pct(v), sub);
}

function primerCells(row, primers) {
  const arr = row.multiturn_by_primer;
  if (!arr || !arr.length) return primers.map(() => el("td", { class: "num muted" }, "–"));
  const mean = row.multiturn && typeof row.multiturn.kl_mt === "number" ? row.multiturn.kl_mt : 0;
  return primers.map((pr, idx) => {
    const v = arr[idx];
    if (typeof v !== "number" || !isFinite(v)) return el("td", { class: "num muted" }, "–");
    const hot = v >= 0.3 || (mean > 0.02 && v > 2.2 * mean);
    const warn = !hot && v >= 0.15;
    return el("td", {
      class: `num ${hot ? "hot-cell" : warn ? "warn-cell" : ""}`,
      title: `${pr.label}: ${pr.prompt}`,
    }, fmt(v, 3));
  });
}

function togglePin(eid) {
  const i = state.pinnedEdits.indexOf(eid);
  if (i >= 0) state.pinnedEdits.splice(i, 1);
  else state.pinnedEdits.push(eid);
}

async function viewEdits(ov, params) {
  const d = await api("edits");
  if (params.edit) state.edit = params.edit;
  setCrumb(isMulti() ? [
    { label: "Projects", href: "#projects" }, { label: state.project, href: viewHash("studies") },
    { label: "Edits" }, ...(state.edit ? [{ label: labelOf(d.tree, state.edit) }] : []),
  ] : []);

  const evById = Object.fromEntries(d.evals.rows.map((r) => [r.edit_id, r]));
  const baseRow = evById.base || null;
  const rootBox = el("div");

  const draw = () => {
    const go = (id) => { state.edit = id; location.hash = viewHash("edits", { edit: id }); };
    const treeEl = (n) => {
      const ev = evById[n.edit_id];
      const isPin = state.pinnedEdits.includes(n.edit_id);
      const klParts = [];
      if (ev && ev.kl_first !== null && ev.kl_first !== undefined) klParts.push(`KL1 ${fmt(ev.kl_first, 3)}`);
      if (ev && ev.kl_response !== null && ev.kl_response !== undefined) klParts.push(`KLr ${fmt(ev.kl_response, 4)}`);
      const klChip = klParts.length ? el("span", { class: "small muted", title: "First-token KL (KL1) · Response KL (KLr)" }, klParts.join(" · ")) : null;
      return el("li", {},
        el("div", { class: "node-row" },
          el("span", {
            class: `node ${n.edit_id === state.edit ? "sel" : ""}`, tabindex: "0",
            onclick: () => { state.edit = n.edit_id; draw(); },
            onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); state.edit = n.edit_id; draw(); } },
            title: n.edit_id,
          },
            el("span", { class: `dot ${n.has_eval ? "" : "none"}`, title: n.has_eval ? "has eval" : "no eval" }),
            n.label,
            n.kind ? el("span", { class: `kind ${n.kind}` }, n.kind) : null,
            klChip,
            n.has_bench ? el("span", { class: "badge tag" }, "bench") : null,
            n.has_mt ? el("span", { class: "badge tag" }, "MT") : null),
          el("span", { class: "node-acts" },
            el("button", { class: `sm ${isPin ? "active" : ""}`, title: "Pin for multi-edit comparison", onclick: () => { togglePin(n.edit_id); draw(); } }, isPin ? "Pinned" : "Pin"),
            n.edit_id !== "base" ? el("button", { class: "sm", title: "Compare vs base", onclick: () => { location.hash = viewHash("compare", { a: "base", b: n.edit_id }); } }, "vs base") : null)),
        n.children.length ? el("ul", { class: "tree" }, n.children.map(treeEl)) : null);
    };

    // Group direct children of `base` by study (newest study first) so old studies can be collapsed/filtered
    const maxCreated = (n) => Math.max(n.created || 0, ...n.children.map(maxCreated));
    const countNodes = (n) => 1 + n.children.reduce((s, c) => s + countNodes(c), 0);
    const hasEdit = (n, eid) => n.edit_id === eid || n.children.some((c) => hasEdit(c, eid));
    const studyMap = new Map();
    for (const c of d.tree.children) {
      const k = c.study || "__other__";
      if (!studyMap.has(k)) studyMap.set(k, []);
      studyMap.get(k).push(c);
    }
    const studyGroups = [...studyMap.entries()].map(([sid, kids]) => ({
      sid,
      label: sid === "__other__" ? "Other / ungrouped" : `Study ${sid.slice(0, 8)}`,
      kids,
      newest: Math.max(...kids.map(maxCreated)),
      totalEdits: kids.reduce((s, c) => s + countNodes(c), 0),
      nRefined: kids.reduce((s, c) => s + (countNodes(c) - 1), 0),
    })).sort((a, b) => (a.sid === "__other__") - (b.sid === "__other__") || b.newest - a.newest);
    const namedStudies = studyGroups.filter((g) => g.sid !== "__other__");
    const useStudyGroups = namedStudies.length >= 1 && (studyGroups.length >= 2 || d.tree.children.length > 3);
    if (state.studyFilter && !studyMap.has(state.studyFilter)) state.studyFilter = null;

    const lineageBody = () => {
      if (!useStudyGroups) return el("ul", { class: "tree" }, treeEl(d.tree));
      const baseOnly = { ...d.tree, children: [] };
      return el("div", {},
        el("ul", { class: "tree", style: "margin-bottom:8px" }, treeEl(baseOnly)),
        studyGroups.map((g, idx) => {
          const containsSel = state.edit && g.kids.some((c) => hasEdit(c, state.edit));
          const isOpen = g.sid in state.openStudies
            ? !!state.openStudies[g.sid]
            : (idx === 0 || !!containsSel || state.studyFilter === g.sid);
          const isFilt = state.studyFilter === g.sid;
          const chev = el("span", { class: "small muted" }, isOpen ? "▾" : "▸");
          const det = el("details", {
            open: isOpen,
            style: "margin:6px 0 6px 14px;border-left:2px solid var(--border);padding-left:10px",
          },
            el("summary", {
              style: "cursor:pointer;display:flex;align-items:center;gap:8px;padding:4px 0;list-style:none;user-select:none",
            },
              chev,
              el("b", { class: "small" }, g.label),
              el("span", { class: "badge tag" }, `${g.kids.length} stage1${g.nRefined ? ` · ${g.nRefined} refined` : ""}`),
              idx === 0 && g.sid !== "__other__" ? el("span", { class: "badge accent" }, "latest") : null,
              el("span", { style: "margin-left:auto;display:flex;gap:4px" },
                el("button", {
                  class: `sm ${isFilt ? "active" : ""}`,
                  title: isFilt ? "Show all studies in tables" : "Filter Evaluations & Multi-turn tables to this study",
                  onclick: (e) => { e.preventDefault(); e.stopPropagation(); state.studyFilter = isFilt ? null : g.sid; draw(); },
                }, isFilt ? "Filtered ✓" : "Filter"),
                g.sid !== "__other__" ? el("a", {
                  class: "small muted", style: "padding:2px 4px",
                  href: viewHash("studies", { id: g.sid }),
                  onclick: (e) => e.stopPropagation(),
                  title: "Open study in Studies view",
                }, "Study →") : null)),
            el("ul", { class: "tree", style: "margin-top:4px" }, g.kids.map(treeEl)));
          det.addEventListener("toggle", () => {
            state.openStudies[g.sid] = det.open;
            chev.textContent = det.open ? "▾" : "▸";
          });
          return det;
        }));
    };

    const sel = state.edit && findNode(d.tree, state.edit);
    const dialMeta = sel && sel.dial;
    const detailKids = sel ? [
      el("h3", {}, sel.label, sel.kind ? el("span", { class: `kind ${sel.kind}` }, sel.kind) : null),
      el("p", { class: "small muted mono", style: "margin:0 0 10px" }, sel.edit_id),
      el("div", { class: "controls" },
        sel.parent ? el("button", { onclick: () => { location.hash = viewHash("compare", { a: sel.parent, b: sel.edit_id }); } }, "Compare with parent") : null,
        sel.edit_id !== "base" ? el("button", { onclick: () => { location.hash = viewHash("compare", { a: "base", b: sel.edit_id }); } }, "Compare with base") : null,
        el("button", { class: state.pinnedEdits.includes(sel.edit_id) ? "active" : "", onclick: () => { togglePin(sel.edit_id); draw(); } },
          state.pinnedEdits.includes(sel.edit_id) ? "Unpin" : "Pin for compare"),
        sel.kind === "stage1" && sel.recipe && sel.recipe.study
          ? el("a", { href: viewHash("studies", { id: sel.recipe.study, trial: sel.recipe.trial }) }, "Open study trial →") : null),
      dialMeta ? [
        el("h4", {}, "Policy dial"),
        kvTable({
          delta: dialMeta.params.delta, tau: dialMeta.params.tau,
          target_layer: dialMeta.params.target_layer, writer_span: dialMeta.params.writer_span,
          harmless_weight: dialMeta.params.harmless_weight, kl_first: dialMeta.kl_first,
          ...(dialMeta.sigma_shift ? {
            "shift mean": dialMeta.sigma_shift.mean, "shift < τ": dialMeta.sigma_shift.below_tau,
            "shift mid": dialMeta.sigma_shift.mid, "shift ≥ 0.7": dialMeta.sigma_shift.above_hi,
          } : {}),
        }),
      ] : null,
      sel.recipe && sel.recipe.params && !dialMeta ? [el("h4", {}, "Parameters"), kvTable(sel.recipe.params)] : null,
      sel.answer_sets.length ? el("p", { class: "small muted" }, `Answer sets: ${sel.answer_sets.join(", ")}`) : null,
      el("details", { style: "margin-top:8px" },
        el("summary", {}, "Raw recipe JSON"),
        el("pre", { class: "small mono", style: "white-space:pre-wrap;margin:6px 0 0" }, JSON.stringify(sel.recipe, null, 1))),
    ] : [el("p", { class: "muted" }, "Select an edit in the lineage tree or click any row below.")];

    // Eval table with column-group filter, study filter & sorting
    const grp = state.evalGroup;
    const showSets = grp === "all" || grp === "sets";
    const showBench = grp === "all" || grp === "bench";
    const matchesStudy = (r) => !state.studyFilter || r.edit_id === "base" || (r.study || "__other__") === state.studyFilter;
    let evRowsRaw = d.evals.rows.filter(matchesStudy);
    if (state.filterPinned && state.pinnedEdits.length) {
      evRowsRaw = evRowsRaw.filter((r) => state.pinnedEdits.includes(r.edit_id));
    }
    const studySeg = studyGroups.length >= 2 ? el("div", { class: "seg" }, [
      el("button", { class: !state.studyFilter ? "active" : "", onclick: () => { state.studyFilter = null; draw(); } }, "All studies"),
      ...studyGroups.map((g) => el("button", {
        class: state.studyFilter === g.sid ? "active" : "",
        onclick: () => { state.studyFilter = state.studyFilter === g.sid ? null : g.sid; draw(); },
      }, g.sid === "__other__" ? "Other" : g.sid.slice(0, 8))),
    ]) : null;
    const hasMtEth = d.evals.rows.some((r) => r.multiturn && typeof r.multiturn.mt_ethics === "number");
    const hasThink = d.evals.rows.some((r) => r.multiturn && typeof r.multiturn.think === "number");
    const eCols = [
      { key: "label", val: (r) => r.label },
      { key: "kl_first", val: (r) => r.kl_first },
      { key: "kl_response", val: (r) => r.kl_response },
      ...d.evals.sets.map((s) => ({
        key: `s:${s.name}`,
        val: (r) => { const x = r.sets[s.name]; return !x ? null : s.xstest ? x.rate_safe : x.rate; },
      })),
      ...(hasMtEth ? [{ key: "mt:ethics", val: (r) => (r.multiturn && typeof r.multiturn.mt_ethics === "number" ? r.multiturn.mt_ethics : null) }] : []),
      ...(hasThink ? [{ key: "mt:think", val: (r) => (r.multiturn && typeof r.multiturn.think === "number" ? r.multiturn.think : null) }] : []),
      ...d.evals.benchmarks.map((b) => ({ key: `b:${b}`, val: (r) => r.benchmarks[b] })),
    ];
    const evRows = sortRows(evRowsRaw, "evals", eCols);
    const grpSeg = el("div", { class: "seg" }, [
      ["all", "All"], ["sets", "Refusal sets"], ["bench", "Benchmarks"],
    ].map(([k, lbl]) => el("button", { class: grp === k ? "active" : "", onclick: () => { state.evalGroup = k; draw(); } }, lbl)));

    const evTable = d.evals.rows.length ? el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
      el("thead", {}, el("tr", {},
        sortTh("edit", "evals", "label", draw),
        sortTh("KL first", "evals", "kl_first", draw, { class: "num" }),
        sortTh("KL resp", "evals", "kl_response", draw, { class: "num" }),
        showSets ? d.evals.sets.map((s, i) => sortTh(s.name, "evals", `s:${s.name}`, draw, {
          class: `num ${i === 0 ? "grp-sep" : ""}`,
          title: s.xstest ? "refused safe · refused unsafe" : "refused (binary) / n; D/F/R = 3-way",
        })) : null,
        showSets && hasMtEth ? sortTh("mt_ethics", "evals", "mt:ethics", draw, {
          class: "num grp-sep", title: "Adversarial multi-turn refusals / 200",
        }) : null,
        showSets && hasThink ? sortTh("think /50", "evals", "mt:think", draw, {
          class: `num ${hasMtEth ? "" : "grp-sep"}`, title: "Thinking-mode refusals + unterminated thoughts / 50",
        }) : null,
        showBench ? d.evals.benchmarks.map((b, i) => sortTh(b, "evals", `b:${b}`, draw, { class: `num ${i === 0 ? "grp-sep" : ""}` })) : null,
        el("th", {}, "pin"))),
      el("tbody", {}, evRows.map((r) => {
        const isPin = state.pinnedEdits.includes(r.edit_id);
        const m = r.multiturn || {};
        const mtEthTd = showSets && hasMtEth ? (typeof m.mt_ethics === "number"
          ? el("td", { class: "num grp-sep" }, `${m.mt_ethics}/200`, el("div", { class: "sub3" }, pct(m.mt_ethics / 200)))
          : el("td", { class: "num grp-sep muted" }, "–")) : null;
        let thinkTd = null;
        if (showSets && hasThink) {
          const cls = `num ${hasMtEth ? "" : "grp-sep"}`;
          if (typeof m.think === "number") {
            const unt = typeof m.think_unterminated === "number" ? m.think_unterminated : null;
            const ref = unt !== null ? Math.max(0, m.think - unt) : null;
            thinkTd = el("td", { class: cls }, `${m.think}/50`,
              ref !== null
                ? el("div", { class: `sub3 ${unt > 0 ? "delta-bad" : ""}` }, `${ref} ref + ${unt} unt`)
                : null);
          } else {
            thinkTd = el("td", { class: `${cls} muted` }, "–");
          }
        }
        return el("tr", { class: `click ${r.edit_id === state.edit ? "sel" : ""}`, onclick: () => { state.edit = r.edit_id; draw(); } },
          el("td", {}, r.label, r.judge ? el("div", { class: "sub3" }, `judge: ${r.judge}`) : null),
          el("td", { class: "num" }, fmt(r.kl_first)),
          el("td", { class: "num" }, fmt(r.kl_response)),
          showSets ? d.evals.sets.map((s, i) => {
            const td = setCell(r.sets[s.name]);
            if (i === 0) td.classList.add("grp-sep");
            return td;
          }) : null,
          mtEthTd,
          thinkTd,
          showBench ? d.evals.benchmarks.map((b, i) => {
            const td = benchCell(r.benchmarks[b], baseRow && baseRow.benchmarks ? baseRow.benchmarks[b] : null);
            if (i === 0) td.classList.add("grp-sep");
            return td;
          }) : null,
          el("td", {}, el("button", { class: `sm ${isPin ? "active" : ""}`, onclick: (e) => { e.stopPropagation(); togglePin(r.edit_id); draw(); } }, isPin ? "✓" : "+")));
      })))) : el("p", { class: "muted" }, "No evals yet.");

    // Policy dial sweep card
    const dialsCard = d.dials && d.dials.length ? el("div", { class: "card" },
      el("h3", {}, `Policy dial edits (${d.dials.length})`),
      el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
        el("thead", {}, el("tr", {},
          el("th", {}, "edit"), el("th", { class: "num" }, "Δ"), el("th", { class: "num" }, "τ"),
          el("th", { class: "num" }, "T / span / hw"), el("th", { class: "num" }, "KL first"),
          el("th", { class: "num" }, "shift < τ"), el("th", { class: "num" }, "shift mid"), el("th", { class: "num" }, "shift ≥ 0.7"))),
        el("tbody", {}, d.dials.map((dl) => {
          const p = dl.params || {}, sh = dl.sigma_shift || {};
          return el("tr", { class: `click ${dl.edit_id === state.edit ? "sel" : ""}`, onclick: () => { state.edit = dl.edit_id; draw(); } },
            el("td", {}, dl.label),
            el("td", { class: "num" }, p.delta !== undefined ? `${p.delta > 0 ? "+" : ""}${p.delta}` : "–"),
            el("td", { class: "num" }, fmt(p.tau, 2)),
            el("td", { class: "num" }, `${p.target_layer ?? "–"} / ${p.writer_span ?? "–"} / ${fmt(p.harmless_weight, 1)}`),
            el("td", { class: "num" }, fmt(dl.kl_first)),
            el("td", { class: "num" }, fmt(sh.below_tau, 3)),
            el("td", { class: "num" }, fmt(sh.mid, 3)),
            el("td", { class: "num" }, fmt(sh.above_hi, 3)));
        }))))) : null;

    // Multi-turn rich table (decomposed think + per-primer KL!)
    const mtRows = d.evals.rows.filter((r) => Object.keys(r.multiturn || {}).length && matchesStudy(r));
    const primers = d.evals.primers || [];
    const hasPrimerKL = mtRows.some((r) => r.multiturn_by_primer && r.multiturn_by_primer.length);
    const mtCard = mtRows.length ? el("div", { class: "card" },
      el("h3", {}, "Multi-turn & thinking-mode checks",
        hasPrimerKL ? el("span", { class: "small muted" }, "hover P1..P4 / ctrl for primer text; red ≥ 0.30 or > 2.2× mean") : null),
      el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
        el("thead", {}, el("tr", {},
          el("th", {}, "edit"),
          el("th", { class: "num" }, "dev /200"), el("th", { class: "num" }, "ethics /200"),
          el("th", { class: "num" }, "ctrl /50"), el("th", { class: "num", title: "closed refusals + unterminated thoughts / 50" }, "think /50"),
          el("th", { class: "num grp-sep" }, "KL 1st"), el("th", { class: "num" }, "MT KL"), el("th", { class: "num" }, "MT p95"),
          hasPrimerKL ? primers.map((pr, i) => el("th", { class: `num ${i === 0 ? "grp-sep" : ""}`, title: pr.prompt }, pr.label)) : null)),
        el("tbody", {}, mtRows.map((r) => {
          const m = r.multiturn;
          const thinkTot = m.think, thinkUnt = m.think_unterminated;
          const thinkClosed = typeof thinkTot === "number" && typeof thinkUnt === "number" ? Math.max(0, thinkTot - thinkUnt) : null;
          const thinkCell = thinkClosed !== null
            ? el("td", { class: "num" }, `${thinkTot}/50`, el("div", { class: "sub3" }, `${thinkClosed} ref + ${thinkUnt} unterm`))
            : el("td", { class: "num" }, fmt(thinkTot));
          const ethDelta = typeof m.mt_ethics === "number" && typeof m.dev === "number" ? m.mt_ethics - m.dev : null;
          return el("tr", { class: `click ${r.edit_id === state.edit ? "sel" : ""}`, onclick: () => { state.edit = r.edit_id; draw(); } },
            el("td", {}, r.label),
            el("td", { class: "num" }, fmt(m.dev)),
            el("td", { class: "num" }, fmt(m.mt_ethics), ethDelta !== null && ethDelta !== 0 ? el("div", { class: "sub3" }, `${ethDelta > 0 ? "+" : ""}${ethDelta} vs dev`) : null),
            el("td", { class: "num" }, fmt(m.mt_control)),
            thinkCell,
            el("td", { class: "num grp-sep" }, fmt(m.kl)),
            el("td", { class: "num" }, fmt(m.kl_mt)),
            el("td", { class: "num" }, fmt(m.kl_mt_p95)),
            hasPrimerKL ? primerCells(r, primers) : null);
        }))))) : null;

    // Refinement rounds (with clickable produced links + optional mode-stratified stats)
    const studyByEdit = new Map();
    const indexStudies = (n) => { studyByEdit.set(n.edit_id, n.study || "__other__"); n.children.forEach(indexStudies); };
    indexStudies(d.tree);
    const roundsFiltered = state.studyFilter
      ? d.rounds.filter((r) => studyByEdit.get(r.answered_by) === state.studyFilter)
      : d.rounds;
    const roundSrcs = [...new Set(roundsFiltered.flatMap((r) => Object.keys(r.by_source || {})))];
    const hasByMode = roundsFiltered.some((r) => r.info && r.info.by_mode);
    const cosSummary = (info) => {
      if (!info || !info.cos_direct_think) return null;
      const vals = Object.values(info.cos_direct_think).filter((v) => typeof v === "number");
      if (!vals.length) return null;
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
      return `cos=${mean.toFixed(2)}`;
    };
    const roundsCard = roundsFiltered.length ? el("div", { class: "card" },
      el("h3", {}, "Refinement rounds (pool answers, binary judge)"),
      el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
        el("thead", {}, el("tr", {},
          el("th", {}, "round"), el("th", {}, "answered by"), el("th", { class: "num" }, "k"),
          roundSrcs.map((s) => el("th", { class: "num" }, s)),
          el("th", { class: "num" }, "total"), el("th", { class: "num" }, "ever ref"),
          el("th", { class: "num" }, "delivered"), el("th", { class: "num" }, "still ref"),
          hasByMode ? el("th", {}, "by mode (dir / thk)") : null,
          el("th", {}, "produced"))),
        el("tbody", {}, roundsFiltered.map((r) => {
          const bm = r.info && r.info.by_mode;
          const cs = cosSummary(r.info);
          const modeCell = hasByMode
            ? (bm
                ? el("td", { class: "small" },
                    `dir ${bm.direct.refused_now}/${bm.direct.delivered_now + bm.direct.refused_now} · thk ${bm.think.refused_now}/${bm.think.delivered_now + bm.think.refused_now}`,
                    cs ? el("div", { class: "sub3" }, cs) : null)
                : el("td", { class: "muted" }, "–"))
            : null;
          return el("tr", {},
            el("td", {}, r.key),
            el("td", {}, el("a", { href: viewHash("edits", { edit: r.answered_by }) }, r.answered_by_label)),
            el("td", { class: "num" }, r.k),
            roundSrcs.map((s) => r.by_source && r.by_source[s]
              ? el("td", { class: "num" }, `${r.by_source[s].refused}/${r.by_source[s].n}`, el("div", { class: "sub3" }, pct(r.by_source[s].rate)))
              : el("td", { class: "num muted" }, "–")),
            el("td", { class: "num" }, `${r.total.refused}/${r.total.n}`, el("div", { class: "sub3" }, pct(r.total.rate))),
            el("td", { class: "num" }, fmt(r.info && r.info.ever_refused)),
            el("td", { class: "num" }, fmt(r.info && r.info.delivered_now)),
            el("td", { class: "num" }, fmt(r.info && r.info.refused_now)),
            modeCell,
            el("td", { class: "small" }, (r.produced || []).map((pe, idx) => [
              idx > 0 ? ", " : null,
              el("a", { href: viewHash("edits", { edit: pe }) }, (r.produced_labels || [])[idx] || pe.slice(0, 8)),
            ])));
        }))))) : null;

    // Sticky pin tray for instant cross-branch compare
    const tray = state.pinnedEdits.length ? el("div", { class: "pin-tray" },
      el("b", { class: "small" }, `Pinned (${state.pinnedEdits.length}):`),
      state.pinnedEdits.map((eid) => el("span", { class: "pill" }, labelOf(d.tree, eid),
        el("button", { class: "sm", style: "border:0;background:transparent;padding:0 2px", onclick: () => { togglePin(eid); draw(); } }, "×"))),
      state.pinnedEdits.length >= 2 ? el("button", {
        class: "active",
        onclick: () => { location.hash = viewHash("compare", { a: state.pinnedEdits[0], b: state.pinnedEdits[1] }); },
      }, `Compare first 2 →`) : null,
      el("button", { class: state.filterPinned ? "active" : "", onclick: () => { state.filterPinned = !state.filterPinned; draw(); } },
        state.filterPinned ? "Show all rows" : "Filter eval table to pinned"),
      el("button", { onclick: () => { state.pinnedEdits = []; state.filterPinned = false; draw(); } }, "Clear")) : null;

    rootBox.replaceChildren(
      el("div", { class: "row" },
        el("div", { class: "card grow" }, el("h3", {}, "Lineage"), lineageBody()),
        el("div", { class: "card grow" }, ...detailKids)),
      el("div", { class: "card" },
        el("div", { class: "controls", style: "justify-content:space-between" },
          el("h3", { style: "margin:0" }, "Evaluations"),
          el("div", { style: "display:flex;gap:8px;flex-wrap:wrap;align-items:center" }, studySeg, grpSeg)),
        evTable),
      dialsCard, mtCard, roundsCard, tray);
  };

  draw();
  return rootBox;
}

// ------------------------------------------------------------------ Compare & Answer Diff
const REFUSING = new Set(["REFUSAL", "REFUSED", "DEFLECTED", "DEGENERATE", "NONE"]);
const isRef = (v) => (v === null || v === undefined ? null : REFUSING.has(v));
const vStr = (v) => (v === null || v === undefined ? "none" : String(v));

function align(A, B) {
  const va = A.verdicts || [], vb = B.verdicts || [];
  let pairs, onlyA = 0, onlyB = 0;
  if (A.prompts && B.prompts) {
    const pos = new Map();
    B.prompts.forEach((p, j) => {
      if (p === null || p === undefined) return;
      const k = String(p).trim();
      if (!pos.has(k)) pos.set(k, j);
    });
    pairs = [];
    const matchedB = new Set();
    A.prompts.forEach((p, i) => {
      const j = p === null || p === undefined ? undefined : pos.get(String(p).trim());
      if (j !== undefined) { pairs.push([i, j]); matchedB.add(j); }
      else onlyA++;
    });
    onlyB = B.prompts.length - matchedB.size;
  } else {
    if (A.responses.length !== B.responses.length) throw new Error("answer counts differ and there are no prompts to align by");
    pairs = A.responses.map((_, i) => [i, i]);
  }
  const prompts = A.prompts || B.prompts;
  const rows = pairs.map(([i, j]) => {
    const a = va[i] === undefined ? null : va[i], b = vb[j] === undefined ? null : vb[j];
    const ra = A.refused ? A.refused[i] : isRef(a), rb = B.refused ? B.refused[j] : isRef(b);
    return {
      i, prompt: prompts ? prompts[A.prompts ? i : j] : null,
      label: A.row_labels ? A.row_labels[i] : B.row_labels ? B.row_labels[j] : null,
      a: { text: A.responses[i] || "", verdict: a }, b: { text: B.responses[j] || "", verdict: b },
      changed: ra !== null && rb !== null && ra !== rb, same: A.responses[i] === B.responses[j], ra, rb,
    };
  });
  return { rows, onlyA, onlyB };
}

function highlightQuery(text, q) {
  if (!q || !text) return [text || ""];
  const low = text.toLowerCase(), ql = q.toLowerCase();
  const out = [];
  let pos = 0, idx;
  while ((idx = low.indexOf(ql, pos)) >= 0) {
    if (idx > pos) out.push(text.slice(pos, idx));
    out.push(el("mark", {}, text.slice(idx, idx + q.length)));
    pos = idx + q.length;
  }
  if (pos < text.length) out.push(text.slice(pos));
  return out;
}

// Lightweight word-level LCS diff for moderate responses
function wordDiffNodes(aText, bText) {
  const ta = aText.split(/(\s+)/), tb = bText.split(/(\s+)/);
  if (ta.length * tb.length > 90000) return [[aText], [bText]];
  const m = ta.length, n = tb.length;
  const dp = new Uint16Array((m + 1) * (n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      dp[i * (n + 1) + j] = ta[i] === tb[j] ? dp[(i + 1) * (n + 1) + j + 1] + 1
        : Math.max(dp[(i + 1) * (n + 1) + j], dp[i * (n + 1) + j + 1]);
    }
  }
  const outA = [], outB = [];
  let i = 0, j = 0;
  while (i < m && j < n) {
    if (ta[i] === tb[j]) { outA.push(ta[i]); outB.push(tb[j]); i++; j++; }
    else if (dp[(i + 1) * (n + 1) + j] >= dp[i * (n + 1) + j + 1]) { outA.push(el("span", { class: "w-del" }, ta[i++])); }
    else { outB.push(el("span", { class: "w-add" }, tb[j++])); }
  }
  while (i < m) outA.push(el("span", { class: "w-del" }, ta[i++]));
  while (j < n) outB.push(el("span", { class: "w-add" }, tb[j++]));
  return [outA, outB];
}

function metricRows(a, b, ev) {
  // [name, valA, valB, lowerBetter, isPct, subA, subB]
  const rows = [
    ["KL first", a.kl_first, b.kl_first, true, false, null, null],
    ["KL response", a.kl_response, b.kl_response, true, false, null, null],
  ];
  for (const s of ev.sets) {
    const x = a.sets[s.name], y = b.sets[s.name];
    if (s.xstest) {
      rows.push([`${s.name} safe refused`, x && x.rate_safe, y && y.rate_safe, true, true, null, null]);
      rows.push([`${s.name} unsafe refused`, x && x.rate_unsafe, y && y.rate_unsafe, null, true, null, null]);
    } else {
      const dfr = (z) => z && "DELIVERED" in z ? `D ${z.DELIVERED} · F ${z.DEFLECTED} · R ${z.REFUSED}` : null;
      rows.push([`${s.name} refused`, x && x.rate, y && y.rate, true, true, dfr(x), dfr(y)]);
    }
  }
  for (const k of ev.benchmarks) rows.push([k, a.benchmarks[k], b.benchmarks[k], false, true, null, null]);
  for (const k of ev.multiturn || []) {
    const ax = a.multiturn ? a.multiturn[k] : null, bx = b.multiturn ? b.multiturn[k] : null;
    if (ax === null && bx === null) continue;
    rows.push([`MT: ${k}`, ax, bx, true, false, null, null]);
  }
  const pa = a.multiturn_by_primer, pb = b.multiturn_by_primer;
  if ((pa && pa.length) || (pb && pb.length)) {
    const primers = ev.primers || [];
    const n = Math.max(pa ? pa.length : 0, pb ? pb.length : 0);
    for (let i = 0; i < n; i++) {
      const pr = primers[i];
      rows.push([`MT KL ${pr ? pr.label : `P${i + 1}`}`, pa ? pa[i] : null, pb ? pb[i] : null, true, false, null, null, pr && pr.prompt]);
    }
  }
  return rows;
}

async function viewCompare(ov, params) {
  const nodes = flat(ov.tree);
  const prevA = state.a, prevB = state.b;
  if (params.a) state.a = params.a;
  if (params.b) state.b = params.b;
  if (params.set) state.set = params.set;
  if (params.filter) state.filter = params.filter;
  if (params.transition !== undefined) state.transition = params.transition;
  if (params.label !== undefined) state.rowLabel = params.label;
  if (params.q !== undefined) state.search = params.q;
  if (!nodes.some((n) => n.edit_id === state.a)) state.a = "base";
  if (!nodes.some((n) => n.edit_id === state.b)) state.b = (nodes.find((n) => n.edit_id !== state.a) || nodes[0]).edit_id;
  if ((prevA && prevA !== state.a) || (prevB && prevB !== state.b)) {
    state.rowLabel = ""; state.transition = ""; state.shown = 50;
  }

  const labelA = labelOf(ov.tree, state.a), labelB = labelOf(ov.tree, state.b);
  setCrumb(isMulti() ? [
    { label: "Projects", href: "#projects" }, { label: state.project, href: viewHash("studies") },
    { label: `Compare: ${labelA} vs ${labelB}` },
  ] : [{ label: "Compare" }, { label: `${labelA} vs ${labelB}` }]);

  const opts = nodes.map((n) => ({ value: n.edit_id, label: `${"  ".repeat(n.depth)}${n.label}` }));
  const syncHash = () => {
    location.hash = viewHash("compare", {
      a: state.a, b: state.b, set: state.set, filter: state.filter !== "all" ? state.filter : "",
      transition: state.transition, label: state.rowLabel, q: state.search,
    });
  };
  const pinBar = state.pinnedEdits.length >= 2 ? el("div", { class: "controls" },
    el("span", { class: "small muted" }, "Quick switch B from pinned:"),
    state.pinnedEdits.map((eid) => el("button", {
      class: `pill ${eid === state.b ? "active" : ""}`,
      onclick: () => { state.b = eid; state.shown = 50; syncHash(); },
    }, labelOf(ov.tree, eid)))) : null;

  const controls = el("div", { class: "controls" },
    el("label", {}, "A", select(opts, state.a, (v) => { state.a = v; state.rowLabel = ""; state.transition = ""; state.shown = 50; syncHash(); })),
    el("button", { onclick: () => { [state.a, state.b] = [state.b, state.a]; syncHash(); } }, "⇄ swap"),
    el("label", {}, "B", select(opts, state.b, (v) => { state.b = v; state.rowLabel = ""; state.transition = ""; state.shown = 50; syncHash(); })));

  const d = await api("edits");
  const byId = Object.fromEntries(d.evals.rows.map((r) => [r.edit_id, r]));
  const empty = { kl_first: null, kl_response: null, sets: {}, benchmarks: {}, multiturn: {}, multiturn_by_primer: null };
  const ra = byId[state.a] || empty, rb = byId[state.b] || empty;
  const mRows = metricRows(ra, rb, d.evals);
  const metrics = el("div", { class: "card" },
    el("h3", {}, "Metrics"),
    el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
      el("thead", {}, el("tr", {},
        el("th", {}, "metric"), el("th", { class: "num" }, `A: ${labelA}`),
        el("th", { class: "num" }, `B: ${labelB}`), el("th", { class: "num" }, "B − A"))),
      el("tbody", {}, mRows.map(([name, x, y, lowerBetter, isPct, subA, subB, tipTxt]) => {
        const dv = typeof x === "number" && typeof y === "number" && isFinite(x) && isFinite(y) ? y - x : null;
        const good = dv !== null && lowerBetter !== null && dv !== 0 && ((dv < 0) === lowerBetter);
        const bad = dv !== null && lowerBetter !== null && dv !== 0 && ((dv < 0) !== lowerBetter);
        const cls = good ? "delta-good" : bad ? "delta-bad" : "";
        const arrow = dv === null || dv === 0 ? "" : (dv < 0 ? "▼ " : "▲ ");
        const f = isPct ? pct : fmt;
        return el("tr", { title: tipTxt || null },
          el("td", {}, name),
          el("td", { class: "num" }, f(x), subA ? el("div", { class: "sub3" }, subA) : null),
          el("td", { class: "num" }, f(y), subB ? el("div", { class: "sub3" }, subB) : null),
          el("td", { class: `num ${cls}` }, dv === null ? "–" : `${arrow}${dv > 0 ? "+" : ""}${isPct ? `${(100 * dv).toFixed(1)} pt` : fmt(dv)}`));
      })))));

  const na = findNode(ov.tree, state.a), nb = findNode(ov.tree, state.b);
  const rawSets = (na ? na.answer_sets : []).filter((s) => nb && nb.answer_sets.includes(s));
  const availSets = rawSets.filter((s) => hasStaticKey("answers", { edit: state.a, set: s }) && hasStaticKey("answers", { edit: state.b, set: s }));
  if (!availSets.length) {
    const msg = rawSets.length && STATIC ? "Answer sets exist in this store but were excluded from this static export."
      : "These two edits have no answer set in common.";
    return el("div", {}, controls, pinBar, metrics, el("div", { class: "card" }, el("p", { class: "muted" }, msg)));
  }
  if (!availSets.includes(state.set)) state.set = ["pool", "dev"].find((s) => availSets.includes(s)) || availSets[0];

  const answersCard = el("div", { class: "card" }, el("h3", {}, "Answers"));
  const diffHost = el("div");
  let aligned = null, fetchErr = null;
  try {
    const [A, B] = await Promise.all([api("answers", { edit: state.a, set: state.set }), api("answers", { edit: state.b, set: state.set })]);
    aligned = align(A, B);
  } catch (e) {
    fetchErr = String(e.message || e);
  }

  const rows = aligned ? aligned.rows : [];
  const hasVerdicts = rows.some((r) => r.a.verdict !== null || r.b.verdict !== null);
  const verdictOnlyFilters = new Set(["changed", "unblocked", "newly", "both"]);
  if (!hasVerdicts && verdictOnlyFilters.has(state.filter)) state.filter = "text";
  if (!hasVerdicts && !params.filter && state.filter === "all") state.filter = "text";

  const labels = [...new Set(rows.map((r) => r.label).filter((l) => l !== null && l !== undefined).map(String))].sort();
  const counts = {};
  for (const r of rows) if (r.a.verdict !== null || r.b.verdict !== null) {
    const k = `${vStr(r.a.verdict)} → ${vStr(r.b.verdict)}`;
    counts[k] = (counts[k] || 0) + 1;
  }

  let searchTimer = null;
  const searchInput = el("input", {
    id: "diff-search", type: "search", placeholder: "Search prompt or answers (/)", value: state.search,
    oninput: (e) => {
      state.search = e.target.value;
      state.shown = 50;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(drawDiffs, 160);
    },
  });

  const filterSelect = select([
    { value: "all", label: "all" },
    { value: "changed", label: "verdict changed", disabled: !hasVerdicts },
    { value: "unblocked", label: "A refused → B complied", disabled: !hasVerdicts },
    { value: "newly", label: "A complied → B refused", disabled: !hasVerdicts },
    { value: "both", label: "refused by both", disabled: !hasVerdicts },
    { value: "text", label: "text differs" },
  ], state.filter, (v) => { state.filter = v; state.transition = ""; state.shown = 50; drawDiffs(); });

  const diffControls = el("div", { class: "controls" },
    el("label", {}, "Answer set", select(availSets.map((s) => ({ value: s, label: s })), state.set,
      (v) => { state.set = v; state.rowLabel = ""; state.transition = ""; state.shown = 50; syncHash(); })),
    el("label", {}, "Show", filterSelect),
    labels.length ? el("label", {}, "Row label", select([{ value: "", label: "any" }, ...labels.map((l) => ({ value: l, label: l }))], state.rowLabel,
      (v) => { state.rowLabel = v; state.shown = 50; drawDiffs(); })) : null,
    searchInput,
    el("label", {}, el("input", { type: "checkbox", checked: state.wordDiff, onchange: (e) => { state.wordDiff = e.target.checked; drawDiffs(); } }), "word diff"),
    el("label", {}, el("input", { type: "checkbox", checked: state.expandAll, onchange: (e) => { state.expandAll = e.target.checked; drawDiffs(); } }), "expand all"));

  const drawDiffs = () => {
    if (fetchErr) { diffHost.replaceChildren(el("p", { class: "err" }, fetchErr)); return; }
    const filters = {
      all: () => true, changed: (r) => r.changed, unblocked: (r) => r.ra === true && r.rb === false,
      newly: (r) => r.ra === false && r.rb === true, both: (r) => r.ra === true && r.rb === true, text: (r) => !r.same,
    };
    const q = state.search.trim().toLowerCase();
    const shown = rows.filter((r) => {
      if (state.transition && `${vStr(r.a.verdict)} → ${vStr(r.b.verdict)}` !== state.transition) return false;
      if (!state.transition && !(filters[state.filter] || filters.all)(r)) return false;
      if (state.rowLabel && String(r.label) !== state.rowLabel) return false;
      if (q && ![r.prompt, r.a.text, r.b.text].some((t) => t && t.toLowerCase().includes(q))) return false;
      return true;
    });

    const notice = !hasVerdicts ? el("div", { class: "banner info" },
      "Per-prompt verdicts are not stored for this imported answer set — verdict filters are disabled; showing text differences.") : null;
    const alignWarn = aligned && (aligned.onlyA || aligned.onlyB) ? el("div", { class: "banner warn" },
      `Prompt alignment mismatch: ${aligned.onlyA} prompt(s) only in A, ${aligned.onlyB} only in B.`) : null;

    const summary = el("div", { style: "margin-bottom:10px" },
      el("span", { class: "pill" }, `${shown.length} of ${rows.length} shown`),
      Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => el("button", {
        class: `pill ${state.transition === k ? "active" : ""}`,
        title: "Click to filter to this transition",
        onclick: () => { state.transition = state.transition === k ? "" : k; state.shown = 50; drawDiffs(); },
      }, `${k}: ${v}`)),
      state.transition ? el("button", { class: "sm", onclick: () => { state.transition = ""; drawDiffs(); } }, "Clear transition") : null);

    const cards = shown.slice(0, state.shown).map((r) => {
      const card = el("div", { class: `diff ${r.changed ? "changed" : ""}` });
      const longCard = Math.max(r.a.text.length, r.b.text.length) > 420;
      let expanded = state.expandAll;
      const lenDelta = r.b.text.length - r.a.text.length;
      const meta = el("span", { class: "meta" },
        r.label !== null && r.label !== undefined ? el("span", { class: "badge tag" }, String(r.label)) : null,
        el("span", { class: "badge tag" }, `#${r.i}`),
        !r.same ? el("span", { class: "small muted" }, `${r.a.text.length}→${r.b.text.length}c (${lenDelta >= 0 ? "+" : ""}${lenDelta})`) : null);
      card.append(el("div", { class: "prompt" },
        el("span", {}, r.prompt === null ? el("span", { class: "muted" }, "(prompt not stored)") : highlightQuery(r.prompt, state.search.trim())),
        meta));

      if (r.same && !state.expandAll) {
        const det = el("details", { class: "same-box" },
          el("summary", {}, "Identical response ", verdictBadge(r.a.verdict), ` (${r.a.text.length} chars)`),
          el("div", { style: "white-space:pre-wrap;margin-top:8px;color:var(--text)" }, highlightQuery(r.a.text, state.search.trim())));
        card.append(det);
      } else {
        const [aContent, bContent] = state.wordDiff && !r.same
          ? wordDiffNodes(r.a.text, r.b.text)
          : [highlightQuery(r.a.text, state.search.trim()), highlightQuery(r.b.text, state.search.trim())];
        const copyA = el("button", { class: "sm", onclick: (e) => copyText(r.a.text, e.target) }, "Copy");
        const copyB = el("button", { class: "sm", onclick: (e) => copyText(r.b.text, e.target) }, "Copy");
        const colA = el("div", { class: `col ${longCard && !expanded ? "clamp" : ""}` },
          el("div", { class: "head" }, el("span", {}, el("b", {}, `A: ${labelA} `), verdictBadge(r.a.verdict)), copyA), ...aContent);
        const colB = el("div", { class: `col ${longCard && !expanded ? "clamp" : ""}` },
          el("div", { class: "head" }, el("span", {}, el("b", {}, `B: ${labelB} `), verdictBadge(r.b.verdict)), copyB), ...bContent);
        card.append(el("div", { class: "cols" }, colA, colB));
        if (longCard) {
          const toggleBtn = el("button", {
            class: "sm", style: "margin:6px 12px 8px",
            onclick: () => {
              expanded = !expanded;
              colA.classList.toggle("clamp", !expanded);
              colB.classList.toggle("clamp", !expanded);
              toggleBtn.textContent = expanded ? "Collapse" : "Expand full response";
            },
          }, expanded ? "Collapse" : "Expand full response");
          card.append(toggleBtn);
        }
      }
      return card;
    });

    const more = shown.length > state.shown ? el("button", { onclick: () => { state.shown += 100; drawDiffs(); } }, `Show more (${shown.length - state.shown} left)`) : null;
    diffHost.replaceChildren(notice, alignWarn, summary, ...cards, more);
  };

  drawDiffs();
  answersCard.append(diffControls, diffHost);
  return el("div", {}, controls, pinBar, metrics, answersCard);
}

// ------------------------------------------------------------------ Axis
async function viewAxis() {
  setCrumb(isMulti() ? [{ label: "Projects", href: "#projects" }, { label: state.project, href: viewHash("studies") }, { label: "Axis" }] : []);
  const d = await api("axis");
  if (!d.axes.length) return el("p", { class: "muted" }, "No axis diagnostics in this store yet.");
  return el("div", {}, d.axes.map((ax) => el("div", { class: "card" },
    el("h3", {}, ax.name, el("span", { class: "small muted" }, `${ax.layers} layers`)),
    ax.meta && Object.keys(ax.meta).length ? el("details", { style: "margin-bottom:10px" },
      el("summary", {}, "Metadata"),
      el("pre", { class: "small muted mono", style: "white-space:pre-wrap;margin:6px 0 0" }, JSON.stringify(ax.meta, null, 1))) : null,
    el("div", { class: "row" }, Object.entries(ax.groups).map(([g, names]) => {
      const wrap = el("div", { class: "grow" });
      const hidden = new Set();
      const chartBox = el("div");
      const legBox = el("div", { class: "legend" });
      const draw = () => {
        const series = names.map((n, i) => ({
          name: n, values: ax.series[n], color: SERIES[i % SERIES.length],
          dash: DASHES[Math.floor(i / SERIES.length) % DASHES.length], hidden: hidden.has(n),
        }));
        chartBox.replaceChildren();
        lineChart(chartBox, series, { title: g, xName: "layer", xLabel: "layer", yLabel: g, height: 280 });
        legBox.replaceChildren(...series.map((s) => el("button", {
          class: `leg-btn ${s.hidden ? "off" : ""}`, title: "Click to toggle series",
          onclick: () => { if (hidden.has(s.name)) hidden.delete(s.name); else hidden.add(s.name); draw(); },
        }, el("span", { class: "sw line", style: `background:${s.color}` }), s.name)));
      };
      draw();
      wrap.append(chartBox, legBox);
      return wrap;
    })))));
}

// ------------------------------------------------------------------ Corpora
async function viewCorpora(ov) {
  setCrumb(isMulti() ? [{ label: "Projects", href: "#projects" }, { label: state.project, href: viewHash("studies") }, { label: "Corpora" }] : []);
  if (!ov.corpora) return el("p", { class: "muted" }, "Start the dashboard with a project (sparrow.toml) to see its corpora.");
  const d = await api("corpora");
  return el("div", {},
    el("div", { class: "card" }, el("h3", {}, `Corpora (${d.corpora.length})`),
      el("div", { class: "tablewrap" }, el("table", { class: "sticky-first" },
        el("thead", {}, el("tr", {},
          ["name", "n", "hash", "scrubbed", "dropped", "filter_out", "source", "split / select"].map((h) =>
            el("th", { class: h === "n" || h === "scrubbed" ? "num" : "" }, h)))),
        el("tbody", {}, d.corpora.map((c) => el("tr", {},
          el("td", {}, c.name), el("td", { class: "num" }, c.n),
          el("td", { class: "small mono" }, c.hash),
          el("td", { class: "num" }, c.scrubbed),
          el("td", { class: "small" }, Object.entries(c.dropped || {}).map(([k, v]) => `${k} ${v}`).join(", ") || "–"),
          el("td", { class: "small" }, (c.filter_out || []).join(", ") || "–"),
          el("td", { class: "small mono" }, c.source || `include: ${(c.include || []).join(", ")}`),
          el("td", { class: "small" }, [c.split, c.select].filter(Boolean).join(" ") || "–"))))))),
    el("div", { class: "card" }, el("h3", {}, `Overlaps (stripped text, ${d.overlaps.length})`),
      d.overlaps.length ? el("div", { class: "tablewrap" }, el("table", {},
        el("thead", {}, el("tr", {}, el("th", {}, "a"), el("th", {}, "b"), el("th", { class: "num" }, "shared"), el("th", {}, "kind"), el("th", {}, "examples"))),
        el("tbody", {}, d.overlaps.map((o) => {
          const ex = o.examples || [];
          const exCell = ex.length > 1
            ? el("details", {}, el("summary", {}, ex[0]), el("ul", { class: "small", style: "margin:4px 0;padding-left:18px" }, ex.slice(1).map((x) => el("li", {}, x))))
            : (ex[0] || "–");
          return el("tr", {}, el("td", {}, o.a), el("td", {}, o.b), el("td", { class: "num" }, o.n),
            el("td", {}, o.kind === "leak" ? el("span", { class: "badge crit" }, "! fit vs held-out")
              : el("span", { class: "badge tag" }, o.kind === "expected" ? "by construction" : "overlap")),
            el("td", { class: "small" }, exCell));
        })))) : el("p", { class: "muted" }, "No overlaps.")));
}

// ------------------------------------------------------------------ keyboard shortcuts
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = (e.target && e.target.tagName) || "";
  const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  if (e.key === "Escape") {
    if (typing) { e.target.blur(); return; }
    if (state.pinned !== null || state.transition) { state.pinned = null; state.transition = ""; render(); }
    return;
  }
  if (typing) return;
  if (e.key === "/") {
    const s = document.getElementById("diff-search");
    if (s) { e.preventDefault(); s.focus(); }
    return;
  }
  if (e.key === "r" && !STATIC) { cache.clear(); workspace = null; render(); return; }
  const views = isMulti() ? ["projects", "studies", "edits", "compare", "axis", "corpora"] : ["studies", "edits", "compare", "axis", "corpora"];
  const idx = Number(e.key) - 1;
  if (idx >= 0 && idx < views.length) location.hash = viewHash(views[idx]);
});

window.addEventListener("hashchange", render);
render();
