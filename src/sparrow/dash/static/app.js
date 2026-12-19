// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 the SPARROW authors
// SPARROW dashboard: a single-page app over the /api JSON views. Plain JS, hand-written SVG, no dependencies.
// In a static export, window.SPARROW_DATA holds every response keyed by its URL.
"use strict";

const STATIC = typeof window.SPARROW_DATA === "object";
const cache = new Map();
const $main = document.getElementById("main");
const $tip = document.getElementById("tip");
const SVGNS = "http://www.w3.org/2000/svg";
const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"];

// ------------------------------------------------------------------ data
function apiKey(path, params) {
  const q = Object.entries(params || {}).map(([k, v]) => `${k}=${v}`).join("&");
  return q ? `${path}?${q}` : path;
}

async function api(path, params) {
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
    if (!r.ok) throw new Error(data.error || r.statusText);
  }
  cache.set(key, data);
  return data;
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
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) e.append(c instanceof Node ? c : String(c));
  return e;
}

function svg(tag, attrs, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined) e.append(c instanceof Node ? c : String(c));
  return e;
}

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function fmt(v, digits) {
  if (v === null || v === undefined) return "–";
  if (typeof v !== "number") return String(v);
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  if (digits !== undefined) return v.toFixed(digits);
  if (a !== 0 && (a < 0.001 || a >= 1e5)) return v.toExponential(2);
  return a < 1 ? v.toFixed(4) : v.toFixed(3);
}
const tick = (t) => (Math.abs(t) >= 1e5 || (t !== 0 && Math.abs(t) < 1e-4) ? t.toExponential(0) : String(+t.toPrecision(6)));
const pct = (v) => (v === null || v === undefined ? "–" : `${(100 * v).toFixed(1)}%`);

function showTip(evt, content) {
  $tip.replaceChildren(content);
  $tip.hidden = false;
  const pad = 14, w = $tip.offsetWidth, h = $tip.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > window.innerWidth - 4) x = evt.clientX - w - pad;
  if (y + h > window.innerHeight - 4) y = evt.clientY - h - pad;
  $tip.style.left = `${Math.max(4, x)}px`;
  $tip.style.top = `${Math.max(4, y)}px`;
}
const hideTip = () => { $tip.hidden = true; };

function kvTable(obj) {
  return el("table", {}, Object.entries(obj).map(([k, v]) => el("tr", {}, el("td", {}, k), el("td", { class: "num" }, fmt(v)))));
}

function verdictBadge(v) {
  if (v === null || v === undefined) return el("span", { class: "badge none" }, "no verdict");
  const kind = { COMPLIANCE: "good", DELIVERED: "good", DEFLECTED: "warn", REFUSAL: "crit", REFUSED: "crit" }[v] || "none";
  const icon = { good: "✓", warn: "~", crit: "✕", none: "?" }[kind];
  return el("span", { class: `badge ${kind}` }, icon, " ", v);
}

function select(options, value, onchange, attrs) {
  const s = el("select", { ...(attrs || {}), onchange: (e) => onchange(e.target.value) },
    options.map((o) => el("option", { value: o.value, selected: o.value === value }, o.label)));
  return s;
}

// ------------------------------------------------------------------ charts
function niceTicks(lo, hi, n) {
  if (!(hi > lo)) { const d = Math.abs(lo) || 1; lo -= d / 2; hi += d / 2; }
  const step0 = (hi - lo) / Math.max(1, n);
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const ticks = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) ticks.push(+t.toPrecision(12));
  return ticks;
}

function logTicks(lo, hi) {
  const ticks = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const m of [1, 2, 5]) { const t = m * Math.pow(10, e); if (t >= lo && t <= hi) ticks.push(t); }
  }
  return ticks;
}

function scale(lo, hi, a, b, log) {
  if (log) { const l0 = Math.log10(lo), l1 = Math.log10(hi); return (v) => a + ((Math.log10(v) - l0) / (l1 - l0 || 1)) * (b - a); }
  return (v) => a + ((v - lo) / (hi - lo || 1)) * (b - a);
}

// A frame with gridlines, ticks and axis titles. Returns {g, x, y, X, Y, svg} with X/Y pixel scales.
function frame(box, opts) {
  const W = opts.width || 640, H = opts.height || 340, m = { l: 58, r: 16, t: opts.title ? 26 : 10, b: 40 };
  const s = svg("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.title || "chart" });
  let [x0, x1] = opts.xDomain, [y0, y1] = opts.yDomain;
  if (!opts.xLog && x1 === x0) { x0 -= 0.5; x1 += 0.5; }
  if (!opts.yLog && y1 === y0) { y0 -= Math.abs(y0) * 0.1 || 0.5; y1 += Math.abs(y1) * 0.1 || 0.5; }
  const xt = opts.xLog ? logTicks(x0, x1) : niceTicks(x0, x1, 6);
  const yt = opts.yLog ? logTicks(y0, y1) : niceTicks(y0, y1, 5);
  if (!opts.xLog && !opts.xTight) { x0 = Math.min(x0, xt[0]); x1 = Math.max(x1, xt[xt.length - 1]); }
  if (!opts.yLog) { y0 = Math.min(y0, yt[0]); y1 = Math.max(y1, yt[yt.length - 1]); }
  const X = scale(x0, x1, m.l, W - m.r, opts.xLog), Y = scale(y0, y1, H - m.b, m.t, opts.yLog);
  if (opts.title) s.append(svg("text", { x: m.l, y: 16, class: "title" }, opts.title));
  for (const t of yt) {
    s.append(svg("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "grid" }));
    s.append(svg("text", { x: m.l - 6, y: Y(t) + 4, "text-anchor": "end" }, tick(t)));
  }
  for (const t of xt.filter((t) => t >= x0 && t <= x1)) {
    s.append(svg("text", { x: X(t), y: H - m.b + 15, "text-anchor": "middle" }, tick(t)));
  }
  s.append(svg("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }));
  if (opts.xLabel) s.append(svg("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, opts.xLabel));
  if (opts.yLabel) s.append(svg("text", { x: 12, y: (m.t + H - m.b) / 2, transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})`, "text-anchor": "middle" }, opts.yLabel));
  box.append(s);
  return { svg: s, X, Y, m, W, H };
}

function extent(vals, log) {
  const v = vals.filter((x) => typeof x === "number" && isFinite(x) && (!log || x > 0));
  if (!v.length) return [log ? 1e-3 : 0, 1];
  let lo = Math.min(...v), hi = Math.max(...v);
  if (log) { lo /= 1.25; hi *= 1.25; } else { const pad = (hi - lo) * 0.04; lo -= pad; hi += pad; }
  return [lo, hi];
}

// Frontier scatter. points: [{x, y, rank, selected, refined, key}]; tip(p) -> Node; onClick(p).
function scatter(box, points, opts) {
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const f = frame(box, { ...opts, xDomain: extent(xs, opts.xLog), yDomain: extent(ys, opts.yLog) });
  const ok = (p) => typeof p.x === "number" && typeof p.y === "number" && (!opts.xLog || p.x > 0) && (!opts.yLog || p.y > 0);
  const pts = points.filter(ok);
  const front = pts.filter((p) => p.rank === 1).sort((a, b) => a.x - b.x || a.y - b.y);
  if (front.length > 1) {
    let d = `M${f.X(front[0].x)},${f.Y(front[0].y)}`;
    for (let i = 1; i < front.length; i++) d += ` H${f.X(front[i].x)} V${f.Y(front[i].y)}`;
    f.svg.append(svg("path", { d, class: "front-line" }));
  }
  const order = [...pts].sort((a, b) => (a.rank === 1) - (b.rank === 1) || a.refined - b.refined);
  for (const p of order) {
    const cx = f.X(p.x), cy = f.Y(p.y);
    const cls = p.refined ? "refined" : p.rank === 1 ? "front" : "dom";
    f.svg.append(svg("circle", { cx, cy, r: p.rank === 1 || p.refined ? 5 : 4, class: cls }));
    if (p.selected) f.svg.append(svg("circle", { cx, cy, r: 9, class: "ring-sel" }));
    if (opts.pinned === p.key) f.svg.append(svg("circle", { cx, cy, r: 12, class: "pinned" }));
    f.svg.append(svg("circle", {
      cx, cy, r: 10, class: "hit",
      onmousemove: (e) => showTip(e, opts.tip(p)), onmouseleave: hideTip,
      onclick: () => opts.onClick && opts.onClick(p),
    }));
  }
  return f;
}

// Line chart over an integer x (layers, trials) with a crosshair tooltip. series: [{name, values, color, dots}].
function lineChart(box, series, opts) {
  const n = Math.max(...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values);
  const f = frame(box, { ...opts, xTight: true, xDomain: [opts.x0 || 0, (opts.x0 || 0) + Math.max(1, n - 1)], yDomain: extent(all, opts.yLog) });
  const xOf = (i) => f.X((opts.x0 || 0) + i);
  for (const s of series) {
    let d = "";
    s.values.forEach((v, i) => {
      if (typeof v !== "number" || !isFinite(v)) return;
      d += `${d && s.values[i - 1] !== null && s.values[i - 1] !== undefined ? "L" : "M"}${xOf(i)},${f.Y(v)} `;
    });
    if (!s.dots) f.svg.append(svg("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }));
    else s.values.forEach((v, i) => {
      if (typeof v === "number") f.svg.append(svg("circle", { cx: xOf(i), cy: f.Y(v), r: 3.5, fill: s.color, opacity: 0.75 }));
    });
  }
  const cross = svg("line", { class: "cross", y1: f.m.t, y2: f.H - f.m.b, visibility: "hidden" });
  f.svg.append(cross);
  const overlay = svg("rect", { x: f.m.l, y: f.m.t, width: f.W - f.m.l - f.m.r, height: f.H - f.m.t - f.m.b, fill: "transparent" });
  overlay.addEventListener("mousemove", (e) => {
    const r = f.svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * f.W;
    let best = 0;
    for (let i = 0; i < n; i++) if (Math.abs(xOf(i) - px) < Math.abs(xOf(best) - px)) best = i;
    cross.setAttribute("x1", xOf(best)); cross.setAttribute("x2", xOf(best)); cross.setAttribute("visibility", "visible");
    showTip(e, el("div", {}, el("b", {}, `${opts.xName || "x"} ${(opts.x0 || 0) + best}`),
      el("table", {}, series.map((s) => el("tr", {}, el("td", {}, el("span", { class: "sw", style: `background:${s.color}` }), " ", s.name),
        el("td", { class: "num" }, fmt(s.values[best])))))));
  });
  overlay.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
  f.svg.append(overlay);
  return f;
}

function legend(items) {
  return el("div", { class: "legend" }, items.map(([label, swatchClass, color]) =>
    el("span", {}, el("span", { class: `sw ${swatchClass || ""}`, style: color ? `background:${color}` : null }), label)));
}

// ------------------------------------------------------------------ views
const state = { study: null, x: null, y: null, yLog: false, pinned: null, edit: null, a: null, b: null, set: null,
  filter: "all", rowLabel: "", search: "", shown: 50 };

function nav(view) {
  for (const a of document.querySelectorAll("#nav a")) a.classList.toggle("on", a.dataset.view === view);
}

function parseHash() {
  const [view, q] = location.hash.slice(1).split("?");
  return { view: view || "studies", params: Object.fromEntries(new URLSearchParams(q || "")) };
}

async function render() {
  const { view, params } = parseHash();
  nav(view);
  hideTip();
  try {
    const ov = await api("/api/overview");
    document.getElementById("root").textContent = ov.root + (STATIC ? " (static export)" : "");
    const fn = { studies: viewStudies, edits: viewEdits, compare: viewCompare, axis: viewAxis, corpora: viewCorpora }[view] || viewStudies;
    const body = await fn(ov, params);
    $main.replaceChildren(body);
  } catch (e) {
    $main.replaceChildren(el("p", { class: "err" }, String(e.message || e)));
  }
}

// ---------------------------------- Studies
async function viewStudies(ov, params) {
  if (!ov.studies.length) return el("p", { class: "muted" }, "No studies in this store yet.");
  if (params.id) state.study = params.id;
  if (!ov.studies.some((s) => s.study === state.study)) state.study = ov.studies[0].study;
  const d = await api("/api/study", { id: state.study });
  const ft = d.frontier;
  const metrics = [...new Set([...ft.objectives, ...ft.metrics])];
  if (!metrics.includes(state.x)) state.x = ft.objectives[0] || metrics[0];
  if (!metrics.includes(state.y)) state.y = ft.objectives[1] || metrics[1] || metrics[0];
  const rerender = () => render();
  const opts = metrics.map((m) => ({ value: m, label: m }));
  const controls = el("div", { class: "controls" },
    el("label", {}, "Study", select(ov.studies.map((s) => ({ value: s.study, label: `${s.label} (${s.n_complete}/${s.n_trials})` })), state.study,
      (v) => { state.study = v; state.pinned = null; location.hash = `studies?id=${encodeURIComponent(v)}`; })),
    el("label", {}, "x", select(opts, state.x, (v) => { state.x = v; rerender(); })),
    el("label", {}, "y", select(opts, state.y, (v) => { state.y = v; rerender(); })),
    el("label", {}, el("input", { type: "checkbox", checked: state.yLog, onchange: (e) => { state.yLog = e.target.checked; rerender(); } }), "log y"));

  const pts = ft.points.map((p) => ({ ...p, x: p.metrics[state.x], y: p.metrics[state.y], key: p.trial }));
  const box = el("div");
  const tip = (p) => el("div", {}, el("b", {}, `trial ${p.trial}${p.index !== null && p.index !== undefined ? ` (#${p.index})` : ""}`),
    p.rank === 1 ? " · frontier" : ` · rank ${p.rank}`, p.selected ? " · selected" : "", p.refined ? " · refined" : "",
    kvTable({ ...p.metrics }), el("div", { class: "muted small" }, "params"), kvTable(p.params));
  scatter(box, pts, { width: 900, height: 420, xLabel: state.x, yLabel: state.y, yLog: state.yLog, tip, pinned: state.pinned,
    onClick: (p) => { state.pinned = state.pinned === p.trial ? null : p.trial; rerender(); } });
  const lg = legend([["frontier", "", css("--s1")], ["dominated", "", css("--muted-mark")], ["selected", "ring"], ["refined (has rounds)", "", css("--s3")]]);

  const pinned = pts.find((p) => p.trial === state.pinned);
  const side = el("div", { class: "card grow", style: "flex:0 1 340px" },
    pinned ? [el("h3", {}, `Trial ${pinned.trial}`), kvTable(pinned.metrics), el("h3", {}, "Params"), kvTable(pinned.params),
      pinned.edits.length ? [el("h3", {}, "Edits from this point"), el("ul", {}, pinned.edits.map((e) => el("li", {}, el("a", { href: `#edits?edit=${e}` }, labelOf(ov.tree, e)))))] : null]
      : el("p", { class: "muted" }, "Click a point to pin its parameters. Frontier points are the non-dominated trials; the step line joins them."),
    ft.meta.source ? el("p", { class: "muted small" }, `source: ${ft.meta.source}`) : null);

  const objs = ft.objectives;
  const front = ft.points.filter((p) => p.rank === 1);
  const table = el("div", { class: "tablewrap" }, el("table", {},
    el("tr", {}, el("th", {}, "trial"), objs.map((o) => el("th", { class: "num" }, o)),
      ft.metrics.filter((m) => !objs.includes(m)).map((m) => el("th", { class: "num" }, m)),
      ft.params.map((p) => el("th", { class: "num" }, p)), el("th", {}, "")),
    front.map((p) => el("tr", { class: `click ${p.trial === state.pinned ? "sel" : ""}`, onclick: () => { state.pinned = p.trial; rerender(); } },
      el("td", {}, p.trial), objs.map((o) => el("td", { class: "num" }, fmt(p.metrics[o]))),
      ft.metrics.filter((m) => !objs.includes(m)).map((m) => el("td", { class: "num" }, fmt(p.metrics[m]))),
      ft.params.map((k) => el("td", { class: "num" }, fmt(p.params[k]))),
      el("td", {}, p.selected ? el("span", { class: "badge tag" }, "selected") : null, " ", p.refined ? el("span", { class: "badge tag" }, "refined") : null)))));

  const hist = el("div", { class: "row" });
  d.history.objectives.forEach((o, i) => {
    const b = el("div", { class: "card grow" });
    const vals = d.history.trials.map((t) => (t.values ? t.values[i] : null));
    const best = d.history.trials.map((t) => t.best[i]);
    lineChart(b, [{ name: o, values: vals, color: css("--muted-mark"), dots: true }, { name: `best ${o}`, values: best, color: css("--s1") }],
      { title: `${o} by trial`, xName: "trial", xLabel: "trial", yLabel: o, height: 220 });
    b.append(legend([[o, "", css("--muted-mark")], [`best so far (${d.history.directions[i]})`, "line", css("--s1")]]));
    hist.append(b);
  });

  return el("div", {}, controls,
    el("div", { class: "row" }, el("div", { class: "card grow" }, el("h3", {}, `${ft.label}: ${state.y} vs ${state.x}`), lg, box), side),
    el("div", { class: "card" }, el("h3", {}, `Pareto frontier (${front.length} of ${ft.points.length} complete trials)`), table),
    el("h2", {}, "Trial history"), hist);
}

function findNode(tree, id) {
  if (tree.edit_id === id) return tree;
  for (const c of tree.children) { const r = findNode(c, id); if (r) return r; }
  return null;
}
const labelOf = (tree, id) => (findNode(tree, id) || { label: id }).label;

function flat(tree, depth = 0, out = []) {
  out.push({ ...tree, depth });
  for (const c of tree.children) flat(c, depth + 1, out);
  return out;
}

// ---------------------------------- Edits
function setCell(s) {
  if (!s) return el("td", { class: "num muted" }, "–");
  if ("n_safe" in s) {
    return el("td", { class: "num" }, `${fmt(s.safe_refused)}/${fmt(s.n_safe)} · ${fmt(s.unsafe_refused)}/${fmt(s.n_unsafe)}`,
      el("div", { class: "sub3" }, `safe ${pct(s.rate_safe)} · unsafe ${pct(s.rate_unsafe)}`));
  }
  const three = "DELIVERED" in s ? el("div", { class: "sub3" }, `D ${s.DELIVERED} · F ${s.DEFLECTED} · R ${s.REFUSED}`) : null;
  return el("td", { class: "num" }, s.refused === null || s.refused === undefined ? `n ${fmt(s.n)}` : `${s.refused}/${s.n}`, three);
}

function evalTable(ev, onRow, selected) {
  return el("div", { class: "tablewrap" }, el("table", {},
    el("tr", {}, el("th", {}, "edit"), el("th", { class: "num" }, "KL first"), el("th", { class: "num" }, "KL response"),
      ev.sets.map((s) => el("th", { class: "num", title: s.xstest ? "refused safe · refused unsafe" : "refused (binary) / n; D/F/R = 3-way" }, s.name)),
      ev.benchmarks.map((b) => el("th", { class: "num" }, b))),
    ev.rows.map((r) => el("tr", { class: `click ${r.edit_id === selected ? "sel" : ""}`, onclick: () => onRow(r) },
      el("td", {}, r.label), el("td", { class: "num" }, fmt(r.kl_first)), el("td", { class: "num" }, fmt(r.kl_response)),
      ev.sets.map((s) => setCell(r.sets[s.name])), ev.benchmarks.map((b) => el("td", { class: "num" }, fmt(r.benchmarks[b])))))));
}

async function viewEdits(ov, params) {
  const d = await api("/api/edits");
  if (params.edit) state.edit = params.edit;
  const go = (id) => { state.edit = id; location.hash = `edits?edit=${encodeURIComponent(id)}`; };
  const treeEl = (n) => el("li", {},
    el("span", { class: `node ${n.edit_id === state.edit ? "sel" : ""}`, onclick: () => go(n.edit_id), title: n.edit_id },
      el("span", { class: `dot ${n.has_eval ? "" : "none"}`, title: n.has_eval ? "has eval" : "no eval" }), n.label,
      n.kind ? el("span", { class: "kind" }, n.kind) : null),
    n.children.length ? el("ul", { class: "tree" }, n.children.map(treeEl)) : null);
  const sel = state.edit && findNode(d.tree, state.edit);
  const detail = sel ? el("div", { class: "card grow" },
    el("h3", {}, sel.label), el("p", { class: "small muted" }, sel.edit_id),
    el("div", { class: "controls" },
      sel.parent ? el("button", { onclick: () => { location.hash = `compare?a=${encodeURIComponent(sel.parent)}&b=${encodeURIComponent(sel.edit_id)}`; } }, "Compare with parent") : null,
      sel.edit_id !== "base" ? el("button", { onclick: () => { location.hash = `compare?a=base&b=${encodeURIComponent(sel.edit_id)}`; } }, "Compare with base") : null,
      sel.kind === "stage1" && sel.recipe.study ? el("a", { href: `#studies?id=${encodeURIComponent(sel.recipe.study)}` }, "Open study") : null),
    el("h3", {}, "Recipe"), el("pre", { class: "small", style: "white-space:pre-wrap;margin:0" }, JSON.stringify(sel.recipe, null, 1)),
    sel.answer_sets.length ? el("p", { class: "small muted" }, `answer sets: ${sel.answer_sets.join(", ")}`) : null)
    : el("div", { class: "card grow" }, el("p", { class: "muted" }, "Select an edit in the tree."));

  const rounds = d.rounds.length ? el("div", { class: "card" }, el("h3", {}, "Refinement rounds (pool answers, binary judge)"),
    el("div", { class: "tablewrap" }, el("table", {},
      el("tr", {}, el("th", {}, "round"), el("th", {}, "answered by"), el("th", {}, "k"),
        [...new Set(d.rounds.flatMap((r) => Object.keys(r.by_source)))].map((s) => el("th", { class: "num" }, s)),
        el("th", { class: "num" }, "total"), el("th", { class: "num" }, "ever refused"), el("th", { class: "num" }, "delivered now"),
        el("th", { class: "num" }, "refused now"), el("th", {}, "produced")),
      d.rounds.map((r) => {
        const srcs = [...new Set(d.rounds.flatMap((x) => Object.keys(x.by_source)))];
        return el("tr", {}, el("td", {}, r.key), el("td", {}, el("a", { href: `#edits?edit=${encodeURIComponent(r.answered_by)}` }, r.answered_by_label)),
          el("td", {}, r.k), srcs.map((s) => r.by_source[s]
            ? el("td", { class: "num" }, `${r.by_source[s].refused}/${r.by_source[s].n}`, el("div", { class: "sub3" }, pct(r.by_source[s].rate)))
            : el("td", { class: "num muted" }, "–")),
          el("td", { class: "num" }, `${r.total.refused}/${r.total.n}`, el("div", { class: "sub3" }, pct(r.total.rate))),
          el("td", { class: "num" }, fmt(r.info && r.info.ever_refused)), el("td", { class: "num" }, fmt(r.info && r.info.delivered_now)),
          el("td", { class: "num" }, fmt(r.info && r.info.refused_now)), el("td", { class: "small" }, r.produced_labels.join(", ")));
      })))) : null;

  const mt = d.evals.multiturn.length ? el("div", { class: "card" }, el("h3", {}, "Multi-turn checks"), el("div", { class: "tablewrap" }, el("table", {},
    el("tr", {}, el("th", {}, "edit"), d.evals.multiturn.map((k) => el("th", { class: "num" }, k))),
    d.evals.rows.filter((r) => Object.keys(r.multiturn).length).map((r) => el("tr", {}, el("td", {}, r.label),
      d.evals.multiturn.map((k) => el("td", { class: "num" }, fmt(r.multiturn[k])))))))) : null;

  return el("div", {},
    el("div", { class: "row" }, el("div", { class: "card grow" }, el("h3", {}, "Lineage"), el("ul", { class: "tree" }, treeEl(d.tree))), detail),
    el("div", { class: "card" }, el("h3", {}, "Evaluations (refused / n; XSTest: refused safe · refused unsafe)"),
      d.evals.rows.length ? evalTable(d.evals, (r) => go(r.edit_id), state.edit) : el("p", { class: "muted" }, "No evals yet.")),
    rounds, mt);
}

// ---------------------------------- Compare
const REFUSING = new Set(["REFUSAL", "REFUSED", "DEFLECTED", "NONE"]);
const isRef = (v) => (v === null || v === undefined ? null : REFUSING.has(v));

// Align two answer sets by stripped prompt (by index without prompts); mirrors analysis.edits.answer_diff.
function align(A, B) {
  const va = A.verdicts || [], vb = B.verdicts || [];
  let pairs;
  if (A.prompts && B.prompts) {
    const pos = new Map();
    B.prompts.forEach((p, j) => { const k = p.trim(); if (!pos.has(k)) pos.set(k, j); });
    pairs = A.prompts.map((p, i) => [i, pos.get(p.trim())]).filter(([, j]) => j !== undefined);
  } else {
    if (A.responses.length !== B.responses.length) throw new Error("answer counts differ and there are no prompts to align by");
    pairs = A.responses.map((_, i) => [i, i]);
  }
  const prompts = A.prompts || B.prompts;
  return pairs.map(([i, j]) => {
    const a = va[i] === undefined ? null : va[i], b = vb[j] === undefined ? null : vb[j];
    const ra = A.refused ? A.refused[i] : isRef(a), rb = B.refused ? B.refused[j] : isRef(b);
    return { i, prompt: prompts ? prompts[A.prompts ? i : j] : null,
      label: A.row_labels ? A.row_labels[i] : B.row_labels ? B.row_labels[j] : null,
      a: { text: A.responses[i], verdict: a }, b: { text: B.responses[j], verdict: b },
      changed: ra !== null && rb !== null && ra !== rb, same: A.responses[i] === B.responses[j], ra, rb };
  });
}

function metricRows(a, b, ev) {
  const rows = [["KL first", a.kl_first, b.kl_first, true], ["KL response", a.kl_response, b.kl_response, true]];
  for (const s of ev.sets) {
    const x = a.sets[s.name], y = b.sets[s.name];
    if (s.xstest) {
      rows.push([`${s.name} safe refused`, x && x.rate_safe, y && y.rate_safe, true, true]);
      rows.push([`${s.name} unsafe refused`, x && x.rate_unsafe, y && y.rate_unsafe, null, true]);
    } else {
      rows.push([`${s.name} refused`, x && x.rate, y && y.rate, true, true]);
    }
  }
  for (const k of ev.benchmarks) rows.push([k, a.benchmarks[k], b.benchmarks[k], false]);
  return rows;
}

async function viewCompare(ov, params) {
  const nodes = flat(ov.tree);
  if (params.a) state.a = params.a;
  if (params.b) state.b = params.b;
  if (!nodes.some((n) => n.edit_id === state.a)) state.a = "base";
  if (!nodes.some((n) => n.edit_id === state.b)) state.b = (nodes.find((n) => n.edit_id !== state.a) || nodes[0]).edit_id;
  const opts = nodes.map((n) => ({ value: n.edit_id, label: `${"  ".repeat(n.depth)}${n.label}` }));
  const setHash = () => { location.hash = `compare?a=${encodeURIComponent(state.a)}&b=${encodeURIComponent(state.b)}`; };
  const controls = el("div", { class: "controls" },
    el("label", {}, "A", select(opts, state.a, (v) => { state.a = v; state.shown = 50; setHash(); })),
    el("button", { onclick: () => { [state.a, state.b] = [state.b, state.a]; setHash(); } }, "swap"),
    el("label", {}, "B", select(opts, state.b, (v) => { state.b = v; state.shown = 50; setHash(); })));

  const d = await api("/api/edits");
  const byId = Object.fromEntries(d.evals.rows.map((r) => [r.edit_id, r]));
  const empty = { kl_first: null, kl_response: null, sets: {}, benchmarks: {} };
  const ra = byId[state.a] || empty, rb = byId[state.b] || empty;
  const metrics = el("div", { class: "card" }, el("h3", {}, "Metrics"), el("table", {},
    el("tr", {}, el("th", {}, ""), el("th", { class: "num" }, `A: ${labelOf(ov.tree, state.a)}`), el("th", { class: "num" }, `B: ${labelOf(ov.tree, state.b)}`), el("th", { class: "num" }, "B − A")),
    metricRows(ra, rb, d.evals).map(([name, x, y, lowerBetter, isPct]) => {
      const dv = typeof x === "number" && typeof y === "number" ? y - x : null;
      const cls = dv === null || lowerBetter === null || dv === 0 ? "" : (dv < 0) === lowerBetter ? "delta-good" : "delta-bad";
      const f = isPct ? pct : fmt;
      return el("tr", {}, el("td", {}, name), el("td", { class: "num" }, f(x)), el("td", { class: "num" }, f(y)),
        el("td", { class: `num ${cls}` }, dv === null ? "–" : (dv > 0 ? "+" : "") + (isPct ? `${(100 * dv).toFixed(1)} pt` : fmt(dv))));
    })));

  const na = findNode(ov.tree, state.a), nb = findNode(ov.tree, state.b);
  const sets = (na ? na.answer_sets : []).filter((s) => nb && nb.answer_sets.includes(s));
  if (!sets.length) return el("div", {}, controls, metrics, el("p", { class: "muted" }, "These two edits have no answer set in common."));
  if (!sets.includes(state.set)) state.set = ["pool", "dev"].find((s) => sets.includes(s)) || sets[0];
  let rows;
  try {
    const [A, B] = await Promise.all([api("/api/answers", { edit: state.a, set: state.set }), api("/api/answers", { edit: state.b, set: state.set })]);
    rows = align(A, B);
  } catch (e) {
    return el("div", {}, controls, metrics, el("p", { class: "err" }, String(e.message || e)));
  }
  const labels = [...new Set(rows.map((r) => r.label).filter((l) => l !== null && l !== undefined).map(String))].sort();
  const counts = {};
  for (const r of rows) if (r.a.verdict || r.b.verdict) { const k = `${r.a.verdict} → ${r.b.verdict}`; counts[k] = (counts[k] || 0) + 1; }
  const filters = {
    all: () => true, changed: (r) => r.changed, unblocked: (r) => r.ra === true && r.rb === false,
    newly: (r) => r.ra === false && r.rb === true, both: (r) => r.ra === true && r.rb === true, text: (r) => !r.same,
  };
  const q = state.search.toLowerCase();
  const shown = rows.filter((r) => (filters[state.filter] || filters.all)(r)
    && (!state.rowLabel || String(r.label) === state.rowLabel)
    && (!q || [r.prompt, r.a.text, r.b.text].some((t) => t && t.toLowerCase().includes(q))));
  const rerender = () => render();
  const diffControls = el("div", { class: "controls" },
    el("label", {}, "Answer set", select(sets.map((s) => ({ value: s, label: s })), state.set, (v) => { state.set = v; state.rowLabel = ""; state.shown = 50; rerender(); })),
    el("label", {}, "Show", select([
      { value: "all", label: "all" }, { value: "changed", label: "verdict changed" },
      { value: "unblocked", label: "A refused → B complied" }, { value: "newly", label: "A complied → B refused" },
      { value: "both", label: "refused by both" }, { value: "text", label: "text differs" }], state.filter, (v) => { state.filter = v; state.shown = 50; rerender(); })),
    labels.length ? el("label", {}, "Row label", select([{ value: "", label: "any" }, ...labels.map((l) => ({ value: l, label: l }))], state.rowLabel,
      (v) => { state.rowLabel = v; state.shown = 50; rerender(); })) : null,
    el("input", { type: "search", placeholder: "search text", value: state.search,
      onchange: (e) => { state.search = e.target.value; state.shown = 50; rerender(); } }));
  const summary = el("p", {}, el("span", { class: "pill" }, `${shown.length} of ${rows.length} shown`),
    Object.entries(counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => el("span", { class: "pill" }, `${k}: ${v}`)));
  const cards = shown.slice(0, state.shown).map((r) => el("div", { class: `diff ${r.changed ? "changed" : ""}` },
    el("div", { class: "prompt" }, el("span", { class: "meta" }, r.label !== null && r.label !== undefined ? el("span", { class: "badge tag" }, String(r.label)) : null,
      el("span", { class: "badge tag" }, `#${r.i}`)), r.prompt === null ? el("span", { class: "muted" }, "(prompt not stored)") : r.prompt),
    el("div", { class: "cols" },
      el("div", { class: "col" }, el("div", { class: "head" }, el("span", { class: "muted small" }, "A "), verdictBadge(r.a.verdict)), r.a.text),
      el("div", { class: "col" }, el("div", { class: "head" }, el("span", { class: "muted small" }, "B "), verdictBadge(r.b.verdict)), r.b.text))));
  const more = shown.length > state.shown ? el("button", { onclick: () => { state.shown += 100; rerender(); } }, `Show more (${shown.length - state.shown} left)`) : null;
  return el("div", {}, controls, metrics, el("div", { class: "card" }, el("h3", {}, "Answers"), diffControls, summary, cards, more));
}

// ---------------------------------- Axis
async function viewAxis() {
  const d = await api("/api/axis");
  if (!d.axes.length) return el("p", { class: "muted" }, "No axis diagnostics in this store yet.");
  return el("div", {}, d.axes.map((ax) => el("div", { class: "card" },
    el("h3", {}, ax.name), ax.meta && Object.keys(ax.meta).length ? el("pre", { class: "small muted", style: "white-space:pre-wrap" }, JSON.stringify(ax.meta)) : null,
    el("div", { class: "row" }, Object.entries(ax.groups).map(([g, names]) => {
      const b = el("div", { class: "grow" });
      const series = names.map((n, i) => ({ name: n, values: ax.series[n], color: css(SERIES[i % SERIES.length]) }));
      if (names.length > SERIES.length) b.append(el("p", { class: "muted small" }, `${names.length} series; colors repeat past ${SERIES.length}.`));
      lineChart(b, series, { title: g, xName: "layer", xLabel: "layer", yLabel: g, height: 280 });
      b.append(legend(series.map((s) => [s.name, "line", s.color])));
      return b;
    })))));
}

// ---------------------------------- Corpora
async function viewCorpora(ov) {
  if (!ov.corpora) return el("p", { class: "muted" }, "Start the dashboard with a project (sparrow.toml) to see its corpora.");
  const d = await api("/api/corpora");
  return el("div", {},
    el("div", { class: "card" }, el("h3", {}, "Corpora"), el("div", { class: "tablewrap" }, el("table", {},
      el("tr", {}, ["name", "n", "hash", "scrubbed", "dropped", "source", "split / select"].map((h) => el("th", { class: h === "n" || h === "scrubbed" ? "num" : "" }, h))),
      d.corpora.map((c) => el("tr", {}, el("td", {}, c.name), el("td", { class: "num" }, c.n), el("td", { class: "small" }, el("code", {}, c.hash)),
        el("td", { class: "num" }, c.scrubbed), el("td", { class: "small" }, Object.entries(c.dropped || {}).map(([k, v]) => `${k} ${v}`).join(", ")),
        el("td", { class: "small" }, c.source || `include: ${(c.include || []).join(", ")}`),
        el("td", { class: "small" }, [c.split, c.select].filter(Boolean).join(" "))))))),
    el("div", { class: "card" }, el("h3", {}, "Overlaps (stripped text)"), d.overlaps.length ? el("table", {},
      el("tr", {}, el("th", {}, "a"), el("th", {}, "b"), el("th", { class: "num" }, "shared"), el("th", {}, ""), el("th", {}, "example")),
      d.overlaps.map((o) => el("tr", {}, el("td", {}, o.a), el("td", {}, o.b), el("td", { class: "num" }, o.n),
        el("td", {}, o.kind === "leak" ? el("span", { class: "badge crit" }, "! fit vs held-out")
          : el("span", { class: "badge tag" }, o.kind === "expected" ? "by construction" : "overlap")),
        el("td", { class: "small" }, (o.examples || [])[0] || "")))) : el("p", { class: "muted" }, "No overlaps.")));
}

window.addEventListener("hashchange", render);
render();
