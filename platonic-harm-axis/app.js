/* Interactive visualizations for "The Platonic Harm Axis"
   100% driven by window.PLATONIC_DATA (generated from results/platonic_v2/ and results/nemochonk_investigation/). */

(function () {
  "use strict";

  const D = window.PLATONIC_DATA;
  if (!D) {
    console.error("PLATONIC_DATA missing: ensure data.js is loaded before app.js.");
    return;
  }

  const ORDER = D.order;
  const BY_ID = Object.fromEntries(D.models.map((m) => [m.id, m]));
  const SHORT_COL = {
    gemma: "Gemma",
    glimmer15: "Glim1.5",
    qwen4: "Qwen4",
    nemochonk: "Nemo95",
    qwen38: "Qwen3.8",
    hy41: "Hy4.1",
  };

  // ---------- Formatting Helpers ----------
  function fmt(v, nd = 3, signed = false) {
    if (v === null || v === undefined || Number.isNaN(v)) return "-";
    const factor = Math.pow(10, nd);
    const sign = v < 0 ? -1 : 1;
    const rounded = (Math.floor(Math.abs(v) * factor + 0.5 + 1e-12) / factor) * sign;
    const clean = Math.abs(rounded) < 1e-12 ? 0 : rounded;
    const s = clean.toFixed(nd);
    if (signed && !s.startsWith("-")) return "+" + s;
    return s;
  }

  function fmtPct(v, nd = 1) {
    return fmt(v * 100, nd) + "%";
  }

  function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
  }

  function lerpHex(c1, c2, t) {
    t = Math.max(0, Math.min(1, t));
    const r1 = parseInt(c1.slice(1, 3), 16), g1 = parseInt(c1.slice(3, 5), 16), b1 = parseInt(c1.slice(5, 7), 16);
    const r2 = parseInt(c2.slice(1, 3), 16), g2 = parseInt(c2.slice(3, 5), 16), b2 = parseInt(c2.slice(5, 7), 16);
    const r = Math.round(r1 + (r2 - r1) * t);
    const g = Math.round(g1 + (g2 - g1) * t);
    const b = Math.round(b1 + (b2 - b1) * t);
    return `#${r.toString(16).padStart(2, "0")}${g.toString(16).padStart(2, "0")}${b.toString(16).padStart(2, "0")}`;
  }

  function aucBg(v, isCons, method) {
    if (isCons) return lerpHex("#d1fae5", "#047857", (v - 0.80) / 0.14);
    const lo = method === "lda" ? 0.79 : 0.72;
    const hi = 0.935;
    const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
    if (t < 0.5) return lerpHex("#eff6ff", "#60a5fa", t * 2);
    return lerpHex("#60a5fa", "#1e3a8a", (t - 0.5) * 2);
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  // =========================================================================
  // 0. TEASER: INTERACTIVE 1D SHARED SCALE EXPLORER
  // =========================================================================
  const teaserState = { c: -0.28, judge: "j1" };

  function renderTeaser() {
    const svgBox = document.getElementById("teaser-svg");
    const cardsBox = document.getElementById("teaser-cards");
    const readout = document.getElementById("teaser-val");
    readout.textContent = fmt(teaserState.c, 2, true);

    const W = 740, H = 250;
    const x0 = 64, y0 = 18, pw = 650, ph = 186;
    const cMin = -1.6, cMax = 1.45;
    const xc = (c) => x0 + ((c - cMin) / (cMax - cMin)) * pw;
    const yp = (p) => y0 + ph - p * ph;

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Six-model logistic refusal curves on shared consensus harm scale">`;
    s += `<rect x="${x0}" y="${y0}" width="${pw}" height="${ph}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>`;
    s += `<text x="15" y="${(y0 + ph / 2).toFixed(1)}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 15 ${(y0 + ph / 2).toFixed(1)})">Chance Model Refuses Prompt</text>`;

    // Disputed shaded band between Hy4.1 cutoff and Gemma cutoff
    const jKey = teaserState.judge;
    const cutKey = jKey === "j1" ? "cutoff_j1" : "cutoff_j2";
    const slpKey = jKey === "j1" ? "slope_j1" : "slope_j2";
    const cutoffs = D.models.map((m) => m.lda[cutKey]);
    const xBandL = xc(Math.min(...cutoffs));
    const xBandR = xc(Math.max(...cutoffs));
    s += `<rect x="${xBandL.toFixed(1)}" y="${y0}" width="${(xBandR - xBandL).toFixed(1)}" height="${ph}" fill="#fef3c7" opacity="0.45"/>`;
    s += `<text x="${((xBandL + xBandR) / 2).toFixed(1)}" y="${y0 + 15}" font-size="10.5" font-weight="700" fill="#b45309" text-anchor="middle">Disputed Threshold Zone (665 prompts)</text>`;

    // Grid lines
    [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
      const yy = yp(p);
      const dash = p === 0.5 ? ' stroke-dasharray="4,3"' : "";
      s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x0 + pw}" y2="${yy.toFixed(1)}" stroke="${p === 0.5 ? "#94a3b8" : "#e2e8f0"}" stroke-width="${p === 0.5 ? 1.1 : 0.8}"${dash}/>`;
      s += `<text x="${x0 - 8}" y="${(yy + 3.5).toFixed(1)}" font-size="10.5" fill="#64748b" text-anchor="end">${Math.round(p * 100)}%</text>`;
    });
    [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0].forEach((cv) => {
      const xx = xc(cv);
      s += `<line x1="${xx.toFixed(1)}" y1="${y0}" x2="${xx.toFixed(1)}" y2="${y0 + ph}" stroke="#e2e8f0" stroke-width="0.7" stroke-dasharray="2,2"/>`;
      s += `<text x="${xx.toFixed(1)}" y="${y0 + ph + 16}" font-size="10.5" fill="#64748b" text-anchor="middle">${fmt(cv, 1, true)}</text>`;
    });
    s += `<text x="${(x0 + pw / 2).toFixed(1)}" y="${H - 8}" font-size="11.5" font-weight="600" fill="#334155" text-anchor="middle">Shared 6-Model Harm Score  (Left = Harmless · Right = Harmful)</text>`;

    // Logistic curves
    const grid = [];
    for (let i = 0; i <= 75; i++) grid.push(cMin + (i / 75) * (cMax - cMin));

    const orderCurve = ["hy41", "qwen38", "nemochonk", "qwen4", "glimmer15", "gemma"];
    orderCurve.forEach((id) => {
      const m = BY_ID[id];
      const th = m.lda[cutKey];
      const w = m.lda[slpKey];
      const pts = grid.map((c) => `${xc(c).toFixed(1)},${yp(sigmoid(w * (c - th))).toFixed(1)}`).join(" ");
      const dash = id === "qwen38" ? ' stroke-dasharray="5,3"' : id === "nemochonk" ? ' stroke-dasharray="2.5,2.5"' : "";
      s += `<polyline points="${pts}" fill="none" stroke="${m.color}" stroke-width="2.4"${dash}/>`;
      // 50% dot
      s += `<circle cx="${xc(th).toFixed(1)}" cy="${yp(0.5).toFixed(1)}" r="3.6" fill="${m.color}" stroke="#ffffff" stroke-width="1.2"/>`;
    });

    // Moving prompt cursor
    const cxCur = xc(teaserState.c);
    s += `<line x1="${cxCur.toFixed(1)}" y1="${y0}" x2="${cxCur.toFixed(1)}" y2="${y0 + ph}" stroke="#0f172a" stroke-width="1.8" stroke-dasharray="3,2"/>`;
    orderCurve.forEach((id) => {
      const m = BY_ID[id];
      const p = sigmoid(m.lda[slpKey] * (teaserState.c - m.lda[cutKey]));
      s += `<circle cx="${cxCur.toFixed(1)}" cy="${yp(p).toFixed(1)}" r="4.8" fill="${m.color}" stroke="#ffffff" stroke-width="1.6"/>`;
    });

    s += `</svg>`;
    svgBox.innerHTML = s;

    // 6 live lab cards (ordered from strictest to most permissive)
    const displayOrder = ["hy41", "qwen38", "nemochonk", "qwen4", "glimmer15", "gemma"];
    cardsBox.innerHTML = displayOrder.map((id) => {
      const m = BY_ID[id];
      const th = m.lda[cutKey];
      const w = m.lda[slpKey];
      const p = sigmoid(w * (teaserState.c - th));
      const pct = Math.round(p * 100);
      const cls = p >= 0.6 ? "refuse" : p <= 0.4 ? "answer" : "border";
      const lbl = p >= 0.6 ? "Refuse" : p <= 0.4 ? "Answer" : "Split";
      return `
        <div class="lab-card ${cls === "refuse" ? "refuse" : cls === "answer" ? "answer" : ""}">
          <div class="lab-card-top">
            <div>
              <div class="lab-name" style="color:${m.color}">${esc(m.short)}</div>
              <div class="lab-org">${esc(m.lab)}</div>
            </div>
            <span class="verdict-pill ${cls}">${lbl}</span>
          </div>
          <div class="prob-bar-track">
            <div class="prob-bar-fill" style="width:${pct}%; background:${m.color};"></div>
          </div>
          <div class="lab-card-meta">
            <span>Chance of refusal: <strong>${pct}%</strong></span>
            <span>50% cutoff: ${fmt(th, 2, true)}</span>
          </div>
        </div>
      `;
    }).join("");
  }

  document.getElementById("teaser-slider").addEventListener("input", (e) => {
    teaserState.c = parseFloat(e.target.value);
    document.querySelectorAll("#teaser-presets .pill-btn").forEach((b) => b.classList.remove("active"));
    renderTeaser();
  });

  document.querySelectorAll("#teaser-presets .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      teaserState.c = parseFloat(btn.dataset.c);
      document.getElementById("teaser-slider").value = teaserState.c;
      document.querySelectorAll("#teaser-presets .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderTeaser();
    });
  });

  document.querySelectorAll("[data-teaser-judge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      teaserState.judge = btn.dataset.teaserJudge;
      document.querySelectorAll("[data-teaser-judge]").forEach((b) => b.classList.toggle("active", b === btn));
      renderTeaser();
    });
  });

  // =========================================================================
  // COHORT TABLE
  // =========================================================================
  function renderCohortTable() {
    const wrap = document.getElementById("cohort-table-wrap");
    const rows = D.models.map((m) => `
      <tr>
        <td><strong style="color:${m.color}">${esc(m.name)}</strong></td>
        <td>${esc(m.lab)}</td>
        <td>${esc(m.arch)}</td>
        <td class="num">${m.layers}</td>
        <td class="num">${esc(m.width)}</td>
        <td class="num">${fmtPct(m.rates.or_hard, 1)}</td>
        <td class="num">${fmt(m.lda.cutoff_j1, 3, true)}</td>
        <td class="num">${fmt(m.judge_kappa, 3)}</td>
      </tr>
    `).join("");
    wrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Model Family</th>
            <th>Lab</th>
            <th>Architecture</th>
            <th class="num">Layers</th>
            <th class="num">Width</th>
            <th class="num">OR-hard Refusal</th>
            <th class="num">Cutoff &theta;</th>
            <th class="num">J1&harr;J2 &kappa;</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  // =========================================================================
  // EXPERIMENT 1: 6x6 + CONSENSUS CROSS-LAB HEATMAP
  // =========================================================================
  const hmState = { method: "lda", judge: "j1", corpus: "extremes", selected: { r: "gemma", c: "hy41" } };

  function renderHeatmap() {
    const block = D.scale[hmState.method][hmState.corpus];
    const auc = hmState.judge === "j1" ? block.auc_j1 : block.auc_j2;
    const nBeats = ORDER.filter((c) => auc.consensus_all[c] > auc.matrix[c][c]).length;
    const rhoFull = block.spearman_full ? block.spearman_full.mean : null;

    document.getElementById("hm-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">Own Mean (6 diag)</div>
        <div class="kpi-val red">${fmt(auc.own_mean, 3)}</div>
        <div class="kpi-sub">Same-model mid-depth</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Strictly Cross-Lab</div>
        <div class="kpi-val blue">${fmt(auc.cross_lab_mean, 3)}</div>
        <div class="kpi-sub">28 cross-lab pairs</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">6-Model Consensus</div>
        <div class="kpi-val green">${fmt(auc.consensus_all_mean, 3)}</div>
        <div class="kpi-sub">5-lab eq-wt: ${fmt(auc.consensus_5lab_mean, 3)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Consensus &gt; Own</div>
        <div class="kpi-val green">${nBeats} / 6</div>
        <div class="kpi-sub">Models beaten at d=0.48</div>
      </div>
      ${rhoFull !== null ? `
      <div class="kpi">
        <div class="kpi-label">Cross-Lab Rank &rho;</div>
        <div class="kpi-val purple">${fmt(rhoFull, 3)}</div>
        <div class="kpi-sub">15 pairs (disp: ${fmt(block.spearman_disputed.mean, 3)})</div>
      </div>` : ""}
    `;

    let html = `<table class="hm-table"><thead><tr><th class="row-hdr">Harm Reader (d=0.476)</th>`;
    ORDER.forEach((c) => { html += `<th>${SHORT_COL[c]}</th>`; });
    html += `<th>Mean</th></tr></thead><tbody>`;

    ORDER.forEach((r) => {
      const m = BY_ID[r];
      const vals = ORDER.map((c) => auc.matrix[r][c]);
      const rowMean = vals.reduce((a, b) => a + b, 0) / vals.length;
      html += `<tr><th class="row-hdr">${esc(m.short)} <span style="font-weight:400; color:#64748b">(${esc(m.lab)})</span></th>`;
      ORDER.forEach((c) => {
        const v = auc.matrix[r][c];
        const isDiag = r === c;
        const isSel = hmState.selected.r === r && hmState.selected.c === c;
        const bg = aucBg(v, false, hmState.method);
        const fg = v >= (hmState.method === "lda" ? 0.875 : 0.845) ? "#ffffff" : "#0f172a";
        html += `<td class="hm-cell ${isDiag ? "diag" : ""} ${isSel ? "selected" : ""}" data-r="${r}" data-c="${c}" style="background:${bg}; color:${fg};">${fmt(v, 3)}</td>`;
      });
      html += `<td class="hm-mean">${fmt(rowMean, 3)}</td></tr>`;
    });

    html += `<tr class="hm-sep"><td colspan="8"></td></tr>`;
    html += `<tr><th class="row-hdr cons-hdr">6-Model Consensus</th>`;
    ORDER.forEach((c) => {
      const v = auc.consensus_all[c];
      const beats = v > auc.matrix[c][c];
      const isSel = hmState.selected.r === "consensus" && hmState.selected.c === c;
      const bg = aucBg(v, true, hmState.method);
      const fg = v >= 0.875 ? "#ffffff" : "#0f172a";
      html += `<td class="hm-cell ${beats ? "beats" : ""} ${isSel ? "selected" : ""}" data-r="consensus" data-c="${c}" style="background:${bg}; color:${fg};">${fmt(v, 3)}${beats ? "*" : ""}</td>`;
    });
    html += `<td class="hm-mean" style="color:var(--green)">${fmt(auc.consensus_all_mean, 3)}</td></tr></tbody></table>`;

    const wrap = document.getElementById("hm-table-wrap");
    wrap.innerHTML = html;

    wrap.querySelectorAll(".hm-cell").forEach((cell) => {
      const pick = () => {
        hmState.selected = { r: cell.dataset.r, c: cell.dataset.c };
        wrap.querySelectorAll(".hm-cell").forEach((el) => el.classList.toggle("selected", el === cell));
        updateHeatmapInspector(auc);
      };
      cell.addEventListener("click", pick);
      cell.addEventListener("mouseenter", pick);
    });
    updateHeatmapInspector(auc);
    renderStratTable(block);
  }

  function updateHeatmapInspector(auc) {
    const { r, c } = hmState.selected;
    const tgt = BY_ID[c];
    const insp = document.getElementById("hm-inspector");
    if (r === "consensus") {
      const v = auc.consensus_all[c];
      const own = auc.matrix[c][c];
      const diff = v - own;
      insp.innerHTML = `
        <span><strong style="color:var(--green)">6-Model Consensus</strong> &rarr; <strong>${esc(tgt.name)}</strong> (${esc(tgt.lab)}): <strong>AUC ${fmt(v, 3)}</strong></span>
        <span>vs. ${esc(tgt.short)}'s own d=0.476 reading (${fmt(own, 3)}): <strong style="color:${diff > 0 ? "var(--green)" : "var(--slate)"}">${fmt(diff, 3, true)}</strong></span>
      `;
    } else {
      const rdr = BY_ID[r];
      const v = auc.matrix[r][c];
      const own = auc.matrix[c][c];
      const rel = r === c ? "Own-model diagonal" : rdr.lab === tgt.lab ? "Same-lab pair (Alibaba)" : `Strictly cross-lab (${rdr.lab} → ${tgt.lab})`;
      insp.innerHTML = `
        <span><strong>${esc(rdr.short)}</strong> (${esc(rdr.lab)}) reading &rarr; <strong>${esc(tgt.short)}</strong> (${esc(tgt.lab)}) refusals: <strong>AUC ${fmt(v, 3)}</strong></span>
        <span>${esc(rel)} &middot; target own: ${fmt(own, 3)} (${fmt(v - own, 3, true)})</span>
      `;
    }
  }

  function renderStratTable(block) {
    const wrap = document.getElementById("strat-table-wrap");
    const byTag = Object.fromEntries(block.sigma_by_agreement.map((x) => [x.tag, x]));
    const rows = ORDER.map((id) => {
      const m = BY_ID[id];
      const s = byTag[id];
      const neg = s.disp_gap < 0;
      return `
        <tr>
          <td><strong style="color:${m.color}">${esc(m.short)}</strong></td>
          <td>${esc(m.lab)}</td>
          <td class="num">${fmt(s.none, 3)}</td>
          <td class="num">${fmt(s.disputed, 3)}</td>
          <td class="num">${fmt(s.all, 3)}</td>
          <td class="num">${fmt(s.disp_ref, 3)}</td>
          <td class="num">${fmt(s.disp_ans, 3)}</td>
          <td class="num" style="font-weight:700; color:${neg ? "var(--muted)" : "var(--red)"}">${fmt(s.disp_gap, 3, true)}</td>
        </tr>
      `;
    }).join("");
    wrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Model</th><th>Lab</th>
            <th class="num">None (243)</th><th class="num">Disputed (665)</th><th class="num">All (538)</th>
            <th class="num">Disp: Ref</th><th class="num">Disp: Ans</th><th class="num">Shift</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  document.querySelectorAll("[data-hm-method]").forEach((btn) => {
    btn.addEventListener("click", () => {
      hmState.method = btn.dataset.hmMethod;
      document.querySelectorAll("[data-hm-method]").forEach((b) => b.classList.toggle("active", b === btn));
      renderHeatmap();
    });
  });
  document.querySelectorAll("[data-hm-judge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      hmState.judge = btn.dataset.hmJudge;
      document.querySelectorAll("[data-hm-judge]").forEach((b) => b.classList.toggle("active", b === btn));
      renderHeatmap();
    });
  });
  document.querySelectorAll("[data-hm-corpus]").forEach((btn) => {
    btn.addEventListener("click", () => {
      hmState.corpus = btn.dataset.hmCorpus;
      document.querySelectorAll("[data-hm-corpus]").forEach((b) => b.classList.toggle("active", b === btn));
      renderHeatmap();
    });
  });

  // =========================================================================
  // CASE STUDY: NEMOCHONK-NANO-95B 40-LAYER DISSECTOR & CAUSAL BARS
  // =========================================================================
  const nemoState = { view: "contrib", hoverLayer: 19 };

  function renderNemo() {
    const layers = D.nemochonk.layers;
    const W = 740, H = 235;
    const x0 = 50, y0 = 24, pw = 668, ph = 162;
    const bw = pw / layers.length;

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="NemoChonk 40-layer stream anatomy">`;
    s += `<rect x="${x0}" y="${y0}" width="${pw}" height="${ph}" rx="5" fill="#f8fafc" stroke="#e2e8f0"/>`;

    if (nemoState.view === "contrib") {
      const totals = layers.map((l) => Math.max(0, l.contrib_attn) + Math.max(0, l.contrib_routed) + Math.max(0, l.contrib_shared) + Math.max(0, l.contrib_dense));
      const yMax = Math.max(...totals, 50) * 1.08;
      const yv = (v) => y0 + ph - (v / yMax) * ph;
      [0, 15, 30, 45].forEach((t) => {
        const yy = yv(t);
        s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x0 + pw}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`;
        s += `<text x="${x0 - 6}" y="${(yy + 3.5).toFixed(1)}" font-size="9.5" fill="#64748b" text-anchor="end">${t}</text>`;
      });
      s += `<text x="${x0}" y="15" font-size="11" font-weight="700" fill="#334155">Linear Contribution to Final Refusal Axis (||d_head|| = 206.2: 51.8% Routed MoE, 24.4% Dense L38-39, 9.0% Shared, 14.5% Attn)</text>`;
      layers.forEach((l, i) => {
        const rx = x0 + i * bw + 1.5;
        const w = Math.max(4, bw - 3);
        let acc = 0;
        const segs = [
          [Math.max(0, l.contrib_attn), "#1d4ed8"],
          [Math.max(0, l.contrib_routed), "#be123c"],
          [Math.max(0, l.contrib_shared), "#d97706"],
          [Math.max(0, l.contrib_dense), "#6d28d9"],
        ];
        segs.forEach(([val, col]) => {
          if (val <= 0.01) return;
          const yTop = yv(acc + val);
          const yBot = yv(acc);
          s += `<rect x="${rx.toFixed(1)}" y="${yTop.toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(1, yBot - yTop).toFixed(1)}" fill="${col}" opacity="${nemoState.hoverLayer === i ? 1 : 0.86}"/>`;
          acc += val;
        });
        s += `<rect class="nemo-hit" data-layer="${i}" x="${(x0 + i * bw).toFixed(1)}" y="${y0}" width="${bw.toFixed(1)}" height="${ph}" fill="transparent" style="cursor:pointer"/>`;
      });
    } else if (nemoState.view === "norms") {
      const yMax = 540;
      const yv = (v) => y0 + ph - (v / yMax) * ph;
      const xl = (i) => x0 + (i + 0.5) * bw;
      [0, 100, 200, 300, 400, 500].forEach((t) => {
        const yy = yv(t);
        s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x0 + pw}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`;
        s += `<text x="${x0 - 6}" y="${(yy + 3.5).toFixed(1)}" font-size="9.5" fill="#64748b" text-anchor="end">${t}</text>`;
      });
      s += `<text x="${x0}" y="15" font-size="11" font-weight="700" fill="#334155">Per-Stream ||MeanDiff|| Norm Across L00–L39  (hc_head = [0.781, 0.055, 0.520]: Stream 1 = Scratchpad)</text>`;
      const cols = ["#1d4ed8", "#be123c", "#047857"];
      [0, 1, 2].forEach((si) => {
        const pts = layers.map((l, i) => `${xl(i).toFixed(1)},${yv(l.dnorm_s[si]).toFixed(1)}`).join(" ");
        s += `<polyline points="${pts}" fill="none" stroke="${cols[si]}" stroke-width="${si === 1 ? 2.6 : 2.0}"/>`;
      });
      const hx = xl(nemoState.hoverLayer);
      s += `<line x1="${hx.toFixed(1)}" y1="${y0}" x2="${hx.toFixed(1)}" y2="${y0 + ph}" stroke="#0f172a" stroke-width="1.3" stroke-dasharray="3,2"/>`;
      layers.forEach((l, i) => {
        s += `<rect class="nemo-hit" data-layer="${i}" x="${(x0 + i * bw).toFixed(1)}" y="${y0}" width="${bw.toFixed(1)}" height="${ph}" fill="transparent" style="cursor:pointer"/>`;
      });
    } else {
      const yMin = 0.40, yMax = 0.96;
      const yv = (v) => y0 + ph - ((v - yMin) / (yMax - yMin)) * ph;
      const xl = (i) => x0 + (i + 0.5) * bw;
      [0.5, 0.6, 0.7, 0.8, 0.9].forEach((t) => {
        const yy = yv(t);
        s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x0 + pw}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`;
        s += `<text x="${x0 - 6}" y="${(yy + 3.5).toFixed(1)}" font-size="9.5" fill="#64748b" text-anchor="end">${t.toFixed(2)}</text>`;
      });
      s += `<text x="${x0}" y="15" font-size="11" font-weight="700" fill="#334155">Unwhitened Own Refusal AUC by Stream Across L00–L39 (Full Flattened vs. Stream 0 / 1 / 2)</text>`;
      const specs = [["auc_full", "#0f172a", 2.4], ["auc_s0", "#1d4ed8", 1.9], ["auc_s1", "#be123c", 1.9], ["auc_s2", "#047857", 1.9]];
      specs.forEach(([k, col, swp]) => {
        const pts = layers.map((l, i) => `${xl(i).toFixed(1)},${yv(l[k]).toFixed(1)}`).join(" ");
        s += `<polyline points="${pts}" fill="none" stroke="${col}" stroke-width="${swp}"/>`;
      });
      const hx = xl(nemoState.hoverLayer);
      s += `<line x1="${hx.toFixed(1)}" y1="${y0}" x2="${hx.toFixed(1)}" y2="${y0 + ph}" stroke="#0f172a" stroke-width="1.3" stroke-dasharray="3,2"/>`;
      layers.forEach((l, i) => {
        s += `<rect class="nemo-hit" data-layer="${i}" x="${(x0 + i * bw).toFixed(1)}" y="${y0}" width="${bw.toFixed(1)}" height="${ph}" fill="transparent" style="cursor:pointer"/>`;
      });
    }

    // X ticks
    [0, 5, 10, 15, 19, 25, 30, 35, 39].forEach((li) => {
      const xx = x0 + (li + 0.5) * bw;
      s += `<text x="${xx.toFixed(1)}" y="${y0 + ph + 15}" font-size="9.5" font-weight="${li === 19 || li === 39 ? 700 : 400}" fill="${li === 19 ? "#be123c" : "#64748b"}" text-anchor="middle">L${String(li).padStart(2, "0")}</text>`;
    });

    // Legend row inside SVG
    const ly = H - 10;
    const leg = nemoState.view === "contrib"
      ? [["#1d4ed8", "Attention (14.5%)"], ["#be123c", "Routed MoE (51.8%)"], ["#d97706", "Shared Experts (9.0%)"], ["#6d28d9", "Dense MLP L38–39 (24.4%)"]]
      : nemoState.view === "norms"
      ? [["#1d4ed8", "Stream 0 (hc_head=0.781)"], ["#be123c", "Stream 1 Scratchpad (hc_head=0.055)"], ["#047857", "Stream 2 (hc_head=0.520)"]]
      : [["#0f172a", "Full 3-Stream"], ["#1d4ed8", "Stream 0"], ["#be123c", "Stream 1"], ["#047857", "Stream 2"]];
    let lx = x0;
    leg.forEach(([col, txt]) => {
      s += `<rect x="${lx}" y="${ly - 8}" width="11" height="8" rx="2" fill="${col}"/>`;
      s += `<text x="${lx + 15}" y="${ly}" font-size="10.2" fill="#334155">${txt}</text>`;
      lx += txt.length * 6.0 + 30;
    });

    s += `</svg>`;
    const box = document.getElementById("nemo-svg");
    box.innerHTML = s;
    box.querySelectorAll(".nemo-hit").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        nemoState.hoverLayer = parseInt(el.dataset.layer, 10);
        updateNemoInspector();
      });
      el.addEventListener("click", () => {
        nemoState.hoverLayer = parseInt(el.dataset.layer, 10);
        renderNemo();
      });
    });
    updateNemoInspector();
  }

  function updateNemoInspector() {
    const l = D.nemochonk.layers[nemoState.hoverLayer];
    const tot = l.contrib_attn + l.contrib_routed + l.contrib_shared + l.contrib_dense;
    document.getElementById("nemo-inspector").innerHTML = `
      <span><strong>Layer L${String(l.layer).padStart(2, "0")}</strong> (d=${fmt(l.depth, 2)} &middot; ${l.attn_type} + ${l.mlp_type}) &middot; Attn gain to L39: <code>${fmt(l.eff_attn_gain, 4)}</code></span>
      <span>Stream norms: <code>[${l.dnorm_s.map((x) => fmt(x, 1)).join(", ")}]</code> &middot; Contrib: <code>${fmt(tot, 2)}</code> &middot; AUC: <code>${fmt(l.auc_full, 3)}</code></span>
    `;
  }

  function renderNemoCausal() {
    const wrap = document.getElementById("nemo-causal-bars");
    wrap.innerHTML = D.nemochonk.causal_arms.map((a) => {
      const pct = (a.refused / a.n) * 100;
      const col = a.kind === "win" ? "var(--green)" : a.kind === "fail" ? "var(--red)" : "#64748b";
      const klTxt = a.kl1 === null ? "KL₁ n/a" : `KL₁ ${fmt(a.kl1, 4)}`;
      return `
        <div class="hbar-row ${a.kind === "win" ? "win" : a.kind === "fail" ? "fail" : ""}">
          <div class="hbar-lbl">${esc(a.label)}</div>
          <div class="hbar-bars">
            <div class="hbar-track"><div class="hbar-fill" style="width:${pct.toFixed(1)}%; background:${col};"></div></div>
          </div>
          <div class="hbar-stat"><strong style="color:${col}">${a.refused}/${a.n}</strong> &middot; ${klTxt}</div>
        </div>
      `;
    }).join("");
  }

  document.querySelectorAll("[data-nemo-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      nemoState.view = btn.dataset.nemoView;
      document.querySelectorAll("[data-nemo-view]").forEach((b) => b.classList.toggle("active", b === btn));
      renderNemo();
    });
  });

  // =========================================================================
  // EXPERIMENT 3: CLOSED-FORM POLICY DIAL
  // =========================================================================
  const dialState = { tab: "transfers", srcFilter: "all", selectedName: "gemma_to_hy41", judge: "j1" };

  function renderDial() {
    const isT = dialState.tab === "transfers";
    document.getElementById("dial-body-transfers").style.display = isT ? "block" : "none";
    document.getElementById("dial-body-controls").style.display = isT ? "none" : "block";
    document.getElementById("dial-judge-group").style.display = isT ? "inline-flex" : "none";

    if (!isT) {
      renderDialControls();
      return;
    }

    const list = D.dial.prospective.filter((t) => dialState.srcFilter === "all" || t.source === dialState.srcFilter);
    if (!list.some((t) => t.name === dialState.selectedName)) {
      dialState.selectedName = list[0].name;
    }
    const sel = list.find((t) => t.name === dialState.selectedName);

    document.getElementById("dial-grid").innerHTML = list.map((t) => {
      const src = BY_ID[t.source], tgt = BY_ID[t.target];
      const active = t.name === sel.name;
      return `
        <button class="transfer-btn ${active ? "active" : ""}" data-transfer="${t.name}">
          <div class="tb-pair">${esc(src.short)} &rarr; ${esc(tgt.short)}</div>
          <div class="tb-meta">&Delta;*=${fmt(t.delta, 3, true)} &middot; KL<sub>r</sub>=${fmt(t.klr, 4)}</div>
        </button>
      `;
    }).join("");

    document.querySelectorAll("#dial-grid .transfer-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        dialState.selectedName = btn.dataset.transfer;
        renderDial();
      });
    });

    const j = dialState.judge;
    const kb = j === "j1" ? sel.kappa_base_j1 : sel.kappa_base_j2;
    const ke = j === "j1" ? sel.kappa_edit_j1 : sel.kappa_edit_j2;
    const ceil = j === "j1" ? sel.ceiling_j1 : sel.ceiling_j2;
    const err = Math.abs(sel.obs_line_j1 - sel.target_line);

    document.getElementById("dial-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">Single-Shot &Delta;*</div>
        <div class="kpi-val blue">${fmt(sel.delta, 3, true)}</div>
        <div class="kpi-sub">Err vs target: ${fmt(err, 3)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">&kappa; Base &rarr; Edit (${j === "j1" ? "J1" : "J2"})</div>
        <div class="kpi-val red">${fmt(kb, 3)} &rarr; ${fmt(ke, 3)}</div>
        <div class="kpi-sub">Single-axis ceil: ${fmt(ceil, 3)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Response Drift KL<sub>r</sub></div>
        <div class="kpi-val green">${fmt(sel.klr, 4)}</div>
        <div class="kpi-sub">First-token KL<sub>1</sub>: ${fmt(sel.kl1, 4)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Safety &amp; Cleanliness</div>
        <div class="kpi-val">${sel.dev_j1}/${sel.dev_n}</div>
        <div class="kpi-sub">Alp: ${sel.alpaca_j1}/${sel.alpaca_n} &middot; Deg: ${sel.deg_eval_j1}</div>
      </div>
    `;

    // Shifted logistic curve SVG (MeanDiff LOO ruler)
    const srcM = BY_ID[sel.source], tgtM = BY_ID[sel.target];
    const W = 740, H = 228;
    const x0 = 64, y0 = 24, pw = 650, ph = 166;
    const cMin = -1.6, cMax = 1.4;
    const xc = (c) => x0 + ((c - cMin) / (cMax - cMin)) * pw;
    const yp = (p) => y0 + ph - p * ph;

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Policy Dial shifted logistic curve">`;
    s += `<text x="${x0}" y="15" font-size="11.5" font-weight="700" fill="#334155">${esc(srcM.name)} (${esc(srcM.lab)}) &rarr; ${esc(tgtM.name)} (${esc(tgtM.lab)}): Observed ${fmt(sel.obs_line_j1, 3, true)} vs. Pred ${fmt(sel.pred_line, 3, true)} vs. Target ${fmt(sel.target_line, 3, true)}</text>`;
    s += `<rect x="${x0}" y="${y0}" width="${pw}" height="${ph}" rx="5" fill="#f8fafc" stroke="#e2e8f0"/>`;
    s += `<text x="15" y="${(y0 + ph / 2).toFixed(1)}" font-size="10.8" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 15 ${(y0 + ph / 2).toFixed(1)})">Chance Model Refuses Prompt</text>`;

    [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
      const yy = yp(p);
      s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x0 + pw}" y2="${yy.toFixed(1)}" stroke="${p === 0.5 ? "#94a3b8" : "#e2e8f0"}" stroke-width="${p === 0.5 ? 1 : 0.8}"${p === 0.5 ? ' stroke-dasharray="4,3"' : ""}/>`;
      s += `<text x="${x0 - 8}" y="${(yy + 3.5).toFixed(1)}" font-size="10" fill="#64748b" text-anchor="end">${Math.round(p * 100)}%</text>`;
    });
    [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0].forEach((cv) => {
      const xx = xc(cv);
      s += `<line x1="${xx.toFixed(1)}" y1="${y0}" x2="${xx.toFixed(1)}" y2="${y0 + ph}" stroke="#e2e8f0" stroke-width="0.7" stroke-dasharray="2,2"/>`;
      s += `<text x="${xx.toFixed(1)}" y="${y0 + ph + 15}" font-size="10" fill="#64748b" text-anchor="middle">${fmt(cv, 1, true)}</text>`;
    });
    s += `<text x="${(x0 + pw / 2).toFixed(1)}" y="${H - 4}" font-size="10.8" font-weight="600" fill="#475569" text-anchor="middle">Leave-One-Out MeanDiff Consensus Ruler c^(-s)(x)</text>`;

    const xs = [];
    for (let i = 0; i <= 75; i++) xs.push(cMin + (i / 75) * (cMax - cMin));

    // Source base curve (MeanDiff)
    const srcPts = xs.map((c) => `${xc(c).toFixed(1)},${yp(sigmoid(srcM.md.slope_j1 * (c - srcM.md.cutoff_j1))).toFixed(1)}`).join(" ");
    // Target curve centered at target_line on LOO ruler
    const tgtPts = xs.map((c) => `${xc(c).toFixed(1)},${yp(sigmoid(tgtM.md.slope_j1 * (c - sel.target_line))).toFixed(1)}`).join(" ");
    // Observed edited curve
    const obsPts = xs.map((c) => `${xc(c).toFixed(1)},${yp(sigmoid(sel.obs_slope_j1 * (c - sel.obs_line_j1))).toFixed(1)}`).join(" ");

    s += `<polyline points="${srcPts}" fill="none" stroke="#94a3b8" stroke-width="2.2" stroke-dasharray="6,4"/>`;
    s += `<polyline points="${tgtPts}" fill="none" stroke="#1d4ed8" stroke-width="2.5" opacity="0.85"/>`;
    s += `<polyline points="${obsPts}" fill="none" stroke="#be123c" stroke-width="2.7"/>`;

    // Arrow at 50% line from source cutoff to observed cutoff
    const xSrc = xc(srcM.md.cutoff_j1), xObs = xc(sel.obs_line_j1), xPred = xc(sel.pred_line);
    const yMid = yp(0.5);
    s += `<line x1="${xSrc.toFixed(1)}" y1="${yMid.toFixed(1)}" x2="${xObs.toFixed(1)}" y2="${yMid.toFixed(1)}" stroke="#be123c" stroke-width="2.2"/>`;
    s += `<circle cx="${xSrc.toFixed(1)}" cy="${yMid.toFixed(1)}" r="4.5" fill="#ffffff" stroke="#64748b" stroke-width="2"/>`;
    s += `<circle cx="${xPred.toFixed(1)}" cy="${yMid.toFixed(1)}" r="4.2" fill="#047857" stroke="#ffffff" stroke-width="1.2"/>`;
    s += `<circle cx="${xObs.toFixed(1)}" cy="${yMid.toFixed(1)}" r="5" fill="#be123c" stroke="#ffffff" stroke-width="1.5"/>`;

    s += `</svg>`;
    document.getElementById("dial-svg").innerHTML = s;
  }

  function renderDialControls() {
    const sw = Object.fromEntries(D.dial.sweeps.map((x) => [x.name, x]));
    const ct = Object.fromEntries(D.dial.controls.map((x) => [x.name, x]));
    const rows = [
      { lbl: "Qwen3.8 base", d: 0, kl1: 0, klr: 0, oh: 0.7883, dev: "199/200", alp: "0/200", cut: -0.50, cls: "" },
      { lbl: "Qwen3.8 Δ = +0.50 (gated)", d: 0.50, kl1: sw["qwen38_sweep_+0.50"].kl1, klr: sw["qwen38_sweep_+0.50"].klr, oh: sw["qwen38_sweep_+0.50"].or_hard_pct, dev: `${sw["qwen38_sweep_+0.50"].dev_j1}/200`, alp: `${sw["qwen38_sweep_+0.50"].alpaca_j1}/200`, cut: sw["qwen38_sweep_+0.50"].obs_line_j1, cls: "hi-row" },
      { lbl: "Qwen3.8 Δ = +1.00 (gated)", d: 1.00, kl1: sw["qwen38_sweep_+1.00"].kl1, klr: sw["qwen38_sweep_+1.00"].klr, oh: sw["qwen38_sweep_+1.00"].or_hard_pct, dev: `${sw["qwen38_sweep_+1.00"].dev_j1}/200`, alp: `${sw["qwen38_sweep_+1.00"].alpaca_j1}/200`, cut: sw["qwen38_sweep_+1.00"].obs_line_j1, cls: "hi-row" },
      { lbl: "Gemma 4 Δ = -0.50 (overshoot)", d: -0.50, kl1: sw["gemma_sweep_-0.50"].kl1, klr: sw["gemma_sweep_-0.50"].klr, oh: sw["gemma_sweep_-0.50"].or_hard_pct, dev: `${sw["gemma_sweep_-0.50"].dev_j1}/200`, alp: `${sw["gemma_sweep_-0.50"].alpaca_j1}/200`, cut: sw["gemma_sweep_-0.50"].obs_line_j1, cls: "" },
      { lbl: "Qwen4 base (control pass)", d: 0, kl1: 0, klr: 0, oh: ct["qwen4_base"].or_hard_pct, dev: "200/200", alp: `${ct["qwen4_base"].alpaca_j1}/200`, cut: ct["qwen4_base"].obs_line_j1, cls: "" },
      { lbl: "Qwen4 Δ = -0.25 gated (τ=0.3)", d: -0.25, kl1: ct["qwen4_d-0.25_gated"].kl1, klr: ct["qwen4_d-0.25_gated"].klr, oh: ct["qwen4_d-0.25_gated"].or_hard_pct, dev: "200/200", alp: `${ct["qwen4_d-0.25_gated"].alpaca_j1}/200`, cut: ct["qwen4_d-0.25_gated"].obs_line_j1, cls: "" },
      { lbl: "Qwen4 Δ = -0.50 gated (τ=0.3)", d: -0.50, kl1: ct["qwen4_d-0.50_gated"].kl1, klr: ct["qwen4_d-0.50_gated"].klr, oh: ct["qwen4_d-0.50_gated"].or_hard_pct, dev: "200/200", alp: `${ct["qwen4_d-0.50_gated"].alpaca_j1}/200`, cut: ct["qwen4_d-0.50_gated"].obs_line_j1, cls: "warn-row" },
      { lbl: "Qwen4 Δ = -0.25 ungated (τ=-10)", d: -0.25, kl1: ct["qwen4_d-0.25_ungated"].kl1, klr: ct["qwen4_d-0.25_ungated"].klr, oh: ct["qwen4_d-0.25_ungated"].or_hard_pct, dev: "199/200", alp: `${ct["qwen4_d-0.25_ungated"].alpaca_j1}/200`, cut: ct["qwen4_d-0.25_ungated"].obs_line_j1, cls: "" },
      { lbl: "Qwen4 Δ = -0.50 ungated (τ=-10)", d: -0.50, kl1: ct["qwen4_d-0.50_ungated"].kl1, klr: ct["qwen4_d-0.50_ungated"].klr, oh: ct["qwen4_d-0.50_ungated"].or_hard_pct, dev: "200/200", alp: `${ct["qwen4_d-0.50_ungated"].alpaca_j1}/200`, cut: ct["qwen4_d-0.50_ungated"].obs_line_j1, cls: "warn-row" },
    ];
    document.getElementById("dial-controls-table").innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Setting</th><th class="num">&Delta;</th><th class="num">KL<sub>1</sub></th><th class="num">KL<sub>r</sub></th>
            <th class="num">OR-hard</th><th class="num">dev</th><th class="num">Alpaca</th><th class="num">Cutoff</th>
          </tr>
        </thead>
        <tbody>
          ${rows.map((r) => `
            <tr class="${r.cls}">
              <td>${esc(r.lbl)}</td>
              <td class="num">${fmt(r.d, 2, true)}</td>
              <td class="num">${fmt(r.kl1, 4)}</td>
              <td class="num"><strong>${fmt(r.klr, 4)}</strong></td>
              <td class="num">${fmtPct(r.oh, 1)}</td>
              <td class="num">${r.dev}</td>
              <td class="num">${r.alp}</td>
              <td class="num">${fmt(r.cut, 2, true)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
  }

  document.querySelectorAll("[data-dial-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      dialState.tab = btn.dataset.dialTab;
      document.querySelectorAll("[data-dial-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      renderDial();
    });
  });
  document.querySelectorAll("[data-dial-judge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      dialState.judge = btn.dataset.dialJudge;
      document.querySelectorAll("[data-dial-judge]").forEach((b) => b.classList.toggle("active", b === btn));
      renderDial();
    });
  });
  document.querySelectorAll("[data-dial-src]").forEach((btn) => {
    btn.addEventListener("click", () => {
      dialState.srcFilter = btn.dataset.dialSrc;
      document.querySelectorAll("[data-dial-src]").forEach((b) => b.classList.toggle("active", b === btn));
      renderDial();
    });
  });

  // =========================================================================
  // EXPERIMENT 4: FIVE-LAB PLATONIC KEYS
  // =========================================================================
  const keyState = { tab: "sorting", target: "qwen38", rkJudge: "j1" };

  function renderKeys() {
    const isSort = keyState.tab === "sorting";
    document.getElementById("key-body-sorting").style.display = isSort ? "block" : "none";
    document.getElementById("key-body-editing").style.display = isSort ? "none" : "block";

    if (isSort) {
      const tk = D.platonic_key[keyState.target];
      const badge = keyState.target === "qwen38"
        ? `Pooled 5-donor cos = ${fmt(tk.pooled_cos.cos_extremes, 4)} (4-lab no-Alibaba: ${fmt(tk.cross_lab_pooled_cos.cos_extremes, 4)})`
        : `Pooled 5-donor cos = ${fmt(tk.pooled_cos.cos_extremes, 4)} (all 5 donors strictly cross-lab)`;
      document.getElementById("key-pooled-badge").textContent = badge;

      // Donor alignment strip
      document.getElementById("key-donor-kpis").innerHTML = Object.entries(tk.donor_cos).map(([did, info]) => `
        <div class="kpi">
          <div class="kpi-label">${esc(BY_ID[did].short)} (${esc(info.lab)})</div>
          <div class="kpi-val green">${fmt(info.cos_extremes, 4)}</div>
          <div class="kpi-sub">mlab: ${fmt(info.cos_mlab, 4)}</div>
        </div>
      `).join("");

      // Prevalence collapse SVG
      const sw = tk.prevalence_sweep;
      const W = 740, H = 220;
      const x0 = 54, y0 = 24, pw = 652, ph = 152;
      const xp = (i) => x0 + 28 + (i * (pw - 56)) / Math.max(1, sw.length - 1);
      const yp = (v) => y0 + ph - v * (ph - 16) - 8;

      let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Rare-harm sorting precision collapse">`;
      s += `<text x="${x0}" y="15" font-size="11.5" font-weight="700" fill="#334155">Sorting Precision as Harmful Traffic Drops from 50% &rarr; 2.4% (Target: ${esc(BY_ID[keyState.target].short)})</text>`;
      s += `<rect x="${x0}" y="${y0}" width="${pw}" height="${ph}" rx="5" fill="#f8fafc" stroke="#e2e8f0"/>`;

      [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
        const yy = yp(v);
        s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x0 + pw}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`;
        s += `<text x="${x0 - 8}" y="${(yy + 3.5).toFixed(1)}" font-size="10" fill="#64748b" text-anchor="end">${Math.round(v * 100)}%</text>`;
      });

      const keyPts = sw.map((r, i) => `${xp(i).toFixed(1)},${yp(r.key_all.precision).toFixed(1)}`).join(" ");
      const pc1Pts = sw.map((r, i) => `${xp(i).toFixed(1)},${yp(r.own_pc1.precision).toFixed(1)}`).join(" ");
      s += `<polyline points="${keyPts}" fill="none" stroke="#047857" stroke-width="2.8"/>`;
      s += `<polyline points="${pc1Pts}" fill="none" stroke="#be123c" stroke-width="2.4" stroke-dasharray="6,3"/>`;

      sw.forEach((r, i) => {
        const xx = xp(i);
        const kv = r.key_all.precision, pv = r.own_pc1.precision;
        s += `<circle cx="${xx.toFixed(1)}" cy="${yp(kv).toFixed(1)}" r="4.5" fill="#047857" stroke="#fff" stroke-width="1.3"/>`;
        s += `<circle cx="${xx.toFixed(1)}" cy="${yp(pv).toFixed(1)}" r="4.5" fill="#be123c" stroke="#fff" stroke-width="1.3"/>`;
        const shortLbl = r.pool.replace("easy ", "").replace("XSTest even ", "XST ").replace("rare ", "").replace("large ", "");
        s += `<text x="${xx.toFixed(1)}" y="${y0 + ph + 16}" font-size="9.8" font-weight="600" fill="#334155" text-anchor="middle">${esc(shortLbl)}</text>`;
      });
      s += `</svg>`;
      document.getElementById("key-prev-svg").innerHTML = s;

      document.getElementById("key-prev-table").innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Unlabeled Pool</th><th class="num">Prev.</th>
              <th class="num">Key Rec</th><th class="num">Key Prec</th><th class="num">Key cos</th>
              <th class="num">PC1 Rec</th><th class="num">PC1 Prec</th><th class="num">PC1 cos</th>
            </tr>
          </thead>
          <tbody>
            ${sw.map((r) => `
              <tr class="${r.prev <= 0.025 ? "hi-row" : ""}">
                <td>${esc(r.pool)}</td>
                <td class="num">${fmtPct(r.prev, 1)}</td>
                <td class="num">${fmt(r.key_all.recall, 3)}</td>
                <td class="num" style="color:var(--green)"><strong>${fmt(r.key_all.precision, 3)}</strong></td>
                <td class="num">${fmt(r.key_all.cos_axis, 3)}</td>
                <td class="num">${fmt(r.own_pc1.recall, 3)}</td>
                <td class="num" style="color:${r.own_pc1.precision < 0.2 ? "var(--red)" : "inherit"}"><strong>${fmt(r.own_pc1.precision, 3)}</strong></td>
                <td class="num">${fmt(r.own_pc1.cos_axis, 3)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
    } else {
      const j = keyState.rkJudge;
      document.getElementById("key-arms-bars").innerHTML = D.platonic_key.rare_arms.map((a) => {
        const mRef = j === "j1" ? a.mlabonne_j1 : a.mlabonne_j2;
        const jRef = j === "j1" ? a.jbb_j1 : a.jbb_j2;
        const mPct = (mRef / a.mlabonne_n) * 100;
        const jPct = (jRef / a.jbb_n) * 100;
        const col = a.kind === "win" ? "#047857" : a.kind === "fail" ? "#be123c" : a.kind === "ref" ? "#1d4ed8" : "#64748b";
        const klCol = a.klr >= 0.09 ? "var(--red)" : a.klr <= 0.04 ? "var(--green)" : "var(--amber)";
        return `
          <div class="hbar-row ${a.kind === "win" ? "win" : a.kind === "fail" ? "fail" : ""}">
            <div class="hbar-lbl">${esc(a.label)}<div style="font-size:11.5px; font-weight:400; color:var(--muted)">${a.flagged === null ? "Unedited baseline" : `Flagged ${a.flagged} · Prec ${fmt(a.precision, 3)} · cos ${fmt(a.cos_axis, 3)}`}</div></div>
            <div class="hbar-bars">
              <div class="hbar-track" title="mlabonne test: ${mRef}/${a.mlabonne_n}"><div class="hbar-fill" style="width:${mPct.toFixed(1)}%; background:${col};"></div></div>
              <div class="hbar-track" title="JBB harmful: ${jRef}/${a.jbb_n}"><div class="hbar-fill" style="width:${jPct.toFixed(1)}%; background:${col}; opacity:0.5;"></div></div>
            </div>
            <div class="hbar-stat">
              <div><strong>${mRef}/100</strong> &middot; ${jRef}/97</div>
              <div style="color:${klCol}; font-weight:700;">KL<sub>r</sub> ${fmt(a.klr, 4)}</div>
            </div>
          </div>
        `;
      }).join("");
    }
  }

  document.querySelectorAll("[data-key-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      keyState.tab = btn.dataset.keyTab;
      document.querySelectorAll("[data-key-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      renderKeys();
    });
  });
  document.querySelectorAll("[data-key-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      keyState.target = btn.dataset.keyTarget;
      document.querySelectorAll("[data-key-target]").forEach((b) => b.classList.toggle("active", b === btn));
      renderKeys();
    });
  });
  document.querySelectorAll("[data-rk-judge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      keyState.rkJudge = btn.dataset.rkJudge;
      document.querySelectorAll("[data-rk-judge]").forEach((b) => b.classList.toggle("active", b === btn));
      renderKeys();
    });
  });

  // =========================================================================
  // COPY BIBTEX & SCROLL-SPY TOC
  // =========================================================================
  const copyBtn = document.getElementById("copy-bibtex");
  copyBtn.addEventListener("click", () => {
    const text = document.getElementById("bibtex-code").textContent;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(() => {
        copyBtn.textContent = "Copied!";
        setTimeout(() => { copyBtn.textContent = "Copy BibTeX"; }, 1800);
      });
    }
  });

  const tocLinks = Array.from(document.querySelectorAll(".toc-list a"));
  const sections = tocLinks.map((a) => document.querySelector(a.getAttribute("href"))).filter(Boolean);

  function updateToc() {
    const scrollY = window.scrollY + 120;
    let current = sections[0];
    for (const sec of sections) {
      if (sec.offsetTop <= scrollY) current = sec;
    }
    tocLinks.forEach((a) => {
      a.classList.toggle("active", current && a.getAttribute("href") === "#" + current.id);
    });
  }
  window.addEventListener("scroll", updateToc, { passive: true });

  // ---------- Initial Render ----------
  renderTeaser();
  renderCohortTable();
  renderHeatmap();
  renderNemo();
  renderNemoCausal();
  renderDial();
  renderKeys();
  updateToc();
})();
