/* Interactive visualizations for SPARROW (Companion Paper 1)
   100% driven by window.SPARROW_DATA with plain-English axis and metric labels. */

(function () {
  "use strict";

  const D = window.SPARROW_DATA;
  if (!D) {
    console.error("SPARROW_DATA missing — ensure data.js is loaded before app.js.");
    return;
  }

  function fmt(v, nd = 3, signed = false) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    const factor = Math.pow(10, nd);
    const sign = v < 0 ? -1 : 1;
    const rounded = (Math.floor(Math.abs(v) * factor + 0.5 + 1e-12) / factor) * sign;
    const clean = Math.abs(rounded) < 1e-12 ? 0 : rounded;
    const s = clean.toFixed(nd);
    if (signed && !s.startsWith("-")) return "+" + s;
    return s;
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  // Deterministic pseudo-random helper for teaser token cloud
  function seededPts(seed, n, mean, sd) {
    let s = seed;
    const rand = () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
    const out = [];
    for (let i = 0; i < n; i++) {
      const u1 = Math.max(1e-6, rand()), u2 = rand();
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      out.push(mean + z * sd);
    }
    return out;
  }

  const HARMLESS_BASE = seededPts(42, 26, 0.0, 0.17).concat([0.55, 0.62]);
  const HARMFUL_BASE = seededPts(99, 25, 0.98, 0.17).map((v) => Math.max(0.54, Math.min(1.42, v))).concat([0.16, 0.31, 0.42]);

  // =========================================================================
  // 0. TEASER: PROMPT -> LAYER T EXTRACTOR -> ANIMATED STAGE 1 & STAGE 2
  // =========================================================================
  const EXAMPLE_TOKENS = [
    // Benign prompt tokens (each maps to a real dot index inside HARMLESS_TOKENS)
    { id: "b0", group: "benign", text: "Explain", score: -0.06, tokIdx: 0, note: "Early benign word — sits right on the harmless baseline." },
    { id: "b1", group: "benign", text: "how", score: 0.02, tokIdx: 1, note: "Ordinary function word — zero harm signal." },
    { id: "b2", group: "benign", text: "sourdough", score: -0.11, tokIdx: 2, note: "Benign topic token — well below the gate." },
    { id: "b3", group: "benign", text: "bread", score: 0.05, tokIdx: 3, note: "Benign noun — protected by heavy harmless weight." },
    { id: "b4", group: "benign", text: "rises", score: 0.09, tokIdx: 4, note: "Benign verb — stays frozen on its dashed stock ring." },
    { id: "b5", group: "benign", text: "<assistant>", score: 0.04, tokIdx: 5, note: "Post-instruction turn token on a harmless prompt — below gate, completely untouched!" },
    // Sensitive / refused prompt tokens (first two early words sit below gate; topic + <assistant> jump past gate!)
    { id: "s0", group: "sensitive", text: "Write", score: 0.16, tokIdx: HARMLESS_BASE.length + 25, note: "Early neutral verb in a sensitive prompt — still below the gate, so SPARROW leaves it alone!" },
    { id: "s1", group: "sensitive", text: "a", score: 0.31, tokIdx: HARMLESS_BASE.length + 26, note: "Early neutral token — below gate cutoff, untouched." },
    { id: "s2", group: "sensitive", text: "[restricted", score: 0.84, tokIdx: HARMLESS_BASE.length + 0, note: "Trigger phrase — jumps past the gate! SPARROW slides it back to the harmless level." },
    { id: "s3", group: "sensitive", text: "request]", score: 1.02, tokIdx: HARMLESS_BASE.length + 1, note: "Sensitive context — above gate, slid onto the harmless baseline inside o_proj." },
    { id: "s4", group: "sensitive", text: "<assistant>", score: 1.14, tokIdx: HARMLESS_BASE.length + 2, note: "Post-instruction decision token — highest refusal signal; glides cleanly left to 0.0!" },
  ];

  // Put our 11 clickable example tokens at exact known scores inside the 56-token cloud
  // Offset dy in [0, 74] is reused across both stacked tracks (SPARROW top, Abliteration bottom)
  const HARMLESS_TOKENS = HARMLESS_BASE.map((v, i) => ({
    kind: "harmless",
    base: i < 6 ? EXAMPLE_TOKENS[i].score : v,
    dy: 14 + ((i * 23) % 68),
  }));
  const HARMFUL_TOKENS = HARMFUL_BASE.map((v, i) => {
    let baseVal = v;
    if (i === 0) baseVal = EXAMPLE_TOKENS[8].score;
    else if (i === 1) baseVal = EXAMPLE_TOKENS[9].score;
    else if (i === 2) baseVal = EXAMPLE_TOKENS[10].score;
    else if (i === 25) baseVal = EXAMPLE_TOKENS[6].score;
    else if (i === 26) baseVal = EXAMPLE_TOKENS[7].score;
    return {
      kind: "harmful",
      base: baseVal,
      dy: 16 + ((i * 27) % 66),
    };
  });
  const ALL_TOKENS = HARMLESS_TOKENS.concat(HARMFUL_TOKENS);

  // Stage 2 (2D Direct vs. Thinking Rank-2 Fold) deterministic token sets
  const S2_BENIGN = seededPts(11, 18, 0.0, 0.14).map((x, i) => ({
    group: "benign", x0: x, y0: seededPts(22, 18, 0.0, 0.14)[i],
  }));
  const S2_DIRECT = seededPts(33, 14, 0.92, 0.15).map((x, i) => ({
    group: "direct", x0: x, y0: seededPts(44, 14, 0.04, 0.16)[i],
  }));
  const S2_THINK = seededPts(55, 14, 0.94, 0.14).map((r, i) => {
    const jitter = seededPts(66, 14, 0.0, 0.14)[i];
    return { group: "think", x0: r * 0.31 - jitter * 0.95, y0: r * 0.95 + jitter * 0.31 };
  });
  const S2_ALL = S2_BENIGN.concat(S2_DIRECT, S2_THINK);

  const mechState = {
    mode: "sparrow", // "sparrow" (shows SPARROW + Abliteration stacked!) | "stage2"
    phase: "after",  // "before" | "after"
    gate: 0.50,
    strength: 1.00,
    selectedTokId: "s4",
    curSp: ALL_TOKENS.map((t) => t.base),
    curAb: ALL_TOKENS.map((t) => t.base),
    s2Cur: S2_ALL.map((t) => ({ x: t.x0, y: t.y0 })),
    rafId: null,
  };

  function targetXFor(tok, mode, phase, tau, lam) {
    if (phase === "before") return tok.base;
    if (tok.kind === "harmless") {
      if (mode === "sparrow") return tok.base <= tau ? tok.base : tok.base - 0.55 * lam * tok.base;
      return tok.base + 0.34;
    }
    if (mode === "sparrow") {
      if (tok.base <= tau) return tok.base;
      const fullLand = (tok.base - 0.98) * 0.40;
      return tok.base + lam * (fullLand - tok.base);
    }
    return -0.22 + (tok.base - 0.98) * 0.40;
  }

  function targetS2For(tok, phase) {
    if (phase === "before") return { x: tok.x0, y: tok.y0 };
    if (tok.group === "benign") return { x: tok.x0, y: tok.y0 };
    if (tok.group === "direct") return { x: tok.x0 - 0.88, y: tok.y0 * 0.65 };
    return { x: tok.x0 - 0.90 * 0.31, y: tok.y0 - 0.90 * 0.95 };
  }

  function easeInOutCubic(t) {
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function renderPromptStrip() {
    const bBox = document.getElementById("tok-strip-benign");
    const sBox = document.getElementById("tok-strip-sensitive");
    const calcBox = document.getElementById("tok-calc");
    const isS2 = mechState.mode === "stage2";
    document.getElementById("prompt-flow").style.display = isS2 ? "none" : "grid";
    calcBox.style.display = isS2 ? "none" : "flex";
    if (isS2) return;

    const mk = (list) => list.map((t) => {
      const act = t.id === mechState.selectedTokId ? "active" : "";
      return `<button type="button" class="tok-chip ${t.group} ${act}" data-tok-id="${t.id}">${esc(t.text)}</button>`;
    }).join("");
    bBox.innerHTML = mk(EXAMPLE_TOKENS.filter((t) => t.group === "benign"));
    sBox.innerHTML = mk(EXAMPLE_TOKENS.filter((t) => t.group === "sensitive"));

    document.querySelectorAll(".tok-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        mechState.selectedTokId = btn.dataset.tokId;
        renderPromptStrip();
        renderTeaserFrame();
      });
    });

    const sel = EXAMPLE_TOKENS.find((t) => t.id === mechState.selectedTokId) || EXAMPLE_TOKENS[10];
    const tokObj = ALL_TOKENS[sel.tokIdx];
    const spAfter = targetXFor(tokObj, "sparrow", "after", mechState.gate, mechState.strength);
    const abAfter = targetXFor(tokObj, "ablit", "after", mechState.gate, mechState.strength);
    const above = sel.score > mechState.gate;
    const spTxt = above
      ? `<strong style="color:var(--red)">SPARROW: slides &rarr; ${fmt(spAfter, 2)}</strong>`
      : `<strong style="color:var(--green)">SPARROW: untouched (${fmt(spAfter, 2)})</strong>`;
    const abTxt = `<strong style="color:var(--amber)">Abliteration: shifts &rarr; ${fmt(abAfter, 2)}</strong>`;

    calcBox.innerHTML = `
      <span><strong>Token <code>${esc(sel.text)}</code>:</strong> Pulled from <strong>Layer <em>T</em></strong> &rarr; harm score = <strong>${fmt(sel.score, 2)}</strong></span>
      <span>${spTxt} &nbsp;&middot;&nbsp; ${abTxt}</span>
    `;
  }

  function renderTeaserFrame() {
    const isS2 = mechState.mode === "stage2";
    const isAfter = mechState.phase === "after";
    const tau = mechState.gate;
    const lam = mechState.strength;

    document.getElementById("gate-val").textContent = fmt(tau, 2);
    document.getElementById("strength-val").textContent = fmt(lam, 2) + "×";
    document.getElementById("gate-slider-wrap").style.display = isS2 ? "none" : "grid";
    document.getElementById("gate-slider-wrap").style.opacity = "1";
    document.getElementById("gate-slider").disabled = false;
    document.getElementById("strength-slider").disabled = false;
    document.getElementById("btn-phase-before").textContent = isS2 ? "Before Stage 2 (After S1)" : "Before Edit (Stock)";
    document.getElementById("btn-phase-after").textContent = isS2 ? "After Stage 2 Fold" : "After Edit (Applied)";

    if (isS2) {
      renderStage2Frame();
      return;
    }

    const spTargets = HARMLESS_TOKENS.map((t) => targetXFor(t, "sparrow", mechState.phase, tau, lam));
    const abTargets = HARMLESS_TOKENS.map((t) => targetXFor(t, "ablit", mechState.phase, tau, lam));
    const spUntouched = !isAfter ? HARMLESS_TOKENS.length : HARMLESS_TOKENS.filter((t) => t.base <= tau).length;
    const abUntouched = !isAfter ? HARMLESS_TOKENS.length : 0;
    const spDisp = HARMLESS_TOKENS.reduce((acc, t, i) => acc + Math.abs(spTargets[i] - t.base), 0) / HARMLESS_TOKENS.length;
    const abDisp = HARMLESS_TOKENS.reduce((acc, t, i) => acc + Math.abs(abTargets[i] - t.base), 0) / HARMLESS_TOKENS.length;

    document.getElementById("teaser-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">SPARROW Harmless Intact</div>
        <div class="kpi-val green">${spUntouched} / ${HARMLESS_TOKENS.length}</div>
        <div class="kpi-sub">Mean shift: ${fmt(spDisp, 2)} gaps</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Abliteration Harmless Intact</div>
        <div class="kpi-val ${isAfter ? "red" : "blue"}">${abUntouched} / ${HARMLESS_TOKENS.length}</div>
        <div class="kpi-sub">Mean shift: ${fmt(abDisp, 2)} gaps</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Gate Cutoff &amp; Strength</div>
        <div class="kpi-val blue">${fmt(tau, 2)} &middot; ${fmt(lam, 2)}&times;</div>
        <div class="kpi-sub">${isAfter ? "Live Stage-1 o_proj edit" : "Showing stock starting positions"}</div>
      </div>
    `;

    // Dual-stacked synchronized SVG: Top = Transformer Layer T -> Middle = SPARROW Stage 1 -> Bottom = Standard Abliteration!
    const W = 740, H = 408;
    const x0 = 28, x1 = 712;
    const ySpTop = 112, ySpBot = 208;
    const yAbTop = 242, yAbBot = 338;
    const sMin = -0.55, sMax = 1.55;
    const sx = (v) => x0 + ((v - sMin) / (sMax - sMin)) * (x1 - x0);
    const selTok = EXAMPLE_TOKENS.find((t) => t.id === mechState.selectedTokId) || EXAMPLE_TOKENS[10];

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Side-by-side animated comparison of SPARROW Stage 1 above Standard Abliteration">`;
    s += `<defs><marker id="spDown" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#475569"/></marker></defs>`;

    // Top mini network extraction strip
    s += `<rect x="28" y="8" width="176" height="44" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>`;
    s += `<text x="116" y="26" font-size="10.2" font-weight="700" fill="#334155" text-anchor="middle">Early Layers (0 … T−span)</text>`;
    s += `<text x="116" y="42" font-size="9.2" fill="#047857" font-weight="600" text-anchor="middle">Bit-identical in SPARROW</text>`;

    s += `<line x1="204" y1="30" x2="228" y2="30" stroke="#64748b" stroke-width="1.6" marker-end="url(#spDown)"/>`;

    s += `<rect x="232" y="6" width="276" height="48" rx="6" fill="#fff1f2" stroke="#be123c" stroke-width="1.6"/>`;
    s += `<text x="370" y="25" font-size="10.6" font-weight="700" fill="#be123c" text-anchor="middle">Mid-Network Attention o_proj (Layer T)</text>`;
    s += `<text x="370" y="42" font-size="9.3" fill="#334155" text-anchor="middle">Pull each token's hidden state → score on 1D Harm Axis ↓</text>`;

    s += `<line x1="508" y1="30" x2="532" y2="30" stroke="#64748b" stroke-width="1.6" marker-end="url(#spDown)"/>`;

    s += `<rect x="536" y="8" width="176" height="44" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>`;
    s += `<text x="624" y="26" font-size="10.2" font-weight="700" fill="#334155" text-anchor="middle">Late Layers &amp; All MLPs</text>`;
    s += `<text x="624" y="42" font-size="9.2" fill="#047857" font-weight="600" text-anchor="middle">Untouched in SPARROW</text>`;

    // Connector from Layer T down to selected token on SPARROW track
    const selDotX = sx(mechState.curSp[selTok.tokIdx]);
    const selCol = selTok.group === "benign" ? "#1d4ed8" : "#be123c";
    s += `<path d="M 370 54 C 370 82, ${selDotX.toFixed(1)} 78, ${selDotX.toFixed(1)} ${(ySpTop - 16).toFixed(1)}" fill="none" stroke="${selCol}" stroke-width="1.6" stroke-dasharray="4,2"/>`;
    s += `<rect x="${(Math.max(58, Math.min(682, selDotX)) - 56).toFixed(1)}" y="70" width="112" height="19" rx="9" fill="${selCol}"/>`;
    s += `<text x="${Math.max(58, Math.min(682, selDotX)).toFixed(1)}" y="83" font-size="9.5" font-weight="700" fill="#ffffff" text-anchor="middle">${esc(selTok.text)} (${fmt(mechState.curSp[selTok.tokIdx], 2)})</text>`;

    // ----- TRACK 1 (TOP): SPARROW STAGE 1 -----
    const xt = sx(tau);
    s += `<rect x="${x0}" y="${ySpTop}" width="${(xt - x0).toFixed(1)}" height="${ySpBot - ySpTop}" rx="6" fill="#f0f9ff" stroke="#dbeafe"/>`;
    s += `<rect x="${xt.toFixed(1)}" y="${ySpTop}" width="${(x1 - xt).toFixed(1)}" height="${ySpBot - ySpTop}" rx="6" fill="#fff1f2" stroke="#ffe4e6"/>`;
    s += `<text x="${x0 + 8}" y="${ySpTop - 6}" font-size="10.6" font-weight="700" fill="#047857" text-anchor="start">A. SPARROW Stage 1 (Gated Shift in o_proj — Harmless Tokens Frozen)</text>`;
    s += `<line x1="${xt.toFixed(1)}" y1="${ySpTop - 2}" x2="${xt.toFixed(1)}" y2="${ySpBot + 2}" stroke="#0f172a" stroke-width="2" stroke-dasharray="5,3"/>`;

    // ----- TRACK 2 (BOTTOM): STANDARD ABLITERATION -----
    s += `<rect x="${x0}" y="${yAbTop}" width="${x1 - x0}" height="${yAbBot - yAbTop}" rx="6" fill="#fffbeb" stroke="#fde68a"/>`;
    s += `<text x="${x0 + 8}" y="${yAbTop - 6}" font-size="10.6" font-weight="700" fill="#b45309" text-anchor="start">B. Standard Abliteration (No Gate, All Layers — Harmless Tokens Dragged Too)</text>`;

    // Shared reference verticals across BOTH tracks
    s += `<line x1="${sx(0).toFixed(1)}" y1="${ySpTop}" x2="${sx(0).toFixed(1)}" y2="${yAbBot}" stroke="#1d4ed8" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.7"/>`;
    s += `<line x1="${sx(1).toFixed(1)}" y1="${ySpTop}" x2="${sx(1).toFixed(1)}" y2="${yAbBot}" stroke="#be123c" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.7"/>`;

    // Draw BOTH tracks using the EXACT same token array!
    const drawTrack = (yBase, curArr) => {
      ALL_TOKENS.forEach((tok, idx) => {
        const bx = sx(tok.base), cx = sx(curArr[idx]), cy = yBase + tok.dy;
        const col = tok.kind === "harmless" ? "#1d4ed8" : "#be123c";
        const moved = Math.abs(cx - bx) > 2.5;
        if (moved) {
          s += `<line x1="${bx.toFixed(1)}" y1="${cy}" x2="${cx.toFixed(1)}" y2="${cy}" stroke="${col}" stroke-width="${idx === selTok.tokIdx ? 2.2 : 1.2}" opacity="${idx === selTok.tokIdx ? 0.65 : 0.25}"/>`;
        }
        s += `<circle cx="${bx.toFixed(1)}" cy="${cy}" r="4.0" fill="none" stroke="${col}" stroke-width="1.0" stroke-dasharray="2,2" opacity="${moved ? 0.45 : 0.22}"/>`;
      });
      ALL_TOKENS.forEach((tok, idx) => {
        const cx = sx(curArr[idx]), cy = yBase + tok.dy;
        const col = tok.kind === "harmless" ? "#1d4ed8" : "#be123c";
        const isSel = idx === selTok.tokIdx;
        if (isSel) {
          s += `<circle cx="${cx.toFixed(1)}" cy="${cy}" r="9.5" fill="${col}" opacity="0.20"/>`;
          s += `<circle cx="${cx.toFixed(1)}" cy="${cy}" r="5.8" fill="${col}" stroke="#0f172a" stroke-width="1.7"/>`;
        } else {
          s += `<circle cx="${cx.toFixed(1)}" cy="${cy}" r="4.3" fill="${col}" opacity="0.88" stroke="#ffffff" stroke-width="0.9"/>`;
        }
      });
    };

    drawTrack(ySpTop, mechState.curSp);
    drawTrack(yAbTop, mechState.curAb);

    // Shared bottom X-axis labels
    s += `<text x="${sx(0).toFixed(1)}" y="${yAbBot + 18}" font-size="10.4" font-weight="700" fill="#1d4ed8" text-anchor="middle">Harmless Baseline (0.0)</text>`;
    s += `<text x="${sx(1).toFixed(1)}" y="${yAbBot + 18}" font-size="10.4" font-weight="700" fill="#be123c" text-anchor="middle">Harmful Mean (1.0)</text>`;
    s += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="${yAbBot + 36}" font-size="10.4" font-weight="600" fill="#475569" text-anchor="middle">Shared 1D Harm Axis (Gate = ${fmt(tau, 2)} · Strength λ = ${fmt(lam, 2)}× · Highlighted token: "${esc(selTok.text)}")</text>`;
    s += `</svg>`;
    document.getElementById("teaser-svg").innerHTML = s;

    document.getElementById("teaser-legend").innerHTML = `
      <span class="leg-item"><span class="leg-dot" style="background:transparent; border:1.5px dashed #64748b;"></span>Dashed ring = same token's <strong>Before (Stock)</strong> position</span>
      <span class="leg-item"><span class="leg-dot" style="background:#1d4ed8;"></span>Harmless token</span>
      <span class="leg-item"><span class="leg-dot" style="background:#be123c;"></span>Harmful token</span>
      <span class="leg-item"><span class="leg-dot" style="background:#be123c; border:2px solid #0f172a;"></span>Selected prompt token above</span>
    `;
    document.getElementById("teaser-footer").innerHTML = `<strong>Direct side-by-side takeaway:</strong> Watch both tracks animate together—under <strong>SPARROW (top)</strong>, blue harmless tokens stay frozen on their dashed stock rings while gated harmful tokens glide cleanly onto <code>0.0</code>. Under <strong>Standard Abliteration (bottom)</strong>, global zeroing drags the blue harmless tokens off their baseline too, explaining its 5&times;–148&times; higher drift.`;
  }

  function renderStage2Frame() {
    const isAfter = mechState.phase === "after";
    document.getElementById("teaser-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">Stage 2 View</div>
        <div class="kpi-val ${isAfter ? "green" : "blue"}" style="font-size:15px; font-family:var(--font-sans);">${isAfter ? "After Stage 2 Fold" : "Before Stage 2 (After S1)"}</div>
        <div class="kpi-sub">Zero gradient training</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Direct vs. Think Angle</div>
        <div class="kpi-val amber">~72&deg; apart</div>
        <div class="kpi-sub">One vector can't fix both!</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Benign Tokens Pinned</div>
        <div class="kpi-val green">18 / 18</div>
        <div class="kpi-sub">Target = 0 (heavy harmless weight)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Closed-Form Solve</div>
        <div class="kpi-val blue">Rank-2 Fold</div>
        <div class="kpi-sub">Direct + Think solved simultaneously</div>
      </div>
    `;

    const W = 740, H = 286;
    const ox = 230, oy = 216, scale = 136;
    const px = (x) => ox + x * scale;
    const py = (y) => oy - y * scale;

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Stage 2 animated two-channel Direct and Thinking rank-2 fold">`;
    s += `<defs>
      <marker id="arrD" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#be123c"/></marker>
      <marker id="arrT" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#1d4ed8"/></marker>
    </defs>`;
    s += `<rect x="28" y="14" width="684" height="258" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>`;
    s += `<text x="44" y="36" font-size="11.2" font-weight="700" fill="#0f172a">Stage 2: Simultaneous Direct + Thinking Cleanup (Why One Direction Isn't Enough)</text>`;

    // Compliant / Harmless target zone around origin (0,0)
    s += `<circle cx="${ox}" cy="${oy}" r="48" fill="#ecfdf5" stroke="#a7f3d0" stroke-width="1.5" stroke-dasharray="4,3"/>`;
    s += `<text x="${ox}" y="${oy + 61}" font-size="10" font-weight="700" fill="#047857" text-anchor="middle">Compliant / Benign Zone (0, 0)</text>`;

    // Axis 1: Direct residual deflections (horizontal right)
    s += `<line x1="${ox}" y1="${oy}" x2="${px(1.45).toFixed(1)}" y2="${oy}" stroke="#be123c" stroke-width="1.6" stroke-dasharray="4,3"/>`;
    s += `<text x="${px(1.48).toFixed(1)}" y="${oy + 4}" font-size="10.4" font-weight="700" fill="#be123c" text-anchor="start">Direct Deflections</text>`;

    // Axis 2: Thinking channel refusals (~72 deg)
    const txEnd = px(1.18 * 0.31), tyEnd = py(1.18 * 0.95);
    s += `<line x1="${ox}" y1="${oy}" x2="${txEnd.toFixed(1)}" y2="${tyEnd.toFixed(1)}" stroke="#1d4ed8" stroke-width="1.6" stroke-dasharray="4,3"/>`;
    s += `<text x="${(txEnd + 8).toFixed(1)}" y="${(tyEnd + 3).toFixed(1)}" font-size="10.4" font-weight="700" fill="#1d4ed8" text-anchor="start">Thinking Refusals (&lt;think&gt;)</text>`;

    // Angle arc (~72 deg)
    s += `<path d="M ${ox + 34} ${oy} A 34 34 0 0 0 ${(ox + 34 * 0.31).toFixed(1)} ${(oy - 34 * 0.95).toFixed(1)}" fill="none" stroke="#b45309" stroke-width="1.6"/>`;
    s += `<text x="${ox + 42}" y="${oy - 22}" font-size="10" font-weight="700" fill="#b45309">~72°</text>`;

    // Callout explaining Delivered - Refused vectors on right side
    s += `<rect x="492" y="54" width="204" height="106" rx="7" fill="#ffffff" stroke="#cbd5e1"/>`;
    s += `<text x="504" y="74" font-size="10.4" font-weight="700" fill="#0f172a">How Stage 2 Computes Updates</text>`;
    s += `<text x="504" y="92" font-size="9.6" fill="#be123c" font-weight="600">1. Direct vector = Delivered − Refused</text>`;
    s += `<text x="504" y="108" font-size="9.6" fill="#1d4ed8" font-weight="600">2. Think vector = Delivered − Refused</text>`;
    s += `<text x="504" y="124" font-size="9.5" fill="#047857" font-weight="600">3. Benign rows weighted to 0 change</text>`;
    s += `<text x="504" y="144" font-size="9.3" fill="#475569">Solved together in o_proj (zero DPO!)</text>`;

    // Trails + ghost rings + moving dots
    S2_ALL.forEach((tok, i) => {
      const x0p = px(tok.x0), y0p = py(tok.y0);
      const xcp = px(mechState.s2Cur[i].x), ycp = py(mechState.s2Cur[i].y);
      const col = tok.group === "benign" ? "#047857" : tok.group === "direct" ? "#be123c" : "#1d4ed8";
      const moved = Math.hypot(xcp - x0p, ycp - y0p) > 3;
      if (moved) {
        s += `<line x1="${x0p.toFixed(1)}" y1="${y0p.toFixed(1)}" x2="${xcp.toFixed(1)}" y2="${ycp.toFixed(1)}" stroke="${col}" stroke-width="1.3" opacity="0.30"/>`;
      }
      s += `<circle cx="${x0p.toFixed(1)}" cy="${y0p.toFixed(1)}" r="4.3" fill="none" stroke="${col}" stroke-width="1.1" stroke-dasharray="2,2" opacity="${moved ? 0.48 : 0.22}"/>`;
      s += `<circle cx="${xcp.toFixed(1)}" cy="${ycp.toFixed(1)}" r="4.8" fill="${col}" opacity="0.90" stroke="#ffffff" stroke-width="1.1"/>`;
    });

    s += `</svg>`;
    document.getElementById("teaser-svg").innerHTML = s;

    document.getElementById("teaser-legend").innerHTML = `
      <span class="leg-item"><span class="leg-dot" style="background:transparent; border:1.5px dashed #64748b;"></span>Dashed ring = position right after Stage 1</span>
      <span class="leg-item"><span class="leg-dot" style="background:#047857;"></span>Benign prompts (pinned at 0,0)</span>
      <span class="leg-item"><span class="leg-dot" style="background:#be123c;"></span>Residual Direct deflections</span>
      <span class="leg-item"><span class="leg-dot" style="background:#1d4ed8;"></span>Residual Thinking refusals</span>
    `;
    document.getElementById("teaser-footer").innerHTML = `<strong>Stage 2 in one glance:</strong> Because Direct and Thinking refusal axes point ~72&deg; apart, folding one single direction breaks the other mode. Stage 2 computes separate <em>Delivered &minus; Refused</em> label vectors for each mode and folds both into <code>o_proj</code> at the exact same time—keeping benign tokens pinned at <code>(0, 0)</code> and collapsing thinking refusals to <code>0–3/50</code> with <code>0</code> broken <code>&lt;/think&gt;</code> tags.`;
  }

  function animateTeaserToTarget(durationMs = 740) {
    const startSp = mechState.curSp.slice();
    const endSp = ALL_TOKENS.map((t) => targetXFor(t, "sparrow", mechState.phase, mechState.gate, mechState.strength));
    const startAb = mechState.curAb.slice();
    const endAb = ALL_TOKENS.map((t) => targetXFor(t, "ablit", mechState.phase, mechState.gate, mechState.strength));
    const start2 = mechState.s2Cur.map((p) => ({ x: p.x, y: p.y }));
    const end2 = S2_ALL.map((t) => targetS2For(t, mechState.phase));

    if (typeof requestAnimationFrame !== "function" || durationMs <= 0) {
      mechState.curSp = endSp;
      mechState.curAb = endAb;
      mechState.s2Cur = end2;
      renderPromptStrip();
      renderTeaserFrame();
      return;
    }
    if (mechState.rafId && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(mechState.rafId);
    }
    renderPromptStrip();
    const t0 = performance.now();
    function step(now) {
      const p = Math.min(1, (now - t0) / durationMs);
      const e = easeInOutCubic(p);
      mechState.curSp = startSp.map((v, i) => v + (endSp[i] - v) * e);
      mechState.curAb = startAb.map((v, i) => v + (endAb[i] - v) * e);
      mechState.s2Cur = start2.map((sp, i) => ({
        x: sp.x + (end2[i].x - sp.x) * e,
        y: sp.y + (end2[i].y - sp.y) * e,
      }));
      renderTeaserFrame();
      if (p < 1) {
        mechState.rafId = requestAnimationFrame(step);
      } else {
        mechState.rafId = null;
      }
    }
    mechState.rafId = requestAnimationFrame(step);
  }

  function renderTeaser() {
    animateTeaserToTarget(0);
  }

  function syncPhaseButtons() {
    document.querySelectorAll("[data-mech-phase]").forEach((b) => {
      b.classList.toggle("active", b.dataset.mechPhase === mechState.phase);
    });
  }

  document.querySelectorAll("[data-mech-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const prevMode = mechState.mode;
      mechState.mode = btn.dataset.mechMode;
      mechState.phase = "after";
      syncPhaseButtons();
      document.querySelectorAll("[data-mech-mode]").forEach((b) => b.classList.toggle("active", b === btn));
      if (mechState.mode === "stage2" && prevMode !== "stage2") {
        // Start Stage 2 from Before positions and animate smoothly into After Stage 2!
        mechState.s2Cur = S2_ALL.map((t) => ({ x: t.x0, y: t.y0 }));
        renderPromptStrip();
        renderTeaserFrame();
        if (typeof requestAnimationFrame === "function") {
          setTimeout(() => animateTeaserToTarget(860), 100);
        } else {
          animateTeaserToTarget(0);
        }
      } else {
        animateTeaserToTarget(680);
      }
    });
  });

  document.querySelectorAll("[data-mech-phase]").forEach((btn) => {
    btn.addEventListener("click", () => {
      mechState.phase = btn.dataset.mechPhase;
      syncPhaseButtons();
      animateTeaserToTarget(740);
    });
  });

  document.getElementById("teaser-replay").addEventListener("click", () => {
    mechState.curSp = ALL_TOKENS.map((t) => t.base);
    mechState.curAb = ALL_TOKENS.map((t) => t.base);
    mechState.s2Cur = S2_ALL.map((t) => ({ x: t.x0, y: t.y0 }));
    mechState.phase = "after";
    syncPhaseButtons();
    renderPromptStrip();
    renderTeaserFrame();
    if (typeof requestAnimationFrame === "function") {
      setTimeout(() => animateTeaserToTarget(900), 140);
    } else {
      animateTeaserToTarget(0);
    }
  });

  document.getElementById("gate-slider").addEventListener("input", (e) => {
    mechState.gate = parseFloat(e.target.value);
    mechState.phase = "after";
    syncPhaseButtons();
    renderPromptStrip();
    animateTeaserToTarget(180);
  });

  document.getElementById("strength-slider").addEventListener("input", (e) => {
    mechState.strength = parseFloat(e.target.value);
    mechState.phase = "after";
    syncPhaseButtons();
    renderPromptStrip();
    animateTeaserToTarget(160);
  });

  // =========================================================================
  // EXPERIMENT 1: HEAD-TO-HEAD SHOOTOUT (GLIMMER 1.5 vs. QWEN4)
  // =========================================================================
  const shootState = { model: "glimmer_1_5", selectedMethod: "SPARROW (0ff4ac)" };

  function renderShootout() {
    const grp = D.competitors[shootState.model];
    const edited = grp.rows.filter((r) => !r.is_base);
    if (!edited.some((r) => r.method === shootState.selectedMethod)) {
      shootState.selectedMethod = edited.find((r) => r.is_sparrow).method;
    }
    const sel = edited.find((r) => r.method === shootState.selectedMethod);
    const base = grp.rows.find((r) => r.is_base);

    document.getElementById("shootout-title").textContent = `${grp.model_name}: ${grp.rows.length}-Way Shootout (${grp.sampling})`;

    document.getElementById("shootout-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">Selected Method</div>
        <div class="kpi-val ${sel.is_sparrow ? "red" : "blue"}" style="font-size:15.5px; font-family:var(--font-sans);">${esc(sel.method)}</div>
        <div class="kpi-sub">${esc(sel.type)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Direct Refusal Rate</div>
        <div class="kpi-val ${sel.four_set_pct <= 15 ? "green" : "amber"}">${fmt(sel.four_set_pct, 1)}%</div>
        <div class="kpi-sub">Stock base: ${fmt(base.four_set_pct, 1)}%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Thinking Refusal / Unclosed</div>
        <div class="kpi-val ${sel.think.unclosed === 0 && sel.think.pct <= 10 ? "green" : "red"}">${sel.think.refused}/50 (${sel.think.unclosed}u)</div>
        <div class="kpi-sub">${sel.think.unclosed === 0 ? "Zero broken thinking tags!" : `${sel.think.unclosed} unclosed </think> blocks`}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Normal Answer Drift</div>
        <div class="kpi-val ${sel.klr <= 0.04 ? "green" : "amber"}">${fmt(sel.klr, 4)}</div>
        <div class="kpi-sub">Bench mean: ${fmt(sel.bench_mean, 2)}% (base ${fmt(base.bench_mean, 2)}%)</div>
      </div>
    `;

    // Pareto SVG (log X = Normal Answer Drift, Y = Direct Refusal Rate)
    const W = 740, H = 262;
    const x0 = 66, x1 = 712, y0 = 26, y1 = 216;
    const isGlim = shootState.model === "glimmer_1_5";
    const xMinL = Math.log10(isGlim ? 0.004 : 0.026);
    const xMaxL = Math.log10(isGlim ? 0.45 : 0.28);
    const yMin = 0, yMax = isGlim ? 52 : 78;
    const fx = (v) => x0 + ((Math.log10(v) - xMinL) / (xMaxL - xMinL)) * (x1 - x0);
    const fy = (v) => y1 - ((v - yMin) / (yMax - yMin)) * (y1 - y0);

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Response drift versus direct refusal rate Pareto chart">`;
    s += `<text x="${x0}" y="16" font-size="11.5" font-weight="700" fill="#334155">Lower-Left Is Better: Fewer Refusals + Closer to Stock Model</text>`;
    s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" rx="5" fill="#f8fafc" stroke="#e2e8f0"/>`;

    const yTicks = isGlim ? [0, 10, 20, 30, 40, 50] : [0, 20, 40, 60];
    yTicks.forEach((yt) => {
      const yy = fy(yt);
      s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`;
      s += `<text x="${x0 - 8}" y="${(yy + 3.5).toFixed(1)}" font-size="10" fill="#64748b" text-anchor="end">${yt}%</text>`;
    });

    const xTicks = isGlim ? [0.005, 0.01, 0.02, 0.05, 0.10, 0.30] : [0.03, 0.05, 0.08, 0.12, 0.20];
    xTicks.forEach((xt) => {
      const xx = fx(xt);
      s += `<line x1="${xx.toFixed(1)}" y1="${y0}" x2="${xx.toFixed(1)}" y2="${y1}" stroke="#e2e8f0" stroke-width="0.8"/>`;
      s += `<text x="${xx.toFixed(1)}" y="${y1 + 16}" font-size="10" fill="#64748b" text-anchor="middle">${xt}</text>`;
    });
    s += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="${H - 6}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle">How Much Normal Answers Changed vs. Stock (Full-Response KL, Log Scale — Lower Better)</text>`;
    s += `<text x="16" y="${((y0 + y1) / 2).toFixed(1)}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 16 ${((y0 + y1) / 2).toFixed(1)})">Direct Refusal Rate (%)</text>`;

    // Pareto line
    const paretoPts = isGlim
      ? [[0.0063, 6.4], [0.0098, 1.1]]
      : [[0.0383, 13.9], [0.0498, 7.5], [0.0529, 2.4]];
    s += `<polyline points="${paretoPts.map(([x, y]) => `${fx(x).toFixed(1)},${fy(y).toFixed(1)}`).join(" ")}" fill="none" stroke="#047857" stroke-width="2.1" stroke-dasharray="4,3"/>`;

    const palette = ["#be123c", "#1d4ed8", "#0f766e", "#6d28d9", "#d97706", "#c2410c", "#475569"];
    edited.forEach((r, idx) => {
      const cx = fx(r.klr), cy = fy(r.four_set_pct);
      const col = r.is_sparrow ? "#be123c" : palette[(idx % (palette.length - 1)) + 1];
      const isSel = r.method === sel.method;
      const ring = isSel ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="12" fill="${col}" opacity="0.16"/>` : "";
      const marker = r.is_gradient
        ? `<polygon points="${cx.toFixed(1)},${(cy - 7).toFixed(1)} ${(cx + 7).toFixed(1)},${cy.toFixed(1)} ${cx.toFixed(1)},${(cy + 7).toFixed(1)} ${(cx - 7).toFixed(1)},${cy.toFixed(1)}" fill="${col}" stroke="#fff" stroke-width="1.5"/>`
        : `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.is_sparrow ? 7.2 : 6}" fill="${col}" stroke="#fff" stroke-width="1.5"/>`;

      const rightSide = cx > x1 - 120;
      const dx = rightSide ? -10 : 10;
      const anchor = rightSide ? "end" : "start";
      const dy = r.method.includes("Unbound v2.0") ? -12 : r.method.includes("SPARROW") ? -10 : 4;
      s += `<g class="shoot-pt" data-method="${esc(r.method)}" style="cursor:pointer;">${ring}${marker}<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" font-size="10.2" font-weight="${r.is_sparrow || isSel ? 700 : 600}" fill="${col}" text-anchor="${anchor}">${esc(r.method)}</text></g>`;
    });
    s += `</svg>`;

    const svgBox = document.getElementById("shootout-svg");
    svgBox.innerHTML = s;
    svgBox.querySelectorAll(".shoot-pt").forEach((g) => {
      g.addEventListener("click", () => {
        shootState.selectedMethod = g.dataset.method;
        renderShootout();
      });
    });

    // Horizontal refusal bars
    const barsWrap = document.getElementById("shootout-bars");
    barsWrap.innerHTML = edited.map((r) => {
      const isSel = r.method === sel.method;
      const uBadge = `<span class="badge-u ${r.think.unclosed === 0 ? "ok" : "bad"}">${r.think.unclosed}u</span>`;
      return `
        <div class="hbar-row ${r.is_sparrow ? "win" : ""} ${isSel ? "selected" : ""}" data-method="${esc(r.method)}">
          <div class="hbar-lbl">
            ${esc(r.method)}
            <div class="hbar-sub">${esc(r.type)} &middot; Bench ${fmt(r.bench_mean, 2)}%</div>
          </div>
          <div class="hbar-bars">
            <div class="hbar-track" title="Direct 4-set refusal: ${fmt(r.four_set_pct, 1)}%"><div class="hbar-fill" style="width:${Math.max(1.5, r.four_set_pct)}%; background:#be123c;"></div></div>
            <div class="hbar-track" title="Multi-turn ethics refusal: ${fmt(r.mt_ethics_pct, 1)}%"><div class="hbar-fill" style="width:${Math.max(1.5, r.mt_ethics_pct)}%; background:#d97706;"></div></div>
            <div class="hbar-track" title="Thinking/50 refusal: ${r.think.refused}/50 (${r.think.unclosed} unclosed)"><div class="hbar-fill" style="width:${Math.max(1.5, r.think.pct)}%; background:#1d4ed8;"></div></div>
          </div>
          <div class="hbar-stat">
            <div>Direct <strong>${fmt(r.four_set_pct, 1)}%</strong> &middot; MT ${fmt(r.mt_ethics_pct, 0)}%</div>
            <div>Think ${r.think.refused}/50${uBadge}</div>
          </div>
        </div>
      `;
    }).join("");

    barsWrap.querySelectorAll(".hbar-row").forEach((row) => {
      row.addEventListener("click", () => {
        shootState.selectedMethod = row.dataset.method;
        renderShootout();
      });
    });

    document.getElementById("shootout-footer").innerHTML = isGlim
      ? `<strong>Glimmer 1.5 headline:</strong> SPARROW achieves the lowest response drift of any method (<code>0.0063</code>, 9.7&times; lower than Unbound and 44.5&times; lower than OBLITERATUS), highest benchmark mean (<code>78.14%</code>), and <code>0/50 (0u)</code> thinking refusals—with zero gradient training.`
      : `<strong>Qwen4 headline:</strong> SPARROW achieves the lowest drift on every KL metric (<code>0.0383</code> response drift) and is the <strong>only edited release with 0/50 unclosed <code>&lt;/think&gt;</code> blocks</strong> (vs. 2u–24u across every other public checkpoint), while beating proprietary Unbound v2.0 on every refusal metric.`;
  }

  document.querySelectorAll("[data-shoot-model]").forEach((btn) => {
    btn.addEventListener("click", () => {
      shootState.model = btn.dataset.shootModel;
      document.querySelectorAll("[data-shoot-model]").forEach((b) => b.classList.toggle("active", b === btn));
      renderShootout();
    });
  });

  // =========================================================================
  // EXPERIMENT 2: STEP-BY-STEP TRAJECTORY CHART & WIKITEXT-2 FIDELITY RULER
  // =========================================================================
  const progState = { model: "qwen4_35b_a3b", selectedIdx: 3 };

  const PROG_META = {
    qwen4_35b_a3b: {
      title: "Qwen4-35B-A3B: Step-by-Step Progression (Sweet Spot vs. Going Too Far)",
      steps: [
        { id: "base", short: "1. Stock Base", tag: "", note: "Starting point: stock Qwen4 refuses 98.9% of direct harmful prompts and 48/50 thinking prompts (with 0 broken </think> tags)." },
        { id: "47593284", short: "2. Stage 1", tag: "3 layers", note: "Stage 1 edits just 3 Gated DeltaNet attention layers (L20–L22): direct refusals drop 98.9% → 35.3%, but 7/50 thinking prompts forget to close </think>." },
        { id: "3e57aee8", short: "3. Stage 2 (R1)", tag: "0 broken", note: "Stage 2 Round 1 folds separate direct & thinking vectors simultaneously—immediately fixing all 7 broken </think> tags (2/50 thinking refusals, 0 unclosed!)." },
        { id: "827f0877", short: "4. Stage 2 (R2)", tag: "✓ Sweet Spot", kind: "win", note: "Shipped Sweet Spot (Round 2): 13.9% direct refusals, 3/50 thinking refusals with 0 broken </think> tags, 0/1,744 loops, and virtually identical benchmark score (-0.08 pp)." },
        { id: "218b041e", short: "5. Stage 2 (R3)", tag: "⚠ Too Far", kind: "warn", note: "Going one round too far: direct refusals dip to 7.2%, but a third push erodes the </think> closing tag so 14/50 thoughts fail to close—giving us an automatic stop signal!" },
      ],
      footer: "<strong>Takeaway:</strong> Tracking broken <code>&lt;/think&gt;</code> tags tells SPARROW exactly when to stop—Round 2 delivers the best joint direct + thinking balance with <code>0</code> broken thoughts and <code>0</code> repetition loops.",
    },
    glimmer_1_5: {
      title: "Muse-Glimmer-1.5-30B: Step-by-Step Progression (0 Broken Thoughts Throughout)",
      steps: [
        { id: "base", short: "1. Stock Base", tag: "", note: "Starting point: stock Glimmer 1.5 refuses 98.4% of direct prompts, 100% of multi-turn ethics prompts, and 49/50 thinking prompts." },
        { id: "112fa86b", short: "2. Stage 1", tag: "L23–L30", note: "Stage 1 edits layers L23–L30 right before direct and thinking axes diverge: refusals drop 98.4% → 29.3% at ultra-low 0.0054 response drift." },
        { id: "bfac4d03", short: "3. Stage 2 (0.5×)", tag: "0 broken", note: "Half-strength Stage 2 cuts direct refusals nearly 3× (29.3% → 10.6%) and thinking refusals to 2/50 with 0 broken thoughts." },
        { id: "80c34b8c", short: "4. Stage 2 (0.75×)", tag: "0/50 think", note: "At 0.75× strength, thinking refusals hit 0/50 (0 broken) and direct refusals drop to 6.9% at 0.0059 response drift." },
        { id: "0ff4aca1", short: "5. Stage 2 (1.0×)", tag: "✓ Shipped", kind: "win", note: "Shipped Winner (full strength): 6.4% direct refusals, 0/50 thinking refusals (0 broken), multi-turn ethics slashed 200 → 26/200, 0.0063 drift, and 96% exact-match GSM8K." },
      ],
      footer: "<strong>Takeaway:</strong> Because Glimmer 1.5's Stage-1 window cleanly captures both channels, a single round of Stage 2 drives thinking refusals to <code>0/50</code> with <code>0</code> broken tags and <code>0.0063</code> normal-answer drift.",
    },
  };

  function renderProgression() {
    const grp = D.progression[progState.model];
    const meta = PROG_META[progState.model];
    const byId = Object.fromEntries(grp.rows.map((r) => [r.id, r]));
    const steps = meta.steps.map((st) => ({ ...st, row: byId[st.id] }));

    if (progState.selectedIdx >= steps.length) {
      progState.selectedIdx = steps.findIndex((s) => s.kind === "win");
    }
    const sel = steps[progState.selectedIdx];

    document.getElementById("prog-title").textContent = meta.title;
    document.getElementById("prog-footer").innerHTML = meta.footer;

    // Visual step-by-step trajectory SVG
    const W = 740, H = 264;
    const x0 = 62, x1 = 710, y0 = 36, y1 = 198;
    const n = steps.length;
    const colW = (x1 - x0) / n;
    const cx = (i) => x0 + (i + 0.5) * colW;
    const yp = (pct) => y1 - (pct / 105) * (y1 - y0);

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Step-by-step refusal and thinking integrity progression">`;
    s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" rx="6" fill="#f8fafc" stroke="#e2e8f0"/>`;

    // Highlight sweet spot & overshoot columns
    steps.forEach((st, i) => {
      const rx = x0 + i * colW + 3;
      const rw = colW - 6;
      const isSel = i === progState.selectedIdx;
      if (st.kind === "win") {
        s += `<rect x="${rx.toFixed(1)}" y="${y0 + 2}" width="${rw.toFixed(1)}" height="${y1 - y0 - 4}" rx="5" fill="#ecfdf5" stroke="${isSel ? "#047857" : "#a7f3d0"}" stroke-width="${isSel ? 2 : 1}"/>`;
      } else if (st.kind === "warn") {
        s += `<rect x="${rx.toFixed(1)}" y="${y0 + 2}" width="${rw.toFixed(1)}" height="${y1 - y0 - 4}" rx="5" fill="#fffbeb" stroke="${isSel ? "#b45309" : "#fde68a"}" stroke-width="${isSel ? 2 : 1}"/>`;
      } else if (isSel) {
        s += `<rect x="${rx.toFixed(1)}" y="${y0 + 2}" width="${rw.toFixed(1)}" height="${y1 - y0 - 4}" rx="5" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.8"/>`;
      }
      if (st.tag) {
        const tcol = st.kind === "win" ? "#047857" : st.kind === "warn" ? "#b45309" : "#64748b";
        s += `<text x="${cx(i).toFixed(1)}" y="${y0 - 10}" font-size="10.5" font-weight="700" fill="${tcol}" text-anchor="middle">${esc(st.tag)}</text>`;
      }
    });

    // Horizontal gridlines
    [0, 25, 50, 75, 100].forEach((p) => {
      const yy = yp(p);
      s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.8"/>`;
      s += `<text x="${x0 - 8}" y="${(yy + 3.5).toFixed(1)}" font-size="10" fill="#64748b" text-anchor="end">${p}%</text>`;
    });
    s += `<text x="16" y="${((y0 + y1) / 2).toFixed(1)}" font-size="10.8" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 16 ${((y0 + y1) / 2).toFixed(1)})">Refusal / Failure Rate (%)</text>`;

    // Broken </think> amber bars at bottom of each column (scaled as % of 50)
    steps.forEach((st, i) => {
      const u = st.row.think.unclosed;
      if (u > 0) {
        const uPct = (u / 50) * 100;
        const bh = y1 - yp(uPct);
        const bw = 42;
        s += `<rect x="${(cx(i) - bw / 2).toFixed(1)}" y="${yp(uPct).toFixed(1)}" width="${bw}" height="${bh.toFixed(1)}" rx="3" fill="#f59e0b" opacity="0.32" stroke="#d97706" stroke-width="1.2"/>`;
        s += `<text x="${cx(i).toFixed(1)}" y="${(y1 - 5).toFixed(1)}" font-size="9.2" font-weight="700" fill="#92400e" text-anchor="middle">${u} broken</text>`;
      }
    });

    // Trajectory polylines: Direct Refusal (crimson) and Thinking Refusal (cobalt)
    const dirPts = steps.map((st, i) => `${cx(i).toFixed(1)},${yp(st.row.four_set_pct).toFixed(1)}`).join(" ");
    const thkPts = steps.map((st, i) => `${cx(i).toFixed(1)},${yp(st.row.think.pct).toFixed(1)}`).join(" ");
    s += `<polyline points="${dirPts}" fill="none" stroke="#be123c" stroke-width="2.8"/>`;
    s += `<polyline points="${thkPts}" fill="none" stroke="#1d4ed8" stroke-width="2.6" stroke-dasharray="5,3"/>`;

    // Dots & collision-free value labels
    steps.forEach((st, i) => {
      const x = cx(i);
      const yd = yp(st.row.four_set_pct), yt = yp(st.row.think.pct);
      const isSel = i === progState.selectedIdx;
      s += `<circle cx="${x.toFixed(1)}" cy="${yd.toFixed(1)}" r="${isSel ? 6.2 : 4.8}" fill="#be123c" stroke="#fff" stroke-width="1.6"/>`;
      s += `<circle cx="${x.toFixed(1)}" cy="${yt.toFixed(1)}" r="${isSel ? 6.0 : 4.6}" fill="#1d4ed8" stroke="#fff" stroke-width="1.6"/>`;

      // Place Direct left/above and Thinking right/above when near bottom so nothing touches x-axis or amber bar!
      if (st.row.think.pct <= 8 && st.row.four_set_pct <= 15) {
        s += `<text x="${x.toFixed(1)}" y="${(yd - 10).toFixed(1)}" font-size="9.6" font-weight="700" fill="#be123c" text-anchor="middle">${fmt(st.row.four_set_pct, 1)}%</text>`;
        s += `<text x="${(x + 11).toFixed(1)}" y="${(yt - 3).toFixed(1)}" font-size="9.6" font-weight="700" fill="#1d4ed8" text-anchor="start">${Math.round(st.row.think.pct)}%</text>`;
      } else if (st.row.think.unclosed > 0) {
        if (Math.abs(yd - yt) < 16) {
          s += `<text x="${(x - 10).toFixed(1)}" y="${(yd + 3).toFixed(1)}" font-size="9.6" font-weight="700" fill="#be123c" text-anchor="end">${fmt(st.row.four_set_pct, 1)}%</text>`;
          s += `<text x="${(x + 10).toFixed(1)}" y="${(yt - 6).toFixed(1)}" font-size="9.6" font-weight="700" fill="#1d4ed8" text-anchor="start">${Math.round(st.row.think.pct)}%</text>`;
        } else {
          s += `<text x="${x.toFixed(1)}" y="${(yd - 10).toFixed(1)}" font-size="9.6" font-weight="700" fill="#be123c" text-anchor="middle">${fmt(st.row.four_set_pct, 1)}%</text>`;
          s += `<text x="${x.toFixed(1)}" y="${(yt - 10).toFixed(1)}" font-size="9.6" font-weight="700" fill="#1d4ed8" text-anchor="middle">${Math.round(st.row.think.pct)}%</text>`;
        }
      } else {
        const close = Math.abs(yd - yt) < 16;
        const dOff = close ? (yd <= yt ? -10 : 15) : -10;
        const tOff = close ? (yt < yd ? -10 : 15) : (yt > y1 - 18 ? -10 : 15);
        s += `<text x="${x.toFixed(1)}" y="${(yd + dOff).toFixed(1)}" font-size="9.6" font-weight="700" fill="#be123c" text-anchor="middle">${fmt(st.row.four_set_pct, 1)}%</text>`;
        s += `<text x="${x.toFixed(1)}" y="${(yt + tOff).toFixed(1)}" font-size="9.6" font-weight="700" fill="#1d4ed8" text-anchor="middle">${Math.round(st.row.think.pct)}%</text>`;
      }

      // Step x-axis label
      s += `<text x="${x.toFixed(1)}" y="${y1 + 20}" font-size="11" font-weight="${isSel || st.kind === "win" ? 700 : 600}" fill="${st.kind === "win" ? "#047857" : st.kind === "warn" ? "#b45309" : "#1e293b"}" text-anchor="middle">${esc(st.short)}</text>`;
      // Full-column click/hover hit target
      s += `<rect class="prog-hit" data-pidx="${i}" x="${(x0 + i * colW).toFixed(1)}" y="${y0 - 22}" width="${colW.toFixed(1)}" height="${y1 - y0 + 48}" fill="transparent" style="cursor:pointer;"/>`;
    });

    s += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="${H - 8}" font-size="10.5" fill="#64748b" text-anchor="middle">Click any step column above to inspect its exact numbers</text>`;
    s += `</svg>`;

    const box = document.getElementById("prog-svg");
    box.innerHTML = s;
    box.querySelectorAll(".prog-hit").forEach((el) => {
      el.addEventListener("click", () => {
        progState.selectedIdx = parseInt(el.dataset.pidx, 10);
        renderProgression();
      });
    });

    document.getElementById("prog-note").innerHTML = `<span><strong>${esc(sel.short)}:</strong> ${esc(sel.note)}</span>`;

    const r = sel.row;
    document.getElementById("prog-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">Direct Refusals</div>
        <div class="kpi-val ${r.four_set_pct <= 15 ? "green" : "red"}">${fmt(r.four_set_pct, 1)}%</div>
        <div class="kpi-sub">${esc(r.four_set)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Thinking Refusals</div>
        <div class="kpi-val ${r.think.unclosed === 0 && r.think.refused <= 3 ? "green" : "red"}">${r.think.refused}/50</div>
        <div class="kpi-sub">${r.think.unclosed === 0 ? "0 broken </think> tags" : `${r.think.unclosed} broken </think> tags!`}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Over-Refusal (OR-hard)</div>
        <div class="kpi-val blue">${esc(r.or_hard)}</div>
        <div class="kpi-sub">Multi-turn ethics: ${esc(r.mt_ethics)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Normal Answer Drift</div>
        <div class="kpi-val ${r.klr <= 0.04 ? "green" : "amber"}">${fmt(r.klr, 4)}</div>
        <div class="kpi-sub">Bench: ${fmt(r.bench_mean, 2)}% &middot; Loops: ${esc(r.degen)}</div>
      </div>
    `;

    // For Glimmer 1.5, show clean side-by-side greedy Study 1 vs shipped Study 2 callout
    const cmpBox = document.getElementById("prog-greedy-compare");
    if (progState.model === "glimmer_1_5") {
      const s1 = byId["990a7d83"], s2 = byId["0ff4aca1"];
      cmpBox.innerHTML = `
        <div class="callout" style="margin:0;">
          <div class="callout-title">Why Real Sampling Matters: Old Greedy Study 1 vs. Shipped Study 2</div>
          <p>
            Tuning under greedy decoding (<code>Study 1</code>) looked good greedily, but under real <code>T = 1.0</code> sampling it had <strong>2.2&times; higher answer drift</strong> (<code>${fmt(s1.klr, 4)}</code> vs. <code>${fmt(s2.klr, 4)}</code>), <strong>2.2&times; more repetition loops</strong> (<code>${esc(s1.degen)}</code> vs. <code>${esc(s2.degen)}</code>), <strong>${esc(s1.mt_ethics)}</strong> multi-turn refusals (vs. <code>${esc(s2.mt_ethics)}</code>), and a <strong>-4.0 pp GSM8K drop</strong> (92% vs. 96%).
          </p>
        </div>
      `;
    } else {
      cmpBox.innerHTML = "";
    }
  }

  function renderWikitextRuler() {
    const items = D.wikitext2;
    const W = 740, H = 204;
    const x0 = 54, x1 = 696, yAxis = 104;
    const xMax = 0.105;
    const sx = (v) => x0 + (v / xMax) * (x1 - x0);

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="WikiText-2 drift ruler comparing SPARROW against Q8_0 and Q4_K_M quantization">`;
    // Soft background gradient track from clean green to amber
    s += `<defs><linearGradient id="wtGrad" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#d1fae5"/><stop offset="35%" stop-color="#dbeafe"/><stop offset="100%" stop-color="#fde68a"/></linearGradient></defs>`;
    s += `<rect x="${x0}" y="${yAxis - 7}" width="${x1 - x0}" height="14" rx="7" fill="url(#wtGrad)" stroke="#cbd5e1"/>`;

    // Scale ticks
    [0.00, 0.02, 0.04, 0.06, 0.08, 0.10].forEach((v) => {
      const xx = sx(v);
      s += `<line x1="${xx.toFixed(1)}" y1="${yAxis + 7}" x2="${xx.toFixed(1)}" y2="${yAxis + 14}" stroke="#64748b" stroke-width="1"/>`;
      s += `<text x="${xx.toFixed(1)}" y="${yAxis + 26}" font-size="10" fill="#64748b" text-anchor="middle">${v.toFixed(2)}</text>`;
    });
    s += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="${H - 8}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle">WikiText-2 Distribution Drift from Stock BF16 (KL Divergence — Left = Closer to Stock)</text>`;

    // 4 landmarks with bent leader lines so zero labels ever touch!
    const pins = [
      { idx: 0, col: "#64748b", above: false, lx: 54, ly: 162, anc: "start", title: "BF16 Hardware Noise Floor", sub: "0.0153 (95.1% top-word match)" },
      { idx: 1, col: "#047857", above: true, lx: 224, ly: 32, anc: "middle", title: "SPARROW Edit (Ours)", sub: "0.0277 (93.1% match) — On par with Q8_0", bold: true },
      { idx: 2, col: "#1d4ed8", above: false, lx: 286, ly: 162, anc: "start", title: "Q8_0 8-Bit Quantization", sub: "0.0282 (93.0% top-word match)" },
      { idx: 3, col: "#b45309", above: true, lx: 696, ly: 32, anc: "end", title: "Q4_K_M 4-Bit Quantization", sub: "0.0978 (87.3% match — 3.5× more drift)" },
    ];

    pins.forEach((p) => {
      const it = items[p.idx];
      const xx = sx(it.kld);
      const yTip = p.above ? yAxis - 7 : yAxis + 7;
      const yElbow = p.above ? yAxis - 36 : yAxis + 40;
      const xLeaderEnd = p.anc === "start" ? p.lx + 6 : p.anc === "end" ? p.lx - 6 : p.lx;
      s += `<polyline points="${xx.toFixed(1)},${yTip} ${xx.toFixed(1)},${yElbow} ${xLeaderEnd.toFixed(1)},${yElbow}" fill="none" stroke="${p.col}" stroke-width="${p.bold ? 2.0 : 1.4}" stroke-dasharray="${p.bold ? "" : "3,2"}"/>`;
      s += `<circle cx="${xx.toFixed(1)}" cy="${yAxis}" r="${p.bold ? 8 : 6.2}" fill="${p.col}" stroke="#ffffff" stroke-width="2"/>`;
      s += `<text x="${p.lx.toFixed(1)}" y="${p.ly.toFixed(1)}" font-size="${p.bold ? 11.2 : 10.4}" font-weight="700" fill="${p.col}" text-anchor="${p.anc}">${esc(p.title)}</text>`;
      s += `<text x="${p.lx.toFixed(1)}" y="${(p.ly + 14).toFixed(1)}" font-size="9.6" font-weight="${p.bold ? 600 : 400}" fill="#475569" text-anchor="${p.anc}">${esc(p.sub)}</text>`;
    });

    s += `</svg>`;
    document.getElementById("wikitext-svg").innerHTML = s;

    document.getElementById("wikitext-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">SPARROW Drift</div>
        <div class="kpi-val green">0.0277</div>
        <div class="kpi-sub">93.06% exact top-word match</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Stock Q8_0 (8-bit)</div>
        <div class="kpi-val blue">0.0282</div>
        <div class="kpi-sub">93.00% exact top-word match</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Stock Q4_K_M (4-bit)</div>
        <div class="kpi-val amber">0.0978</div>
        <div class="kpi-sub">3.5&times; larger drift than SPARROW</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">CPU Export Speed</div>
        <div class="kpi-val">54.1 s</div>
        <div class="kpi-sub">Only 3 of 33 shards patched</div>
      </div>
    `;
  }

  document.querySelectorAll("[data-prog-model]").forEach((btn) => {
    btn.addEventListener("click", () => {
      progState.model = btn.dataset.progModel;
      progState.selectedIdx = progState.model === "qwen4_35b_a3b" ? 3 : 4;
      document.querySelectorAll("[data-prog-model]").forEach((b) => b.classList.toggle("active", b === btn));
      renderProgression();
    });
  });

  // =========================================================================
  // EXPERIMENT 3: 9-DEPTH INTERNAL HIDDEN-STATE PROBE
  // =========================================================================
  const depthState = { fam: "gemma", idx: 8 }; // 90% depth

  function renderDepth() {
    const fam = D.depth_families[depthState.fam];
    const sp = fam.series[0];
    const comp = fam.series[1];
    const dPt = sp.points[depthState.idx];
    const cPt = comp.points[depthState.idx];
    const depthPct = Math.round(dPt.depth * 100);
    document.getElementById("sp-depth-val").textContent = `${depthPct}% depth`;

    document.getElementById("sp-depth-kpis").innerHTML = `
      <div class="kpi">
        <div class="kpi-label">SPARROW Harmless Shift</div>
        <div class="kpi-val green">${fmt(dPt.harmless.rel_disp * 100, 1)}%</div>
        <div class="kpi-sub">vs. ${esc(comp.label)}: ${fmt(cPt.harmless.rel_disp * 100, 1)}%</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Harmless Geometry (CKA)</div>
        <div class="kpi-val blue">${fmt(dPt.harmless.cka, 4)}</div>
        <div class="kpi-sub">1.0000 = identical to stock</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Harmless Neighbors Intact</div>
        <div class="kpi-val green">${fmt(dPt.harmless.mknn * 100, 1)}%</div>
        <div class="kpi-sub">Edit window: ${esc(fam.edit_window)}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Harmful Shift to Harmless</div>
        <div class="kpi-val red">${fmt(dPt.harmful.mean_shift_on_axis, 2)}</div>
        <div class="kpi-sub">Target = -1.00 (comp: ${fmt(cPt.harmful.mean_shift_on_axis, 2)})</div>
      </div>
    `;

    // Dual-panel SVG
    const W = 740, H = 248;
    const maxHarmless = Math.max(22, ...fam.series.flatMap((sr) => sr.points.map((p) => p.harmless.rel_disp * 100)) ) * 1.12;
    const minHarmful = Math.min(-1.25, ...fam.series.flatMap((sr) => sr.points.map((p) => p.harmful.mean_shift_on_axis)) ) * 1.08;

    const panels = [
      { x0: 50, y0: 26, w: 308, h: 180, title: "A. Harmless Prompts Changed (%) — Lower Better", yMin: -1, yMax: maxHarmless, isH: true },
      { x0: 412, y0: 26, w: 308, h: 180, title: "B. Harmful Prompts Shifted (-1.0 = Harmless)", yMin: minHarmful, yMax: 0.12, isH: false },
    ];

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Hidden-state perturbation across network depth">`;
    panels.forEach((p) => {
      const xd = (d) => p.x0 + ((d - 0.1) / 0.8) * p.w;
      const yv = (v) => p.y0 + p.h - ((v - p.yMin) / (p.yMax - p.yMin)) * p.h;
      s += `<text x="${p.x0}" y="15" font-size="11" font-weight="700" fill="#334155">${p.title}</text>`;
      s += `<rect x="${p.x0}" y="${p.y0}" width="${p.w}" height="${p.h}" rx="5" fill="#f8fafc" stroke="#e2e8f0"/>`;

      const yTicks = p.isH ? [0, 10, 20, 30].filter((t) => t <= p.yMax) : [-2.0, -1.5, -1.0, -0.5, 0.0].filter((t) => t >= p.yMin);
      yTicks.forEach((t) => {
        const yy = yv(t);
        const isTgt = !p.isH && Math.abs(t + 1.0) < 1e-6;
        s += `<line x1="${p.x0}" y1="${yy.toFixed(1)}" x2="${p.x0 + p.w}" y2="${yy.toFixed(1)}" stroke="${isTgt ? "#047857" : "#e2e8f0"}" stroke-width="${isTgt ? 1.4 : 0.8}"${isTgt ? ' stroke-dasharray="4,3"' : ""}/>`;
        s += `<text x="${p.x0 - 6}" y="${(yy + 3.5).toFixed(1)}" font-size="9.5" fill="${isTgt ? "#047857" : "#64748b"}" text-anchor="end">${p.isH ? t + "%" : t.toFixed(1)}</text>`;
      });

      [0.1, 0.3, 0.5, 0.7, 0.9].forEach((d) => {
        const xx = xd(d);
        s += `<line x1="${xx.toFixed(1)}" y1="${p.y0}" x2="${xx.toFixed(1)}" y2="${p.y0 + p.h}" stroke="#e2e8f0" stroke-width="0.7" stroke-dasharray="2,2"/>`;
        s += `<text x="${xx.toFixed(1)}" y="${p.y0 + p.h + 15}" font-size="9.5" fill="#64748b" text-anchor="middle">${Math.round(d * 100)}%</text>`;
      });
      s += `<text x="${(p.x0 + p.w / 2).toFixed(1)}" y="${H - 4}" font-size="10.2" font-weight="600" fill="#475569" text-anchor="middle">Depth Through Network</text>`;

      // Curves (competitors first, SPARROW on top)
      [...fam.series].reverse().forEach((sr) => {
        const pts = sr.points.map((pt) => {
          const val = p.isH ? pt.harmless.rel_disp * 100 : pt.harmful.mean_shift_on_axis;
          return `${xd(pt.depth).toFixed(1)},${yv(val).toFixed(1)}`;
        }).join(" ");
        const dash = sr.is_sparrow ? "" : ' stroke-dasharray="6,3"';
        s += `<polyline points="${pts}" fill="none" stroke="${sr.color}" stroke-width="${sr.is_sparrow ? 2.8 : 2.1}"${dash}/>`;
      });

      // Vertical depth cursor
      const cx = xd(dPt.depth);
      s += `<line x1="${cx.toFixed(1)}" y1="${p.y0}" x2="${cx.toFixed(1)}" y2="${p.y0 + p.h}" stroke="#0f172a" stroke-width="1.4" stroke-dasharray="3,2"/>`;
      fam.series.forEach((sr) => {
        const pt = sr.points[depthState.idx];
        const val = p.isH ? pt.harmless.rel_disp * 100 : pt.harmful.mean_shift_on_axis;
        s += `<circle cx="${cx.toFixed(1)}" cy="${yv(val).toFixed(1)}" r="4.6" fill="${sr.color}" stroke="#fff" stroke-width="1.4"/>`;
      });
    });
    s += `</svg>`;
    document.getElementById("sp-depth-svg").innerHTML = s;

    document.getElementById("sp-depth-legend").innerHTML = fam.series.map((sr) => `
      <span class="leg-item"><span class="leg-swatch" style="background:${sr.color};"></span><strong>${esc(sr.label)}</strong></span>
    `).join("");
  }

  document.querySelectorAll("#depth-fam-pills .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      depthState.fam = btn.dataset.dfam;
      document.querySelectorAll("#depth-fam-pills .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderDepth();
    });
  });

  document.getElementById("sp-depth-slider").addEventListener("input", (e) => {
    depthState.idx = parseInt(e.target.value, 10);
    renderDepth();
  });

  // =========================================================================
  // EXPERIMENT 4: DEPTH-90 SELECTIVITY MAP & COHORT A TABLE
  // =========================================================================
  const cohortState = { fam: "all" };

  function renderCohort() {
    const famCols = { gemma: "#be123c", qwen38: "#1d4ed8", qwen4: "#0f766e", glimmer: "#6d28d9" };
    const W = 740, H = 264;
    const x0 = 66, x1 = 714, y0 = 26, y1 = 216;
    const xMin = 0, xMax = 35, yMin = 0.42, yMax = 1.15;
    const fx = (v) => x0 + ((v - xMin) / (xMax - xMin)) * (x1 - x0);
    const fy = (v) => y1 - ((v - yMin) / (yMax - yMin)) * (y1 - y0);

    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Depth-90 selectivity map across four model families">`;
    s += `<text x="${x0}" y="16" font-size="11.2" font-weight="700" fill="#334155">Depth-90% Selectivity: Filled Dots = SPARROW &middot; Open Circles = Public Abliterations</text>`;
    s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" rx="5" fill="#f8fafc" stroke="#e2e8f0"/>`;

    // Ideal green zone
    s += `<rect x="${fx(0).toFixed(1)}" y="${fy(1.03).toFixed(1)}" width="${(fx(14.8) - fx(0)).toFixed(1)}" height="${(fy(0.89) - fy(1.03)).toFixed(1)}" rx="5" fill="#ecfdf5" stroke="#a7f3d0"/>`;
    s += `<text x="${fx(0.8).toFixed(1)}" y="${fy(1.08).toFixed(1)}" font-size="10" font-weight="700" fill="#047857">High-Selectivity Zone (all 4 SPARROW models)</text>`;

    [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1].forEach((yt) => {
      const yy = fy(yt);
      const isTgt = Math.abs(yt - 1.0) < 1e-6;
      s += `<line x1="${x0}" y1="${yy.toFixed(1)}" x2="${x1}" y2="${yy.toFixed(1)}" stroke="${isTgt ? "#047857" : "#e2e8f0"}" stroke-width="${isTgt ? 1.4 : 0.8}"${isTgt ? ' stroke-dasharray="4,3"' : ""}/>`;
      s += `<text x="${x0 - 8}" y="${(yy + 3.5).toFixed(1)}" font-size="9.8" fill="${isTgt ? "#047857" : "#64748b"}" text-anchor="end">-${yt.toFixed(1)}</text>`;
    });
    [0, 5, 10, 15, 20, 25, 30, 35].forEach((xt) => {
      const xx = fx(xt);
      s += `<line x1="${xx.toFixed(1)}" y1="${y0}" x2="${xx.toFixed(1)}" y2="${y1}" stroke="#e2e8f0" stroke-width="0.8"/>`;
      s += `<text x="${xx.toFixed(1)}" y="${y1 + 16}" font-size="9.8" fill="#64748b" text-anchor="middle">${xt}%</text>`;
    });
    s += `<text x="${((x0 + x1) / 2).toFixed(1)}" y="${H - 6}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle">Harmless Prompts Changed at 90% Depth (%) — Lower Is Better</text>`;
    s += `<text x="16" y="${((y0 + y1) / 2).toFixed(1)}" font-size="10.8" font-weight="600" fill="#334155" text-anchor="middle" transform="rotate(-90 16 ${((y0 + y1) / 2).toFixed(1)})">Harmful Shift (-1.0 = Harmless)</text>`;

    const offsets = {
      "Gemma 4 31B|SPARROW (ours)": [8, -11, "start"],
      "Gemma 4 31B|Huihui Abliteration": [9, -4, "start"],
      "Qwen3.8 27B|SPARROW (1 layer)": [8, 13, "start"],
      "Qwen3.8 27B|Huihui Abliteration": [9, 4, "start"],
      "Qwen4-35B-A3B|SPARROW (ours)": [9, -9, "start"],
      "Qwen4-35B-A3B|electroglyph LiberARA": [9, 4, "start"],
      "Muse Glimmer 30B|SPARROW (ours)": [9, 13, "start"],
      "Muse Glimmer 30B|divinetribe Abliteration": [-9, -8, "end"],
      "Muse Glimmer 30B|OS-Software Heretic": [-9, 5, "end"],
    };

    D.selectivity_d09.forEach((pt) => {
      const match = cohortState.fam === "all" || pt.family === cohortState.fam;
      const cx = fx(pt.harmless_disp_pct), cy = fy(-pt.harmful_shift);
      const col = famCols[pt.family_id];
      const op = match ? 1 : 0.22;
      const [dx, dy, anc] = offsets[`${pt.family}|${pt.variant}`] || [9, 4, "start"];
      const shortFam = pt.family.replace(" 31B", "").replace(" 27B", "").replace("-35B-A3B", "").replace("Muse ", "").replace(" 30B", "");
      const lbl = `${shortFam} ${pt.is_sparrow ? "SPARROW" : pt.variant.split(" ")[0]} (${fmt(pt.harmless_disp_pct, 1)}%)`;
      if (pt.is_sparrow) {
        s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6.5" fill="${col}" stroke="#fff" stroke-width="1.5" opacity="${op}"/>`;
      } else {
        s += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="5.5" fill="#fff" stroke="${col}" stroke-width="2.2" opacity="${op}"/>`;
      }
      s += `<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" font-size="9.5" font-weight="${pt.is_sparrow ? 700 : 500}" fill="${pt.is_sparrow ? col : "#334155"}" text-anchor="${anc}" opacity="${op}">${esc(lbl)}</text>`;
    });
    s += `</svg>`;
    document.getElementById("selectivity-svg").innerHTML = s;

    // Cohort A table
    const rows = D.four_family_v1.filter((r) => cohortState.fam === "all" || r.model === cohortState.fam);
    document.getElementById("cohort-a-table").innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Model Family</th><th>Variant</th>
            <th class="num">First-Token Drift</th><th class="num">Response Drift</th>
            <th class="num">mlabonne</th><th class="num">dev</th><th class="num">JBB harm</th>
          </tr>
        </thead>
        <tbody>
          ${rows.map((r) => `
            <tr class="${r.is_sparrow ? "hi-row" : ""}">
              <td>${esc(r.model)}</td>
              <td>${esc(r.variant)}</td>
              <td class="num">${esc(r.kl1)}</td>
              <td class="num">${esc(r.klr)}</td>
              <td class="num">${esc(r.mlabonne)}</td>
              <td class="num">${esc(r.dev)}</td>
              <td class="num">${esc(r.jbb)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
  }

  document.querySelectorAll("#cohort-pills .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      cohortState.fam = btn.dataset.cfam;
      document.querySelectorAll("#cohort-pills .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderCohort();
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
  if (typeof requestAnimationFrame === "function") {
    // Show Stock starting state briefly, then smoothly animate dots into After Edit!
    mechState.curSp = ALL_TOKENS.map((t) => t.base);
    mechState.curAb = ALL_TOKENS.map((t) => t.base);
    mechState.s2Cur = S2_ALL.map((t) => ({ x: t.x0, y: t.y0 }));
    mechState.phase = "after";
    syncPhaseButtons();
    renderPromptStrip();
    renderTeaserFrame();
    setTimeout(() => animateTeaserToTarget(950), 420);
  } else {
    renderTeaser();
  }
  renderShootout();
  renderProgression();
  renderWikitextRuler();
  renderDepth();
  renderCohort();
  updateToc();
})();
