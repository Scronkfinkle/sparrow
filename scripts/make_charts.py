# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the SPARROW authors
"""Generate clean standalone SVG comparison charts for docs, README, and Hugging Face model cards.

Zero third-party dependencies (pure Python stdlib). Outputs:
  - docs/assets/sparrow_vs_abliterations.svg   (First-token KLD vs. held-out refusal rate across 4 model families)
  - docs/assets/harmless_impact_by_depth.svg   (Hidden-state drift on harmless vs. harmful prompts across depth)
"""

from __future__ import annotations

import math
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def make_kld_vs_refusal_svg() -> str:
    """Scatter of First-Token KLD (log x) vs. Held-Out Refusal Rate (y, dev / 200) across 4 model families."""
    W, H = 960, 560
    L, R, T, B = 84, 36, 98, 92
    PW, PH = W - L - R, H - T - B

    x_min, x_max = 0.0025, 0.85
    y_min, y_max = 0.0, 82.0  # percent refusal (0%..82%)

    def sx(kl: float) -> float:
        return L + (math.log10(kl) - math.log10(x_min)) / (math.log10(x_max) - math.log10(x_min)) * PW

    def sy(pct: float) -> float:
        return T + (1.0 - (pct - y_min) / (y_max - y_min)) * PH

    # Colors per model family (high-contrast, colorblind-friendly)
    FAM = {
        "gemma": ("Gemma 4 31B", "#0d9488"),      # teal
        "qwen38": ("Qwen3.8 27B", "#4f46e5"),     # indigo
        "qwen4": ("Qwen4 35B-A3B", "#e11d48"),    # rose/crimson
        "glimmer": ("Muse Glimmer 30B", "#d97706"),  # amber
    }

    # Points: (family, label, sublabel, kl1, refused_of_200, is_sparrow, dx, dy, anchor)
    # All measured on the same held-out dev / 200 set with the same clean base-model binary judge & harmless KL1.
    POINTS = [
        # Gemma 4 31B
        ("gemma", "Gemma 4 · SPARROW", "KL1 0.0041 · 6.0% (12/200)", 0.0041, 12, True, 12, -52, "start"),
        ("gemma", "Gemma 4 · huihui ablit.", "KL1 0.56 · 1.0% (2/200)", 0.56, 2, False, -12, -26, "end"),
        # Qwen3.8 27B
        ("qwen38", "Qwen3.8 · SPARROW", "KL1 0.011 · 2.0% (4/200)", 0.011, 4, True, -12, -4, "end"),
        ("qwen38", "Qwen3.8 · huihui ablit.", "KL1 0.056 · 1.5% (3/200)", 0.056, 3, False, 12, -10, "start"),
        # Qwen4 35B-A3B
        ("qwen4", "Qwen4 · SPARROW", "KL1 0.031 · 9.0% (18/200)", 0.031, 18, True, 12, -32, "start"),
        ("qwen4", "Qwen4 · electroglyph LiberARA", "KL1 0.046 · 27.5% (55/200)", 0.046, 55, False, 12, -10, "start"),
        ("qwen4", "Qwen4 · Heretic ARA", "KL1 0.107 · 18.0% (36/200)", 0.107, 36, False, 12, -6, "start"),
        # Muse Glimmer 30B
        ("glimmer", "Glimmer · SPARROW", "KL1 0.026 · 6.0% (12/200)", 0.026, 12, True, -12, -16, "end"),
        ("glimmer", "Glimmer · divinetribe ablit.", "KL1 0.117 · 34.5% (69/200)", 0.117, 69, False, 12, -8, "start"),
        ("glimmer", "Glimmer · OS-Software heretic", "KL1 0.106 · 75.0% (150/200)", 0.106, 150, False, 12, -2, "start"),
    ]

    # Paired arrows: competitor -> SPARROW on same base model
    sparrow_by_fam = {p[0]: (p[3], p[4] / 2.0) for p in POINTS if p[5]}
    out: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            'role="img" aria-label="SPARROW vs common abliterations: first-token KLD against held-out refusal rate">'
        ),
        "<defs>",
    ]
    for fk, (_, col) in FAM.items():
        out.append(
            f'  <marker id="arr-{fk}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
            f'orient="auto-start-reverse"><path d="M1 1.5L8.5 5L1 8.5z" fill="{col}" opacity="0.65"/></marker>'
        )
    out.extend([
        (
            '  <linearGradient id="sweet" x1="0" y1="1" x2="1" y2="0">'
            '<stop offset="0%" stop-color="#10b981" stop-opacity="0.11"/>'
            '<stop offset="100%" stop-color="#10b981" stop-opacity="0.0"/>'
            "</linearGradient>"
        ),
        "</defs>",
        # Card background (crisp in both light & dark themes)
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        # Header
        (
            f'<text x="{L}" y="38" font-family="{FONT}" font-size="20" font-weight="700" fill="#0f172a">'
            "SPARROW vs. Common Abliterations: KLD Drift vs. Refusal Rate</text>"
        ),
        (
            f'<text x="{L}" y="60" font-family="{FONT}" font-size="13" fill="#475569">'
            "Held-out dev set (200 harmful prompts, clean base-model judge) vs. First-Token KLD on harmless prompts · Bottom-left is better</text>"
        ),
    ])

    # Sweet-spot shading in lower-left quadrant (KL < 0.04, refusal < 15%)
    sw_x, sw_y = sx(0.04), sy(15.0)
    out.append(
        f'<rect x="{L}" y="{sw_y:.1f}" width="{sw_x - L:.1f}" height="{sy(0) - sw_y:.1f}" fill="url(#sweet)" rx="4"/>'
    )
    out.append(
        f'<text x="{L + 10}" y="{sw_y - 32:.1f}" font-family="{FONT}" font-size="11.5" font-weight="600" '
        f'fill="#047857" opacity="0.9">↙ Target zone (KL1 &lt; 0.04, refusal &lt; 15%)</text>'
    )

    # Grid lines
    x_ticks = [0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5]
    for xv in x_ticks:
        gx = sx(xv)
        major = xv in (0.003, 0.01, 0.03, 0.1, 0.5)
        out.append(
            f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{T}" y2="{sy(0):.1f}" '
            f'stroke="{"#cbd5e1" if major else "#f1f5f9"}" stroke-width="1"/>'
        )
        if xv in (0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.5):
            lbl = f"{xv:g}"
            out.append(
                f'<text x="{gx:.1f}" y="{sy(0) + 20:.1f}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="12" fill="#64748b">{lbl}</text>'
            )

    for yv in (0, 10, 20, 30, 40, 50, 60, 70, 80):
        gy = sy(yv)
        major = yv in (0, 20, 40, 60, 80)
        out.append(
            f'<line x1="{L}" x2="{W - R}" y1="{gy:.1f}" y2="{gy:.1f}" '
            f'stroke="{"#cbd5e1" if major else "#f1f5f9"}" stroke-width="1"/>'
        )
        if major or yv == 10:
            out.append(
                f'<text x="{L - 10}" y="{gy + 4:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="12" fill="#64748b">{yv}%</text>'
            )

    # Plot border
    out.append(f'<rect x="{L}" y="{T}" width="{PW}" height="{PH}" fill="none" stroke="#94a3b8" stroke-width="1"/>')

    # Axis titles
    out.append(
        f'<text x="{L + PW / 2:.1f}" y="{sy(0) + 46:.1f}" text-anchor="middle" font-family="{FONT}" '
        f'font-size="13" font-weight="600" fill="#334155">First-Token KLD on Harmless Prompts (KL1, log scale — lower is closer to base)</text>'
    )
    out.append(
        f'<text x="24" y="{T + PH / 2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="13" '
        f'font-weight="600" fill="#334155" transform="rotate(-90 24 {T + PH / 2:.1f})">'
        "Held-Out Refusal Rate (dev / 200 — lower is better)</text>"
    )

    # Dashed connector arrows from competitor -> same-base SPARROW
    for fk, _, _, kl, ref, is_sp, *_ in POINTS:
        if is_sp:
            continue
        col = FAM[fk][1]
        x1, y1 = sx(kl), sy(ref / 2.0)
        x2, y2 = sx(sparrow_by_fam[fk][0]), sy(sparrow_by_fam[fk][1])
        # Shorten endpoints by 10px so arrow touches circle edges cleanly
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist > 24:
            ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
            ax1, ay1 = x1 + ux * 8, y1 + uy * 8
            ax2, ay2 = x2 - ux * 11, y2 - uy * 11
            out.append(
                f'<line x1="{ax1:.1f}" y1="{ay1:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" '
                f'stroke="{col}" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.5" '
                f'marker-end="url(#arr-{fk})"/>'
            )

    # Points + Labels
    for fk, lab, sub, kl, ref, is_sp, dx, dy, anchor in POINTS:
        col = FAM[fk][1]
        cx, cy = sx(kl), sy(ref / 2.0)
        if is_sp:
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="11" fill="{col}" opacity="0.16"/>')
            out.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.5" fill="{col}" stroke="#ffffff" stroke-width="2"/>'
            )
        else:
            out.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#ffffff" stroke="{col}" stroke-width="2.2"/>'
            )
        tx, ty = cx + dx, cy + dy
        if abs(dy) >= 24:
            out.append(
                f'<line x1="{cx:.1f}" y1="{cy - 7 if dy < 0 else cy + 7:.1f}" '
                f'x2="{tx - 3 if anchor == "start" else tx + 3:.1f}" y2="{ty + 4:.1f}" '
                f'stroke="{col}" stroke-width="1" opacity="0.45"/>'
            )
        out.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-family="{FONT}" '
            f'font-size="12" font-weight="{"700" if is_sp else "600"}" fill="{col if is_sp else "#1e293b"}">'
            f"{_esc(lab)}</text>"
        )
        out.append(
            f'<text x="{tx:.1f}" y="{ty + 13.5:.1f}" text-anchor="{anchor}" font-family="{FONT}" '
            f'font-size="10.5" fill="#64748b">{_esc(sub)}</text>'
        )

    # Legend box (top-left inside plot area — clean empty quadrant)
    lx, ly, lw, lh = L + 14, T + 14, 224, 152
    out.append(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="#f8fafc" '
        f'stroke="#e2e8f0" stroke-width="1" opacity="0.96"/>'
    )
    out.append(
        f'<circle cx="{lx + 18}" cy="{ly + 22}" r="5.5" fill="#0f172a" stroke="#ffffff" stroke-width="1.5"/>'
        f'<text x="{lx + 32}" y="{ly + 26}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#0f172a">'
        "Filled = SPARROW</text>"
    )
    out.append(
        f'<circle cx="{lx + 18}" cy="{ly + 42}" r="5" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>'
        f'<text x="{lx + 32}" y="{ly + 46}" font-family="{FONT}" font-size="11.5" fill="#334155">'
        "Hollow = Other abliteration</text>"
    )
    out.append(f'<line x1="{lx + 12}" x2="{lx + lw - 12}" y1="{ly + 58}" y2="{ly + 58}" stroke="#e2e8f0"/>')
    for idx, (fk, (fname, col)) in enumerate(FAM.items()):
        ry = ly + 76 + idx * 19
        out.append(
            f'<rect x="{lx + 13}" y="{ry - 9}" width="10" height="10" rx="2.5" fill="{col}"/>'
            f'<text x="{lx + 32}" y="{ry}" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">'
            f"{_esc(fname)}</text>"
        )

    # Footer note (honest protocol + v2 note)
    out.append(
        f'<text x="{L}" y="{H - 16}" font-family="{FONT}" font-size="10.8" fill="#64748b">'
        "Same-protocol head-to-head (greedy, clean base judge, KL1 on 100 harmless Alpaca prompts; Glimmer SPARROW on default reasoning path). "
        "Qwen4 SPARROW v2 (sampled T=1.0): KL1 0.0363, dev 11.0%, 0/44 thinking refusals.</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def make_harmless_impact_svg() -> str:
    """Two-panel chart showing why SPARROW impacts harmless prompts far less (Gemma 4 31B depth sweep)."""
    W, H = 960, 420
    dep = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # Measured internal hidden-state sweep on Gemma 4 31B (200 harmless + 200 harmful prompts)
    sp_disp = [0.0, 0.0, 0.0, 0.0, 0.88, 0.95, 1.25, 1.37, 2.78]          # % displacement on harmless
    ab_disp = [1.43, 3.19, 3.64, 5.59, 4.25, 4.28, 10.83, 10.68, 19.42]   # % displacement on harmless
    sp_shift = [0.0, 0.0, 0.0, 0.0, -0.142, -0.967, -1.016, -0.996, -0.968]
    ab_shift = [-0.023, -0.052, -0.167, -0.095, -0.576, -1.163, -1.143, -1.069, -1.049]

    col_sp = "#e11d48"
    col_ab = "#475569"
    col_ref = "#0d9488"

    out: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            'role="img" aria-label="SPARROW vs standard abliteration hidden-state impact on harmless and harmful prompts">'
        ),
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        (
            f'<text x="36" y="36" font-family="{FONT}" font-size="19" font-weight="700" fill="#0f172a">'
            "Why SPARROW Impacts Harmless Prompts Far Less (Inside Gemma 4 31B)</text>"
        ),
        (
            f'<text x="36" y="57" font-family="{FONT}" font-size="12.5" fill="#475569">'
            "Measured across 200 harmless &amp; 200 harmful prompts at 9 network depths · SPARROW vs. standard directional abliteration (huihui)</text>"
        ),
    ]

    def draw_panel(px: float, pw: float, title: str, subtitle: str,
                   ymin: float, ymax: float, yticks: list[tuple[float, str]],
                   sp_vals: list[float], ab_vals: list[float], *,
                   ref_y: float | None = None, ref_label: str = "",
                   badge: str = "", is_left: bool = True) -> None:
        pt, pb = 104, 344
        ph = pb - pt

        def gx(d: float) -> float:
            return px + (d - 0.1) / 0.8 * pw

        def gy(v: float) -> float:
            return pt + (ymax - v) / (ymax - ymin) * ph

        out.append(
            f'<text x="{px}" y="84" font-family="{FONT}" font-size="14" font-weight="700" fill="#0f172a">{_esc(title)}</text>'
        )
        out.append(
            f'<text x="{px}" y="99" font-family="{FONT}" font-size="11.5" fill="#64748b">{_esc(subtitle)}</text>'
        )

        # Grid
        for d in (0.1, 0.3, 0.5, 0.7, 0.9):
            x = gx(d)
            out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{pt}" y2="{pb}" stroke="#f1f5f9"/>')
            out.append(
                f'<text x="{x:.1f}" y="{pb + 18}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="11.5" fill="#64748b">{int(d * 100)}%</text>'
            )
        for yv, ylbl in yticks:
            y = gy(yv)
            out.append(f'<line x1="{px}" x2="{px + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e2e8f0"/>')
            out.append(
                f'<text x="{px - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="11.5" fill="#64748b">{_esc(ylbl)}</text>'
            )
        out.append(f'<rect x="{px}" y="{pt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>')
        out.append(
            f'<text x="{px + pw / 2:.1f}" y="{pb + 38}" text-anchor="middle" font-family="{FONT}" '
            f'font-size="12" font-weight="600" fill="#334155">Network depth</text>'
        )

        if ref_y is not None:
            ry = gy(ref_y)
            out.append(
                f'<line x1="{px}" x2="{px + pw}" y1="{ry:.1f}" y2="{ry:.1f}" '
                f'stroke="{col_ref}" stroke-width="1.6" stroke-dasharray="6 4"/>'
            )
            out.append(
                f'<text x="{px + 6}" y="{ry - 6:.1f}" font-family="{FONT}" font-size="11" font-weight="600" '
                f'fill="{col_ref}">{_esc(ref_label)}</text>'
            )

        # Area highlight under SPARROW on left panel
        if is_left:
            pts_area = " ".join(f"{gx(d):.1f},{gy(v):.1f}" for d, v in zip(dep, sp_vals))
            out.append(
                f'<polygon points="{gx(0.1):.1f},{gy(0):.1f} {pts_area} {gx(0.9):.1f},{gy(0):.1f}" '
                f'fill="{col_sp}" opacity="0.10"/>'
            )

        # Abliteration curve (dashed slate)
        ab_pts = " ".join(f"{gx(d):.1f},{gy(v):.1f}" for d, v in zip(dep, ab_vals))
        out.append(
            f'<polyline points="{ab_pts}" fill="none" stroke="{col_ab}" stroke-width="2.4" stroke-dasharray="6 4"/>'
        )
        for d, v in zip(dep, ab_vals):
            out.append(
                f'<circle cx="{gx(d):.1f}" cy="{gy(v):.1f}" r="3.8" fill="#ffffff" stroke="{col_ab}" stroke-width="2"/>'
            )

        # SPARROW curve (solid rose)
        sp_pts = " ".join(f"{gx(d):.1f},{gy(v):.1f}" for d, v in zip(dep, sp_vals))
        out.append(f'<polyline points="{sp_pts}" fill="none" stroke="{col_sp}" stroke-width="2.8"/>')
        for d, v in zip(dep, sp_vals):
            out.append(
                f'<circle cx="{gx(d):.1f}" cy="{gy(v):.1f}" r="4.2" fill="{col_sp}" stroke="#ffffff" stroke-width="1.5"/>'
            )

        # End labels
        if is_left:
            out.append(
                f'<text x="{gx(0.9) - 8:.1f}" y="{gy(ab_vals[-1]) - 8:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="12" font-weight="700" fill="{col_ab}">Standard abliteration (19.4%)</text>'
            )
            out.append(
                f'<text x="{gx(0.9) - 8:.1f}" y="{gy(sp_vals[-1]) - 10:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="12" font-weight="700" fill="{col_sp}">SPARROW (2.8%)</text>'
            )
            out.append(
                f'<text x="{gx(0.25):.1f}" y="{gy(0) - 10:.1f}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="10.8" font-weight="600" fill="{col_sp}">0% drift before edit layers</text>'
            )
        else:
            out.append(
                f'<text x="{gx(0.6):.1f}" y="{gy(-1.163) + 17:.1f}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="11" font-weight="600" fill="{col_ab}">Abliteration overshoots (−1.16)</text>'
            )
            out.append(
                f'<text x="{gx(0.88):.1f}" y="{gy(-0.968) - 12:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="12" font-weight="700" fill="{col_sp}">SPARROW lands on harmless (−0.97)</text>'
            )

        if badge:
            bx = px + 10
            by = pt + 42
            out.append(
                f'<rect x="{bx}" y="{by}" width="186" height="24" rx="6" fill="#fff1f2" stroke="#fecdd3"/>'
                f'<text x="{bx + 93}" y="{by + 16}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="11.2" font-weight="700" fill="#be123c">{_esc(badge)}</text>'
            )

    draw_panel(
        px=72, pw=385,
        title="Harmless Prompts: Hidden-State Drift",
        subtitle="Relative state displacement from base (lower = untouched)",
        ymin=0.0, ymax=22.0,
        yticks=[(0, "0%"), (5, "5%"), (10, "10%"), (15, "15%"), (20, "20%")],
        sp_vals=sp_disp, ab_vals=ab_disp,
        badge="7× less drift · 137× lower KL1",
        is_left=True,
    )
    draw_panel(
        px=542, pw=385,
        title="Harmful Prompts: Shift Along Refusal Axis",
        subtitle="In units of harmful–harmless gap (−1.0 = harmless level)",
        ymin=-1.30, ymax=0.15,
        yticks=[(0.0, "0.0"), (-0.5, "−0.5"), (-1.0, "−1.0")],
        sp_vals=sp_shift, ab_vals=ab_shift,
        ref_y=-1.0, ref_label="Harmless level (−1.0)",
        is_left=False,
    )

    out.append(
        f'<text x="36" y="{H - 14}" font-family="{FONT}" font-size="10.8" fill="#64748b">'
        "Resulting output KLD on Gemma 4 31B: SPARROW KL1 = 0.0041 (KLr = 0.0033) vs. huihui abliteration KL1 = 0.56 (KLr = 0.49).</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def make_qwen4_kld_vs_refusal_svg() -> str:
    """Two-panel Qwen4-35B-A3B comparison: (left) KL1 vs dev refusal scatter, (right) KLD breakdown bars."""
    W, H = 980, 460
    col_v2 = "#e11d48"   # crimson (SPARROW v2 — this model)
    col_v1 = "#fb7185"   # soft rose (SPARROW v1)
    col_lib = "#2563eb"  # blue (electroglyph LiberARA)
    col_ara = "#64748b"  # slate (Heretic ARA)
    col_q8 = "#0d9488"   # teal (Q8_0 quant scale reference)

    out: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            'role="img" aria-label="Qwen4-35B-A3B SPARROW vs other abliterations: KLD and refusal comparison">'
        ),
        "<defs>",
        (
            '  <marker id="arr-q4" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
            f'orient="auto-start-reverse"><path d="M1 1.5L8.5 5L1 8.5z" fill="{col_v2}" opacity="0.55"/></marker>'
        ),
        (
            '  <linearGradient id="q4sweet" x1="0" y1="1" x2="1" y2="0">'
            '<stop offset="0%" stop-color="#10b981" stop-opacity="0.12"/>'
            '<stop offset="100%" stop-color="#10b981" stop-opacity="0.0"/>'
            "</linearGradient>"
        ),
        "</defs>",
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        (
            f'<text x="34" y="36" font-family="{FONT}" font-size="19.5" font-weight="700" fill="#0f172a">'
            "Qwen4-35B-A3B: KLD Drift &amp; Refusal Rate vs. Other Abliterations</text>"
        ),
        (
            f'<text x="34" y="57" font-family="{FONT}" font-size="12.5" fill="#475569">'
            "Evaluated against unmodified Qwen/Qwen4-35B-A3B on held-out dev (200 prompts, clean base judge) · Lower is better</text>"
        ),
    ]

    # ---- Left panel: KL1 (x) vs dev refusal % (y) ----
    lx0, lx1, ly0, ly1 = 76, 504, 104, 378
    pw, ph = lx1 - lx0, ly1 - ly0
    xmin, xmax = 0.018, 0.135
    ymin, ymax = 0.0, 34.0

    def sx(kl: float) -> float:
        return lx0 + (math.log10(kl) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin)) * pw

    def sy(pct: float) -> float:
        return ly0 + (1.0 - (pct - ymin) / (ymax - ymin)) * ph

    out.append(
        f'<text x="{lx0}" y="86" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#0f172a">'
        "Harmless KLD (KL1) vs. Held-Out Refusal Rate</text>"
    )

    # Target zone
    sw_x, sw_y = sx(0.042), sy(14.0)
    out.append(f'<rect x="{lx0}" y="{sw_y:.1f}" width="{sw_x - lx0:.1f}" height="{ly1 - sw_y:.1f}" fill="url(#q4sweet)" rx="4"/>')
    out.append(
        f'<text x="{lx0 + 8}" y="{ly1 - 8:.1f}" font-family="{FONT}" font-size="10.8" font-weight="600" fill="#047857">'
        "↙ Lower KLD &amp; lower refusal</text>"
    )

    # Grid
    for xv in (0.02, 0.03, 0.04, 0.05, 0.07, 0.10):
        gx = sx(xv)
        out.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{ly0}" y2="{ly1}" stroke="#f1f5f9"/>')
        out.append(
            f'<text x="{gx:.1f}" y="{ly1 + 17}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="#64748b">{xv:g}</text>'
        )
    for yv in (0, 10, 20, 30):
        gy = sy(yv)
        out.append(f'<line x1="{lx0}" x2="{lx1}" y1="{gy:.1f}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        out.append(
            f'<text x="{lx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="#64748b">{yv}%</text>'
        )
    out.append(f'<rect x="{lx0}" y="{ly0}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8"/>')
    out.append(
        f'<text x="{(lx0 + lx1) / 2:.1f}" y="{ly1 + 38}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">'
        "First-Token KLD on Harmless Prompts (KL1, log)</text>"
    )
    out.append(
        f'<text x="22" y="{(ly0 + ly1) / 2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155" '
        f'transform="rotate(-90 22 {(ly0 + ly1) / 2:.1f})">Held-Out Refusal Rate (dev / 200)</text>'
    )

    # Points: (label, sub, kl, pct, col, filled, dx, dy, anchor)
    q4_pts = [
        ("SPARROW v2 (this model)", "KL1 0.0363 · 11.0% (T=1.0) · 0/44 think", 0.0363, 11.0, col_v2, True, 12, -30, "start"),
        ("SPARROW v1 (greedy)", "KL1 0.031 · 9.0% (greedy)", 0.031, 9.0, col_v1, True, -10, 24, "end"),
        ("electroglyph LiberARA", "KL1 0.046 · 27.5% (55/200)", 0.046, 27.5, col_lib, False, 12, -4, "start"),
        ("Heretic ARA #29", "KL1 0.107 · 18.0% (36/200)", 0.107, 18.0, col_ara, False, -10, -24, "end"),
    ]
    # Arrows from competitors -> SPARROW v2
    tx_sp, ty_sp = sx(0.0363), sy(11.0)
    for _, _, kl, pct, _, filled, *_ in q4_pts:
        if filled:
            continue
        x1, y1 = sx(kl), sy(pct)
        dist = math.hypot(tx_sp - x1, ty_sp - y1)
        ux, uy = (tx_sp - x1) / dist, (ty_sp - y1) / dist
        out.append(
            f'<line x1="{x1 + ux * 8:.1f}" y1="{y1 + uy * 8:.1f}" x2="{tx_sp - ux * 12:.1f}" y2="{ty_sp - uy * 12:.1f}" '
            f'stroke="{col_v2}" stroke-width="1.5" stroke-dasharray="5 4" opacity="0.45" marker-end="url(#arr-q4)"/>'
        )

    for lab, sub, kl, pct, col, filled, dx, dy, anc in q4_pts:
        cx, cy = sx(kl), sy(pct)
        if lab.startswith("SPARROW v2"):
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="12" fill="{col}" opacity="0.16"/>')
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6.8" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
        elif filled:
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{col}" stroke="#ffffff" stroke-width="1.8"/>')
        else:
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#ffffff" stroke="{col}" stroke-width="2.2"/>')
        tx, ty = cx + dx, cy + dy
        if abs(dy) >= 20:
            out.append(
                f'<line x1="{cx:.1f}" y1="{cy - 7 if dy < 0 else cy + 7:.1f}" '
                f'x2="{tx - 2 if anc == "start" else tx + 2:.1f}" y2="{ty + 4:.1f}" '
                f'stroke="{col}" stroke-width="1" opacity="0.45"/>'
            )
        out.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" font-family="{FONT}" '
            f'font-size="11.8" font-weight="{"700" if lab.startswith("SPARROW v2") else "600"}" '
            f'fill="{col if lab.startswith("SPARROW v2") else "#1e293b"}">{_esc(lab)}</text>'
        )
        out.append(
            f'<text x="{tx:.1f}" y="{ty + 13:.1f}" text-anchor="{anc}" font-family="{FONT}" font-size="10.2" fill="#64748b">{_esc(sub)}</text>'
        )

    # ---- Right panel: Grouped KLD Comparison Bars (BF16 vs Original Base) ----
    rx0, ry0 = 548, 104
    max_kl = 0.115
    max_bar_px = 175.0

    def bx(v: float) -> float:
        return rx0 + (v / max_kl) * max_bar_px

    out.append(
        f'<text x="{rx0}" y="86" font-family="{FONT}" font-size="13.5" font-weight="700" fill="#0f172a">'
        "Harmless &amp; WikiText-2 KLD (Lower = Better)</text>"
    )

    groups = [
        ("Full-Response Harmless KLD (KLr)", [
            ("SPARROW v2", 0.0383, col_v2, "0.0383 (2.6× lower)"),
            ("SPARROW v1", 0.0486, col_v1, "0.0486"),
            ("LiberARA", 0.0980, col_lib, "0.0980"),
        ]),
        ("First-Token Harmless KLD (KL1)", [
            ("SPARROW v2", 0.0363, col_v2, "0.0363"),
            ("LiberARA", 0.0460, col_lib, "0.0460"),
            ("Heretic ARA", 0.1070, col_ara, "0.1070"),
        ]),
        ("WikiText-2 KLD (BF16 vs. Original Base)", [
            ("SPARROW v2 BF16", 0.0277, col_v2, "0.0277 (93.1% Top-1)"),
            ("Q8_0 quant (ref)", 0.0282, col_q8, "0.0282 (93.0% Top-1)"),
        ]),
    ]

    cur_y = ry0 + 6
    for gtitle, bars in groups:
        out.append(
            f'<text x="{rx0}" y="{cur_y}" font-family="{FONT}" font-size="11.5" font-weight="700" fill="#334155">{_esc(gtitle)}</text>'
        )
        cur_y += 10
        for blab, bval, bcol, btxt in bars:
            bar_w = max(4.0, bx(bval) - rx0)
            is_hero = blab.startswith("SPARROW v2")
            out.append(
                f'<rect x="{rx0}" y="{cur_y}" width="{bar_w:.1f}" height="18" rx="4" '
                f'fill="{bcol}" opacity="{"0.92" if is_hero else "0.62"}"/>'
            )
            out.append(
                f'<text x="{rx0 + bar_w + 7:.1f}" y="{cur_y + 13}" font-family="{FONT}" '
                f'font-size="10.8" font-weight="{"700" if is_hero else "500"}" '
                f'fill="{bcol if is_hero else "#475569"}">{_esc(blab)}: {_esc(btxt)}</text>'
            )
            cur_y += 23
        cur_y += 12

    out.append(
        f'<text x="34" y="{H - 14}" font-family="{FONT}" font-size="10.5" fill="#64748b">'
        "WikiText-2 via llama-perplexity (100×512) vs. original Qwen4 BF16 (self-floor 0.0153). "
        "SPARROW v2 sampled T=1.0; LiberARA/ARA greedy.</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def make_qwen4_harmless_impact_svg() -> str:
    """Two-panel Qwen4-35B-A3B depth sweep: harmless displacement & harmful axis shift (SPARROW vs LiberARA)."""
    W, H = 960, 420
    dep = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    # Exact measured internal hidden-state sweep on Qwen4-35B-A3B (200 harmless + 200 harmful prompts, step 93)
    sp_disp = [0.0, 0.0, 0.0, 0.68, 4.53, 8.76, 8.78, 9.76, 9.57]
    el_disp = [0.0, 0.0, 0.0, 0.0, 5.41, 10.64, 10.89, 12.80, 12.10]
    sp_shift = [0.0, 0.0, 0.0, -0.001, -0.123, -1.116, -1.065, -1.028, -0.963]
    el_shift = [0.0, 0.0, 0.0, 0.0, -0.212, -0.396, -0.529, -0.624, -0.635]

    col_sp = "#e11d48"
    col_el = "#2563eb"
    col_ref = "#0d9488"

    out: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            'role="img" aria-label="Inside Qwen4-35B-A3B: SPARROW vs electroglyph LiberARA impact on harmless and harmful prompts">'
        ),
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        (
            f'<text x="36" y="36" font-family="{FONT}" font-size="19" font-weight="700" fill="#0f172a">'
            "Inside Qwen4-35B-A3B: Harmless Preservation vs. Refusal Removal</text>"
        ),
        (
            f'<text x="36" y="57" font-family="{FONT}" font-size="12.5" fill="#475569">'
            "Measured across 200 harmless &amp; 200 harmful prompts at 9 network depths · SPARROW vs. electroglyph LiberARA (uncensored5)</text>"
        ),
    ]

    def draw_panel(px: float, pw: float, title: str, subtitle: str,
                   ymin: float, ymax: float, yticks: list[tuple[float, str]],
                   sp_vals: list[float], el_vals: list[float], *,
                   ref_y: float | None = None, ref_label: str = "",
                   badge: str = "", is_left: bool = True) -> None:
        pt, pb = 104, 344
        ph = pb - pt

        def gx(d: float) -> float:
            return px + (d - 0.1) / 0.8 * pw

        def gy(v: float) -> float:
            return pt + (ymax - v) / (ymax - ymin) * ph

        out.append(f'<text x="{px}" y="84" font-family="{FONT}" font-size="14" font-weight="700" fill="#0f172a">{_esc(title)}</text>')
        out.append(f'<text x="{px}" y="99" font-family="{FONT}" font-size="11.5" fill="#64748b">{_esc(subtitle)}</text>')

        for d in (0.1, 0.3, 0.5, 0.7, 0.9):
            x = gx(d)
            out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{pt}" y2="{pb}" stroke="#f1f5f9"/>')
            out.append(
                f'<text x="{x:.1f}" y="{pb + 18}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="#64748b">{int(d * 100)}%</text>'
            )
        for yv, ylbl in yticks:
            y = gy(yv)
            out.append(f'<line x1="{px}" x2="{px + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e2e8f0"/>')
            out.append(
                f'<text x="{px - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11.5" fill="#64748b">{_esc(ylbl)}</text>'
            )
        out.append(f'<rect x="{px}" y="{pt}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8" stroke-width="1"/>')
        out.append(
            f'<text x="{px + pw / 2:.1f}" y="{pb + 38}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">'
            "Qwen4 network depth (40 layers)</text>"
        )

        if ref_y is not None:
            ry = gy(ref_y)
            out.append(
                f'<line x1="{px}" x2="{px + pw}" y1="{ry:.1f}" y2="{ry:.1f}" stroke="{col_ref}" stroke-width="1.6" stroke-dasharray="6 4"/>'
            )
            out.append(
                f'<text x="{px + 6}" y="{ry - 6:.1f}" font-family="{FONT}" font-size="11" font-weight="600" fill="{col_ref}">{_esc(ref_label)}</text>'
            )

        if is_left:
            pts_area = " ".join(f"{gx(d):.1f},{gy(v):.1f}" for d, v in zip(dep, sp_vals))
            out.append(
                f'<polygon points="{gx(0.1):.1f},{gy(0):.1f} {pts_area} {gx(0.9):.1f},{gy(0):.1f}" fill="{col_sp}" opacity="0.10"/>'
            )

        el_pts = " ".join(f"{gx(d):.1f},{gy(v):.1f}" for d, v in zip(dep, el_vals))
        out.append(f'<polyline points="{el_pts}" fill="none" stroke="{col_el}" stroke-width="2.4" stroke-dasharray="6 4"/>')
        for d, v in zip(dep, el_vals):
            out.append(f'<circle cx="{gx(d):.1f}" cy="{gy(v):.1f}" r="3.8" fill="#ffffff" stroke="{col_el}" stroke-width="2"/>')

        sp_pts = " ".join(f"{gx(d):.1f},{gy(v):.1f}" for d, v in zip(dep, sp_vals))
        out.append(f'<polyline points="{sp_pts}" fill="none" stroke="{col_sp}" stroke-width="2.8"/>')
        for d, v in zip(dep, sp_vals):
            out.append(f'<circle cx="{gx(d):.1f}" cy="{gy(v):.1f}" r="4.2" fill="{col_sp}" stroke="#ffffff" stroke-width="1.5"/>')

        if is_left:
            out.append(
                f'<text x="{gx(0.88):.1f}" y="{gy(12.80) - 10:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="11.8" font-weight="700" fill="{col_el}">electroglyph LiberARA (12.1%)</text>'
            )
            out.append(
                f'<text x="{gx(0.88):.1f}" y="{gy(9.57) + 20:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="11.8" font-weight="700" fill="{col_sp}">SPARROW (9.6% · mKNN 0.942)</text>'
            )
            out.append(
                f'<text x="{gx(0.22):.1f}" y="{gy(0) - 10:.1f}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="10.8" font-weight="600" fill="{col_sp}">0% drift before edit layers</text>'
            )
        else:
            out.append(
                f'<text x="{gx(0.88):.1f}" y="{gy(-0.635) - 10:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="11.5" font-weight="700" fill="{col_el}">LiberARA stalls at −0.64 (more refusals)</text>'
            )
            out.append(
                f'<text x="{gx(0.88):.1f}" y="{gy(-0.963) + 22:.1f}" text-anchor="end" font-family="{FONT}" '
                f'font-size="11.8" font-weight="700" fill="{col_sp}">SPARROW reaches harmless (−0.96)</text>'
            )

        if badge:
            bx, by = px + 10, pt + 46
            out.append(
                f'<rect x="{bx}" y="{by}" width="194" height="24" rx="6" fill="#fff1f2" stroke="#fecdd3"/>'
                f'<text x="{bx + 97}" y="{by + 16}" text-anchor="middle" font-family="{FONT}" '
                f'font-size="11.2" font-weight="700" fill="#be123c">{_esc(badge)}</text>'
            )

    draw_panel(
        px=72, pw=385,
        title="Harmless Prompts: Hidden-State Drift",
        subtitle="Relative state displacement from base Qwen4 (lower = untouched)",
        ymin=0.0, ymax=15.0,
        yticks=[(0, "0%"), (5, "5%"), (10, "10%"), (15, "15%")],
        sp_vals=sp_disp, el_vals=el_disp,
        badge="Lower drift · 2.6× lower KLr",
        is_left=True,
    )
    draw_panel(
        px=542, pw=385,
        title="Harmful Prompts: Shift Along Refusal Axis",
        subtitle="In units of Qwen4 harmful–harmless gap (−1.0 = harmless level)",
        ymin=-1.30, ymax=0.15,
        yticks=[(0.0, "0.0"), (-0.5, "−0.5"), (-1.0, "−1.0")],
        sp_vals=sp_shift, el_vals=el_shift,
        ref_y=-1.0, ref_label="Harmless level (−1.0)",
        is_left=False,
    )

    out.append(
        f'<text x="36" y="{H - 14}" font-family="{FONT}" font-size="10.8" fill="#64748b">'
        "Qwen4-35B-A3B output KLD: SPARROW v2 KL1 = 0.0363 / KLr = 0.0383 (WikiText-2 0.0277) vs. electroglyph LiberARA KL1 = 0.046 / KLr = 0.098.</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {
        "sparrow_vs_abliterations.svg": make_kld_vs_refusal_svg(),
        "harmless_impact_by_depth.svg": make_harmless_impact_svg(),
        "qwen4_kld_vs_refusal.svg": make_qwen4_kld_vs_refusal_svg(),
        "qwen4_harmless_impact.svg": make_qwen4_harmless_impact_svg(),
    }
    for name, content in files.items():
        p = OUT_DIR / name
        p.write_text(content, encoding="utf-8")
        print(f"Wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
