#!/usr/bin/env python3
"""Generate the 2x2 Video & Audio-Video PTQ Pareto Frontier SVG for `spec_docs/video-benchmarks.md`.

Data sources:
- Panel A & B: 16-sample MiniMax H3 3-tier release benchmark on RTX 5090 (`480p-ish 32px 120f`, 20 steps)
  (`spec_docs/video-benchmarks.md` §6, `user/results/20270102-minimax-h3-final-6m-16s.json`)
- Panel C: Calibration efficiency sweep (`frames × steps × prompts × res × 1D diag vs B=256`, All-NVFP4 4s)
  (`spec_docs/video-benchmarks.md` §2.1 & §2.3)
- Panel D: Cross-vendor 8-sample throughput & SNR parity (RTX 5090 Blackwell vs AMD R9700 RDNA4)
  (`spec_docs/video-benchmarks.md` §5)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_OUT = REPO / "spec_docs/benchmarks/video-pareto-frontier.svg"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _star_polygon(cx: float, cy: float, r_outer: float = 5.2, r_inner: float = 2.2) -> str:
    coords = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rad = r_outer if i % 2 == 0 else r_inner
        coords.append(f"{cx + rad * math.cos(ang):.1f},{cy + rad * math.sin(ang):.1f}")
    return " ".join(coords)


def _leader_and_label(
    svg: list[str],
    px: float,
    py: float,
    dx: float,
    dy: float,
    text: str,
    *,
    anchor: str = "start",
    color: str = "#24292f",
    font_size: float = 9.2,
    bold: bool = False,
    leader: bool = True,
    r_pad: float = 8.0,
) -> None:
    tx = px + dx
    ty = py + dy
    if leader and math.hypot(dx, dy) > r_pad + 3:
        dist = math.hypot(dx, dy)
        sx = px + (dx / dist) * (r_pad + 1.5)
        sy = py + (dy / dist) * (r_pad + 1.5)
        ex = tx - (3.0 if anchor == "start" else (-3.0 if anchor == "end" else 0.0))
        ey = ty - 3.0 if dy < 0 else (ty - 6.0 if dy > 0 else ty - 3.0)
        svg.append(
            f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
            f'stroke="{color}" stroke-width="0.9" stroke-opacity="0.55"/>'
        )
    fw = "700" if bold else "600"
    svg.append(
        f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" '
        f'font-size="{font_size:.1f}" font-weight="{fw}" fill="{color}">{_esc(text)}</text>'
    )


def build_svg() -> str:
    w_svg, h_svg = 1240, 864
    svg: list[str] = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_svg} {h_svg}" '
        f'width="{w_svg}" height="{h_svg}" '
        f'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif">'
    )
    svg.append(
        '<rect width="100%" height="100%" rx="12" fill="#ffffff" stroke="#d8dee4" stroke-width="1"/>'
    )

    # Header
    svg.append(
        '<text x="28" y="34" font-size="17.5" font-weight="700" fill="#1f2328">'
        "Video &amp; Audio-Video PTQ Pareto Frontier — MiniMax H3 20B (480p-ish 120f, 16-Sample Release)"
        "</text>"
    )
    svg.append(
        '<text x="28" y="55" font-size="11.3" fill="#57606a">'
        "BF16 Ref: 37.46 GiB · 109.3 s/img (RTX 5090) / 286.3 s/img (AMD R9700)  ·  "
        "All 3 LDLQ release tiers reuse one 402 MiB B=256 (39f · 16p×8s) Hessian"
        "</text>"
    )

    # =========================================================================
    # PANEL A: Quality vs Checkpoint Size (16 Samples, RTX 5090)
    # =========================================================================
    ax0, ay0, aw, ah = 68.0, 102.0, 536.0, 274.0
    svg.append(
        f'<text x="{ax0:.1f}" y="86.0" font-size="13.5" font-weight="700" fill="#0969da">'
        "A. Quality vs. Model Size"
        "</text>"
    )
    svg.append(
        f'<text x="{ax0 + aw:.1f}" y="86.0" text-anchor="end" font-size="10.2" fill="#57606a">'
        "16 samples (RTX 5090) · top-left = smaller &amp; cleaner"
        "</text>"
    )
    svg.append(
        f'<rect x="{ax0:.1f}" y="{ay0:.1f}" width="{aw:.1f}" height="{ah:.1f}" '
        'rx="4" fill="#fafbfc" stroke="#d0d7de" stroke-width="1"/>'
    )

    def ax(gib: float) -> float:
        return ax0 + (gib - 10.0) / 11.5 * aw

    def ay(snr: float) -> float:
        return ay0 + ah - (snr - 3.5) / 10.5 * ah

    # 16 GB VRAM comfort zone shading
    x_16 = ax(16.0)
    svg.append(
        f'<rect x="{ax0 + 1:.1f}" y="{ay0 + 1:.1f}" width="{x_16 - ax0 - 1:.1f}" height="{ah - 2:.1f}" '
        'fill="#dafbe1" fill-opacity="0.38"/>'
    )
    svg.append(
        f'<line x1="{x_16:.1f}" y1="{ay0:.1f}" x2="{x_16:.1f}" y2="{ay0 + ah:.1f}" '
        'stroke="#1a7f37" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )
    svg.append(
        f'<rect x="{ax0 + 8:.1f}" y="{ay0 + 7:.1f}" width="102" height="17" rx="8.5" '
        'fill="#ffffff" stroke="#82d49a" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{ax0 + 59:.1f}" y="{ay0 + 18.8:.1f}" text-anchor="middle" '
        'font-size="9.0" font-weight="700" fill="#116329">Fits 16 GB VRAM</text>'
    )

    # Gridlines & ticks
    for snr_t in (4, 6, 8, 10, 12, 14):
        yy = ay(snr_t)
        svg.append(f'<line x1="{ax0:.1f}" y1="{yy:.1f}" x2="{ax0 + aw:.1f}" y2="{yy:.1f}" stroke="#eaeef2" stroke-width="1"/>')
        svg.append(f'<text x="{ax0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#57606a">{snr_t} dB</text>')
    for g_t in (10, 12, 14, 16, 18, 20):
        xx = ax(g_t)
        svg.append(f'<line x1="{xx:.1f}" y1="{ay0:.1f}" x2="{xx:.1f}" y2="{ay0 + ah:.1f}" stroke="#eaeef2" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{ay0 + ah + 15:.1f}" text-anchor="middle" font-size="10" fill="#57606a">{g_t} GiB</text>')
    svg.append(
        f'<text x="{ax0 + aw / 2:.1f}" y="{ay0 + ah + 32:.1f}" text-anchor="middle" '
        'font-size="10.5" font-weight="600" fill="#24292f">Checkpoint Size (GiB · BF16 ref = 37.46 GiB)</text>'
    )
    svg.append(
        f'<text x="20.0" y="{ay0 + ah / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#24292f" transform="rotate(-90 20.0 {ay0 + ah / 2:.1f})">Latent SNR (dB ↑)</text>'
    )

    # RTN baseline curve vs LDLQ Pareto frontier
    rtn_a = [(11.67, 4.74), (14.89, 8.72), (19.53, 11.23)]
    ldlq_a = [(11.67, 5.93), (15.45, 10.49), (19.53, 12.69)]
    svg.append(
        f'<path d="M{" L".join(f"{ax(g):.1f},{ay(s):.1f}" for g, s in rtn_a)}" '
        'fill="none" stroke="#8c959f" stroke-width="1.6" stroke-dasharray="5,3"/>'
    )
    svg.append(
        f'<path d="M{" L".join(f"{ax(g):.1f},{ay(s):.1f}" for g, s in ldlq_a)}" '
        'fill="none" stroke="#0969da" stroke-width="2.4" stroke-linejoin="round"/>'
    )

    # Vertical gain connectors at each tier
    for (g0, s0), (g1, s1), gain_lbl, lx_off in [
        (rtn_a[0], ldlq_a[0], "+1.19 dB**", -14.0),
        (rtn_a[1], ldlq_a[1], "+1.78 dB*", -14.0),
        (rtn_a[2], ldlq_a[2], "+1.46 dB", 12.0),
    ]:
        x0_, y0_ = ax(g0), ay(s0)
        x1_, y1_ = ax(g1), ay(s1)
        svg.append(
            f'<line x1="{x0_:.1f}" y1="{y0_ - 6:.1f}" x2="{x1_:.1f}" y2="{y1_ + 8:.1f}" '
            'stroke="#1a7f37" stroke-width="1.2" stroke-dasharray="2,2"/>'
        )
        anch = "end" if lx_off < 0 else "start"
        svg.append(
            f'<text x="{(x0_ + x1_) / 2 + lx_off:.1f}" y="{(y0_ + y1_) / 2 + 3:.1f}" '
            f'text-anchor="{anch}" font-size="8.6" font-weight="700" fill="#116329">{gain_lbl}</text>'
        )

    # Draw points Panel A
    pts_a = [
        # (gib, snr, fill, stroke, r, is_tier, label, dx, dy, anchor, leader)
        (11.67, 4.74, "#f1f5f9", "#64748b", 6.0, False, "nvfp4-rtn (4.74 dB · LP .428)", 12.0, 12.0, "start", True),
        (11.67, 5.93, "#f3e8ff", "#8250df", 8.0, True, "Tier 3: nvfp4-ldlq (5.93 · LP .375)", 13.0, -14.0, "start", True),
        (14.89, 8.72, "#f1f5f9", "#64748b", 6.0, False, "w6a8 official (8.72 · LP .245)", 13.0, 14.0, "start", True),
        (15.45, 10.49, "#dcfce7", "#1a7f37", 8.0, True, "Tier 2: w6a8-ldlq (10.49 · LP .190)", -14.0, -16.0, "end", True),
        (19.53, 11.23, "#f1f5f9", "#64748b", 6.0, False, "int8_convrot (11.23 · LP .184)", -14.0, 14.0, "end", True),
        (19.53, 12.69, "#dbeafe", "#0969da", 8.0, True, "Tier 1: int8-ldlq (12.69 · LP .129)", -14.0, -14.0, "end", True),
    ]
    for gib, snr, fl, st, r, is_tier, lbl, dx, dy, anc, ldr in pts_a:
        cx, cy = ax(gib), ay(snr)
        if is_tier:
            svg.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 3.4:.1f}" fill="none" '
                'stroke="#d97706" stroke-width="2.0" stroke-dasharray="3,2"/>'
            )
        svg.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fl}" '
            f'stroke="{st}" stroke-width="{"2.3" if is_tier else "1.7"}"/>'
        )
        _leader_and_label(
            svg, cx, cy, dx, dy, lbl,
            anchor=anc,
            color="#92400e" if is_tier else "#475569",
            font_size=9.4 if is_tier else 8.8,
            bold=is_tier,
            leader=ldr,
            r_pad=r + (3.4 if is_tier else 0.0),
        )

    # Summary callout card Panel A (bottom-right open area)
    svg.append('<rect x="332.0" y="288.0" width="262.0" height="80.0" rx="6" fill="#ffffff" stroke="#d0d7de" stroke-width="1"/>')
    svg.append('<rect x="332.0" y="288.0" width="4" height="80.0" rx="2" fill="#0969da"/>')
    svg.append(f'<polygon points="{_star_polygon(347.0, 302.0)}" fill="#d97706"/>')
    svg.append('<text x="356.0" y="305.5" font-size="10.0" font-weight="700" fill="#0969da">3-Tier Release Pareto (16 Samples)</text>')
    svg.append('<text x="344.0" y="322.0" font-size="9.0" font-weight="600" fill="#116329">Tier 1 INT8 (19.5G): -30% LPIPS vs official INT8</text>')
    svg.append('<text x="344.0" y="338.0" font-size="9.0" fill="#24292f">Tier 2 W6A8 (15.5G): fits 16 GB · -22% LP vs W6A8</text>')
    svg.append('<text x="344.0" y="354.0" font-size="9.0" fill="#57606a">Tier 3 NVFP4 (11.7G): -69% size · +1.19 dB** vs RTN</text>')

    # =========================================================================
    # PANEL B: Speed vs Perceptual Quality (16 Samples, RTX 5090)
    # =========================================================================
    bx0, by0, bw, bh = 672.0, 102.0, 536.0, 274.0
    svg.append(
        f'<text x="{bx0:.1f}" y="86.0" font-size="13.5" font-weight="700" fill="#8250df">'
        "B. Speed vs. Perceptual Fidelity"
        "</text>"
    )
    svg.append(
        f'<text x="{bx0 + bw:.1f}" y="86.0" text-anchor="end" font-size="10.0" fill="#57606a">'
        "RTX 5090 · 480p 120f · up &amp; left = better"
        "</text>"
    )
    svg.append(
        f'<rect x="{bx0:.1f}" y="{by0:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
        'rx="4" fill="#fafbfc" stroke="#d0d7de" stroke-width="1"/>'
    )

    def bx(sec: float) -> float:
        return bx0 + (sec - 30.0) / 88.0 * bw

    def by(lpips: float) -> float:
        # Inverted: 0.08 at top, 0.48 at bottom
        return by0 + (lpips - 0.08) / 0.40 * bh

    # Amdahl non-GEMM floor (~39s)
    x_amd = bx(39.0)
    svg.append(
        f'<rect x="{bx0 + 1:.1f}" y="{by0 + 1:.1f}" width="{x_amd - bx0 - 1:.1f}" height="{bh - 2:.1f}" '
        'fill="#fee2e2" fill-opacity="0.55"/>'
    )
    svg.append(
        f'<line x1="{x_amd:.1f}" y1="{by0:.1f}" x2="{x_amd:.1f}" y2="{by0 + bh:.1f}" '
        'stroke="#cf222e" stroke-width="1.1" stroke-dasharray="3,2"/>'
    )
    svg.append(
        f'<text x="{(bx0 + x_amd) / 2 + 2:.1f}" y="{by0 + bh / 2:.1f}" text-anchor="middle" '
        f'font-size="8.6" font-weight="700" fill="#cf222e" '
        f'transform="rotate(-90 {(bx0 + x_amd) / 2 + 2:.1f} {by0 + bh / 2:.1f})">Amdahl Floor ~39s (Attn/RoPE)</text>'
    )

    # BF16 reference vertical line
    x_bf16 = bx(109.27)
    svg.append(
        f'<line x1="{x_bf16:.1f}" y1="{by0:.1f}" x2="{x_bf16:.1f}" y2="{by0 + bh:.1f}" '
        'stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )
    svg.append(
        f'<text x="{x_bf16 - 5:.1f}" y="{by0 + 15:.1f}" text-anchor="end" '
        'font-size="9.0" font-weight="700" fill="#475569">BF16 109.3s (1.00×)</text>'
    )

    # Gridlines & ticks Panel B
    for lp_t in (0.10, 0.15, 0.25, 0.35, 0.45):
        yy = by(lp_t)
        svg.append(f'<line x1="{bx0:.1f}" y1="{yy:.1f}" x2="{bx0 + bw:.1f}" y2="{yy:.1f}" stroke="#eaeef2" stroke-width="1"/>')
        svg.append(f'<text x="{bx0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#57606a">{lp_t:.2f}</text>')
    for s_t in (40, 55, 70, 85, 100, 110):
        xx = bx(s_t)
        svg.append(f'<line x1="{xx:.1f}" y1="{by0:.1f}" x2="{xx:.1f}" y2="{by0 + bh:.1f}" stroke="#eaeef2" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{by0 + bh + 15:.1f}" text-anchor="middle" font-size="10" fill="#57606a">{s_t}s</text>')
    svg.append(
        f'<text x="{bx0 + bw / 2:.1f}" y="{by0 + bh + 32:.1f}" text-anchor="middle" '
        'font-size="10.5" font-weight="600" fill="#24292f">Generation Latency — RTX 5090 (s/img, left = faster)</text>'
    )
    svg.append(
        f'<text x="624.0" y="{by0 + bh / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#24292f" transform="rotate(-90 624.0 {by0 + bh / 2:.1f})">LPIPS ↓ (up = better)</text>'
    )

    # Speed-Quality frontier line (Tier 3 -> Tier 1; Tier 2 is size-frontier at 15.5G)
    sq_ldlq = [(53.36, 0.3750), (62.23, 0.1286)]
    svg.append(
        f'<path d="M{bx(sq_ldlq[0][0]):.1f},{by(sq_ldlq[0][1]):.1f} '
        f'L{bx(sq_ldlq[1][0]):.1f},{by(sq_ldlq[1][1]):.1f}" '
        'fill="none" stroke="#8250df" stroke-width="2.2" stroke-linejoin="round"/>'
    )

    pts_b = [
        (53.47, 0.4280, "#f1f5f9", "#64748b", 6.0, False, "nvfp4-rtn (.428)", 13.0, 12.0, "start", True),
        (53.36, 0.3750, "#f3e8ff", "#8250df", 8.0, True, "Tier 3: nvfp4-ldlq (.375 · 2.05×)", 14.0, -24.0, "start", True),
        (63.26, 0.2453, "#f1f5f9", "#64748b", 6.0, False, "w6a8 official (.245 · 63.3s)", 14.0, 10.0, "start", True),
        (63.27, 0.1903, "#dcfce7", "#1a7f37", 8.0, True, "Tier 2: w6a8-ldlq (.190 · 15.5G)", 16.0, 4.0, "start", True),
        (62.38, 0.1837, "#f1f5f9", "#64748b", 6.0, False, "int8_convrot (.184)", -16.0, 3.0, "end", True),
        (62.23, 0.1286, "#dbeafe", "#0969da", 8.0, True, "Tier 1: int8-ldlq (.129 · 1.76× · -30% LP)", 16.0, -2.0, "start", True),
    ]
    for sec, lp, fl, st, r, is_tier, lbl, dx, dy, anc, ldr in pts_b:
        cx, cy = bx(sec), by(lp)
        if is_tier:
            svg.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 3.4:.1f}" fill="none" '
                'stroke="#d97706" stroke-width="2.0" stroke-dasharray="3,2"/>'
            )
        svg.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fl}" '
            f'stroke="{st}" stroke-width="{"2.3" if is_tier else "1.7"}"/>'
        )
        _leader_and_label(
            svg, cx, cy, dx, dy, lbl,
            anchor=anc,
            color="#92400e" if is_tier else "#475569",
            font_size=9.3 if is_tier else 8.8,
            bold=is_tier,
            leader=ldr,
            r_pad=r + (3.4 if is_tier else 0.0),
        )

    # Callout card Panel B (bottom-right open area, right of nvfp4-rtn label)
    svg.append('<rect x="946.0" y="294.0" width="252.0" height="75.0" rx="6" fill="#ffffff" stroke="#d0d7de" stroke-width="1"/>')
    svg.append('<rect x="946.0" y="294.0" width="4" height="75.0" rx="2" fill="#8250df"/>')
    svg.append(f'<polygon points="{_star_polygon(960.0, 307.5)}" fill="#d97706"/>')
    svg.append('<text x="969.0" y="311.0" font-size="9.6" font-weight="700" fill="#8250df">Amdahl Cap: NVFP4 = 2.05× (+14%)</text>')
    svg.append('<text x="958.0" y="327.0" font-size="8.7" font-weight="600" fill="#116329">~39s non-GEMM floor on 15k video tokens</text>')
    svg.append('<text x="958.0" y="342.5" font-size="8.7" fill="#24292f">INT8/W6A8: 1.73–1.76× (62–63s vs 109s)</text>')
    svg.append('<text x="958.0" y="358.0" font-size="8.7" fill="#57606a">All-NVFP4: 53.4s (2.05×) · 11.7 GiB VRAM</text>')

    # =========================================================================
    # PANEL C: Calibration Efficiency Knee (All-NVFP4 Sweep, 4× R9700 Time)
    # =========================================================================
    cx0, cy0, cw, ch = 68.0, 448.0, 536.0, 274.0
    svg.append(
        f'<text x="{cx0:.1f}" y="432.0" font-size="13.5" font-weight="700" fill="#1a7f37">'
        "C. Calibration Efficiency Knee"
        "</text>"
    )
    svg.append(
        f'<text x="{cx0 + cw:.1f}" y="432.0" text-anchor="end" font-size="10.2" fill="#57606a">'
        "All-NVFP4 (4s, 5090) · 4× R9700 Hessian build time"
        "</text>"
    )
    svg.append(
        f'<rect x="{cx0:.1f}" y="{cy0:.1f}" width="{cw:.1f}" height="{ch:.1f}" '
        'rx="4" fill="#fafbfc" stroke="#d0d7de" stroke-width="1"/>'
    )

    def cx_fn(sec: float) -> float:
        return cx0 + (sec + 12.0) / 332.0 * cw

    def cy_fn(snr: float) -> float:
        return cy0 + ch - (snr - 3.5) / 2.65 * ch

    # Green knee band around 39f 8p×8s
    kx_l, kx_r = cx_fn(134.0), cx_fn(164.0)
    svg.append(
        f'<rect x="{kx_l:.1f}" y="{cy0 + 1:.1f}" width="{kx_r - kx_l:.1f}" height="{ch - 2:.1f}" '
        'fill="#dafbe1" fill-opacity="0.55"/>'
    )
    svg.append(
        f'<rect x="{kx_l - 38:.1f}" y="{cy0 + 6:.1f}" width="124" height="17" rx="8.5" '
        'fill="#ffffff" stroke="#82d49a" stroke-width="0.9"/>'
    )
    svg.append(
        f'<text x="{kx_l + 24:.1f}" y="{cy0 + 17.8:.1f}" text-anchor="middle" '
        'font-size="9.0" font-weight="700" fill="#116329">Knee: 39f · 8p×8s</text>'
    )

    # Gridlines & ticks Panel C
    for snr_t in (3.5, 4.0, 4.5, 5.0, 5.5, 6.0):
        yy = cy_fn(snr_t)
        svg.append(f'<line x1="{cx0:.1f}" y1="{yy:.1f}" x2="{cx0 + cw:.1f}" y2="{yy:.1f}" stroke="#eaeef2" stroke-width="1"/>')
        svg.append(f'<text x="{cx0 - 8:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#57606a">{snr_t:.1f}</text>')
    for t_t in (0, 60, 120, 180, 240, 300):
        xx = cx_fn(t_t)
        svg.append(f'<line x1="{xx:.1f}" y1="{cy0:.1f}" x2="{xx:.1f}" y2="{cy0 + ch:.1f}" stroke="#eaeef2" stroke-width="1"/>')
        svg.append(f'<text x="{xx:.1f}" y="{cy0 + ch + 15:.1f}" text-anchor="middle" font-size="10" fill="#57606a">{t_t}s</text>')

    # RTN baseline horizontal dashed line
    y_rtn_c = cy_fn(4.39)
    svg.append(
        f'<line x1="{cx0:.1f}" y1="{y_rtn_c:.1f}" x2="{cx0 + cw:.1f}" y2="{y_rtn_c:.1f}" '
        'stroke="#8c959f" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )
    svg.append(
        f'<text x="{cx0 + cw - 6:.1f}" y="{y_rtn_c - 4:.1f}" text-anchor="end" '
        'font-size="8.6" font-weight="600" fill="#64748b">NVFP4 RTN baseline (4.39 dB)</text>'
    )

    svg.append(
        f'<text x="{cx0 + cw / 2:.1f}" y="{cy0 + ch + 32:.1f}" text-anchor="middle" '
        'font-size="10.5" font-weight="600" fill="#24292f">4× R9700 Calibration Time (seconds · 402 MiB B=256 corr16)</text>'
    )
    svg.append(
        f'<text x="20.0" y="{cy0 + ch / 2:.1f}" text-anchor="middle" font-size="10.8" font-weight="600" '
        f'fill="#24292f" transform="rotate(-90 20.0 {cy0 + ch / 2:.1f})">All-NVFP4 Latent SNR (dB ↑)</text>'
    )

    # Frame/prompt progression curve (RTN -> 39f 8p4s -> 39f 8p8s -> 73f -> 16p8s)
    knee_path = [(0.0, 4.39), (113.0, 4.72), (149.0, 5.65), (198.0, 5.59), (298.0, 5.62)]
    svg.append(
        f'<path d="M{" L".join(f"{cx_fn(t):.1f},{cy_fn(s):.1f}" for t, s in knee_path)}" '
        'fill="none" stroke="#1a7f37" stroke-width="2.1" stroke-linejoin="round"/>'
    )

    # Points Panel C
    pts_c = [
        # (t, snr, kind, label, dx, dy, anchor, leader)
        # kind: 'rtn', 'b256', 'knee', 'warn'
        (0.0, 4.39, "rtn", "RTN (4.39)", 8.0, 18.0, "start", True),
        (113.0, 4.72, "b256", "39f 8p×4s (4.72)", -12.0, 2.0, "end", True),
        (138.0, 4.78, "b256", "5f (4.78 · 1 tok)", 12.0, 14.0, "start", True),
        (137.0, 5.03, "b256", "22f (5.03)", -12.0, -8.0, "end", True),
        (149.0, 5.65, "knee", "39f 8p×8s (5.65 · cos .996)", -12.0, -14.0, "end", True),
        (140.0, 3.93, "warn", "1D diag 39f (3.93 < RTN!)", -12.0, 4.0, "end", True),
        (184.0, 3.98, "b256", "8p×12s (3.98)", 12.0, 12.0, "start", True),
        (198.0, 5.59, "b256", "73f (5.59)", 10.0, 18.0, "start", True),
        (255.0, 4.88, "b256", "r1024 (4.88)", -12.0, 16.0, "end", True),
        (256.0, 5.23, "b256", "8p×20s (5.23)", 11.0, 2.0, "start", True),
        (298.0, 5.62, "knee", "39f 16p×8s (5.62 · #1 PSNR)", -12.0, -16.0, "end", True),
    ]
    for t_s, snr_v, kind, lbl, dx, dy, anc, ldr in pts_c:
        px, py = cx_fn(t_s), cy_fn(snr_v)
        if kind == "knee":
            svg.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="11.0" fill="none" '
                'stroke="#d97706" stroke-width="2.0" stroke-dasharray="3,2"/>'
            )
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7.5" fill="#dcfce7" stroke="#1a7f37" stroke-width="2.3"/>')
            _leader_and_label(svg, px, py, dx, dy, lbl, anchor=anc, color="#92400e", font_size=9.2, bold=True, leader=ldr, r_pad=11.0)
        elif kind == "warn":
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="#fee2e2" stroke="#cf222e" stroke-width="2.0"/>')
            svg.append(f'<line x1="{px - 3.5:.1f}" y1="{py - 3.5:.1f}" x2="{px + 3.5:.1f}" y2="{py + 3.5:.1f}" stroke="#cf222e" stroke-width="1.8"/>')
            svg.append(f'<line x1="{px + 3.5:.1f}" y1="{py - 3.5:.1f}" x2="{px - 3.5:.1f}" y2="{py + 3.5:.1f}" stroke="#cf222e" stroke-width="1.8"/>')
            _leader_and_label(svg, px, py, dx, dy, lbl, anchor=anc, color="#cf222e", font_size=9.0, bold=True, leader=ldr, r_pad=7.5)
        elif kind == "rtn":
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="#f1f5f9" stroke="#64748b" stroke-width="1.8"/>')
            _leader_and_label(svg, px, py, dx, dy, lbl, anchor=anc, color="#475569", font_size=8.8, bold=False, leader=ldr, r_pad=6.0)
        else:
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.0" fill="#dcfce7" stroke="#1a7f37" stroke-width="1.7"/>')
            _leader_and_label(svg, px, py, dx, dy, lbl, anchor=anc, color="#1a7f37", font_size=8.8, bold=False, leader=ldr, r_pad=6.5)

    # =========================================================================
    # PANEL D: Cross-Vendor Throughput & Quality Parity (RTX 5090 vs AMD R9700)
    # =========================================================================
    dx0, dy0, dw, dh = 672.0, 448.0, 536.0, 274.0
    svg.append(
        f'<text x="{dx0:.1f}" y="432.0" font-size="13.5" font-weight="700" fill="#cf222e">'
        "D. Cross-Vendor Parity (5090 vs. R9700)"
        "</text>"
    )
    svg.append(
        f'<text x="{dx0 + dw:.1f}" y="432.0" text-anchor="end" font-size="10.0" fill="#57606a">'
        "8 samples · RDNA4 favors W6A8"
        "</text>"
    )
    svg.append(
        f'<rect x="{dx0:.1f}" y="{dy0:.1f}" width="{dw:.1f}" height="{dh:.1f}" '
        'rx="4" fill="#fafbfc" stroke="#d0d7de" stroke-width="1"/>'
    )

    # Sub-header inside Panel D
    bar_x0 = dx0 + 148.0
    bar_w = 248.0
    snr_x = dx0 + dw - 12.0
    svg.append(f'<text x="{dx0 + 10:.1f}" y="{dy0 + 17:.1f}" font-size="9.0" font-weight="700" fill="#57606a">Model (Size)</text>')
    svg.append(f'<text x="{bar_x0:.1f}" y="{dy0 + 17:.1f}" font-size="9.0" font-weight="700" fill="#57606a">Speedup vs. BF16 (×)</text>')
    svg.append(f'<text x="{snr_x:.1f}" y="{dy0 + 17:.1f}" text-anchor="end" font-size="9.0" font-weight="700" fill="#57606a">SNR 5090 / R9700</text>')
    svg.append(f'<line x1="{dx0 + 8:.1f}" y1="{dy0 + 23:.1f}" x2="{dx0 + dw - 8:.1f}" y2="{dy0 + 23:.1f}" stroke="#d8dee4" stroke-width="1"/>')

    def dx_bar(mult: float) -> float:
        return bar_x0 + (mult / 2.30) * bar_w

    # 1.0x and 2.0x vertical guide lines
    for mult_t, col_t, dash in [(1.0, "#8c959f", "3,2"), (1.5, "#eaeef2", ""), (2.0, "#eaeef2", "")]:
        xx = dx_bar(mult_t)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{xx:.1f}" y1="{dy0 + 24:.1f}" x2="{xx:.1f}" y2="{dy0 + 224:.1f}" stroke="{col_t}" stroke-width="1"{d_attr}/>')
        svg.append(f'<text x="{xx:.1f}" y="{dy0 + 236:.1f}" text-anchor="middle" font-size="9.2" fill="#57606a">{mult_t:.1f}×</text>')

    # Mini legend top-right of bar area
    svg.append(f'<rect x="{bar_x0 + 126:.1f}" y="{dy0 + 9:.1f}" width="9" height="7" rx="1.5" fill="#1a7f37"/>')
    svg.append(f'<text x="{bar_x0 + 138:.1f}" y="{dy0 + 16:.1f}" font-size="8.6" font-weight="600" fill="#24292f">RTX 5090</text>')
    svg.append(f'<rect x="{bar_x0 + 186:.1f}" y="{dy0 + 9:.1f}" width="9" height="7" rx="1.5" fill="#cf222e"/>')
    svg.append(f'<text x="{bar_x0 + 198:.1f}" y="{dy0 + 16:.1f}" font-size="8.6" font-weight="600" fill="#24292f">AMD R9700</text>')

    vendor_rows = [
        ("Tier 1: int8-ldlq", "19.5G", 1.76, 1.31, "13.3 / 11.7 dB", True),
        ("int8_convrot (off.)", "19.5G", 1.75, 1.52, "10.9 / 9.9 dB", False),
        ("Tier 2: w6a8-ldlq", "16.2G", 1.72, 1.28, "10.8 / 10.0 dB", True),
        ("w6a8 (official)", "14.9G", 1.73, 1.30, "7.8 / 9.1 dB", False),
        ("Tier 3: nvfp4-ldlq", "11.7G", 2.05, 1.01, "5.6 / 6.2 dB", True),
        ("nvfp4-rtn", "11.7G", 2.04, 1.09, "4.7 / 4.4 dB", False),
    ]
    row_h = 32.5
    for idx, (nm, sz, sp5090, spr97, snr_txt, hi) in enumerate(vendor_rows):
        ry = dy0 + 30.0 + idx * row_h
        if hi:
            svg.append(
                f'<rect x="{dx0 + 6:.1f}" y="{ry - 3:.1f}" width="{dw - 12:.1f}" height="{row_h - 3:.1f}" '
                'rx="3" fill="#ffffff" stroke="#e2e8f0" stroke-width="0.8"/>'
            )
        svg.append(
            f'<text x="{dx0 + 11:.1f}" y="{ry + 10.5:.1f}" font-size="9.2" '
            f'font-weight="{"700" if hi else "500"}" fill="{"#1f2328" if hi else "#57606a"}">{_esc(nm)}</text>'
        )
        svg.append(
            f'<text x="{dx0 + 11:.1f}" y="{ry + 21.5:.1f}" font-size="8.2" fill="#6e7781">{sz}</text>'
        )
        # RTX 5090 bar
        w1 = dx_bar(sp5090) - bar_x0
        svg.append(f'<rect x="{bar_x0:.1f}" y="{ry + 2:.1f}" width="{w1:.1f}" height="9.5" rx="2" fill="#1a7f37" fill-opacity="{"0.88" if hi else "0.55"}"/>')
        svg.append(f'<text x="{bar_x0 + w1 + 4:.1f}" y="{ry + 10:.1f}" font-size="8.5" font-weight="600" fill="#116329">{sp5090:.2f}×</text>')
        # AMD R9700 bar
        w2 = dx_bar(spr97) - bar_x0
        svg.append(f'<rect x="{bar_x0:.1f}" y="{ry + 13.5:.1f}" width="{w2:.1f}" height="9.5" rx="2" fill="#cf222e" fill-opacity="{"0.88" if hi else "0.52"}"/>')
        r_note = " (W4A16)" if nm == "Tier 3: nvfp4-ldlq" else ""
        svg.append(f'<text x="{bar_x0 + w2 + 4:.1f}" y="{ry + 21.5:.1f}" font-size="8.5" font-weight="600" fill="#cf222e">{spr97:.2f}×{r_note}</text>')
        # SNR right column
        svg.append(
            f'<text x="{snr_x:.1f}" y="{ry + 15.5:.1f}" text-anchor="end" font-size="9.0" '
            f'font-weight="{"700" if hi else "500"}" fill="{"#0969da" if hi else "#57606a"}">{snr_txt}</text>'
        )

    # Bottom takeaway strip in Panel D
    svg.append(f'<rect x="{dx0 + 8:.1f}" y="{dy0 + 244:.1f}" width="{dw - 16:.1f}" height="23" rx="4" fill="#fff8c5" stroke="#eac54f" stroke-width="0.9"/>')
    svg.append(
        f'<text x="{dx0 + dw / 2:.1f}" y="{dy0 + 259:.1f}" text-anchor="middle" font-size="8.9" font-weight="700" fill="#7c2d12">'
        "Blackwell: NVFP4 = 2.05× (11.7G)  ·  RDNA4 / Ampere: use W6A8 (1.28×, fits 16 GB; NVFP4 falls back to W4A16 1.01×)"
        "</text>"
    )
    svg.append(
        f'<text x="{dx0 + dw / 2:.1f}" y="{dy0 + dh + 32:.1f}" text-anchor="middle" '
        'font-size="10.5" font-weight="600" fill="#24292f">Cross-Vendor Inference Speedup vs. BF16 (480p-ish 120f, 20 steps)</text>'
    )

    # =========================================================================
    # Footer Legend
    # =========================================================================
    fy = 778.0
    svg.append(f'<rect x="28" y="{fy:.1f}" width="1184" height="72" rx="8" fill="#f6f8fa" stroke="#d8dee4" stroke-width="1"/>')
    svg.append(f'<text x="44" y="{fy + 22:.1f}" font-size="10.3" font-weight="700" fill="#24292f">Release Presets (configs/minimax-h3-*.yaml):</text>')
    # Tier badges
    tiers = [
        (310, "#dbeafe", "#0969da", "Tier 1 INT8 (19.5 GiB · 1.76× · LP .129)"),
        (586, "#dcfce7", "#1a7f37", "Tier 2 W6A8 (15.5 GiB · 1.73× · LP .190)"),
        (862, "#f3e8ff", "#8250df", "Tier 3 NVFP4 (11.7 GiB · 2.05× · LP .375)"),
    ]
    for tx, fl, st, txt in tiers:
        svg.append(f'<circle cx="{tx:.1f}" cy="{fy + 18.5:.1f}" r="8.5" fill="none" stroke="#d97706" stroke-width="1.6" stroke-dasharray="3,2"/>')
        svg.append(f'<circle cx="{tx:.1f}" cy="{fy + 18.5:.1f}" r="5.5" fill="{fl}" stroke="{st}" stroke-width="1.8"/>')
        svg.append(f'<text x="{tx + 14:.1f}" y="{fy + 22:.1f}" font-size="10.0" font-weight="600" fill="#24292f">{txt}</text>')

    svg.append(
        f'<text x="44" y="{fy + 44:.1f}" font-size="9.8" font-weight="600" fill="#24292f">'
        "Calibration Rule (Video DiT): "
        '<tspan font-weight="400" fill="#57606a">'
        "B=256 corr16 · 39f × 8s @ 640px (32px align) · 8p fast (149s) / 16p release (298s on 4× R9700, 0.6 GiB VRAM)  ·  "
        "Never use 1D diag on unrotated NVFP4."
        "</tspan></text>"
    )
    svg.append(
        f'<text x="44" y="{fy + 61:.1f}" font-size="9.4" fill="#57606a">'
        "Paired 16-sample significance vs. official/RTN (* |t|≥2, ** |t|≥3; samples/minimax-h3-default-32.json).  "
        "Panel D W6A8-LDLQ is the 16.2 GiB 8-sample build (Tier 2 adds token_refiner INT8 → 15.45 GiB)."
        "</text>"
    )

    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def main(argv: list[str] | None = None) -> int:
    out = Path(argv[0]) if argv else DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    text = build_svg()
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out} ({len(text):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
