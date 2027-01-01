#!/usr/bin/env python3
"""Generate the 2x2 PTQ Pareto Frontier SVG from `pareto-3gpu-2026-12-31.json`."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_IN = REPO / "spec_docs/benchmarks/results/pareto-3gpu-2026-12-31.json"
DEFAULT_OUT = REPO / "spec_docs/benchmarks/pareto-frontier.svg"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _star_polygon(cx: float, cy: float, r_outer: float = 5.2, r_inner: float = 2.2) -> str:
    """5-point SVG star polygon (portable across all SVG renderers without font glyph deps)."""
    coords = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rad = r_outer if i % 2 == 0 else r_inner
        coords.append(f"{cx + rad * math.cos(ang):.1f},{cy + rad * math.sin(ang):.1f}")
    return " ".join(coords)


def build_svg(merged: dict) -> str:
    pr9700 = merged["r9700_4formats"]["formats"]
    p5090_t = merged["rtx5090_timings"]["formats"]
    p5090_nv = merged["rtx5090_nvfp4"]["formats"]

    w_svg, h_svg = 1240, 856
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
        "PTQ Speed-vs-Quality Pareto Frontier — Anima Turbo v1.2b (32-Sample Multi-AR 1024px)"
        "</text>"
    )
    svg.append(
        '<text x="28" y="55" font-size="11.5" fill="#57606a">'
        "Y-axis: Mean Quality Capture % (0% = RTN, 100% = Full K×K 64p, avg of SNR &amp; LPIPS)  ·  "
        "X-axis: Cold Build Time on RTX 5090 (RTX 3090 / AMD R9700 ≈ 1.7–2.0×)  ·  "
        "Bubble size = Phase 0 Hessian VRAM"
        "</text>"
    )

    # 4 panels: (key, title, subtitle, accent, pastel_fill, metric_src, time_src, knee_rk, rks, label_offsets)
    # label_offsets: rk -> (dx, dy, anchor, use_leader, prefix)
    panels_cfg = [
        (
            "int8_tensorwise",
            "A. INT8 ConvRot-256 (rowwise)",
            "8-bit balanced quality · 1.35×–1.52× inference",
            "#0969da",
            "#dbeafe",
            pr9700["int8_tensorwise"],
            p5090_t["int8_tensorwise"],
            "b256_8p8s",
            ["rtn", "diag_4p4s", "b256_4p4s", "b256_8p4s", "b256_8p8s", "b256_16p8s", "full_32p8s", "full_64p8s"],
            {
                "rtn": (0.0, 17.0, "middle", False, "RTN"),
                "diag_4p4s": (-12.0, -10.0, "end", True, "diag 4p×4s"),
                "b256_4p4s": (-14.0, -10.0, "end", True, "4p×4s*"),
                "b256_8p4s": (4.0, 23.0, "start", True, "8p×4s"),
                "b256_8p8s": (6.0, -21.0, "start", True, "8p×8s"),
                "b256_16p8s": (12.0, 18.0, "start", True, "16p×8s"),
                "full_32p8s": (6.0, 27.0, "middle", True, "Full 32p"),
                "full_64p8s": (0.0, 26.0, "middle", True, "Full 64p"),
            },
        ),
        (
            "asym_w4a8_int8",
            "B. asym_w4a8_int8 (W4A8)",
            "Best non-Blackwell 4-bit quality · 1.32×–1.43×",
            "#1a7f37",
            "#dcfce7",
            pr9700["asym_w4a8_int8"],
            p5090_t["asym_w4a8_int8"],
            "b256_16p8s",
            ["rtn", "diag_4p4s", "b256_4p4s", "b256_8p4s", "b256_8p8s", "b256_16p8s", "full_32p8s", "full_64p8s"],
            {
                "rtn": (0.0, 17.0, "middle", False, "RTN"),
                "diag_4p4s": (-2.0, 48.0, "end", True, "diag 4p×4s"),
                "b256_4p4s": (-14.0, -10.0, "end", True, "4p×4s"),
                "b256_8p4s": (-12.0, -14.0, "end", True, "8p×4s"),
                "b256_8p8s": (10.0, 18.0, "start", True, "8p×8s"),
                "b256_16p8s": (-8.0, -21.0, "end", True, "16p×8s"),
                "full_32p8s": (0.0, 25.0, "middle", True, "Full 32p"),
                "full_64p8s": (0.0, 26.0, "middle", True, "Full 64p"),
            },
        ),
        (
            "convrot_w4a4_i8",
            "C. convrot_w4a4 (int8-act / W4A8)",
            "4-bit ConvRot weight · RDNA 4 / Ampere",
            "#cf222e",
            "#fee2e2",
            pr9700["convrot_w4a4_i8"],
            p5090_t["convrot_w4a4_i8"],
            "b256_16p8s",
            ["rtn", "diag_4p4s", "b256_4p4s", "b256_8p4s", "b256_8p8s", "b256_16p8s", "full_32p8s", "full_64p8s"],
            {
                "rtn": (0.0, 17.0, "middle", False, "RTN"),
                "diag_4p4s": (-10.0, -10.0, "end", True, "diag 4p×4s"),
                "b256_4p4s": (-14.0, -10.0, "end", True, "4p×4s*"),
                "b256_8p4s": (-4.0, 30.0, "start", True, "8p×4s"),
                "b256_8p8s": (12.0, 14.0, "start", True, "8p×8s"),
                "b256_16p8s": (0.0, -22.0, "middle", True, "16p×8s"),
                "full_32p8s": (0.0, 25.0, "middle", True, "Full 32p"),
                "full_64p8s": (0.0, 26.0, "middle", True, "Full 64p"),
            },
        ),
        (
            "nvfp4",
            "D. NVFP4 (Blackwell W4A4 + AWQ)",
            "Native FP4 Tensor Core · 1.93×–4.34× inference",
            "#8250df",
            "#f3e8ff",
            p5090_nv["nvfp4"],
            p5090_nv["nvfp4"],
            "b256_8p8s",
            ["rtn", "diag_4p4s", "b256_4p4s", "b256_8p4s", "b256_8p8s", "b256_16p8s", "full_32p8s", "full_64p8s"],
            {
                "rtn": (0.0, 17.0, "middle", False, "RTN"),
                "diag_4p4s": (-10.0, -14.0, "end", True, "diag 4p×4s"),
                "b256_4p4s": (-12.0, -14.0, "end", True, "4p×4s"),
                "b256_8p4s": (4.0, 25.0, "middle", True, "8p×4s"),
                "b256_8p8s": (0.0, -22.0, "middle", True, "8p×8s"),
                "b256_16p8s": (12.0, 18.0, "start", True, "16p×8s"),
                "full_32p8s": (6.0, 25.0, "middle", True, "Full 32p"),
                "full_64p8s": (0.0, 26.0, "middle", True, "Full 64p"),
            },
        ),
    ]

    def vram_r(rk: str) -> float:
        if rk == "rtn":
            return 5.0
        if rk.startswith("diag"):
            return 6.0
        if rk.startswith("b256"):
            return 8.0
        return 12.0

    x_min_l, x_max_l = math.log10(3.5), math.log10(190.0)

    def map_x(val: float, px0: float, pw: float) -> float:
        t = (math.log10(max(3.5, val)) - x_min_l) / (x_max_l - x_min_l)
        return px0 + t * pw

    def map_y(val: float, py0: float, ph: float) -> float:
        t = (val - (-12.0)) / (126.0 - (-12.0))
        return py0 + ph - t * ph

    pw, ph = 536.0, 274.0
    origins = [
        (68.0, 102.0),
        (672.0, 102.0),
        (68.0, 448.0),
        (672.0, 448.0),
    ]

    for idx, (_key, title, subtitle, col, pastel, msrc, tsrc, knee_rk, rks, lbl_cfg) in enumerate(panels_cfg):
        px, py = origins[idx]

        # Panel title & subtitle
        svg.append(
            f'<text x="{px}" y="{py - 16}" font-size="13.5" font-weight="700" fill="{col}">{_esc(title)}</text>'
        )
        svg.append(
            f'<text x="{px + pw:.1f}" y="{py - 16}" text-anchor="end" font-size="10.5" fill="#57606a">{_esc(subtitle)}</text>'
        )

        # Plot background
        svg.append(
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="4" fill="#fafbfc" stroke="#d0d7de" stroke-width="1"/>'
        )

        # Shaded tier zones: B=256 Sweet Spot & Full KxK
        bx1, bx2 = map_x(18.0, px, pw), map_x(43.0, px, pw)
        svg.append(
            f'<rect x="{bx1:.1f}" y="{py + 1}" width="{bx2 - bx1:.1f}" height="{ph - 2}" '
            f'fill="#dafbe1" fill-opacity="0.52"/>'
        )
        pill_w = 166.0
        svg.append(
            f'<rect x="{(bx1 + bx2) / 2 - pill_w / 2:.1f}" y="{py + 6}" width="{pill_w:.1f}" height="18" rx="9" '
            f'fill="#ffffff" stroke="#82d49a" stroke-width="0.9"/>'
        )
        svg.append(
            f'<text x="{(bx1 + bx2) / 2:.1f}" y="{py + 18.5}" text-anchor="middle" '
            f'font-size="9.5" font-weight="700" fill="#116329">B=256 + auto (0.5 GiB)</text>'
        )

        fx1, fx2 = map_x(60.0, px, pw), map_x(160.0, px, pw)
        svg.append(
            f'<rect x="{fx1:.1f}" y="{py + 1}" width="{fx2 - fx1:.1f}" height="{ph - 2}" '
            f'fill="#eaeef2" fill-opacity="0.48"/>'
        )
        svg.append(
            f'<text x="{(fx1 + fx2) / 2:.1f}" y="{py + 18.5}" text-anchor="middle" '
            f'font-size="9.5" font-weight="600" fill="#57606a">Full K×K (4.9 GiB)</text>'
        )

        # Horizontal gridlines & Y ticks
        for yv in (0, 25, 50, 75, 100):
            yy = map_y(float(yv), py, ph)
            if yv == 100:
                svg.append(
                    f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" '
                    f'stroke="#8c959f" stroke-width="1" stroke-dasharray="4,3"/>'
                )
            elif yv == 0:
                svg.append(
                    f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" '
                    f'stroke="#cbd5e1" stroke-width="1"/>'
                )
            else:
                svg.append(
                    f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" '
                    f'stroke="#eaeef2" stroke-width="1"/>'
                )
            svg.append(
                f'<text x="{px - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#57606a">{yv}%</text>'
            )

        # Vertical gridlines & X ticks
        for xv in (5, 10, 20, 40, 80, 130):
            xx = map_x(float(xv), px, pw)
            svg.append(
                f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="#eaeef2" stroke-width="1"/>'
            )
            svg.append(
                f'<text x="{xx:.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="10" fill="#57606a">{xv}s</text>'
            )

        # Axis titles
        if idx in (2, 3):
            svg.append(
                f'<text x="{px + pw / 2:.1f}" y="{py + ph + 33}" text-anchor="middle" '
                f'font-size="11" font-weight="600" fill="#24292f">'
                "Cold Build Time — RTX 5090 (seconds, log scale)"
                "</text>"
            )
        if idx in (0, 2):
            svg.append(
                f'<text x="{px - 46}" y="{py + ph / 2:.1f}" text-anchor="middle" '
                f'font-size="11" font-weight="600" fill="#24292f" '
                f'transform="rotate(-90 {px - 46} {py + ph / 2:.1f})">'
                "Quality Capture % (SNR &amp; LPIPS avg)"
                "</text>"
            )

        # Compute coordinates
        pts = []
        for rk in rks:
            t_s = float(tsrc["builds"][rk]["cold_total_s"])
            m = msrc["metrics"][rk]
            cap = 0.5 * (float(m["snr_capture_pct"]) + float(m["lpips_capture_pct"]))
            x_i = map_x(t_s, px, pw)
            y_i = map_y(cap, py, ph)
            r_i = vram_r(rk)
            pts.append((rk, x_i, y_i, r_i, t_s, cap, m))

        # Connecting polyline
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (_, x, y, *_rest) in enumerate(pts))
        svg.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="2.1" stroke-linejoin="round"/>')

        # Bubbles (pastel fill + crisp stroke; highlighted double ring on recommended knee)
        for rk, x, y, r, _t_s, _cap, _m in pts:
            is_knee = rk == knee_rk
            if is_knee:
                svg.append(
                    f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 3.6:.1f}" '
                    f'fill="none" stroke="#d97706" stroke-width="2.1" stroke-dasharray="3,2"/>'
                )
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" '
                f'fill="{pastel}" stroke="{col}" stroke-width="{"2.4" if is_knee else "1.8"}"/>'
            )

        # Labels with crisp leader lines (dynamic rounded % so labels always match summary card)
        for rk, x, y, r, _t_s, cap, _m in pts:
            dx, dy, anc, use_leader, prefix = lbl_cfg[rk]
            cap_i = int(round(cap))
            txt = prefix if rk == "rtn" else f"{prefix} ({cap_i}%)"
            tx = x + dx
            ty = y + dy
            is_knee = rk == knee_rk
            if use_leader:
                vx, vy = tx - x, (ty - 3.5) - y
                dist = math.hypot(vx, vy)
                if dist > r + 5.0:
                    sx = x + vx * ((r + 2.0) / dist)
                    sy = y + vy * ((r + 2.0) / dist)
                    ex = x + vx * ((dist - 4.5) / dist)
                    ey = y + vy * ((dist - 4.5) / dist)
                    svg.append(
                        f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                        f'stroke="{col}" stroke-width="0.9" stroke-opacity="0.65"/>'
                    )
            lbl_fill = "#92400e" if is_knee else ("#24292f" if rk.startswith("full") or rk == "rtn" else col)
            fw = "700" if is_knee else "600"
            fs = "10" if is_knee else "9.2"
            svg.append(
                f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" '
                f'font-size="{fs}" font-weight="{fw}" fill="{lbl_fill}">{_esc(txt)}</text>'
            )

        # Compact Summary Callout Card in open bottom-right quadrant of each panel
        m_rtn = msrc["metrics"]["rtn"]
        m_knee = msrc["metrics"][knee_rk]
        m_full = msrc["metrics"]["full_64p8s"]
        t_knee = float(tsrc["builds"][knee_rk]["cold_total_s"])
        t_full = float(tsrc["builds"]["full_64p8s"]["cold_total_s"])
        speedup = t_full / t_knee
        vram_knee = 0.59 if _key == "nvfp4" else 0.50
        vram_full = 4.93 if _key == "nvfp4" else 4.90
        vram_ratio = vram_full / vram_knee
        knee_name = "B=256 8p×8s" if knee_rk == "b256_8p8s" else "B=256 16p×8s"
        knee_cap = int(round(0.5 * (float(m_knee["snr_capture_pct"]) + float(m_knee["lpips_capture_pct"]))))

        cx, cy, cw, ch = px + 232.0, py + 186.0, 294.0, 80.0
        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="6" '
            f'fill="#ffffff" stroke="#d0d7de" stroke-width="1"/>'
        )
        svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="4" height="{ch:.1f}" rx="2" fill="{col}"/>'
        )
        # Gold SVG star icon (no Unicode glyph issues)
        svg.append(
            f'<polygon points="{_star_polygon(cx + 15.0, cy + 14.0, 4.8, 2.0)}" fill="#d97706"/>'
        )
        svg.append(
            f'<text x="{cx + 24:.1f}" y="{cy + 17.5:.1f}" font-size="10.2" font-weight="700" fill="{col}">'
            f'Sweet Spot: {knee_name} ({knee_cap}% capture)'
            "</text>"
        )
        svg.append(
            f'<text x="{cx + 12:.1f}" y="{cy + 34.0:.1f}" font-size="9.5" font-weight="600" fill="#116329">'
            f'{speedup:.1f}× faster ({t_knee:.0f}s vs {t_full:.0f}s) · {vram_ratio:.1f}× less VRAM ({vram_knee:.1f} vs {vram_full:.1f} GiB)'
            "</text>"
        )
        svg.append(
            f'<text x="{cx + 12:.1f}" y="{cy + 50.5:.1f}" font-size="9.2" fill="#24292f">'
            f'SNR: {m_rtn["snr_db"]:.2f} → {m_knee["snr_db"]:.2f} → {m_full["snr_db"]:.2f} dB (RTN → Knee → Full)'
            "</text>"
        )
        svg.append(
            f'<text x="{cx + 12:.1f}" y="{cy + 66.5:.1f}" font-size="9.2" fill="#57606a">'
            f'LPIPS: {m_rtn["lpips"]:.3f}→{m_knee["lpips"]:.3f}→{m_full["lpips"]:.3f} · '
            f'p90: {m_rtn["lpips_p90"]:.3f}→{m_knee["lpips_p90"]:.3f}→{m_full["lpips_p90"]:.3f}'
            "</text>"
        )

    # Bottom Legend & 3-GPU Speed Strip (no <tspan> to guarantee 100% renderer compatibility)
    ly_box = 774.0
    svg.append(
        f'<rect x="28" y="{ly_box}" width="{w_svg - 56}" height="68" rx="8" '
        f'fill="#f6f8fa" stroke="#d8dee4" stroke-width="1"/>'
    )

    # Legend Row 1: Bubble size & recommended knee marker
    ly1 = ly_box + 24.0
    lx = 44.0
    svg.append(
        f'<text x="{lx:.1f}" y="{ly1}" font-size="10.5" font-weight="700" fill="#24292f">'
        "Bubble Size (Phase 0 VRAM / Disk):</text>"
    )
    lx += 206.0
    for r_sz, r_lbl, step in [
        (5.0, "RTN (0)", 84.0),
        (6.0, "diag (0.3–0.6 GiB / 2 MiB)", 188.0),
        (8.0, "B=256 (0.5–0.6 GiB / 129 MiB)", 206.0),
        (11.0, "Full K×K (4.9 GiB / 2.3 GiB)", 196.0),
    ]:
        svg.append(
            f'<circle cx="{lx + r_sz:.1f}" cy="{ly1 - 3.5:.1f}" r="{r_sz}" '
            f'fill="#e2e8f0" stroke="#475569" stroke-width="1.4"/>'
        )
        svg.append(
            f'<text x="{lx + 2 * r_sz + 6:.1f}" y="{ly1}" font-size="10.2" fill="#24292f">{_esc(r_lbl)}</text>'
        )
        lx += step

    svg.append(
        f'<circle cx="{lx + 8:.1f}" cy="{ly1 - 3.5:.1f}" r="9" fill="none" stroke="#d97706" stroke-width="1.8" stroke-dasharray="3,2"/>'
    )
    svg.append(
        f'<circle cx="{lx + 8:.1f}" cy="{ly1 - 3.5:.1f}" r="5.5" fill="#fef3c7" stroke="#b45309" stroke-width="1.4"/>'
    )
    svg.append(
        f'<text x="{lx + 22:.1f}" y="{ly1}" font-size="10.2" font-weight="700" fill="#92400e">Recommended Knee</text>'
    )

    # Legend Row 2: 3-GPU wall-time anchor & footnote (single clean <text> elements)
    ly2 = ly_box + 50.0
    svg.append(
        f'<text x="44" y="{ly2}" font-size="10.2" font-weight="600" fill="#24292f">'
        "3-GPU Cold Time (B=256 8p×8s → Full 64p):"
        "</text>"
    )
    svg.append(
        f'<text x="278" y="{ly2}" font-size="10.2" fill="#57606a">'
        "RTX 5090 26–29s → 125–127s  ·  RTX 3090 42–45s → 248–250s  ·  AMD R9700 42–48s → 243–248s"
        "</text>"
    )
    svg.append(
        f'<text x="{w_svg - 44}" y="{ly2}" text-anchor="end" font-size="10.0" fill="#57606a">'
        "* 4p×4s has higher single-draw variance across 3 aspect ratios; use 8p+ for stable results."
        "</text>"
    )

    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def main() -> int:
    in_p = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IN
    out_p = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
    merged = json.loads(in_p.read_text(encoding="utf-8"))
    out_p.write_text(build_svg(merged), encoding="utf-8")
    print(f"wrote {out_p} ({out_p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
