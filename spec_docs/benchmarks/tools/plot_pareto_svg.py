#!/usr/bin/env python3
"""Generate the 2-panel PTQ Pareto Frontier SVG from `pareto-3gpu-2026-12-31.json`."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DEFAULT_IN = REPO / "spec_docs/benchmarks/results/pareto-3gpu-2026-12-31.json"
DEFAULT_OUT = REPO / "spec_docs/benchmarks/pareto-frontier.svg"


def build_svg(merged: dict) -> str:
    pr9700 = merged["r9700_4formats"]
    p5090_nv = merged["rtx5090_nvfp4"]

    w_svg, h_svg = 1160, 540
    svg: list[str] = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_svg} {h_svg}" '
        f'width="{w_svg}" height="{h_svg}" '
        f'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif">'
    )
    svg.append(
        '<rect width="100%" height="100%" rx="10" fill="#ffffff" stroke="#d8dee4" stroke-width="1"/>'
    )

    svg.append(
        '<text x="28" y="34" font-size="16" font-weight="700" fill="#1f2328">'
        "PTQ Speed-vs-Quality Pareto Frontier (Anima Turbo v1.2b, 32-Sample Multi-AR 1024px)"
        "</text>"
    )
    svg.append(
        '<text x="28" y="54" font-size="11.5" fill="#57606a">'
        "Bubble area = Phase 0 Hessian GPU VRAM (RTN 0 · diag 0.2–0.5 GiB · B=256 0.5 GiB · Full K×K 5.0 GiB). "
        "Cold times: R9700 (~RTX 3090) for INT8/W4A8/W4A4, RTX 5090 for NVFP4."
        "</text>"
    )

    series = [
        (
            "int8_tensorwise",
            "INT8 ConvRot (R9700)",
            "#0969da",
            pr9700["formats"]["int8_tensorwise"],
            ["rtn", "diag_4p4s", "b256_4p4s", "b256_8p4s", "b256_8p8s", "b256_16p8s", "full_32p8s", "full_64p8s"],
        ),
        (
            "asym_w4a8_int8",
            "asym_w4a8 (R9700)",
            "#1a7f37",
            pr9700["formats"]["asym_w4a8_int8"],
            ["rtn", "diag_4p4s", "b256_4p4s", "b256_8p4s", "b256_8p8s", "b256_16p8s", "full_32p8s", "full_64p8s"],
        ),
        (
            "convrot_w4a4_i8",
            "W4A4 int8-act (R9700)",
            "#cf222e",
            pr9700["formats"]["convrot_w4a4_i8"],
            ["rtn", "diag_4p4s_mse", "b256_4p4s", "b256_8p4s", "b256_8p8s", "b256_16p8s", "full_32p8s", "full_64p8s"],
        ),
        (
            "nvfp4",
            "NVFP4 W4A4 (RTX 5090)",
            "#8250df",
            p5090_nv["formats"]["nvfp4"],
            ["rtn", "diag_4p4s", "b256_4p4s", "b256_8p4s", "b256_8p8s", "b256_16p8s", "full_32p8s", "full_64p8s"],
        ),
    ]

    def vram_r(rk: str) -> float:
        if rk == "rtn":
            return 4.8
        if rk.startswith("diag"):
            return 5.8
        if rk.startswith("b256"):
            return 8.0
        return 17.0

    x_min_l, x_max_l = math.log10(4.0), math.log10(320.0)

    def map_x(val: float, px0: float, pw: float) -> float:
        t = (math.log10(max(4.0, val)) - x_min_l) / (x_max_l - x_min_l)
        return px0 + t * pw

    p_a = (66.0, 96.0, 490.0, 322.0)
    p_b = (636.0, 96.0, 490.0, 322.0)

    def draw_panel_frame(px, py, pw, ph, title, y_ticks, y_map, y_label):
        svg.append(f'<text x="{px}" y="{py - 12}" font-size="13" font-weight="600" fill="#1f2328">{title}</text>')
        svg.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#fafbfc" stroke="#d0d7de" stroke-width="1"/>')
        sx1 = map_x(21.0, px, pw)
        sx2 = map_x(68.0, px, pw)
        svg.append(
            f'<rect x="{sx1:.1f}" y="{py + 1}" width="{sx2 - sx1:.1f}" height="{ph - 2}" '
            f'fill="#dafbe1" fill-opacity="0.46"/>'
        )
        svg.append(
            f'<text x="{(sx1 + sx2) / 2:.1f}" y="{py + 15}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="#116329">Pareto Sweet Spot (B=256 + auto)</text>'
        )
        for val, lbl in y_ticks:
            yy = y_map(val)
            svg.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="#eaeef2" stroke-width="1"/>')
            svg.append(f'<text x="{px - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#57606a">{lbl}</text>')
        for xv in (5, 10, 20, 40, 80, 150, 250):
            xx = map_x(xv, px, pw)
            svg.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py + ph}" stroke="#eaeef2" stroke-width="1"/>')
            svg.append(f'<text x="{xx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-size="10.5" fill="#57606a">{xv}s</text>')
        svg.append(
            f'<text x="{px + pw / 2:.1f}" y="{py + ph + 34}" text-anchor="middle" '
            f'font-size="11" font-weight="500" fill="#24292f">Cold Build Time (seconds, log scale)</text>'
        )
        svg.append(
            f'<text x="{px - 46}" y="{py + ph / 2:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="500" fill="#24292f" '
            f'transform="rotate(-90 {px - 46} {py + ph / 2:.1f})">{y_label}</text>'
        )

    def map_ya(v: float) -> float:
        _, py, _, ph = p_a
        t = (v - (-10.0)) / (118.0 - (-10.0))
        return py + ph - t * ph

    draw_panel_frame(
        *p_a,
        "A. Quality Capture % vs. Cold Time (RTN=0%, Full 64p=100%)",
        [(0, "0%"), (25, "25%"), (50, "50%"), (75, "75%"), (100, "100%")],
        map_ya,
        "Mean Capture % (SNR &amp; LPIPS avg)",
    )
    y100 = map_ya(100.0)
    svg.append(
        f'<line x1="{p_a[0]}" y1="{y100:.1f}" x2="{p_a[0] + p_a[2]}" y2="{y100:.1f}" '
        f'stroke="#8c959f" stroke-width="1" stroke-dasharray="4,3"/>'
    )

    pts_a: dict[tuple[str, str], tuple[float, float, float, str]] = {}
    for key, _label, col, fdata, rks in series:
        pts = []
        for rk in rks:
            t_s = fdata["builds"][rk]["cold_total_s"]
            m = fdata["metrics"][rk]
            cap = 0.5 * (float(m["snr_capture_pct"]) + float(m["lpips_capture_pct"]))
            px_i, py_i, r_i = map_x(t_s, p_a[0], p_a[2]), map_ya(cap), vram_r(rk)
            pts.append((rk, px_i, py_i, r_i))
            pts_a[(key, rk)] = (px_i, py_i, r_i, col)
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (_, x, y, _) in enumerate(pts))
        svg.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="1.8" stroke-opacity="0.72"/>')
        for _rk, x, y, r in pts:
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" '
                f'fill="{col}" fill-opacity="0.30" stroke="{col}" stroke-width="1.5"/>'
            )

    def _label_below_pt(
        pt_map: dict[tuple[str, str], tuple[float, float, float, str]],
        key: str,
        rk: str,
        txt: str,
        *,
        dx: float = 0.0,
        dy: float = 15.0,
        anc: str = "middle",
    ) -> None:
        x, y, r, col = pt_map[(key, rk)]
        svg.append(
            f'<text x="{x + dx:.1f}" y="{y + r + dy:.1f}" text-anchor="{anc}" '
            f'font-size="9.5" font-weight="600" fill="{col}">{txt}</text>'
        )

    # Panel A: color-matched labels directly beneath each diag point + clean milestone labels
    _label_below_pt(pts_a, "nvfp4", "diag_4p4s", "diag 4p×4s", dx=0.0, dy=13.0, anc="middle")
    _label_below_pt(pts_a, "int8_tensorwise", "diag_4p4s", "diag", dx=-5.0, dy=14.0, anc="end")
    _label_below_pt(pts_a, "convrot_w4a4_i8", "diag_4p4s_mse", "diag", dx=0.0, dy=15.0, anc="middle")
    _label_below_pt(pts_a, "asym_w4a8_int8", "diag_4p4s", "diag 4p×4s", dx=2.0, dy=14.0, anc="middle")
    # Shared RTN (all 4 at y=0%) and Full 32p / 64p anchors
    rtn_x = map_x(6.3, p_a[0], p_a[2])
    svg.append(
        f'<text x="{rtn_x:.1f}" y="{map_ya(0.0) + 18.0:.1f}" text-anchor="middle" '
        f'font-size="9.5" font-weight="600" fill="#57606a">RTN</text>'
    )
    _label_below_pt(pts_a, "nvfp4", "full_32p8s", "Full 32p", dx=0.0, dy=12.0, anc="middle")
    _label_below_pt(pts_a, "nvfp4", "full_64p8s", "Full 64p", dx=0.0, dy=-38.0, anc="middle")
    _label_below_pt(pts_a, "asym_w4a8_int8", "full_32p8s", "Full 32p", dx=0.0, dy=12.0, anc="middle")
    _label_below_pt(pts_a, "int8_tensorwise", "full_64p8s", "Full 64p", dx=0.0, dy=12.0, anc="middle")

    def map_yb(v: float) -> float:
        _, py, _, ph = p_b
        t = (0.63 - v) / (0.63 - 0.28)
        return py + ph - t * ph

    draw_panel_frame(
        *p_b,
        "B. 4-Bit Worst-Case Tail Defense (LPIPS p90, higher = better)",
        [(0.60, "0.60"), (0.52, "0.52"), (0.44, "0.44"), (0.36, "0.36"), (0.30, "0.30")],
        map_yb,
        "LPIPS p90 (inverted: lower error ↑)",
    )

    pts_b: dict[tuple[str, str], tuple[float, float, float, str]] = {}
    for key, _label, col, fdata, rks in series[1:]:
        pts = []
        for rk in rks:
            t_s = fdata["builds"][rk]["cold_total_s"]
            m = fdata["metrics"][rk]
            lp90 = float(m["lpips_p90"])
            px_i, py_i, r_i = map_x(t_s, p_b[0], p_b[2]), map_yb(lp90), vram_r(rk)
            pts.append((rk, px_i, py_i, r_i))
            pts_b[(key, rk)] = (px_i, py_i, r_i, col)
        path_d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (_, x, y, _) in enumerate(pts))
        svg.append(f'<path d="{path_d}" fill="none" stroke="{col}" stroke-width="1.8" stroke-opacity="0.72"/>')
        for _rk, x, y, r in pts:
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" '
                f'fill="{col}" fill-opacity="0.30" stroke="{col}" stroke-width="1.5"/>'
            )

    # Panel B: color-matched labels directly below each diag point + best sweet-spot callouts
    _label_below_pt(pts_b, "nvfp4", "diag_4p4s", "diag 4p×4s", dx=0.0, dy=13.0, anc="middle")
    _label_below_pt(pts_b, "asym_w4a8_int8", "diag_4p4s", "diag 4p×4s", dx=-6.0, dy=13.0, anc="end")
    _label_below_pt(pts_b, "convrot_w4a4_i8", "diag_4p4s_mse", "diag 4p×4s", dx=0.0, dy=13.0, anc="middle")
    _label_below_pt(pts_b, "convrot_w4a4_i8", "rtn", "RTN", dx=0.0, dy=13.0, anc="middle")
    _label_below_pt(pts_b, "nvfp4", "rtn", "RTN", dx=0.0, dy=13.0, anc="middle")
    _label_below_pt(pts_b, "asym_w4a8_int8", "b256_16p8s", "B=256 16p (0.320)", dx=0.0, dy=-22.0, anc="middle")
    _label_below_pt(pts_b, "convrot_w4a4_i8", "b256_8p8s", "B=256 8p×8s (0.415)", dx=6.0, dy=-20.0, anc="start")
    _label_below_pt(pts_b, "nvfp4", "b256_16p8s", "NVFP4 16p (0.415)", dx=0.0, dy=14.0, anc="middle")

    # Compact two-row bottom legend cleanly inside 1160px
    ly1 = 486
    lx = 66.0
    for _, label, col, _, _ in series:
        svg.append(
            f'<circle cx="{lx:.1f}" cy="{ly1 - 4}" r="5.5" fill="{col}" fill-opacity="0.4" stroke="{col}" stroke-width="1.6"/>'
        )
        svg.append(f'<text x="{lx + 11:.1f}" y="{ly1}" font-size="11" font-weight="500" fill="#24292f">{label}</text>')
        lx += 188.0

    ly2 = 514
    lx2 = 66.0
    svg.append(
        f'<text x="{lx2:.1f}" y="{ly2}" font-size="10.5" font-weight="600" fill="#57606a">'
        "Bubble Area (Phase 0 Hessian VRAM):</text>"
    )
    lx2 += 210.0
    for r_sz, r_lbl in [(4.8, "RTN (0)"), (5.8, "diag (0.2–0.5 GiB)"), (8.0, "B=256 (0.5 GiB)"), (13.0, "Full K×K (5.0 GiB)")]:
        svg.append(
            f'<circle cx="{lx2 + r_sz:.1f}" cy="{ly2 - 4}" r="{r_sz}" '
            f'fill="#8c959f" fill-opacity="0.22" stroke="#57606a" stroke-width="1.2"/>'
        )
        svg.append(f'<text x="{lx2 + 2 * r_sz + 6:.1f}" y="{ly2}" font-size="10.5" fill="#57606a">{r_lbl}</text>')
        lx2 += 2 * r_sz + 148.0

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
