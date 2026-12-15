import glob
import json
import os

rows = []
for f in sorted(glob.glob("/ai/ditquant/bench/eval/*.json")):
    d = json.load(open(f))
    tag = os.path.basename(f)[:-5]
    s = d["summary"][0]
    fin = d["final_rows"]
    fsnr = sum(r["snr_db"] for r in fin) / len(fin)
    fcos = sum(r["cos"] for r in fin) / len(fin)
    px = (d.get("pixel_summary") or [{}])[0]
    rows.append((tag, len(fin), s["snr_db"], fsnr, fcos, px.get("px_psnr"), px.get("px_ssim"), px.get("px_lpips")))

print(f"{'tag':38s} {'n':>3s} {'snr_all':>8s} {'snr_fin':>8s} {'cos_fin':>8s} {'px_psnr':>8s} {'ssim':>7s} {'lpips':>7s}")
for tag, n, a, b, c, p, s, l in rows:
    fmt = lambda x: f"{x:8.2f}" if isinstance(x, (int, float)) else f"{'-':>8s}"
    print(f"{tag:38s} {n:3d} {a:8.2f} {b:8.2f} {c:8.5f} {fmt(p)} {fmt(s)} {fmt(l)}")
