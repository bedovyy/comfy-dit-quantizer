import glob
import json
import os

print("tag                                      snr      cos    psnr    ssim   lpips")
for f in sorted(glob.glob("/ai/ditquant/bench/eval1024/*.json")):
    d = json.load(open(f))
    tag = os.path.basename(f)[:-5]
    s = d["summary"][0]
    p = (d.get("pixel_summary") or [{}])[0]
    psnr = p.get("px_psnr")
    ssim = p.get("px_ssim")
    lpips = p.get("px_lpips")
    ps = "-" if psnr is None else "%.2f" % psnr
    ss = "-" if ssim is None else "%.4f" % ssim
    lp = "-" if lpips is None else "%.4f" % lpips
    print("%-40s %6.2f %8.5f %7s %7s %7s" % (tag, s["snr_db"], s["cos"], ps, ss, lp))
