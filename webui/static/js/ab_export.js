/**
 * Visual A/B composite PNG exporter (white-background header/labels,
 * A/B or All-models horizontal strip, optional bottom 5x diff vs BF16 ref).
 */
import { api } from "../api.js";
import { $, fix, isNil, state } from "./state.js";
import { showErrorModal } from "./modals.js";

const EXPORT_OPTS_KEY = "dq_ab_export_opts";
const MAX_CANVAS_W = 16384;
const EXT_RE = /\.(safetensors|gguf|ckpt|pt|pth|bin)$/i;
const FONT_SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans KR", sans-serif';
const FONT_MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

export function fill5xDiffRgba(dA, dB, dst, gain = 5.0) {
  for (let i = 0; i < dA.length; i += 4) {
    const e = ((Math.abs(dA[i] - dB[i]) + Math.abs(dA[i + 1] - dB[i + 1]) + Math.abs(dA[i + 2] - dB[i + 2])) / 3.0) * gain;
    const mag = Math.min(1.0, e / 255.0);
    dst[i] = Math.round(Math.min(1.0, mag * 2.5) * 255);
    dst[i + 1] = Math.round(Math.max(0.0, Math.min(1.0, (mag - 0.35) * 2.2)) * 255);
    dst[i + 2] = Math.round(Math.max(0.0, Math.min(1.0, (mag - 0.72) * 3.5)) * 255);
    dst[i + 3] = 255;
  }
}

function stripExt(name) {
  return String(name || "").replace(EXT_RE, "");
}

function refModelName(res) {
  const imgs = (res && res.images) || {};
  const withImgs = Object.keys(imgs).filter((m) => Object.keys(imgs[m] || {}).length > 0);
  if (res && res.reference && withImgs.includes(res.reference)) return res.reference;
  return withImgs[0] || (res && res.reference) || "";
}

function displayModelLabel(res, model, ref) {
  if (model === ref) {
    const entry = (res.models || []).find((m) => m && typeof m === "object" && m.name === model)
      || (res.models && typeof res.models[0] === "object" ? res.models[0] : null);
    if (entry && entry.path) {
      const base = String(entry.path).split(/[\\/]/).pop();
      if (base) return `${stripExt(base)} (ref)`;
    }
    return `${stripExt(model)} (ref)`;
  }
  return stripExt(model);
}

function orderedAllModels(res, sample, step, findImageFile) {
  const imgs = (res && res.images) || {};
  const ref = refModelName(res);
  const seen = new Set();
  const list = [];
  const push = (m) => {
    if (!m || seen.has(m)) return;
    if (findImageFile(res, m, sample, step)) {
      seen.add(m);
      list.push(m);
    }
  };
  push(ref);
  for (const m of res.models || []) {
    push(typeof m === "object" && m ? m.name : String(m));
  }
  for (const m of Object.keys(imgs).sort()) push(m);
  return list;
}

function resolveModels(res, opts, findImageFile) {
  const { sample, step, modelA, modelB } = state.ab;
  if (opts.scope === "all") return orderedAllModels(res, sample, step, findImageFile);
  const out = [];
  for (const m of [modelA, modelB]) {
    if (m && !out.includes(m) && findImageFile(res, m, sample, step)) out.push(m);
  }
  return out;
}

function computeLayout(cols, natW, natH, opts) {
  if (!cols || !natW || !natH) return null;
  const rawGap = Math.max(2, Math.round(4 * Math.max(0.75, Math.min(1.5, natW / 1024))));
  const rawW = cols * natW + (cols - 1) * rawGap;
  const scaleDown = rawW > MAX_CANVAS_W ? MAX_CANVAS_W / rawW : 1.0;
  const tw = Math.max(64, Math.floor(natW * scaleDown));
  const th = Math.max(64, Math.floor(natH * scaleDown));
  const u = Math.max(0.75, Math.min(1.5, tw / 1024));
  const gap = Math.max(2, Math.round(4 * u));
  const hdrH = Math.round((opts.metrics ? 68 : 44) * u);
  const diffHdrH = opts.diff ? Math.round(32 * u) : 0;
  const totalW = cols * tw + (cols - 1) * gap;
  const totalH = hdrH + th + (opts.diff ? diffHdrH + th : 0);
  return { cols, tw, th, u, gap, hdrH, diffHdrH, totalW, totalH, scaled: scaleDown < 0.999 };
}

function drawFittedText(ctx, text, cx, cy, maxW, basePx, fontFamily, weight = "600", minPx = 11) {
  let px = basePx;
  ctx.font = `${weight} ${px}px ${fontFamily}`;
  while (px > minPx && ctx.measureText(text).width > maxW) {
    px -= 1;
    ctx.font = `${weight} ${px}px ${fontFamily}`;
  }
  let s = text;
  if (ctx.measureText(s).width > maxW) {
    while (s.length > 3 && ctx.measureText(s + "…").width > maxW) s = s.slice(0, -1);
    s += "…";
  }
  ctx.fillText(s, cx, cy);
}

function drawRefDiffInfoTile(ctx, x, y, tw, th, u, sample, step, natW, natH, promptText) {
  const pad = Math.round(28 * u);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(x, y, tw, th);

  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  let curY = y + pad;
  const innerW = tw - pad * 2;

  ctx.fillStyle = "#111827";
  drawFittedText(ctx, "5× |model − ref| Heatmap", x + pad, curY, innerW, Math.round(22 * u), FONT_SANS, "700", 13);
  curY += Math.round(34 * u);

  ctx.fillStyle = "#4b5563";
  drawFittedText(ctx, `${sample} · step ${step} · ${natW}×${natH}`, x + pad, curY, innerW, Math.round(14 * u), FONT_MONO, "500", 11);
  curY += Math.round(32 * u);

  // Colorbar matching fill5xDiffRgba (mag = 0..1)
  const barH = Math.max(14, Math.round(20 * u));
  const grad = ctx.createLinearGradient(x + pad, 0, x + pad + innerW, 0);
  for (let i = 0; i <= 20; i++) {
    const mag = i / 20;
    const r = Math.round(Math.min(1.0, mag * 2.5) * 255);
    const g = Math.round(Math.max(0.0, Math.min(1.0, (mag - 0.35) * 2.2)) * 255);
    const b = Math.round(Math.max(0.0, Math.min(1.0, (mag - 0.72) * 3.5)) * 255);
    grad.addColorStop(mag, `rgb(${r},${g},${b})`);
  }
  ctx.fillStyle = grad;
  ctx.fillRect(x + pad, curY, innerW, barH);
  ctx.strokeStyle = "#d1d5db";
  ctx.lineWidth = 1;
  ctx.strokeRect(x + pad + 0.5, curY + 0.5, innerW - 1, barH - 1);
  curY += barH + Math.round(6 * u);

  ctx.fillStyle = "#6b7280";
  ctx.font = `500 ${Math.round(12 * u)}px ${FONT_MONO}`;
  ctx.textAlign = "left";
  ctx.fillText("0 (identical)", x + pad, curY);
  ctx.textAlign = "right";
  ctx.fillText("≥ 51/255 (20%)", x + pad + innerW, curY);
  curY += Math.round(30 * u);

  if (promptText) {
    const lineH = Math.round(20 * u);
    const maxY = y + th - pad - lineH;
    ctx.textAlign = "left";
    ctx.fillStyle = "#374151";
    ctx.font = `400 ${Math.round(13.5 * u)}px ${FONT_SANS}`;
    const words = String(promptText).trim().split(/\s+/);
    let line = "";
    for (let wi = 0; wi < words.length && curY <= maxY; wi++) {
      const cand = line ? `${line} ${words[wi]}` : words[wi];
      if (ctx.measureText(cand).width > innerW && line) {
        const isLast = curY + lineH > maxY;
        if (isLast) {
          let cut = line;
          while (cut.length > 3 && ctx.measureText(cut + "…").width > innerW) cut = cut.slice(0, -1);
          ctx.fillText(cut + "…", x + pad, curY);
          line = "";
          break;
        }
        ctx.fillText(line, x + pad, curY);
        curY += lineH;
        line = words[wi];
      } else {
        line = cand;
      }
    }
    if (line && curY <= maxY) ctx.fillText(line, x + pad, curY);
  }
}

function makeDiffTileCanvas(refImg, candImg, w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const cx = c.getContext("2d", { willReadFrequently: true });
  cx.drawImage(refImg, 0, 0, w, h);
  const dA = cx.getImageData(0, 0, w, h).data;
  cx.drawImage(candImg, 0, 0, w, h);
  const dB = cx.getImageData(0, 0, w, h).data;
  const out = cx.createImageData(w, h);
  fill5xDiffRgba(dA, dB, out.data);
  cx.putImageData(out, 0, 0);
  return c;
}

export function initABExport({ findImageFile, lookupMetrics, preloadImage, getABNaturalDims }) {
  const opts = { scope: "ab", diff: false, metrics: true };
  try {
    const raw = JSON.parse(localStorage.getItem(EXPORT_OPTS_KEY) || "null");
    if (raw && typeof raw === "object") {
      if (raw.scope === "ab" || raw.scope === "all") opts.scope = raw.scope;
      if (typeof raw.diff === "boolean") opts.diff = raw.diff;
      if (typeof raw.metrics === "boolean") opts.metrics = raw.metrics;
    }
  } catch (_) {}

  const saveOpts = () => {
    try { localStorage.setItem(EXPORT_OPTS_KEY, JSON.stringify(opts)); } catch (_) {}
  };

  const pop = $("abExportPop");
  const menuBtn = $("abExportMenuBtn");
  const exportBtn = $("abExportBtn");
  const dlBtn = $("abExpDownloadBtn");
  const EXPORT_LBL = exportBtn ? exportBtn.textContent : "⬇ Export";
  let exporting = false;
  let savedTimer = null;

  const isOpen = () => pop && !pop.classList.contains("hidden");
  const close = () => {
    if (!pop) return;
    pop.classList.add("hidden");
    menuBtn.setAttribute("aria-expanded", "false");
  };
  const open = () => {
    if (!pop) return;
    refreshUI();
    pop.classList.remove("hidden");
    menuBtn.setAttribute("aria-expanded", "true");
  };

  const refreshUI = () => {
    const res = state.selectedResult;
    const isAll = opts.scope === "all";
    $("abExpScopeAB").classList.toggle("active-toggle", !isAll);
    $("abExpScopeAB").setAttribute("aria-checked", String(!isAll));
    $("abExpScopeAll").classList.toggle("active-toggle", isAll);
    $("abExpScopeAll").setAttribute("aria-checked", String(isAll));
    $("abExpDiff").checked = opts.diff;
    $("abExpMetrics").checked = opts.metrics;

    const abCount = res ? resolveModels(res, { ...opts, scope: "ab" }, findImageFile).length : 0;
    const allCount = res ? resolveModels(res, { ...opts, scope: "all" }, findImageFile).length : 0;
    $("abExpScopeAB").textContent = abCount ? `A/B (${abCount})` : "A/B only";
    $("abExpScopeAll").textContent = allCount ? `All (${allCount})` : "All models";

    const cols = isAll ? allCount : abCount;
    const { w, h } = getABNaturalDims();
    const lay = computeLayout(cols, w, h, opts);
    $("abExpSizeHint").textContent = lay
      ? `${lay.totalW}×${lay.totalH}px${lay.scaled ? " (scaled)" : ""}`
      : `${cols} model(s)`;

    const tags = [isAll ? "All" : "A/B"];
    if (opts.diff) tags.push("+5× diff");
    if (opts.metrics) tags.push("metrics");
    exportBtn.title = `Export PNG (${tags.join(" · ")})`;
    exportBtn.disabled = exporting || cols === 0;
    dlBtn.disabled = exporting || cols === 0;
  };

  const runExport = async () => {
    const res = state.selectedResult;
    const run = state.selectedRun;
    if (!res || !run || exporting) return;
    const models = resolveModels(res, opts, findImageFile);
    if (!models.length) return;

    exporting = true;
    clearTimeout(savedTimer);
    exportBtn.textContent = "Exporting…";
    refreshUI();
    close();

    try {
      const { sample, step } = state.ab;
      const ref = refModelName(res);
      const loadSet = new Set(models);
      if (opts.diff && ref) loadSet.add(ref);
      const loaded = new Map();
      await Promise.all([...loadSet].map(async (m) => {
        const f = findImageFile(res, m, sample, step);
        const im = f ? await preloadImage(api.compareImageUrl(run, f)) : null;
        if (im && im.naturalWidth) loaded.set(m, im);
      }));

      const validModels = models.filter((m) => loaded.has(m));
      if (!validModels.length) throw new Error("No decoded images found for this sample.");

      const firstImg = loaded.get(validModels[0]);
      const natW = firstImg.naturalWidth;
      const natH = firstImg.naturalHeight;
      const lay = computeLayout(validModels.length, natW, natH, opts);
      const canvas = document.createElement("canvas");
      canvas.width = lay.totalW;
      canvas.height = lay.totalH;
      const ctx = canvas.getContext("2d");

      // Pure white background behind all headers, separators, and reference info cards
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, lay.totalW, lay.totalH);

      const refImg = loaded.get(ref) || null;
      const promptObj = (res.samples || []).find((s) => s.name === sample);
      const promptText = promptObj ? promptObj.prompt : "";

      validModels.forEach((m, idx) => {
        const x = idx * (lay.tw + lay.gap);
        const cx = x + lay.tw / 2;
        const pad = Math.round(12 * lay.u);
        const maxW = lay.tw - pad * 2;
        const isRef = m === ref;

        // Vertical column separator
        if (idx > 0) {
          ctx.fillStyle = "#e5e7eb";
          ctx.fillRect(x - lay.gap, 0, lay.gap, lay.totalH);
        }

        // Top white header: model name + optional metrics line
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#111827";
        const title = displayModelLabel(res, m, ref);
        const titleY = opts.metrics ? Math.round(22 * lay.u) : Math.round(lay.hdrH / 2);
        drawFittedText(ctx, title, cx, titleY, maxW, Math.round(20 * lay.u), FONT_SANS, "700", 12);

        if (opts.metrics) {
          let sub = "";
          if (isRef) {
            const fBit = state.ab.frame !== null && state.ab.frame !== undefined ? ` · f${state.ab.frame}` : "";
            sub = `${sample} · step ${step}${fBit} · ${natW}×${natH}`;
          } else {
            const mm = lookupMetrics(res, m, sample, step);
            const parts = [];
            if (mm.px) {
              if (!isNil(mm.px.px_psnr)) parts.push(`PSNR↑ ${fix(mm.px.px_psnr, 1)}`);
              if (!isNil(mm.px.px_ms_ssim)) parts.push(`MS-SSIM↑ ${fix(mm.px.px_ms_ssim, 3)}`);
              if (!isNil(mm.px.px_lpips)) parts.push(`LPIPS↓ ${fix(mm.px.px_lpips, 3)}`);
              if (!isNil(mm.px.px_dists)) parts.push(`DISTS↓ ${fix(mm.px.px_dists, 3)}`);
            }
            if (!parts.length && mm.lat && !isNil(mm.lat.snr_db)) {
              parts.push(`SNR↑ ${fix(mm.lat.snr_db, 1)}`);
            }
            sub = parts.join(" · ") || `${sample} · step ${step}`;
          }
          ctx.fillStyle = "#4b5563";
          drawFittedText(ctx, sub, cx, Math.round(49 * lay.u), maxW, Math.round(15 * lay.u), FONT_MONO, "500", 10);
        }

        // Header bottom hairline + main image
        ctx.fillStyle = "#e5e7eb";
        ctx.fillRect(x, lay.hdrH - 1, lay.tw, 1);
        ctx.drawImage(loaded.get(m), x, lay.hdrH, lay.tw, lay.th);

        // Optional bottom 5x diff row
        if (opts.diff) {
          const stripY = lay.hdrH + lay.th;
          const diffY = stripY + lay.diffHdrH;
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(x, stripY, lay.tw, lay.diffHdrH);
          ctx.fillStyle = "#e5e7eb";
          ctx.fillRect(x, stripY, lay.tw, 1);
          ctx.fillStyle = "#374151";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const lbl = isRef ? "5× Diff Reference" : "5× diff vs ref";
          drawFittedText(ctx, lbl, cx, stripY + Math.round(lay.diffHdrH / 2), maxW, Math.round(14 * lay.u), FONT_MONO, "600", 11);

          if (isRef || !refImg) {
            ctx.fillStyle = "#e5e7eb";
            ctx.fillRect(x, diffY - 1, lay.tw, 1);
            drawRefDiffInfoTile(ctx, x, diffY, lay.tw, lay.th, lay.u, sample, step, natW, natH, promptText);
          } else {
            const diffC = makeDiffTileCanvas(refImg, loaded.get(m), natW, natH);
            ctx.drawImage(diffC, x, diffY, lay.tw, lay.th);
          }
        }
      });

      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
      if (!blob) throw new Error("Failed to encode PNG.");
      const safe = (s) => String(s || "").replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "");
      const fPart = state.ab.frame !== null && state.ab.frame !== undefined ? `_f${state.ab.frame}` : "";
      const fname = `${safe(run)}_${safe(sample)}_s${step}${fPart}_${opts.scope}${opts.diff ? "_diff5x" : ""}.png`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = fname;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);

      exportBtn.textContent = "Saved ✓";
      savedTimer = setTimeout(() => { exportBtn.textContent = EXPORT_LBL; }, 1400);
    } catch (err) {
      exportBtn.textContent = EXPORT_LBL;
      showErrorModal({ title: "Export PNG failed", errors: [err.message || String(err)] });
    } finally {
      exporting = false;
      refreshUI();
    }
  };

  exportBtn.addEventListener("click", runExport);
  dlBtn.addEventListener("click", runExport);
  menuBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (isOpen()) close();
    else open();
  });
  pop.addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => { if (isOpen()) close(); });

  $("abExpScopeAB").addEventListener("click", () => { opts.scope = "ab"; saveOpts(); refreshUI(); });
  $("abExpScopeAll").addEventListener("click", () => { opts.scope = "all"; saveOpts(); refreshUI(); });
  $("abExpDiff").addEventListener("change", () => { opts.diff = $("abExpDiff").checked; saveOpts(); refreshUI(); });
  $("abExpMetrics").addEventListener("change", () => { opts.metrics = $("abExpMetrics").checked; saveOpts(); refreshUI(); });

  refreshUI();
  return { refreshUI, isOpen, close };
}
