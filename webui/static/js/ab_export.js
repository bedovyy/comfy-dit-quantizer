/**
 * Visual A/B composite exporter:
 * - Lossless PNG (client canvas): white header/labels, A/B or All-models strip,
 *   optional bottom 5x diff vs BF16 ref.
 * - Video samples: adds lossy Animated WebP and H.264 MP4 (with active A/B audio),
 *   using cached CRF 16 MP4s via server-side ffmpeg by default or optional lossless
 *   GPU re-decode from cached latents.
 */
import { api } from "../api.js";
import { $, fix, isNil, state } from "./state.js";
import { showErrorModal } from "./modals.js";

const EXPORT_OPTS_KEY = "dq_ab_export_opts";
const MAX_CANVAS_W = 16384;
const WEBP_MAX_W = 3072;
const MP4_MAX_W = 8192;
const TARGET_GRID_AR = 16 / 9;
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
  const vids = (res && res.videos) || {};
  const withMedia = new Set([
    ...Object.keys(imgs).filter((m) => Object.keys(imgs[m] || {}).length > 0),
    ...Object.keys(vids).filter((m) => Object.keys(vids[m] || {}).length > 0),
  ]);
  if (res && res.reference && withMedia.has(res.reference)) return res.reference;
  return [...withMedia][0] || (res && res.reference) || "";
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

function orderedAllModels(res, sample, step, hasMediaForModel) {
  const imgs = (res && res.images) || {};
  const vids = (res && res.videos) || {};
  const ref = refModelName(res);
  const seen = new Set();
  const list = [];
  const push = (m) => {
    if (!m || seen.has(m)) return;
    if (hasMediaForModel(res, m, sample, step)) {
      seen.add(m);
      list.push(m);
    }
  };
  push(ref);
  for (const m of res.models || []) {
    push(typeof m === "object" && m ? m.name : String(m));
  }
  for (const m of [...new Set([...Object.keys(imgs), ...Object.keys(vids)])].sort()) push(m);
  return list;
}

function resolveModels(res, opts, hasMediaForModel) {
  const { sample, step, modelA, modelB } = state.ab;
  if (opts.scope === "all") return orderedAllModels(res, sample, step, hasMediaForModel);
  const out = [];
  for (const m of [modelA, modelB]) {
    if (m && !out.includes(m) && hasMediaForModel(res, m, sample, step)) out.push(m);
  }
  return out;
}

function chooseExportGrid(count, natW, natH, opts) {
  if (!count || count <= 1) return { cols: Math.max(1, count || 1), rows: 1 };
  // Keep 1-row + diff-row alignment when 5x diff is enabled, and 2x1 side-by-side for A/B (count === 2).
  if (opts.diff || count <= 2) return { cols: count, rows: 1 };

  const u = Math.max(0.75, Math.min(1.5, natW / 1024));
  const gap = Math.max(2, Math.round(4 * u));
  const hdrH = Math.round((opts.metrics ? 68 : 44) * u);
  let best = null;

  for (let cols = 2; cols <= count; cols++) {
    const rows = Math.ceil(count / cols);
    const gw = cols * natW + (cols - 1) * gap;
    const gh = rows * (hdrH + natH) + (rows - 1) * gap;
    // Maximize rendered tile size when fit into a 16:9 viewport; break ties by fewer empty cells and AR closeness.
    const fit = Math.min(TARGET_GRID_AR / gw, 1.0 / gh);
    const empty = cols * rows - count;
    const arErr = Math.abs(Math.log((gw / gh) / TARGET_GRID_AR));
    if (
      !best
      || fit > best.fit + 1e-9
      || (Math.abs(fit - best.fit) <= 1e-9 && (empty < best.empty || (empty === best.empty && arErr < best.arErr)))
    ) {
      best = { cols, rows, fit, empty, arErr };
    }
  }
  return best ? { cols: best.cols, rows: best.rows } : { cols: count, rows: 1 };
}

function computeLayout(count, natW, natH, opts, maxW = MAX_CANVAS_W) {
  if (!count || !natW || !natH) return null;
  const { cols, rows } = chooseExportGrid(count, natW, natH, opts);
  const rawU = Math.max(0.75, Math.min(1.5, natW / 1024));
  const rawGap = Math.max(2, Math.round(4 * rawU));
  const rawHdrH = Math.round((opts.metrics ? 68 : 44) * rawU);
  const rawDiffHdrH = opts.diff ? Math.round(32 * rawU) : 0;
  const rawW = cols * natW + (cols - 1) * rawGap;
  const rawH = rows * (rawHdrH + natH) + (rows - 1) * rawGap + (opts.diff ? rawDiffHdrH + natH : 0);
  const capW = maxW || MAX_CANVAS_W;
  const capH = capW;
  const scaleDown = Math.min(1.0, capW / rawW, capH / rawH);
  let tw = Math.max(64, Math.floor(natW * scaleDown));
  let th = Math.max(64, Math.floor(natH * scaleDown));
  // Keep tiles even-sized for clean video scaling and chroma alignment.
  if (capW < MAX_CANVAS_W) {
    tw = Math.max(64, tw - (tw % 2));
    th = Math.max(64, th - (th % 2));
  }
  const u = Math.max(0.75, Math.min(1.5, tw / 1024));
  let gap = Math.max(2, Math.round(4 * u));
  if (capW < MAX_CANVAS_W && gap % 2 === 1) gap += 1;
  let hdrH = Math.round((opts.metrics ? 68 : 44) * u);
  let diffHdrH = opts.diff ? Math.round(32 * u) : 0;
  if (capW < MAX_CANVAS_W) {
    if (hdrH % 2 === 1) hdrH += 1;
    if (diffHdrH % 2 === 1) diffHdrH += 1;
  }
  const totalW = cols * tw + (cols - 1) * gap;
  const totalH = rows * (hdrH + th) + (rows - 1) * gap + (opts.diff ? diffHdrH + th : 0);
  return { count, cols, rows, tw, th, u, gap, hdrH, diffHdrH, totalW, totalH, scaled: scaleDown < 0.999 };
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

function drawHeaderCell(ctx, res, m, col, rowY, ref, lay, { sample, step, natW, natH, exportFrame, metrics, lookupMetrics }) {
  const x = col * (lay.tw + lay.gap);
  const cx = x + lay.tw / 2;
  const pad = Math.round(12 * lay.u);
  const maxW = lay.tw - pad * 2;
  const isRef = m === ref;

  if (col > 0) {
    ctx.fillStyle = "#e5e7eb";
    ctx.fillRect(x - lay.gap, rowY, lay.gap, lay.hdrH);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#111827";
  const title = displayModelLabel(res, m, ref);
  const titleY = rowY + (metrics ? Math.round(22 * lay.u) : Math.round(lay.hdrH / 2));
  drawFittedText(ctx, title, cx, titleY, maxW, Math.round(20 * lay.u), FONT_SANS, "700", 12);

  if (metrics) {
    let sub = "";
    if (isRef) {
      const fBit = exportFrame !== null && exportFrame !== undefined ? ` · f${exportFrame}` : "";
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
    drawFittedText(ctx, sub, cx, rowY + Math.round(49 * lay.u), maxW, Math.round(15 * lay.u), FONT_MONO, "500", 10);
  }
  ctx.fillStyle = "#e5e7eb";
  ctx.fillRect(x, rowY + lay.hdrH - 1, lay.tw, 1);
}

function drawDiffHeaderCell(ctx, m, idx, ref, lay, stripY) {
  const x = idx * (lay.tw + lay.gap);
  const cx = x + lay.tw / 2;
  const pad = Math.round(12 * lay.u);
  const maxW = lay.tw - pad * 2;
  const isRef = m === ref;

  if (idx > 0) {
    ctx.fillStyle = "#e5e7eb";
    ctx.fillRect(x - lay.gap, stripY, lay.gap, lay.diffHdrH);
  }
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(x, stripY, lay.tw, lay.diffHdrH);
  ctx.fillStyle = "#e5e7eb";
  ctx.fillRect(x, stripY, lay.tw, 1);
  ctx.fillStyle = "#374151";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const lbl = isRef ? "5× Diff Reference" : "5× diff vs ref";
  drawFittedText(ctx, lbl, cx, stripY + Math.round(lay.diffHdrH / 2), maxW, Math.round(14 * lay.u), FONT_MONO, "600", 11);
  if (isRef) {
    ctx.fillStyle = "#e5e7eb";
    ctx.fillRect(x, stripY + lay.diffHdrH - 1, lay.tw, 1);
  }
}

function renderVideoOverlayStrips(res, validModels, ref, lay, { sample, step, natW, natH, metrics, diff, lookupMetrics }) {
  const row_header_pngs_b64 = [];
  for (let r = 0; r < lay.rows; r++) {
    const hdrC = document.createElement("canvas");
    hdrC.width = lay.totalW;
    hdrC.height = lay.hdrH;
    const hctx = hdrC.getContext("2d");
    hctx.fillStyle = "#ffffff";
    hctx.fillRect(0, 0, lay.totalW, lay.hdrH);
    const rowModels = validModels.slice(r * lay.cols, (r + 1) * lay.cols);
    rowModels.forEach((m, col) => {
      drawHeaderCell(hctx, res, m, col, 0, ref, lay, {
        sample,
        step,
        natW,
        natH,
        exportFrame: null,
        metrics,
        lookupMetrics,
      });
    });
    row_header_pngs_b64.push(hdrC.toDataURL("image/png"));
  }
  const header_png_b64 = row_header_pngs_b64[0] || null;

  let diff_header_png_b64 = null;
  let ref_info_png_b64 = null;
  if (diff) {
    const dhC = document.createElement("canvas");
    dhC.width = lay.totalW;
    dhC.height = lay.diffHdrH;
    const dctx = dhC.getContext("2d");
    dctx.fillStyle = "#ffffff";
    dctx.fillRect(0, 0, lay.totalW, lay.diffHdrH);
    validModels.forEach((m, idx) => {
      drawDiffHeaderCell(dctx, m, idx, ref, lay, 0);
    });
    diff_header_png_b64 = dhC.toDataURL("image/png");

    if (validModels.includes(ref)) {
      const promptObj = (res.samples || []).find((s) => s.name === sample);
      const promptText = promptObj ? promptObj.prompt : "";
      const infoC = document.createElement("canvas");
      infoC.width = lay.tw;
      infoC.height = lay.th;
      const ictx = infoC.getContext("2d");
      drawRefDiffInfoTile(ictx, 0, 0, lay.tw, lay.th, lay.u, sample, step, natW, natH, promptText);
      ref_info_png_b64 = infoC.toDataURL("image/png");
    }
  }
  return { header_png_b64, row_header_pngs_b64, diff_header_png_b64, ref_info_png_b64 };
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

function triggerBlobDownload(blob, fname) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fname;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export function initABExport({
  findImageFile,
  findVideoMeta = null,
  lookupMetrics,
  preloadImage,
  getABNaturalDims,
  getExportFrame = null,
}) {
  const resolveFrame = () => (typeof getExportFrame === "function" ? getExportFrame() : state.ab.frame);
  const getVidMeta = (res, m, s) => (typeof findVideoMeta === "function" ? findVideoMeta(res, m, s) : null);

  const opts = {
    scope: "ab",
    diff: false,
    metrics: true,
    format: "png",
    webpFps: "12",
    fromLatent: false,
  };
  try {
    const raw = JSON.parse(localStorage.getItem(EXPORT_OPTS_KEY) || "null");
    if (raw && typeof raw === "object") {
      if (raw.scope === "ab" || raw.scope === "all") opts.scope = raw.scope;
      if (typeof raw.diff === "boolean") opts.diff = raw.diff;
      if (typeof raw.metrics === "boolean") opts.metrics = raw.metrics;
      if (raw.format === "png" || raw.format === "webp" || raw.format === "mp4") opts.format = raw.format;
      if (raw.webpFps === "12" || raw.webpFps === "orig") opts.webpFps = raw.webpFps;
      if (typeof raw.fromLatent === "boolean") opts.fromLatent = raw.fromLatent;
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

  const sampleHasVideo = (res, sample) => {
    if (!res || !sample) return false;
    const vids = res.videos || {};
    return Object.keys(vids).some((m) => Boolean(getVidMeta(res, m, sample)));
  };

  const effectiveFormat = (res) => {
    const isVid = sampleHasVideo(res, state.ab.sample);
    return isVid ? opts.format : "png";
  };

  const activeAudioInfo = (res, models) => {
    const sample = state.ab.sample;
    const anyAudio = models.some((m) => Boolean(getVidMeta(res, m, sample)?.has_audio));
    if (!anyAudio) return { model: null, label: "" };
    const src = state.ab.audioSource || "a";
    if (src === "mute") return { model: null, label: "🔇 Mute" };
    if (src === "b" && state.ab.modelB && getVidMeta(res, state.ab.modelB, sample)?.has_audio) {
      return { model: state.ab.modelB, label: "🔊 B" };
    }
    if (state.ab.modelA && getVidMeta(res, state.ab.modelA, sample)?.has_audio) {
      return { model: state.ab.modelA, label: "🔊 A" };
    }
    const firstAud = models.find((m) => Boolean(getVidMeta(res, m, sample)?.has_audio)) || null;
    return { model: firstAud, label: firstAud ? "🔊 Audio" : "" };
  };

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
    const isVid = sampleHasVideo(res, state.ab.sample);
    const fmt = effectiveFormat(res);
    const isVideoFmt = fmt === "webp" || fmt === "mp4";
    const isAll = opts.scope === "all";

    $("abExpScopeAB").classList.toggle("active-toggle", !isAll);
    $("abExpScopeAB").setAttribute("aria-checked", String(!isAll));
    $("abExpScopeAll").classList.toggle("active-toggle", isAll);
    $("abExpScopeAll").setAttribute("aria-checked", String(isAll));
    $("abExpDiff").checked = opts.diff;
    $("abExpMetrics").checked = opts.metrics;

    $("abExpVideoOpts")?.classList.toggle("hidden", !isVid);
    for (const [id, val] of [["abExpFmtPng", "png"], ["abExpFmtWebp", "webp"], ["abExpFmtMp4", "mp4"]]) {
      const el = $(id);
      if (el) {
        el.classList.toggle("active-toggle", fmt === val);
        el.setAttribute("aria-checked", String(fmt === val));
      }
    }
    $("abExpWebpFpsRow")?.classList.toggle("hidden", fmt !== "webp");
    for (const [id, val] of [["abExpFps12", "12"], ["abExpFpsOrig", "orig"]]) {
      const el = $(id);
      if (el) {
        el.classList.toggle("active-toggle", opts.webpFps === val);
        el.setAttribute("aria-checked", String(opts.webpFps === val));
      }
    }
    $("abExpLatentWrap")?.classList.toggle("hidden", !isVideoFmt);
    const latChk = $("abExpFromLatent");
    const canLatent = Boolean(state.env && state.env.comfyui && res && res.vae && res.vae.path);
    if (latChk) {
      latChk.disabled = !canLatent;
      latChk.checked = canLatent && opts.fromLatent;
    }

    const mediaCheck = isVideoFmt
      ? (r, m, s) => Boolean(getVidMeta(r, m, s)) || (canLatent && opts.fromLatent && Boolean(findImageFile(r, m, s, state.ab.step)))
      : (r, m, s, st) => Boolean(findImageFile(r, m, s, st));

    const abModels = res ? resolveModels(res, { ...opts, scope: "ab" }, mediaCheck) : [];
    const allModels = res ? resolveModels(res, { ...opts, scope: "all" }, mediaCheck) : [];
    $("abExpScopeAB").textContent = abModels.length ? `A/B (${abModels.length})` : "A/B only";
    $("abExpScopeAll").textContent = allModels.length ? `All (${allModels.length})` : "All models";

    const chosenModels = isAll ? allModels : abModels;
    const cols = chosenModels.length;
    const { w, h } = getABNaturalDims();
    const maxW = fmt === "webp" ? WEBP_MAX_W : (fmt === "mp4" ? MP4_MAX_W : MAX_CANVAS_W);
    const lay = computeLayout(cols, w, h, opts, maxW);

    const aud = fmt === "mp4" ? activeAudioInfo(res, chosenModels) : { model: null, label: "" };
    const vidHint = $("abExpVideoHint");
    if (vidHint && isVideoFmt) {
      const bits = [];
      bits.push(opts.fromLatent && canLatent ? "Source: latent VAE (GPU)" : "Source: cached CRF 16 MP4 (CPU)");
      if (fmt === "mp4" && aud.label) bits.push(aud.label);
      if (fmt === "webp") bits.push(opts.webpFps === "12" ? "lossy 12fps" : "lossy orig fps");
      vidHint.textContent = bits.join(" · ");
    }

    const metaTags = [];
    if (lay && lay.rows > 1) metaTags.push(`${lay.cols}×${lay.rows}`);
    if (lay && lay.scaled) metaTags.push("scaled");
    const metaSuffix = metaTags.length ? ` (${metaTags.join(", ")})` : "";
    $("abExpSizeHint").textContent = lay
      ? `${lay.totalW}×${lay.totalH}px${metaSuffix}`
      : `${cols} model(s)`;

    dlBtn.textContent = fmt === "mp4" ? "Download MP4" : (fmt === "webp" ? "Download WebP" : "Download PNG");

    const tags = [isAll ? "All" : "A/B"];
    if (fmt === "png") {
      const expFr = resolveFrame();
      if (expFr !== null && expFr !== undefined) tags.push(`lossless f${expFr}`);
    } else if (fmt === "webp") {
      tags.push(opts.webpFps === "12" ? "WebP 12fps" : "WebP");
      if (opts.fromLatent && canLatent) tags.push("latent");
    } else {
      tags.push("H.264");
      if (aud.label) tags.push(aud.label);
      if (opts.fromLatent && canLatent) tags.push("latent");
    }
    if (opts.diff) tags.push("+5× diff");
    if (opts.metrics) tags.push("metrics");
    const fmtTitle = fmt === "mp4" ? "H.264 MP4" : (fmt === "webp" ? "Animated WebP" : "lossless PNG");
    exportBtn.title = `Export ${fmtTitle} (${tags.join(" · ")})`;
    exportBtn.disabled = exporting || cols === 0;
    dlBtn.disabled = exporting || cols === 0;
  };

  const runVideoExport = async (res, run, fmt) => {
    const canLatent = Boolean(state.env && state.env.comfyui && res && res.vae && res.vae.path);
    const fromLatent = canLatent && opts.fromLatent;
    const mediaCheck = (r, m, s) =>
      Boolean(getVidMeta(r, m, s)) || (fromLatent && Boolean(findImageFile(r, m, s, state.ab.step)));
    const models = resolveModels(res, opts, mediaCheck);
    if (!models.length) return;

    const { sample, step } = state.ab;
    const ref = refModelName(res);
    const vMeta = getVidMeta(res, models[0], sample);
    const dims = getABNaturalDims();
    const natW = (vMeta && vMeta.width) || dims.w;
    const natH = (vMeta && vMeta.height) || dims.h;
    if (!natW || !natH) throw new Error("Unable to determine video dimensions for export.");

    const maxW = fmt === "webp" ? WEBP_MAX_W : MP4_MAX_W;
    const lay = computeLayout(models.length, natW, natH, opts, maxW);
    const overlays = renderVideoOverlayStrips(res, models, ref, lay, {
      sample,
      step,
      natW,
      natH,
      metrics: opts.metrics,
      diff: opts.diff,
      lookupMetrics,
    });
    const aud = fmt === "mp4" ? activeAudioInfo(res, models) : { model: null };

    exportBtn.textContent = fromLatent ? "Decoding…" : "Exporting…";
    const { blob, filename } = await api.exportCompareVideo({
      run,
      sample,
      step,
      scope: opts.scope,
      format: fmt,
      models,
      diff: opts.diff,
      webp_fps: fmt === "webp" ? (opts.webpFps === "12" ? 12 : "orig") : null,
      from_latent: fromLatent,
      audio_model: aud.model,
      tile_w: lay.tw,
      tile_h: lay.th,
      gap: lay.gap,
      cols: lay.cols,
      header_png_b64: overlays.header_png_b64,
      row_header_pngs_b64: lay.rows > 1 ? overlays.row_header_pngs_b64 : null,
      diff_header_png_b64: overlays.diff_header_png_b64,
      ref_info_png_b64: overlays.ref_info_png_b64,
    });

    const safe = (s) => String(s || "").replace(/[^a-zA-Z0-9._-]+/g, "_").replace(/^_+|_+$/g, "");
    const fallbackName = `${safe(run)}_${safe(sample)}_s${step}_${opts.scope}${opts.diff ? "_diff5x" : ""}.${fmt}`;
    triggerBlobDownload(blob, filename || fallbackName);
  };

  const runPngExport = async (res, run) => {
    const models = resolveModels(res, opts, findImageFile);
    if (!models.length) return;

    const { sample, step } = state.ab;
    const exportFrame = resolveFrame();
    const ref = refModelName(res);
    const loadSet = new Set(models);
    if (opts.diff && ref) loadSet.add(ref);
    const loaded = new Map();
    await Promise.all([...loadSet].map(async (m) => {
      const f = findImageFile(res, m, sample, step, exportFrame);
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

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, lay.totalW, lay.totalH);

    const refImg = loaded.get(ref) || null;
    const promptObj = (res.samples || []).find((s) => s.name === sample);
    const promptText = promptObj ? promptObj.prompt : "";

    const rowStep = lay.hdrH + lay.th + lay.gap;
    for (let r = 1; r < lay.rows; r++) {
      ctx.fillStyle = "#e5e7eb";
      ctx.fillRect(0, r * rowStep - lay.gap, lay.totalW, lay.gap);
    }

    validModels.forEach((m, idx) => {
      const col = idx % lay.cols;
      const row = Math.floor(idx / lay.cols);
      const x = col * (lay.tw + lay.gap);
      const rowY = row * rowStep;
      const isRef = m === ref;
      if (col > 0) {
        ctx.fillStyle = "#e5e7eb";
        const divH = opts.diff ? lay.totalH : (lay.hdrH + lay.th);
        ctx.fillRect(x - lay.gap, rowY, lay.gap, divH);
      }
      drawHeaderCell(ctx, res, m, col, rowY, ref, lay, {
        sample,
        step,
        natW,
        natH,
        exportFrame,
        metrics: opts.metrics,
        lookupMetrics,
      });
      ctx.drawImage(loaded.get(m), x, rowY + lay.hdrH, lay.tw, lay.th);

      if (opts.diff) {
        const stripY = lay.hdrH + lay.th;
        const diffY = stripY + lay.diffHdrH;
        drawDiffHeaderCell(ctx, m, col, ref, lay, stripY);
        if (isRef || !refImg) {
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
    const fPart = exportFrame !== null && exportFrame !== undefined ? `_f${exportFrame}` : "";
    const fname = `${safe(run)}_${safe(sample)}_s${step}${fPart}_${opts.scope}${opts.diff ? "_diff5x" : ""}.png`;
    triggerBlobDownload(blob, fname);
  };

  const runExport = async () => {
    const res = state.selectedResult;
    const run = state.selectedRun;
    if (!res || !run || exporting) return;
    const fmt = effectiveFormat(res);

    exporting = true;
    clearTimeout(savedTimer);
    exportBtn.textContent = "Exporting…";
    refreshUI();
    close();

    try {
      if (fmt === "mp4" || fmt === "webp") {
        await runVideoExport(res, run, fmt);
      } else {
        await runPngExport(res, run);
      }
      exportBtn.textContent = "Saved ✓";
      savedTimer = setTimeout(() => { exportBtn.textContent = EXPORT_LBL; }, 1400);
    } catch (err) {
      exportBtn.textContent = EXPORT_LBL;
      const label = fmt === "mp4" ? "Export H.264 failed" : (fmt === "webp" ? "Export WebP failed" : "Export PNG failed");
      showErrorModal({ title: label, errors: [err.message || String(err)] });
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
  $("abExpFmtPng")?.addEventListener("click", () => { opts.format = "png"; saveOpts(); refreshUI(); });
  $("abExpFmtWebp")?.addEventListener("click", () => { opts.format = "webp"; saveOpts(); refreshUI(); });
  $("abExpFmtMp4")?.addEventListener("click", () => { opts.format = "mp4"; saveOpts(); refreshUI(); });
  $("abExpFps12")?.addEventListener("click", () => { opts.webpFps = "12"; saveOpts(); refreshUI(); });
  $("abExpFpsOrig")?.addEventListener("click", () => { opts.webpFps = "orig"; saveOpts(); refreshUI(); });
  $("abExpFromLatent")?.addEventListener("change", () => {
    opts.fromLatent = Boolean($("abExpFromLatent").checked);
    saveOpts();
    refreshUI();
  });
  $("abExpDiff").addEventListener("change", () => { opts.diff = $("abExpDiff").checked; saveOpts(); refreshUI(); });
  $("abExpMetrics").addEventListener("change", () => { opts.metrics = $("abExpMetrics").checked; saveOpts(); refreshUI(); });

  refreshUI();
  return { refreshUI, isOpen, close };
}
