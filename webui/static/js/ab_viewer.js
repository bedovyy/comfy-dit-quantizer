/**
 * 2-stage visual comparison viewer (Overview Preview Grid <-> A/B Split,
 * synchronized independent Side-by-Side zoom/pan, 5x Diff heatmap, Fullscreen).
 */
import { api } from "../api.js";
import { $, esc, fillSelectOptions, fix, frameOf, isNil, state, stepOf } from "./state.js";
import { isAnyModalOpen } from "./modals.js";
import { fill5xDiffRgba, initABExport } from "./ab_export.js";

let abExport = null;

// ---------------------------------------------------------------------------
// 2-Stage Visual Compare (Overview Grid <-> Deep A/B Zoom/Pan Viewer)
// ---------------------------------------------------------------------------
const AB_ZOOM_STOPS = [0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0, 1.25, 1.5, 2.0];
const AB_MIN_SCALE = AB_ZOOM_STOPS[0];
const AB_MAX_SCALE = AB_ZOOM_STOPS[AB_ZOOM_STOPS.length - 1];

export function showResultsStage(stage) {
  state.ab.view = stage === "compare" ? "compare" : "overview";
  const inCompare = state.ab.view === "compare";
  if (!inCompare && state.ab.fullscreen) {
    exitABFullscreen();
  }
  if (!inCompare && abExport && abExport.isOpen()) {
    abExport.close();
  }
  $("resOverview").classList.toggle("hidden", inCompare);
  $("abSection").classList.toggle("hidden", !inCompare);
  $("resultsPane").classList.toggle("scrollable", !inCompare);
  if (inCompare) {
    requestAnimationFrame(() => applyABTransform());
  }
}

function updateABFullscreenUI() {
  const on = Boolean(state.ab.fullscreen);
  const btn = $("abFullscreenBtn");
  if (btn) {
    btn.classList.toggle("active-toggle", on);
    btn.textContent = on ? "✕ Exit" : "⛶ Fullscreen";
    btn.title = on ? "Exit fullscreen (Esc / F)" : "Fullscreen A/B viewer (F)";
  }
}

async function enterABFullscreen() {
  const sec = $("abSection");
  if (!sec || state.ab.view !== "compare") return;
  state.ab.fullscreen = true;
  sec.classList.add("ab-fullscreen");
  document.body.classList.add("ab-is-fullscreen");
  updateABFullscreenUI();
  if (sec.requestFullscreen && !document.fullscreenElement) {
    try {
      await sec.requestFullscreen();
    } catch (_) {
      // Fallback: CSS .ab-fullscreen overlay keeps fullscreen active
    }
  }
  requestAnimationFrame(() => applyABTransform());
}

async function exitABFullscreen() {
  const sec = $("abSection");
  state.ab.fullscreen = false;
  if (sec) sec.classList.remove("ab-fullscreen");
  document.body.classList.remove("ab-is-fullscreen");
  updateABFullscreenUI();
  if (document.fullscreenElement && document.exitFullscreen) {
    try {
      await document.exitFullscreen();
    } catch (_) {}
  }
  requestAnimationFrame(() => applyABTransform());
}

function toggleABFullscreen() {
  if (state.ab.fullscreen) exitABFullscreen();
  else enterABFullscreen();
}

function getABNaturalDims() {
  const imgA = $("abImgA");
  const sideA = $("abSideImgA");
  const w = (imgA && imgA.naturalWidth) || (sideA && sideA.naturalWidth) || 0;
  const h = (imgA && imgA.naturalHeight) || (sideA && sideA.naturalHeight) || 0;
  return { w, h };
}

function syncABNaturalSizes() {
  const { w, h } = getABNaturalDims();
  if (!w || !h) return false;
  const pxW = `${w}px`;
  const pxH = `${h}px`;
  $("abImgA").style.width = pxW;
  $("abImgA").style.height = pxH;
  $("abSideImgA").style.width = pxW;
  $("abSideImgA").style.height = pxH;
  $("abSideImgB").style.width = pxW;
  $("abSideImgB").style.height = pxH;
  $("abDiffCanvas").style.width = pxW;
  $("abDiffCanvas").style.height = pxH;
  return true;
}

function computeABFitScale() {
  const vp = $("abViewport");
  const { w, h } = getABNaturalDims();
  if (!vp || !w || !h) return null;
  let availW, availH;
  if (state.ab.mode === "side") {
    const paneA = $("abSidePaneA");
    const pw = (paneA && paneA.clientWidth) || Math.floor((vp.clientWidth - 2) / 2);
    const ph = (paneA && paneA.clientHeight) || vp.clientHeight;
    availW = Math.max(64, pw - 12);
    availH = Math.max(64, ph - 12);
  } else {
    availW = Math.max(64, vp.clientWidth - 28);
    availH = Math.max(64, vp.clientHeight - 28);
  }
  const raw = Math.min(availW / w, availH / h);
  return Math.max(0.05, Math.min(4.0, raw));
}

function setABFitMode() {
  state.ab.fitMode = true;
  state.ab.panX = 0;
  state.ab.panY = 0;
  applyABTransform();
}

function applyABTransform() {
  const hasDims = syncABNaturalSizes();
  if (state.ab.fitMode && hasDims) {
    const fs = computeABFitScale();
    if (fs !== null) state.ab.scale = fs;
  }
  const s = state.ab.scale;
  const tf = `translate(${state.ab.panX.toFixed(1)}px, ${state.ab.panY.toFixed(1)}px) scale(${s.toFixed(4)})`;
  const op = hasDims ? "1" : "0";
  $("abTransformLayer").style.transform = tf;
  $("abTransformLayer").style.opacity = op;
  const sideA = $("abSideLayerA");
  const sideB = $("abSideLayerB");
  if (sideA) { sideA.style.transform = tf; sideA.style.opacity = op; }
  if (sideB) { sideB.style.transform = tf; sideB.style.opacity = op; }
  $("abZoomFit").classList.toggle("active-toggle", state.ab.fitMode);
  $("abZoomBadge").textContent = hasDims ? `${Math.round(s * 100)}%` : "–";
  $("abZoomBadge").classList.toggle("active-toggle", !state.ab.fitMode && Math.abs(s - 1.0) < 0.005);
  $("abZoomOut").disabled = !state.ab.fitMode && s <= AB_MIN_SCALE + 1e-4;
  $("abZoomIn").disabled = !state.ab.fitMode && s >= AB_MAX_SCALE - 1e-4;
}

function zoomABAt(nextScale, clientX = null, clientY = null) {
  const clamped = Math.max(AB_MIN_SCALE, Math.min(AB_MAX_SCALE, nextScale));
  const oldScale = state.ab.scale || 1.0;
  state.ab.fitMode = false;
  let anchorEl = $("abViewport");
  if (state.ab.mode === "side" && clientX !== null) {
    const paneA = $("abSidePaneA");
    const paneB = $("abSidePaneB");
    if (paneA && paneB) {
      const rA = paneA.getBoundingClientRect();
      anchorEl = clientX <= rA.right ? paneA : paneB;
    }
  }
  if (clientX !== null && clientY !== null && anchorEl) {
    const rect = anchorEl.getBoundingClientRect();
    const cx = clientX - (rect.left + rect.width / 2);
    const cy = clientY - (rect.top + rect.height / 2);
    const ratio = clamped / oldScale;
    state.ab.panX = cx - (cx - state.ab.panX) * ratio;
    state.ab.panY = cy - (cy - state.ab.panY) * ratio;
  } else if (Math.abs(clamped - oldScale) > 1e-4) {
    const ratio = clamped / oldScale;
    state.ab.panX *= ratio;
    state.ab.panY *= ratio;
  }
  state.ab.scale = clamped;
  applyABTransform();
}

function stepABZoom(dir) {
  const cur = state.ab.scale || 1.0;
  let target;
  if (dir > 0) {
    target = AB_ZOOM_STOPS.find((s) => s > cur + 0.005) ?? AB_MAX_SCALE;
  } else {
    const below = AB_ZOOM_STOPS.filter((s) => s < cur - 0.005);
    target = below.length ? below[below.length - 1] : AB_MIN_SCALE;
  }
  zoomABAt(target);
}

export function openABCompare(sampleName, preferredModelB = null, preferredFrame = null) {
  const res = state.selectedResult;
  if (!res) return;
  if (preferredModelB && [...$("abModelB").options].some((o) => o.value === preferredModelB)) {
    $("abModelB").value = preferredModelB;
    state.ab.modelB = preferredModelB;
  }
  if (sampleName && [...$("abSample").options].some((o) => o.value === sampleName)) {
    $("abSample").value = sampleName;
    state.ab.sample = sampleName;
  }
  if (preferredFrame !== null && preferredFrame !== undefined) {
    state.ab.frame = Number(preferredFrame);
  }
  if (state.ab.fitMode) {
    state.ab.panX = 0;
    state.ab.panY = 0;
  }
  showResultsStage("compare");
  renderABStage();
}

function lookupMetrics(res, model, sample, step) {
  const lat = (res.final_rows || []).find((r) => r.model === model && r.sample === sample)
    || (res.rows || []).filter((r) => r.model === model && r.sample === sample).slice(-1)[0]
    || null;
  const pxList = (res.pixel_rows || []).filter((r) => r.model === model && r.sample === sample);
  const px = pxList.find((r) => Number(r.step) === Number(step)) || pxList.slice(-1)[0] || null;
  return { lat, px };
}

function sortedSamplesForAB(res, sortBy) {
  const imgs = res.images || {};
  const sampleSet = new Set();
  for (const byS of Object.values(imgs)) {
    for (const s of Object.keys(byS || {})) sampleSet.add(s);
  }
  const samples = [...sampleSet];
  const ref = res.reference;
  const cands = Object.keys(imgs).filter((m) => m !== ref);
  if (sortBy === "name" || !cands.length) return samples.sort();

  const spec = {
    patch_lpips: { src: "px", k: "px_lpips_patch", desc: true },
    lpips: { src: "px", k: "px_lpips", desc: true },
    dists: { src: "px", k: "px_dists", desc: true },
    snr: { src: "lat", k: "snr_db", desc: false },
  }[sortBy] || { src: "px", k: "px_lpips", desc: true };

  const score = (s) => {
    const vals = cands.map((m) => {
      const mm = lookupMetrics(res, m, s, state.ab.step);
      const obj = spec.src === "px" ? mm.px : mm.lat;
      return obj && !isNil(obj[spec.k]) ? Number(obj[spec.k]) : null;
    }).filter((v) => v !== null);
    if (!vals.length) return spec.desc ? -Infinity : Infinity;
    return spec.desc ? Math.max(...vals) : Math.min(...vals);
  };
  return samples.sort((a, b) => (spec.desc ? score(b) - score(a) : score(a) - score(b)) || a.localeCompare(b));
}

function filesForStep(res, model, sample, step) {
  const files = ((res.images || {})[model] || {})[sample] || [];
  if (!files.length) return [];
  let matched = files.filter((f) => stepOf(f) === Number(step));
  if (!matched.length) {
    const lastStep = Math.max(...files.map((f) => stepOf(f)));
    matched = lastStep >= 0 ? files.filter((f) => stepOf(f) === lastStep) : [files[files.length - 1]];
  }
  return [...matched].sort((a, b) => (frameOf(a) ?? -1) - (frameOf(b) ?? -1));
}

function framesForStep(res, sample, step, models = null) {
  const imgs = (res && res.images) || {};
  const list = Array.isArray(models) && models.length ? models : Object.keys(imgs);
  const fset = new Set();
  for (const m of list) {
    for (const f of filesForStep(res, m, sample, step)) {
      const fr = frameOf(f);
      if (fr !== null) fset.add(fr);
    }
  }
  return [...fset].sort((a, b) => a - b);
}

function findImageFile(res, model, sample, step, frame = state.ab.frame) {
  const matched = filesForStep(res, model, sample, step);
  if (!matched.length) return null;
  if (frame !== null && frame !== undefined) {
    const exact = matched.find((f) => frameOf(f) === Number(frame));
    if (exact) return exact;
  }
  return matched[0];
}

function syncABFrameSelect(res, mA, mB, sample, step) {
  const grp = $("abFrameGroup");
  const sel = $("abFrame");
  const frames = framesForStep(res, sample, step, [mA, mB]);
  if (!grp || !sel) return frames;
  if (frames.length <= 1) {
    state.ab.frame = frames.length === 1 ? frames[0] : null;
    grp.classList.add("hidden");
    sel.innerHTML = "";
    return frames;
  }
  const cur = state.ab.frame;
  const nextFrame = (cur !== null && cur !== undefined && frames.includes(Number(cur)))
    ? Number(cur)
    : frames[Math.floor((frames.length - 1) / 2)];
  state.ab.frame = nextFrame;
  fillSelectOptions(
    sel,
    frames.map((fr, idx) => ({ value: String(fr), label: `f${fr} (${idx + 1}/${frames.length})` })),
    { preserveValue: false }
  );
  sel.value = String(nextFrame);
  grp.classList.remove("hidden");
  return frames;
}

function renderOverviewPreviewGrid() {
  const res = state.selectedResult;
  const run = state.selectedRun;
  const card = $("resPreviewCard");
  const grid = $("resPreviewGrid");
  if (!res || !run) { card.classList.add("hidden"); return; }

  const imgs = res.images || {};
  const imgModels = Object.keys(imgs).filter((m) => Object.keys(imgs[m] || {}).length > 0);
  if (!imgModels.length) { card.classList.add("hidden"); return; }
  card.classList.remove("hidden");

  const sortBy = $("ovSortBy").value;
  $("abSortBy").value = sortBy;
  const samples = sortedSamplesForAB(res, sortBy);
  const thumbModel = $("ovThumbModel").value || res.reference || imgModels[0];
  const ref = res.reference;
  const cands = imgModels.filter((m) => m !== ref);
  const step = state.ab.step;

  const hasAnyMulti = samples.some((s) => {
    const sf = filesForStep(res, thumbModel, s, step);
    return (sf.length ? sf : filesForStep(res, imgModels[0], s, step)).length > 1;
  });
  $("ovPreviewHint").textContent = hasAnyMulti
    ? `${samples.length} sample(s) · hover thumbnail to scrub frames · click for A/B Compare`
    : `${samples.length} sample(s) · click any preview for A/B Compare`;

  const multiMeta = new Map();

  grid.innerHTML = samples.map((s) => {
    let stepFiles = filesForStep(res, thumbModel, s, step);
    if (!stepFiles.length) stepFiles = filesForStep(res, imgModels[0], s, step);
    const urls = stepFiles.map((f) => api.compareImageUrl(run, f));
    const frameNums = stepFiles.map((f) => frameOf(f));
    const isMulti = urls.length > 1;
    const restIdx = isMulti ? Math.floor((urls.length - 1) / 2) : 0;
    const url = urls[restIdx] || "";
    if (isMulti) {
      multiMeta.set(s, { urls, frameNums, restIdx });
    }
    const inspectModels = (thumbModel !== ref && cands.includes(thumbModel)) ? [thumbModel] : cands;
    let worstLp = null, worstPatch = null, worstDi = null, worstSnr = null;
    for (const m of inspectModels) {
      const mm = lookupMetrics(res, m, s, step);
      if (mm.px) {
        if (!isNil(mm.px.px_lpips)) worstLp = worstLp === null ? mm.px.px_lpips : Math.max(worstLp, mm.px.px_lpips);
        if (!isNil(mm.px.px_lpips_patch)) worstPatch = worstPatch === null ? mm.px.px_lpips_patch : Math.max(worstPatch, mm.px.px_lpips_patch);
        if (!isNil(mm.px.px_dists)) worstDi = worstDi === null ? mm.px.px_dists : Math.max(worstDi, mm.px.px_dists);
      }
      if (mm.lat && !isNil(mm.lat.snr_db)) {
        worstSnr = worstSnr === null ? mm.lat.snr_db : Math.min(worstSnr, mm.lat.snr_db);
      }
    }
    const metrics = [];
    if (worstLp !== null) metrics.push(`<span>LP ${fix(worstLp, 3)}</span>`);
    if (worstPatch !== null) {
      const warnCls = worstPatch >= 0.45 ? ' class="text-warn"' : "";
      metrics.push(`<span${warnCls}>P ${fix(worstPatch, 2)}</span>`);
    }
    if (worstDi !== null) metrics.push(`<span>DI ${fix(worstDi, 3)}</span>`);
    if (worstSnr !== null) metrics.push(`<span>SNR ${fix(worstSnr, 1)}</span>`);
    const multiOverlay = isMulti
      ? `<span class="preview-frame-badge">f${frameNums[restIdx] ?? restIdx} · ${restIdx + 1}/${urls.length}</span>`
        + `<div class="preview-scrub-bar">${urls.map((_, i) => `<span class="preview-scrub-seg${i === restIdx ? " active" : ""}"></span>`).join("")}</div>`
      : "";
    return `<div class="preview-card" data-open-sample="${esc(s)}">
      <div class="preview-thumb">${url ? `<img src="${url}" loading="lazy" alt="${esc(s)}">` : ""}${multiOverlay}</div>
      <div class="preview-body">
        <div class="preview-title" title="${esc(s)}">${esc(s)}</div>
        <div class="preview-metrics">${metrics.join("") || '<span class="muted">no metrics</span>'}</div>
      </div>
    </div>`;
  }).join("");

  grid.querySelectorAll(".preview-card[data-open-sample]").forEach((el) => {
    const s = el.dataset.openSample;
    const mm = multiMeta.get(s);
    let hoveredIdx = mm ? mm.restIdx : 0;
    if (mm) {
      const thumb = el.querySelector(".preview-thumb");
      const img = thumb && thumb.querySelector("img");
      const badge = thumb && thumb.querySelector(".preview-frame-badge");
      const segs = thumb ? [...thumb.querySelectorAll(".preview-scrub-seg")] : [];
      let preloaded = false;
      const setIdx = (idx) => {
        if (idx === hoveredIdx) return;
        hoveredIdx = idx;
        if (img) img.src = mm.urls[idx];
        if (badge) badge.textContent = `f${mm.frameNums[idx] ?? idx} · ${idx + 1}/${mm.urls.length}`;
        segs.forEach((sg, i) => sg.classList.toggle("active", i === idx));
      };
      if (thumb) {
        thumb.addEventListener("mouseenter", () => {
          if (preloaded) return;
          preloaded = true;
          mm.urls.forEach((u) => { const im = new Image(); im.src = u; });
        });
        thumb.addEventListener("mousemove", (e) => {
          const rect = thumb.getBoundingClientRect();
          if (rect.width <= 0) return;
          const frac = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
          setIdx(Math.floor(frac * mm.urls.length));
        });
        thumb.addEventListener("mouseleave", () => setIdx(mm.restIdx));
      }
    }
    el.addEventListener("click", () => {
      const candB = (thumbModel !== ref && cands.includes(thumbModel)) ? thumbModel : null;
      const prefFrame = mm ? mm.frameNums[hoveredIdx] : null;
      openABCompare(s, candB, prefFrame);
    });
  });
}

export function setupABViewer(runName, res) {
  state.ab.fitMode = true;
  state.ab.panX = 0;
  state.ab.panY = 0;
  state.ab.frame = null;
  showResultsStage("overview");
  const summaryRow = state.runs.find((r) => r.name === runName);
  $("abRunPill").textContent = (summaryRow && summaryRow.display_title) || runName;
  $("abRunPill").title = runName;

  const imgs = res.images || {};
  const imgModels = Object.keys(imgs).filter((m) => Object.keys(imgs[m] || {}).length > 0);
  if (imgModels.length < 1) {
    $("resPreviewCard").classList.add("hidden");
    return;
  }

  const ref = res.reference && imgModels.includes(res.reference) ? res.reference : imgModels[0];
  const orderedModels = [ref, ...imgModels.filter((m) => m !== ref).sort()];
  fillSelectOptions($("ovThumbModel"), orderedModels.map((m) => ({
    value: m,
    label: m === ref ? `${m} (ref)` : m,
  })), { preserveValue: false });
  $("ovThumbModel").value = ref;

  fillSelectOptions($("abModelA"), orderedModels, { preserveValue: false });
  fillSelectOptions($("abModelB"), orderedModels, { preserveValue: false });
  $("abModelA").value = ref;
  $("abModelB").value = orderedModels[1] || ref;
  state.ab.modelA = $("abModelA").value;
  state.ab.modelB = $("abModelB").value;

  const stepSet = new Set();
  for (const m of orderedModels) {
    for (const files of Object.values(imgs[m] || {})) {
      for (const f of files || []) {
        const st = stepOf(f);
        if (st >= 0) stepSet.add(st);
      }
    }
  }
  const steps = [...stepSet].sort((a, b) => a - b);
  fillSelectOptions($("abStep"), steps.map((st) => ({ value: String(st), label: `step ${st}` })), { preserveValue: false });
  const lastStep = steps.length ? steps[steps.length - 1] : 0;
  $("abStep").value = String(lastStep);
  state.ab.step = lastStep;

  refreshABSampleSelect();
  renderOverviewPreviewGrid();
}

function refreshABSampleSelect() {
  const res = state.selectedResult;
  if (!res) return;
  const sortBy = $("abSortBy").value;
  const samples = sortedSamplesForAB(res, sortBy);
  fillSelectOptions($("abSample"), samples, { preserveValue: true });
  if (!state.ab.sample || !samples.includes(state.ab.sample)) {
    state.ab.sample = samples[0] || "";
  }
  $("abSample").value = state.ab.sample;
}

function applySplitPosition(pct) {
  const p = Math.max(0, Math.min(100, pct));
  state.ab.splitPct = p;
  $("abRange").value = String(Math.round(p));
  $("abSplitPct").textContent = `${Math.round(p)}%`;
  $("abImgB").style.clipPath = `inset(0 0 0 ${p}%)`;
  $("abDivider").style.left = `${p}%`;
}

function renderABHudAndCard(res, mA, mB, sample, step) {
  const ref = res.reference;
  const isARef = mA === ref;
  const isBRef = mB === ref;
  const infoA = isARef ? null : lookupMetrics(res, mA, sample, step);
  const infoB = isBRef ? null : lookupMetrics(res, mB, sample, step);

  const hudParts = [];
  const primary = infoB || infoA;
  const primaryName = infoB ? mB : mA;
  if (!isARef && !isBRef && mA !== mB && (infoA || infoB)) {
    const fmtSide = (tag, info) => {
      if (!info) return `<span><strong>${tag}</strong> –</span>`;
      const bits = [`<strong>${tag}</strong>`];
      if (info.px) {
        if (!isNil(info.px.px_psnr)) bits.push(`PSNR ${fix(info.px.px_psnr, 1)}`);
        if (!isNil(info.px.px_ms_ssim)) bits.push(`MS ${fix(info.px.px_ms_ssim, 3)}`);
        if (!isNil(info.px.px_lpips)) bits.push(`LP ${fix(info.px.px_lpips, 3)}`);
        if (!isNil(info.px.px_dists)) bits.push(`DI ${fix(info.px.px_dists, 3)}`);
      }
      if (bits.length === 1 && info.lat && !isNil(info.lat.snr_db)) {
        bits.push(`SNR ${fix(info.lat.snr_db, 1)}`);
      }
      return `<span>${bits.join(" · ")}</span>`;
    };
    hudParts.push(fmtSide("A", infoA));
    hudParts.push(`<span class="h-sep">|</span>`);
    hudParts.push(fmtSide("B", infoB));
  } else if (primary) {
    hudParts.push(`<span><strong>${esc(primaryName)}</strong> vs ${esc(ref)}</span>`);
    if (primary.px) {
      if (!isNil(primary.px.px_psnr)) {
        const psnr = primary.px.px_psnr;
        const c = psnr >= 25 ? "h-ok" : (psnr < 18 ? "h-err" : "");
        hudParts.push(`<span class="${c}">PSNR ${fix(psnr, 1)}</span>`);
      }
      if (!isNil(primary.px.px_ms_ssim)) hudParts.push(`<span>MS ${fix(primary.px.px_ms_ssim, 3)}</span>`);
      if (!isNil(primary.px.px_lpips)) hudParts.push(`<span>LP ${fix(primary.px.px_lpips, 3)}</span>`);
      if (!isNil(primary.px.px_lpips_patch)) {
        const pv = primary.px.px_lpips_patch;
        hudParts.push(`<span class="${pv >= 0.45 ? "h-warn" : ""}">Patch ${fix(pv, 3)}</span>`);
      }
      if (!isNil(primary.px.px_dists)) hudParts.push(`<span>DISTS ${fix(primary.px.px_dists, 3)}</span>`);
    } else if (primary.lat && !isNil(primary.lat.snr_db)) {
      const snr = primary.lat.snr_db;
      const c = snr >= 15 ? "h-ok" : (snr < 9 ? "h-err" : "");
      hudParts.push(`<span class="${c}">SNR ${fix(snr, 2)} dB</span>`);
    }
  } else {
    hudParts.push(`<span>Reference (${esc(ref)})</span>`);
  }
  const showHud = $("abHudToggle").checked;
  $("abHud").innerHTML = hudParts.join("");
  $("abHud").classList.toggle("hidden", !showHud);

  const rows = [
    ["SNR (dB)", "lat", "snr_db", 2, true],
    ["LPIPS ↓", "px", "px_lpips", 4, false],
    ["Patch LP ↓", "px", "px_lpips_patch", 4, false],
    ["DISTS ↓", "px", "px_dists", 4, false],
    ["MS-SSIM ↑", "px", "px_ms_ssim", 4, true],
    ["PSNR ↑", "px", "px_psnr", 2, true],
    ["Cosine ↑", "lat", "cos", 5, true],
    ["Var Ratio", "lat", "var_ratio", 3, null],
  ];
  const frameTag = state.ab.frame !== null && state.ab.frame !== undefined ? ` · f${esc(state.ab.frame)}` : "";
  let card = `<div class="ab-card-title">${esc(sample)} · step ${esc(step)}${frameTag}</div>`;
  const promptObj = (res.samples || []).find((s) => s.name === sample);
  if (promptObj && promptObj.prompt) {
    card += `<div class="ab-prompt-box">${esc(promptObj.prompt)}</div>`;
  }
  const timingMap = res.timing || {};
  const secOf = (m) => (timingMap[m] && timingMap[m].per_sample ? timingMap[m].per_sample[sample] : null);

  if (!isARef && !isBRef && mA !== mB) {
    const fmtDelta = (diff, d, suffix = "") => {
      if (isNil(diff)) return "";
      const dd = Math.min(d, 4);
      const sign = diff > 0 ? "+" : "";
      return `${sign}${Number(diff).toFixed(dd)}${suffix}`;
    };
    card += `<div class="ab-card-sub"><strong>A:</strong> ${esc(mA)}<br><strong>B:</strong> ${esc(mB)}<br>vs ${esc(ref)}</div>`;
    card += `<table class="ab-metric-cmp"><thead><tr><th>metric</th><th>A</th><th>B</th><th>Δ (B−A)</th></tr></thead><tbody>`;
    for (const [label, src, key, d, hi] of rows) {
      const va = infoA && infoA[src] ? infoA[src][key] : null;
      const vb = infoB && infoB[src] ? infoB[src][key] : null;
      if (isNil(va) && isNil(vb)) continue;
      let clsA = "", clsB = "", deltaStr = "–";
      if (!isNil(va) && !isNil(vb)) {
        const diff = Number(vb) - Number(va);
        deltaStr = fmtDelta(diff, d);
        if (hi !== null && Math.abs(diff) > 1e-9) {
          const bWins = hi ? diff > 0 : diff < 0;
          clsA = bWins ? "lose" : "win";
          clsB = bWins ? "win" : "lose";
        }
      }
      card += `<tr><td>${label}</td><td class="${clsA}">${fix(va, d)}</td><td class="${clsB}">${fix(vb, d)}</td><td class="delta ${clsB}">${deltaStr}</td></tr>`;
    }
    const sA = secOf(mA);
    const sB = secOf(mB);
    if (!isNil(sA) || !isNil(sB)) {
      let tClsA = "", tClsB = "", tDelta = "–";
      if (!isNil(sA) && !isNil(sB)) {
        const dt = Number(sB) - Number(sA);
        tDelta = fmtDelta(dt, 2, "s");
        if (Math.abs(dt) > 0.005) {
          const bFaster = dt < 0;
          tClsA = bFaster ? "lose" : "win";
          tClsB = bFaster ? "win" : "lose";
        }
      }
      card += `<tr><td>Gen time</td><td class="${tClsA}">${isNil(sA) ? "–" : fix(sA, 2) + "s"}</td><td class="${tClsB}">${isNil(sB) ? "–" : fix(sB, 2) + "s"}</td><td class="delta ${tClsB}">${tDelta}</td></tr>`;
    }
    card += `</tbody></table>`;
  } else {
    const sideLabel = (!isARef && isBRef) ? `A: ${mA} vs ${ref}` : `B: ${primaryName} vs ${ref}`;
    card += `<div class="ab-card-sub">${esc(sideLabel)}</div>`;
    for (const [label, src, key, d] of rows) {
      const v = primary && primary[src] ? primary[src][key] : null;
      if (isNil(v)) continue;
      card += `<div class="ab-metric-row"><span class="mk">${label}</span><span class="mv">${fix(v, d)}</span></div>`;
    }
    const sP = secOf(primaryName);
    const sR = secOf(ref);
    if (!isNil(sP)) {
      const refBit = !isNil(sR) ? ` (ref ${fix(sR, 2)}s)` : "";
      card += `<div class="ab-metric-row"><span class="mk">Gen time</span><span class="mv">${fix(sP, 2)}s${refBit}</span></div>`;
    }
  }
  const frameHint = !$("abFrameGroup")?.classList.contains("hidden") ? " · [/]: frame" : "";
  card += `<div class="ab-controls-hint">Ctrl+Wheel: zoom · Space+Drag: pan<br>Double-click / 0: Fit · ←/→: sample${frameHint} · F: Fullscreen · Esc: Back</div>`;
  $("abMetricsCard").innerHTML = card;
}

function render5xDiffCanvas(imgA, imgB) {
  const canvas = $("abDiffCanvas");
  const w = imgA.naturalWidth;
  const h = imgA.naturalHeight;
  if (!w || !h || !imgB.naturalWidth) return;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(imgA, 0, 0, w, h);
  const dA = ctx.getImageData(0, 0, w, h).data;
  ctx.drawImage(imgB, 0, 0, w, h);
  const dB = ctx.getImageData(0, 0, w, h).data;
  const out = ctx.createImageData(w, h);
  fill5xDiffRgba(dA, dB, out.data);
  ctx.putImageData(out, 0, 0);
}

function preloadImage(url) {
  if (!url) return Promise.resolve(null);
  return new Promise((resolve) => {
    const im = new Image();
    im.onload = () => {
      if (im.decode) im.decode().then(() => resolve(im)).catch(() => resolve(im));
      else resolve(im);
    };
    im.onerror = () => resolve(null);
    im.src = url;
  });
}

function renderABStage() {
  const res = state.selectedResult;
  const run = state.selectedRun;
  if (!res || !run) return;

  const mA = $("abModelA").value;
  const mB = $("abModelB").value;
  const sample = $("abSample").value;
  const step = Number($("abStep").value);
  state.ab.modelA = mA;
  state.ab.modelB = mB;
  state.ab.sample = sample;
  state.ab.step = step;
  syncABFrameSelect(res, mA, mB, sample, step);

  const fA = findImageFile(res, mA, sample, step, state.ab.frame);
  const fB = findImageFile(res, mB, sample, step, state.ab.frame);
  const urlA = fA ? api.compareImageUrl(run, fA) : "";
  const urlB = fB ? api.compareImageUrl(run, fB) : "";

  const mode = state.ab.mode;
  const isSide = mode === "side";
  $("abModeSplit").classList.toggle("active-toggle", mode === "split");
  $("abModeSide").classList.toggle("active-toggle", isSide);
  $("abModeDiff").classList.toggle("active-toggle", mode === "diff");
  $("abViewport").classList.toggle("side-mode", isSide);
  $("abTransformLayer").classList.toggle("hidden", isSide);
  $("abSplitCanvas").classList.toggle("hidden", mode !== "split");
  $("abSideGrid").classList.toggle("hidden", !isSide);
  $("abDiffWrap").classList.toggle("hidden", mode !== "diff");
  $("abSliderControls").classList.toggle("hidden", mode !== "split");

  $("abTagA").textContent = mode === "diff" ? `5× |${mA} − ${mB}|` : `A: ${mA}`;
  $("abTagB").textContent = `B: ${mB}`;
  $("abTagB").classList.toggle("hidden", mode === "diff");

  renderABHudAndCard(res, mA, mB, sample, step);
  if (abExport) abExport.refreshUI();
  if (getABNaturalDims().w > 0) {
    applyABTransform();
  }

  const seq = ++state.abLoadSeq;
  Promise.all([preloadImage(urlA), preloadImage(urlB)]).then(() => {
    if (seq !== state.abLoadSeq) return;
    const imgA = $("abImgA");
    const imgB = $("abImgB");
    if (state.ab.fitMode) {
      state.ab.panX = 0;
      state.ab.panY = 0;
    }
    if (urlA) { imgA.src = urlA; $("abSideImgA").src = urlA; }
    if (urlB) { imgB.src = urlB; $("abSideImgB").src = urlB; }
    requestAnimationFrame(() => {
      if (seq !== state.abLoadSeq) return;
      applySplitPosition(state.ab.splitPct);
      applyABTransform();
      if (state.ab.mode === "diff" && imgA.naturalWidth && imgB.naturalWidth) {
        render5xDiffCanvas(imgA, imgB);
      }
      if (abExport) abExport.refreshUI();
    });
  });
}


export function initABViewer() {
  const vp = $("abViewport");
  const canvas = $("abSplitCanvas");

  const setSplitFromClientX = (clientX) => {
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0) return;
    applySplitPosition(((clientX - rect.left) / rect.width) * 100);
  };

  vp.addEventListener("wheel", (e) => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : (1 / 1.18);
    zoomABAt(state.ab.scale * factor, e.clientX, e.clientY);
  }, { passive: false });

  vp.addEventListener("dblclick", () => setABFitMode());

  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      if (state.view === "results" && state.ab.view === "compare" && state.ab.fitMode) {
        applyABTransform();
      }
    }).observe(vp);
  }

  vp.addEventListener("pointerdown", (e) => {
    const wantPan = state.ab.spaceDown || e.button === 1 || state.ab.mode !== "split";
    if (wantPan) {
      e.preventDefault();
      state.ab.panning = true;
      state.ab.panStartX = e.clientX;
      state.ab.panStartY = e.clientY;
      state.ab.panOrigX = state.ab.panX;
      state.ab.panOrigY = state.ab.panY;
      vp.classList.add("panning");
      try { vp.setPointerCapture(e.pointerId); } catch (_) {}
      return;
    }
    if (state.ab.mode === "split" && e.button === 0) {
      state.ab.dragging = true;
      try { vp.setPointerCapture(e.pointerId); } catch (_) {}
      setSplitFromClientX(e.clientX);
    }
  });

  vp.addEventListener("pointermove", (e) => {
    if (state.ab.panning) {
      state.ab.panX = state.ab.panOrigX + (e.clientX - state.ab.panStartX);
      state.ab.panY = state.ab.panOrigY + (e.clientY - state.ab.panStartY);
      applyABTransform();
    } else if (state.ab.dragging) {
      setSplitFromClientX(e.clientX);
    }
  });

  const endPointer = () => {
    state.ab.dragging = false;
    state.ab.panning = false;
    vp.classList.remove("panning");
  };
  vp.addEventListener("pointerup", endPointer);
  vp.addEventListener("pointercancel", endPointer);

  const stepSample = (delta) => {
    const sel = $("abSample");
    if (!sel.options.length) return;
    const next = (sel.selectedIndex + delta + sel.options.length) % sel.options.length;
    sel.selectedIndex = next;
    renderABStage();
  };

  const stepFrame = (delta) => {
    const sel = $("abFrame");
    if (!sel || sel.options.length <= 1 || $("abFrameGroup")?.classList.contains("hidden")) return;
    const next = (sel.selectedIndex + delta + sel.options.length) % sel.options.length;
    sel.selectedIndex = next;
    state.ab.frame = Number(sel.value);
    renderABStage();
  };

  document.addEventListener("fullscreenchange", () => {
    const sec = $("abSection");
    if (!document.fullscreenElement && state.ab.fullscreen) {
      state.ab.fullscreen = false;
      if (sec) sec.classList.remove("ab-fullscreen");
      document.body.classList.remove("ab-is-fullscreen");
      updateABFullscreenUI();
      requestAnimationFrame(() => applyABTransform());
    } else if (document.fullscreenElement === sec) {
      state.ab.fullscreen = true;
      sec.classList.add("ab-fullscreen");
      document.body.classList.add("ab-is-fullscreen");
      updateABFullscreenUI();
      requestAnimationFrame(() => applyABTransform());
    }
  });

  document.addEventListener("keydown", (e) => {
    if (state.view !== "results" || state.ab.view !== "compare") return;
    if (e.key === "Escape" && abExport && abExport.isOpen()) {
      e.preventDefault();
      abExport.close();
      return;
    }
    if (e.key === "Escape" && state.ab.fullscreen && !isAnyModalOpen()) {
      e.preventDefault();
      exitABFullscreen();
      return;
    }
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.code === "Space") {
      e.preventDefault();
      state.ab.spaceDown = true;
      vp.classList.add("pan-ready");
    } else if (e.key === "ArrowLeft") {
      stepSample(-1);
    } else if (e.key === "ArrowRight") {
      stepSample(1);
    } else if (e.key === "[") {
      stepFrame(-1);
    } else if (e.key === "]") {
      stepFrame(1);
    } else if (e.key === "0") {
      setABFitMode();
    } else if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      toggleABFullscreen();
    } else if (e.key === "Escape" && !isAnyModalOpen()) {
      showResultsStage("overview");
    }
  });
  document.addEventListener("keyup", (e) => {
    if (e.code === "Space") {
      state.ab.spaceDown = false;
      vp.classList.remove("pan-ready");
    }
  });

  $("abBackBtn").addEventListener("click", () => showResultsStage("overview"));
  $("ovSortBy").addEventListener("change", () => {
    $("abSortBy").value = $("ovSortBy").value;
    refreshABSampleSelect();
    renderOverviewPreviewGrid();
  });
  $("ovThumbModel").addEventListener("change", renderOverviewPreviewGrid);
  $("abRange").addEventListener("input", (e) => applySplitPosition(Number(e.target.value)));
  $("abSortBy").addEventListener("change", () => {
    $("ovSortBy").value = $("abSortBy").value;
    refreshABSampleSelect();
    renderOverviewPreviewGrid();
    renderABStage();
  });

  // Auto-swap A <-> B if user picks the same model on both sides
  $("abModelA").addEventListener("change", () => {
    const nextA = $("abModelA").value;
    if (nextA && nextA === state.ab.modelB && state.ab.modelA && state.ab.modelA !== nextA) {
      $("abModelB").value = state.ab.modelA;
    }
    renderABStage();
  });
  $("abModelB").addEventListener("change", () => {
    const nextB = $("abModelB").value;
    if (nextB && nextB === state.ab.modelA && state.ab.modelB && state.ab.modelB !== nextB) {
      $("abModelA").value = state.ab.modelB;
    }
    renderABStage();
  });
  $("abSwapModels").addEventListener("click", () => {
    const a = $("abModelA").value;
    const b = $("abModelB").value;
    if (!a || !b || a === b) return;
    $("abModelA").value = b;
    $("abModelB").value = a;
    renderABStage();
  });
  for (const id of ["abSample", "abStep", "abHudToggle"]) {
    $(id).addEventListener("change", renderABStage);
  }
  $("abFrame")?.addEventListener("change", () => {
    state.ab.frame = $("abFrame").value !== "" ? Number($("abFrame").value) : null;
    renderABStage();
  });
  $("abPrevFrame")?.addEventListener("click", () => stepFrame(-1));
  $("abNextFrame")?.addEventListener("click", () => stepFrame(1));
  $("abPrevSample").addEventListener("click", () => stepSample(-1));
  $("abNextSample").addEventListener("click", () => stepSample(1));

  $("abModeSplit").addEventListener("click", () => { state.ab.mode = "split"; renderABStage(); });
  $("abModeSide").addEventListener("click", () => { state.ab.mode = "side"; renderABStage(); });
  $("abModeDiff").addEventListener("click", () => { state.ab.mode = "diff"; renderABStage(); });
  $("abZoomIn").addEventListener("click", () => stepABZoom(1));
  $("abZoomOut").addEventListener("click", () => stepABZoom(-1));
  $("abZoomBadge").addEventListener("click", () => {
    state.ab.panX = 0;
    state.ab.panY = 0;
    zoomABAt(1.0);
  });
  $("abZoomFit").addEventListener("click", setABFitMode);
  $("abFullscreenBtn").addEventListener("click", toggleABFullscreen);
  abExport = initABExport({ findImageFile, lookupMetrics, preloadImage, getABNaturalDims });
}
