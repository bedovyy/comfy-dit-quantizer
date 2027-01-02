/**
 * 2-stage visual comparison viewer (Overview Preview Grid <-> A/B Split,
 * synchronized independent Side-by-Side zoom/pan, 5x Diff heatmap, Fullscreen,
 * plus dual-stream Video/Audio playback, frame scrub, and extracted-frame playback).
 */
import { api } from "../api.js";
import { $, esc, fillSelectOptions, fix, frameOf, hooks, isNil, state, stepOf } from "./state.js";
import { isAnyModalOpen } from "./modals.js";
import { fill5xDiffRgba, initABExport } from "./ab_export.js";

let abExport = null;
let abVideoRaf = null;
let abFrameTimer = null;
let abFrameNextAtMs = 0;
let abScrubbing = false;
let abLastSyncFixMs = 0;
let abActiveVideoMeta = { a: null, b: null, fps: 24, frames: 0, hasAudio: false };
let abActiveExtractedFrames = []; // [{ frame, urlA, urlB }]
let abLastRenderedSample = "";
let abLastVideoSample = "";

const AB_IMG_CACHE_MAX = 128;
const abImgCache = new Map(); // url -> Promise<HTMLImageElement | null>

function framePlaybackTiming() {
  const n = abActiveExtractedFrames.length;
  const fps = (Number.isFinite(abActiveVideoMeta.fps) && abActiveVideoMeta.fps > 0)
    ? abActiveVideoMeta.fps
    : 24;
  const lastF = n > 0 ? Number(abActiveExtractedFrames[n - 1].frame) : 0;
  const totalF = Math.max(Number(abActiveVideoMeta.frames) || 0, lastF + 1, n);
  const durSec = totalF / fps;
  // Distribute real video duration (`totalF / fps`) evenly across the N extracted keyframes.
  const stepMs = n > 1 ? (durSec / n) * 1000 : 300;
  return { fps, totalF, durSec, stepMs };
}

function nearestExtractedFrameForVideo() {
  if (!abActiveExtractedFrames.length) return state.ab.frame;
  const vidA = $("abVidA");
  const fps = abActiveVideoMeta.fps || 24;
  const curF = Math.round(((vidA && Number.isFinite(vidA.currentTime)) ? vidA.currentTime : 0) * fps);
  const best = abActiveExtractedFrames.reduce((acc, cur) => (
    !acc || Math.abs(cur.frame - curF) < Math.abs(acc.frame - curF) ? cur : acc
  ), null);
  return best ? best.frame : state.ab.frame;
}

function getExportFrame() {
  if (isVideoViewActive()) return nearestExtractedFrameForVideo();
  return state.ab.frame;
}

// ---------------------------------------------------------------------------
// Video / Media Helpers
// ---------------------------------------------------------------------------
function findVideoMeta(res, model, sample) {
  if (!res || !res.videos || !model || !sample) return null;
  const bySample = res.videos[model];
  if (!bySample || typeof bySample !== "object") return null;
  const meta = bySample[sample];
  return (meta && typeof meta === "object" && meta.file) ? meta : null;
}

function hasBothVideos(res, mA, mB, sample) {
  return Boolean(findVideoMeta(res, mA, sample) && findVideoMeta(res, mB, sample));
}

function isVideoViewActive() {
  return Boolean(
    state.ab.mediaMode === "video"
    && abActiveVideoMeta.a
    && abActiveVideoMeta.b
  );
}

function fmtSec(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0.00s";
  return `${sec.toFixed(2)}s`;
}

function stopPlaybackTimers() {
  if (abVideoRaf !== null) {
    cancelAnimationFrame(abVideoRaf);
    abVideoRaf = null;
  }
  if (abFrameTimer !== null) {
    clearTimeout(abFrameTimer);
    abFrameTimer = null;
  }
  abFrameNextAtMs = 0;
}

function updatePlayButtonUI() {
  const btn = $("abPlayBtn");
  if (!btn) return;
  const playing = Boolean(state.ab.playing);
  btn.textContent = playing ? "❚❚ Pause" : "▶ Play";
  btn.classList.toggle("playing", playing);
  btn.title = playing ? "Pause playback (Space)" : "Play (Space)";
}

export function pauseABPlayback() {
  state.ab.playing = false;
  stopPlaybackTimers();
  const vidA = $("abVidA");
  const vidB = $("abVidB");
  if (vidA && !vidA.paused) {
    try { vidA.pause(); } catch (_) {}
  }
  if (vidB && !vidB.paused) {
    try { vidB.pause(); } catch (_) {}
  }
  updatePlayButtonUI();
  if (abExport) abExport.refreshUI();
}

function applyAudioStateUI() {
  const vidA = $("abVidA");
  const vidB = $("abVidB");
  const inVideo = isVideoViewActive();
  const hasAudio = inVideo && Boolean(abActiveVideoMeta.hasAudio);
  const src = hasAudio ? state.ab.audioSource : "mute";
  const mode = state.ab.mode;
  const isSide = mode === "side";

  if (vidA) vidA.muted = !hasAudio || src !== "a";
  if (vidB) vidB.muted = !hasAudio || src !== "b";

  const grp = $("abAudioGroup");
  if (grp) grp.classList.toggle("hidden", !hasAudio);
  $("abAudioA")?.classList.toggle("audio-active", hasAudio && src === "a");
  $("abAudioB")?.classList.toggle("audio-active", hasAudio && src === "b");
  $("abAudioMute")?.classList.toggle("audio-muted", !hasAudio || src === "mute");

  // Non-occluding outer pane border matching the active audio button color.
  $("abSidePaneA")?.classList.toggle("audio-active", hasAudio && isSide && src === "a");
  $("abSidePaneB")?.classList.toggle("audio-active", hasAudio && isSide && src === "b");

  const splitCanvas = $("abSplitCanvas");
  if (splitCanvas) {
    splitCanvas.style.setProperty("--split-pct", `${state.ab.splitPct}%`);
    splitCanvas.classList.toggle("audio-a", hasAudio && mode === "split" && src === "a");
    splitCanvas.classList.toggle("audio-b", hasAudio && mode === "split" && src === "b");
  }
  $("abDiffWrap")?.classList.toggle(
    "audio-all",
    hasAudio && mode === "diff" && (src === "a" || src === "b")
  );

  const mA = state.ab.modelA || "";
  const mB = state.ab.modelB || "";
  const tagA = $("abTagA");
  const tagB = $("abTagB");
  if (tagA) {
    const audPrefixA = (hasAudio && src === "a" && mode !== "diff") ? "🔊 " : "";
    const diffAud = (hasAudio && mode === "diff" && src !== "mute") ? ` [🔊 ${src.toUpperCase()}]` : "";
    tagA.textContent = mode === "diff" ? `5× |${mA} − ${mB}|${diffAud}` : `${audPrefixA}A: ${mA}`;
    tagA.classList.toggle("audio-active", hasAudio && ((mode !== "diff" && src === "a") || (mode === "diff" && src !== "mute")));
  }
  if (tagB) {
    const audPrefixB = (hasAudio && src === "b") ? "🔊 " : "";
    tagB.textContent = `${audPrefixB}B: ${mB}`;
    tagB.classList.toggle("audio-active", hasAudio && mode !== "diff" && src === "b");
  }
  if (abExport) abExport.refreshUI();
}

function setAudioSource(next) {
  if (next === "a" || next === "b") {
    state.ab.audioSource = next;
    state.ab.lastAudioSide = next;
  } else {
    state.ab.audioSource = "mute";
  }
  applyAudioStateUI();
}

function toggleAudioSide() {
  if (!isVideoViewActive() || !abActiveVideoMeta.hasAudio) return;
  setAudioSource(state.ab.audioSource === "a" ? "b" : "a");
}

function toggleAudioMute() {
  if (!isVideoViewActive() || !abActiveVideoMeta.hasAudio) return;
  if (state.ab.audioSource === "mute") {
    setAudioSource(state.ab.lastAudioSide || "a");
  } else {
    setAudioSource("mute");
  }
}

function mountABMediaElements(showVideo, isSide) {
  const imgA = $("abImgA");
  const imgB = $("abImgB");
  const sideImgA = $("abSideImgA");
  const sideImgB = $("abSideImgB");
  const vidA = $("abVidA");
  const vidB = $("abVidB");
  const splitCanvas = $("abSplitCanvas");
  const divider = $("abDivider");
  const sideLayerA = $("abSideLayerA");
  const sideLayerB = $("abSideLayerB");
  if (!vidA || !vidB) return;

  imgA.classList.toggle("hidden", showVideo);
  imgB.classList.toggle("hidden", showVideo);
  sideImgA.classList.toggle("hidden", showVideo);
  sideImgB.classList.toggle("hidden", showVideo);

  if (!showVideo) {
    vidA.classList.add("hidden");
    vidB.classList.add("hidden");
    if (vidA.parentNode !== splitCanvas && splitCanvas) splitCanvas.insertBefore(vidA, divider);
    if (vidB.parentNode !== splitCanvas && splitCanvas) splitCanvas.insertBefore(vidB, divider);
    return;
  }

  const wasPlaying = state.ab.playing && !vidA.paused;
  const savedTime = Number.isFinite(vidA.currentTime) ? vidA.currentTime : 0;
  const isDiff = state.ab.mode === "diff";
  const diffWrap = $("abDiffWrap");

  vidA.classList.remove("hidden", "ab-vid-diff-src");
  vidB.classList.remove("hidden", "ab-vid-diff-src");
  if (isSide) {
    vidB.classList.remove("ab-img-b");
    vidB.style.clipPath = "";
    if (vidA.parentNode !== sideLayerA && sideLayerA) sideLayerA.appendChild(vidA);
    if (vidB.parentNode !== sideLayerB && sideLayerB) sideLayerB.appendChild(vidB);
  } else if (isDiff && diffWrap) {
    vidB.classList.remove("ab-img-b");
    vidB.style.clipPath = "";
    vidA.classList.add("ab-vid-diff-src");
    vidB.classList.add("ab-vid-diff-src");
    if (vidA.parentNode !== diffWrap) diffWrap.appendChild(vidA);
    if (vidB.parentNode !== diffWrap) diffWrap.appendChild(vidB);
  } else {
    vidB.classList.add("ab-img-b");
    if (vidA.parentNode !== splitCanvas && splitCanvas) splitCanvas.insertBefore(vidA, divider);
    if (vidB.parentNode !== splitCanvas && splitCanvas) splitCanvas.insertBefore(vidB, divider);
    vidB.style.clipPath = `inset(0 0 0 ${state.ab.splitPct}%)`;
  }

  if (savedTime > 0 && Math.abs((vidA.currentTime || 0) - savedTime) > 0.02) {
    try { vidA.currentTime = savedTime; } catch (_) {}
    try { vidB.currentTime = savedTime; } catch (_) {}
  }
  if (wasPlaying) {
    vidA.play().catch(() => {});
    vidB.play().catch(() => {});
  }
}

function updateVideoScrubUI() {
  const range = $("abScrubRange");
  const lbl = $("abScrubLabel");
  if (!range || !lbl) return;

  if (isVideoViewActive()) {
    const vidA = $("abVidA");
    const fps = abActiveVideoMeta.fps || 24;
    const dur = (vidA && Number.isFinite(vidA.duration) && vidA.duration > 0)
      ? vidA.duration
      : (abActiveVideoMeta.frames / Math.max(1e-3, fps));
    const totalF = abActiveVideoMeta.frames || Math.max(1, Math.round(dur * fps));
    const curT = (vidA && Number.isFinite(vidA.currentTime)) ? vidA.currentTime : 0;
    const curF = Math.max(0, Math.min(totalF - 1, Math.round(curT * fps)));
    range.min = "0";
    range.max = String(Math.max(0, totalF - 1));
    if (!abScrubbing) range.value = String(curF);
    lbl.textContent = `f${curF}/${totalF} · ${fmtSec(curT)}/${fmtSec(dur)}`;
  } else if (abActiveExtractedFrames.length > 1) {
    const idx = Math.max(
      0,
      abActiveExtractedFrames.findIndex((it) => it.frame === Number(state.ab.frame))
    );
    const total = abActiveExtractedFrames.length;
    const frNum = abActiveExtractedFrames[idx] ? abActiveExtractedFrames[idx].frame : idx;
    const { fps, totalF, durSec } = framePlaybackTiming();
    const curSec = frNum / fps;
    range.min = "0";
    range.max = String(Math.max(0, total - 1));
    if (!abScrubbing) range.value = String(idx);
    lbl.textContent = `f${frNum}/${totalF} (${idx + 1}/${total}) · ${fmtSec(curSec)}/${fmtSec(durSec)}`;
  }
}

function seekBothVideosToFrame(frameIdx) {
  const vidA = $("abVidA");
  const vidB = $("abVidB");
  if (!vidA || !vidB || !isVideoViewActive()) return;
  const fps = abActiveVideoMeta.fps || 24;
  const totalF = Math.max(1, abActiveVideoMeta.frames || Math.round((vidA.duration || 1) * fps));
  const clamped = Math.max(0, Math.min(totalF - 1, Math.round(frameIdx)));
  const maxT = (Number.isFinite(vidA.duration) && vidA.duration > 0)
    ? Math.max(0, vidA.duration - 0.005)
    : (totalF - 1) / fps;
  const t = Math.max(0, Math.min(maxT, clamped / fps));
  try { vidA.currentTime = t; } catch (_) {}
  try { vidB.currentTime = t; } catch (_) {}
  updateVideoScrubUI();
  if (state.ab.mode === "diff") {
    const onSeeked = () => {
      if (isVideoViewActive() && state.ab.mode === "diff") {
        render5xDiffCanvas(vidA, vidB);
      }
    };
    vidA.addEventListener("seeked", onSeeked, { once: true });
    vidB.addEventListener("seeked", onSeeked, { once: true });
  }
}

function videoSyncTick() {
  if (!state.ab.playing || !isVideoViewActive()) {
    abVideoRaf = null;
    return;
  }
  const vidA = $("abVidA");
  const vidB = $("abVidB");
  if (!vidA || !vidB) {
    pauseABPlayback();
    return;
  }
  if (vidA.ended || vidB.ended) {
    abLastSyncFixMs = performance.now();
    try { vidA.currentTime = 0; } catch (_) {}
    try { vidB.currentTime = 0; } catch (_) {}
    vidA.play().catch(() => {});
    vidB.play().catch(() => {});
  } else if (
    !vidA.seeking
    && !vidB.seeking
    && vidA.readyState >= 2
    && vidB.readyState >= 2
    && Number.isFinite(vidA.currentTime)
    && Number.isFinite(vidB.currentTime)
  ) {
    const now = performance.now();
    const drift = Math.abs(vidB.currentTime - vidA.currentTime);
    if (drift > 0.08 && now - abLastSyncFixMs > 250) {
      abLastSyncFixMs = now;
      try { vidB.currentTime = vidA.currentTime; } catch (_) {}
    }
    if (vidB.paused && !vidA.paused) {
      vidB.play().catch(() => {});
    }
  }
  updateVideoScrubUI();
  if (state.ab.mode === "diff" && vidA.videoWidth && vidB.videoWidth) {
    render5xDiffCanvas(vidA, vidB);
  }
  abVideoRaf = requestAnimationFrame(videoSyncTick);
}

function swapExtractedFrame(item) {
  if (!item) return;
  const seq = ++state.abLoadSeq;
  updateVideoScrubUI();
  const titleEl = $("abMetricsCard")?.querySelector(".ab-card-title");
  if (titleEl) {
    titleEl.textContent = `${state.ab.sample} · step ${state.ab.step} · f${item.frame}`;
  }
  Promise.all([preloadImage(item.urlA), preloadImage(item.urlB)]).then(([imA, imB]) => {
    if (seq !== state.abLoadSeq || isVideoViewActive()) return;
    const imgA = $("abImgA");
    const imgB = $("abImgB");
    if (item.urlA) { imgA.src = item.urlA; $("abSideImgA").src = item.urlA; }
    if (item.urlB) { imgB.src = item.urlB; $("abSideImgB").src = item.urlB; }
    if (state.ab.mode === "diff" && imA && imB && imA.naturalWidth && imB.naturalWidth) {
      render5xDiffCanvas(imA, imB);
    }
  });
}

function scheduleNextFrameTick({ resetClock = false } = {}) {
  if (abFrameTimer !== null) {
    clearTimeout(abFrameTimer);
    abFrameTimer = null;
  }
  if (!state.ab.playing || isVideoViewActive() || abActiveExtractedFrames.length <= 1) return;
  const speed = Math.max(0.1, Number(state.ab.playSpeed) || 1.0);
  const { stepMs } = framePlaybackTiming();
  const intervalMs = Math.max(16, stepMs / speed);
  const now = performance.now();
  if (resetClock || !abFrameNextAtMs) {
    abFrameNextAtMs = now + intervalMs;
  } else {
    abFrameNextAtMs += intervalMs;
    if (abFrameNextAtMs < now - intervalMs) {
      abFrameNextAtMs = now + intervalMs;
    }
  }
  const waitMs = Math.max(10, Math.round(abFrameNextAtMs - now));
  abFrameTimer = setTimeout(() => {
    abFrameTimer = null;
    if (!state.ab.playing || isVideoViewActive() || abActiveExtractedFrames.length <= 1) return;
    const curIdx = Math.max(
      0,
      abActiveExtractedFrames.findIndex((it) => it.frame === Number(state.ab.frame))
    );
    const nextIdx = (curIdx + 1) % abActiveExtractedFrames.length;
    const nextItem = abActiveExtractedFrames[nextIdx];
    state.ab.frame = nextItem.frame;
    if ($("abFrame")) $("abFrame").value = String(nextItem.frame);
    swapExtractedFrame(nextItem);
    scheduleNextFrameTick();
  }, waitMs);
}

function seekVideoTo(videoEl, targetSec) {
  if (!videoEl || !Number.isFinite(targetSec)) return Promise.resolve();
  const dur = Number.isFinite(videoEl.duration) && videoEl.duration > 0 ? videoEl.duration : null;
  const clamped = dur !== null ? Math.max(0, Math.min(Math.max(0, dur - 0.005), targetSec)) : Math.max(0, targetSec);
  if (!videoEl.seeking && Math.abs((videoEl.currentTime || 0) - clamped) < 0.01) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      videoEl.removeEventListener("seeked", finish);
      videoEl.removeEventListener("error", finish);
      resolve();
    };
    const timer = setTimeout(finish, 1500);
    videoEl.addEventListener("seeked", finish, { once: true });
    videoEl.addEventListener("error", finish, { once: true });
    try {
      videoEl.currentTime = clamped;
    } catch (_) {
      finish();
    }
  });
}

function startABPlayback() {
  if (isVideoViewActive()) {
    const vidA = $("abVidA");
    const vidB = $("abVidB");
    if (!vidA || !vidB) return;
    const speed = Math.max(0.1, Number(state.ab.playSpeed) || 1.0);
    vidA.playbackRate = speed;
    vidB.playbackRate = speed;
    const atEnd = (
      vidA.ended
      || vidB.ended
      || (Number.isFinite(vidA.duration) && vidA.duration > 0 && vidA.currentTime >= vidA.duration - 0.04)
    );
    const targetT = atEnd ? 0 : (Number.isFinite(vidA.currentTime) ? vidA.currentTime : 0);
    state.ab.playing = true;
    abLastSyncFixMs = performance.now();
    applyAudioStateUI();
    updatePlayButtonUI();
    stopPlaybackTimers();
    const playSeq = state.abLoadSeq;
    const waitReady = (v) => (
      v.readyState >= 2
        ? Promise.resolve()
        : new Promise((resolve) => {
            const done = () => {
              clearTimeout(t);
              v.removeEventListener("loadeddata", done);
              v.removeEventListener("canplay", done);
              v.removeEventListener("error", done);
              resolve();
            };
            const t = setTimeout(done, 1500);
            v.addEventListener("loadeddata", done, { once: true });
            v.addEventListener("canplay", done, { once: true });
            v.addEventListener("error", done, { once: true });
          })
    );
    Promise.all([waitReady(vidA), waitReady(vidB)])
      .then(() => {
        if (!state.ab.playing || playSeq !== state.abLoadSeq) return null;
        return Promise.all([seekVideoTo(vidA, targetT), seekVideoTo(vidB, targetT)]);
      })
      .then((res) => {
        if (res === null || !state.ab.playing || playSeq !== state.abLoadSeq) return;
        abLastSyncFixMs = performance.now();
        vidA.play().catch(() => {});
        vidB.play().catch(() => {});
        abVideoRaf = requestAnimationFrame(videoSyncTick);
      });
  } else if (abActiveExtractedFrames.length > 1) {
    state.ab.playing = true;
    updatePlayButtonUI();
    for (const fr of abActiveExtractedFrames) {
      if (fr.urlA) preloadImage(fr.urlA);
      if (fr.urlB) preloadImage(fr.urlB);
    }
    scheduleNextFrameTick({ resetClock: true });
  }
}

function toggleABPlayback() {
  if (state.ab.playing) pauseABPlayback();
  else startABPlayback();
}

function setABPlaySpeed(speedVal) {
  const sp = Math.max(0.1, Math.min(4.0, Number(speedVal) || 1.0));
  state.ab.playSpeed = sp;
  const vidA = $("abVidA");
  const vidB = $("abVidB");
  if (vidA) vidA.playbackRate = sp;
  if (vidB) vidB.playbackRate = sp;
  if (state.ab.playing && !isVideoViewActive()) {
    scheduleNextFrameTick({ resetClock: true });
  }
}

// ---------------------------------------------------------------------------
// 2-Stage Visual Compare (Overview Grid <-> Deep A/B Zoom/Pan Viewer)
// ---------------------------------------------------------------------------
const AB_ZOOM_STOPS = [0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0, 1.25, 1.5, 2.0];
const AB_MIN_SCALE = AB_ZOOM_STOPS[0];
const AB_MAX_SCALE = AB_ZOOM_STOPS[AB_ZOOM_STOPS.length - 1];

export function showResultsStage(stage) {
  state.ab.view = stage === "compare" ? "compare" : "overview";
  const inCompare = state.ab.view === "compare";
  if (!inCompare) {
    pauseABPlayback();
  }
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
  if (isVideoViewActive()) {
    const vidA = $("abVidA");
    const vidB = $("abVidB");
    const vw = (vidA && vidA.videoWidth) || (vidB && vidB.videoWidth) || (abActiveVideoMeta.a && abActiveVideoMeta.a.width) || 0;
    const vh = (vidA && vidA.videoHeight) || (vidB && vidB.videoHeight) || (abActiveVideoMeta.a && abActiveVideoMeta.a.height) || 0;
    if (vw && vh) return { w: vw, h: vh };
  }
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
  for (const id of ["abImgA", "abSideImgA", "abSideImgB", "abDiffCanvas", "abVidA", "abVidB"]) {
    const el = $(id);
    if (el) {
      el.style.width = pxW;
      el.style.height = pxH;
    }
  }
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
    availW = Math.max(64, pw - 16);
    availH = Math.max(64, ph - 16);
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
  // Default to Video view whenever the opened sample has decoded MP4 videos.
  const mA = $("abModelA").value;
  const mB = $("abModelB").value;
  const smp = $("abSample").value;
  state.ab.mediaMode = hasBothVideos(res, mA, mB, smp) ? "video" : "frames";
  if (state.ab.fitMode) {
    state.ab.panX = 0;
    state.ab.panY = 0;
  }
  showResultsStage("compare");
  renderABStage({ keepExplicitFrame: preferredFrame !== null && preferredFrame !== undefined });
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
  const vids = res.videos || {};
  const sampleSet = new Set();
  for (const byS of Object.values(imgs)) {
    for (const s of Object.keys(byS || {})) sampleSet.add(s);
  }
  for (const byS of Object.values(vids)) {
    for (const s of Object.keys(byS || {})) sampleSet.add(s);
  }
  const samples = [...sampleSet];
  const ref = res.reference;
  const cands = [...new Set([...Object.keys(imgs), ...Object.keys(vids)])].filter((m) => m !== ref);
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

function syncABFrameSelect(res, mA, mB, sample, step, hideInVideo = false, resetToFirst = false) {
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
  const nextFrame = (!resetToFirst && cur !== null && cur !== undefined && frames.includes(Number(cur)))
    ? Number(cur)
    : (resetToFirst ? frames[0] : frames[Math.floor((frames.length - 1) / 2)]);
  state.ab.frame = nextFrame;
  fillSelectOptions(
    sel,
    frames.map((fr, idx) => ({ value: String(fr), label: `f${fr} (${idx + 1}/${frames.length})` })),
    { preserveValue: false }
  );
  sel.value = String(nextFrame);
  grp.classList.toggle("hidden", hideInVideo);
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
  const hasAnyVid = Boolean(res.videos && Object.keys(res.videos).length);
  $("ovPreviewHint").textContent = hasAnyVid
    ? `${samples.length} sample(s) · hover thumbnail to scrub · click for Video/Audio A/B`
    : (hasAnyMulti
      ? `${samples.length} sample(s) · hover thumbnail to scrub frames · click for A/B Compare`
      : `${samples.length} sample(s) · click any preview for A/B Compare`);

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
    const vmeta = findVideoMeta(res, thumbModel, s) || findVideoMeta(res, ref, s);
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
    const vidIcon = vmeta ? (vmeta.has_audio ? "🎬🔊 " : "🎬 ") : "";
    const multiOverlay = isMulti
      ? `<span class="preview-frame-badge">${vidIcon}f${frameNums[restIdx] ?? restIdx} · ${restIdx + 1}/${urls.length}</span>`
        + `<div class="preview-scrub-bar">${urls.map((_, i) => `<span class="preview-scrub-seg${i === restIdx ? " active" : ""}"></span>`).join("")}</div>`
      : (vmeta ? `<span class="preview-frame-badge">${vidIcon}${vmeta.frames || ""}f</span>` : "");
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
    const vmeta = findVideoMeta(res, thumbModel, s) || findVideoMeta(res, ref, s);
    const vidIcon = vmeta ? (vmeta.has_audio ? "🎬🔊 " : "🎬 ") : "";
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
        if (badge) badge.textContent = `${vidIcon}f${mm.frameNums[idx] ?? idx} · ${idx + 1}/${mm.urls.length}`;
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
  pauseABPlayback();
  abLastRenderedSample = "";
  abLastVideoSample = "";
  state.ab.fitMode = true;
  state.ab.panX = 0;
  state.ab.panY = 0;
  state.ab.frame = null;
  state.ab.audioSource = "a";
  state.ab.lastAudioSide = "a";
  showResultsStage("overview");
  const summaryRow = state.runs.find((r) => r.name === runName);
  $("abRunPill").textContent = (summaryRow && summaryRow.display_title) || runName;
  $("abRunPill").title = runName;

  const imgs = res.images || {};
  const vids = res.videos || {};
  const imgModels = [...new Set([
    ...Object.keys(imgs).filter((m) => Object.keys(imgs[m] || {}).length > 0),
    ...Object.keys(vids).filter((m) => Object.keys(vids[m] || {}).length > 0),
  ])];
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
  const vidB = $("abVidB");
  if (vidB && state.ab.mode === "split") {
    vidB.style.clipPath = `inset(0 0 0 ${p}%)`;
  }
  $("abSplitCanvas")?.style.setProperty("--split-pct", `${p}%`);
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
        if (!isNil(info.px.px_lpips)) bits.push(`LP ${fix(info.px.px_lpips, 3)}`);
        if (!isNil(info.px.px_temp_psnr)) bits.push(`tPSNR ${fix(info.px.px_temp_psnr, 1)}`);
        if (!isNil(info.px.aud_stft_l1)) bits.push(`AudSTFT ${fix(info.px.aud_stft_l1, 3)}`);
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
      if (!isNil(primary.px.px_temp_psnr)) hudParts.push(`<span>tPSNR ${fix(primary.px.px_temp_psnr, 1)}</span>`);
      if (!isNil(primary.px.aud_stft_l1)) hudParts.push(`<span>AudSTFT ${fix(primary.px.aud_stft_l1, 3)}</span>`);
      if (!isNil(primary.px.aud_snr_db)) hudParts.push(`<span>AudSNR ${fix(primary.px.aud_snr_db, 1)}</span>`);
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
    ["Aud Lat SNR ↑", "lat", "audio_snr_db", 2, true],
    ["LPIPS ↓", "px", "px_lpips", 4, false],
    ["Patch LP ↓", "px", "px_lpips_patch", 4, false],
    ["DISTS ↓", "px", "px_dists", 4, false],
    ["MS-SSIM ↑", "px", "px_ms_ssim", 4, true],
    ["PSNR ↑", "px", "px_psnr", 2, true],
    ["tPSNR ↑", "px", "px_temp_psnr", 2, true],
    ["tErr ↓", "px", "px_temp_err", 4, false],
    ["Aud SNR ↑", "px", "aud_snr_db", 2, true],
    ["Aud STFT ↓", "px", "aud_stft_l1", 4, false],
    ["Aud Cos ↑", "px", "aud_cos", 4, true],
    ["Cosine ↑", "lat", "cos", 5, true],
    ["Var Ratio", "lat", "var_ratio", 3, null],
  ];
  const vidMode = isVideoViewActive();
  const frameTag = vidMode
    ? ` · video ${abActiveVideoMeta.frames || ""}f`
    : (state.ab.frame !== null && state.ab.frame !== undefined ? ` · f${esc(state.ab.frame)}` : "");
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
  const hasVidBar = !$("abVideoBar")?.classList.contains("hidden");
  const vidHint = hasVidBar
    ? (` · Space: play/pause · [ ]: prev/next frame` + (abActiveVideoMeta.hasAudio && vidMode ? " · A: audio A/B · M: mute" : ""))
    : "";
  card += `<div class="ab-controls-hint">Ctrl+Wheel: zoom · Space+Drag: pan<br>Double-click / 0: Fit · ←/→: sample${vidHint} · F: Fullscreen · Esc: Back</div>`;
  $("abMetricsCard").innerHTML = card;
}

function render5xDiffCanvas(srcA, srcB) {
  const canvas = $("abDiffCanvas");
  const w = srcA.videoWidth || srcA.naturalWidth || 0;
  const h = srcA.videoHeight || srcA.naturalHeight || 0;
  const wB = srcB.videoWidth || srcB.naturalWidth || 0;
  if (!w || !h || !wB) return;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(srcA, 0, 0, w, h);
  const dA = ctx.getImageData(0, 0, w, h).data;
  ctx.drawImage(srcB, 0, 0, w, h);
  const dB = ctx.getImageData(0, 0, w, h).data;
  const out = ctx.createImageData(w, h);
  fill5xDiffRgba(dA, dB, out.data);
  ctx.putImageData(out, 0, 0);
}

function preloadImage(url) {
  if (!url) return Promise.resolve(null);
  const cached = abImgCache.get(url);
  if (cached) return cached;
  const p = new Promise((resolve) => {
    const im = new Image();
    im.onload = () => {
      if (im.decode) im.decode().then(() => resolve(im)).catch(() => resolve(im));
      else resolve(im);
    };
    im.onerror = () => {
      abImgCache.delete(url);
      resolve(null);
    };
    im.src = url;
  });
  if (abImgCache.size >= AB_IMG_CACHE_MAX) {
    const oldest = abImgCache.keys().next().value;
    if (oldest !== undefined) abImgCache.delete(oldest);
  }
  abImgCache.set(url, p);
  return p;
}

function loadVideoElement(videoEl, url) {
  if (!videoEl || !url) return Promise.resolve(false);
  if (videoEl.dataset.loadedUrl === url && videoEl.readyState >= 2) {
    return Promise.resolve(true);
  }
  return new Promise((resolve) => {
    let settled = false;
    const done = (ok) => {
      if (settled) return;
      settled = true;
      videoEl.removeEventListener("loadeddata", onOk);
      videoEl.removeEventListener("canplay", onOk);
      videoEl.removeEventListener("error", onErr);
      resolve(ok);
    };
    const onOk = () => done(true);
    const onErr = () => done(false);
    videoEl.addEventListener("loadeddata", onOk, { once: true });
    videoEl.addEventListener("canplay", onOk, { once: true });
    videoEl.addEventListener("error", onErr, { once: true });
    if (videoEl.dataset.loadedUrl !== url || videoEl.readyState === 0) {
      videoEl.dataset.loadedUrl = url;
      videoEl.src = url;
      videoEl.load();
    }
  });
}

function renderABStage({ preservePlayback = false, keepExplicitFrame = false } = {}) {
  const res = state.selectedResult;
  const run = state.selectedRun;
  if (!res || !run) return;

  const mA = $("abModelA").value;
  const mB = $("abModelB").value;
  const sample = $("abSample").value;
  const step = Number($("abStep").value);
  const sampleChanged = sample !== state.ab.sample || sample !== abLastRenderedSample;
  const modelChanged = mA !== state.ab.modelA || mB !== state.ab.modelB;
  const stepChanged = step !== state.ab.step;
  const changedContent = sampleChanged || modelChanged || stepChanged;
  const wantResetPos = sampleChanged;

  // Capture current video timestamp before pausing/swapping sources so model switches keep position.
  const prevVidA = $("abVidA");
  const prevVideoTime = (
    !wantResetPos
    && prevVidA
    && prevVidA.readyState >= 1
    && Number.isFinite(prevVidA.currentTime)
    && prevVidA.currentTime > 0
  ) ? prevVidA.currentTime : 0;

  if (!preservePlayback && changedContent) {
    pauseABPlayback();
  }
  state.ab.modelA = mA;
  state.ab.modelB = mB;
  state.ab.sample = sample;
  state.ab.step = step;
  abLastRenderedSample = sample;

  const vMetaA = findVideoMeta(res, mA, sample);
  const vMetaB = findVideoMeta(res, mB, sample);
  const hasVid = Boolean(vMetaA && vMetaB);
  abActiveVideoMeta = {
    a: vMetaA,
    b: vMetaB,
    fps: Number((vMetaA && vMetaA.fps) || (vMetaB && vMetaB.fps) || 24),
    frames: Number((vMetaA && vMetaA.frames) || (vMetaB && vMetaB.frames) || 0),
    hasAudio: Boolean((vMetaA && vMetaA.has_audio) || (vMetaB && vMetaB.has_audio)),
  };

  if (!hasVid && state.ab.mediaMode === "video") {
    state.ab.mediaMode = "frames";
  }
  const showVideo = isVideoViewActive();

  // Extracted frames list (used in Frames mode AND for scrub bar hover previews in Video mode)
  const resetFrameToFirst = wantResetPos && !keepExplicitFrame;
  const frames = syncABFrameSelect(res, mA, mB, sample, step, showVideo, resetFrameToFirst);
  abActiveExtractedFrames = frames.map((fr) => {
    const fnA = findImageFile(res, mA, sample, step, fr);
    const fnB = findImageFile(res, mB, sample, step, fr);
    return {
      frame: fr,
      urlA: fnA ? api.compareImageUrl(run, fnA) : "",
      urlB: fnB ? api.compareImageUrl(run, fnB) : "",
    };
  });

  // Show/hide Media toggle (Frames | Video) and Video Transport bar (only for video/multi-frame samples!)
  const hasMediaToggle = hasVid && abActiveExtractedFrames.length > 0;
  $("abMediaModeGroup")?.classList.toggle("hidden", !hasMediaToggle);
  $("abMediaFrames")?.classList.toggle("active-toggle", !showVideo);
  $("abMediaVideo")?.classList.toggle("active-toggle", showVideo);

  const isVideoSample = hasVid || abActiveExtractedFrames.length > 1;
  $("abVideoBar")?.classList.toggle("hidden", !isVideoSample);
  if (!isVideoSample && state.ab.playing) {
    pauseABPlayback();
  }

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

  mountABMediaElements(showVideo, isSide);
  applyAudioStateUI();
  $("abTagB").classList.toggle("hidden", mode === "diff");

  renderABHudAndCard(res, mA, mB, sample, step);
  updateVideoScrubUI();
  if (abExport) abExport.refreshUI();
  if (getABNaturalDims().w > 0) {
    applyABTransform();
  }

  const seq = ++state.abLoadSeq;
  if (showVideo) {
    const vidA = $("abVidA");
    const vidB = $("abVidB");
    const urlA = api.compareImageUrl(run, vMetaA.file);
    const urlB = api.compareImageUrl(run, vMetaB.file);
    const vidSampleChanged = wantResetPos || sample !== abLastVideoSample;
    const vidUrlChanged = vidA.dataset.loadedUrl !== urlA || vidB.dataset.loadedUrl !== urlB;
    abLastVideoSample = sample;
    const targetVideoTime = vidSampleChanged ? 0 : prevVideoTime;
    const shouldSeekAfterLoad = vidSampleChanged || vidUrlChanged || (changedContent && !preservePlayback);
    if (vidSampleChanged) {
      // Immediately reflect frame 0 on scrub bar when switching to a new sample.
      try { if (vidA.readyState >= 1) vidA.currentTime = 0; } catch (_) {}
      try { if (vidB.readyState >= 1) vidB.currentTime = 0; } catch (_) {}
      updateVideoScrubUI();
    }
    Promise.all([loadVideoElement(vidA, urlA), loadVideoElement(vidB, urlB)])
      .then(() => {
        if (seq !== state.abLoadSeq) return null;
        if (shouldSeekAfterLoad) {
          return Promise.all([seekVideoTo(vidA, targetVideoTime), seekVideoTo(vidB, targetVideoTime)]);
        }
        return Promise.resolve();
      })
      .then((res) => {
        if (res === null || seq !== state.abLoadSeq) return;
        if (state.ab.fitMode) {
          state.ab.panX = 0;
          state.ab.panY = 0;
        }
        vidA.playbackRate = state.ab.playSpeed;
        vidB.playbackRate = state.ab.playSpeed;
        applyAudioStateUI();
        requestAnimationFrame(() => {
          if (seq !== state.abLoadSeq) return;
          applySplitPosition(state.ab.splitPct);
          applyABTransform();
          updateVideoScrubUI();
          if (state.ab.mode === "diff" && vidA.videoWidth && vidB.videoWidth) {
            render5xDiffCanvas(vidA, vidB);
          }
          if (abExport) abExport.refreshUI();
        });
      });
    return;
  }

  const fA = findImageFile(res, mA, sample, step, state.ab.frame);
  const fB = findImageFile(res, mB, sample, step, state.ab.frame);
  const urlA = fA ? api.compareImageUrl(run, fA) : "";
  const urlB = fB ? api.compareImageUrl(run, fB) : "";
  Promise.all([preloadImage(urlA), preloadImage(urlB)]).then(([imA, imB]) => {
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
      updateVideoScrubUI();
      if (state.ab.mode === "diff" && imA && imB && imA.naturalWidth && imB.naturalWidth) {
        render5xDiffCanvas(imA, imB);
      }
      if (abExport) abExport.refreshUI();
    });
  });
}

function updateScrubHoverPreview(clientX) {
  const range = $("abScrubRange");
  const pop = $("abScrubPreview");
  const img = $("abScrubPreviewImg");
  const lbl = $("abScrubPreviewLbl");
  if (!range || !pop || !img || !lbl || !abActiveExtractedFrames.length) return;
  const rect = range.getBoundingClientRect();
  if (rect.width <= 0) return;
  const frac = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));

  let pick = null;
  let tag = "";
  if (isVideoViewActive()) {
    const totalF = Math.max(1, abActiveVideoMeta.frames || 1);
    const targetF = Math.round(frac * (totalF - 1));
    // Pick nearest extracted frame PNG for instant preview thumbnail.
    pick = abActiveExtractedFrames.reduce((best, cur) => (
      !best || Math.abs(cur.frame - targetF) < Math.abs(best.frame - targetF) ? cur : best
    ), null);
    tag = pick ? `f${targetF} (key f${pick.frame})` : `f${targetF}`;
  } else {
    const idx = Math.max(0, Math.min(abActiveExtractedFrames.length - 1, Math.round(frac * (abActiveExtractedFrames.length - 1))));
    pick = abActiveExtractedFrames[idx];
    tag = pick ? `f${pick.frame} (${idx + 1}/${abActiveExtractedFrames.length})` : "";
  }
  const url = pick && (pick.urlA || pick.urlB);
  if (!url) {
    pop.classList.add("hidden");
    return;
  }
  if (img.src !== url) img.src = url;
  lbl.textContent = tag;
  const wrapRect = $("abScrubWrap").getBoundingClientRect();
  pop.classList.remove("hidden");
  const popH = Math.max(pop.offsetHeight || 0, 126);
  const halfW = Math.max(76, (pop.offsetWidth || 152) / 2);
  pop.classList.toggle("below", wrapRect.top < popH + 12);
  const relX = Math.max(halfW, Math.min(wrapRect.width - halfW, clientX - wrapRect.left));
  pop.style.left = `${relX}px`;
}

export function initABViewer() {
  hooks.pauseABPlayback = pauseABPlayback;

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
      if (state.ab.spaceDown) state.ab.spacePanned = true;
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
    if (isVideoViewActive()) {
      pauseABPlayback();
      const vidA = $("abVidA");
      const fps = abActiveVideoMeta.fps || 24;
      const curF = Math.round(((vidA && vidA.currentTime) || 0) * fps);
      seekBothVideosToFrame(curF + delta);
      return;
    }
    const sel = $("abFrame");
    if (!sel || sel.options.length <= 1 || $("abFrameGroup")?.classList.contains("hidden")) return;
    const next = (sel.selectedIndex + delta + sel.options.length) % sel.options.length;
    sel.selectedIndex = next;
    state.ab.frame = Number(sel.value);
    const item = abActiveExtractedFrames.find((it) => it.frame === state.ab.frame);
    if (item) swapExtractedFrame(item);
    else renderABStage({ preservePlayback: true });
    if (state.ab.playing && !isVideoViewActive()) scheduleNextFrameTick({ resetClock: true });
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
      if (document.activeElement?.tagName === "BUTTON") {
        document.activeElement.blur();
      }
      if (!e.repeat) {
        state.ab.spaceDown = true;
        state.ab.spacePanned = false;
        vp.classList.add("pan-ready");
      }
    } else if (e.key === "ArrowLeft") {
      stepSample(-1);
    } else if (e.key === "ArrowRight") {
      stepSample(1);
    } else if (e.key === "[") {
      stepFrame(-1);
    } else if (e.key === "]") {
      stepFrame(1);
    } else if (e.key === "a" || e.key === "A") {
      if (isVideoViewActive() && abActiveVideoMeta.hasAudio) {
        e.preventDefault();
        toggleAudioSide();
      }
    } else if (e.key === "m" || e.key === "M") {
      if (isVideoViewActive() && abActiveVideoMeta.hasAudio) {
        e.preventDefault();
        toggleAudioMute();
      }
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
      const wasDown = state.ab.spaceDown;
      const didPan = Boolean(state.ab.spacePanned);
      state.ab.spaceDown = false;
      state.ab.spacePanned = false;
      vp.classList.remove("pan-ready");
      if (
        wasDown
        && !didPan
        && state.view === "results"
        && state.ab.view === "compare"
        && !$("abVideoBar")?.classList.contains("hidden")
      ) {
        toggleABPlayback();
      }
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

  // Media mode toggle: Frames (extracted PNGs) <-> Video (MP4)
  $("abMediaFrames")?.addEventListener("click", () => {
    if (state.ab.mediaMode === "frames") return;
    pauseABPlayback();
    state.ab.mediaMode = "frames";
    renderABStage();
  });
  $("abMediaVideo")?.addEventListener("click", () => {
    if (state.ab.mediaMode === "video") return;
    pauseABPlayback();
    state.ab.mediaMode = "video";
    renderABStage();
  });

  // Transport controls (Video & Extracted Frames)
  $("abPlayBtn")?.addEventListener("click", toggleABPlayback);
  $("abPlaySpeed")?.addEventListener("change", (e) => setABPlaySpeed(e.target.value));
  $("abAudioA")?.addEventListener("click", () => setAudioSource("a"));
  $("abAudioB")?.addEventListener("click", () => setAudioSource("b"));
  $("abAudioMute")?.addEventListener("click", toggleAudioMute);

  const scrub = $("abScrubRange");
  if (scrub) {
    scrub.addEventListener("pointerdown", () => { abScrubbing = true; });
    const endScrub = () => { abScrubbing = false; };
    scrub.addEventListener("pointerup", endScrub);
    scrub.addEventListener("pointercancel", endScrub);
    scrub.addEventListener("input", (e) => {
      const idx = Number(e.target.value);
      if (isVideoViewActive()) {
        seekBothVideosToFrame(idx);
      } else if (abActiveExtractedFrames[idx]) {
        state.ab.frame = abActiveExtractedFrames[idx].frame;
        if ($("abFrame")) $("abFrame").value = String(state.ab.frame);
        swapExtractedFrame(abActiveExtractedFrames[idx]);
        if (state.ab.playing && !isVideoViewActive()) scheduleNextFrameTick({ resetClock: true });
      }
    });
    scrub.addEventListener("mousemove", (e) => updateScrubHoverPreview(e.clientX));
    scrub.addEventListener("mouseleave", () => $("abScrubPreview")?.classList.add("hidden"));
  }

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
    renderABStage({ preservePlayback: true });
  });
  $("abPrevFrame")?.addEventListener("click", () => stepFrame(-1));
  $("abNextFrame")?.addEventListener("click", () => stepFrame(1));
  $("abPrevSample").addEventListener("click", () => stepSample(-1));
  $("abNextSample").addEventListener("click", () => stepSample(1));

  $("abModeSplit").addEventListener("click", () => { state.ab.mode = "split"; renderABStage({ preservePlayback: true }); });
  $("abModeSide").addEventListener("click", () => { state.ab.mode = "side"; renderABStage({ preservePlayback: true }); });
  $("abModeDiff").addEventListener("click", () => { state.ab.mode = "diff"; renderABStage({ preservePlayback: true }); });
  $("abZoomIn").addEventListener("click", () => stepABZoom(1));
  $("abZoomOut").addEventListener("click", () => stepABZoom(-1));
  $("abZoomBadge").addEventListener("click", () => {
    state.ab.panX = 0;
    state.ab.panY = 0;
    zoomABAt(1.0);
  });
  $("abZoomFit").addEventListener("click", setABFitMode);
  $("abFullscreenBtn").addEventListener("click", toggleABFullscreen);
  abExport = initABExport({
    findImageFile,
    findVideoMeta,
    lookupMetrics,
    preloadImage,
    getABNaturalDims,
    getExportFrame,
  });
}
