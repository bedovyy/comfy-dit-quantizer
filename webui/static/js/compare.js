/**
 * Compare Studio: Reference/Candidate picker, GUI/Raw Sample Spec editor,
 * Runtime CLIP/VAE with localStorage persistence + checkpoint metadata hints,
 * Pre-flight validation, and Compare Run.
 */
import { api } from "../api.js";
import {
  $, appendLog, applyAssetSelects, computeClientBuckets, DEFAULT_RATIO_PRESETS, esc,
  fillGroupedAssetSelect, fillNamedFileSelect, fillSelectOptions, hooks, isUserAsset,
  lookupModelAssets, normalizeRatiosClient, normalizeResolutionMultipleClient,
  parseResolutionInput, renderPreflight, renderRatioChipsControl, renderTimeEstBox,
  state, stepOf, stripUserPrefix, VALID_RESOLUTION_MULTIPLES,
} from "./state.js";
import { confirmUnsavedAction, showErrorModal } from "./modals.js";
import { handleCancel, runCompareJob } from "./jobs.js";

const RUNTIME_STORAGE_KEY = "dq_cmp_runtime";
const DEFAULT_COMPARE_VIDEO_FRAMES = 120;
let _cmpLastRefModel = "";

export function applyRememberedCompareAssets(refPath, { force = false } = {}) {
  if (refPath) _cmpLastRefModel = refPath;
  const mem = refPath ? lookupModelAssets(refPath) : null;
  if (!mem || (!mem.clip && !mem.vae)) return false;
  const applied = applyAssetSelects({
    clipEl: $("cmpClipPath"),
    clipTypeEl: $("cmpClipType"),
    vaeEl: $("cmpVaePath"),
    mem,
    force,
    emptyClip: "(from spec / metadata)",
    emptyClipType: "(auto / from metadata)",
    emptyVae: "(from spec / metadata)",
  });
  if (applied) {
    const badge = $("cmpHintsBadge");
    if (badge && !badge.textContent) {
      badge.textContent = mem.matchKind === "exact" ? "remembered" : `matched: ${mem.from_model}`;
    }
    saveRuntimeSelection();
  }
  return applied;
}

function readSavedRuntime() {
  try {
    const raw = localStorage.getItem(RUNTIME_STORAGE_KEY);
    if (!raw) return null;
    const obj = JSON.parse(raw);
    return (obj && typeof obj === "object") ? obj : null;
  } catch (_) {
    return null;
  }
}

function syncSpecFramesVisibility() {
  const show = state.cmpMediaType === "video" || Number(state.sampleSpec?.frames) >= 2;
  $("spDefFramesWrap")?.classList.toggle("hidden", !show);
  const grid = $("spDefGrid");
  if (grid) {
    grid.classList.toggle("grid6", show);
    grid.classList.toggle("grid5", !show);
  }
}

function setCompareMediaType(type, { save = true } = {}) {
  state.cmpMediaType = type === "video" ? "video" : "image";
  const isVideo = state.cmpMediaType === "video";
  const imgBtn = $("cmpMediaImage");
  const vidBtn = $("cmpMediaVideo");
  if (imgBtn) {
    imgBtn.classList.toggle("active-toggle", !isVideo);
    imgBtn.setAttribute("aria-checked", String(!isVideo));
  }
  if (vidBtn) {
    vidBtn.classList.toggle("active-toggle", isVideo);
    vidBtn.classList.toggle("video-active", isVideo);
    vidBtn.setAttribute("aria-checked", String(isVideo));
  }
  $("cmpMediaTypeRow")?.classList.toggle("is-video", isVideo);
  $("cmpFramesWrap")?.classList.toggle("hidden", !isVideo);
  $("cmpAudioVaeWrap")?.classList.toggle("hidden", !isVideo);
  const vaeRow = $("cmpVaeRow");
  if (vaeRow) vaeRow.classList.toggle("grid2", isVideo);
  const basicRow = $("cmpSampleBasicRow");
  if (basicRow) {
    basicRow.classList.toggle("grid3", isVideo);
    basicRow.classList.toggle("grid2", !isVideo);
  }
  syncSpecFramesVisibility();
  if (save) saveRuntimeSelection();
}

function setCompareSizeMode(mode) {
  state.cmpSizeMode = mode === "fixed" ? "fixed" : "buckets";
  const isBuckets = state.cmpSizeMode === "buckets";
  $("cmpSizeFixed")?.classList.toggle("active-toggle", !isBuckets);
  $("cmpSizeBuckets")?.classList.toggle("active-toggle", isBuckets);
  $("cmpSizeFixed")?.setAttribute("aria-checked", String(!isBuckets));
  $("cmpSizeBuckets")?.setAttribute("aria-checked", String(isBuckets));
  $("cmpFixedSizeWrap")?.classList.toggle("hidden", isBuckets);
  $("cmpBucketSizeWrap")?.classList.toggle("hidden", !isBuckets);
  $("cmpBucketMult")?.classList.toggle("hidden", !isBuckets);
}

function effectiveCompareBuckets() {
  const mult = normalizeResolutionMultipleClient(state.cmpResolutionMultiple);
  if (state.cmpSizeMode !== "buckets") {
    return { active: false, valid: true, buckets: null, resStr: "", ratios: ["1:1"], multiple: mult, error: null };
  }
  const resStr = ($("cmpResolution")?.value || "").trim();
  const ratios = normalizeRatiosClient(state.cmpAspectRatios);
  const nonDefaultRatios = !(ratios.length === 1 && ratios[0] === "1:1");
  if (resStr) {
    const resList = parseResolutionInput(resStr);
    if (!resList) {
      return {
        active: true,
        valid: false,
        buckets: null,
        resStr,
        ratios,
        multiple: mult,
        error: "Invalid resolution (enter integer >= 16, e.g. 1024 or 1024, 1536).",
      };
    }
    return {
      active: true,
      valid: true,
      buckets: computeClientBuckets(resList, ratios, mult),
      resStr,
      ratios,
      multiple: mult,
      error: null,
    };
  }
  if (!nonDefaultRatios) {
    return { active: false, valid: true, buckets: null, resStr: "", ratios, multiple: mult, error: null };
  }
  const sp = state.sampleSpec || {};
  const dw = Number(sp.width) || 1024;
  const dh = Number(sp.height) || 1024;
  const baseRes = Math.max(16, Math.round(Math.sqrt(dw * dh)));
  return {
    active: true,
    valid: true,
    buckets: computeClientBuckets([baseRes], ratios, mult),
    resStr: "",
    ratios,
    multiple: mult,
    error: null,
  };
}

function renderCompareRatioChips() {
  const box = $("cmpRatioChips");
  const prev = $("cmpBucketPreview");
  if (!box) return;
  const eff = effectiveCompareBuckets();
  renderRatioChipsControl(box, null, {
    ratios: state.cmpAspectRatios,
    resolution: ($("cmpResolution")?.value || "").trim() || "1024",
    multiple: state.cmpResolutionMultiple,
    multipleBox: $("cmpBucketMult"),
    onChange: (next) => {
      state.cmpAspectRatios = next;
      saveRuntimeSelection();
      updateCompareUI();
    },
    onMultipleChange: (nextMult) => {
      state.cmpResolutionMultiple = nextMult;
      saveRuntimeSelection();
      updateCompareUI();
    },
  });
  if (!prev) return;
  if (!eff.valid) {
    prev.textContent = eff.error || "invalid resolution";
    return;
  }
  if (!eff.active || !eff.buckets) {
    prev.textContent = "Enter base resolution(s) or toggle aspect ratios";
    return;
  }
  const buckets = eff.buckets;
  const mTag = eff.multiple !== 64 ? ` · ×${eff.multiple}` : "";
  const activeIdxs = collectAllActiveOrigIndices();
  if (activeIdxs.length > 0 && buckets.length > 1) {
    const b = buckets.length;
    const counts = new Map(buckets.map(([w, h]) => [`${w}x${h}`, 0]));
    for (const origIdx of activeIdxs) {
      const [w, h] = buckets[(origIdx + Math.floor(origIdx / b)) % b];
      const k = `${w}x${h}`;
      counts.set(k, (counts.get(k) || 0) + 1);
    }
    const parts = buckets
      .map(([w, h]) => `${w}×${h} (${counts.get(`${w}x${h}`) || 0})`)
      .filter((x) => !x.endsWith("(0)"));
    prev.textContent = `${buckets.length} buckets (${activeIdxs.length}s${mTag}): ${parts.join(", ")}`;
  } else {
    prev.textContent = `${buckets.length} bucket${buckets.length === 1 ? "" : "s"}${mTag}: ${buckets.map(([w, h]) => `${w}×${h}`).join(", ")}`;
  }
}

function saveRuntimeSelection() {
  try {
    localStorage.setItem(RUNTIME_STORAGE_KEY, JSON.stringify({
      media_type: state.cmpMediaType,
      clip: $("cmpClipPath").value.trim(),
      clip_type: $("cmpClipType").value.trim(),
      vae: $("cmpVaePath").value.trim(),
      audio_vae: ($("cmpAudioVaePath")?.value || "").trim(),
      steps: $("cmpSteps").value.trim(),
      cfg: $("cmpCfg").value.trim(),
      frames: ($("cmpFrames")?.value || "").trim(),
      size_mode: state.cmpSizeMode,
      width: $("cmpWidth").value.trim(),
      height: $("cmpHeight").value.trim(),
      resolution: ($("cmpResolution")?.value || "").trim(),
      aspect_ratios: normalizeRatiosClient(state.cmpAspectRatios),
      resolution_multiple: normalizeResolutionMultipleClient(state.cmpResolutionMultiple),
      sampler: $("cmpSampler").value.trim(),
      scheduler: $("cmpScheduler").value.trim(),
      attention: $("cmpAttention").value || "default",
      loader_mode: $("cmpLoaderMode").value || "auto",
      loaders: $("cmpLoaders").value.trim(),
    }));
  } catch (_) {}
}

/**
 * Restore saved CLIP/VAE and runtime sampling overrides from localStorage.
 */
export function restoreSavedCompareRuntime() {
  const saved = readSavedRuntime();
  if (!saved) return;
  const clipNames = new Set((state.clips || []).map((c) => c.name));
  const vaeNames = new Set((state.vaes || []).map((v) => v.name));
  const clipTypes = new Set((state.schema && state.schema.clip_types) || []);
  if (!$("cmpClipPath").value && saved.clip && clipNames.has(saved.clip)) {
    $("cmpClipPath").value = saved.clip;
  }
  if (!$("cmpClipType").value && saved.clip_type && clipTypes.has(saved.clip_type)) {
    $("cmpClipType").value = saved.clip_type;
  }
  if (!$("cmpVaePath").value && saved.vae && vaeNames.has(saved.vae)) {
    $("cmpVaePath").value = saved.vae;
  }
  if ($("cmpAudioVaePath") && !$("cmpAudioVaePath").value && saved.audio_vae && vaeNames.has(saved.audio_vae)) {
    $("cmpAudioVaePath").value = saved.audio_vae;
  }
  if (saved.attention && ["default", "sdpa", "ck", "flash", "sage"].includes(saved.attention)) {
    $("cmpAttention").value = saved.attention === "sdpa" ? "default" : saved.attention;
  }
  if (saved.loader_mode && ["auto", "native", "custom"].includes(saved.loader_mode)) {
    $("cmpLoaderMode").value = saved.loader_mode;
  }
  if (saved.media_type === "video" || saved.media_type === "image") {
    setCompareMediaType(saved.media_type, { save: false });
  } else if (saved.frames != null && Number(saved.frames) >= 2) {
    setCompareMediaType("video", { save: false });
  } else {
    setCompareMediaType("image", { save: false });
  }
  if (saved.size_mode === "buckets" || saved.size_mode === "fixed") {
    setCompareSizeMode(saved.size_mode);
  }
  if (saved.aspect_ratios) {
    state.cmpAspectRatios = normalizeRatiosClient(saved.aspect_ratios);
  }
  if (saved.resolution_multiple != null) {
    state.cmpResolutionMultiple = normalizeResolutionMultipleClient(saved.resolution_multiple);
  }
  for (const [id, key] of [
    ["cmpSteps", "steps"], ["cmpCfg", "cfg"], ["cmpFrames", "frames"], ["cmpWidth", "width"],
    ["cmpHeight", "height"], ["cmpResolution", "resolution"],
    ["cmpSampler", "sampler"], ["cmpScheduler", "scheduler"],
    ["cmpLoaders", "loaders"],
  ]) {
    if ($(id) && !$(id).value && saved[key] != null && String(saved[key]).trim()) {
      $(id).value = String(saved[key]).trim();
    }
  }
  renderCompareRatioChips();
}

// ---------------------------------------------------------------------------
// Model Controls (Ref + Click-to-toggle Candidate Chips)
// ---------------------------------------------------------------------------
export function renderCompareModelControls() {
  const q = ($("cmpModelFilter").value || "").trim().toLowerCase();
  const list = q ? state.models.filter((m) => m.name.toLowerCase().includes(q)) : state.models;
  const prevRef = $("cmpRef").value;
  fillSelectOptions($("cmpRef"), list, { preserveValue: true });
  if (prevRef && !list.some((m) => m.path === prevRef)) {
    const orig = state.models.find((m) => m.path === prevRef);
    if (orig) {
      const o = document.createElement("option");
      o.value = orig.path;
      o.textContent = orig.name;
      $("cmpRef").insertBefore(o, $("cmpRef").firstChild);
      $("cmpRef").value = prevRef;
    }
  }

  const refPath = $("cmpRef").value;
  const chipsBox = $("cmpCandChips");
  if (!state.cmpCandidates.length) {
    chipsBox.innerHTML = `<span class="muted-sm">No candidates selected — click models below</span>`;
  } else {
    chipsBox.innerHTML = state.cmpCandidates.map((path, idx) => {
      const m = state.models.find((it) => it.path === path);
      const label = m ? m.name : path.split("/").pop();
      const isBase = idx === 0;
      const tip = isBase
        ? `Baseline candidate (paired head-to-head vs this model)\n${path}`
        : `Click to set as baseline candidate\n${path}`;
      return `<span class="chip${isBase ? " base" : " promotable"}" data-promote-cand="${esc(path)}" title="${esc(tip)}">` +
        `${isBase ? "<strong>base</strong> " : ""}` +
        `<span class="chip-name">${esc(label)}</span>` +
        `<span class="chip-x" data-remove-cand="${esc(path)}" title="Remove">×</span></span>`;
    }).join("") + (state.cmpCandidates.length >= 2 ? `<span class="muted-sm chip-hint">click chip = set base</span>` : "");
    chipsBox.querySelectorAll("[data-promote-cand]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const p = chip.dataset.promoteCand;
        const idx = state.cmpCandidates.indexOf(p);
        if (idx <= 0) return;
        state.cmpCandidates = [p, ...state.cmpCandidates.filter((x) => x !== p)];
        renderCompareModelControls();
        refreshCompareModelHints();
        updateCompareUI();
      });
    });
    chipsBox.querySelectorAll("[data-remove-cand]").forEach((x) => {
      x.addEventListener("click", (e) => {
        e.stopPropagation();
        state.cmpCandidates = state.cmpCandidates.filter((p) => p !== x.dataset.removeCand);
        renderCompareModelControls();
        refreshCompareModelHints();
        updateCompareUI();
      });
    });
  }

  const box = $("cmpCandList");
  if (!list.length) {
    box.innerHTML = `<div class="empty-note">${state.models.length ? "No models match filter." : "No models found."}</div>`;
    return;
  }
  const selSet = new Set(state.cmpCandidates);
  box.innerHTML = list.map((m) => {
    const isRef = m.path === refPath;
    const sel = selSet.has(m.path);
    const idx = state.cmpCandidates.indexOf(m.path);
    const mark = isRef ? "ref" : (sel ? (idx === 0 ? "✓ base" : `✓ #${idx + 1}`) : "+");
    return `<div class="pick-item${sel ? " selected" : ""}${isRef ? " disabled" : ""}" data-path="${esc(m.path)}" title="${esc(m.path)}">
      <span class="pick-name">${esc(m.name)}</span>
      <span class="pick-mark">${mark}</span>
    </div>`;
  }).join("");
  box.querySelectorAll(".pick-item").forEach((el) => {
    el.addEventListener("click", () => {
      const p = el.dataset.path;
      if (p === $("cmpRef").value) return;
      if (state.cmpCandidates.includes(p)) {
        state.cmpCandidates = state.cmpCandidates.filter((x) => x !== p);
      } else {
        state.cmpCandidates = [...state.cmpCandidates, p];
      }
      renderCompareModelControls();
      refreshCompareModelHints();
      updateCompareUI();
    });
  });
}

// ---------------------------------------------------------------------------
// Sample Spec Editor (GUI <-> Raw JSON)
// ---------------------------------------------------------------------------
function defaultSpecObj() {
  return {
    steps: 8,
    width: 1024,
    height: 1024,
    cfg: 1.0,
    sampler: "euler",
    negative: "",
    samples: [{ name: "s0", prompt: "", seed: 0 }],
  };
}

export function showSpecEditorMode(mode) {
  state.cmpSpecMode = mode === "raw" ? "raw" : "gui";
  $("spModeGui").classList.toggle("active-toggle", state.cmpSpecMode === "gui");
  $("spModeRaw").classList.toggle("active-toggle", state.cmpSpecMode === "raw");
  $("spModeGui").setAttribute("aria-checked", String(state.cmpSpecMode === "gui"));
  $("spModeRaw").setAttribute("aria-checked", String(state.cmpSpecMode === "raw"));
  $("cmpSpecGui").classList.toggle("hidden", state.cmpSpecMode !== "gui");
  $("cmpSpecRaw").classList.toggle("hidden", state.cmpSpecMode !== "raw");
  $("spAddSample").classList.toggle("hidden", state.cmpSpecMode !== "gui");
}

function _specInputPath(name) {
  if (!name) return "";
  return isUserAsset(name) ? "user/samples/" + stripUserPrefix(name) : "samples/" + name;
}

function _sourceLabelsClient(specNames) {
  const paths = specNames.map(_specInputPath);
  const stems = paths.map((p) => {
    const base = String(p).replace(/\\/g, "/").split("/").pop() || "spec";
    return base.replace(/\.json$/i, "");
  });
  if (new Set(stems).size === stems.length) return stems;
  const counts = {};
  for (const st of stems) counts[st] = (counts[st] || 0) + 1;
  const used = new Set();
  return paths.map((p, idx) => {
    const st = stems[idx];
    let lbl;
    if (counts[st] === 1) {
      lbl = st;
    } else {
      const parts = String(p).replace(/\\/g, "/").split("/").filter(Boolean);
      let cand;
      if (parts.length >= 3 && parts[parts.length - 2] === "samples" && parts[parts.length - 3] === "user") {
        cand = `user-${st}`;
      } else if (parts.length >= 2) {
        cand = `${parts[parts.length - 2]}-${st}`;
      } else {
        cand = st;
      }
      lbl = cand;
      let n = 2;
      while (used.has(lbl)) lbl = `${cand}-${n++}`;
    }
    used.add(lbl);
    return lbl;
  });
}

function _balancedQuotasClient(counts, total) {
  if (total <= 0) return counts.map(() => 0);
  const caps = counts.map((c) => Math.max(0, Number(c) || 0));
  const sumCaps = caps.reduce((a, b) => a + b, 0);
  if (total >= sumCaps) return [...caps];
  const alloc = caps.map(() => 0);
  let rem = Math.floor(total);
  let active = caps.map((c, i) => (c > 0 ? i : -1)).filter((i) => i >= 0);
  while (rem > 0 && active.length) {
    const q = Math.floor(rem / active.length);
    const extra = rem % active.length;
    let progressed = false;
    const nextActive = [];
    for (const i of active) {
      const spare = caps[i] - alloc[i];
      if (spare <= q) {
        alloc[i] += spare;
        rem -= spare;
        progressed = true;
      } else {
        nextActive.push(i);
      }
    }
    if (!progressed) {
      active.forEach((i, pos) => {
        const want = q + (pos < extra ? 1 : 0);
        const take = Math.min(want, caps[i] - alloc[i]);
        alloc[i] += take;
        rem -= take;
      });
      break;
    }
    active = nextActive;
  }
  return alloc;
}

function _specKey(specName, sampleName) {
  return `${specName}\0${sampleName}`;
}

function _samplesForSpec(specName) {
  const ent = state.cmpSpecCache.get(specName);
  return ent && ent.obj && Array.isArray(ent.obj.samples) ? ent.obj.samples : [];
}

function _saveActiveToCache() {
  if (!state.cmpActiveSpec) return;
  state.cmpSpecCache.set(state.cmpActiveSpec, {
    obj: state.sampleSpec,
    text: $("cmpSampleText") ? $("cmpSampleText").value : "",
    dirty: Boolean(state.sampleDirty),
    parseErr: state.sampleParseErr,
  });
}

function _loadActiveFromCache(name) {
  state.cmpActiveSpec = name || "";
  const ent = name ? state.cmpSpecCache.get(name) : null;
  if (!ent) {
    state.sampleSpec = defaultSpecObj();
    state.sampleParseErr = null;
    state.sampleDirty = false;
    if ($("cmpSampleText")) $("cmpSampleText").value = JSON.stringify(state.sampleSpec, null, 2) + "\n";
  } else {
    state.sampleSpec = ent.obj;
    state.sampleParseErr = ent.parseErr || null;
    state.sampleDirty = Boolean(ent.dirty);
    if ($("cmpSampleText")) $("cmpSampleText").value = ent.text || "";
  }
  $("sampleDirtyHint").textContent = state.sampleDirty ? "• unsaved" : "";
  const warnEl = $("sampleJsonWarn");
  if (warnEl) {
    if (state.sampleParseErr) {
      warnEl.classList.remove("hidden");
      warnEl.innerHTML = `<strong>Sample spec error:</strong> ${esc(state.sampleParseErr)}`;
    } else {
      warnEl.classList.add("hidden");
    }
  }
  const activePill = $("sampleActiveFilePill");
  if (activePill) {
    const show = state.cmpInputs.length >= 2 && Boolean(state.cmpActiveSpec);
    activePill.textContent = state.cmpActiveSpec || "";
    activePill.classList.toggle("hidden", !show);
  }
}

async function fetchSpecIntoCache(name, { force = false } = {}) {
  if (!name) return null;
  if (!force && state.cmpSpecCache.has(name)) return state.cmpSpecCache.get(name);
  try {
    const txt = await api.getSample(name);
    let obj = null;
    let parseErr = null;
    try {
      const parsed = JSON.parse(txt);
      if (!parsed || typeof parsed !== "object" || !Array.isArray(parsed.samples)) {
        parseErr = "Sample spec must be a JSON object with a 'samples' array.";
      } else {
        obj = parsed;
      }
    } catch (err) {
      parseErr = `JSON syntax error: ${err.message}`;
    }
    const ent = { obj, text: txt, dirty: false, parseErr };
    state.cmpSpecCache.set(name, ent);
    return ent;
  } catch (err) {
    const ent = { obj: null, text: "", dirty: false, parseErr: err.message };
    state.cmpSpecCache.set(name, ent);
    return ent;
  }
}

function updateSampleActionButtons() {
  const cur = state.cmpActiveSpec || "";
  const isUser = isUserAsset(cur);
  const saveBtn = $("saveSample");
  if (saveBtn) {
    saveBtn.disabled = !cur;
    saveBtn.textContent = isUser ? "Save" : "Save to user/";
    saveBtn.title = isUser
      ? `Save changes to ${cur}`
      : "Copy-on-write: saves a copy under user/samples/ without modifying the built-in preset";
  }
  if ($("renameSample")) {
    $("renameSample").disabled = !isUser;
    $("renameSample").title = isUser ? `Rename ${cur}` : "Built-in presets are read-only";
  }
  if ($("deleteSample")) {
    $("deleteSample").disabled = !isUser;
    $("deleteSample").title = isUser ? `Delete ${cur}` : "Built-in presets are read-only";
  }
  if ($("reloadSample")) {
    $("reloadSample").disabled = !cur;
  }
}

function renderSampleSpecControls() {
  const chipsBox = $("cmpSampleChips");
  const sel = $("cmpSamples");
  const countInfo = effectiveCompareSampleCount();
  const perFile = countInfo.perFile || new Map();

  if (chipsBox) {
    if (!state.cmpInputs.length) {
      chipsBox.innerHTML = `<span class="muted-sm">No sample spec selected — pick one below</span>`;
    } else {
      chipsBox.innerHTML = state.cmpInputs.map((name) => {
        const isActive = name === state.cmpActiveSpec;
        const ent = state.cmpSpecCache.get(name);
        const fTot = _samplesForSpec(name).length;
        const fUsed = perFile.has(name) ? perFile.get(name) : fTot;
        const dirtyDot = ent && ent.dirty ? " •" : "";
        const shortName = stripUserPrefix(name).replace(/\.json$/i, "");
        const countTag = fTot > 0 ? `${fUsed}/${fTot}` : (ent && ent.parseErr ? "err" : "0");
        const tip = `${name}${dirtyDot ? " (unsaved edits)" : ""}\n${fUsed} of ${fTot} samples selected\nClick to edit in Sample Spec Editor`;
        return `<span class="chip${isActive ? " active-spec" : " promotable"}" data-activate-spec="${esc(name)}" title="${esc(tip)}">` +
          `${isActive ? "● " : ""}` +
          `<span class="chip-name">${esc(shortName)}${dirtyDot}</span>` +
          `<span class="chip-sub">(${esc(countTag)})</span>` +
          `<span class="chip-x" data-remove-spec="${esc(name)}" title="Remove ${esc(name)}">×</span></span>`;
      }).join("");
      chipsBox.querySelectorAll("[data-activate-spec]").forEach((chip) => {
        chip.addEventListener("click", () => activateSampleSpec(chip.dataset.activateSpec));
      });
      chipsBox.querySelectorAll("[data-remove-spec]").forEach((x) => {
        x.addEventListener("click", (e) => {
          e.stopPropagation();
          removeSampleSpec(x.dataset.removeSpec);
        });
      });
    }
  }

  if (sel) {
    const items = state.samplesList || [];
    const chosen = new Set(state.cmpInputs);
    const placeholder = state.cmpInputs.length ? "+ Add sample spec…" : "Select a sample spec…";
    const userItems = items.filter((n) => isUserAsset(n));
    const presetItems = items.filter((n) => !isUserAsset(n));
    const optHtml = (n) => {
      const added = chosen.has(n);
      const base = stripUserPrefix(n);
      return `<option value="${esc(n)}"${added ? " disabled" : ""}>${added ? "✓ " : ""}${esc(base)}</option>`;
    };
    let html = `<option value="">${esc(placeholder)}</option>`;
    if (userItems.length) html += `<optgroup label="User">${userItems.map(optHtml).join("")}</optgroup>`;
    if (presetItems.length) html += `<optgroup label="Presets">${presetItems.map(optHtml).join("")}</optgroup>`;
    sel.innerHTML = html;
    sel.value = "";
  }

  const activePill = $("sampleActiveFilePill");
  if (activePill) {
    const show = state.cmpInputs.length >= 2 && Boolean(state.cmpActiveSpec);
    activePill.textContent = state.cmpActiveSpec || "";
    activePill.classList.toggle("hidden", !show);
  }
}

export async function activateSampleSpec(name) {
  if (!name || name === state.cmpActiveSpec) return;
  _saveActiveToCache();
  await fetchSpecIntoCache(name);
  _loadActiveFromCache(name);
  if (Number(state.sampleSpec?.frames) >= 2 && state.cmpMediaType !== "video") {
    setCompareMediaType("video");
  }
  renderSampleSpecControls();
  renderSpecGui();
  updateCompareUI();
}

export async function addSampleSpec(name) {
  if (!name) return;
  if (state.cmpInputs.includes(name)) {
    await activateSampleSpec(name);
    return;
  }
  _saveActiveToCache();
  await fetchSpecIntoCache(name);
  state.cmpInputs = [...state.cmpInputs, name];
  state.cmpRandomSelected = null;
  _loadActiveFromCache(name);
  if (Number(state.sampleSpec?.frames) >= 2 && state.cmpMediaType !== "video") {
    setCompareMediaType("video");
  }
  renderSampleSpecControls();
  renderMaxSamplesMenu();
  renderSpecGui();
  updateCompareUI();
}

export function removeSampleSpec(name) {
  if (!name || !state.cmpInputs.includes(name)) return;
  _saveActiveToCache();
  const ent = state.cmpSpecCache.get(name);
  if (ent && ent.dirty && !window.confirm(`Remove '${name}' and discard its unsaved edits?`)) {
    return;
  }
  state.cmpInputs = state.cmpInputs.filter((x) => x !== name);
  state.cmpRandomSelected = null;
  if (ent && ent.dirty) state.cmpSpecCache.delete(name);
  if (state.cmpCustomSelected instanceof Set) {
    const prefix = `${name}\0`;
    for (const k of [...state.cmpCustomSelected]) {
      if (k.startsWith(prefix)) state.cmpCustomSelected.delete(k);
    }
    if ($("cmpSampleOrder").value === "custom") {
      $("cmpMaxSamples").value = String(state.cmpCustomSelected.size);
    }
  }
  if (state.cmpActiveSpec === name) {
    _loadActiveFromCache(state.cmpInputs[0] || "");
  }
  renderSampleSpecControls();
  renderMaxSamplesMenu();
  renderSpecGui();
  updateCompareUI();
}

export async function loadSampleSpec(name, { force = false } = {}) {
  if (!name) {
    state.cmpInputs = [];
    state.cmpActiveSpec = "";
    state.cmpCustomSelected = null;
    state.cmpRandomSelected = null;
    _loadActiveFromCache("");
    renderSampleSpecControls();
    renderMaxSamplesMenu();
    renderSpecGui();
    updateCompareUI();
    return;
  }
  await fetchSpecIntoCache(name, { force });
  if (!state.cmpInputs.includes(name)) {
    state.cmpInputs = [name];
  }
  _loadActiveFromCache(name);
  if (Number(state.sampleSpec?.frames) >= 2 && state.cmpMediaType !== "video") {
    setCompareMediaType("video");
  }
  if (!force) {
    const totalN = state.cmpInputs.reduce((acc, sn) => acc + _samplesForSpec(sn).length, 0);
    state.cmpCustomSelected = null;
    state.cmpRandomSelected = null;
    if ($("cmpSampleOrder").value === "custom") $("cmpSampleOrder").value = "sequential";
    $("cmpMaxSamples").value = totalN > 16 ? "16" : "";
  }
  renderSampleSpecControls();
  renderMaxSamplesMenu();
  renderSpecGui();
  updateCompareUI();
}

function parseRawIntoSpecObj(txt) {
  try {
    const obj = JSON.parse(txt);
    if (!obj || typeof obj !== "object" || !Array.isArray(obj.samples)) {
      state.sampleParseErr = "Sample spec must be a JSON object with a 'samples' array.";
      state.sampleSpec = null;
    } else {
      state.sampleSpec = obj;
      state.sampleParseErr = null;
    }
  } catch (err) {
    state.sampleParseErr = `JSON syntax error: ${err.message}`;
    state.sampleSpec = null;
  }
  _saveActiveToCache();
  const warnEl = $("sampleJsonWarn");
  if (state.sampleParseErr) {
    warnEl.classList.remove("hidden");
    warnEl.innerHTML = `<strong>Sample spec error:</strong> ${esc(state.sampleParseErr)}`;
  } else {
    warnEl.classList.add("hidden");
  }
}

function syncRawFromSpecObj(markDirty = false) {
  if (!state.sampleSpec) return;
  $("cmpSampleText").value = JSON.stringify(state.sampleSpec, null, 2) + "\n";
  state.sampleParseErr = null;
  $("sampleJsonWarn").classList.add("hidden");
  if (markDirty) {
    state.sampleDirty = true;
    $("sampleDirtyHint").textContent = "• unsaved";
  }
  _saveActiveToCache();
  updateSampleCounters();
}

function buildMaxSamplesPresets(total) {
  const out = [];
  let n = 8;
  while (n < total) {
    out.push(n);
    n *= 2;
  }
  return out;
}

function renderMaxSamplesMenu() {
  const menu = $("cmpMaxMenu");
  if (!menu) return;
  const total = state.cmpInputs.reduce((acc, sn) => acc + _samplesForSpec(sn).length, 0);
  const cur = ($("cmpMaxSamples").value || "").trim();
  const presets = buildMaxSamplesPresets(total);
  const items = [
    ...presets.map((v) => ({ value: String(v), label: `${v} samples`, tag: total ? `${Math.round((100 * v) / total)}%` : "" })),
    { value: "", label: total ? `All (${total})` : "All", tag: "all" },
  ];
  menu.innerHTML = items.map((it) => {
    const active = cur === it.value ? " active" : "";
    return `<button type="button" class="combo-opt${active}" data-max-pick="${esc(it.value)}">` +
      `<span>${esc(it.label)}</span><span class="hint">${esc(it.tag)}</span></button>`;
  }).join("");
  menu.querySelectorAll("[data-max-pick]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("cmpMaxSamples").value = btn.dataset.maxPick;
      state.cmpCustomSelected = null;
      state.cmpRandomSelected = null;
      if ($("cmpSampleOrder").value === "custom") $("cmpSampleOrder").value = "sequential";
      menu.classList.add("hidden");
      syncSampleCardHighlights();
      updateCompareUI();
    });
  });
}

function effectiveCompareSampleCount() {
  const fileCounts = state.cmpInputs.map((sn) => _samplesForSpec(sn).length);
  const total = fileCounts.reduce((a, b) => a + b, 0);
  const order = $("cmpSampleOrder").value || "sequential";
  const perFile = new Map();

  if (order === "custom" && state.cmpCustomSelected instanceof Set) {
    let used = 0;
    for (const sn of state.cmpInputs) {
      const samps = _samplesForSpec(sn);
      let cnt = 0;
      for (let i = 0; i < samps.length; i++) {
        const sname = samps[i].name ?? `s${i}`;
        if (state.cmpCustomSelected.has(_specKey(sn, sname))) cnt++;
      }
      perFile.set(sn, cnt);
      used += cnt;
    }
    if (used === 0 && total > 0) {
      return { total, used: 0, sliced: true, limit: 0, isCustom: true, perFile, error: "Select at least one sample checkbox to run." };
    }
    return { total, used, sliced: used < total, limit: used, isCustom: true, perFile, error: null };
  }

  const rawLimit = ($("cmpMaxSamples").value || "").trim();
  if (!rawLimit) {
    state.cmpInputs.forEach((sn, idx) => perFile.set(sn, fileCounts[idx]));
    return { total, used: total, sliced: false, limit: 0, isCustom: false, perFile, error: null };
  }
  if (!/^\d+$/.test(rawLimit)) {
    state.cmpInputs.forEach((sn, idx) => perFile.set(sn, fileCounts[idx]));
    return { total, used: total, sliced: false, limit: 0, isCustom: false, perFile, error: "Max samples must be a positive integer." };
  }
  const limit = parseInt(rawLimit, 10);
  if (limit < 1) {
    state.cmpInputs.forEach((sn, idx) => perFile.set(sn, fileCounts[idx]));
    return { total, used: total, sliced: false, limit: 0, isCustom: false, perFile, error: "Max samples must be at least 1." };
  }
  if (total > 0 && limit > total) {
    state.cmpInputs.forEach((sn, idx) => perFile.set(sn, fileCounts[idx]));
    return {
      total,
      used: total,
      sliced: false,
      limit,
      isCustom: false,
      perFile,
      error: `Max samples (${limit}) exceeds available samples (${total}).`,
    };
  }
  const quotas = _balancedQuotasClient(fileCounts, limit);
  state.cmpInputs.forEach((sn, idx) => perFile.set(sn, quotas[idx]));
  const used = quotas.reduce((a, b) => a + b, 0);
  return { total, used, sliced: used < total, limit, isCustom: false, perFile, error: null };
}

function activeSampleKeySetAll() {
  const order = $("cmpSampleOrder").value || "sequential";
  const { isCustom, perFile } = effectiveCompareSampleCount();
  if (isCustom && state.cmpCustomSelected instanceof Set) {
    return state.cmpCustomSelected;
  }
  if (order === "random") {
    return state.cmpRandomSelected instanceof Set ? state.cmpRandomSelected : null;
  }
  const out = new Set();
  for (const sn of state.cmpInputs) {
    const samps = _samplesForSpec(sn);
    const q = perFile.has(sn) ? perFile.get(sn) : samps.length;
    for (let i = 0; i < Math.min(q, samps.length); i++) {
      out.add(_specKey(sn, samps[i].name ?? `s${i}`));
    }
  }
  return out;
}

function activeSampleNameSetForSpec(specName) {
  const all = activeSampleKeySetAll();
  if (all === null) return null;
  const prefix = `${specName}\0`;
  const out = new Set();
  for (const k of all) {
    if (k.startsWith(prefix)) out.add(k.slice(prefix.length));
  }
  return out;
}

function collectAllActiveOrigIndices() {
  const all = activeSampleKeySetAll();
  const idxs = [];
  for (const sn of state.cmpInputs) {
    const samps = _samplesForSpec(sn);
    for (let i = 0; i < samps.length; i++) {
      const sname = samps[i].name ?? `s${i}`;
      if (all === null || all.has(_specKey(sn, sname))) idxs.push(i);
    }
  }
  return idxs;
}

function applySampleCardFilter() {
  const q = String(state.cmpSampleFilter || "").trim().toLowerCase();
  const cardsBox = $("cmpSampleCards");
  if (!cardsBox) return;
  const sp = state.sampleSpec;
  const samples = sp && Array.isArray(sp.samples) ? sp.samples : [];
  let shown = 0;
  cardsBox.querySelectorAll(".sample-card[data-sidx]").forEach((card) => {
    const idx = Number(card.dataset.sidx);
    const s = samples[idx];
    if (!s) return;
    const sname = String(s.name ?? `s${idx}`).toLowerCase();
    const prompt = String(s.prompt ?? "").toLowerCase();
    const hit = !q || sname.includes(q) || prompt.includes(q);
    card.classList.toggle("hidden", !hit);
    if (hit) shown++;
  });
  let emptyEl = cardsBox.querySelector(".sample-filter-empty");
  if (q && samples.length > 0 && shown === 0) {
    if (!emptyEl) {
      emptyEl = document.createElement("div");
      emptyEl.className = "card muted sample-filter-empty";
      cardsBox.appendChild(emptyEl);
    }
    emptyEl.textContent = `No samples match "${state.cmpSampleFilter.trim()}" in name or prompt.`;
  } else if (emptyEl) {
    emptyEl.remove();
  }
  const cntEl = $("spFilterCount");
  if (cntEl) {
    cntEl.textContent = q ? `${shown}/${samples.length} shown` : `${samples.length} samples`;
  }
  $("spClearFilter")?.classList.toggle("hidden", !q);
}

function getVisibleSampleKeysInActiveSpec() {
  const specName = state.cmpActiveSpec;
  const sp = state.sampleSpec;
  const samples = sp && Array.isArray(sp.samples) ? sp.samples : [];
  const q = String(state.cmpSampleFilter || "").trim().toLowerCase();
  const out = [];
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    const sname = String(s.name ?? `s${i}`);
    const prompt = String(s.prompt ?? "");
    if (!q || sname.toLowerCase().includes(q) || prompt.toLowerCase().includes(q)) {
      out.push(_specKey(specName, sname));
    }
  }
  return out;
}

function syncSampleCardHighlights() {
  const sp = state.sampleSpec;
  const samples = sp && Array.isArray(sp.samples) ? sp.samples : [];
  const activeSet = activeSampleNameSetForSpec(state.cmpActiveSpec);
  const effBuckets = effectiveCompareBuckets();
  const buckets = effBuckets.active && effBuckets.valid ? effBuckets.buckets : null;
  $("cmpSampleCards").querySelectorAll(".sample-card[data-sidx]").forEach((card) => {
    const idx = Number(card.dataset.sidx);
    const s = samples[idx];
    if (!s) return;
    const sname = s.name ?? `s${idx}`;
    const isActive = activeSet === null ? false : activeSet.has(sname);
    const isRandom = activeSet === null;
    card.classList.toggle("active-run", !isRandom && isActive);
    card.classList.toggle("skipped-run", !isRandom && !isActive);
    const cb = card.querySelector(".sample-chk");
    if (cb) {
      cb.checked = !isRandom && isActive;
      cb.indeterminate = isRandom;
    }
    const badge = card.querySelector(".sample-run-pill");
    if (badge) {
      badge.classList.toggle("hidden", isRandom || !isActive);
    }
    const bPill = card.querySelector(".sample-bucket-pill");
    if (bPill) {
      if (buckets && buckets.length) {
        const b = buckets.length;
        const [bw, bh] = buckets[(idx + Math.floor(idx / b)) % b];
        bPill.textContent = `${bw}×${bh}`;
        bPill.classList.remove("hidden");
      } else {
        bPill.classList.add("hidden");
      }
    }
  });
}

function effectiveCompareVae() {
  const rt = $("cmpVaePath").value.trim();
  if (rt) return rt;
  for (const sn of state.cmpInputs) {
    const ent = state.cmpSpecCache.get(sn);
    if (ent && ent.obj && ent.obj.vae && ent.obj.vae.path) return ent.obj.vae.path;
  }
  return "";
}

function updateSampleCounters() {
  const { total, used, sliced, isCustom, error } = effectiveCompareSampleCount();
  const vaePath = effectiveCompareVae();
  const nModels = ($("cmpRef").value ? 1 : 0) + state.cmpCandidates.length;
  const totalRuns = used * nModels;
  const nFiles = state.cmpInputs.length;
  const anyErr = state.cmpInputs.some((sn) => state.cmpSpecCache.get(sn)?.parseErr);
  $("cmpSampleOrder").disabled = !sliced && !isCustom;
  $("cmpMaxSamples").max = total > 0 ? String(total) : "";
  $("cmpMaxSamplesHint").textContent = total > 0 ? (nFiles >= 2 ? `1–${total} (even)` : `1–${total}`) : "all";
  $("cmpMaxSamplesHint").title = total > 0
    ? (nFiles >= 2
      ? `Enter 1–${total} (distributed evenly across ${nFiles} files), or leave blank for all ${total}`
      : `Enter 1–${total}, or leave blank for all ${total} samples`)
    : "Leave blank for all samples";
  $("sampleCountPill").textContent = `${used}/${total} active`;
  $("sampleInfoHint").textContent = anyErr
    ? "invalid JSON"
    : `${nFiles >= 2 ? `${nFiles} files · ` : ""}${isCustom ? `${used}/${total} custom` : (sliced ? `${used}/${total}` : total)} sample(s)`;
  const pills = [];
  pills.push(`<span class="pill ${error ? "err" : (isCustom ? "ok" : "cyan")}">${error ? "invalid selection" : (sliced || isCustom ? `${used} of ${total}` : total) + ` prompt${total === 1 ? "" : "s"}${isCustom ? " (custom)" : (nFiles >= 2 ? ` (${nFiles} sets)` : "")}`}</span>`);
  if (nModels >= 2 && !error) pills.push(`<span class="pill accent">${nModels} models → ${totalRuns} generations</span>`);
  if (vaePath) pills.push(`<span class="pill ok">VAE: ${esc(vaePath)}</span>`);
  else if (state.cmpModelHints && state.cmpModelHints.vae) pills.push(`<span class="pill ok">VAE (meta): ${esc(state.cmpModelHints.vae.path)}</span>`);
  else pills.push(`<span class="pill warn">no VAE selected</span>`);
  $("cmpWorkloadPills").innerHTML = pills.join("");
  renderSampleSpecControls();
  renderMaxSamplesMenu();
  syncSampleCardHighlights();
}

function renderSamplingHintBar() {
  const bar = $("cmpSamplingHintBar");
  const txt = $("cmpSamplingHintText");
  const samp = state.cmpModelHints && state.cmpModelHints.sampling;
  if (!bar || !txt) return;
  if (!samp || !Object.keys(samp).length) {
    bar.classList.add("hidden");
    return;
  }
  const bits = [];
  if (samp.steps != null) bits.push(`${samp.steps} steps`);
  if (samp.cfg != null) bits.push(`cfg ${samp.cfg}`);
  const resArr = Array.isArray(samp.resolution) ? samp.resolution : [];
  const arArr = Array.isArray(samp.aspect_ratios) ? normalizeRatiosClient(samp.aspect_ratios) : [];
  const multVal = samp.resolution_multiple != null ? normalizeResolutionMultipleClient(samp.resolution_multiple) : 64;
  const multBit = multVal !== 64 ? ` %${multVal}` : "";
  const isMultiBucket = resArr.length > 1 || arArr.some((r) => r !== "1:1");
  if (isMultiBucket && resArr.length) {
    const arBit = arArr.length ? ` (${arArr.join(",")})` : "";
    bits.push(`${resArr.join(",")}${arBit}${multBit}`);
  } else if (samp.width != null && samp.height != null) {
    bits.push(`${samp.width}×${samp.height}${multBit}`);
  }
  if (samp.frames != null) bits.push(`video (cal ${samp.frames}f)`);
  if (samp.sampler) bits.push(samp.sampler);
  if (samp.scheduler && samp.scheduler !== "simple") bits.push(samp.scheduler);
  txt.textContent = `meta: ${bits.join(" · ")}`;
  txt.title = state.cmpModelHints.source ? `Calibration settings from ${state.cmpModelHints.source}` : "";
  bar.classList.remove("hidden");
}

let cmpDetectSeq = 0;

function renderDetectedLoaders() {
  const box = $("cmpLoaderDetected");
  const useBtn = $("cmpUseDetectedLoaders");
  const wrap = $("cmpLoaderCustomWrap");
  const mode = $("cmpLoaderMode").value || "auto";
  wrap.classList.toggle("hidden", mode !== "custom");

  const det = state.cmpDetectedLoaders;
  const customItems = (det && Array.isArray(det.items))
    ? det.items.filter((it) => it.detected)
    : [];
  const copyable = customItems.filter((it) => it.scoped_spec);
  useBtn.classList.toggle("hidden", mode !== "custom" || !copyable.length);

  if (!customItems.length || mode === "native") {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = customItems.map((it) => {
    if (it.error) {
      return `<div class="text-err" title="${esc(it.error)}">✗ ${esc(it.name)}: ${esc(it.reason || it.format)} (${esc(it.installed === false ? "not installed" : "manual spec needed")})</div>`;
    }
    return `<div class="text-ok" title="${esc(it.reason || "")}">✓ ${esc(it.name)} → <code>${esc(it.spec)}</code></div>`;
  }).join("");
}

export async function refreshCompareLoaderDetection() {
  const paths = [$("cmpRef").value, ...state.cmpCandidates].filter(Boolean);
  const seq = ++cmpDetectSeq;
  if (!paths.length) {
    state.cmpDetectedLoaders = null;
    renderDetectedLoaders();
    return;
  }
  try {
    const res = await api.detectLoaders(paths);
    if (seq !== cmpDetectSeq) return;
    state.cmpDetectedLoaders = res && res.ok ? res : null;
  } catch (_) {
    if (seq !== cmpDetectSeq) return;
    state.cmpDetectedLoaders = null;
  }
  renderDetectedLoaders();
  updateCompareUI();
}

export async function refreshCompareModelHints() {
  refreshCompareLoaderDetection();
  const paths = [...state.cmpCandidates, $("cmpRef").value].filter(Boolean);
  if (!paths.length) {
    state.cmpModelHints = null;
    $("cmpHintsBadge").textContent = "";
    renderSamplingHintBar();
    return;
  }
  try {
    const hints = await api.getModelHints(paths);
    state.cmpModelHints = hints && (hints.clip || hints.vae || hints.sampling) ? hints : null;
    if (state.cmpModelHints) {
      const applied = [];
      if (hints.clip && hints.clip.path && !$("cmpClipPath").value) {
        fillNamedFileSelect($("cmpClipPath"), state.clips, hints.clip.path, "(from spec / metadata)");
        applied.push("CLIP");
      }
      if (hints.clip && hints.clip.type && !$("cmpClipType").value) {
        fillNamedFileSelect($("cmpClipType"), (state.schema && state.schema.clip_types) || [], hints.clip.type, "(auto / from metadata)");
      }
      if (hints.vae && hints.vae.path && !$("cmpVaePath").value) {
        fillNamedFileSelect($("cmpVaePath"), state.vaes, hints.vae.path, "(from spec / metadata)");
        applied.push("VAE");
      }
      $("cmpHintsBadge").textContent = hints.source ? `hints: ${hints.source}` : "";
      renderSamplingHintBar();
      if (applied.length) updateCompareUI();
    } else {
      $("cmpHintsBadge").textContent = "";
      renderSamplingHintBar();
    }
  } catch (_) {}
}

export function handoffFromQuantize(build = null) {
  const info = (build && typeof build === "object") ? build : state.qLastBuild;
  if (!info || !(state.env && state.env.comfyui)) return;
  hooks.showView("compare");
  if (info.src) {
    const sel = $("cmpRef");
    if (![...sel.options].some((o) => o.value === info.src)) {
      const m = (state.models || []).find((x) => x.path === info.src);
      const o = document.createElement("option");
      o.value = info.src;
      o.textContent = m ? m.name : String(info.src).split(/[\\/]/).pop();
      o.title = info.src;
      sel.appendChild(o);
    }
    sel.value = info.src;
  }
  if (info.dstPath) {
    state.cmpCandidates = [info.dstPath];
  }
  if (!build) {
    const cal = (state.cfgObj && state.cfgObj.calibration) || {};
    const rt = state.qRuntimeAssets || {};
    const hClip = (cal.clip && cal.clip.path) || rt.clip || "";
    const hType = (cal.clip && cal.clip.type) || rt.clip_type || "";
    const hVae = (cal.vae && cal.vae.path) || rt.vae || "";
    if (hClip) {
      fillNamedFileSelect($("cmpClipPath"), state.clips, hClip, "(from spec / metadata)");
    }
    if (hType) {
      fillNamedFileSelect($("cmpClipType"), (state.schema && state.schema.clip_types) || [], hType, "(auto / from metadata)");
    }
    if (hVae) {
      fillNamedFileSelect($("cmpVaePath"), state.vaes, hVae, "(from spec / metadata)");
    }
    const qIsVideo = state.qMediaType === "video" || Number(cal.frames) >= 2;
    setCompareMediaType(qIsVideo ? "video" : "image", { save: false });
    if ($("cmpFrames")) $("cmpFrames").value = "";
  }
  _cmpLastRefModel = $("cmpRef").value || "";
  saveRuntimeSelection();
  renderCompareModelControls();
  refreshCompareModelHints();
  updateCompareUI();
}

function _normSlash(p) {
  return String(p || "").replace(/\\/g, "/");
}

function _resolveModelPath(rawPath) {
  if (!rawPath) return "";
  const models = state.models || [];
  const exact = models.find((m) => m.path === rawPath);
  if (exact) return exact.path;
  const norm = _normSlash(rawPath);
  const byNorm = models.find((m) => _normSlash(m.path) === norm);
  if (byNorm) return byNorm.path;
  const base = norm.split("/").pop();
  if (base) {
    const matches = models.filter((m) => _normSlash(m.path).split("/").pop() === base);
    if (matches.length === 1) return matches[0].path;
  }
  return "";
}

function _resolveSpecNameFromList(rawName) {
  if (!rawName) return "";
  const list = state.samplesList || [];
  const s = String(rawName).trim();
  if (!s) return "";
  if (list.includes(s)) return s;
  const base = _normSlash(s).split("/").pop();
  const baseJson = /\.json$/i.test(base) ? base : `${base}.json`;
  for (const cand of [base, baseJson, `user/${base}`, `user/${baseJson}`]) {
    if (list.includes(cand)) return cand;
  }
  const byStripped = list.find((x) => stripUserPrefix(x) === base || stripUserPrefix(x) === baseJson);
  return byStripped || "";
}

function _uniformSampleField(samples, key) {
  let seen = null;
  for (const s of samples || []) {
    if (!s || s[key] === undefined || s[key] === null || s[key] === "") return null;
    if (seen === null) seen = s[key];
    else if (seen !== s[key]) return null;
  }
  return seen;
}

function _inferBucketGrid(uniqueDims) {
  const presets = (state.schema && state.schema.aspect_ratio_presets) || DEFAULT_RATIO_PRESETS;
  for (const mult of [...VALID_RESOLUTION_MULTIPLES].reverse()) {
    const resSet = new Set();
    const ratioSet = new Set();
    let allOk = true;
    for (const [w, h] of uniqueDims) {
      const areaRoot = Math.sqrt(w * h);
      const candRes = [...new Set([
        Math.max(mult, Math.round(areaRoot / 64) * 64),
        Math.max(mult, Math.round(areaRoot / 32) * 32),
        Math.max(mult, Math.round(areaRoot / 16) * 16),
      ])];
      let matched = false;
      for (const r of candRes) {
        for (const ratio of presets) {
          const [bw, bh] = computeClientBuckets([r], [ratio], mult)[0];
          if (bw === w && bh === h) {
            resSet.add(r);
            ratioSet.add(ratio);
            matched = true;
            break;
          }
        }
        if (matched) break;
      }
      if (!matched) { allOk = false; break; }
    }
    if (!allOk) continue;
    const resList = [...resSet].sort((a, b) => a - b);
    const ratios = presets.filter((r) => ratioSet.has(r));
    if (!resList.length || !ratios.length) continue;
    const grid = new Set(computeClientBuckets(resList, ratios, mult).map(([w, h]) => `${w}x${h}`));
    if (uniqueDims.every(([w, h]) => grid.has(`${w}x${h}`))) {
      return { resList, ratios, multiple: mult };
    }
  }
  return null;
}

function _applySizeFromResult(cmpCfg, runSamples) {
  if (cmpCfg.resolution || cmpCfg.aspect_ratios) {
    setCompareSizeMode("buckets");
    $("cmpResolution").value = cmpCfg.resolution ? String(cmpCfg.resolution) : "";
    state.cmpAspectRatios = cmpCfg.aspect_ratios
      ? normalizeRatiosClient(String(cmpCfg.aspect_ratios).split(","))
      : ["1:1"];
    state.cmpResolutionMultiple = normalizeResolutionMultipleClient(cmpCfg.resolution_multiple);
    $("cmpWidth").value = "";
    $("cmpHeight").value = "";
    return;
  }
  if (cmpCfg.width != null || cmpCfg.height != null) {
    setCompareSizeMode("fixed");
    $("cmpWidth").value = cmpCfg.width != null ? String(cmpCfg.width) : "";
    $("cmpHeight").value = cmpCfg.height != null ? String(cmpCfg.height) : "";
    $("cmpResolution").value = "";
    state.cmpAspectRatios = ["1:1"];
    return;
  }
  const dimMap = new Map();
  for (const s of runSamples || []) {
    const w = Number(s && s.width);
    const h = Number(s && s.height);
    if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
      dimMap.set(`${w}x${h}`, [w, h]);
    }
  }
  const uniqueDims = [...dimMap.values()];
  if (uniqueDims.length === 1) {
    const [w, h] = uniqueDims[0];
    if (w === h) {
      setCompareSizeMode("buckets");
      $("cmpResolution").value = String(w);
      state.cmpAspectRatios = ["1:1"];
      $("cmpWidth").value = "";
      $("cmpHeight").value = "";
    } else {
      setCompareSizeMode("fixed");
      $("cmpWidth").value = String(w);
      $("cmpHeight").value = String(h);
      $("cmpResolution").value = "";
      state.cmpAspectRatios = ["1:1"];
    }
    return;
  }
  if (uniqueDims.length > 1) {
    const grid = _inferBucketGrid(uniqueDims);
    if (grid) {
      setCompareSizeMode("buckets");
      $("cmpResolution").value = grid.resList.join(", ");
      state.cmpAspectRatios = normalizeRatiosClient(grid.ratios);
      state.cmpResolutionMultiple = normalizeResolutionMultipleClient(grid.multiple);
      $("cmpWidth").value = "";
      $("cmpHeight").value = "";
      return;
    }
  }
  setCompareSizeMode("buckets");
  $("cmpResolution").value = "";
  $("cmpWidth").value = "";
  $("cmpHeight").value = "";
  state.cmpAspectRatios = ["1:1"];
  state.cmpResolutionMultiple = 64;
}

/**
 * Load a saved Compare run's models, sample specs, CLIP/VAE, and evaluation
 * settings into the Compare tab for editing or re-running.
 */
export async function loadResultIntoCompare(res, runName = "") {
  if (!res || !(state.env && state.env.comfyui)) return;
  const cmpCfg = (res.compare_config && typeof res.compare_config === "object") ? res.compare_config : {};
  const runModels = Array.isArray(res.models) ? res.models : [];
  const runSamples = Array.isArray(res.samples) ? res.samples : [];
  const notes = [];

  // Refresh model list once if any path in this run isn't in state.models yet
  if (runModels.some((m) => m && m.path && !_resolveModelPath(m.path)) && !state.refreshingModels) {
    await hooks.loadModels({ refresh: true });
  }

  // 1. Reference & Candidate models (preserving baseline order)
  $("cmpModelFilter").value = "";
  renderCompareModelControls();
  const refEntry = runModels.find((m) => m && m.name === res.reference) || runModels[0] || null;
  const candEntries = runModels.filter((m) => m && m !== refEntry);
  if (refEntry && refEntry.path) {
    const refPath = _resolveModelPath(refEntry.path);
    if (refPath) {
      $("cmpRef").value = refPath;
    } else {
      notes.push(`Reference model not found on disk: ${refEntry.path}`);
    }
  }
  const refVal = $("cmpRef").value;
  const nextCands = [];
  for (const cm of candEntries) {
    if (!cm.path) continue;
    const resolved = _resolveModelPath(cm.path);
    if (!resolved) {
      notes.push(`Candidate model not found on disk: ${cm.path}`);
    } else if (resolved !== refVal && !nextCands.includes(resolved)) {
      nextCands.push(resolved);
    }
  }
  state.cmpCandidates = nextCands;

  // 2. Sample spec(s) & sample selection
  const rawInputList = Array.isArray(cmpCfg.inputs) && cmpCfg.inputs.length
    ? cmpCfg.inputs
    : (Array.isArray(res.inputs) && res.inputs.length
      ? res.inputs
      : [...new Set(runSamples.map((s) => s && s.source).filter(Boolean))]);
  const matchedSpecs = [];
  const missingSpecs = [];
  for (const rawIn of rawInputList) {
    const resolved = _resolveSpecNameFromList(rawIn);
    if (resolved) {
      if (!matchedSpecs.includes(resolved)) matchedSpecs.push(resolved);
    } else if (rawIn) {
      missingSpecs.push(String(rawIn));
    }
  }
  if (missingSpecs.length) {
    notes.push(`Sample spec(s) not found: ${missingSpecs.join(", ")}`);
  }
  if (matchedSpecs.length) {
    _saveActiveToCache();
    await Promise.all(matchedSpecs.map((sn) => fetchSpecIntoCache(sn)));
    state.cmpInputs = matchedSpecs;
    state.cmpCustomSelected = null;
    state.cmpRandomSelected = null;
    _loadActiveFromCache(matchedSpecs[0]);

    const fileCounts = matchedSpecs.map((sn) => _samplesForSpec(sn).length);
    const totalAvail = fileCounts.reduce((a, b) => a + b, 0);
    if (Array.isArray(cmpCfg.samples) && cmpCfg.samples.length) {
      const mapped = _mapCliSelectedToSpecKeys(cmpCfg.samples);
      if (mapped.size) {
        state.cmpCustomSelected = mapped;
        $("cmpSampleOrder").value = "custom";
        $("cmpMaxSamples").value = String(mapped.size);
      } else {
        $("cmpSampleOrder").value = "sequential";
        $("cmpMaxSamples").value = runSamples.length && runSamples.length < totalAvail ? String(runSamples.length) : "";
      }
    } else if (cmpCfg.sample_order === "random") {
      $("cmpSampleOrder").value = "random";
      const lim = cmpCfg.max_samples ?? runSamples.length;
      $("cmpMaxSamples").value = lim && lim < totalAvail ? String(lim) : "";
    } else if (cmpCfg.max_samples != null) {
      $("cmpSampleOrder").value = "sequential";
      $("cmpMaxSamples").value = Number(cmpCfg.max_samples) >= totalAvail ? "" : String(cmpCfg.max_samples);
    } else if (!runSamples.length || runSamples.length >= totalAvail) {
      $("cmpSampleOrder").value = "sequential";
      $("cmpMaxSamples").value = "";
    } else {
      // Infer whether runSamples matches exact sequential balanced slice, else custom checkboxes
      const quotas = _balancedQuotasClient(fileCounts, runSamples.length);
      const multi = matchedSpecs.length >= 2;
      const labels = _sourceLabelsClient(matchedSpecs);
      const expectedSeq = [];
      matchedSpecs.forEach((sn, fi) => {
        const samps = _samplesForSpec(sn);
        const lbl = labels[fi];
        for (let i = 0; i < Math.min(quotas[fi], samps.length); i++) {
          const sname = samps[i].name ?? `s${i}`;
          expectedSeq.push(multi ? `${lbl}/${sname}` : sname);
        }
      });
      const actualNames = runSamples.map((s) => s && s.name).filter(Boolean);
      const isExactSeq = actualNames.length === expectedSeq.length
        && actualNames.every((nm, i) => nm === expectedSeq[i]);
      if (isExactSeq) {
        $("cmpSampleOrder").value = "sequential";
        $("cmpMaxSamples").value = String(runSamples.length);
      } else {
        const mapped = _mapCliSelectedToSpecKeys(actualNames);
        if (mapped.size) {
          state.cmpCustomSelected = mapped;
          $("cmpSampleOrder").value = "custom";
          $("cmpMaxSamples").value = String(mapped.size);
        } else {
          $("cmpSampleOrder").value = "sequential";
          $("cmpMaxSamples").value = String(runSamples.length);
        }
      }
    }
  } else if (!rawInputList.length) {
    notes.push("Legacy run did not record sample spec filenames — kept your current sample spec selection.");
  }

  // 3. Runtime CLIP & VAE
  const clipPath = (res.clip && res.clip.path) || "";
  const clipType = (res.clip && res.clip.type) || "";
  const vaePath = (res.vae && res.vae.path) || "";
  const audioVaePath = (res.audio_vae && res.audio_vae.path) || cmpCfg.audio_vae || "";
  fillNamedFileSelect($("cmpClipPath"), state.clips, clipPath, "(from spec / metadata)");
  fillNamedFileSelect($("cmpClipType"), (state.schema && state.schema.clip_types) || [], clipType, "(auto / from metadata)");
  fillNamedFileSelect($("cmpVaePath"), state.vaes, vaePath, "(from spec / metadata)");
  if ($("cmpAudioVaePath")) {
    fillNamedFileSelect($("cmpAudioVaePath"), state.vaes, audioVaePath, "(auto / none)");
  }

  // 4. Sampling overrides & resolution/buckets
  const steps = cmpCfg.steps ?? _uniformSampleField(runSamples, "steps");
  const cfgVal = cmpCfg.cfg ?? _uniformSampleField(runSamples, "cfg");
  const framesVal = cmpCfg.frames ?? _uniformSampleField(runSamples, "frames");
  const runIsVideo = Boolean(
    (framesVal != null && Number(framesVal) >= 2)
    || (res.videos && typeof res.videos === "object" && Object.keys(res.videos).length > 0)
  );
  setCompareMediaType(runIsVideo ? "video" : "image", { save: false });
  const sampler = cmpCfg.sampler ?? _uniformSampleField(runSamples, "sampler");
  const scheduler = cmpCfg.scheduler ?? _uniformSampleField(runSamples, "scheduler");
  $("cmpSteps").value = steps != null ? String(steps) : "";
  $("cmpCfg").value = cfgVal != null ? String(cfgVal) : "";
  if ($("cmpFrames")) $("cmpFrames").value = (runIsVideo && framesVal != null) ? String(framesVal) : "";
  $("cmpSampler").value = sampler ? String(sampler) : "";
  $("cmpScheduler").value = scheduler ? String(scheduler) : "";
  $("cmpSeed").value = cmpCfg.seed != null ? String(cmpCfg.seed) : "";
  _applySizeFromResult(cmpCfg, runSamples);

  const rawAttn = String(res.attention || "").toLowerCase();
  const normAttn = (!rawAttn || rawAttn === "pytorch" || rawAttn === "sdpa" || rawAttn === "default") ? "default" : rawAttn;
  const attnOpts = [...$("cmpAttention").options].map((o) => o.value);
  $("cmpAttention").value = attnOpts.includes(normAttn) ? normAttn : "default";

  // 5. Pixels, images, loaders, and run flags
  const pxVal = res.pixels && ["final", "none", "all"].includes(res.pixels) ? res.pixels : "none";
  $("cmpPixels").value = pxVal;
  const hasImgs = Boolean(res.images && Object.keys(res.images).length);
  $("cmpImages").checked = hasImgs;
  if (cmpCfg.images_steps && ["auto", "final", "all"].includes(cmpCfg.images_steps)) {
    $("cmpImagesSteps").value = cmpCfg.images_steps;
  } else if (hasImgs) {
    let multiStep = false;
    for (const bySample of Object.values(res.images)) {
      if (bySample && typeof bySample === "object") {
      for (const arr of Object.values(bySample)) {
        if (Array.isArray(arr) && new Set(arr.map((fn) => stepOf(fn)).filter((st) => st >= 0)).size > 1) {
          multiStep = true;
          break;
        }
      }
      }
      if (multiStep) break;
    }
    $("cmpImagesSteps").value = multiStep ? "all" : "auto";
  } else {
    $("cmpImagesSteps").value = "auto";
  }

  if (Array.isArray(cmpCfg.loader) && cmpCfg.loader.length) {
    if (cmpCfg.loader.length === 1 && cmpCfg.loader[0] === "auto") {
      $("cmpLoaderMode").value = "auto";
      $("cmpLoaders").value = "";
    } else {
      $("cmpLoaderMode").value = "custom";
      $("cmpLoaders").value = cmpCfg.loader.join("; ");
    }
  } else {
    $("cmpLoaderMode").value = "auto";
    $("cmpLoaders").value = "";
  }
  $("cmpRunName").value = "";
  $("cmpNoCache").checked = false;
  $("cmpForce").checked = false;

  // 6. Persist, render, switch to Compare view
  _cmpLastRefModel = $("cmpRef").value || "";
  saveRuntimeSelection();
  renderCompareModelControls();
  renderSampleSpecControls();
  renderMaxSamplesMenu();
  renderSpecGui();
  renderCompareRatioChips();
  hooks.showView("compare");
  hooks.showCompareRightTab("editor");
  await refreshCompareModelHints();
  $("cmpHintsBadge").textContent = runName ? `loaded: ${runName.replace(/\.json$/i, "")}` : "loaded from run";
  updateCompareUI();
  appendLog("compare", `loaded settings from run ${runName || "(selected)"}`, "ok");
  if (notes.length) {
    showErrorModal({
      title: "Loaded into Compare (partial match)",
      errors: notes,
    });
  }
}

function renderSpecGui() {
  const sp = state.sampleSpec;
  const cardsBox = $("cmpSampleCards");
  if (!sp) {
    cardsBox.innerHTML = `<div class="muted">Fix JSON syntax in Raw JSON mode to edit visually.</div>`;
    updateSampleCounters();
    return;
  }

  $("spDefSteps").value = sp.steps ?? "";
  $("spDefW").value = sp.width ?? "";
  $("spDefH").value = sp.height ?? "";
  $("spDefCfg").value = sp.cfg ?? "";
  if ($("spDefFrames")) $("spDefFrames").value = sp.frames ?? "";
  syncSpecFramesVisibility();
  $("spDefSampler").value = sp.sampler ?? "";
  $("spDefNeg").value = sp.negative ?? "";

  const defSteps = sp.steps ?? 8;
  const defW = sp.width ?? 512;
  const defH = sp.height ?? 512;
  const defCfg = sp.cfg ?? 1.0;
  const defNeg = sp.negative ? `default: ${sp.negative.slice(0, 40)}` : "default: (empty)";

  const samples = Array.isArray(sp.samples) ? sp.samples : [];
  if (!samples.length) {
    cardsBox.innerHTML = `<div class="card muted">No samples yet — click <strong>+ Add Sample</strong> above.</div>`;
    updateSampleCounters();
    return;
  }

  const activeSet = activeSampleNameSetForSpec(state.cmpActiveSpec);
  cardsBox.innerHTML = samples.map((s, idx) => {
    const sname = s.name ?? `s${idx}`;
    const isActive = activeSet !== null && activeSet.has(sname);
    const isRandom = activeSet === null;
    const cls = isRandom ? "" : (isActive ? " active-run" : " skipped-run");
    return `
    <div class="sample-card${cls}" data-sidx="${idx}">
      <div class="sample-card-head">
        <input type="checkbox" class="sample-chk" data-s-chk="${idx}"${isActive ? " checked" : ""} title="Include this sample in the comparison run">
        <span class="pill">#${idx + 1}</span>
        <span class="pill ok sample-run-pill${(!isRandom && isActive) ? "" : " hidden"}">RUN</span>
        <span class="pill cyan sample-bucket-pill hidden" title="Bucket size override (from original spec index)"></span>
        <input data-sf="name" value="${esc(sname)}" placeholder="sample name" spellcheck="false">
        <div class="flex-row push-right">
          <button class="xs" data-dup="${idx}" type="button">Duplicate</button>
          <button class="xs danger" data-del="${idx}" type="button">Delete</button>
        </div>
      </div>
      <textarea data-sf="prompt" placeholder="Enter prompt text…">${esc(s.prompt ?? "")}</textarea>
      <input class="filter-input" data-sf="negative" value="${esc(s.negative ?? "")}" placeholder="negative override (${esc(defNeg)})" spellcheck="false">
      <div class="grid5">
        <div><label class="field-lbl"><span>Seed</span></label><input data-sf="seed" type="number" min="0" value="${s.seed ?? ""}" placeholder="auto (${idx})"></div>
        <div><label class="field-lbl"><span>Steps</span></label><input data-sf="steps" type="number" min="1" value="${s.steps ?? ""}" placeholder="def (${defSteps})"></div>
        <div><label class="field-lbl"><span>Width</span></label><input data-sf="width" type="number" min="64" step="64" value="${s.width ?? ""}" placeholder="def (${defW})"></div>
        <div><label class="field-lbl"><span>Height</span></label><input data-sf="height" type="number" min="64" step="64" value="${s.height ?? ""}" placeholder="def (${defH})"></div>
        <div><label class="field-lbl"><span>CFG</span></label><input data-sf="cfg" type="number" min="0" step="0.5" value="${s.cfg ?? ""}" placeholder="def (${defCfg})"></div>
      </div>
    </div>
  `;
  }).join("");

  cardsBox.querySelectorAll(".sample-card").forEach((card) => {
    const idx = Number(card.dataset.sidx);
    const chk = card.querySelector(".sample-chk");
    if (chk) {
      chk.addEventListener("change", () => {
        const list = state.sampleSpec?.samples || [];
        const item = list[idx];
        if (!item) return;
        const sname = item.name ?? `s${idx}`;
        const skey = _specKey(state.cmpActiveSpec, sname);
        if (!(state.cmpCustomSelected instanceof Set)) {
          const curActive = activeSampleKeySetAll();
          state.cmpCustomSelected = new Set(curActive ? [...curActive] : []);
        }
        if (chk.checked) state.cmpCustomSelected.add(skey);
        else state.cmpCustomSelected.delete(skey);
        $("cmpSampleOrder").value = "custom";
        $("cmpMaxSamples").value = String(state.cmpCustomSelected.size);
        updateCompareUI();
      });
    }
    card.querySelectorAll("[data-sf]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const field = inp.dataset.sf;
        const item = state.sampleSpec.samples[idx];
        if (!item) return;
        const oldName = item.name ?? `s${idx}`;
        const raw = inp.value;
        if (["seed", "steps", "width", "height"].includes(field)) {
          if (raw.trim() === "") delete item[field];
          else item[field] = parseInt(raw, 10);
        } else if (field === "cfg") {
          if (raw.trim() === "") delete item[field];
          else item[field] = parseFloat(raw);
        } else if (field === "negative") {
          if (raw === "") delete item.negative;
          else item.negative = raw;
        } else {
          item[field] = raw;
          if (field === "name" && state.cmpCustomSelected instanceof Set) {
            const oldKey = _specKey(state.cmpActiveSpec, oldName);
            if (state.cmpCustomSelected.has(oldKey)) {
              state.cmpCustomSelected.delete(oldKey);
              state.cmpCustomSelected.add(_specKey(state.cmpActiveSpec, raw));
            }
          }
        }
        syncRawFromSpecObj(true);
        updateCompareUI();
      });
    });
  });

  cardsBox.querySelectorAll("[data-dup]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.dup);
      const orig = state.sampleSpec.samples[idx];
      const copy = JSON.parse(JSON.stringify(orig));
      copy.name = `${orig.name || "s" + idx}_copy`;
      copy.seed = (Number.isFinite(Number(orig.seed)) ? Number(orig.seed) : idx) + 1;
      state.sampleSpec.samples.splice(idx + 1, 0, copy);
      syncRawFromSpecObj(true);
      renderSpecGui();
      updateCompareUI();
    });
  });

  cardsBox.querySelectorAll("[data-del]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.del);
      const removed = state.sampleSpec.samples[idx];
      if (removed && state.cmpCustomSelected instanceof Set) {
        state.cmpCustomSelected.delete(_specKey(state.cmpActiveSpec, removed.name ?? `s${idx}`));
      }
      state.sampleSpec.samples.splice(idx, 1);
      syncRawFromSpecObj(true);
      renderSpecGui();
      updateCompareUI();
    });
  });

  applySampleCardFilter();
  updateSampleCounters();
}

function applySpecDefaultsFromGui() {
  if (!state.sampleSpec) state.sampleSpec = defaultSpecObj();
  const sp = state.sampleSpec;
  const setOptInt = (key, id) => {
    const v = $(id).value.trim();
    if (v === "") delete sp[key]; else sp[key] = parseInt(v, 10);
  };
  const setOptFloat = (key, id) => {
    const v = $(id).value.trim();
    if (v === "") delete sp[key]; else sp[key] = parseFloat(v);
  };
  setOptInt("steps", "spDefSteps");
  setOptInt("width", "spDefW");
  setOptInt("height", "spDefH");
  setOptFloat("cfg", "spDefCfg");
  if ($("spDefFrames")) {
    const fv = $("spDefFrames").value.trim();
    const fn = parseInt(fv, 10);
    if (!fv || !Number.isFinite(fn) || fn < 2) delete sp.frames;
    else sp.frames = fn;
  }
  const samp = $("spDefSampler").value.trim();
  if (samp) sp.sampler = samp; else delete sp.sampler;
  const neg = $("spDefNeg").value;
  if (neg) sp.negative = neg; else delete sp.negative;

  syncRawFromSpecObj(true);
  renderSpecGui();
  updateCompareUI();
}

function comparePayload() {
  _saveActiveToCache();
  const ref = $("cmpRef").value;
  const cands = [...state.cmpCandidates];
  const { sliced, limit, isCustom } = effectiveCompareSampleCount();
  const inputPaths = state.cmpInputs.map(_specInputPath).filter(Boolean);
  const p = {
    models: ref ? [ref, ...cands] : cands,
    input: inputPaths[0] || "",
    inputs: inputPaths,
    pixels: $("cmpPixels").value || "final",
    images: $("cmpImages").checked,
    images_steps: $("cmpImagesSteps").value || "auto",
    no_cache: $("cmpNoCache").checked,
    force: $("cmpForce").checked,
  };
  const isVideo = state.cmpMediaType === "video";
  const clipP = $("cmpClipPath").value.trim();
  const clipT = $("cmpClipType").value.trim();
  const vaeP = $("cmpVaePath").value.trim();
  const audioVaeP = isVideo ? ($("cmpAudioVaePath")?.value || "").trim() : "";
  if (clipP) p.clip = clipP;
  if (clipT) p.clip_type = clipT;
  if (vaeP) p.vae = vaeP;
  if (audioVaeP) p.audio_vae = audioVaeP;
  if (isCustom && state.cmpCustomSelected instanceof Set) {
    const multi = state.cmpInputs.length >= 2;
    const labels = _sourceLabelsClient(state.cmpInputs);
    const ordered = [];
    state.cmpInputs.forEach((sn, fi) => {
      const lbl = labels[fi];
      const samps = _samplesForSpec(sn);
      samps.forEach((s, idx) => {
        const sname = s.name ?? `s${idx}`;
        if (state.cmpCustomSelected.has(_specKey(sn, sname))) {
          ordered.push(multi ? `${lbl}/${sname}` : sname);
        }
      });
    });
    if (ordered.length) p.samples_selected = ordered;
  } else if (sliced) {
    p.max_samples = limit;
    p.sample_order = $("cmpSampleOrder").value || "sequential";
  }
  const rn = $("cmpRunName").value.trim();
  if (rn) p.run = rn;
  const numKeys = state.cmpSizeMode === "buckets"
    ? [["cmpSteps", "steps"], ["cmpCfg", "cfg"], ["cmpSeed", "seed"]]
    : [["cmpSteps", "steps"], ["cmpWidth", "width"], ["cmpHeight", "height"], ["cmpCfg", "cfg"], ["cmpSeed", "seed"]];
  for (const [elId, key] of numKeys) {
    const v = ($(elId)?.value || "").trim();
    if (v) p[key] = Number(v);
  }
  if (isVideo) {
    const fv = ($("cmpFrames")?.value || "").trim();
    if (fv) {
      p.frames = Number(fv);
    } else {
      const allSpecsHaveFrames = state.cmpInputs.length > 0 && state.cmpInputs.every((sn) => {
        const ent = state.cmpSpecCache.get(sn);
        return Number(ent?.obj?.frames) >= 2;
      });
      if (!allSpecsHaveFrames) p.frames = DEFAULT_COMPARE_VIDEO_FRAMES;
    }
  }
  if (state.cmpSizeMode === "buckets") {
    const eff = effectiveCompareBuckets();
    if (eff.valid) {
      if (eff.resStr) p.resolution = eff.resStr;
      if (!(eff.ratios.length === 1 && eff.ratios[0] === "1:1")) {
        p.aspect_ratios = eff.ratios;
      }
      if (eff.multiple !== 64) {
        p.resolution_multiple = eff.multiple;
      }
    }
  }
  for (const [elId, key] of [["cmpSampler", "sampler"], ["cmpScheduler", "scheduler"]]) {
    const v = $(elId).value.trim();
    if (v) p[key] = v;
  }
  const attn = $("cmpAttention").value || "default";
  if (attn && attn !== "default") p.attention = attn;
  const loaderMode = $("cmpLoaderMode").value || "auto";
  p.loader_mode = loaderMode;
  if (loaderMode === "auto") {
    p.auto_loader_needed = Boolean(state.cmpDetectedLoaders && state.cmpDetectedLoaders.needs_auto);
  } else if (loaderMode === "custom") {
    const lv = $("cmpLoaders").value.trim();
    if (lv) p.loaders = lv;
  }
  return p;
}

function _collectDirtySampleTexts() {
  _saveActiveToCache();
  const map = {};
  for (const sn of state.cmpInputs) {
    const ent = state.cmpSpecCache.get(sn);
    if (ent && ent.dirty && ent.text) {
      map[_specInputPath(sn)] = ent.text;
    }
  }
  return map;
}

function _mapCliSelectedToSpecKeys(selectedNames) {
  const out = new Set();
  if (!Array.isArray(selectedNames)) return out;
  const multi = state.cmpInputs.length >= 2;
  if (!multi) {
    const sn = state.cmpInputs[0] || "";
    for (const nm of selectedNames) out.add(_specKey(sn, nm));
    return out;
  }
  const labels = _sourceLabelsClient(state.cmpInputs);
  const labelToSpec = new Map();
  state.cmpInputs.forEach((sn, i) => labelToSpec.set(labels[i], sn));
  for (const full of selectedNames) {
    const slash = String(full).indexOf("/");
    if (slash > 0) {
      const lbl = full.slice(0, slash);
      const rest = full.slice(slash + 1);
      const sn = labelToSpec.get(lbl);
      if (sn) out.add(_specKey(sn, rest));
    }
  }
  return out;
}

let cmpPreviewSeq = 0;
let cmpPreviewTimer = null;
function scheduleComparePreview() {
  clearTimeout(cmpPreviewTimer);
  cmpPreviewTimer = setTimeout(async () => {
    const seq = ++cmpPreviewSeq;
    try {
      const payload = comparePayload();
      const dirtyMap = _collectDirtySampleTexts();
      if (Object.keys(dirtyMap).length) payload.sample_texts = dirtyMap;
      const res = await api.previewCompare(payload);
      if (seq === cmpPreviewSeq) {
        $("cmpCmdPreview").textContent = (res.argv || []).join(" ");
        if ($("cmpSampleOrder").value === "random" && Array.isArray(res.selected_samples)) {
          state.cmpRandomSelected = _mapCliSelectedToSpecKeys(res.selected_samples);
        } else {
          state.cmpRandomSelected = null;
        }
        syncSampleCardHighlights();
        renderCompareRatioChips();
        state.cmpTimeEst = res.timing || null;
        renderTimeEstBox($("cmpTimeEstBox"), state.cmpTimeEst);
      }
    } catch (err) {
      if (seq === cmpPreviewSeq) {
        $("cmpCmdPreview").textContent = "(preview unavailable: " + err.message + ")";
        state.cmpTimeEst = null;
        renderTimeEstBox($("cmpTimeEstBox"), null);
      }
    }
  }, 100);
}

export function updateCompareUI() {
  _saveActiveToCache();
  const ref = $("cmpRef").value;
  const cands = state.cmpCandidates;
  $("cmpCandCount").textContent = `${cands.length} selected`;
  $("cmpImagesSteps").disabled = !$("cmpImages").checked;
  renderDetectedLoaders();
  updateSampleActionButtons();
  updateSampleCounters();
  renderCompareRatioChips();

  // Dynamic `default: N` placeholder on #cmpFrames based on selected sample spec(s) (Video mode).
  syncSpecFramesVisibility();
  const specFrames = [];
  for (const sn of state.cmpInputs) {
    const ent = state.cmpSpecCache.get(sn);
    const fr = ent && ent.obj && ent.obj.frames != null ? Number(ent.obj.frames) : null;
    if (fr && Number.isFinite(fr) && fr >= 2) specFrames.push(fr);
  }
  if (!specFrames.length && state.sampleSpec && state.sampleSpec.frames >= 2) {
    specFrames.push(Number(state.sampleSpec.frames));
  }
  const frEl = $("cmpFrames");
  if (frEl) {
    const uniqFr = [...new Set(specFrames)];
    if (uniqFr.length === 1) {
      frEl.placeholder = `default: ${uniqFr[0]}`;
    } else if (uniqFr.length > 1) {
      frEl.placeholder = `default: ${uniqFr.join("/")}`;
    } else {
      frEl.placeholder = `default: ${DEFAULT_COMPARE_VIDEO_FRAMES}`;
    }
  }

  const errs = [];
  const warns = [];
  $("cmpRef").classList.remove("invalid");
  $("cmpCandList").classList.remove("invalid");
  $("cmpSamples").classList.remove("invalid");
  $("cmpMaxSamples").classList.remove("invalid");
  $("cmpResolution")?.classList.remove("invalid");

  const effBuckets = effectiveCompareBuckets();
  if (!effBuckets.valid && effBuckets.error) {
    errs.push(effBuckets.error);
    $("cmpResolution")?.classList.add("invalid");
  }

  const { used, total, sliced, error: limitErr } = effectiveCompareSampleCount();
  if (state.env && !state.env.comfyui) errs.push("Model comparison requires --comfyui or COMFYUI_PATH when starting server.");
  if (!ref) { errs.push("Select a reference model."); $("cmpRef").classList.add("invalid"); }
  if (!cands.length) { errs.push("Click at least one candidate model to compare."); $("cmpCandList").classList.add("invalid"); }
  if (ref && cands.includes(ref)) {
    errs.push("Reference model is also selected as a candidate — remove it from candidates.");
    $("cmpCandList").classList.add("invalid");
  }
  if (!state.cmpInputs.length) { errs.push("Select at least one sample spec."); $("cmpSamples").classList.add("invalid"); }
  if (limitErr) { errs.push(limitErr); $("cmpMaxSamples").classList.add("invalid"); }

  const dirtySpecs = [];
  for (const sn of state.cmpInputs) {
    const ent = state.cmpSpecCache.get(sn);
    if (!ent) continue;
    if (ent.parseErr) errs.push(`${sn}: ${ent.parseErr}`);
    else if (ent.obj) {
      const samps = ent.obj.samples || [];
      if (!samps.length) errs.push(`${sn}: sample spec must contain at least one sample.`);
      else if (samps.some((s) => !String(s.prompt || "").trim())) errs.push(`${sn}: every sample needs a non-empty prompt.`);
    }
    if (ent.dirty) dirtySpecs.push(sn);
  }
  if (dirtySpecs.length) {
    warns.push(`Unsaved edits in ${dirtySpecs.join(", ")} (Run will ask to Save or Run Temporary).`);
  }
  if (state.cmpMediaType !== "video" && specFrames.length > 0) {
    warns.push("Selected sample spec defines video frames — switch Model type to Video or pick an image sample spec.");
  }
  const hasVae = Boolean(effectiveCompareVae() || (state.cmpModelHints && state.cmpModelHints.vae));
  if (($("cmpPixels").value !== "none" || $("cmpImages").checked) && !hasVae) {
    warns.push("No VAE selected (and none found in candidate metadata) — select a VAE for pixel metrics & image saving.");
  }
  const loaderMode = $("cmpLoaderMode").value || "auto";
  const detItems = (state.cmpDetectedLoaders && Array.isArray(state.cmpDetectedLoaders.items))
    ? state.cmpDetectedLoaders.items.filter((it) => it.detected)
    : [];
  if (loaderMode === "auto") {
    for (const it of detItems) {
      if (it.error) errs.push(it.error);
    }
  } else if (loaderMode === "native") {
    if (detItems.length) {
      const names = detItems.map((it) => `${it.name} (${it.format})`).join(", ");
      warns.push(`Third-party format detected (${names}) — switch Model Loader to Auto or Custom to load.`);
    }
  } else if (loaderMode === "custom") {
    if (detItems.length && !$("cmpLoaders").value.trim()) {
      warns.push("Third-party format detected — enter --loader specs, click Use detected, or switch to Auto.");
    }
  }

  const setTag = state.cmpInputs.length >= 2 ? ` across ${state.cmpInputs.length} sets` : "";
  renderPreflight(
    $("cmpPreflight"),
    errs,
    warns,
    `Ready — 1 ref vs ${cands.length} candidate(s) × ${sliced ? `${used}/${total}` : used} sample(s)${setTag}`
  );
  $("cmpRun").disabled = Boolean(state.running || state.refreshingModels) || errs.length > 0;
  scheduleComparePreview();
  return errs;
}

async function handleRunCompare() {
  if (state.running) return;
  if (updateCompareUI().length) return;
  const dirtySpecs = state.cmpInputs.filter((sn) => state.cmpSpecCache.get(sn)?.dirty);
  let tempSampleTexts = null;
  if (dirtySpecs.length) {
    const choice = await confirmUnsavedAction("Sample Spec", dirtySpecs.join(", "));
    if (choice === "cancel") return;
    if (choice === "save") {
      try {
        for (const sn of dirtySpecs) {
          const ent = state.cmpSpecCache.get(sn);
          const res = await api.saveSample(sn, ent.text);
          ent.dirty = false;
          if (res.name !== sn) {
            state.cmpSpecCache.delete(sn);
            state.cmpSpecCache.set(res.name, ent);
            state.cmpInputs = state.cmpInputs.map((x) => (x === sn ? res.name : x));
            if (state.cmpActiveSpec === sn) state.cmpActiveSpec = res.name;
            if (state.cmpCustomSelected instanceof Set) {
              const oldP = `${sn}\0`;
              const newP = `${res.name}\0`;
              for (const k of [...state.cmpCustomSelected]) {
                if (k.startsWith(oldP)) {
                  state.cmpCustomSelected.delete(k);
                  state.cmpCustomSelected.add(newP + k.slice(oldP.length));
                }
              }
            }
          }
          appendLog("compare", `saved sample spec ${res.name}`, "ok");
        }
        state.sampleDirty = false;
        $("sampleDirtyHint").textContent = "saved";
        state.samplesList = await api.listFiles("samples");
        renderSampleSpecControls();
        updateCompareUI();
      } catch (err) {
        showErrorModal({ title: "Save sample spec failed", errors: [err.message] });
        return;
      }
    } else {
      tempSampleTexts = _collectDirtySampleTexts();
    }
  }
  const payload = comparePayload();
  if (tempSampleTexts && Object.keys(tempSampleTexts).length) {
    payload.sample_texts = tempSampleTexts;
  }
  await runCompareJob(payload);
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
export function initCompare() {
  $("cmpRefreshModels").addEventListener("click", () => hooks.loadModels({ refresh: true }));
  $("cmpClipRecipeTip").addEventListener("click", () => $("cmpRecipeBox").classList.toggle("hidden"));
  $("cmpLoadersTip").addEventListener("click", () => $("cmpLoadersHelp").classList.toggle("hidden"));
  $("cmpUseDetectedLoaders").addEventListener("click", () => {
    const det = state.cmpDetectedLoaders;
    if (!det || !Array.isArray(det.items)) return;
    const seen = new Set();
    const specs = [];
    for (const it of det.items) {
      if (it.detected && it.scoped_spec && !seen.has(it.scoped_spec)) {
        seen.add(it.scoped_spec);
        specs.push(it.scoped_spec);
      }
    }
    if (specs.length) {
      $("cmpLoaders").value = specs.join("; ");
      saveRuntimeSelection();
      updateCompareUI();
    }
  });

  $("cmpModelFilter").addEventListener("input", renderCompareModelControls);
  $("cmpRef").addEventListener("change", () => {
    const refVal = $("cmpRef").value;
    state.cmpCandidates = state.cmpCandidates.filter((p) => p !== refVal);
    if (refVal && refVal !== _cmpLastRefModel) {
      _cmpLastRefModel = refVal;
      $("cmpHintsBadge").textContent = "";
      applyRememberedCompareAssets(refVal, { force: true });
    }
    renderCompareModelControls();
    refreshCompareModelHints();
    updateCompareUI();
  });
  $("cmpSamples").addEventListener("change", () => {
    const chosen = $("cmpSamples").value;
    if (chosen) addSampleSpec(chosen);
  });
  $("reloadSample").addEventListener("click", () => {
    if (state.cmpActiveSpec) loadSampleSpec(state.cmpActiveSpec, { force: true });
  });
  $("spSampleFilter")?.addEventListener("input", () => {
    state.cmpSampleFilter = $("spSampleFilter").value;
    applySampleCardFilter();
  });
  $("spClearFilter")?.addEventListener("click", () => {
    state.cmpSampleFilter = "";
    if ($("spSampleFilter")) $("spSampleFilter").value = "";
    applySampleCardFilter();
    $("spSampleFilter")?.focus();
  });
  $("spSelectOnlyShown")?.addEventListener("click", () => {
    const vis = getVisibleSampleKeysInActiveSpec();
    state.cmpCustomSelected = new Set(vis);
    $("cmpSampleOrder").value = "custom";
    $("cmpMaxSamples").value = String(state.cmpCustomSelected.size);
    updateCompareUI();
  });
  $("spCheckShown")?.addEventListener("click", () => {
    const vis = getVisibleSampleKeysInActiveSpec();
    if (!(state.cmpCustomSelected instanceof Set)) {
      const curActive = activeSampleKeySetAll();
      state.cmpCustomSelected = new Set(curActive ? [...curActive] : []);
    }
    for (const k of vis) state.cmpCustomSelected.add(k);
    $("cmpSampleOrder").value = "custom";
    $("cmpMaxSamples").value = String(state.cmpCustomSelected.size);
    updateCompareUI();
  });
  $("spUncheckShown")?.addEventListener("click", () => {
    const vis = getVisibleSampleKeysInActiveSpec();
    if (!(state.cmpCustomSelected instanceof Set)) {
      const curActive = activeSampleKeySetAll();
      state.cmpCustomSelected = new Set(curActive ? [...curActive] : []);
    }
    for (const k of vis) state.cmpCustomSelected.delete(k);
    $("cmpSampleOrder").value = "custom";
    $("cmpMaxSamples").value = String(state.cmpCustomSelected.size);
    updateCompareUI();
  });
  $("spAddSample").addEventListener("click", () => {
    if (!state.sampleSpec) state.sampleSpec = defaultSpecObj();
    if (!Array.isArray(state.sampleSpec.samples)) state.sampleSpec.samples = [];
    const n = state.sampleSpec.samples.length;
    state.sampleSpec.samples.push({ name: `s${n}`, prompt: "", seed: n });
    syncRawFromSpecObj(true);
    renderSpecGui();
    updateCompareUI();
  });
  for (const id of ["spDefSteps", "spDefW", "spDefH", "spDefCfg", "spDefFrames", "spDefSampler", "spDefNeg"]) {
    $(id)?.addEventListener("change", applySpecDefaultsFromGui);
  }
  $("cmpSampleText").addEventListener("input", () => {
    state.sampleDirty = true;
    $("sampleDirtyHint").textContent = "• unsaved";
    parseRawIntoSpecObj($("cmpSampleText").value);
    renderSpecGui();
    updateCompareUI();
  });
  const _replaceSpecName = (oldName, newName) => {
    if (oldName === newName) return;
    const ent = state.cmpSpecCache.get(oldName);
    if (ent) {
      state.cmpSpecCache.delete(oldName);
      state.cmpSpecCache.set(newName, ent);
    }
    state.cmpInputs = state.cmpInputs.map((x) => (x === oldName ? newName : x));
    if (state.cmpActiveSpec === oldName) state.cmpActiveSpec = newName;
    if (state.cmpCustomSelected instanceof Set) {
      const oldP = `${oldName}\0`;
      const newP = `${newName}\0`;
      for (const k of [...state.cmpCustomSelected]) {
        if (k.startsWith(oldP)) {
          state.cmpCustomSelected.delete(k);
          state.cmpCustomSelected.add(newP + k.slice(oldP.length));
        }
      }
    }
  };
  $("saveSample").addEventListener("click", async () => {
    const cur = state.cmpActiveSpec;
    if (!cur) return;
    const btn = $("saveSample");
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      const res = await api.saveSample(cur, $("cmpSampleText").value);
      state.sampleDirty = false;
      $("sampleDirtyHint").textContent = "saved";
      _saveActiveToCache();
      _replaceSpecName(cur, res.name);
      state.samplesList = await api.listFiles("samples");
      renderSampleSpecControls();
      appendLog("compare", `saved sample spec ${res.name}`, "ok");
      updateCompareUI();
    } catch (err) {
      showErrorModal({ title: "Save sample spec failed", errors: [err.message] });
    } finally {
      btn.disabled = false;
      updateSampleActionButtons();
    }
  });
  $("saveAsSample").addEventListener("click", async () => {
    const cur = state.cmpActiveSpec;
    const suggested = stripUserPrefix(cur || "eval-64.json");
    const name = window.prompt("Save sample spec under user/samples/ as (.json):", suggested);
    if (!name) return;
    const btn = $("saveAsSample");
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      const res = await api.saveSample(name.trim(), $("cmpSampleText").value);
      state.sampleDirty = false;
      $("sampleDirtyHint").textContent = "saved";
      _saveActiveToCache();
      if (cur) _replaceSpecName(cur, res.name);
      else {
        state.cmpInputs = [res.name];
        state.cmpActiveSpec = res.name;
        _saveActiveToCache();
      }
      state.samplesList = await api.listFiles("samples");
      renderSampleSpecControls();
      appendLog("compare", `saved sample spec ${res.name}`, "ok");
      updateCompareUI();
    } catch (err) {
      showErrorModal({ title: "Save As sample spec failed", errors: [err.message] });
    } finally {
      btn.disabled = false;
      btn.textContent = "Save As";
      updateSampleActionButtons();
    }
  });
  $("renameSample").addEventListener("click", async () => {
    const cur = state.cmpActiveSpec;
    if (!isUserAsset(cur)) return;
    const next = window.prompt("Rename user sample spec to (.json):", stripUserPrefix(cur));
    if (!next || next.trim() === stripUserPrefix(cur)) return;
    const btn = $("renameSample");
    btn.disabled = true;
    try {
      const res = await api.renameUserFile("samples", cur, next.trim());
      _replaceSpecName(cur, res.name);
      state.samplesList = await api.listFiles("samples");
      renderSampleSpecControls();
      appendLog("compare", `renamed ${res.old_name} -> ${res.name}`, "ok");
      await loadSampleSpec(res.name, { force: true });
    } catch (err) {
      showErrorModal({ title: "Rename sample spec failed", errors: [err.message] });
    } finally {
      updateSampleActionButtons();
    }
  });
  $("deleteSample").addEventListener("click", async () => {
    const cur = state.cmpActiveSpec;
    if (!isUserAsset(cur)) return;
    if (!window.confirm(`Delete user sample spec '${cur}'?`)) return;
    const btn = $("deleteSample");
    btn.disabled = true;
    try {
      await api.deleteUserFile("samples", cur);
      state.cmpSpecCache.delete(cur);
      state.samplesList = await api.listFiles("samples");
      state.cmpInputs = state.cmpInputs.filter((x) => x !== cur);
      if (state.cmpCustomSelected instanceof Set) {
        const oldP = `${cur}\0`;
        for (const k of [...state.cmpCustomSelected]) {
          if (k.startsWith(oldP)) state.cmpCustomSelected.delete(k);
        }
      }
      appendLog("compare", `deleted ${cur}`, "ok");
      if (state.cmpInputs.length) {
        _loadActiveFromCache(state.cmpInputs[0]);
        renderSampleSpecControls();
        renderSpecGui();
        updateCompareUI();
      } else {
        const fallback = stripUserPrefix(cur);
        const nextSpec = state.samplesList.includes(fallback)
          ? fallback
          : (state.samplesList.includes("default-64.json") ? "default-64.json" : (state.samplesList[0] || ""));
        await loadSampleSpec(nextSpec);
      }
    } catch (err) {
      showErrorModal({ title: "Delete sample spec failed", errors: [err.message] });
    } finally {
      updateSampleActionButtons();
    }
  });
  $("cmpApplySamplingHints").addEventListener("click", () => {
    const samp = state.cmpModelHints && state.cmpModelHints.sampling;
    if (!samp) return;
    if (samp.steps != null) $("cmpSteps").value = String(samp.steps);
    if (samp.cfg != null) $("cmpCfg").value = String(samp.cfg);
    if (samp.frames != null && Number(samp.frames) >= 2) {
      // Switch to Video mode without overwriting eval frames with short calibration length (e.g. 39f).
      setCompareMediaType("video", { save: false });
      if ($("cmpFrames")) $("cmpFrames").value = "";
    } else {
      setCompareMediaType("image", { save: false });
      if ($("cmpFrames")) $("cmpFrames").value = "";
    }
    const resArr = Array.isArray(samp.resolution) ? samp.resolution : [];
    const arArr = Array.isArray(samp.aspect_ratios) ? normalizeRatiosClient(samp.aspect_ratios) : ["1:1"];
    const isExplicitFixedRect = !resArr.length && samp.width != null && samp.height != null && samp.width !== samp.height;
    if (isExplicitFixedRect) {
      setCompareSizeMode("fixed");
      $("cmpWidth").value = String(samp.width);
      $("cmpHeight").value = String(samp.height);
      $("cmpResolution").value = "";
      state.cmpAspectRatios = ["1:1"];
      state.cmpResolutionMultiple = 64;
    } else {
      setCompareSizeMode("buckets");
      $("cmpResolution").value = resArr.length ? resArr.join(", ") : (samp.width != null ? String(samp.width) : "");
      state.cmpAspectRatios = arArr;
      state.cmpResolutionMultiple = normalizeResolutionMultipleClient(samp.resolution_multiple || 64);
      $("cmpWidth").value = "";
      $("cmpHeight").value = "";
    }
    if (samp.sampler) $("cmpSampler").value = String(samp.sampler);
    if (samp.scheduler) $("cmpScheduler").value = String(samp.scheduler);
    saveRuntimeSelection();
    updateCompareUI();
  });
  $("cmpClearSampling").addEventListener("click", () => {
    for (const id of ["cmpSteps", "cmpCfg", "cmpFrames", "cmpWidth", "cmpHeight", "cmpResolution", "cmpSampler", "cmpScheduler"]) {
      if ($(id)) $(id).value = "";
    }
    state.cmpAspectRatios = ["1:1"];
    state.cmpResolutionMultiple = 64;
    setCompareSizeMode("buckets");
    saveRuntimeSelection();
    updateCompareUI();
  });
  $("cmpMediaImage")?.addEventListener("click", () => {
    setCompareMediaType("image");
    updateCompareUI();
  });
  $("cmpMediaVideo")?.addEventListener("click", () => {
    setCompareMediaType("video");
    updateCompareUI();
  });
  setCompareMediaType(state.cmpMediaType, { save: false });
  $("cmpSizeFixed")?.addEventListener("click", () => {
    setCompareSizeMode("fixed");
    saveRuntimeSelection();
    updateCompareUI();
  });
  $("cmpSizeBuckets")?.addEventListener("click", () => {
    setCompareSizeMode("buckets");
    if (!$("cmpResolution").value.trim()) {
      const w = $("cmpWidth").value.trim();
      const h = $("cmpHeight").value.trim();
      if (w && w === h) $("cmpResolution").value = w;
    }
    saveRuntimeSelection();
    updateCompareUI();
  });
  renderCompareRatioChips();

  $("cmpMaxDropBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    renderMaxSamplesMenu();
    $("cmpMaxMenu").classList.toggle("hidden");
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#cmpMaxCombo")) $("cmpMaxMenu").classList.add("hidden");
  });
  $("cmpMaxSamples").addEventListener("input", () => {
    state.cmpCustomSelected = null;
    state.cmpRandomSelected = null;
    if ($("cmpSampleOrder").value === "custom") $("cmpSampleOrder").value = "sequential";
    updateCompareUI();
  });
  $("cmpSampleOrder").addEventListener("change", () => {
    if ($("cmpSampleOrder").value !== "custom") state.cmpCustomSelected = null;
    if ($("cmpSampleOrder").value !== "random") state.cmpRandomSelected = null;
    updateCompareUI();
  });

  // Persist user's manual CLIP/VAE, sampling overrides, and custom loaders to localStorage
  for (const id of [
    "cmpClipPath", "cmpClipType", "cmpVaePath", "cmpAudioVaePath",
    "cmpSteps", "cmpWidth", "cmpHeight", "cmpResolution", "cmpCfg", "cmpFrames", "cmpSampler", "cmpScheduler",
    "cmpAttention", "cmpLoaderMode", "cmpLoaders",
  ]) {
    const persist = () => {
      saveRuntimeSelection();
      updateCompareUI();
    };
    $(id).addEventListener("change", persist);
    if (!id.startsWith("cmpClip") && id !== "cmpVaePath" && id !== "cmpLoaderMode" && id !== "cmpAttention") $(id).addEventListener("input", persist);
  }
  for (const id of [
    "cmpPixels", "cmpImages", "cmpImagesSteps",
    "cmpRunName", "cmpSeed", "cmpNoCache", "cmpForce",
  ]) {
    $(id).addEventListener("input", updateCompareUI);
    $(id).addEventListener("change", updateCompareUI);
  }
  $("cmpRun").addEventListener("click", handleRunCompare);
  $("cmpCancel").addEventListener("click", handleCancel);
  $("cmpOpenResultBtn").addEventListener("click", () => {
    hooks.showView("results");
    if (state.cmpLastFinishedRun) {
      state.runCache.delete(state.cmpLastFinishedRun);
      hooks.selectCompareRun(state.cmpLastFinishedRun);
    }
  });
}
