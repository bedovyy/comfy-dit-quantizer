/**
 * Compare Studio: Reference/Candidate picker, GUI/Raw Sample Spec editor,
 * Runtime CLIP/VAE with localStorage persistence + checkpoint metadata hints,
 * Pre-flight validation, and Compare Run.
 */
import { api } from "../api.js";
import {
  $, appendLog, applyAssetSelects, computeClientBuckets, esc, fillGroupedAssetSelect,
  fillNamedFileSelect, fillSelectOptions, hooks, isUserAsset, lookupModelAssets,
  normalizeRatiosClient, parseResolutionInput, renderPreflight, renderRatioChipsControl,
  renderTimeEstBox, state, stripUserPrefix,
} from "./state.js";
import { confirmUnsavedAction, showErrorModal } from "./modals.js";
import { handleCancel, runCompareJob } from "./jobs.js";

const RUNTIME_STORAGE_KEY = "dq_cmp_runtime";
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

function setCompareSizeMode(mode) {
  state.cmpSizeMode = mode === "fixed" ? "fixed" : "buckets";
  const isBuckets = state.cmpSizeMode === "buckets";
  $("cmpSizeFixed")?.classList.toggle("active-toggle", !isBuckets);
  $("cmpSizeBuckets")?.classList.toggle("active-toggle", isBuckets);
  $("cmpSizeFixed")?.setAttribute("aria-checked", String(!isBuckets));
  $("cmpSizeBuckets")?.setAttribute("aria-checked", String(isBuckets));
  $("cmpFixedSizeWrap")?.classList.toggle("hidden", isBuckets);
  $("cmpBucketSizeWrap")?.classList.toggle("hidden", !isBuckets);
}

function effectiveCompareBuckets() {
  if (state.cmpSizeMode !== "buckets") {
    return { active: false, valid: true, buckets: null, resStr: "", ratios: ["1:1"], error: null };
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
        error: "Invalid resolution (enter integer >= 16, e.g. 1024 or 1024, 1536).",
      };
    }
    return {
      active: true,
      valid: true,
      buckets: computeClientBuckets(resList, ratios),
      resStr,
      ratios,
      error: null,
    };
  }
  if (!nonDefaultRatios) {
    return { active: false, valid: true, buckets: null, resStr: "", ratios, error: null };
  }
  const sp = state.sampleSpec || {};
  const dw = Number(sp.width) || 1024;
  const dh = Number(sp.height) || 1024;
  const baseRes = Math.max(16, Math.round(Math.sqrt(dw * dh)));
  return {
    active: true,
    valid: true,
    buckets: computeClientBuckets([baseRes], ratios),
    resStr: "",
    ratios,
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
    onChange: (next) => {
      state.cmpAspectRatios = next;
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
  const samples = (state.sampleSpec && Array.isArray(state.sampleSpec.samples)) ? state.sampleSpec.samples : [];
  const activeSet = activeSampleNameSet();
  const activeIdxs = [];
  for (let i = 0; i < samples.length; i++) {
    const sname = samples[i].name ?? `s${i}`;
    if (activeSet === null || activeSet.has(sname)) activeIdxs.push(i);
  }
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
    prev.textContent = `${buckets.length} buckets (${activeIdxs.length}s): ${parts.join(", ")}`;
  } else {
    prev.textContent = `${buckets.length} bucket${buckets.length === 1 ? "" : "s"}: ${buckets.map(([w, h]) => `${w}×${h}`).join(", ")}`;
  }
}

function saveRuntimeSelection() {
  try {
    localStorage.setItem(RUNTIME_STORAGE_KEY, JSON.stringify({
      clip: $("cmpClipPath").value.trim(),
      clip_type: $("cmpClipType").value.trim(),
      vae: $("cmpVaePath").value.trim(),
      steps: $("cmpSteps").value.trim(),
      cfg: $("cmpCfg").value.trim(),
      size_mode: state.cmpSizeMode,
      width: $("cmpWidth").value.trim(),
      height: $("cmpHeight").value.trim(),
      resolution: ($("cmpResolution")?.value || "").trim(),
      aspect_ratios: normalizeRatiosClient(state.cmpAspectRatios),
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
  if (saved.attention && ["default", "sdpa", "ck", "flash", "sage"].includes(saved.attention)) {
    $("cmpAttention").value = saved.attention === "sdpa" ? "default" : saved.attention;
  }
  if (saved.loader_mode && ["auto", "native", "custom"].includes(saved.loader_mode)) {
    $("cmpLoaderMode").value = saved.loader_mode;
  }
  if (saved.size_mode === "buckets" || saved.size_mode === "fixed") {
    setCompareSizeMode(saved.size_mode);
  }
  if (saved.aspect_ratios) {
    state.cmpAspectRatios = normalizeRatiosClient(saved.aspect_ratios);
  }
  for (const [id, key] of [
    ["cmpSteps", "steps"], ["cmpCfg", "cfg"], ["cmpWidth", "width"],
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

function updateSampleActionButtons() {
  const cur = $("cmpSamples").value || "";
  const isUser = isUserAsset(cur);
  const saveBtn = $("saveSample");
  if (saveBtn) {
    saveBtn.textContent = isUser ? "Save" : "Save to user/";
    saveBtn.title = isUser
      ? "Save changes to this user sample spec"
      : "Copy-on-write: saves a copy under user/samples/ without modifying the built-in preset";
  }
  if ($("renameSample")) {
    $("renameSample").disabled = !isUser;
    $("renameSample").title = isUser ? "Rename this user sample spec" : "Built-in presets are read-only";
  }
  if ($("deleteSample")) {
    $("deleteSample").disabled = !isUser;
    $("deleteSample").title = isUser ? "Delete this user sample spec" : "Built-in presets are read-only";
  }
}

export async function loadSampleSpec(name) {
  if (!name) {
    state.sampleSpec = defaultSpecObj();
    state.sampleParseErr = null;
    state.sampleDirty = false;
    $("sampleDirtyHint").textContent = "";
    syncRawFromSpecObj();
    renderSpecGui();
    updateCompareUI();
    return;
  }
  try {
    const txt = await api.getSample(name);
    $("cmpSampleText").value = txt;
    state.sampleDirty = false;
    $("sampleDirtyHint").textContent = "";
    parseRawIntoSpecObj(txt);
    const totalN = state.sampleSpec && Array.isArray(state.sampleSpec.samples) ? state.sampleSpec.samples.length : 0;
    state.cmpCustomSelected = null;
    state.cmpRandomSelected = null;
    if ($("cmpSampleOrder").value === "custom") $("cmpSampleOrder").value = "sequential";
    $("cmpMaxSamples").value = totalN > 16 ? "16" : "";
    renderMaxSamplesMenu();
    renderSpecGui();
  } catch (err) {
    $("cmpSampleText").value = "";
    state.sampleSpec = null;
    state.cmpCustomSelected = null;
    state.cmpRandomSelected = null;
    state.sampleParseErr = err.message;
    renderMaxSamplesMenu();
    renderSpecGui();
  }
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
  const total = state.sampleSpec && Array.isArray(state.sampleSpec.samples)
    ? state.sampleSpec.samples.length
    : 0;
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
      if ($("cmpSampleOrder").value === "custom") $("cmpSampleOrder").value = "sequential";
      menu.classList.add("hidden");
      syncSampleCardHighlights();
      updateCompareUI();
    });
  });
}

function effectiveCompareSampleCount() {
  const sp = state.sampleSpec;
  const samples = sp && Array.isArray(sp.samples) ? sp.samples : [];
  const total = samples.length;
  const order = $("cmpSampleOrder").value || "sequential";

  if (order === "custom" && state.cmpCustomSelected instanceof Set) {
    const valid = new Set(samples.map((s) => s.name));
    const kept = [...state.cmpCustomSelected].filter((n) => valid.has(n));
    const used = kept.length;
    if (used === 0 && total > 0) {
      return { total, used: 0, sliced: true, limit: 0, isCustom: true, error: "Select at least one sample checkbox to run." };
    }
    return { total, used, sliced: used < total, limit: used, isCustom: true, error: null };
  }

  const rawLimit = ($("cmpMaxSamples").value || "").trim();
  if (!rawLimit) {
    return { total, used: total, sliced: false, limit: 0, isCustom: false, error: null };
  }
  if (!/^\d+$/.test(rawLimit)) {
    return { total, used: total, sliced: false, limit: 0, isCustom: false, error: "Max samples must be a positive integer." };
  }
  const limit = parseInt(rawLimit, 10);
  if (limit < 1) {
    return { total, used: total, sliced: false, limit: 0, isCustom: false, error: "Max samples must be at least 1." };
  }
  if (total > 0 && limit > total) {
    return {
      total,
      used: total,
      sliced: false,
      limit,
      isCustom: false,
      error: `Max samples (${limit}) exceeds available samples in spec (${total}).`,
    };
  }
  const used = Math.min(limit, total);
  return { total, used, sliced: limit < total, limit, isCustom: false, error: null };
}

function activeSampleNameSet() {
  const sp = state.sampleSpec;
  const samples = sp && Array.isArray(sp.samples) ? sp.samples : [];
  const order = $("cmpSampleOrder").value || "sequential";
  const { used, isCustom } = effectiveCompareSampleCount();
  if (isCustom && state.cmpCustomSelected instanceof Set) {
    return state.cmpCustomSelected;
  }
  if (order === "random") {
    return state.cmpRandomSelected instanceof Set ? state.cmpRandomSelected : null;
  }
  return new Set(samples.slice(0, used).map((s, idx) => s.name ?? `s${idx}`));
}

function syncSampleCardHighlights() {
  const sp = state.sampleSpec;
  const samples = sp && Array.isArray(sp.samples) ? sp.samples : [];
  const activeSet = activeSampleNameSet();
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
  return (state.sampleSpec && state.sampleSpec.vae && state.sampleSpec.vae.path) || "";
}

function updateSampleCounters() {
  const { total, used, sliced, isCustom, error } = effectiveCompareSampleCount();
  const vaePath = effectiveCompareVae();
  const nModels = ($("cmpRef").value ? 1 : 0) + state.cmpCandidates.length;
  const totalRuns = used * nModels;
  $("cmpSampleOrder").disabled = !sliced && !isCustom;
  $("cmpMaxSamples").max = total > 0 ? String(total) : "";
  $("cmpMaxSamplesHint").textContent = total > 0 ? `1–${total}` : "all";
  $("cmpMaxSamplesHint").title = total > 0 ? `Enter 1–${total}, or leave blank for all ${total} samples` : "Leave blank for all samples";
  $("sampleCountPill").textContent = `${used}/${total} active`;
  $("sampleInfoHint").textContent = state.sampleParseErr
    ? "invalid JSON"
    : `${isCustom ? `${used}/${total} custom` : (sliced ? `${used}/${total}` : total)} sample(s) · ${vaePath ? "VAE ok" : "no VAE"}`;
  const pills = [];
  pills.push(`<span class="pill ${error ? "err" : (isCustom ? "ok" : "cyan")}">${error ? "invalid selection" : (sliced || isCustom ? `${used} of ${total}` : total) + ` prompt${total === 1 ? "" : "s"}${isCustom ? " (custom)" : ""}`}</span>`);
  if (nModels >= 2 && !error) pills.push(`<span class="pill accent">${nModels} models → ${totalRuns} generations</span>`);
  if (vaePath) pills.push(`<span class="pill ok">VAE: ${esc(vaePath)}</span>`);
  else if (state.cmpModelHints && state.cmpModelHints.vae) pills.push(`<span class="pill ok">VAE (meta): ${esc(state.cmpModelHints.vae.path)}</span>`);
  else pills.push(`<span class="pill warn">no VAE selected</span>`);
  $("cmpWorkloadPills").innerHTML = pills.join("");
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
  const isMultiBucket = resArr.length > 1 || arArr.some((r) => r !== "1:1");
  if (isMultiBucket && resArr.length) {
    const arBit = arArr.length ? ` (${arArr.join(",")})` : "";
    bits.push(`${resArr.join(",")}${arBit}`);
  } else if (samp.width != null && samp.height != null) {
    bits.push(`${samp.width}×${samp.height}`);
  }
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
  }
  _cmpLastRefModel = $("cmpRef").value || "";
  saveRuntimeSelection();
  renderCompareModelControls();
  refreshCompareModelHints();
  updateCompareUI();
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

  const activeSet = activeSampleNameSet();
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
        if (!(state.cmpCustomSelected instanceof Set)) {
          const curActive = activeSampleNameSet();
          state.cmpCustomSelected = new Set(curActive ? [...curActive] : []);
        }
        if (chk.checked) state.cmpCustomSelected.add(sname);
        else state.cmpCustomSelected.delete(sname);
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
        const oldName = item.name;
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
          if (field === "name" && state.cmpCustomSelected instanceof Set && state.cmpCustomSelected.has(oldName)) {
            state.cmpCustomSelected.delete(oldName);
            state.cmpCustomSelected.add(raw);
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
      state.sampleSpec.samples.splice(idx, 1);
      syncRawFromSpecObj(true);
      renderSpecGui();
      updateCompareUI();
    });
  });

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
  const samp = $("spDefSampler").value.trim();
  if (samp) sp.sampler = samp; else delete sp.sampler;
  const neg = $("spDefNeg").value;
  if (neg) sp.negative = neg; else delete sp.negative;

  syncRawFromSpecObj(true);
  renderSpecGui();
  updateCompareUI();
}

function comparePayload() {
  const ref = $("cmpRef").value;
  const cands = [...state.cmpCandidates];
  const { sliced, limit, isCustom } = effectiveCompareSampleCount();
  const sampVal = $("cmpSamples").value;
  const inputPath = sampVal
    ? (isUserAsset(sampVal) ? "user/samples/" + stripUserPrefix(sampVal) : "samples/" + sampVal)
    : "";
  const p = {
    models: ref ? [ref, ...cands] : cands,
    input: inputPath,
    pixels: $("cmpPixels").value || "final",
    images: $("cmpImages").checked,
    images_steps: $("cmpImagesSteps").value || "auto",
    no_cache: $("cmpNoCache").checked,
    force: $("cmpForce").checked,
  };
  const clipP = $("cmpClipPath").value.trim();
  const clipT = $("cmpClipType").value.trim();
  const vaeP = $("cmpVaePath").value.trim();
  if (clipP) p.clip = clipP;
  if (clipT) p.clip_type = clipT;
  if (vaeP) p.vae = vaeP;
  if (isCustom && state.cmpCustomSelected instanceof Set) {
    const ordered = (state.sampleSpec?.samples || [])
      .map((s, idx) => s.name ?? `s${idx}`)
      .filter((n) => state.cmpCustomSelected.has(n));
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
    const v = $(elId).value.trim();
    if (v) p[key] = Number(v);
  }
  if (state.cmpSizeMode === "buckets") {
    const eff = effectiveCompareBuckets();
    if (eff.valid) {
      if (eff.resStr) p.resolution = eff.resStr;
      if (!(eff.ratios.length === 1 && eff.ratios[0] === "1:1")) {
        p.aspect_ratios = eff.ratios;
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

let cmpPreviewSeq = 0;
let cmpPreviewTimer = null;
function scheduleComparePreview() {
  clearTimeout(cmpPreviewTimer);
  cmpPreviewTimer = setTimeout(async () => {
    const seq = ++cmpPreviewSeq;
    try {
      const payload = comparePayload();
      if (state.sampleDirty && $("cmpSampleText").value) {
        payload.sample_text = $("cmpSampleText").value;
      }
      const res = await api.previewCompare(payload);
      if (seq === cmpPreviewSeq) {
        $("cmpCmdPreview").textContent = (res.argv || []).join(" ");
        if ($("cmpSampleOrder").value === "random" && Array.isArray(res.selected_samples)) {
          state.cmpRandomSelected = new Set(res.selected_samples);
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
  const ref = $("cmpRef").value;
  const cands = state.cmpCandidates;
  $("cmpCandCount").textContent = `${cands.length} selected`;
  $("cmpImagesSteps").disabled = !$("cmpImages").checked;
  renderDetectedLoaders();
  updateSampleActionButtons();
  updateSampleCounters();
  renderCompareRatioChips();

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
  if (!$("cmpSamples").value) { errs.push("Select a sample spec."); $("cmpSamples").classList.add("invalid"); }
  if (limitErr) { errs.push(limitErr); $("cmpMaxSamples").classList.add("invalid"); }
  if (state.sampleParseErr) errs.push(state.sampleParseErr);
  if (state.sampleSpec) {
    const samps = state.sampleSpec.samples || [];
    if (!samps.length) errs.push("Sample spec must contain at least one sample.");
    else if (samps.some((s) => !String(s.prompt || "").trim())) errs.push("Every sample needs a non-empty prompt.");
  }
  if (state.sampleDirty) warns.push("Sample spec has unsaved edits (Run will ask to Save or Run Temporary).");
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

  renderPreflight(
    $("cmpPreflight"),
    errs,
    warns,
    `Ready — 1 ref vs ${cands.length} candidate(s) × ${sliced ? `${used}/${total}` : used} sample(s)`
  );
  $("cmpRun").disabled = Boolean(state.running || state.refreshingModels) || errs.length > 0;
  scheduleComparePreview();
  return errs;
}

async function handleRunCompare() {
  if (state.running) return;
  if (updateCompareUI().length) return;
  let tempSampleText = null;
  if (state.sampleDirty) {
    const choice = await confirmUnsavedAction("Sample Spec", $("cmpSamples").value);
    if (choice === "cancel") return;
    if (choice === "save") {
      try {
        const res = await api.saveSample($("cmpSamples").value, $("cmpSampleText").value);
        state.sampleDirty = false;
        $("sampleDirtyHint").textContent = "saved";
        const specs = await api.listFiles("samples");
        fillGroupedAssetSelect($("cmpSamples"), specs, { preserveValue: false });
        $("cmpSamples").value = res.name;
        appendLog("compare", `saved sample spec ${res.name}`, "ok");
        updateCompareUI();
      } catch (err) {
        showErrorModal({ title: "Save sample spec failed", errors: [err.message] });
        return;
      }
    } else {
      tempSampleText = $("cmpSampleText").value;
    }
  }
  const payload = comparePayload();
  if (tempSampleText !== null) payload.sample_text = tempSampleText;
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
  $("cmpSamples").addEventListener("change", () => loadSampleSpec($("cmpSamples").value));
  $("reloadSample").addEventListener("click", () => loadSampleSpec($("cmpSamples").value));
  $("spAddSample").addEventListener("click", () => {
    if (!state.sampleSpec) state.sampleSpec = defaultSpecObj();
    if (!Array.isArray(state.sampleSpec.samples)) state.sampleSpec.samples = [];
    const n = state.sampleSpec.samples.length;
    state.sampleSpec.samples.push({ name: `s${n}`, prompt: "", seed: n });
    syncRawFromSpecObj(true);
    renderSpecGui();
    updateCompareUI();
  });
  for (const id of ["spDefSteps", "spDefW", "spDefH", "spDefCfg", "spDefSampler", "spDefNeg"]) {
    $(id).addEventListener("change", applySpecDefaultsFromGui);
  }
  $("cmpSampleText").addEventListener("input", () => {
    state.sampleDirty = true;
    $("sampleDirtyHint").textContent = "• unsaved";
    parseRawIntoSpecObj($("cmpSampleText").value);
    renderSpecGui();
    updateCompareUI();
  });
  $("saveSample").addEventListener("click", async () => {
    const btn = $("saveSample");
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      const res = await api.saveSample($("cmpSamples").value, $("cmpSampleText").value);
      state.sampleDirty = false;
      $("sampleDirtyHint").textContent = "saved";
      const specs = await api.listFiles("samples");
      fillGroupedAssetSelect($("cmpSamples"), specs, { preserveValue: false });
      $("cmpSamples").value = res.name;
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
    const suggested = stripUserPrefix($("cmpSamples").value || "eval-64.json");
    const name = window.prompt("Save sample spec under user/samples/ as (.json):", suggested);
    if (!name) return;
    const btn = $("saveAsSample");
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      const res = await api.saveSample(name.trim(), $("cmpSampleText").value);
      state.sampleDirty = false;
      $("sampleDirtyHint").textContent = "saved";
      const specs = await api.listFiles("samples");
      fillGroupedAssetSelect($("cmpSamples"), specs, { preserveValue: false });
      $("cmpSamples").value = res.name;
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
    const cur = $("cmpSamples").value;
    if (!isUserAsset(cur)) return;
    const next = window.prompt("Rename user sample spec to (.json):", stripUserPrefix(cur));
    if (!next || next.trim() === stripUserPrefix(cur)) return;
    const btn = $("renameSample");
    btn.disabled = true;
    try {
      const res = await api.renameUserFile("samples", cur, next.trim());
      const specs = await api.listFiles("samples");
      fillGroupedAssetSelect($("cmpSamples"), specs, { preserveValue: false });
      $("cmpSamples").value = res.name;
      appendLog("compare", `renamed ${res.old_name} -> ${res.name}`, "ok");
      await loadSampleSpec(res.name);
    } catch (err) {
      showErrorModal({ title: "Rename sample spec failed", errors: [err.message] });
    } finally {
      updateSampleActionButtons();
    }
  });
  $("deleteSample").addEventListener("click", async () => {
    const cur = $("cmpSamples").value;
    if (!isUserAsset(cur)) return;
    if (!window.confirm(`Delete user sample spec '${cur}'?`)) return;
    const btn = $("deleteSample");
    btn.disabled = true;
    try {
      await api.deleteUserFile("samples", cur);
      const specs = await api.listFiles("samples");
      fillGroupedAssetSelect($("cmpSamples"), specs, { preserveValue: false });
      const fallback = stripUserPrefix(cur);
      $("cmpSamples").value = specs.includes(fallback)
        ? fallback
        : (specs.includes("dit-natural-64.json") ? "dit-natural-64.json" : (specs[0] || ""));
      appendLog("compare", `deleted ${cur}`, "ok");
      await loadSampleSpec($("cmpSamples").value);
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
    const resArr = Array.isArray(samp.resolution) ? samp.resolution : [];
    const arArr = Array.isArray(samp.aspect_ratios) ? normalizeRatiosClient(samp.aspect_ratios) : ["1:1"];
    const isExplicitFixedRect = !resArr.length && samp.width != null && samp.height != null && samp.width !== samp.height;
    if (isExplicitFixedRect) {
      setCompareSizeMode("fixed");
      $("cmpWidth").value = String(samp.width);
      $("cmpHeight").value = String(samp.height);
      $("cmpResolution").value = "";
      state.cmpAspectRatios = ["1:1"];
    } else {
      setCompareSizeMode("buckets");
      $("cmpResolution").value = resArr.length ? resArr.join(", ") : (samp.width != null ? String(samp.width) : "");
      state.cmpAspectRatios = arArr;
      $("cmpWidth").value = "";
      $("cmpHeight").value = "";
    }
    if (samp.sampler) $("cmpSampler").value = String(samp.sampler);
    if (samp.scheduler) $("cmpScheduler").value = String(samp.scheduler);
    saveRuntimeSelection();
    updateCompareUI();
  });
  $("cmpClearSampling").addEventListener("click", () => {
    for (const id of ["cmpSteps", "cmpCfg", "cmpWidth", "cmpHeight", "cmpResolution", "cmpSampler", "cmpScheduler"]) {
      if ($(id)) $(id).value = "";
    }
    state.cmpAspectRatios = ["1:1"];
    setCompareSizeMode("buckets");
    saveRuntimeSelection();
    updateCompareUI();
  });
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
    "cmpClipPath", "cmpClipType", "cmpVaePath",
    "cmpSteps", "cmpWidth", "cmpHeight", "cmpResolution", "cmpCfg", "cmpSampler", "cmpScheduler",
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
