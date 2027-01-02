/**
 * Quantize Studio: Config GUI/Raw editor, Calibration Prompts preset manager
 * (with unsaved guard), model picker, pre-flight check, Validate & Run.
 */
import { api } from "../api.js";
import {
  $, appendLog, applyAssetSelects, bindPersistentDrawer, esc, fillGroupedAssetSelect,
  fillNamedFileSelect, fix, formatAssetMemoryMeta, hooks, isNil, isUserAsset,
  lookupModelAssets, normalizeRatiosClient, normalizeResolutionMultipleClient,
  parseResolutionInput, renderAssetMemoryBadge, renderPreflight, renderRatioChipsControl,
  renderTimeEstBox, state, stripUserPrefix,
} from "./state.js";
import {
  confirmOverwrite, confirmUnsavedAction, openHessianModal, showErrorModal,
} from "./modals.js";
import { handleCancel, resetQuantizeOutput, runQuantizeJob } from "./jobs.js";
import {
  initLayerTree, loadModelLayers, renderLayerTree, splitMatchPatterns,
  syncLayerPaneVisibility, validateRulePatterns,
} from "./layers.js";
import {
  computeConfigFallbacks, policyBlockLimit, policyCap, policyFitGroupSize,
  renderConfigFallbacks, renderShrinkageMenu, uniqueOrdered,
} from "./quantize_fallbacks.js";
import {
  countPromptLines, initPromptEvents, loadPromptPreset, renderPromptPresetSelect,
  resolveSelectedPromptName, updatePromptActionButtons,
} from "./quantize_prompts.js";

export {
  computeConfigFallbacks, countPromptLines, loadPromptPreset,
  renderPromptPresetSelect, resolveSelectedPromptName,
};

const SAMPLING_DRAWER_KEY = "dq_q_sampling_open";
const ADV_PTQ_DRAWER_KEY = "dq_q_adv_ptq_open";
const DEFAULT_CALIB_VIDEO_FRAMES = 39;
const NEW_EMPTY_CONFIG_YAML = `default: keep
scale: mse
algorithm: rtn
rules:
  - match: [""]
    policy: int8_tensorwise
`;

// ---------------------------------------------------------------------------
// Quantize Config Picker & Model Picker
// ---------------------------------------------------------------------------
export function renderConfigSelect({ preserveValue = true, selectName = null } = {}) {
  const sel = $("config");
  if (!sel) return;
  const want = selectName !== null ? selectName : (preserveValue ? sel.value : "");
  const filterEl = $("cfgFilter");
  const q = (filterEl ? filterEl.value : "").trim().toLowerCase();
  const all = state.configs || [];
  const filtered = q
    ? all.filter((name) => String(name).toLowerCase().includes(q))
    : all;
  fillGroupedAssetSelect(sel, filtered, { preserveValue: false });
  if (want && [...sel.options].some((o) => o.value === want)) {
    sel.value = want;
  } else if (want) {
    const o = document.createElement("option");
    o.value = want;
    o.textContent = stripUserPrefix(want);
    o.title = want;
    sel.insertBefore(o, sel.firstChild);
    sel.value = want;
  }
}

export function renderQuantizeModelList() {
  renderDstDirOptions();
  const q = ($("modelFilter").value || "").trim().toLowerCase();
  const quantizable = state.models.filter((m) => m.quantizable !== false);
  const list = q ? quantizable.filter((m) => m.name.toLowerCase().includes(q)) : quantizable;
  const box = $("qModelList");
  if (!list.length) {
    box.innerHTML = `<div class="empty-note">${quantizable.length ? "No models match filter." : "No .safetensors models found."}</div>`;
    return;
  }
  box.innerHTML = list.map((m) => {
    const sel = m.path === state.qSelectedModel;
    return `<div class="pick-item${sel ? " selected" : ""}" data-path="${esc(m.path)}" title="${esc(m.path)}">
      <span class="pick-name">${esc(m.name)}</span>
      <span class="pick-mark">${sel ? "●" : ""}</span>
    </div>`;
  }).join("");
  box.querySelectorAll(".pick-item").forEach((el) => {
    el.addEventListener("click", () => {
      state.qSelectedModel = el.dataset.path;
      state.qBestCached = null;
      state.qRuntimeAssetsDismissed = false;
      renderQuantizeModelList();
      loadModelLayers(state.qSelectedModel);
      syncQuantizeAssetMemory({ updateSelects: true });
      renderConfigBadges();
      updateQuantizeUI();
    });
  });
}

// ---------------------------------------------------------------------------
// Unified Quantize Config Editor (GUI <-> Raw YAML/JSON)
// ---------------------------------------------------------------------------
let loadConfigSeq = 0;
let inspectTimer = null;
let dumpTimer = null;
let dumpInFlight = null;

export async function openConfigInQuantize(
  yamlText,
  modelName = "",
  { draftLabel = "from metadata", selectModelPath = "" } = {}
) {
  if (!yamlText || !String(yamlText).trim()) return;
  if (state.cfgDirty && !window.confirm("Replace current unsaved config in Quantize Editor?")) return;
  ++loadConfigSeq;
  clearTimeout(inspectTimer);
  clearTimeout(dumpTimer);
  state.cfgDumpPending = false;
  state.qRuntimeAssetsDismissed = false;
  state.qBestCached = null;
  const rawStem = String(modelName || "imported")
    .split(/[\\/]/).pop()
    .replace(/\.(safetensors|gguf|ckpt|pt|pth|bin)$/i, "")
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "") || "imported";
  const existing = new Set(state.configs || []);
  let draftName = `user/${rawStem}.yaml`;
  for (let n = 2; existing.has(draftName); n++) {
    draftName = `user/${rawStem}-${n}.yaml`;
  }
  if (selectModelPath && state.models.some((m) => m.path === selectModelPath)) {
    state.qSelectedModel = selectModelPath;
    renderQuantizeModelList();
  }
  hooks.showView("quantize");
  hooks.showQuantizeRightTab("editor");
  renderConfigSelect({ selectName: draftName });
  const text = String(yamlText).endsWith("\n") ? String(yamlText) : String(yamlText) + "\n";
  $("configText").value = text;
  state.cfgDirty = true;
  $("cfgDirtyHint").textContent = `• unsaved (${draftLabel})`;
  await inspectConfigText(draftName, text, { syncGui: true });
  renderPromptPresetSelect();
  await loadPromptPreset(resolveSelectedPromptName());
  updateQuantizeUI();
}

export async function loadConfig(name) {
  if (!name) return;
  const seq = ++loadConfigSeq;
  clearTimeout(inspectTimer);
  clearTimeout(dumpTimer);
  state.cfgDumpPending = false;
  state.qRuntimeAssetsDismissed = false;
  state.qBestCached = null;
  try {
    const text = await api.getConfig(name);
    if (seq !== loadConfigSeq) return;
    $("configText").value = text;
    state.cfgDirty = false;
    $("cfgDirtyHint").textContent = "";
    await inspectConfigText(name, text, { syncGui: true });
    if (seq !== loadConfigSeq) return;
    renderPromptPresetSelect();
    await loadPromptPreset(resolveSelectedPromptName());
  } catch (err) {
    if (seq !== loadConfigSeq) return;
    $("configText").value = "";
    state.cfgInfo = { ok: false, parse_error: err.message };
    state.cfgObj = null;
    renderConfigBadges();
    renderConfigGui();
    updateQuantizeUI();
  }
}

function scheduleInspect() {
  clearTimeout(inspectTimer);
  inspectTimer = setTimeout(
    () => inspectConfigText($("config").value, $("configText").value, { syncGui: true }),
    180
  );
}

function formatResSummary(resVal, ratiosVal, multVal = 64) {
  const resList = parseResolutionInput(resVal) || [1024];
  const ratios = normalizeRatiosClient(ratiosVal);
  const mult = normalizeResolutionMultipleClient(multVal);
  const rStr = resList.join(",");
  if (ratios.length === 1 && ratios[0] === "1:1") return `${rStr}px`;
  const mTag = mult !== 64 ? `, ×${mult}` : "";
  return `${rStr}px (${ratios.join(", ")}${mTag})`;
}

function renderRatioChipsAndPreview(s) {
  renderRatioChipsControl($("cfgRatioChips"), $("cfgBucketPreview"), {
    ratios: s.effCal && s.effCal.aspect_ratios,
    resolution: s.effCal && s.effCal.resolution,
    multiple: s.effCal && s.effCal.resolution_multiple,
    multipleBox: $("cfgBucketMult"),
    promptCount: s.effPromptCount || 0,
    onChange: (next) => {
      if (!state.cfgObj) return;
      if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") state.cfgObj.calibration = {};
      if (next.length === 1 && next[0] === "1:1") delete state.cfgObj.calibration.aspect_ratios;
      else state.cfgObj.calibration.aspect_ratios = next;
      if (!Object.keys(state.cfgObj.calibration).length) delete state.cfgObj.calibration;
      commitCfgGuiChange({ rerenderGui: false });
      updatePromptCountDisplays();
      renderRatioChipsAndPreview(effectiveQuantizeState());
    },
    onMultipleChange: (nextMult) => {
      if (!state.cfgObj) return;
      if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") state.cfgObj.calibration = {};
      if (nextMult === 64) delete state.cfgObj.calibration.resolution_multiple;
      else state.cfgObj.calibration.resolution_multiple = nextMult;
      if (!Object.keys(state.cfgObj.calibration).length) delete state.cfgObj.calibration;
      commitCfgGuiChange({ rerenderGui: false });
      updatePromptCountDisplays();
      renderRatioChipsAndPreview(effectiveQuantizeState());
    },
  });
}

function updatePromptCountDisplays() {
  const s = effectiveQuantizeState();
  const pCount = (s.info && s.info.prompt_count) || (state.env && state.env.default_prompt_count);
  const maxP = s.effCal && s.effCal.max_prompts;
  const pbEl = $("cfgPerBlock");
  if (pbEl) {
    const defs = (state.schema && state.schema.calibration_defaults) || {};
    if (s.effCal && s.effCal.per_block === null) {
      pbEl.placeholder = pCount ? `all (${pCount})` : "all";
    } else {
      pbEl.placeholder = String(defs.per_block ?? 4);
    }
  }
  const ro = $("cfgPromptsReadout");
  if (ro) ro.textContent = resolveSelectedPromptName();
  const sumEl = $("cfgSamplingSummary");
  if (sumEl && s.effCal) {
    const pStr = pCount ? (maxP ? ` · ${pCount} prompts (max ${maxP})` : ` · ${pCount} prompts`) : "";
    const resStr = formatResSummary(s.effCal.resolution, s.effCal.aspect_ratios, s.effCal.resolution_multiple);
    const frStr = s.effCal.frames ? ` · ${s.effCal.frames}f` : "";
    const txt = `${s.effCal.steps} steps · ${resStr}${frStr} · cfg ${s.effCal.cfg}${pStr}`;
    sumEl.textContent = txt;
    sumEl.title = txt;
  }
}

export async function inspectConfigText(name, text, { syncGui = false } = {}) {
  try {
    state.cfgInfo = await api.inspectConfig({ name, text });
  } catch (err) {
    state.cfgInfo = { ok: false, parse_error: err.message };
  }
  if (syncGui) {
    state.cfgObj = state.cfgInfo && state.cfgInfo.ok && state.cfgInfo.raw
      ? JSON.parse(JSON.stringify(state.cfgInfo.raw))
      : null;
    const rawFrames = Number(state.cfgObj?.calibration?.frames);
    state.qMediaType = (Number.isFinite(rawFrames) && rawFrames >= 2) ? "video" : "image";
    renderConfigGui();
  } else {
    updatePromptCountDisplays();
  }
  renderConfigBadges();
  updateQuantizeUI();
}

function preserveLeadingYamlComments(prevText, nextText, fmt) {
  if (fmt !== "yaml" || !prevText) return nextText;
  const lines = String(prevText).split(/\r?\n/);
  const hdr = [];
  for (const line of lines) {
    if (/^\s*#/.test(line) || (hdr.length > 0 && /^\s*$/.test(line))) hdr.push(line);
    else break;
  }
  while (hdr.length && /^\s*$/.test(hdr[hdr.length - 1])) hdr.pop();
  return hdr.length ? `${hdr.join("\n")}\n${nextText}` : nextText;
}

export async function flushConfigDump() {
  clearTimeout(dumpTimer);
  while (state.cfgDumpPending || dumpInFlight) {
    if (dumpInFlight) {
      await dumpInFlight;
      if (!state.cfgDumpPending) return;
    }
    if (!state.cfgObj) {
      state.cfgDumpPending = false;
      return;
    }
    state.cfgDumpPending = false;
    const seq = loadConfigSeq;
    const name = $("config").value || "config.yaml";
    const fmt = name.toLowerCase().endsWith(".json") ? "json" : "yaml";
    const p = (async () => {
      try {
        const res = await api.dumpConfig(state.cfgObj, fmt, { inspect: true, name });
        if (seq !== loadConfigSeq) return;
        $("configText").value = preserveLeadingYamlComments($("configText").value, res.text, fmt);
        if (res.info) {
          state.cfgInfo = res.info;
          updatePromptCountDisplays();
          renderConfigBadges();
          updateQuantizeUI();
        } else {
          await inspectConfigText(name, res.text, { syncGui: false });
        }
      } catch (err) {
        appendLog("quantize", `config serialize error: ${err.message}`, "err");
      }
    })();
    dumpInFlight = p;
    try {
      await p;
    } finally {
      if (dumpInFlight === p) dumpInFlight = null;
    }
  }
}

function commitCfgGuiChange({ rerenderGui = false } = {}) {
  if (!state.cfgObj) return;
  state.cfgDirty = true;
  state.cfgDumpPending = true;
  $("cfgDirtyHint").textContent = "• unsaved";
  if (rerenderGui) renderConfigGui();
  else {
    renderConfigFallbacks(effectiveQuantizeState());
    renderLayerTree();
  }
  clearTimeout(dumpTimer);
  dumpTimer = setTimeout(() => { flushConfigDump(); }, 80);
}

export function showConfigEditorMode(mode) {
  state.qCfgMode = mode === "raw" ? "raw" : "gui";
  const apply = () => {
    $("cfgModeGui").classList.toggle("active-toggle", state.qCfgMode === "gui");
    $("cfgModeRaw").classList.toggle("active-toggle", state.qCfgMode === "raw");
    $("cfgModeGui").setAttribute("aria-checked", String(state.qCfgMode === "gui"));
    $("cfgModeRaw").setAttribute("aria-checked", String(state.qCfgMode === "raw"));
    $("qCfgGui").classList.toggle("hidden", state.qCfgMode !== "gui");
    $("qCfgRaw").classList.toggle("hidden", state.qCfgMode !== "raw");
    syncLayerPaneVisibility();
  };
  if (state.qCfgMode === "raw") {
    flushConfigDump().then(apply);
  } else {
    apply();
  }
}

function updateConfigActionButtons() {
  const cur = $("config").value || "";
  const isUser = isUserAsset(cur);
  const isSaved = (state.configs || []).includes(cur);
  const isSavedUser = isUser && isSaved;
  const saveBtn = $("saveCfg");
  if (saveBtn) {
    saveBtn.textContent = isSavedUser ? "Save" : "Save to user/";
    saveBtn.title = isSavedUser
      ? "Save changes to this user config"
      : (isUser
        ? `Save imported config to user/configs/${stripUserPrefix(cur)}`
        : "Copy-on-write: saves a copy under user/configs/ without modifying the built-in preset");
  }
  if ($("reloadCfg")) {
    $("reloadCfg").disabled = !isSaved;
    $("reloadCfg").title = isSaved ? "Reload config from disk" : "Not yet saved on disk";
  }
  if ($("renameCfg")) {
    $("renameCfg").disabled = !isSavedUser;
    $("renameCfg").title = isSavedUser ? "Rename this user config" : "Save to user/ first (built-in presets are read-only)";
  }
  if ($("deleteCfg")) {
    $("deleteCfg").disabled = !isSavedUser;
    $("deleteCfg").title = isSavedUser ? "Delete this user config" : "Built-in presets are read-only";
  }
}

export function renderConfigBadges() {
  const box = $("cfgBadges");
  const warnBox = $("cfgSchemaWarn");
  const info = state.cfgInfo;
  if (!info) { box.innerHTML = ""; warnBox.classList.add("hidden"); return; }
  $("cfgFormatPill").textContent = String(info.format || "yaml").toUpperCase();
  if (!info.ok) {
    box.innerHTML = `<span class="pill err">parse error</span>`;
    warnBox.classList.remove("hidden");
    warnBox.innerHTML = `<strong>Config syntax error:</strong> ${esc(info.parse_error)}`;
    return;
  }
  const sErrs = info.schema_errors || [];
  if (sErrs.length) {
    warnBox.classList.remove("hidden");
    warnBox.innerHTML = `<strong>Schema issue (${sErrs.length})</strong><ul>` +
      sErrs.map((e) => `<li>${esc(e)}</li>`).join("") + `</ul>`;
  } else {
    warnBox.classList.add("hidden");
  }
  const pills = [];
  for (const p of info.policies || []) pills.push(`<span class="pill accent">${esc(p)}</span>`);
  pills.push(`<span class="pill violet">algo: ${esc(info.algorithm)}</span>`);
  pills.push(`<span class="pill">scale: ${esc(info.scale)}</span>`);
  if (info.needs_hessian) {
    const mode = info.calibration_effective?.mode || "global";
    pills.push(`<span class="pill cyan">mode: ${esc(mode)}</span>`);
  }
  if (info.uses_awq) pills.push(`<span class="pill ok">AWQ-Lite</span>`);
  if (info.uses_input_scale) pills.push(`<span class="pill ok">input_scale</span>`);
  if (info.has_drop) pills.push(`<span class="pill warn">drop</span>`);
  if (info.has_clip) pills.push(`<span class="pill">clip: ${esc(info.clip.path)}</span>`);
  else if (state.qRuntimeAssets && state.qRuntimeAssets.clip) {
    pills.push(`<span class="pill ok" title="Remembered runtime override (--clip) — YAML unchanged">clip: ${esc(state.qRuntimeAssets.clip)}</span>`);
  } else if (info.needs_comfyui) pills.push(`<span class="pill warn">no calibration.clip</span>`);
  const fbs = Array.isArray(info.fallbacks) ? info.fallbacks : [];
  if (fbs.length) {
    const tip = fbs.map((f) => f.message || f.fallback || "").filter(Boolean).join("\n");
    pills.push(`<span class="pill warn" title="${esc(tip)}">⚠ ${fbs.length} fallback${fbs.length === 1 ? "" : "s"}</span>`);
  }
  box.innerHTML = pills.join("");
}

export function effectiveQuantizeState() {
  const raw = state.cfgObj || (state.cfgInfo && state.cfgInfo.raw) || {};
  const info = state.cfgInfo && state.cfgInfo.ok ? state.cfgInfo : null;
  const defaults = (state.schema && state.schema.calibration_defaults) || {};
  const calRaw = (raw.calibration && typeof raw.calibration === "object") ? raw.calibration : {};
  const effCal = {
    ...defaults,
    ...calRaw,
    ...(calRaw.global || {}),
    ...(calRaw.sequential || {}),
    ...(calRaw.ptq || {}),
    ...(calRaw.gptaq || {}),
    awq: { ...(defaults.awq || {}), ...(calRaw.awq || {}) },
  };

  const effAlgo = String(raw.algorithm || "rtn");
  const effScale = String(raw.scale || "amax");
  const rules = Array.isArray(raw.rules) ? raw.rules : [];
  const anyRuleCal = rules.some((r) => r && r.algorithm && r.algorithm !== "rtn");
  const usesAwq = rules.some((r) => r && r.options && r.options.awq);
  const usesInScale = rules.some((r) => r && r.options && r.options.input_scale !== undefined && r.options.input_scale !== false && r.options.input_scale !== null);
  const isPtq = effAlgo !== "rtn" || anyRuleCal;
  const isGptaq = effAlgo === "gptaq" || rules.some((r) => r && r.algorithm === "gptaq");
  const needsCal = isPtq || usesAwq || usesInScale;
  const effMode = String(effCal.mode || "global");
  const hasYamlClip = Boolean(calRaw.clip && calRaw.clip.path);
  const hasClip = hasYamlClip || Boolean(state.qRuntimeAssets && state.qRuntimeAssets.clip);
  let rawPromptCount = (info && info.prompt_count) || (state.env && state.env.default_prompt_count) || 0;
  if (state.promptDirty && $("promptText")) {
    rawPromptCount = countPromptLines($("promptText").value);
  }
  const maxP = Number(effCal.max_prompts);
  const effPromptCount = rawPromptCount > 0
    ? (Number.isFinite(maxP) && maxP > 0 ? Math.min(rawPromptCount, maxP) : rawPromptCount)
    : 0;

  return { raw, info, effCal, effAlgo, effScale, isPtq, isGptaq, usesAwq, usesInScale, needsCal, effMode, hasClip, effPromptCount };
}

export function syncQuantizeAssetMemory({ updateSelects = false } = {}) {
  const badge = $("cfgAssetMemBadge");
  const applyBtn = $("cfgAssetMemApply");
  const raw = state.cfgObj || (state.cfgInfo && state.cfgInfo.raw) || {};
  const cal = (raw.calibration && typeof raw.calibration === "object") ? raw.calibration : {};
  const yamlClip = String((cal.clip && cal.clip.path) || "").trim();
  const yamlClipType = String((cal.clip && cal.clip.type) || "").trim();
  const yamlVae = String((cal.vae && cal.vae.path) || "").trim();
  const schema = state.schema || {};
  const mem = state.qSelectedModel ? lookupModelAssets(state.qSelectedModel) : null;

  if (!yamlClip) {
    if (!state.qRuntimeAssetsDismissed && mem && (mem.clip || mem.vae)) {
      state.qRuntimeAssets = mem;
      if (updateSelects) {
        fillNamedFileSelect($("cfgClipPath"), state.clips, mem.clip || "", "(none)");
        fillNamedFileSelect($("cfgClipType"), (schema.clip_types || []), mem.clip_type || "", "(auto / default)");
        fillNamedFileSelect($("cfgVaePath"), state.vaes, mem.vae || "", "(none)");
      }
      renderAssetMemoryBadge(badge, mem, {
        note: "Passed via --clip/--vae without modifying this config preset.",
      });
      if (applyBtn) applyBtn.classList.add("hidden");
    } else {
      state.qRuntimeAssets = null;
      if (updateSelects) {
        fillNamedFileSelect($("cfgClipPath"), state.clips, "", "(none)");
        fillNamedFileSelect($("cfgClipType"), (schema.clip_types || []), "", "(auto / default)");
        fillNamedFileSelect($("cfgVaePath"), state.vaes, yamlVae, "(none)");
      }
      renderAssetMemoryBadge(badge, null);
      if (applyBtn) {
        const canApply = Boolean(state.qRuntimeAssetsDismissed && mem && (mem.clip || mem.vae));
        applyBtn.classList.toggle("hidden", !canApply);
      }
    }
    return;
  }

  state.qRuntimeAssets = null;
  renderAssetMemoryBadge(badge, null);
  const differs = Boolean(
    mem && (
      (mem.clip && mem.clip !== yamlClip)
      || (mem.clip && mem.clip === yamlClip && mem.clip_type && mem.clip_type !== yamlClipType)
      || (mem.vae && mem.vae !== yamlVae)
    )
  );
  if (applyBtn) {
    applyBtn.classList.toggle("hidden", !differs);
    if (differs) {
      const { summary, via } = formatAssetMemoryMeta(mem);
      applyBtn.title = `Apply remembered assets for selected model${via}:\n${summary}`;
    }
  }
}

function renderAdvPtqSummary(s) {
  const el = $("cfgAdvPtqSummary");
  if (!el || !s || !s.effCal) return;
  const c = s.effCal;
  const parts = [];
  if (s.effMode === "global") {
    const hd = String(c.hessian_dtype || "fp32");
    if (hd !== "fp32") parts.push(hd === "fp16" ? "corr16" : hd);
    if (c.groups != null && c.groups !== "") parts.push(`groups=${c.groups}`);
    if (c.hessian_dir) parts.push("custom dir");
  }
  if (c.compute_dtype && c.compute_dtype !== "auto") parts.push(`compute=${c.compute_dtype}`);
  if (s.isPtq) {
    if (c.damp != null && Number(c.damp) !== 0.01) parts.push(`damp=${c.damp}`);
    if (c.refit_channel && c.refit_channel !== "false") {
      parts.push(`refit=${c.refit_channel === true ? "ls" : c.refit_channel}`);
    }
    const rules = Array.isArray(s.raw && s.raw.rules) ? s.raw.rules : [];
    const hasBlockAlgo = s.effAlgo === "gptq" || s.effAlgo === "gptaq"
      || rules.some((r) => r && (r.algorithm === "gptq" || r.algorithm === "gptaq"));
    if (hasBlockAlgo && ((c.block != null && Number(c.block) !== 128) || c.carry === false)) {
      parts.push(`block=${c.block ?? 128}${c.carry === false ? ", no-carry" : ""}`);
    }
  }
  if (s.isGptaq) parts.push(`gptaq α=${c.alpha ?? 0.25}${c.trust === false ? ", no-trust" : ""}`);
  if (s.usesAwq) parts.push("awq");
  const txt = parts.length ? parts.join(" · ") : "defaults";
  el.textContent = txt;
  el.title = txt;
}

function syncQuantizeMediaTypeUI() {
  const isVideo = state.qMediaType === "video";
  const imgBtn = $("qMediaImage");
  const vidBtn = $("qMediaVideo");
  if (imgBtn) {
    imgBtn.classList.toggle("active-toggle", !isVideo);
    imgBtn.setAttribute("aria-checked", String(!isVideo));
  }
  if (vidBtn) {
    vidBtn.classList.toggle("active-toggle", isVideo);
    vidBtn.classList.toggle("video-active", isVideo);
    vidBtn.setAttribute("aria-checked", String(isVideo));
  }
  $("qMediaTypeRow")?.classList.toggle("is-video", isVideo);
  $("cfgFramesWrap")?.classList.toggle("hidden", !isVideo);
  const row = $("cfgSamplingMetaRow");
  if (row) {
    row.classList.toggle("grid4", isVideo);
    row.classList.toggle("grid3", !isVideo);
  }
}

export function setQuantizeMediaType(type, { commit = true } = {}) {
  state.qMediaType = type === "video" ? "video" : "image";
  syncQuantizeMediaTypeUI();
  if (!commit || !state.cfgObj) {
    renderCalPresetBar(effectiveQuantizeState());
    return;
  }
  const s = effectiveQuantizeState();
  if (state.qMediaType === "video") {
    if (s.needsCal) {
      if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") {
        state.cfgObj.calibration = {};
      }
      const curFr = Number(state.cfgObj.calibration.frames);
      if (!Number.isFinite(curFr) || curFr < 2) {
        state.cfgObj.calibration.frames = DEFAULT_CALIB_VIDEO_FRAMES;
        if ($("cfgFrames")) $("cfgFrames").value = String(DEFAULT_CALIB_VIDEO_FRAMES);
      }
      const nextS = effectiveQuantizeState();
      updatePromptCountDisplays();
      renderCalPresetBar(nextS);
      commitCfgGuiChange({ rerenderGui: false });
    }
  } else if (state.cfgObj.calibration && "frames" in state.cfgObj.calibration) {
    delete state.cfgObj.calibration.frames;
    if (!Object.keys(state.cfgObj.calibration).length) delete state.cfgObj.calibration;
    if ($("cfgFrames")) $("cfgFrames").value = "";
    const nextS = effectiveQuantizeState();
    updatePromptCountDisplays();
    renderCalPresetBar(nextS);
    commitCfgGuiChange({ rerenderGui: false });
  } else {
    renderCalPresetBar(s);
  }
}

function renderCalPresetBar(s) {
  const bar = $("cfgCalPresetBar");
  if (!bar) return;
  const show = Boolean(s && s.needsCal && s.isPtq && !s.isGptaq);
  bar.classList.toggle("hidden", !show);
  if (!show) return;

  const c = s.effCal || {};
  const isGlobal = s.effMode === "global";
  const isVideo = state.qMediaType === "video";
  const hb = c.hessian_block != null ? String(c.hessian_block) : "";
  const sh = String(c.hessian_shrinkage ?? "").trim().toLowerCase();
  const shZero = sh === "" || sh === "0" || sh === "0.0" || sh === "false";
  const maxP = Number(c.max_prompts || 0);
  const steps = Number(c.steps || 8);
  const frames = Number(c.frames || 0);

  const matchMap = {
    ultrafast: isGlobal && hb === "diag" && maxP === 4 && steps === 4 && (!isVideo || frames === DEFAULT_CALIB_VIDEO_FRAMES),
    fast: isGlobal && hb === "256" && sh === "auto" && maxP === 8 && steps === 8 && (!isVideo || frames === DEFAULT_CALIB_VIDEO_FRAMES),
    release: isGlobal && !hb && shZero && !maxP && steps === 8,
  };
  const titles = {
    ultrafast: isVideo
      ? `Ultra-Fast (1D diag · 4 prompts × 4 steps · ${DEFAULT_CALIB_VIDEO_FRAMES}f · 0 SYRK · <3 MiB)`
      : "Ultra-Fast (1D diag · 4 prompts × 4 steps · 0 SYRK · <3 MiB)",
    fast: isVideo
      ? `Fast Sweet Spot (Block-256 · corr16 · 8 prompts × 8 steps · ${DEFAULT_CALIB_VIDEO_FRAMES}f · OAS shrinkage auto)`
      : "Fast Sweet Spot (Block-256 · corr16 · 8 prompts × 8 steps · OAS shrinkage auto)",
    release: isVideo
      ? "Release Full (Full K×K · corr16 · all prompts × 8 steps · keeps your Frames value)"
      : "Release Full (Full K×K · corr16 · all prompts × 8 steps · shrinkage 0.0)",
  };
  bar.querySelectorAll("[data-cal-preset]").forEach((btn) => {
    const k = btn.dataset.calPreset;
    btn.classList.toggle("active-toggle", Boolean(matchMap[k]));
    if (titles[k]) btn.title = titles[k];
  });

  const cachedBtn = $("cfgCalPresetCached");
  if (cachedBtn) {
    const best = state.qBestCached;
    const lbl = best && best.apply_settings && best.apply_settings.label;
    if (lbl) {
      cachedBtn.textContent = `✦ Cached (${lbl})`;
      cachedBtn.title = `Reuse ${best.file} (${best.layers}L) with 0s calibration`;
      cachedBtn.classList.remove("hidden");
      const isHit = ["exact", "cumulative", "merged", "projected"].includes(state.qHessianStatus);
      cachedBtn.classList.toggle("active-toggle", isHit);
    } else {
      cachedBtn.classList.add("hidden");
      cachedBtn.classList.remove("active-toggle");
    }
  }
}

function applyCalPreset(presetKey) {
  if (!state.cfgObj) return;
  if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") {
    state.cfgObj.calibration = {};
  }
  const cal = state.cfgObj.calibration;
  const isVideo = state.qMediaType === "video";
  delete cal.mode; // default global
  delete cal.sequential;
  if (!cal.global || typeof cal.global !== "object") cal.global = {};
  if (!cal.ptq || typeof cal.ptq !== "object") cal.ptq = {};

  if (presetKey === "ultrafast") {
    cal.global.hessian_block = "diag";
    delete cal.global.hessian_dtype;
    delete cal.ptq.hessian_shrinkage;
    cal.max_prompts = 4;
    cal.steps = 4;
    if (isVideo) cal.frames = DEFAULT_CALIB_VIDEO_FRAMES;
    else delete cal.frames;
  } else if (presetKey === "fast") {
    cal.global.hessian_block = 256;
    cal.global.hessian_dtype = "corr16";
    cal.ptq.hessian_shrinkage = "auto";
    cal.max_prompts = 8;
    cal.steps = 8;
    if (isVideo) cal.frames = DEFAULT_CALIB_VIDEO_FRAMES;
    else delete cal.frames;
  } else if (presetKey === "release") {
    delete cal.global.hessian_block;
    cal.global.hessian_dtype = "corr16";
    delete cal.ptq.hessian_shrinkage;
    delete cal.max_prompts;
    cal.steps = 8;
    if (isVideo) {
      // Preserve user's custom frames for Release (Full); only initialize if empty.
      const curFr = Number(cal.frames);
      if (!Number.isFinite(curFr) || curFr < 2) cal.frames = DEFAULT_CALIB_VIDEO_FRAMES;
    } else {
      delete cal.frames;
    }
  }
  if (!Object.keys(cal.global).length) delete cal.global;
  if (!Object.keys(cal.ptq).length) delete cal.ptq;
  commitCfgGuiChange({ rerenderGui: true });
}

async function applyCachedSettings(settings) {
  if (!settings || !state.cfgObj) return;
  const defs = (state.schema && state.schema.calibration_defaults) || {};
  if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") {
    state.cfgObj.calibration = {};
  }
  const cal = state.cfgObj.calibration;
  delete cal.mode;
  delete cal.sequential;
  if (!cal.global || typeof cal.global !== "object") cal.global = {};
  if (!cal.ptq || typeof cal.ptq !== "object") cal.ptq = {};

  if (settings.hessian_block != null && settings.hessian_block !== "") {
    cal.global.hessian_block = settings.hessian_block;
  } else {
    delete cal.global.hessian_block;
  }
  const dt = settings.hessian_dtype || "fp32";
  if (dt === (defs.hessian_dtype || "fp32")) delete cal.global.hessian_dtype;
  else cal.global.hessian_dtype = dt;

  // Use OAS auto shrinkage for small block-diagonal bundles, off for Full / diag.
  const hb = settings.hessian_block;
  const np = Number(settings.max_prompts || 0);
  if (typeof hb === "number" && np > 0 && np <= 16) {
    cal.ptq.hessian_shrinkage = "auto";
  } else {
    delete cal.ptq.hessian_shrinkage;
  }

  const setCalOrDel = (k, val, defVal) => {
    if (val === undefined || val === null || val === "" || val === defVal) delete cal[k];
    else cal[k] = val;
  };
  setCalOrDel("steps", settings.steps, defs.steps ?? 8);
  if (settings.resolution != null) {
    const resVal = Array.isArray(settings.resolution) && settings.resolution.length === 1
      ? settings.resolution[0]
      : settings.resolution;
    setCalOrDel("resolution", resVal, defs.resolution ?? 1024);
  }
  const ratios = normalizeRatiosClient(settings.aspect_ratios);
  if (ratios.length === 1 && ratios[0] === "1:1") delete cal.aspect_ratios;
  else cal.aspect_ratios = ratios;
  const rm = normalizeResolutionMultipleClient(settings.resolution_multiple);
  if (rm === 64) delete cal.resolution_multiple;
  else cal.resolution_multiple = rm;
  setCalOrDel("frames", settings.frames, null);
  state.qMediaType = (settings.frames != null && Number(settings.frames) >= 2) ? "video" : "image";
  setCalOrDel("cfg", settings.cfg, defs.cfg ?? 5.0);
  setCalOrDel("seed", settings.seed, defs.seed ?? 39);
  setCalOrDel("sampler", settings.sampler, defs.sampler || "euler");
  setCalOrDel("scheduler", settings.scheduler, defs.scheduler || "simple");
  setCalOrDel("compute_dtype", settings.compute_dtype, defs.compute_dtype || "auto");
  if (settings.negative !== undefined && settings.negative !== null) {
    const defNeg = String(defs.negative ?? "");
    const nextNeg = String(settings.negative);
    if (nextNeg === defNeg) delete cal.negative;
    else cal.negative = nextNeg;
  }
  if (np > 0) cal.max_prompts = np;
  else delete cal.max_prompts;

  let promptPresetChanged = null;
  if (settings.prompts) {
    // Defensively strip any display slice suffix (`file.txt[:8]`) before matching presets.
    const pName = String(settings.prompts).trim().replace(/\[:\d+\]$/, "");
    if (pName === "default-64.txt") {
      delete cal.prompts;
      promptPresetChanged = "default-64.txt";
    } else {
      let found = (state.prompts || []).find((p) => p.name === pName || p.path === pName);
      if (!found) {
        try {
          state.prompts = await api.listFiles("prompts");
          found = (state.prompts || []).find((p) => p.name === pName || p.path === pName);
        } catch { /* ignore prompt list refresh failure */ }
      }
      cal.prompts = found ? found.path : pName;
      promptPresetChanged = found ? found.name : pName;
    }
  }

  // Apply bundle CLIP if YAML already specifies a different CLIP (or no runtime asset matches).
  if (settings.clip && settings.clip.path) {
    const curClip = (cal.clip && cal.clip.path) || (state.qRuntimeAssets && state.qRuntimeAssets.clip) || "";
    const curType = (cal.clip && cal.clip.type) || (state.qRuntimeAssets && state.qRuntimeAssets.clip_type) || "";
    if (curClip !== settings.clip.path || (settings.clip.type && curType !== settings.clip.type)) {
      state.qRuntimeAssets = null;
      cal.clip = { path: settings.clip.path };
      if (settings.clip.type) cal.clip.type = settings.clip.type;
    }
  }

  if (!Object.keys(cal.global).length) delete cal.global;
  if (!Object.keys(cal.ptq).length) delete cal.ptq;

  commitCfgGuiChange({ rerenderGui: true });
  if (promptPresetChanged) {
    renderPromptPresetSelect();
    await loadPromptPreset(promptPresetChanged);
  }
  await flushConfigDump();
  scheduleHessianHitCheck({ immediate: true });
}

function renderRuleCards(raw, s) {
  const rulesBox = $("qCfgRules");
  const schema = state.schema || {};
  const cat = schema.catalog || {};
  const specialPolicies = schema.special_policies || ["keep", "drop", "error"];
  const policies = [...specialPolicies, ...(cat.policies || [])];
  const scales = cat.scales || ["amax", "mse", "percentile", "none"];
  const algos = cat.algorithms || ["rtn", "gptq", "ldlq", "gptaq"];
  const fmtOpts = schema.format_options || {};
  const hasComfy = Boolean(state.env && state.env.comfyui);
  const rules = Array.isArray(raw.rules) ? raw.rules : [];

  $("cfgRuleCount").textContent = `${rules.length} rule${rules.length === 1 ? "" : "s"}`;
  if (!rules.length) {
    rulesBox.innerHTML = `<div class="muted">No rules — click <strong>+ Add Rule</strong> to select layers.</div>`;
    return rules;
  }

  rulesBox.innerHTML = rules.map((r, idx) => {
    const matchStr = Array.isArray(r.match)
      ? r.match.map((m) => (m === "" ? '""' : m)).join(", ")
      : "";
    const pol = String(r.policy || "keep");
    const unknownPol = !policies.includes(pol);
    const polOpts = (unknownPol ? [pol, ...policies] : policies)
      .map((p) => `<option value="${esc(p)}"${p === pol ? " selected" : ""}>${esc(p)}${p === pol && unknownPol ? " (unknown!)" : ""}</option>`)
      .join("");
    const cap = policyCap(pol);
    const allowedScales = cap && Array.isArray(cap.scales) ? cap.scales : null;
    const isSpecial = specialPolicies.includes(pol);
    const effRuleScale = r.scale || s.effScale;
    const scaleInvalid = !isSpecial && Boolean(allowedScales) && !allowedScales.includes(effRuleScale);
    const inheritBad = !isSpecial && Boolean(allowedScales) && !allowedScales.includes(s.effScale);
    const scOpts = `<option value="">scale (${esc(s.effScale)}${inheritBad ? " · unsupported!" : ""})</option>` +
      scales.map((sc) => {
        const unsupported = Boolean(allowedScales) && !allowedScales.includes(sc);
        const selected = r.scale === sc;
        const dis = unsupported && !selected ? " disabled" : "";
        const suffix = unsupported ? " (unsupported)" : "";
        return `<option value="${esc(sc)}"${selected ? " selected" : ""}${dis}>${esc(sc)}${suffix}</option>`;
      }).join("");
    const alOpts = `<option value="">algo (${esc(s.effAlgo)})</option>` +
      algos.map((al) => `<option value="${esc(al)}"${r.algorithm === al ? " selected" : ""}${!hasComfy && al !== "rtn" ? " disabled" : ""}>${esc(al)}</option>`).join("");

    const specs = fmtOpts[pol] || [];
    const optsObj = (r.options && typeof r.options === "object") ? r.options : {};
    let optsHtml = "";
    if (specs.length) {
      const convrotOff = pol === "int8_tensorwise" && optsObj.convrot === false;
      const sweepOff = pol === "nvfp4" && optsObj.scale_sweep === false;
      optsHtml = `<div class="rule-opts"><span class="hint">options:</span>` + specs.map((sp) => {
        const cur = optsObj[sp.key];
        if (sp.type === "bool") {
          const isIgnored46 = sweepOff && sp.key === "four_over_six";
          const checked = isIgnored46 ? false : (cur !== undefined ? Boolean(cur) : Boolean(sp.default));
          const disAttr = isIgnored46 ? " disabled" : "";
          const clsAttr = isIgnored46 ? ` class="opt-disabled" title="Requires scale_sweep=true (falls back to 448)"` : "";
          const fbTag = isIgnored46 ? ` <span class="opt-fb">fallback: off (448)</span>` : "";
          return `<label${clsAttr}><input type="checkbox" data-ropt="${esc(sp.key)}" data-rtype="bool"${checked ? " checked" : ""}${disAttr}> ${esc(sp.key)}${fbTag}</label>`;
        }
        if (sp.type === "input_scale") {
          const selVal = (cur === true || cur === "max") ? "true" : (cur === false || cur === undefined || cur === null ? "false" : String(cur));
          const presets = [["false", "off (dynamic)"], ["true", "auto (1.0×)"], ["1.1", "1.1×"], ["1.25", "1.25×"], ["1.5", "1.5×"]];
          if (!presets.some(([v]) => v === selVal)) presets.push([selVal, `${selVal}×`]);
          return `<label>${esc(sp.key)} <select data-ropt="${esc(sp.key)}" data-rtype="input_scale">` +
            presets.map(([v, lbl]) => `<option value="${esc(v)}"${v === selVal ? " selected" : ""}>${esc(lbl)}</option>`).join("") +
            `</select></label>`;
        }
        if (sp.type === "enum") {
          const choices = Array.isArray(sp.choices) ? sp.choices.map(String) : [];
          const defStr = String(sp.default ?? choices[0] ?? "");
          const selVal = (cur !== undefined && cur !== null && cur !== "") ? String(cur) : defStr;
          const optsList = choices.includes(selVal) ? choices : [selVal, ...choices];
          return `<label>${esc(sp.key)} <select data-ropt="${esc(sp.key)}" data-rtype="enum">` +
            optsList.map((v) => `<option value="${esc(v)}"${v === selVal ? " selected" : ""}>${esc(v)}</option>`).join("") +
            `</select></label>`;
        }
        const isIgnoredGs = convrotOff && sp.key === "convrot_groupsize";
        const disAttr = isIgnoredGs ? " disabled" : "";
        const clsAttr = isIgnoredGs ? ` class="opt-disabled" title="Ignored when convrot is false"` : "";
        const fbTag = isIgnoredGs ? ` <span class="opt-fb">fallback: off</span>` : "";
        return `<label${clsAttr}>${esc(sp.key)} <input type="number" min="1" data-ropt="${esc(sp.key)}" data-rtype="int" value="${cur ?? ""}" placeholder="${esc(sp.default)}"${disAttr}>${fbTag}</label>`;
      }).join("") + `</div>`;
    }

    return `<div class="rule-card" data-ridx="${idx}">
      <div class="rule-row">
        <input data-rf="match" value="${esc(matchStr)}" placeholder='e.g. "", blocks.0, /.*mlp.*[0-9]/' spellcheck="false" title='Comma-separated substrings or inline /regex/ patterns; use "" for catch-all'>
        <select data-rf="policy" class="${unknownPol ? "invalid" : ""}">${polOpts}</select>
        <select data-rf="scale" class="${scaleInvalid ? "invalid" : ""}"${isSpecial ? " disabled" : ""}${scaleInvalid ? ` title="${esc(pol)} only supports: ${esc(allowedScales.join(", "))}"` : ""}>${scOpts}</select>
        <select data-rf="algorithm"${isSpecial ? " disabled" : ""}>${alOpts}</select>
        <div class="flex-row row-tight">
          <button class="xs" data-rmove="-1" type="button" title="Move up"${idx === 0 ? " disabled" : ""}>↑</button>
          <button class="xs" data-rmove="1" type="button" title="Move down"${idx === rules.length - 1 ? " disabled" : ""}>↓</button>
          <button class="xs danger" data-rdel="${idx}" type="button" title="Delete rule">×</button>
        </div>
      </div>
      ${optsHtml}
    </div>`;
  }).join("");

  rulesBox.querySelectorAll(".rule-card").forEach((card) => {
    const idx = Number(card.dataset.ridx);
    const getRule = () => state.cfgObj.rules[idx];
    card.querySelector('[data-rf="match"]').addEventListener("change", (e) => {
      getRule().match = splitMatchPatterns(e.target.value);
      commitCfgGuiChange();
    });
    card.querySelector('[data-rf="policy"]').addEventListener("change", (e) => {
      const r = getRule();
      r.policy = e.target.value;
      delete r.options;
      if (specialPolicies.includes(r.policy)) {
        delete r.scale;
        delete r.algorithm;
      }
      commitCfgGuiChange({ rerenderGui: true });
    });
    card.querySelector('[data-rf="scale"]').addEventListener("change", (e) => {
      const r = getRule();
      if (e.target.value) r.scale = e.target.value; else delete r.scale;
      commitCfgGuiChange({ rerenderGui: true });
    });
    card.querySelector('[data-rf="algorithm"]').addEventListener("change", (e) => {
      const r = getRule();
      if (e.target.value) r.algorithm = e.target.value; else delete r.algorithm;
      commitCfgGuiChange({ rerenderGui: true });
    });
    card.querySelectorAll("[data-ropt]").forEach((el) => {
      el.addEventListener("change", () => {
        const r = getRule();
        const key = el.dataset.ropt;
        const rtype = el.dataset.rtype;
        const specs = fmtOpts[r.policy] || [];
        const sp = specs.find((x) => x.key === key);
        if (!r.options || typeof r.options !== "object") r.options = {};
        if (rtype === "bool") {
          if (sp && el.checked === Boolean(sp.default)) delete r.options[key];
          else r.options[key] = el.checked;
          if (r.policy === "nvfp4" && key === "scale_sweep" && !el.checked && r.options.four_over_six === true) {
            delete r.options.four_over_six;
          }
        } else if (rtype === "input_scale") {
          if (el.value === "false") delete r.options[key];
          else if (el.value === "true" || el.value === "max") r.options[key] = true;
          else {
            const parsed = parseFloat(el.value);
            if (Number.isFinite(parsed) && parsed > 0) r.options[key] = parsed;
            else delete r.options[key];
          }
        } else if (rtype === "enum") {
          const v = el.value.trim();
          if (!v || (sp && v === String(sp.default))) delete r.options[key];
          else r.options[key] = v;
        } else {
          const v = el.value.trim();
          if (!v || (sp && parseInt(v, 10) === Number(sp.default))) delete r.options[key];
          else r.options[key] = parseInt(v, 10);
        }
        if (!Object.keys(r.options).length) delete r.options;
        commitCfgGuiChange({
          rerenderGui: ["awq", "input_scale", "convrot", "per_channel", "scale_sweep", "group_size"].includes(key),
        });
      });
    });
    card.querySelectorAll("[data-rmove]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const delta = Number(btn.dataset.rmove);
        const target = idx + delta;
        if (target < 0 || target >= state.cfgObj.rules.length) return;
        const tmp = state.cfgObj.rules[idx];
        state.cfgObj.rules[idx] = state.cfgObj.rules[target];
        state.cfgObj.rules[target] = tmp;
        commitCfgGuiChange({ rerenderGui: true });
      });
    });
    card.querySelector("[data-rdel]").addEventListener("click", () => {
      state.cfgObj.rules.splice(idx, 1);
      commitCfgGuiChange({ rerenderGui: true });
    });
  });
  return rules;
}

function renderCalibrationGui(raw, s, rules) {
  const schema = state.schema || {};
  $("qCfgCalibCard").classList.toggle("hidden", !s.needsCal);
  // Always sync calibration DOM controls (even while hidden for RTN presets) so
  // stale CLIP/VAE/sampling values from a previously loaded preset cannot linger.
  const cal = (raw.calibration && typeof raw.calibration === "object") ? raw.calibration : {};

  fillNamedFileSelect($("cfgClipPath"), state.clips, cal.clip && cal.clip.path ? cal.clip.path : "", "(none)");
  fillNamedFileSelect($("cfgClipType"), (schema.clip_types || []), (cal.clip && cal.clip.type) || "", "(auto / default)");
  fillNamedFileSelect($("cfgVaePath"), state.vaes, cal.vae && cal.vae.path ? cal.vae.path : "", "(none)");
  syncQuantizeAssetMemory({ updateSelects: true });

  $("cfgCalMode").value = s.effMode;
  $("cfgComputeDtype").value = s.effCal.compute_dtype || "auto";
  $("cfgHessianDir").value = s.effCal.hessian_dir || "";
  const rawHDtype = s.effCal.hessian_dtype || "fp32";
  $("cfgHessianDtype").value = rawHDtype === "fp16" ? "corr16" : rawHDtype;
  const hbEl = $("cfgHessianBlock");
  if (hbEl) {
    const hbVal = s.effCal.hessian_block != null ? String(s.effCal.hessian_block) : "";
    if (hbVal && !Array.from(hbEl.options).some((o) => o.value === hbVal)) {
      const opt = document.createElement("option");
      opt.value = hbVal;
      opt.textContent = hbVal;
      hbEl.appendChild(opt);
    }
    hbEl.value = hbVal;
  }
  $("cfgGroups").value = s.effCal.groups ?? "";
  $("cfgPerBlock").value = s.effCal.per_block ?? "";
  $("cfgActorder").value = s.effCal.actorder === "group" ? "group" : String(Boolean(s.effCal.actorder));
  $("cfgDamp").value = s.effCal.damp ?? "";
  if ($("cfgShrinkage")) {
    const rawSh = s.effCal.hessian_shrinkage;
    if (rawSh === "auto") $("cfgShrinkage").value = "auto";
    else {
      const shVal = Number(rawSh || 0);
      $("cfgShrinkage").value = shVal > 0 ? String(shVal) : "";
    }
  }
  $("cfgRefit").value = s.effCal.refit_channel === true ? "ls" : String(s.effCal.refit_channel || "false");
  $("cfgBlock").value = s.effCal.block ?? "";
  $("cfgCarry").checked = Boolean(s.effCal.carry ?? true);
  $("cfgAlpha").value = s.effCal.alpha ?? "";
  $("cfgTrust").checked = Boolean(s.effCal.trust ?? true);
  $("cfgAwqStep").value = (s.effCal.awq && s.effCal.awq.alpha_step) ?? "";
  $("cfgAwqTokens").value = (s.effCal.awq && s.effCal.awq.tokens_per_step) ?? "";
  $("cfgAwqCalls").value = (s.effCal.awq && s.effCal.awq.max_calls) ?? "";

  $("cfgSteps").value = s.effCal.steps ?? "";
  const resRaw = s.effCal.resolution;
  $("cfgRes").value = Array.isArray(resRaw) ? resRaw.join(", ") : (resRaw ?? "");
  $("cfgCfg").value = s.effCal.cfg ?? "";
  $("cfgSampler").value = s.effCal.sampler || "";
  $("cfgScheduler").value = s.effCal.scheduler || "";
  if ($("cfgFrames")) $("cfgFrames").value = s.effCal.frames ?? "";
  syncQuantizeMediaTypeUI();
  $("cfgSeed").value = s.effCal.seed ?? "";
  $("cfgMaxPrompts").value = s.effCal.max_prompts ?? "";
  $("cfgMaxRamGb").value = s.effCal.max_ram_gb ?? "";
  $("cfgNegative").value = s.effCal.negative ?? "";

  if (!s.needsCal) return;
  updatePromptCountDisplays();
  renderRatioChipsAndPreview(s);

  $("cfgHessianBlockWrap")?.classList.toggle("hidden", s.effMode !== "global" || !s.isPtq);
  $("cfgPerBlockWrap")?.classList.toggle("hidden", s.effMode !== "sequential");
  $("cfgShrinkageWrap")?.classList.toggle("hidden", !s.isPtq);
  $("cfgActorderWrap")?.classList.toggle("hidden", !s.isPtq);

  $("cfgGlobalFields").classList.toggle("hidden", s.effMode !== "global");
  $("cfgDampWrap")?.classList.toggle("hidden", !s.isPtq);
  $("cfgRefitWrap")?.classList.toggle("hidden", !s.isPtq);
  const hasBlockAlgo = s.effAlgo === "gptq" || s.effAlgo === "gptaq"
    || rules.some((r) => r && (r.algorithm === "gptq" || r.algorithm === "gptaq"));
  $("cfgBlockCarryWrap").classList.toggle("hidden", !hasBlockAlgo);
  $("cfgGptaqFields").classList.toggle("hidden", !s.isGptaq);
  $("cfgAwqFields").classList.toggle("hidden", !s.usesAwq);
  renderAdvPtqSummary(s);
  renderCalPresetBar(s);
}

export function renderConfigGui() {
  const raw = state.cfgObj;
  if (!raw) {
    $("qCfgRules").innerHTML = `<div class="muted">Fix syntax errors in Raw mode to edit visually.</div>`;
    return;
  }
  const s = effectiveQuantizeState();

  $("cfgAlgorithm").value = s.effAlgo;
  $("cfgScale").value = s.effScale;
  const defSel = $("cfgDefault");
  const wantDef = String(raw.default || "keep");
  if (defSel && wantDef && ![...defSel.options].some((o) => o.value === wantDef)) {
    const o = document.createElement("option");
    o.value = wantDef;
    o.textContent = `${wantDef} (unknown!)`;
    defSel.appendChild(o);
  }
  if (defSel) defSel.value = wantDef;
  $("cfgDowncast").value = String(raw.downcast_fp32 || "");
  $("cfgContainer").value = String(raw.container || "comfy_quant");
  $("cfgScope").value = Array.isArray(raw.scope) ? raw.scope.join(", ") : "";
  $("effectiveAlgoPill").textContent = s.effAlgo + (s.needsCal ? ` · ${s.effMode}` : "");

  const rules = renderRuleCards(raw, s);
  renderCalibrationGui(raw, s, rules);
  renderConfigFallbacks(s);
  renderLayerTree();
}

function applyCfgGuiToObj({ rerenderGui = false } = {}) {
  if (!state.cfgObj) state.cfgObj = { default: "keep", scale: "amax", algorithm: "rtn", rules: [{ match: [""], policy: "int8_tensorwise" }] };
  const raw = state.cfgObj;
  const defs = (state.schema && state.schema.calibration_defaults) || {};
  const calCard = $("qCfgCalibCard");
  const wasCalVisible = Boolean(calCard && !calCard.classList.contains("hidden"));

  raw.algorithm = $("cfgAlgorithm").value || "rtn";
  raw.scale = $("cfgScale").value || "amax";
  const defPol = $("cfgDefault").value || "keep";
  if (defPol === "keep") delete raw.default; else raw.default = defPol;
  const down = $("cfgDowncast").value;
  if (down) raw.downcast_fp32 = down; else delete raw.downcast_fp32;
  const cont = $("cfgContainer").value || "comfy_quant";
  if (cont === "comfy_quant") delete raw.container; else raw.container = cont;

  const scopeStr = $("cfgScope").value.trim();
  if (scopeStr) {
    const parsedScope = splitMatchPatterns(scopeStr).filter((p) => p !== "");
    if (parsedScope.length) raw.scope = parsedScope;
    else delete raw.scope;
  } else {
    delete raw.scope;
  }

  const hasGptaqRule = Array.isArray(raw.rules) && raw.rules.some((r) => r && r.algorithm === "gptaq");
  if (raw.algorithm === "gptaq" || hasGptaqRule) {
    if (!raw.calibration || typeof raw.calibration !== "object") raw.calibration = {};
    raw.calibration.mode = "sequential";
    if (raw.calibration.global) delete raw.calibration.global;
  }

  const s = effectiveQuantizeState();
  // When switching from RTN to a calibrated algorithm in Video mode, seed default 39f immediately.
  if (s.needsCal && !wasCalVisible && state.qMediaType === "video") {
    if (!raw.calibration || typeof raw.calibration !== "object") raw.calibration = {};
    const curFr = Number(raw.calibration.frames);
    if (!Number.isFinite(curFr) || curFr < 2) raw.calibration.frames = DEFAULT_CALIB_VIDEO_FRAMES;
  }
  // Only read calibration inputs when the calibration card was already rendered;
  // when switching from RTN to a calibrated algorithm, let renderConfigGui()
  // populate defaults first instead of scraping uninitialized hidden DOM controls.
  if (s.needsCal && wasCalVisible) {
    if (!raw.calibration || typeof raw.calibration !== "object") raw.calibration = {};
    const cal = raw.calibration;

    if (!state.qRuntimeAssets) {
      const cp = $("cfgClipPath").value.trim();
      const ct = $("cfgClipType").value.trim();
      if (cp) {
        cal.clip = { path: cp };
        if (ct) cal.clip.type = ct;
      } else {
        delete cal.clip;
      }
      const vp = $("cfgVaePath").value.trim();
      if (vp) cal.vae = { path: vp }; else delete cal.vae;
    }

    const sbMap = (state.schema && state.schema.subblock_keys) || {};
    for (const keys of Object.values(sbMap)) {
      for (const k of keys || []) delete cal[k];
    }

    const setSub = (subName, key, val, defVal) => {
      if (val === "" || val === null || val === undefined || val === defVal) {
        if (cal[subName]) {
          delete cal[subName][key];
          if (!Object.keys(cal[subName]).length) delete cal[subName];
        }
      } else {
        if (!cal[subName] || typeof cal[subName] !== "object") cal[subName] = {};
        cal[subName][key] = val;
      }
    };
    const setCal = (key, val, defVal) => {
      if (val === "" || val === null || val === undefined || val === defVal) delete cal[key];
      else cal[key] = val;
    };

    const mode = (raw.algorithm === "gptaq" || hasGptaqRule)
      ? "sequential"
      : ($("cfgCalMode").value || "global");
    setCal("mode", mode, defs.mode || "global");
    setCal("compute_dtype", $("cfgComputeDtype").value, defs.compute_dtype || "auto");

    if (mode === "global") {
      delete cal.sequential;
      setSub("global", "hessian_dir", $("cfgHessianDir").value.trim(), "");
      setSub("global", "hessian_dtype", $("cfgHessianDtype").value, defs.hessian_dtype || "fp32");
      const hbRaw = $("cfgHessianBlock") ? $("cfgHessianBlock").value.trim() : "";
      const hbVal = !hbRaw ? null : (hbRaw === "diag" ? "diag" : parseInt(hbRaw, 10));
      setSub("global", "hessian_block", hbVal, null);
      const g = $("cfgGroups").value.trim();
      setSub("global", "groups", g ? parseInt(g, 10) : null, null);
    } else {
      delete cal.global;
      const pb = $("cfgPerBlock").value.trim();
      const pbDef = defs.per_block ?? 4;
      setSub("sequential", "per_block", pb ? parseInt(pb, 10) : pbDef, pbDef);
    }

    if (s.isPtq) {
      const aoRaw = $("cfgActorder").value;
      const aoVal = aoRaw === "group" ? "group" : aoRaw === "true";
      const aoDef = defs.actorder === "group" ? "group" : Boolean(defs.actorder);
      setSub("ptq", "actorder", aoVal, aoDef);
      const damp = $("cfgDamp").value.trim();
      setSub("ptq", "damp", damp ? parseFloat(damp) : defs.damp, defs.damp ?? 0.01);
      if ($("cfgShrinkage")) {
        const sh = $("cfgShrinkage").value.trim().toLowerCase();
        const shDef = defs.hessian_shrinkage ?? 0.0;
        let shVal = shDef;
        if (sh === "auto") shVal = "auto";
        else if (sh) {
          const parsed = parseFloat(sh);
          shVal = Number.isFinite(parsed) ? parsed : sh;
        }
        setSub("ptq", "hessian_shrinkage", shVal, shDef);
      }
      const refit = $("cfgRefit").value;
      setSub("ptq", "refit_channel", refit === "false" ? false : refit, false);
      const rulesArr = Array.isArray(raw.rules) ? raw.rules : [];
      const hasBlockAlgo = raw.algorithm === "gptq" || raw.algorithm === "gptaq"
        || rulesArr.some((r) => r && (r.algorithm === "gptq" || r.algorithm === "gptaq"));
      if (hasBlockAlgo) {
        const blk = $("cfgBlock").value.trim();
        setSub("ptq", "block", blk ? parseInt(blk, 10) : defs.block, defs.block ?? 128);
        setSub("ptq", "carry", $("cfgCarry").checked, Boolean(defs.carry ?? true));
      }
    }
    if (s.isGptaq) {
      const al = $("cfgAlpha").value.trim();
      setSub("gptaq", "alpha", al ? parseFloat(al) : defs.alpha, defs.alpha ?? 0.25);
      setSub("gptaq", "trust", $("cfgTrust").checked, Boolean(defs.trust ?? true));
    } else {
      delete cal.gptaq;
    }
    if (s.usesAwq) {
      const awqDefs = defs.awq || { alpha_step: 0.1, tokens_per_step: 32, max_calls: 16 };
      const aStep = $("cfgAwqStep").value.trim();
      const aTok = $("cfgAwqTokens").value.trim();
      const aCalls = $("cfgAwqCalls").value.trim();
      setSub("awq", "alpha_step", aStep ? parseFloat(aStep) : awqDefs.alpha_step, awqDefs.alpha_step);
      setSub("awq", "tokens_per_step", aTok ? parseInt(aTok, 10) : awqDefs.tokens_per_step, awqDefs.tokens_per_step);
      setSub("awq", "max_calls", aCalls ? parseInt(aCalls, 10) : awqDefs.max_calls, awqDefs.max_calls);
    } else {
      delete cal.awq;
    }

    const optInt = (id) => { const v = $(id).value.trim(); return v ? parseInt(v, 10) : null; };
    const optFloat = (id) => { const v = $(id).value.trim(); return v ? parseFloat(v) : null; };
    setCal("steps", optInt("cfgSteps"), defs.steps ?? 8);
    const resStr = $("cfgRes").value.trim();
    const resArr = resStr ? parseResolutionInput(resStr) : null;
    if (!resStr) {
      delete cal.resolution;
    } else if (resArr) {
      const resVal = resArr.length === 1 ? resArr[0] : resArr;
      if (resVal === (defs.resolution ?? 1024)) delete cal.resolution;
      else cal.resolution = resVal;
    } else {
      cal.resolution = resStr; // let schema inspection flag invalid value
    }
    setCal("cfg", optFloat("cfgCfg"), defs.cfg ?? 5.0);
    setCal("sampler", $("cfgSampler").value.trim() || defs.sampler, defs.sampler || "euler");
    setCal("scheduler", $("cfgScheduler").value.trim() || defs.scheduler, defs.scheduler || "simple");
    if (state.qMediaType === "video") {
      const frRaw = $("cfgFrames") ? optInt("cfgFrames") : null;
      cal.frames = frRaw === null ? DEFAULT_CALIB_VIDEO_FRAMES : frRaw;
    } else {
      delete cal.frames;
    }
    setCal("seed", optInt("cfgSeed"), defs.seed ?? 39);
    setCal("max_prompts", optInt("cfgMaxPrompts"), null);
    setCal("max_ram_gb", optFloat("cfgMaxRamGb"), defs.max_ram_gb ?? 8);
    const negVal = $("cfgNegative").value;
    const negDef = defs.negative ?? "";
    if (negVal === negDef) delete cal.negative;
    else cal.negative = negVal;
    updatePromptCountDisplays();
    const nextS = effectiveQuantizeState();
    renderRatioChipsAndPreview(nextS);
    renderAdvPtqSummary(nextS);
    renderCalPresetBar(nextS);
    if (!Object.keys(cal).length) delete raw.calibration;
  }

  commitCfgGuiChange({ rerenderGui });
}

// ---------------------------------------------------------------------------
// Quantize Payload, Pre-flight, Preview, Validate & Run
// ---------------------------------------------------------------------------
const DST_DIR_STORAGE_KEY = "dq_dst_dir";

const _POLICY_RANK = {
  w3a8_int8: 3,
  convrot_w4a4: 4,
  nvfp4: 4,
  asym_w4a8_int8: 4,
  mxfp4: 4,
  awq_w4a16: 4,
  svdquant_w4a4: 4,
  w5a8_int8: 5,
  w6a8_int8: 6,
  int8_tensorwise: 8,
  mxfp8: 8,
  float8_e4m3fn: 8,
  float8_e5m2: 8,
  float8_blockwise: 8,
};

function _policySlug(policy, opts) {
  const o = (opts && typeof opts === "object") ? opts : {};
  switch (policy) {
    case "int8_tensorwise":
      if (o.per_channel === false && o.convrot === false) return "int8tw";
      if (o.per_channel === false) return "int8tw-cr";
      if (o.convrot === false) return "int8row";
      return "int8";
    case "convrot_w4a4":
      return o.linear_dtype === "int8" ? "w4a8" : "w4a4";
    case "nvfp4": return "nvfp4";
    case "mxfp8": return "mxfp8";
    case "mxfp4": return "mxfp4";
    case "float8_e4m3fn": return "fp8";
    case "float8_e5m2": return "fp8e5";
    case "float8_blockwise": return "fp8blk";
    case "asym_w4a8_int8": return "aw4a8";
    case "w3a8_int8": return "w3a8";
    case "w5a8_int8": return "w5a8";
    case "w6a8_int8": return "w6a8";
    case "awq_w4a16": return "w4a16";
    case "svdquant_w4a4": return "svdw4a4";
    default: return String(policy || "").replace(/[^a-zA-Z0-9_-]+/g, "");
  }
}

function _effectivePromptCountForName(s) {
  const maxP = Number(s && s.effCal && s.effCal.max_prompts);
  const selName = resolveSelectedPromptName();
  const selItem = (state.prompts || []).find((p) => p.name === selName);
  const rawCount = (selItem && selItem.count) || (s && s.effPromptCount) || 0;
  if (Number.isFinite(maxP) && maxP > 0) {
    return rawCount > 0 ? Math.min(rawCount, maxP) : maxP;
  }
  return rawCount || (s && s.effPromptCount) || 0;
}

function computeAutoDstFilename(s) {
  const m = state.models.find((it) => it.path === state.qSelectedModel);
  const base = m ? m.name.replace(/\.safetensors$/i, "").split("/").pop() : "model";
  const raw = (s && s.raw) || {};
  const rules = Array.isArray(raw.rules) ? raw.rules : [];
  const SPECIAL = new Set(["keep", "drop", "error", ""]);

  const quantEntries = [];
  for (const r of rules) {
    if (!r || typeof r !== "object") continue;
    const pol = String(r.policy || "");
    if (SPECIAL.has(pol)) continue;
    const matchArr = Array.isArray(r.match) ? r.match : (typeof r.match === "string" ? [r.match] : []);
    quantEntries.push({
      policy: pol,
      slug: _policySlug(pol, r.options),
      rank: _POLICY_RANK[pol] ?? 8,
      scale: String(r.scale || s.effScale || "amax"),
      algo: String(r.algorithm || s.effAlgo || "rtn"),
      catchAll: matchArr.includes(""),
    });
  }
  const defPol = String(raw.default || "");
  if (!SPECIAL.has(defPol)) {
    quantEntries.push({
      policy: defPol,
      slug: _policySlug(defPol, null),
      rank: _POLICY_RANK[defPol] ?? 8,
      scale: String(s.effScale || "amax"),
      algo: String(s.effAlgo || "rtn"),
      catchAll: true,
    });
  }

  if (!quantEntries.length) {
    return `${base}-${s.effAlgo || "quant"}.safetensors`;
  }

  const uniqueSlugs = [];
  for (const e of quantEntries) {
    if (e.slug && !uniqueSlugs.includes(e.slug)) uniqueSlugs.push(e.slug);
  }
  const primary =
    quantEntries.find((e) => e.catchAll) ||
    quantEntries.slice().sort((a, b) => a.rank - b.rank)[0];
  const fmtTag = uniqueSlugs.length > 1 ? `${primary.slug}mixed` : primary.slug;

  const parts = [base, fmtTag];
  const ptqAlgo = s.isPtq
    ? (s.effAlgo !== "rtn" ? s.effAlgo : (quantEntries.find((e) => e.algo !== "rtn")?.algo || "ldlq"))
    : "rtn";

  if (ptqAlgo === "rtn") {
    parts.push("rtn");
    if (s.usesAwq) parts.push("awq");
  } else if (s.effMode === "sequential") {
    const perBlk = Number(s.effCal.per_block || 4);
    parts.push(`${ptqAlgo}-seq${perBlk}`);
  } else {
    const hb = s.effCal.hessian_block;
    const nP = _effectivePromptCountForName(s);
    if (hb === "diag") {
      parts.push(`${ptqAlgo}-diag${nP ? `${nP}p` : ""}`);
    } else if (typeof hb === "number" && hb > 0) {
      parts.push(`${ptqAlgo}-b${hb}${nP ? `-${nP}p` : ""}`);
    } else {
      parts.push(`${ptqAlgo}${nP ? `-${nP}p` : ""}`);
    }
  }

  const cap = policyCap(primary.policy);
  const scaleAllowed = !cap || !Array.isArray(cap.scales) || cap.scales.includes(primary.scale);
  if (scaleAllowed) {
    if (primary.scale === "mse") parts.push("mse");
    else if (primary.scale === "percentile") parts.push("pct");
  }

  return `${parts.join("-")}.safetensors`;
}

function cleanDstDir(raw) {
  return String(raw || "").trim().replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
}

function renderDstDirOptions() {
  const dl = $("dstDirList");
  if (!dl) return;
  const dirs = new Set(["quantized"]);
  for (const m of state.models || []) {
    const nm = String(m.name || "").replace(/\\/g, "/");
    const slash = nm.lastIndexOf("/");
    if (slash > 0) {
      const sub = nm.slice(0, slash).replace(/^\/+|\/+$/g, "");
      if (sub) dirs.add(sub);
    }
  }
  const cur = cleanDstDir($("dstDir")?.value);
  if (cur) dirs.add(cur);
  const sorted = ["quantized", ...[...dirs].filter((d) => d !== "quantized").sort()];
  dl.innerHTML = sorted.map((d) => `<option value="${esc(d)}"></option>`).join("");
}

function resolveQuantizeDst(s) {
  const autoFile = computeAutoDstFilename(s);
  const dir = cleanDstDir($("dstDir")?.value);
  const rawFile = ($("dst")?.value || "").trim().replace(/\\/g, "/");
  if (!rawFile) {
    return {
      path: dir ? `${dir}/${autoFile}` : autoFile,
      autoFile,
      dirOverridden: false,
      hint: "auto",
    };
  }
  if (rawFile.endsWith("/")) {
    return {
      path: `${rawFile}${autoFile}`,
      autoFile,
      dirOverridden: true,
      hint: "dir + auto",
    };
  }
  const hasSlash = rawFile.includes("/") || /^[a-zA-Z]:/.test(rawFile);
  const needsExt = !rawFile.toLowerCase().endsWith(".safetensors");
  const withExt = needsExt ? `${rawFile}.safetensors` : rawFile;
  if (hasSlash) {
    return {
      path: withExt,
      autoFile,
      dirOverridden: true,
      hint: needsExt ? "will append .safetensors" : "custom path",
    };
  }
  return {
    path: dir ? `${dir}/${withExt}` : withExt,
    autoFile,
    dirOverridden: false,
    hint: needsExt ? "will append .safetensors" : "custom name",
  };
}

function buildQuantizeFlags() {
  const flags = {
    metrics: $("metrics").value,
    fail_under: $("failUnder").value.trim(),
    calibrate_only: $("calibrateOnly").checked,
    requantize: $("requantize").checked,
    verify: $("verify").checked,
    no_metadata: !$("saveMetadata").checked,
    test: $("test").checked,
    quiet: $("quiet").checked,
    verbose: $("verbose").checked,
  };
  const raw = state.cfgObj || (state.cfgInfo && state.cfgInfo.raw) || {};
  const yamlClip = raw.calibration && raw.calibration.clip && raw.calibration.clip.path;
  if (!yamlClip && state.qRuntimeAssets) {
    if (state.qRuntimeAssets.clip) flags.clip = state.qRuntimeAssets.clip;
    if (state.qRuntimeAssets.clip_type) flags.clip_type = state.qRuntimeAssets.clip_type;
    if (state.qRuntimeAssets.vae) flags.vae = state.qRuntimeAssets.vae;
  }
  return flags;
}

function quantizePayload() {
  const s = effectiveQuantizeState();
  const srcs = state.qSelectedModel ? [state.qSelectedModel] : [];
  const dst = resolveQuantizeDst(s).path;
  const payload = {
    config: $("config").value,
    src: srcs,
    dst,
    flags: buildQuantizeFlags(),
  };
  if (state.cfgDirty && $("configText").value) {
    payload.config_text = $("configText").value;
  }
  return payload;
}

export function runQuantizePreflight(s, selectedSrcs) {
  const errs = [];
  const warns = [];
  const isDryRun = $("test").checked;
  const isCalOnly = $("calibrateOnly").checked;

  $("qModelList").classList.remove("invalid");
  $("dst").classList.remove("invalid");
  $("cfgCalMode").classList.remove("invalid");
  $("failUnder").classList.remove("invalid");

  if (!$("config").value) errs.push("Select a config file.");
  if (state.cfgInfo && !state.cfgInfo.ok) errs.push(`Config syntax error: ${state.cfgInfo.parse_error}`);
  if (state.cfgInfo && state.cfgInfo.schema_errors && state.cfgInfo.schema_errors.length) {
    for (const se of state.cfgInfo.schema_errors) errs.push(`Config schema: ${se}`);
  } else {
    for (const reErr of validateRulePatterns(state.cfgObj)) errs.push(reErr);
  }
  if (state.cfgDirty) warns.push("Config editor has unsaved changes (Run/Validate will ask to Save or Run Temporary).");
  if (s.needsCal && state.promptDirty) warns.push("Calibration Prompts has unsaved changes (Run/Validate will ask to Save or Run Temporary).");

  if (!isDryRun) {
    if (!selectedSrcs.length) {
      errs.push("Select a source model.");
      $("qModelList").classList.add("invalid");
    }
    if (!isCalOnly && !resolveQuantizeDst(s).path) {
      errs.push("Output path is required.");
      $("dst").classList.add("invalid");
    }
  }

  if (s.needsCal && !isDryRun) {
    if (state.env && !state.env.comfyui) {
      errs.push("Calibration requires ComfyUI — start server with --comfyui or COMFYUI_PATH.");
    }
    if (s.isGptaq && s.effMode !== "sequential") {
      errs.push("gptaq runs only in sequential mode (switch Calibration mode to sequential).");
      $("cfgCalMode").classList.add("invalid");
    }
    if (!s.hasClip) {
      warns.push("Config has no calibration.clip — select a CLIP in Config Editor if this model uses one.");
    }
  }

  const fb = computeConfigFallbacks(s);
  for (const adv of fb.advisories) {
    warns.push(`fallback: ${adv.message}`);
  }
  if (s.isPtq && !(s.effCal.carry ?? true) && s.effCal.actorder) {
    const aoGroup = s.effCal.actorder === "group";
    const badCarry = uniqueOrdered(
      fb.ptqEntries
        .filter((e) => (e.algorithm === "gptq" || e.algorithm === "gptaq"))
        .filter((e) => policyBlockLimit(e.policy, e.options) !== null && !(aoGroup && policyFitGroupSize(e.policy, e.options) !== null))
        .map((e) => e.policy)
    );
    if (badCarry.length) {
      errs.push(`actorder with carry: false is not supported on ${badCarry.join(", ")} (set carry: true or actorder: false).`);
    }
  }

  const fu = $("failUnder").value.trim();
  if (fu) {
    const m = /^(?:(sqnr|cos|rel_fro|rel_max)=)?(-?\d+(?:\.\d+)?)$/.exec(fu);
    if (!m) {
      errs.push("Fail-under must be a number or KEY=NUMBER (sqnr|cos|rel_fro|rel_max).");
      $("failUnder").classList.add("invalid");
    }
  }

  renderPreflight($("qPreflight"), errs, warns, "Ready — all required fields satisfied");
  const qBusy = Boolean(state.running || state.qSaving || state.refreshingModels);
  $("run").disabled = qBusy || errs.length > 0;
  $("validate").disabled = qBusy || Boolean(state.qValidating) || !$("config").value;
  return errs;
}

let qPreviewSeq = 0;
let qPreviewTimer = null;
function scheduleQuantizePreview() {
  clearTimeout(qPreviewTimer);
  qPreviewTimer = setTimeout(async () => {
    const seq = ++qPreviewSeq;
    try {
      const payload = quantizePayload();
      if ($("configText").value) payload.config_text = $("configText").value;
      if (state.qHessianStatus) payload.hessian_status = state.qHessianStatus;
      const s = effectiveQuantizeState();
      if (s.effPromptCount) payload.prompt_count = s.effPromptCount;
      const res = await api.previewQuantize(payload);
      if (seq === qPreviewSeq) {
        $("cmdpreview").textContent = (res.argv || []).join(" ");
        state.qTimeEst = res.timing || null;
        renderTimeEstBox($("qTimeEstBox"), state.qTimeEst);
      }
    } catch (err) {
      if (seq === qPreviewSeq) {
        $("cmdpreview").textContent = "(preview unavailable: " + err.message + ")";
        state.qTimeEst = null;
        renderTimeEstBox($("qTimeEstBox"), null);
      }
    }
  }, 100);
}

let qHessSeq = 0;
let qHessTimer = null;
export function scheduleHessianHitCheck({ immediate = false, silent = false } = {}) {
  const box = $("qHessHitBox");
  if (!box) return Promise.resolve();
  const s = effectiveQuantizeState();
  const show = s.needsCal && s.isPtq && s.effMode !== "sequential";
  if (!show) {
    clearTimeout(qHessTimer);
    ++qHessSeq;
    box.classList.remove("loading-soft");
    box.classList.add("hidden");
    return Promise.resolve();
  }
  if (!state.qSelectedModel) {
    clearTimeout(qHessTimer);
    ++qHessSeq;
    box.className = "hess-hit-box miss";
    box.innerHTML = `<div class="hess-hit-head"><span>Hessian cache</span><span class="hint">select model</span></div>`;
    return Promise.resolve();
  }
  clearTimeout(qHessTimer);
  const run = async () => {
    const seq = ++qHessSeq;
    if (!silent) {
      if (immediate || box.classList.contains("hidden") || !box.textContent.trim()) {
        box.className = "hess-hit-box miss";
        box.innerHTML = `<div class="hess-hit-head"><span>Checking Hessian cache…</span></div>`;
      } else {
        box.classList.add("loading-soft");
      }
    }
    try {
      const payload = quantizePayload();
      if ($("configText").value) payload.config_text = $("configText").value;
      if (state.promptDirty && $("promptText").value) payload.prompt_text = $("promptText").value;
      const res = await api.checkHessianCache(payload);
      if (seq !== qHessSeq) return;
      renderHessianHitBox(res);
      if (res && res.status === "hashing") {
        qHessTimer = setTimeout(() => {
          if (seq === qHessSeq) scheduleHessianHitCheck({ immediate: true, silent: true });
        }, 1500);
      }
    } catch (_) {
      if (seq === qHessSeq) {
        box.classList.remove("loading-soft");
        box.classList.add("hidden");
      }
    }
  };
  if (immediate) return run();
  return new Promise((resolve) => {
    qHessTimer = setTimeout(() => { run().then(resolve); }, 220);
  });
}

function renderHessianHitBox(res) {
  const box = $("qHessHitBox");
  if (box) box.classList.remove("loading-soft");
  const prevStatus = state.qHessianStatus;
  state.qHessianStatus = (res && res.status && res.status !== "none") ? res.status : null;
  state.qBestCached = (res && res.best_cached) ? res.best_cached : null;
  renderCalPresetBar(effectiveQuantizeState());
  if (state.qHessianStatus !== prevStatus) scheduleQuantizePreview();
  if (!box || !res || res.status === "none") {
    if (box) box.classList.add("hidden");
    return;
  }
  const manageBtn = `<button class="xs" type="button" data-open-hess-mgr>Manage</button>`;
  if (res.status === "exact" || res.status === "cumulative" || res.status === "merged") {
    const kind = res.status === "exact" ? "exact" : res.status === "merged" ? "merged" : "cum";
    const layerNote = res.partial_layers
      ? ` · <span class="text-warn">${res.bundle_layers}/${res.base_layers}L (partial — may rebuild if more layers needed)</span>`
      : ` · ${res.bundle_layers}L`;
    const ovNote = res.overlay_only
      ? ` · overlay`
      : (res.overlay_layers ? ` · +${res.overlay_layers}L overlay (${esc(res.overlay_status || "hit")})` : "");
    box.className = "hess-hit-box hit";
    box.innerHTML =
      `<div class="hess-hit-head"><span class="text-ok">✓ Hessian Cache Hit (${kind} · ${res.covered_prompts}/${res.total_prompts}p)</span>${manageBtn}</div>` +
      `<div class="hess-hit-sub">${esc(res.matched_file)}${layerNote}${ovNote}</div>`;
  } else if (res.status === "projected") {
    const layerNote = res.partial_layers
      ? ` · <span class="text-warn">${res.bundle_layers}/${res.base_layers}L (partial)</span>`
      : ` · ${res.bundle_layers}L`;
    const ovNote = res.overlay_layers ? ` · +${res.overlay_layers}L overlay (${esc(res.overlay_status || "hit")})` : "";
    box.className = "hess-hit-box hit";
    box.innerHTML =
      `<div class="hess-hit-head"><span class="text-ok">✓ Projected from ${esc(res.projected_from || "full")} Cache (0s cal · ${res.covered_prompts}/${res.total_prompts}p → ${esc(res.projected_to || "")})</span>${manageBtn}</div>` +
      `<div class="hess-hit-sub">${esc(res.matched_file)}${layerNote}${ovNote}</div>`;
  } else if (res.status === "hashing") {
    box.className = "hess-hit-box partial";
    box.innerHTML =
      `<div class="hess-hit-head"><span>⟳ Indexing checkpoint fingerprint…</span>${manageBtn}</div>` +
      `<div class="hess-hit-sub">Hashing large file in background (cached in _sha_index.json for future checks)</div>`;
  } else if (res.status === "partial") {
    const headTxt = res.overlay_miss
      ? `◑ Base Cached · Overlay Missing (+${res.overlay_layers} extra layer(s))`
      : `◑ Partial Cache (${res.covered_prompts}/${res.total_prompts}p → +${res.missing_prompts} new)`;
    const subTxt = res.overlay_miss
      ? `Base: ${esc(res.matched_file)} (${res.bundle_layers}L) · extra overlay will be calibrated`
      : `Extending ${esc(res.matched_file)} (${res.bundle_layers}L)`;
    box.className = "hess-hit-box partial";
    box.innerHTML =
      `<div class="hess-hit-head"><span>${headTxt}</span>${manageBtn}</div>` +
      `<div class="hess-hit-sub">${subTxt}</div>`;
  } else {
    const closest = res.closest;
    const applyBtn = closest && closest.apply_settings
      ? `<button class="xs primary" type="button" data-apply-cached title="Apply cached bundle settings (${esc(closest.apply_settings.label || "")}) for 0s calibration">Apply Cached</button>`
      : "";
    const diffLine = closest
      ? `Nearest (${esc(closest.file)}): ${esc((closest.diffs || []).join(" · "))}`
      : (res.same_model_count ? `${res.same_model_count} other bundle(s) for this model` : "No cached bundle for this model yet");
    box.className = "hess-hit-box miss";
    box.innerHTML =
      `<div class="hess-hit-head"><span>○ Cache Miss (0/${res.total_prompts}p · key ${esc(res.settings_key || "")})</span><span class="hess-hit-actions">${applyBtn}${manageBtn}</span></div>` +
      `<div class="hess-hit-sub">${diffLine}</div>`;
    if (closest && closest.apply_settings) {
      box.querySelector("[data-apply-cached]")?.addEventListener("click", () => {
        applyCachedSettings(closest.apply_settings);
      });
    }
  }
  box.querySelector("[data-open-hess-mgr]")?.addEventListener("click", openHessianModal);
}

export function updateQuantizeUI() {
  const s = effectiveQuantizeState();
  const isDryRun = $("test").checked;
  const isCalOnly = $("calibrateOnly").checked;

  const selObj = state.models.find((m) => m.path === state.qSelectedModel);
  $("qSelectedModelBadge").textContent = selObj ? selObj.name : "none selected";
  $("qCalibSetCard").classList.toggle("hidden", !s.needsCal);
  if (s.needsCal) renderPromptPresetSelect();
  $("dstWrap").classList.toggle("hidden", isDryRun || isCalOnly);
  $("srcReqStar").classList.toggle("hidden", isDryRun);

  const dstInfo = resolveQuantizeDst(s);
  $("dst").placeholder = dstInfo.autoFile;
  const saveDir = state.env && state.env.save_dir;
  $("dst").title = saveDir ? `${dstInfo.path} (under ${saveDir})` : dstInfo.path;
  $("dstAutoHint").textContent = dstInfo.hint;
  const typedDst = $("dst").value.trim();
  $("dstFillBtn")?.classList.toggle("hidden", Boolean(typedDst));
  $("dstClearBtn")?.classList.toggle("hidden", !typedDst);
  const dstDirEl = $("dstDir");
  if (dstDirEl) {
    dstDirEl.classList.toggle("overridden", dstInfo.dirOverridden);
    dstDirEl.title = dstInfo.dirOverridden
      ? "Ignored because filename box includes a directory path"
      : `Output subfolder under ${saveDir || "diffusion_models/"} (remembered across sessions; leave blank for root)`;
  }

  const selectedSrcs = state.qSelectedModel ? [state.qSelectedModel] : [];
  const planBtn = $("openAutoPlanBtn");
  if (planBtn) {
    const hasComfy = Boolean(state.env && state.env.comfyui);
    const planRunning = Boolean(state.running && state.runningKind === "plan");
    const otherRunning = Boolean(state.running && state.runningKind !== "plan");
    planBtn.disabled = !hasComfy || otherRunning;
    planBtn.textContent = planRunning ? "✦ Auto-Plan (running…)" : "✦ Auto-Plan…";
    planBtn.title = !hasComfy
      ? "Requires --comfyui / COMFYUI_PATH (probes real forward/backward + GPU latency)"
      : planRunning
        ? "Reopen running Auto-Plan progress"
        : "Auto-plan mixed-precision Quality & Speed YAML configs for this GPU";
  }
  updateConfigActionButtons();
  updatePromptActionButtons();
  runQuantizePreflight(s, selectedSrcs);
  scheduleQuantizePreview();
  scheduleHessianHitCheck();
}

/**
 * Guard BOTH unsaved Config AND unsaved Calibration Prompts before Validate / Run.
 */
async function resolveUnsavedQuantizeInputs() {
  await flushConfigDump();
  const s = effectiveQuantizeState();
  const cfgDirty = Boolean(state.cfgDirty);
  const promptDirty = Boolean(s.needsCal && state.promptDirty);
  if (!cfgDirty && !promptDirty) {
    return { proceed: true, tempConfigText: null, tempPromptText: null };
  }
  const labels = [];
  const names = [];
  if (cfgDirty) { labels.push("Config"); names.push($("config").value); }
  if (promptDirty) { labels.push("Calibration Prompts"); names.push(state.activePromptFile || "prompts"); }
  const choice = await confirmUnsavedAction(labels.join(" & "), names.join(" + "));
  if (choice === "cancel") return { proceed: false, tempConfigText: null, tempPromptText: null };

  if (choice === "save") {
    try {
      let tempCfgText = null;
      if (promptDirty) {
        const target = state.activePromptFile || "default-64.txt";
        const pres = await api.savePrompt(target, $("promptText").value);
        state.promptDirty = false;
        $("promptDirtyHint").textContent = "saved";
        state.prompts = await api.listFiles("prompts");
        state.activePromptFile = pres.name;
        $("promptFilePill").textContent = pres.name;
        if (state.cfgObj && pres.name !== target) {
          if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") state.cfgObj.calibration = {};
          state.cfgObj.calibration.prompts = pres.path;
          state.cfgDumpPending = true;
          await flushConfigDump();
          if (!cfgDirty) tempCfgText = $("configText").value;
        }
        renderPromptPresetSelect();
        appendLog("quantize", `saved ${pres.path} (${pres.count} prompts)`, "ok");
      }
      if (cfgDirty) {
        const res = await api.saveConfig($("config").value, $("configText").value);
        state.cfgDirty = false;
        $("cfgDirtyHint").textContent = "saved";
        state.configs = await api.listFiles("config");
        renderConfigSelect({ selectName: res.name });
        appendLog("quantize", `saved ${res.path}`, "ok");
        await inspectConfigText(res.name, $("configText").value, { syncGui: false });
      }
      return { proceed: true, tempConfigText: tempCfgText, tempPromptText: null };
    } catch (err) {
      showErrorModal({ title: "Save failed", errors: [err.message] });
      return { proceed: false, tempConfigText: null, tempPromptText: null };
    }
  }
  return {
    proceed: true,
    tempConfigText: cfgDirty ? $("configText").value : null,
    tempPromptText: promptDirty ? $("promptText").value : null,
  };
}

async function handleValidate() {
  if (state.running || state.qValidating || state.qSaving || state.refreshingModels) return;
  const unsaved = await resolveUnsavedQuantizeInputs();
  if (!unsaved.proceed) return;
  state.qValidating = true;
  updateQuantizeUI();
  hooks.showQuantizeRightTab("output");
  resetQuantizeOutput("validating", "Running CLI --validate-only…");
  const box = $("summary");
  box.className = "card summary-box show";
  box.innerHTML = `<span class="muted">Running CLI --validate-only…</span>`;
  try {
    const payload = quantizePayload();
    const vBody = {
      config: payload.config,
      src: payload.src,
      overrides: payload.flags,
    };
    if (unsaved.tempConfigText !== null) vBody.config_text = unsaved.tempConfigText;
    if (unsaved.tempPromptText !== null) vBody.prompt_text = unsaved.tempPromptText;
    const res = await api.validateQuantize(vBody);
    $("qPhasePill").textContent = res.ok ? "valid" : "invalid";
    $("qPhasePill").className = "pill " + (res.ok ? "ok" : "err");
    $("qProgLabel").textContent = res.ok ? "Validation passed" : "Validation failed";
    box.className = `card summary-box show ${res.ok ? "ok" : "err"}`;
    let html = `<div class="flex-row row-between">
      <strong class="${res.ok ? "text-ok" : "text-err"}">${res.ok ? "✓ VALID" : "✕ INVALID"} (exit ${esc(res.exit_code)})</strong>
      <button class="xs" id="closeSummaryBtn">Hide</button>
    </div>`;
    if (res.memory) {
      const est = res.memory.estimate || {};
      const hw = res.memory.hardware || {};
      html += `<div class="kpi-strip mt-sm">`;
      if (!isNil(est.vram_est_gib)) {
        const hwV = !isNil(hw.vram_total_gib) ? ` / ${fix(hw.vram_total_gib, 1)}` : "";
        html += `<div class="kpi"><span class="k">Est VRAM</span><span class="v">${fix(est.vram_est_gib, 1)}${hwV} GiB</span></div>`;
      }
      if (!isNil(est.ram_est_gib)) {
        const hwR = !isNil(hw.ram_total_gib) ? ` / ${fix(hw.ram_total_gib, 1)}` : "";
        html += `<div class="kpi"><span class="k">Est RAM</span><span class="v">${fix(est.ram_est_gib, 1)}${hwR} GiB</span></div>`;
      }
      if (!isNil(est.model_gib)) html += `<div class="kpi"><span class="k">Model</span><span class="v">${fix(est.model_gib, 2)} GiB</span></div>`;
      if (!isNil(est.n_passes)) html += `<div class="kpi"><span class="k">Calib Passes</span><span class="v">${esc(est.n_passes)}</span></div>`;
      if (res.timing && res.timing.display) {
        const t = res.timing;
        html += `<div class="kpi" title="${esc(t.source || "")}"><span class="k">Est Time (${esc(t.confidence || "rough")})</span><span class="v">${esc(t.display)}</span></div>`;
      }
      html += `</div>`;
      if (res.timing && Array.isArray(res.timing.stages) && res.timing.stages.length) {
        const stLine = res.timing.stages
          .filter((st) => Number(st.mid_s || 0) >= 0.4)
          .map((st) => `${st.label || st.name} ${st.display}${st.detail ? ` (${st.detail})` : ""}`)
          .join(" · ");
        if (stLine) html += `<div class="muted-sm mt-sm">⏱ ${esc(stLine)}</div>`;
        for (const tn of res.timing.notes || []) {
          html += `<div class="pill warn mt-sm">⏱ ${esc(tn)}</div>`;
        }
      }
      for (const w of res.memory.warnings || []) {
        html += `<div class="pill warn mt-sm">⚠ ${esc(w)}</div>`;
      }
      if (Array.isArray(est.notes) && est.notes.length) {
        html += `<div class="muted-sm mt-sm">${est.notes.map((n) => "• " + esc(n)).join("<br>")}</div>`;
      }
    }
    if (Array.isArray(res.fallbacks) && res.fallbacks.length) {
      for (const fbItem of res.fallbacks) {
        const msg = fbItem.message || String(fbItem);
        html += `<div class="pill warn mt-sm">⚠ fallback: ${esc(msg)}</div>`;
        appendLog("quantize", `fallback: ${msg}`, "warn");
      }
    }
    if (res.errors && res.errors.length) {
      html += `<ul class="modal-err-list mt-sm">${res.errors.map((e) => `<li>${esc(e)}</li>`).join("")}</ul>`;
      showErrorModal({ title: "CLI Validation Failed", code: res.exit_code, errors: res.errors });
    }
    if (res.ok && res.config) {
      html += `<details class="drawer mt-sm"><summary>Resolved config JSON</summary><div class="drawer-body"><pre>${esc(JSON.stringify(res.config, null, 2).slice(0, 5000))}</pre></div></details>`;
    }
    box.innerHTML = html;
    $("closeSummaryBtn")?.addEventListener("click", () => box.classList.remove("show"));
  } catch (err) {
    box.className = "card summary-box show err";
    box.innerHTML = `<span class="text-err">${esc(err.message)}</span>`;
    showErrorModal({ title: "Validate request failed", errors: [err.message] });
  } finally {
    state.qValidating = false;
    updateQuantizeUI();
  }
}

async function handleRunQuantize() {
  if (state.running) return;
  const unsaved = await resolveUnsavedQuantizeInputs();
  if (!unsaved.proceed) return;
  const payload = quantizePayload();
  delete payload.config_text;
  if (unsaved.tempConfigText !== null) payload.config_text = unsaved.tempConfigText;
  if (unsaved.tempPromptText !== null) payload.prompt_text = unsaved.tempPromptText;
  const errs = runQuantizePreflight(effectiveQuantizeState(), payload.src);
  if (errs.length) return;

  let checkedDst = null;
  if (!payload.flags.test && !payload.flags.calibrate_only && payload.dst) {
    try {
      checkedDst = await api.checkDst(payload.dst);
      if (!checkedDst.valid) {
        showErrorModal({ title: "Invalid output path", errors: [checkedDst.error || "Invalid destination"] });
        return;
      }
      if (checkedDst.exists) {
        const choice = await confirmOverwrite(checkedDst, { timing: state.qTimeEst });
        if (choice === "cancel") return;
        if (choice === "rename" && checkedDst.rename_normalized) {
          payload.dst = checkedDst.rename_normalized;
          checkedDst = {
            ...checkedDst,
            normalized: checkedDst.rename_normalized,
            path: checkedDst.rename_path || checkedDst.path,
            exists: false,
          };
        }
      }
    } catch (err) {
      showErrorModal({ title: "Destination check failed", errors: [err.message] });
      return;
    }
  }
  await runQuantizeJob(payload, { checkedDst });
}

// ---------------------------------------------------------------------------
// Event Wiring (split by responsibility)
// ---------------------------------------------------------------------------
async function persistConfigFile(targetName, btn, { defaultBtnLabel = null, title = "Save config failed" } = {}) {
  state.qSaving = true;
  btn.disabled = true;
  btn.textContent = "Saving…";
  updateQuantizeUI();
  try {
    await flushConfigDump();
    const res = await api.saveConfig(targetName, $("configText").value);
    state.cfgDirty = false;
    $("cfgDirtyHint").textContent = "saved";
    state.configs = await api.listFiles("config");
    renderConfigSelect({ selectName: res.name });
    appendLog("quantize", `saved ${res.path}`, "ok");
    if (res.folders_changed) await hooks.loadModels();
    await inspectConfigText(res.name, $("configText").value, { syncGui: true });
  } catch (err) {
    showErrorModal({ title, errors: [err.message] });
  } finally {
    state.qSaving = false;
    btn.disabled = false;
    if (defaultBtnLabel) btn.textContent = defaultBtnLabel;
    updateQuantizeUI();
  }
}

function initConfigCrudEvents() {
  $("cfgFilter")?.addEventListener("input", () => renderConfigSelect({ preserveValue: true }));
  $("newCfgBtn")?.addEventListener("click", () => {
    openConfigInQuantize(NEW_EMPTY_CONFIG_YAML, "new-config", { draftLabel: "new" });
  });
  $("config").addEventListener("change", async () => {
    await loadConfig($("config").value);
    if (state.cfgObj?.calibration?.folders) await hooks.loadModels();
  });
  $("configText").addEventListener("input", () => {
    state.cfgDirty = true;
    $("cfgDirtyHint").textContent = "• unsaved";
    scheduleInspect();
  });
  $("reloadCfg").addEventListener("click", () => loadConfig($("config").value));
  $("saveCfg").addEventListener("click", () => persistConfigFile($("config").value, $("saveCfg")));
  $("saveAsCfg").addEventListener("click", async () => {
    await flushConfigDump();
    const suggested = stripUserPrefix($("config").value || "custom.yaml");
    const name = window.prompt("Save config under user/configs/ as (.yaml / .json):", suggested);
    if (!name) return;
    await persistConfigFile(name.trim(), $("saveAsCfg"), {
      defaultBtnLabel: "Save As",
      title: "Save As failed",
    });
  });
  $("renameCfg").addEventListener("click", async () => {
    const cur = $("config").value;
    if (!isUserAsset(cur)) return;
    const next = window.prompt("Rename user config to (.yaml / .json):", stripUserPrefix(cur));
    if (!next || next.trim() === stripUserPrefix(cur)) return;
    state.qSaving = true;
    $("renameCfg").disabled = true;
    updateQuantizeUI();
    try {
      const res = await api.renameUserFile("config", cur, next.trim());
      state.configs = await api.listFiles("config");
      renderConfigSelect({ selectName: res.name });
      appendLog("quantize", `renamed ${res.old_name} -> ${res.name}`, "ok");
      await loadConfig(res.name);
    } catch (err) {
      showErrorModal({ title: "Rename config failed", errors: [err.message] });
    } finally {
      state.qSaving = false;
      updateQuantizeUI();
    }
  });
  $("deleteCfg").addEventListener("click", async () => {
    const cur = $("config").value;
    if (!isUserAsset(cur)) return;
    if (!window.confirm(`Delete user config '${cur}'?`)) return;
    state.qSaving = true;
    $("deleteCfg").disabled = true;
    updateQuantizeUI();
    try {
      await api.deleteUserFile("config", cur);
      state.configs = await api.listFiles("config");
      const fallback = stripUserPrefix(cur);
      const nextCfg = state.configs.includes(fallback) ? fallback : (state.configs[0] || "");
      renderConfigSelect({ selectName: nextCfg });
      appendLog("quantize", `deleted ${cur}`, "ok");
      await loadConfig($("config").value);
    } catch (err) {
      showErrorModal({ title: "Delete config failed", errors: [err.message] });
    } finally {
      state.qSaving = false;
      updateQuantizeUI();
    }
  });
}

function initCalibrationEvents() {
  $("cfgAddRule").addEventListener("click", () => {
    if (!state.cfgObj) state.cfgObj = { default: "keep", scale: "amax", algorithm: "rtn", rules: [] };
    if (!Array.isArray(state.cfgObj.rules)) state.cfgObj.rules = [];
    state.cfgObj.rules.push({ match: [""], policy: "int8_tensorwise" });
    commitCfgGuiChange({ rerenderGui: true });
  });
  $("openHessiansBtn").addEventListener("click", openHessianModal);
  $("cfgClipRecipeTip").addEventListener("click", () => $("cfgRecipeBox").classList.toggle("hidden"));
  $("cfgAssetMemApply")?.addEventListener("click", () => {
    const mem = state.qSelectedModel ? lookupModelAssets(state.qSelectedModel) : null;
    if (!mem) return;
    state.qRuntimeAssets = null;
    state.qRuntimeAssetsDismissed = false;
    applyAssetSelects({
      clipEl: $("cfgClipPath"),
      clipTypeEl: $("cfgClipType"),
      vaeEl: $("cfgVaePath"),
      mem,
      force: true,
    });
    applyCfgGuiToObj({ rerenderGui: false });
    syncQuantizeAssetMemory({ updateSelects: false });
    renderConfigBadges();
    updateQuantizeUI();
  });
  document.querySelectorAll("#cfgCalPresetBar [data-cal-preset]").forEach((btn) => {
    btn.addEventListener("click", () => applyCalPreset(btn.dataset.calPreset));
  });
  $("cfgCalPresetCached")?.addEventListener("click", () => {
    if (state.qBestCached && state.qBestCached.apply_settings) {
      applyCachedSettings(state.qBestCached.apply_settings);
    }
  });

  for (const id of ["cfgAlgorithm", "cfgScale", "cfgCalMode", "cfgDefault"]) {
    $(id).addEventListener("change", () => applyCfgGuiToObj({ rerenderGui: true }));
  }
  const onAssetSelectChange = (clearTypeIfEmpty) => {
    state.qRuntimeAssets = null;
    const clipEmpty = !$("cfgClipPath").value.trim();
    state.qRuntimeAssetsDismissed = clipEmpty;
    if (clearTypeIfEmpty && clipEmpty) $("cfgClipType").value = "";
    applyCfgGuiToObj({ rerenderGui: false });
    syncQuantizeAssetMemory({ updateSelects: false });
    renderConfigBadges();
  };
  $("cfgClipPath").addEventListener("change", () => onAssetSelectChange(true));
  $("cfgClipType").addEventListener("change", () => onAssetSelectChange(false));
  $("cfgVaePath").addEventListener("change", () => onAssetSelectChange(false));

  $("cfgScope").addEventListener("input", () => applyCfgGuiToObj({ rerenderGui: false }));
  for (const id of [
    "cfgDowncast", "cfgContainer", "cfgScope",
    "cfgComputeDtype",
    "cfgHessianDir", "cfgHessianDtype", "cfgGroups", "cfgPerBlock",
    "cfgActorder", "cfgDamp", "cfgRefit", "cfgBlock", "cfgCarry",
    "cfgAlpha", "cfgTrust", "cfgAwqStep", "cfgAwqTokens", "cfgAwqCalls",
    "cfgSteps", "cfgRes", "cfgCfg", "cfgSampler", "cfgScheduler", "cfgFrames", "cfgSeed",
    "cfgMaxPrompts", "cfgMaxRamGb", "cfgNegative",
  ]) {
    $(id).addEventListener("change", () => applyCfgGuiToObj({ rerenderGui: false }));
  }
  const onFallbackFieldChange = () => {
    applyCfgGuiToObj({ rerenderGui: false });
    renderConfigFallbacks(effectiveQuantizeState());
  };
  $("cfgHessianBlock")?.addEventListener("change", onFallbackFieldChange);
  $("cfgShrinkage")?.addEventListener("change", onFallbackFieldChange);
  $("cfgShrinkageDropBtn")?.addEventListener("click", (e) => {
    e.stopPropagation();
    renderShrinkageMenu(onFallbackFieldChange);
    $("cfgShrinkageMenu")?.classList.toggle("hidden");
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#cfgShrinkageCombo")) $("cfgShrinkageMenu")?.classList.add("hidden");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") $("cfgShrinkageMenu")?.classList.add("hidden");
  });

  bindPersistentDrawer($("cfgSamplingDrawer"), SAMPLING_DRAWER_KEY, true);
  bindPersistentDrawer($("cfgAdvPtqDrawer"), ADV_PTQ_DRAWER_KEY, false);
}

export function initQuantize({ onHandoffToCompare }) {
  hooks.checkHessianCache = scheduleHessianHitCheck;
  initLayerTree({
    onAddRule: (prefix) => {
      if (!state.cfgObj) state.cfgObj = { default: "keep", scale: "amax", algorithm: "rtn", rules: [] };
      if (!Array.isArray(state.cfgObj.rules)) state.cfgObj.rules = [];
      const catchAllIdx = state.cfgObj.rules.findIndex((r) => Array.isArray(r.match) && r.match.includes(""));
      const newRule = { match: [prefix], policy: "keep" };
      if (catchAllIdx >= 0) state.cfgObj.rules.splice(catchAllIdx, 0, newRule);
      else state.cfgObj.rules.push(newRule);
      commitCfgGuiChange({ rerenderGui: true });
    },
  });

  initConfigCrudEvents();
  initCalibrationEvents();
  initPromptEvents({
    onCommitCfg: commitCfgGuiChange,
    onUpdateUI: updateQuantizeUI,
    onAfterSavePrompt: () => inspectConfigText($("config").value, $("configText").value, { syncGui: false }),
  });

  $("modelFilter").addEventListener("input", renderQuantizeModelList);
  $("refreshModels").addEventListener("click", () => hooks.loadModels({ refresh: true }));
  $("qMediaImage")?.addEventListener("click", () => setQuantizeMediaType("image"));
  $("qMediaVideo")?.addEventListener("click", () => setQuantizeMediaType("video"));
  syncQuantizeMediaTypeUI();

  const dstDirEl = $("dstDir");
  if (dstDirEl) {
    try {
      const savedDir = localStorage.getItem(DST_DIR_STORAGE_KEY);
      dstDirEl.value = savedDir !== null ? savedDir : "quantized";
    } catch {
      dstDirEl.value = "quantized";
    }
    const onDstDirChange = () => {
      try { localStorage.setItem(DST_DIR_STORAGE_KEY, cleanDstDir(dstDirEl.value)); } catch {}
      renderDstDirOptions();
      updateQuantizeUI();
    };
    dstDirEl.addEventListener("input", onDstDirChange);
    dstDirEl.addEventListener("change", onDstDirChange);
  }
  $("dstFillBtn")?.addEventListener("click", () => {
    const autoFile = computeAutoDstFilename(effectiveQuantizeState());
    const el = $("dst");
    el.value = autoFile;
    updateQuantizeUI();
    el.focus();
    const dot = autoFile.toLowerCase().lastIndexOf(".safetensors");
    const pos = dot > 0 ? dot : autoFile.length;
    el.setSelectionRange(pos, pos);
  });
  $("dstClearBtn")?.addEventListener("click", () => {
    $("dst").value = "";
    updateQuantizeUI();
    $("dst").focus();
  });

  for (const id of [
    "dst", "calibrateOnly", "metrics", "failUnder",
    "requantize", "verify", "saveMetadata", "test", "quiet", "verbose",
  ]) {
    $(id).addEventListener("input", updateQuantizeUI);
    $(id).addEventListener("change", updateQuantizeUI);
  }
  $("validate").addEventListener("click", handleValidate);
  $("run").addEventListener("click", handleRunQuantize);
  $("cancel").addEventListener("click", handleCancel);
  $("qGoCompareBtn").addEventListener("click", () => {
    if (onHandoffToCompare) onHandoffToCompare();
  });
}
