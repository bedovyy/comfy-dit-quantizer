/**
 * Quantize Studio: Config GUI/Raw editor, Calibration Prompts preset manager
 * (with unsaved guard), model picker, pre-flight check, Validate & Run.
 */
import { api } from "../api.js";
import {
  $, appendLog, computeClientBuckets, esc, fillGroupedAssetSelect, fillNamedFileSelect,
  fix, hooks, isNil, isUserAsset, normalizeRatiosClient, parseResolutionInput,
  renderPreflight, renderRatioChipsControl, renderTimeEstBox, state, stripUserPrefix,
} from "./state.js";
import {
  confirmOverwrite, confirmUnsavedAction, openHessianModal, showErrorModal,
} from "./modals.js";
import { handleCancel, resetQuantizeOutput, runQuantizeJob } from "./jobs.js";
import {
  initLayerTree, loadModelLayers, renderLayerTree, splitMatchPatterns,
  syncLayerPaneVisibility, validateRulePatterns,
} from "./layers.js";

const SAMPLING_DRAWER_KEY = "dq_q_sampling_open";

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
      renderQuantizeModelList();
      loadModelLayers(state.qSelectedModel);
      updateQuantizeUI();
    });
  });
}

// ---------------------------------------------------------------------------
// Calibration Prompts Preset Manager (prompts/*.txt)
// ---------------------------------------------------------------------------
export function countPromptLines(text) {
  return String(text || "").split(/\r?\n/).filter((ln) => ln.trim() && !ln.trim().startsWith("#")).length;
}

export function resolveSelectedPromptName() {
  const raw = (state.cfgObj && state.cfgObj.calibration && state.cfgObj.calibration.prompts) || "";
  const trimmed = String(raw).trim().replace(/\\/g, "/");
  if (!trimmed) {
    const def = state.prompts.find((p) => p.name === "default-64.txt") || state.prompts[0];
    return def ? def.name : "default-64.txt";
  }
  let norm = trimmed;
  if (norm.startsWith("user/prompts/")) norm = "user/" + norm.slice("user/prompts/".length);
  else if (norm.startsWith("prompts/")) norm = norm.slice("prompts/".length);
  const match = state.prompts.find((p) => p.name === norm || p.path === trimmed);
  return match ? match.name : norm;
}

function updatePromptActionButtons() {
  const cur = state.activePromptFile || $("qPromptPreset").value || "";
  const isUser = isUserAsset(cur);
  const saveBtn = $("savePrompt");
  if (saveBtn) {
    saveBtn.textContent = isUser ? "Save" : "Save to user/";
    saveBtn.title = isUser
      ? "Save changes to this user prompt file"
      : "Copy-on-write: saves a copy under user/prompts/ without modifying the built-in preset";
  }
  if ($("renamePrompt")) {
    $("renamePrompt").disabled = !isUser;
    $("renamePrompt").title = isUser ? "Rename this user prompt file" : "Built-in presets are read-only";
  }
  if ($("deletePrompt")) {
    $("deletePrompt").disabled = !isUser;
    $("deletePrompt").title = isUser ? "Delete this user prompt file" : "Built-in presets are read-only";
  }
}

export function renderPromptPresetSelect() {
  const sel = $("qPromptPreset");
  const cur = resolveSelectedPromptName();
  fillGroupedAssetSelect(sel, state.prompts || [], {
    preserveValue: false,
    labelFn: (val, p) => {
      const base = stripUserPrefix(val);
      const tag = val === "default-64.txt" ? " · default" : "";
      return `${base} (${p.count}${tag})`;
    },
  });
  const seen = new Set([...sel.options].map((o) => o.value));
  if (cur && !seen.has(cur)) {
    const custom = document.createElement("option");
    custom.value = cur;
    custom.textContent = `${cur} (custom)`;
    sel.appendChild(custom);
  }
  if (cur) sel.value = cur;
  const item = state.prompts.find((p) => p.name === sel.value);
  $("qPromptMeta").textContent = item
    ? `${item.count} prompts${item.name === "default-64.txt" ? " (default)" : (isUserAsset(item.name) ? " · user" : "")}`
    : "custom file";
  const ro = $("cfgPromptsReadout");
  if (ro) ro.textContent = sel.value || "default-64.txt";
  updatePromptActionButtons();
}

export async function loadPromptPreset(name) {
  if (!name) return;
  let clean = String(name).replace(/\\/g, "/");
  if (clean.startsWith("user/prompts/")) clean = "user/" + clean.slice("user/prompts/".length);
  else if (clean.startsWith("prompts/")) clean = clean.slice("prompts/".length);
  state.activePromptFile = clean;
  $("promptFilePill").textContent = clean;
  updatePromptActionButtons();
  const isKnown = state.prompts.some((p) => p.name === clean);
  if (!isKnown) {
    $("promptText").value = `# External prompt file: ${name}\n# Edit on disk or click Save As to create a copy under user/prompts/.`;
    state.promptDirty = false;
    $("promptDirtyHint").textContent = "";
    $("promptCountPill").textContent = "ext";
    return;
  }
  try {
    const text = await api.getPrompt(clean);
    $("promptText").value = text;
    state.promptDirty = false;
    $("promptDirtyHint").textContent = "";
    $("promptCountPill").textContent = String(countPromptLines(text));
  } catch (err) {
    $("promptText").value = `# Failed to load ${clean}: ${err.message}`;
    $("promptCountPill").textContent = "0";
  }
}

// ---------------------------------------------------------------------------
// Unified Quantize Config Editor (GUI <-> Raw YAML/JSON)
// ---------------------------------------------------------------------------
let loadConfigSeq = 0;
let inspectTimer = null;
let dumpTimer = null;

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

function formatResSummary(resVal, ratiosVal) {
  const resList = parseResolutionInput(resVal) || [1024];
  const ratios = normalizeRatiosClient(ratiosVal);
  const rStr = resList.join(",");
  if (ratios.length === 1 && ratios[0] === "1:1") return `${rStr}px`;
  return `${rStr}px (${ratios.join(", ")})`;
}

function renderRatioChipsAndPreview(s) {
  renderRatioChipsControl($("cfgRatioChips"), $("cfgBucketPreview"), {
    ratios: s.effCal && s.effCal.aspect_ratios,
    resolution: s.effCal && s.effCal.resolution,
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
    const resStr = formatResSummary(s.effCal.resolution, s.effCal.aspect_ratios);
    sumEl.textContent = `${s.effCal.steps} steps · ${resStr} · cfg ${s.effCal.cfg}${pStr}`;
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
  if (!state.cfgDumpPending || !state.cfgObj) return;
  state.cfgDumpPending = false;
  const seq = loadConfigSeq;
  const name = $("config").value || "config.yaml";
  const fmt = name.toLowerCase().endsWith(".json") ? "json" : "yaml";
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
  else if (info.needs_comfyui) pills.push(`<span class="pill warn">no calibration.clip</span>`);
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
  const hasClip = Boolean(calRaw.clip && calRaw.clip.path);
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

function _policyCap(policy) {
  const caps = (state.schema && state.schema.format_capabilities) || {};
  return caps[policy] || null;
}

function _optInt(opts, key, defVal) {
  const raw = opts && opts[key];
  if (raw === undefined || raw === null || raw === "") return defVal;
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) && n > 0 ? n : defVal;
}

function policyFitGroupSize(policy, opts) {
  const cap = _policyCap(policy);
  const spec = cap && cap.fit_group;
  if (!spec || typeof spec !== "object") return null;
  const o = opts || {};
  if (typeof spec.when === "string") {
    const active = Object.prototype.hasOwnProperty.call(o, spec.when)
      ? Boolean(o[spec.when])
      : Boolean(spec.when_default ?? true);
    return active ? Number(spec.size) : null;
  }
  if (typeof spec.opt === "string") return _optInt(o, spec.opt, Number(spec.default));
  return null;
}

function policySupportsRefit(policy, opts) {
  const cap = _policyCap(policy);
  if (!cap) return false;
  const spec = cap.refit_channel;
  if (typeof spec === "boolean") return spec;
  if (spec && typeof spec === "object" && typeof spec.when === "string") {
    const o = opts || {};
    return Object.prototype.hasOwnProperty.call(o, spec.when)
      ? Boolean(o[spec.when])
      : Boolean(spec.when_default ?? true);
  }
  return false;
}

function policyBlockLimit(policy, opts) {
  const cap = _policyCap(policy);
  if (!cap) return null;
  const spec = cap.block_limit;
  if (typeof spec === "number") return spec;
  if (spec && typeof spec === "object" && typeof spec.opt === "string") {
    return _optInt(opts || {}, spec.opt, Number(spec.default));
  }
  return null;
}

function uniqueOrdered(arr) {
  return [...new Set(arr)];
}

export function computeConfigFallbacks(s) {
  const raw = s.raw || {};
  const special = new Set((state.schema && state.schema.special_policies) || ["keep", "drop", "error"]);
  const rules = Array.isArray(raw.rules) ? raw.rules : [];
  const entries = [];
  rules.forEach((r, idx) => {
    if (!r || typeof r !== "object") return;
    const pol = String(r.policy || "");
    if (!pol || special.has(pol) || !_policyCap(pol)) return;
    entries.push({
      idx,
      policy: pol,
      algorithm: String(r.algorithm || s.effAlgo || "rtn"),
      options: (r.options && typeof r.options === "object") ? r.options : {},
    });
  });
  const defPol = String(raw.default || "keep");
  if (!special.has(defPol) && _policyCap(defPol)) {
    entries.push({ idx: null, policy: defPol, algorithm: String(s.effAlgo || "rtn"), options: {} });
  }

  const ptqEntries = entries.filter((e) => e.algorithm !== "rtn");
  const rtnEntries = entries.filter((e) => e.algorithm === "rtn");
  const fitGroupPolicies = uniqueOrdered(ptqEntries.filter((e) => policyFitGroupSize(e.policy, e.options) !== null).map((e) => e.policy));
  const noFitGroupPolicies = uniqueOrdered(ptqEntries.filter((e) => policyFitGroupSize(e.policy, e.options) === null).map((e) => e.policy));
  const refitSupportedPolicies = uniqueOrdered(ptqEntries.filter((e) => policySupportsRefit(e.policy, e.options)).map((e) => e.policy));
  const refitUnsupportedPolicies = uniqueOrdered(ptqEntries.filter((e) => !policySupportsRefit(e.policy, e.options)).map((e) => e.policy));

  const advisories = [];
  const ignoredGs = entries
    .filter((e) => e.policy === "int8_tensorwise" && e.idx !== null && e.options.convrot === false && Object.prototype.hasOwnProperty.call(e.options, "convrot_groupsize"))
    .map((e) => e.idx);
  if (ignoredGs.length) {
    advisories.push({
      code: "convrot_groupsize_ignored",
      field: "rule_opt",
      rule_indices: ignoredGs,
      scope: ignoredGs.length === entries.length ? "all" : "partial",
      fallback: "ignored (convrot: false)",
      policies: ["int8_tensorwise"],
      message: `rule ${ignoredGs.map((i) => `#${i + 1}`).join(", ")} (int8_tensorwise): convrot_groupsize is ignored while convrot=false`,
    });
  }

  const ignored46 = entries
    .filter((e) => e.policy === "nvfp4" && e.idx !== null && e.options.scale_sweep === false && e.options.four_over_six === true)
    .map((e) => e.idx);
  if (ignored46.length) {
    advisories.push({
      code: "nvfp4_four_over_six_requires_sweep",
      field: "rule_opt",
      rule_indices: ignored46,
      scope: ignored46.length === entries.length ? "all" : "partial",
      fallback: "fallback: four_over_six=false (448)",
      policies: ["nvfp4"],
      message: `rule ${ignored46.map((i) => `#${i + 1}`).join(", ")} (nvfp4): four_over_six=true requires scale_sweep=true -> fallback: four_over_six=false (448)`,
    });
  }

  const cal = s.effCal || {};
  if (Boolean(cal.rtn_frozen) && !rtnEntries.length && ptqEntries.length) {
    advisories.push({
      code: "rtn_frozen_ignored",
      field: "rtn_frozen",
      scope: "all",
      fallback: "ignored (non-RTN)",
      policies: uniqueOrdered(ptqEntries.map((e) => e.policy)),
      message: "ptq.rtn_frozen=true only applies to algorithm=rtn (ignored for PTQ rules)",
    });
  }

  if (ptqEntries.length) {
    const ao = cal.actorder === "group" ? "group" : Boolean(cal.actorder);
    if (ao === "group" && noFitGroupPolicies.length) {
      advisories.push({
        code: "actorder_group_fallback",
        field: "actorder",
        scope: fitGroupPolicies.length ? "partial" : "all",
        fallback: fitGroupPolicies.length ? "partial fallback: true" : "fallback: true",
        policies: noFitGroupPolicies,
        message: fitGroupPolicies.length
          ? `ptq.actorder='group' -> group-preserving on ${fitGroupPolicies.join(", ")}; fallback: true (global) on ${noFitGroupPolicies.join(", ")}`
          : `ptq.actorder='group' -> fallback: true (global) on ${noFitGroupPolicies.join(", ")} (no active on-the-fly fit_group)`,
      });
    } else if (ao === true && fitGroupPolicies.length) {
      advisories.push({
        code: "actorder_disables_fit_group",
        field: "actorder",
        scope: noFitGroupPolicies.length ? "partial" : "all",
        fallback: "fit_group: off",
        policies: fitGroupPolicies,
        message: `ptq.actorder=true disables on-the-fly fit_group on ${fitGroupPolicies.join(", ")} (use actorder: 'group' to keep fit_group active)`,
      });
    }

    const refit = cal.refit_channel;
    if (refit && refit !== "false") {
      const refitLbl = refit === true ? "ls" : String(refit);
      if (refitUnsupportedPolicies.length) {
        advisories.push({
          code: "refit_channel_unsupported",
          field: "refit_channel",
          scope: refitSupportedPolicies.length ? "partial" : "all",
          fallback: refitSupportedPolicies.length ? "partial fallback: off" : "fallback: off",
          policies: refitUnsupportedPolicies,
          message: refitSupportedPolicies.length
            ? `ptq.refit_channel=${refitLbl} -> applied on ${refitSupportedPolicies.join(", ")}; fallback: off on ${refitUnsupportedPolicies.join(", ")}`
            : `ptq.refit_channel=${refitLbl} -> fallback: off (ignored on ${refitUnsupportedPolicies.join(", ")}: no per-channel scale)`,
        });
      }
    }

    const block = Number.parseInt(cal.block ?? 128, 10) || 128;
    const carry = Boolean(cal.carry ?? true);
    const ldlqEntries = ptqEntries.filter((e) => e.algorithm === "ldlq");
    const gptqEntries = ptqEntries.filter((e) => e.algorithm === "gptq" || e.algorithm === "gptaq");

    if (!carry && ldlqEntries.length) {
      advisories.push({
        code: "carry_ignored_ldlq",
        field: "carry",
        scope: gptqEntries.length ? "partial" : "all",
        fallback: "fallback: carry=true (ldlq)",
        policies: uniqueOrdered(ldlqEntries.map((e) => e.policy)),
        message: "ptq.carry=false is ignored by ldlq (LDLQ always propagates error globally)",
      });
    }
    if (!carry && gptqEntries.length) {
      const capped = [];
      for (const e of gptqEntries) {
        const lim = policyBlockLimit(e.policy, e.options);
        if (lim !== null && block > lim) capped.push([e.policy, lim]);
      }
      if (capped.length) {
        const capPols = uniqueOrdered(capped.map(([p]) => p));
        const minLim = Math.min(...capped.map(([, l]) => l));
        const limsStr = [...new Set(capped.map(([, l]) => l))].sort((a, b) => a - b).join("/");
        advisories.push({
          code: "block_capped",
          field: "block",
          scope: capped.length === gptqEntries.length ? "all" : "partial",
          fallback: `fallback: block=${minLim}`,
          policies: capPols,
          message: `ptq.block=${block} -> capped to ${limsStr} on ${capPols.join(", ")} (carry=false stays inside one scale group)`,
        });
      }
    }

    const tritonPols = [];
    let tritonReason = "";
    for (const e of ptqEntries) {
      const fg = ao === true ? null : policyFitGroupSize(e.policy, e.options);
      if (fg !== null) {
        if (fg > 128) {
          tritonPols.push(e.policy);
          if (!tritonReason) tritonReason = `group_size=${fg} > 128`;
        }
      } else {
        const lim = policyBlockLimit(e.policy, e.options);
        const effB = (!carry && (e.algorithm === "gptq" || e.algorithm === "gptaq") && lim !== null)
          ? Math.min(block, lim) : block;
        if (effB > 128) {
          tritonPols.push(e.policy);
          if (!tritonReason) tritonReason = `ptq.block=${effB} > 128`;
        }
      }
    }
    if (tritonPols.length) {
      const uPols = uniqueOrdered(tritonPols);
      advisories.push({
        code: "block_triton_fallback",
        field: "block",
        scope: uPols.length === ptqEntries.length ? "all" : "partial",
        fallback: "fallback: PyTorch loop",
        policies: uPols,
        message: `${tritonReason} exceeds fused Triton kernel limit (<=128) on ${uPols.join(", ")} -> fallback: PyTorch column loop (slower)`,
      });
    }

    const gptaqEntries = ptqEntries.filter((e) => e.algorithm === "gptaq");
    if (gptaqEntries.length) {
      const alpha = cal.alpha === undefined || cal.alpha === null || cal.alpha === "" ? 0.25 : Number(cal.alpha);
      if (Number.isFinite(alpha) && alpha === 0) {
        advisories.push({
          code: "gptaq_alpha_zero",
          field: "gptaq",
          scope: gptaqEntries.length === ptqEntries.length ? "all" : "partial",
          fallback: "fallback: gptq",
          policies: uniqueOrdered(gptaqEntries.map((e) => e.policy)),
          message: "gptaq.alpha=0.0 skips asymmetric target shift -> fallback: plain GPTQ",
        });
      }
    }
  }

  return {
    ptqEntries,
    fitGroupPolicies,
    noFitGroupPolicies,
    refitSupportedPolicies,
    refitUnsupportedPolicies,
    advisories,
  };
}

const SHRINKAGE_PRESETS = [
  { value: "", label: "0.0", tag: "off (default)" },
  { value: "0.05", label: "0.05", tag: "light" },
  { value: "0.1", label: "0.1", tag: "moderate" },
  { value: "0.15", label: "0.15", tag: "4-bit / OOD" },
  { value: "0.2", label: "0.2", tag: "heavy" },
  { value: "auto", label: "auto", tag: "OAS per-block" },
];

function renderShrinkageMenu() {
  const menu = $("cfgShrinkageMenu");
  const inp = $("cfgShrinkage");
  if (!menu || !inp) return;
  const cur = (inp.value || "").trim().toLowerCase();
  const isZero = cur === "" || cur === "0" || cur === "0.0";
  const curNum = !isZero && cur !== "auto" ? parseFloat(cur) : NaN;
  menu.innerHTML = SHRINKAGE_PRESETS.map((it) => {
    let active = false;
    if (it.value === "") active = isZero;
    else if (it.value === "auto") active = cur === "auto";
    else if (Number.isFinite(curNum)) active = Math.abs(curNum - parseFloat(it.value)) < 1e-9;
    return `<button type="button" class="combo-opt${active ? " active" : ""}" data-sh-pick="${esc(it.value)}">` +
      `<span>${esc(it.label)}</span><span class="hint">${esc(it.tag)}</span></button>`;
  }).join("");
  menu.querySelectorAll("[data-sh-pick]").forEach((btn) => {
    btn.addEventListener("click", () => {
      inp.value = btn.dataset.shPick;
      menu.classList.add("hidden");
      applyCfgGuiToObj({ rerenderGui: false });
      renderConfigFallbacks(getEditorCfgSummary());
    });
  });
}

function renderConfigFallbacks(s) {
  const fb = computeConfigFallbacks(s);
  const aoSel = $("cfgActorder");
  const aoFb = $("cfgActorderFb");
  const shEl = $("cfgShrinkage");
  const shFb = $("cfgShrinkageFb");
  const refSel = $("cfgRefit");
  const refFb = $("cfgRefitFb");
  const blkEl = $("cfgBlock");
  const blkFb = $("cfgBlockCarryFb");
  const gptaqFb = $("cfgGptaqFb");
  const banner = $("qCfgFallbackBox");

  if (aoSel) aoSel.classList.remove("field-has-fb");
  if (shEl) shEl.classList.remove("field-has-fb");
  if (refSel) refSel.classList.remove("field-has-fb");
  if (blkEl) blkEl.classList.remove("field-has-fb");

  if (s.needsCal && s.isPtq && aoSel && aoFb) {
    const aoVal = aoSel.value;
    const optGroup = [...aoSel.options].find((o) => o.value === "group");
    if (optGroup) {
      if (fb.ptqEntries.length && !fb.fitGroupPolicies.length) {
        optGroup.textContent = "group (fallback: true)";
        optGroup.disabled = aoVal !== "group";
      } else if (fb.fitGroupPolicies.length && fb.noFitGroupPolicies.length) {
        optGroup.textContent = "group (fit + fallback: true)";
        optGroup.disabled = false;
      } else {
        optGroup.textContent = "group (group-preserving + fit)";
        optGroup.disabled = false;
      }
    }
    const aoAdv = fb.advisories.find((a) => a.field === "actorder");
    if (aoAdv) {
      aoFb.textContent = aoAdv.code === "actorder_group_fallback"
        ? `${aoAdv.fallback} (${aoAdv.policies.join(", ")})`
        : `${aoAdv.fallback} (${aoAdv.policies.join(", ")} · use group)`;
      aoFb.title = aoAdv.message;
      aoFb.className = "field-fb";
      aoSel.classList.add("field-has-fb");
    } else {
      aoFb.className = "field-fb hidden";
      aoFb.textContent = "";
    }
  } else if (aoFb) {
    aoFb.className = "field-fb hidden";
  }

  const shBtn = $("cfgShrinkageDropBtn");
  if (s.needsCal && s.isPtq && shEl && shFb) {
    const isDiagGlobal = s.effMode === "global"
      && String(s.effCal.hessian_block ?? "").trim().toLowerCase() === "diag";
    shEl.disabled = isDiagGlobal;
    if (shBtn) shBtn.disabled = isDiagGlobal;
    if (isDiagGlobal) {
      $("cfgShrinkageMenu")?.classList.add("hidden");
      shFb.textContent = "disabled on diag (0 off-diagonal)";
      shFb.title = "DiagHessian has zero off-diagonal entries, so hessian_shrinkage is ignored.";
      shFb.className = "field-fb muted";
    } else {
      shFb.className = "field-fb hidden";
      shFb.textContent = "";
    }
  } else {
    if (shEl) shEl.disabled = false;
    if (shBtn) shBtn.disabled = false;
    if (shFb) shFb.className = "field-fb hidden";
  }

  if (s.needsCal && s.isPtq && refSel && refFb) {
    const refVal = refSel.value;
    const noRefitSupport = fb.ptqEntries.length > 0 && fb.refitSupportedPolicies.length === 0;
    const optOff = [...refSel.options].find((o) => o.value === "false");
    if (optOff) {
      optOff.textContent = noRefitSupport ? "off (unsupported · fallback: off)" : "off";
    }
    const refAdv = fb.advisories.find((a) => a.field === "refit_channel");
    if (noRefitSupport && refVal === "false") {
      refSel.disabled = true;
      refFb.textContent = `fallback: off (${fb.refitUnsupportedPolicies.join(", ")})`;
      refFb.title = `refit_channel requires per-channel scale (not supported on ${fb.refitUnsupportedPolicies.join(", ")})`;
      refFb.className = "field-fb muted";
    } else {
      refSel.disabled = false;
      if (refAdv) {
        refFb.textContent = `${refAdv.fallback} (${refAdv.policies.join(", ")})`;
        refFb.title = refAdv.message;
        refFb.className = "field-fb";
        refSel.classList.add("field-has-fb");
      } else {
        refFb.className = "field-fb hidden";
        refFb.textContent = "";
      }
    }
  } else if (refFb) {
    refFb.className = "field-fb hidden";
  }

  if (s.needsCal && s.isPtq && blkFb) {
    const blkAdvs = fb.advisories.filter((a) => a.field === "block" || a.field === "carry");
    if (blkAdvs.length) {
      blkFb.textContent = blkAdvs.map((a) => a.fallback).join(" · ");
      blkFb.title = blkAdvs.map((a) => a.message).join("\n");
      blkFb.className = "field-fb";
      if (blkEl && blkAdvs.some((a) => a.field === "block")) blkEl.classList.add("field-has-fb");
    } else {
      blkFb.className = "field-fb hidden";
      blkFb.textContent = "";
    }
  } else if (blkFb) {
    blkFb.className = "field-fb hidden";
  }

  if (s.needsCal && s.isGptaq && gptaqFb) {
    const gAdv = fb.advisories.find((a) => a.field === "gptaq");
    if (gAdv) {
      gptaqFb.textContent = `${gAdv.fallback} (alpha=0 skips shift)`;
      gptaqFb.title = gAdv.message;
      gptaqFb.className = "field-fb";
    } else {
      gptaqFb.className = "field-fb hidden";
      gptaqFb.textContent = "";
    }
  } else if (gptaqFb) {
    gptaqFb.className = "field-fb hidden";
  }

  if (banner) {
    if (fb.advisories.length) {
      banner.classList.remove("hidden");
      banner.innerHTML =
        `<div class="fb-head">⚠ Active fallbacks (${fb.advisories.length})</div>` +
        `<ul>` + fb.advisories.map((a) => `<li>${esc(a.message)}</li>`).join("") + `</ul>`;
    } else {
      banner.classList.add("hidden");
      banner.innerHTML = "";
    }
  }
  return fb;
}

export function renderConfigGui() {
  const raw = state.cfgObj;
  const rulesBox = $("qCfgRules");
  if (!raw) {
    rulesBox.innerHTML = `<div class="muted">Fix syntax errors in Raw mode to edit visually.</div>`;
    return;
  }
  const s = effectiveQuantizeState();
  const schema = state.schema || {};
  const cat = schema.catalog || {};
  const specialPolicies = schema.special_policies || ["keep", "drop", "error"];
  const policies = [...specialPolicies, ...(cat.policies || [])];
  const scales = cat.scales || ["amax", "mse", "percentile", "none"];
  const algos = cat.algorithms || ["rtn", "gptq", "ldlq", "gptaq"];
  const fmtOpts = schema.format_options || {};
  const hasComfy = Boolean(state.env && state.env.comfyui);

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
  $("cfgRegex").checked = Boolean(raw.regex);
  $("effectiveAlgoPill").textContent = s.effAlgo + (s.needsCal ? ` · ${s.effMode}` : "");

  const rules = Array.isArray(raw.rules) ? raw.rules : [];
  $("cfgRuleCount").textContent = `${rules.length} rule${rules.length === 1 ? "" : "s"}`;
  if (!rules.length) {
    rulesBox.innerHTML = `<div class="muted">No rules — click <strong>+ Add Rule</strong> to select layers.</div>`;
  } else {
    rulesBox.innerHTML = rules.map((r, idx) => {
      const matchStr = Array.isArray(r.match)
        ? r.match.map((m) => (m === "" ? '""' : m)).join(", ")
        : "";
      const pol = String(r.policy || "keep");
      const unknownPol = !policies.includes(pol);
      const polOpts = (unknownPol ? [pol, ...policies] : policies)
        .map((p) => `<option value="${esc(p)}"${p === pol ? " selected" : ""}>${esc(p)}${p === pol && unknownPol ? " (unknown!)" : ""}</option>`)
        .join("");
      const cap = _policyCap(pol);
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
            const presets = [["false", "off"], ["true", "auto (1.0×)"], ["1.1", "1.1×"], ["1.25", "1.25×"], ["1.5", "1.5×"]];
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
  }

  const calCard = $("qCfgCalibCard");
  calCard.classList.toggle("hidden", !s.needsCal);
  // Always sync calibration DOM controls (even while hidden for RTN presets) so
  // stale CLIP/VAE/sampling values from a previously loaded preset cannot linger
  // in the hidden form and leak when switching to a PTQ algorithm or refreshing models.
  const cal = (raw.calibration && typeof raw.calibration === "object") ? raw.calibration : {};

  fillNamedFileSelect($("cfgClipPath"), state.clips, cal.clip && cal.clip.path ? cal.clip.path : "", "(none)");
  fillNamedFileSelect($("cfgClipType"), (schema.clip_types || []), (cal.clip && cal.clip.type) || "", "(auto / default)");
  fillNamedFileSelect($("cfgVaePath"), state.vaes, cal.vae && cal.vae.path ? cal.vae.path : "", "(none)");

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
    if (rawSh === "auto") {
      $("cfgShrinkage").value = "auto";
    } else {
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
  $("cfgSeed").value = s.effCal.seed ?? "";
  $("cfgMaxPrompts").value = s.effCal.max_prompts ?? "";
  $("cfgMaxRamGb").value = s.effCal.max_ram_gb ?? "";
  $("cfgNegative").value = s.effCal.negative ?? "";

  if (s.needsCal) {
    updatePromptCountDisplays();
    renderRatioChipsAndPreview(s);

    $("cfgGlobalFields").classList.toggle("hidden", s.effMode !== "global");
    $("cfgSeqFields").classList.toggle("hidden", s.effMode !== "sequential");
    $("cfgPtqFields").classList.toggle("hidden", !s.isPtq);
    const hasBlockAlgo = s.effAlgo === "gptq" || s.effAlgo === "gptaq"
      || rules.some((r) => r && (r.algorithm === "gptq" || r.algorithm === "gptaq"));
    $("cfgBlockCarryWrap").classList.toggle("hidden", !hasBlockAlgo);
    $("cfgGptaqFields").classList.toggle("hidden", !s.isGptaq);
    $("cfgAwqFields").classList.toggle("hidden", !s.usesAwq);
  }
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
    raw.scope = scopeStr.split(",").map((p) => {
      const t = p.trim();
      return (t === '""' || t === "''") ? "" : t;
    });
  } else {
    delete raw.scope;
  }
  if ($("cfgRegex").checked) raw.regex = true; else delete raw.regex;

  const hasGptaqRule = Array.isArray(raw.rules) && raw.rules.some((r) => r && r.algorithm === "gptaq");
  if (raw.algorithm === "gptaq" || hasGptaqRule) {
    if (!raw.calibration || typeof raw.calibration !== "object") raw.calibration = {};
    raw.calibration.mode = "sequential";
    if (raw.calibration.global) delete raw.calibration.global;
  }

  const s = effectiveQuantizeState();
  // Only read calibration inputs when the calibration card was already rendered;
  // when switching from RTN to a calibrated algorithm, let renderConfigGui()
  // populate defaults first instead of scraping uninitialized hidden DOM controls.
  if (s.needsCal && wasCalVisible) {
    if (!raw.calibration || typeof raw.calibration !== "object") raw.calibration = {};
    const cal = raw.calibration;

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
      const awqDefs = defs.awq || { alpha_step: 0.1, tokens_per_step: 128, max_calls: 16 };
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
    setCal("seed", optInt("cfgSeed"), defs.seed ?? 39);
    setCal("max_prompts", optInt("cfgMaxPrompts"), null);
    setCal("max_ram_gb", optFloat("cfgMaxRamGb"), defs.max_ram_gb ?? 8);
    const negVal = $("cfgNegative").value;
    const negDef = defs.negative ?? "";
    if (negVal === negDef) delete cal.negative;
    else cal.negative = negVal;
    updatePromptCountDisplays();
    renderRatioChipsAndPreview(effectiveQuantizeState());
    if (!Object.keys(cal).length) delete raw.calibration;
  }

  commitCfgGuiChange({ rerenderGui });
}

// ---------------------------------------------------------------------------
// Quantize Payload, Pre-flight, Preview, Validate & Run
// ---------------------------------------------------------------------------
function computeAutoDst(s) {
  const m = state.models.find((it) => it.path === state.qSelectedModel);
  const cfg = ($("config").value || "").replace(/\.(yaml|yml|json)$/i, "").split("/").pop();
  const base = m ? m.name.replace(/\.safetensors$/i, "").split("/").pop() : "model";
  return `quantized/${base}-${cfg || s.effAlgo}.safetensors`;
}

function normalizeDstInput(raw, fallback) {
  const s = (raw || "").trim() || fallback || "";
  if (!s) return "";
  return s.toLowerCase().endsWith(".safetensors") ? s : s + ".safetensors";
}

function buildQuantizeFlags() {
  return {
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
}

function quantizePayload() {
  const s = effectiveQuantizeState();
  const srcs = state.qSelectedModel ? [state.qSelectedModel] : [];
  const dst = normalizeDstInput($("dst").value, computeAutoDst(s));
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
    if (!isCalOnly && !normalizeDstInput($("dst").value, computeAutoDst(s))) {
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
    const diffLine = closest
      ? `Nearest (${esc(closest.file)}): ${esc((closest.diffs || []).join(" · "))}`
      : (res.same_model_count ? `${res.same_model_count} other bundle(s) for this model` : "No cached bundle for this model yet");
    box.className = "hess-hit-box miss";
    box.innerHTML =
      `<div class="hess-hit-head"><span>○ Cache Miss (0/${res.total_prompts}p · key ${esc(res.settings_key || "")})</span>${manageBtn}</div>` +
      `<div class="hess-hit-sub">${diffLine}</div>`;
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

  const autoDst = computeAutoDst(s);
  $("dst").placeholder = autoDst;
  const typedDst = $("dst").value.trim();
  if (!typedDst) $("dstAutoHint").textContent = "using auto name";
  else if (!typedDst.toLowerCase().endsWith(".safetensors")) $("dstAutoHint").textContent = "will append .safetensors";
  else $("dstAutoHint").textContent = "custom path";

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
// Event Wiring
// ---------------------------------------------------------------------------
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

  $("cfgFilter")?.addEventListener("input", () => renderConfigSelect({ preserveValue: true }));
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
  $("saveCfg").addEventListener("click", async () => {
    const saveBtn = $("saveCfg");
    state.qSaving = true;
    saveBtn.disabled = true;
    saveBtn.textContent = "Saving…";
    updateQuantizeUI();
    try {
      await flushConfigDump();
      const res = await api.saveConfig($("config").value, $("configText").value);
      state.cfgDirty = false;
      $("cfgDirtyHint").textContent = "saved";
      state.configs = await api.listFiles("config");
      renderConfigSelect({ selectName: res.name });
      appendLog("quantize", `saved ${res.path}`, "ok");
      if (res.folders_changed) await hooks.loadModels();
      await inspectConfigText(res.name, $("configText").value, { syncGui: true });
    } catch (err) {
      showErrorModal({ title: "Save config failed", errors: [err.message] });
    } finally {
      state.qSaving = false;
      saveBtn.disabled = false;
      updateQuantizeUI();
    }
  });
  $("saveAsCfg").addEventListener("click", async () => {
    await flushConfigDump();
    const suggested = stripUserPrefix($("config").value || "custom.yaml");
    const name = window.prompt("Save config under user/configs/ as (.yaml / .json):", suggested);
    if (!name) return;
    const btn = $("saveAsCfg");
    state.qSaving = true;
    btn.disabled = true;
    btn.textContent = "Saving…";
    updateQuantizeUI();
    try {
      const res = await api.saveConfig(name.trim(), $("configText").value);
      state.cfgDirty = false;
      $("cfgDirtyHint").textContent = "saved";
      state.configs = await api.listFiles("config");
      renderConfigSelect({ selectName: res.name });
      appendLog("quantize", `saved ${res.path}`, "ok");
      if (res.folders_changed) await hooks.loadModels();
      await inspectConfigText(res.name, $("configText").value, { syncGui: true });
    } catch (err) {
      showErrorModal({ title: "Save As failed", errors: [err.message] });
    } finally {
      state.qSaving = false;
      btn.disabled = false;
      btn.textContent = "Save As";
      updateQuantizeUI();
    }
  });
  $("renameCfg").addEventListener("click", async () => {
    const cur = $("config").value;
    if (!isUserAsset(cur)) return;
    const next = window.prompt("Rename user config to (.yaml / .json):", stripUserPrefix(cur));
    if (!next || next.trim() === stripUserPrefix(cur)) return;
    const btn = $("renameCfg");
    state.qSaving = true;
    btn.disabled = true;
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
    const btn = $("deleteCfg");
    state.qSaving = true;
    btn.disabled = true;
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

  $("cfgAddRule").addEventListener("click", () => {
    if (!state.cfgObj) state.cfgObj = { default: "keep", scale: "amax", algorithm: "rtn", rules: [] };
    if (!Array.isArray(state.cfgObj.rules)) state.cfgObj.rules = [];
    state.cfgObj.rules.push({ match: [""], policy: "int8_tensorwise" });
    commitCfgGuiChange({ rerenderGui: true });
  });
  $("openHessiansBtn").addEventListener("click", openHessianModal);
  $("cfgClipRecipeTip").addEventListener("click", () => $("cfgRecipeBox").classList.toggle("hidden"));

  for (const id of ["cfgAlgorithm", "cfgScale", "cfgCalMode", "cfgDefault"]) {
    $(id).addEventListener("change", () => applyCfgGuiToObj({ rerenderGui: true }));
  }
  $("cfgClipPath").addEventListener("change", () => {
    if (!$("cfgClipPath").value.trim()) $("cfgClipType").value = "";
    applyCfgGuiToObj({ rerenderGui: false });
  });
  for (const id of [
    "cfgDowncast", "cfgContainer", "cfgScope", "cfgRegex",
    "cfgClipType", "cfgVaePath", "cfgComputeDtype",
    "cfgHessianDir", "cfgHessianDtype", "cfgGroups", "cfgPerBlock",
    "cfgActorder", "cfgDamp", "cfgRefit", "cfgBlock", "cfgCarry",
    "cfgAlpha", "cfgTrust", "cfgAwqStep", "cfgAwqTokens", "cfgAwqCalls",
    "cfgSteps", "cfgRes", "cfgCfg", "cfgSampler", "cfgScheduler", "cfgSeed",
    "cfgMaxPrompts", "cfgMaxRamGb", "cfgNegative",
  ]) {
    $(id).addEventListener("change", () => applyCfgGuiToObj({ rerenderGui: false }));
  }
  $("cfgHessianBlock")?.addEventListener("change", () => {
    applyCfgGuiToObj({ rerenderGui: false });
    renderConfigFallbacks(getEditorCfgSummary());
  });
  $("cfgShrinkage")?.addEventListener("change", () => {
    applyCfgGuiToObj({ rerenderGui: false });
    renderConfigFallbacks(getEditorCfgSummary());
  });
  $("cfgShrinkageDropBtn")?.addEventListener("click", (e) => {
    e.stopPropagation();
    renderShrinkageMenu();
    $("cfgShrinkageMenu")?.classList.toggle("hidden");
  });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("#cfgShrinkageCombo")) $("cfgShrinkageMenu")?.classList.add("hidden");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") $("cfgShrinkageMenu")?.classList.add("hidden");
  });

  // Calibration Set preset picker + Calibration Prompts Editor
  $("qPromptPreset").addEventListener("change", async () => {
    const picked = $("qPromptPreset").value;
    if (state.cfgObj) {
      if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") {
        state.cfgObj.calibration = {};
      }
      if (picked === "default-64.txt" || !picked) {
        delete state.cfgObj.calibration.prompts;
      } else {
        const found = state.prompts.find((p) => p.name === picked);
        state.cfgObj.calibration.prompts = found ? found.path : picked;
      }
      commitCfgGuiChange({ rerenderGui: false });
    }
    renderPromptPresetSelect();
    await loadPromptPreset(picked);
    updateQuantizeUI();
  });
  $("promptText").addEventListener("input", () => {
    state.promptDirty = true;
    $("promptDirtyHint").textContent = "• unsaved";
    $("promptCountPill").textContent = String(countPromptLines($("promptText").value));
    updateQuantizeUI();
  });
  $("reloadPrompt").addEventListener("click", async () => {
    await loadPromptPreset(state.activePromptFile);
    updateQuantizeUI();
  });
  $("savePrompt").addEventListener("click", async () => {
    const target = state.activePromptFile || "default-64.txt";
    const btn = $("savePrompt");
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      const res = await api.savePrompt(target, $("promptText").value);
      state.promptDirty = false;
      $("promptDirtyHint").textContent = "saved";
      state.prompts = await api.listFiles("prompts");
      state.activePromptFile = res.name;
      $("promptFilePill").textContent = res.name;
      if (state.cfgObj) {
        if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") state.cfgObj.calibration = {};
        state.cfgObj.calibration.prompts = res.path;
        commitCfgGuiChange({ rerenderGui: false });
      }
      renderPromptPresetSelect();
      appendLog("quantize", `saved ${res.path} (${res.count} prompts)`, "ok");
      await inspectConfigText($("config").value, $("configText").value, { syncGui: false });
    } catch (err) {
      showErrorModal({ title: "Save prompt preset failed", errors: [err.message] });
    } finally {
      btn.disabled = false;
      updateQuantizeUI();
    }
  });
  $("saveAsPrompt").addEventListener("click", async () => {
    const suggested = stripUserPrefix(state.activePromptFile || "custom-64.txt");
    const name = window.prompt("Save calibration prompt preset under user/prompts/ as (.txt):", suggested);
    if (!name) return;
    const btn = $("saveAsPrompt");
    btn.disabled = true;
    btn.textContent = "Saving…";
    try {
      const res = await api.savePrompt(name.trim(), $("promptText").value);
      state.promptDirty = false;
      $("promptDirtyHint").textContent = "saved";
      state.prompts = await api.listFiles("prompts");
      state.activePromptFile = res.name;
      $("promptFilePill").textContent = res.name;
      if (state.cfgObj) {
        if (!state.cfgObj.calibration || typeof state.cfgObj.calibration !== "object") state.cfgObj.calibration = {};
        state.cfgObj.calibration.prompts = res.path;
        commitCfgGuiChange({ rerenderGui: false });
      }
      renderPromptPresetSelect();
      appendLog("quantize", `saved ${res.path} (${res.count} prompts)`, "ok");
    } catch (err) {
      showErrorModal({ title: "Save As prompt preset failed", errors: [err.message] });
    } finally {
      btn.disabled = false;
      btn.textContent = "Save As";
      updateQuantizeUI();
    }
  });
  $("renamePrompt").addEventListener("click", async () => {
    const cur = state.activePromptFile || "";
    if (!isUserAsset(cur)) return;
    const next = window.prompt("Rename user prompt file to (.txt):", stripUserPrefix(cur));
    if (!next || next.trim() === stripUserPrefix(cur)) return;
    const btn = $("renamePrompt");
    btn.disabled = true;
    try {
      const res = await api.renameUserFile("prompts", cur, next.trim());
      state.prompts = await api.listFiles("prompts");
      state.activePromptFile = res.name;
      $("promptFilePill").textContent = res.name;
      if (state.cfgObj && state.cfgObj.calibration) {
        state.cfgObj.calibration.prompts = res.path;
        commitCfgGuiChange({ rerenderGui: false });
      }
      renderPromptPresetSelect();
      appendLog("quantize", `renamed ${res.old_name} -> ${res.name}`, "ok");
    } catch (err) {
      showErrorModal({ title: "Rename prompt failed", errors: [err.message] });
    } finally {
      updateQuantizeUI();
    }
  });
  $("deletePrompt").addEventListener("click", async () => {
    const cur = state.activePromptFile || "";
    if (!isUserAsset(cur)) return;
    if (!window.confirm(`Delete user prompt file '${cur}'?`)) return;
    const btn = $("deletePrompt");
    btn.disabled = true;
    try {
      await api.deleteUserFile("prompts", cur);
      state.prompts = await api.listFiles("prompts");
      const fallback = stripUserPrefix(cur);
      const nextName = state.prompts.some((p) => p.name === fallback)
        ? fallback
        : (state.prompts.find((p) => p.name === "default-64.txt")?.name || state.prompts[0]?.name || "");
      if (state.cfgObj && state.cfgObj.calibration) {
        if (!nextName || nextName === "default-64.txt") delete state.cfgObj.calibration.prompts;
        else {
          const item = state.prompts.find((p) => p.name === nextName);
          state.cfgObj.calibration.prompts = item ? item.path : nextName;
        }
        commitCfgGuiChange({ rerenderGui: false });
      }
      renderPromptPresetSelect();
      await loadPromptPreset(nextName);
      appendLog("quantize", `deleted ${cur}`, "ok");
    } catch (err) {
      showErrorModal({ title: "Delete prompt failed", errors: [err.message] });
    } finally {
      updateQuantizeUI();
    }
  });

  const samplingDrawer = $("cfgSamplingDrawer");
  if (samplingDrawer) {
    try {
      const saved = localStorage.getItem(SAMPLING_DRAWER_KEY);
      samplingDrawer.open = saved === null ? true : saved === "1";
    } catch (_) {
      samplingDrawer.open = true;
    }
    samplingDrawer.addEventListener("toggle", () => {
      try {
        localStorage.setItem(SAMPLING_DRAWER_KEY, samplingDrawer.open ? "1" : "0");
      } catch (_) {}
    });
  }

  $("modelFilter").addEventListener("input", renderQuantizeModelList);
  $("refreshModels").addEventListener("click", () => hooks.loadModels({ refresh: true }));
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
