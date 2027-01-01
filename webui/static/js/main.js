/**
 * Top-level WebUI bootstrap: theme, splitters, navigation, env/model loading,
 * Hessian cache env pill, and active-job reconnection on page reload.
 */
import { api } from "../api.js";
import {
  $, appendLog, attachAutocompleteCombo, bindConsoleScroll, esc, fillGroupedAssetSelect,
  fillNamedFileSelect, fillSelectOptions, fmtBytes, hooks, state,
} from "./state.js";
import { initModals, openCompareCacheModal, openHessianModal, showErrorModal } from "./modals.js";
import { reconnectActiveJob } from "./jobs.js";
import {
  initQuantize, loadConfig, openConfigInQuantize, renderConfigBadges,
  renderConfigSelect, renderQuantizeModelList, showConfigEditorMode,
  syncQuantizeAssetMemory, updateQuantizeUI,
} from "./quantize.js";
import {
  loadPromptPreset, renderPromptPresetSelect, resolveSelectedPromptName,
} from "./quantize_prompts.js";
import {
  applyRememberedCompareAssets, handoffFromQuantize, initCompare, loadResultIntoCompare,
  loadSampleSpec, refreshCompareLoaderDetection, renderCompareModelControls,
  restoreSavedCompareRuntime, showSpecEditorMode, updateCompareUI,
} from "./compare.js";
import { initResults, loadCompareRuns, selectCompareRun } from "./results.js";
import { initInspector, refreshInspector, renderInspectorModels } from "./inspector.js";
import { initPatch, openInPatch, refreshPatchBundles, renderPatchModels } from "./patch.js";
import {
  initPlanModal, onPlanJobDone, openAutoPlanModal, refreshPlanBundles, updatePlanUI,
} from "./plan_modal.js";

// ---------------------------------------------------------------------------
// Theme (Dark / Light / System radio)
// ---------------------------------------------------------------------------
const mediaLight = window.matchMedia ? window.matchMedia("(prefers-color-scheme: light)") : null;

function applyThemePref(pref) {
  const mode = ["dark", "light", "system"].includes(pref) ? pref : "system";
  const resolved = mode === "system" ? (mediaLight && mediaLight.matches ? "light" : "dark") : mode;
  document.documentElement.setAttribute("data-theme", resolved);
  const radio = document.querySelector(`.theme-radio input[name="theme"][value="${mode}"]`);
  if (radio) radio.checked = true;
  try { localStorage.setItem("dq_theme", mode); } catch (_) {}
}

function initTheme() {
  let saved = "system";
  try { saved = localStorage.getItem("dq_theme") || "system"; } catch (_) {}
  applyThemePref(saved);
  document.querySelectorAll('.theme-radio input[name="theme"]').forEach((r) => {
    r.addEventListener("change", () => { if (r.checked) applyThemePref(r.value); });
  });
  if (mediaLight && mediaLight.addEventListener) {
    mediaLight.addEventListener("change", () => {
      let cur = "system";
      try { cur = localStorage.getItem("dq_theme") || "system"; } catch (_) {}
      if (cur === "system") applyThemePref("system");
    });
  }
}

// ---------------------------------------------------------------------------
// Collapsible Sidebar
// ---------------------------------------------------------------------------
const SIDEBAR_COLLAPSED_KEY = "dq_sidebar_collapsed";

function applySidebarCollapsed(collapsed) {
  const nav = $("sidebar");
  const btn = $("sidebarToggle");
  if (!nav || !btn) return;
  const isCol = Boolean(collapsed);
  nav.classList.toggle("collapsed", isCol);
  btn.textContent = isCol ? "»" : "«";
  btn.title = isCol ? "Expand sidebar" : "Collapse sidebar";
  btn.setAttribute("aria-label", btn.title);
  btn.setAttribute("aria-expanded", String(!isCol));
  try { localStorage.setItem(SIDEBAR_COLLAPSED_KEY, isCol ? "1" : "0"); } catch (_) {}
}

function initSidebar() {
  let saved = false;
  try { saved = localStorage.getItem(SIDEBAR_COLLAPSED_KEY) === "1"; } catch (_) {}
  applySidebarCollapsed(saved);
  $("sidebarToggle")?.addEventListener("click", () => {
    const next = !$("sidebar").classList.contains("collapsed");
    applySidebarCollapsed(next);
  });
}

// ---------------------------------------------------------------------------
// Draggable Splitters (single CSS-driven width/min-width for every .pane-left)
// ---------------------------------------------------------------------------
function initSplitters() {
  const rootStyle = getComputedStyle(document.documentElement);
  const defaultWidth = parseInt(rootStyle.getPropertyValue("--pane-left-w"), 10) || 360;
  const minW = parseInt(rootStyle.getPropertyValue("--pane-left-min"), 10) || 300;

  document.querySelectorAll(".splitter[data-target]").forEach((bar) => {
    const target = $(bar.dataset.target);
    const storageKey = bar.dataset.key;
    if (!target) return;
    try {
      const saved = Number(localStorage.getItem(storageKey));
      if (Number.isFinite(saved) && saved >= minW && saved <= 900) {
        target.style.width = `${saved}px`;
      }
    } catch (_) {}

    let dragging = false;
    let startX = 0;
    let startW = 0;
    bar.addEventListener("pointerdown", (e) => {
      dragging = true;
      startX = e.clientX;
      startW = target.getBoundingClientRect().width;
      bar.classList.add("dragging");
      bar.setPointerCapture(e.pointerId);
    });
    bar.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const maxW = Math.max(minW + 120, Math.round(window.innerWidth * 0.55));
      const next = Math.max(minW, Math.min(maxW, Math.round(startW + (e.clientX - startX))));
      target.style.width = `${next}px`;
    });
    const finish = () => {
      if (!dragging) return;
      dragging = false;
      bar.classList.remove("dragging");
      try { localStorage.setItem(storageKey, String(Math.round(target.getBoundingClientRect().width))); } catch (_) {}
    };
    bar.addEventListener("pointerup", finish);
    bar.addEventListener("pointercancel", finish);
    bar.addEventListener("dblclick", () => {
      target.style.width = `${defaultWidth}px`;
      try { localStorage.removeItem(storageKey); } catch (_) {}
    });
  });
}

// ---------------------------------------------------------------------------
// Navigation & Tabs
// ---------------------------------------------------------------------------
function showView(name) {
  if (state.view === "results" && name !== "results") {
    hooks.pauseABPlayback();
  }
  state.view = name;
  for (const v of ["quantize", "compare", "results", "inspector", "patch"]) {
    const id = "view" + v[0].toUpperCase() + v.slice(1);
    const navId = "nav" + v[0].toUpperCase() + v.slice(1);
    $(id).classList.toggle("active", v === name);
    $(navId).classList.toggle("active", v === name);
  }
  if (name === "inspector") refreshInspector();
  if (name === "patch") refreshPatchBundles();
  if (name === "results") {
    if (!state.runs.length) {
      loadCompareRuns().then(() => {
        if (!state.selectedRun && state.runs.length) selectCompareRun(state.runs[0].name);
      });
    } else if (!state.selectedRun) {
      selectCompareRun(state.runs[0].name);
    }
  }
}

function showQuantizeRightTab(tab) {
  state.qRightTab = (tab === "output" || tab === "prompts") ? tab : "editor";
  $("qTabEditor").classList.toggle("active", state.qRightTab === "editor");
  $("qTabPrompts").classList.toggle("active", state.qRightTab === "prompts");
  $("qTabOutput").classList.toggle("active", state.qRightTab === "output");
  $("qPanelEditor").classList.toggle("active", state.qRightTab === "editor");
  $("qPanelPrompts").classList.toggle("active", state.qRightTab === "prompts");
  $("qPanelOutput").classList.toggle("active", state.qRightTab === "output");
  $("qEditorActions").classList.toggle("hidden", state.qRightTab !== "editor");
  $("qPromptsActions").classList.toggle("hidden", state.qRightTab !== "prompts");
}

function showCompareRightTab(tab) {
  state.cmpRightTab = tab === "output" ? "output" : "editor";
  $("cmpTabEditor").classList.toggle("active", state.cmpRightTab === "editor");
  $("cmpTabOutput").classList.toggle("active", state.cmpRightTab === "output");
  $("cmpPanelEditor").classList.toggle("active", state.cmpRightTab === "editor");
  $("cmpPanelOutput").classList.toggle("active", state.cmpRightTab === "output");
  $("cmpEditorActions").classList.toggle("hidden", state.cmpRightTab !== "editor");
}

function initNav() {
  document.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => showView(btn.dataset.view));
  });
  $("qTabEditor").addEventListener("click", () => showQuantizeRightTab("editor"));
  $("qTabPrompts").addEventListener("click", () => showQuantizeRightTab("prompts"));
  $("qTabOutput").addEventListener("click", () => showQuantizeRightTab("output"));
  $("openPromptsEditorBtn").addEventListener("click", () => showQuantizeRightTab("prompts"));
  $("cfgModeGui").addEventListener("click", () => showConfigEditorMode("gui"));
  $("cfgModeRaw").addEventListener("click", () => showConfigEditorMode("raw"));
  $("cmpTabEditor").addEventListener("click", () => showCompareRightTab("editor"));
  $("cmpTabOutput").addEventListener("click", () => showCompareRightTab("output"));
  $("openSpecEditorBtn").addEventListener("click", () => showCompareRightTab("editor"));
  $("spModeGui").addEventListener("click", () => showSpecEditorMode("gui"));
  $("spModeRaw").addEventListener("click", () => showSpecEditorMode("raw"));
}

// ---------------------------------------------------------------------------
// Schema, Environment Strip, Hessian Cache Badge & Models Loading
// ---------------------------------------------------------------------------
function populateFromSchema(schema) {
  if (!schema) return;
  const cat = schema.catalog || {};
  fillSelectOptions($("cfgAlgorithm"), cat.algorithms || ["rtn", "gptq", "ldlq", "gptaq"], { preserveValue: false });
  fillSelectOptions($("cfgScale"), cat.scales || ["amax", "mse", "percentile", "none"], { preserveValue: false });
  fillSelectOptions($("cfgDefault"), schema.defaults || ["keep", "error"], { preserveValue: false });
  fillSelectOptions($("cfgDowncast"), cat.dtypes || ["bf16", "fp16"], { keepFirst: true, preserveValue: false });
  fillSelectOptions($("cfgContainer"), schema.containers || ["comfy_quant", "metadata"], { preserveValue: false });
  fillSelectOptions($("cfgCalMode"), schema.calibration_modes || ["global", "sequential"], { preserveValue: false });
  fillSelectOptions($("cfgComputeDtype"), schema.compute_dtypes || ["auto", "fp32", "bf16"], { preserveValue: false });
  fillSelectOptions($("cfgHessianDtype"), schema.hessian_dtypes || ["fp32", "corr16"], { preserveValue: false });
  const hbSel = $("cfgHessianBlock");
  if (hbSel) {
    const blocks = schema.hessian_blocks || [256, "diag", 128, 512];
    hbSel.innerHTML = "";
    const optFull = document.createElement("option");
    optFull.value = "";
    optFull.textContent = "full (exact)";
    hbSel.appendChild(optFull);
    for (const b of blocks) {
      const opt = document.createElement("option");
      opt.value = String(b);
      if (b === 256) opt.textContent = "256 (fast / low VRAM)";
      else if (b === "diag") opt.textContent = "diag (1D, ultra-fast / 0 SYRK)";
      else opt.textContent = String(b);
      hbSel.appendChild(opt);
    }
  }
  const clipTypes = schema.clip_types || [];
  const cfgClipType = (state.cfgObj && state.cfgObj.calibration && state.cfgObj.calibration.clip && state.cfgObj.calibration.clip.type) || "";
  fillNamedFileSelect($("cfgClipType"), clipTypes, cfgClipType, "(auto / default)");
  fillNamedFileSelect($("cmpClipType"), clipTypes, $("cmpClipType").value, "(auto / from metadata)");
  const recipes = schema.clip_recipes || "";
  $("cfgRecipeBox").textContent = recipes;
  $("cmpRecipeBox").textContent = recipes;
  $("cfgClipRecipeTip").title = recipes || "Common CLIP / VAE recipes";
  $("cmpClipRecipeTip").title = recipes || "Common CLIP / VAE recipes";
  if (schema.compare) {
    fillSelectOptions($("cmpPixels"), schema.compare.pixels_choices || ["final", "none", "all"]);
    fillSelectOptions($("cmpImagesSteps"), schema.compare.images_steps_choices || ["auto", "final", "all"]);
  }
  const getSamplers = () => (state.schema && state.schema.samplers) || [];
  const getSchedulers = () => (state.schema && state.schema.schedulers) || [];
  for (const id of ["cfgSampler", "cmpSampler", "spDefSampler"]) {
    attachAutocompleteCombo($(id), getSamplers, { title: "Choose ComfyUI KSampler sampler" });
  }
  for (const id of ["cfgScheduler", "cmpScheduler"]) {
    attachAutocompleteCombo($(id), getSchedulers, { title: "Choose ComfyUI KSampler scheduler" });
  }
}

function updateHessianPillText(summary) {
  const el = $("envHessiansBtn");
  if (!el || !summary) return;
  const n = summary.count || 0;
  el.textContent = `hessians: ${n} (${fmtBytes(summary.total_bytes || 0)})`;
}

async function refreshHessiansBadge(knownData = null) {
  try {
    const data = knownData || await api.listHessians();
    updateHessianPillText({ count: data.count || 0, total_bytes: data.total_bytes || 0 });
    hooks.refreshPatchBundles(data);
    hooks.refreshPlanBundles(data);
  } catch (_) {}
}

async function refreshModelAssets() {
  try {
    const data = await api.getModelAssets();
    if (data && typeof data === "object") {
      state.modelAssets = data;
      syncQuantizeAssetMemory({ updateSelects: true });
      renderConfigBadges();
      updateQuantizeUI();
    }
  } catch (_) {}
}

function updateCompareCachePillText(summary) {
  const el = $("envCmpCacheBtn");
  if (!el || !summary) return;
  const n = summary.count || 0;
  el.textContent = `compare cache: ${n} (${fmtBytes(summary.total_bytes || 0)})`;
  const unused = Number(summary.unused_bytes || 0);
  const dir = (state.env && state.env.compare_cache_dir) || "output/compare_cache";
  el.title = `Manage shared compare cache in ${dir}` + (unused > 0 ? ` (${fmtBytes(unused)} unused)` : "");
}

async function refreshCompareCacheBadge(knownData = null) {
  try {
    const data = knownData || await api.listCompareCache();
    updateCompareCachePillText({
      count: data.count || 0,
      total_bytes: data.total_bytes || 0,
      unused_bytes: data.unused_bytes || 0,
    });
  } catch (_) {}
}

function renderEnvStrip(env) {
  const pills = [];
  if (env.gpu) {
    const gpus = Array.isArray(env.gpus) ? env.gpus : [];
    const parts = String(env.gpu).split(" | ").map((s) => s.trim()).filter(Boolean);
    let label = `GPU · ${env.gpu}`;
    let tip = String(env.gpu);
    if (gpus.length >= 2) {
      const uniq = [...new Set(parts)];
      const seq = gpus.every((id, idx) => id === String(idx));
      const tag = seq ? `${gpus.length}×` : `${gpus.length}×: ${gpus.join(",")}`;
      const body = uniq.length === 1 ? uniq[0] : env.gpu;
      label = `GPU (${tag}) · ${body}`;
      tip =
        `Multi-GPU active (--gpus ${gpus.join(",")} for global Hessian & Compare; ` +
        `restrict via CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES)\n${env.gpu}`;
    }
    pills.push(`<span class="env-pill gpu" title="${esc(tip)}">${esc(label)}</span>`);
  } else pills.push(`<span class="env-pill warn">No GPU detected</span>`);
  if (env.comfyui) {
    const src = env.comfyui_source ? ` (${env.comfyui_source})` : "";
    pills.push(`<span class="env-pill ok" title="${esc(env.comfyui)}">ComfyUI · ok${esc(src)}</span>`);
  } else {
    pills.push(`<span class="env-pill err" title="Start server with --comfyui or COMFYUI_PATH">ComfyUI · unset (RTN only)</span>`);
  }
  const saveDir = env.save_dir || env.models_dir;
  pills.push(`<span class="env-pill" title="Quantized outputs base: ${esc(saveDir)}">save: ${esc(saveDir)}</span>`);
  const hs = env.hessians_summary || { count: 0, total_bytes: 0 };
  pills.push(
    `<button type="button" class="env-pill clickable" id="envHessiansBtn" title="Manage cached Hessian bundles in ${esc(env.hessians_dir || "output/hessians")}">` +
    `hessians: ${hs.count || 0} (${esc(fmtBytes(hs.total_bytes || 0))})</button>`
  );
  const cs = env.compare_cache_summary || { count: 0, total_bytes: 0, unused_bytes: 0 };
  const csUnusedTip = cs.unused_bytes > 0 ? ` (${fmtBytes(cs.unused_bytes)} unused)` : "";
  pills.push(
    `<button type="button" class="env-pill clickable" id="envCmpCacheBtn" title="Manage shared compare cache in ${esc(env.compare_cache_dir || "output/compare_cache")}${esc(csUnusedTip)}">` +
    `compare cache: ${cs.count || 0} (${esc(fmtBytes(cs.total_bytes || 0))})</button>`
  );
  pills.push(`<span class="env-pill">${(env.configs || []).length} configs</span>`);
  $("envStrip").innerHTML = pills.join("");
  $("envHessiansBtn")?.addEventListener("click", openHessianModal);
  $("envCmpCacheBtn")?.addEventListener("click", openCompareCacheModal);

  if (saveDir && $("dstDir")) $("dstDir").title = `Output subfolder under ${saveDir} (remembered across sessions; leave blank for root)`;
  if (env.hessians_dir) $("cfgHessianDir").placeholder = `(default: ${env.hessians_dir})`;

  const hasComfy = Boolean(env.comfyui);
  $("comfyBanner").classList.toggle("hidden", hasComfy);
  $("navCompare").disabled = !hasComfy;
  $("navCompare").title = hasComfy ? "" : "Requires --comfyui or COMFYUI_PATH";
  if ($("loadIntoCompareBtn")) {
    $("loadIntoCompareBtn").disabled = !hasComfy;
    $("loadIntoCompareBtn").title = hasComfy
      ? "Load this run's models, sample specs, and evaluation settings into Compare"
      : "Requires --comfyui or COMFYUI_PATH";
  }
  if (!hasComfy && state.view === "compare") showView("quantize");
  for (const opt of $("cfgAlgorithm").options) {
    if (opt.value && opt.value !== "rtn") {
      opt.disabled = !hasComfy;
      opt.textContent = hasComfy ? opt.value : `${opt.value} (needs ComfyUI)`;
    }
  }
  $("calibrateOnly").disabled = !hasComfy;
  if (!hasComfy) $("calibrateOnly").checked = false;
}

async function loadModels({ refresh = false } = {}) {
  const cfg = $("config").value;
  const btns = [$("refreshModels"), $("cmpRefreshModels"), $("insRefreshModels"), $("patchRefreshModels")].filter(Boolean);
  if (refresh) {
    state.refreshingModels = true;
    btns.forEach((b) => { b.disabled = true; b.textContent = "Refreshing…"; });
    updateQuantizeUI();
    updateCompareUI();
    hooks.updateInspectorUI();
    hooks.updatePatchUI();
    $("qModelList")?.classList.add("loading-soft");
    $("cmpCandList")?.classList.add("loading-soft");
    $("insCandList")?.classList.add("loading-soft");
  }
  try {
    if (refresh) await api.refreshFiles();
    const [models, clips, vaes] = await Promise.all([
      api.listFiles("models", cfg),
      api.listFiles("clip", cfg),
      api.listFiles("vae", cfg).catch(() => []),
    ]);
    state.models = models || [];
    state.clips = clips || [];
    state.vaes = vaes || [];
    if (state.qSelectedModel && !state.models.some((m) => m.path === state.qSelectedModel)) {
      state.qSelectedModel = "";
    }
    state.cmpCandidates = state.cmpCandidates.filter((p) => state.models.some((m) => m.path === p));
    state.inspector.candidates = state.inspector.candidates.filter((p) => state.models.some((m) => m.path === p));
    if (state.patch.src && !state.models.some((m) => m.path === state.patch.src)) state.patch.src = "";
    if (state.patch.donor && !state.models.some((m) => m.path === state.patch.donor)) state.patch.donor = "";
    fillNamedFileSelect($("cmpClipPath"), state.clips, $("cmpClipPath").value, "(from spec / metadata)");
    fillNamedFileSelect($("cmpVaePath"), state.vaes, $("cmpVaePath").value, "(from spec / metadata)");
    if ($("cmpAudioVaePath")) {
      fillNamedFileSelect($("cmpAudioVaePath"), state.vaes, $("cmpAudioVaePath").value, "(auto / none)");
    }
    restoreSavedCompareRuntime();
    const cfgCal = state.cfgObj && state.cfgObj.calibration ? state.cfgObj.calibration : {};
    const cfgClip = (cfgCal.clip && cfgCal.clip.path) || "";
    const cfgVae = (cfgCal.vae && cfgCal.vae.path) || "";
    fillNamedFileSelect($("cfgClipPath"), state.clips, cfgClip, "(none)");
    fillNamedFileSelect($("cfgVaePath"), state.vaes, cfgVae, "(none)");
    syncQuantizeAssetMemory({ updateSelects: true });
    renderConfigBadges();
    renderQuantizeModelList();
    renderCompareModelControls();
    applyRememberedCompareAssets($("cmpRef")?.value || "", { force: false });
    refreshCompareLoaderDetection();
    renderInspectorModels();
    refreshInspector();
    renderPatchModels();
    updateQuantizeUI();
    updateCompareUI();
    hooks.updateInspectorUI();
    hooks.updatePatchUI();
  } catch (err) {
    appendLog("quantize", `Failed to list models: ${err.message}`, "err");
  } finally {
    if (refresh) {
      state.refreshingModels = false;
      btns.forEach((b) => { b.disabled = false; b.textContent = "Refresh"; });
      $("qModelList")?.classList.remove("loading-soft");
      $("cmpCandList")?.classList.remove("loading-soft");
      $("insCandList")?.classList.remove("loading-soft");
      updateQuantizeUI();
      updateCompareUI();
      hooks.updateInspectorUI();
      hooks.updatePatchUI();
    }
  }
}

async function loadEnv() {
  try {
    const env = await api.getEnv();
    state.env = env;
    state.schema = env.schema;
    state.configs = env.configs || [];
    state.prompts = env.prompts || [];
    state.modelAssets = env.model_assets || { exact: {}, families: {} };
    populateFromSchema(env.schema);
    renderEnvStrip(env);
    renderConfigSelect({ preserveValue: true });
    const samplesList = env.samples || [];
    state.samplesList = samplesList;
    const defaultSpec = samplesList.includes("default-64.json")
      ? "default-64.json"
      : (samplesList[0] || "");
    renderPromptPresetSelect();
    await Promise.all([
      loadConfig($("config").value),
      loadSampleSpec(defaultSpec),
      loadModels(),
    ]);
    await loadPromptPreset(resolveSelectedPromptName());
    updateQuantizeUI();
    updateCompareUI();
  } catch (err) {
    $("envStrip").innerHTML = `<span class="env-pill warn">env error: ${esc(err.message)}</span>`;
    showErrorModal({ title: "Failed to load environment", errors: [err.message] });
  }
}

// ---------------------------------------------------------------------------
// Wire cross-module hooks & Boot
// ---------------------------------------------------------------------------
hooks.showView = showView;
hooks.showQuantizeRightTab = showQuantizeRightTab;
hooks.showCompareRightTab = showCompareRightTab;
hooks.updateQuantizeUI = updateQuantizeUI;
hooks.updateCompareUI = updateCompareUI;
hooks.loadModels = loadModels;
hooks.loadCompareRuns = loadCompareRuns;
hooks.selectCompareRun = selectCompareRun;
hooks.refreshHessiansBadge = refreshHessiansBadge;
hooks.refreshModelAssets = refreshModelAssets;
hooks.openHessianModal = openHessianModal;
hooks.refreshCompareCacheBadge = refreshCompareCacheBadge;
hooks.openCompareCacheModal = openCompareCacheModal;
hooks.openInPatch = openInPatch;
hooks.openConfigInQuantize = openConfigInQuantize;
hooks.openAutoPlanModal = openAutoPlanModal;
hooks.updatePlanUI = updatePlanUI;
hooks.onPlanJobDone = onPlanJobDone;
hooks.refreshPlanBundles = refreshPlanBundles;
hooks.renderConfigSelect = renderConfigSelect;
hooks.refreshPatchBundles = refreshPatchBundles;
hooks.handoffToCompare = handoffFromQuantize;
hooks.loadResultIntoCompare = loadResultIntoCompare;

initTheme();
initSidebar();
initSplitters();
initModals();
initNav();
bindConsoleScroll($("console"), "quantize");
bindConsoleScroll($("cmpConsole"), "compare");
bindConsoleScroll($("insConsole"), "weight-compare");
bindConsoleScroll($("patchConsole"), "patch");
bindConsoleScroll($("planConsole"), "plan");
initQuantize({ onHandoffToCompare: handoffFromQuantize });
initPlanModal();
initCompare();
initInspector();
initPatch();
initResults();

Promise.all([loadEnv(), loadCompareRuns()]).then(() => reconnectActiveJob());
